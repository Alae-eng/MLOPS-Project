"""The API: repo URL in, GitHub Actions workflow out.

Run it (from the project root):
    uvicorn api.main:app --reload            then open http://localhost:8000
    API_GENERATOR=evaluation.stub_generator uvicorn api.main:app    (no LLM needed)

Endpoints (all under /api, so the same paths work behind nginx later):
    POST /api/generate   {"repo_url": "https://github.com/owner/repo"} -> the workflow + details
    POST /api/feedback   {"request_id": "...", "rating": "up" | "down", "comment": "..."}
    GET  /api/version    the generator being served and the version the gate accepted
    GET  /api/health     the process is up (liveness)
    GET  /api/ready      it can work: git, actionlint and the LLM are there (readiness)
    GET  /metrics        Prometheus metrics (outside /api: nginx does not expose it)

Each /generate and /feedback writes ONE JSON line to the console (logger "api"):
the details of one request. /metrics has the totals; api/store.py keeps generations + ratings.
If the frontend/ folder exists (running from the project), it is served at /.
"""
from __future__ import annotations

import importlib
import json
import logging
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Literal

import requests
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import BaseModel, Field

from evaluation.lint import find_actionlint
from registry import Registry

from .config import Settings
from .metrics import Metrics
from .pipeline import Pipeline, PipelineError
from .store import Store

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT / "frontend"

log = logging.getLogger("api")


class _StdoutHandler(logging.StreamHandler):
    """Writes to whatever sys.stdout is at that moment (pytest swaps it to capture output)."""

    def emit(self, record):
        self.stream = sys.stdout
        super().emit(record)


def _setup_logging() -> None:
    if not log.handlers:            # one JSON object per line, on stdout (Docker collects it)
        handler = _StdoutHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
        log.setLevel(logging.INFO)
        log.propagate = False


def log_event(event: str, **fields) -> None:
    log.info(json.dumps({"event": event, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **fields},
                        ensure_ascii=False, default=str))


# ---- request / response formats ------------------------------------------------

class GenerateRequest(BaseModel):
    repo_url: str = Field(..., max_length=300, examples=["https://github.com/Sarthzk/internship-tracker"])


class GenerateResponse(BaseModel):
    request_id: str
    repo: str
    commit: str
    workflow: str
    workflow_path: str
    detected: dict
    reasons: dict[str, str]
    lint_ok: bool | None
    lint_errors: list[str]
    retries: int | None
    generator_ok: bool | None
    template_fallback: bool
    version: dict
    cached: bool
    seconds: dict[str, float]


class FeedbackRequest(BaseModel):
    request_id: str = Field(..., pattern=r"^[0-9a-f]{32}$")
    rating: Literal["up", "down"]
    comment: str = Field("", max_length=1000)


class ErrorResponse(BaseModel):
    request_id: str
    error: str
    message: str


# ---- the app -------------------------------------------------------------------

def create_app(pipeline: Pipeline | None = None, registry: Registry | None = None,
               frontend_dir: Path | None = FRONTEND_DIR, store: Store | None = None) -> FastAPI:
    """Tests pass their own pipeline (stub generator, fake GitHub), registry and store."""
    _setup_logging()
    s = Settings.from_env()
    if pipeline is None:
        pipeline = Pipeline(importlib.import_module(s.generator), s.max_concurrent, s.queue_wait_seconds,
                            s.git_timeout_seconds, s.cache_size)
    registry = registry or Registry()
    store = store or Store(s.db_path)
    metrics = Metrics()

    app = FastAPI(title="CI workflow generator", version="1.0",
                  description="Give a public GitHub Python repository, get a GitHub Actions CI workflow.")
    api = APIRouter(prefix="/api")

    @api.post("/generate", response_model=GenerateResponse,
              responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse},
                         503: {"model": ErrorResponse}, 504: {"model": ErrorResponse}})
    def generate(body: GenerateRequest):
        # A plain "def": FastAPI runs it in a worker thread, so a slow generation
        # does not block /health or other requests.
        request_id = uuid.uuid4().hex
        start = time.perf_counter()
        try:
            result = pipeline.run(body.repo_url)
        except PipelineError as e:
            metrics.requests.labels(status=str(e.http_status), error=e.code).inc()
            log_event("generate", request_id=request_id, repo_url=body.repo_url, status=e.http_status,
                      error=e.code, message=e.message, total_seconds=round(time.perf_counter() - start, 2),
                      **pipeline.version())
            return JSONResponse(status_code=e.http_status,
                                content={"request_id": request_id, "error": e.code, "message": e.message})
        metrics.requests.labels(status="200", error="").inc()
        metrics.observe_generation(result)
        store.add_generation(request_id, result)
        d = result["detected"]
        log_event("generate", request_id=request_id, repo=result["repo"], commit=result["commit"], status=200,
                  language=d.get("language"), package_manager=d.get("package_manager"),
                  retries=result["retries"], lint_ok=result["lint_ok"], generator_ok=result["generator_ok"],
                  template_fallback=result["template_fallback"], cached=result["cached"],
                  total_seconds=round(time.perf_counter() - start, 2), seconds=result["seconds"],
                  **result["version"])
        return {"request_id": request_id, **result}

    @api.post("/feedback", status_code=202, responses={404: {"model": ErrorResponse}})
    def feedback(body: FeedbackRequest):
        if not store.add_feedback(body.request_id, body.rating, body.comment):
            return JSONResponse(status_code=404, content={"request_id": body.request_id, "error": "unknown_request",
                                                          "message": "no generation with this request_id"})
        metrics.feedback.labels(rating=body.rating).inc()
        log_event("feedback", request_id=body.request_id, rating=body.rating, comment=body.comment,
                  **pipeline.version())
        return {"status": "recorded"}

    @api.get("/version")
    def version():
        served = pipeline.version()
        accepted = registry.current("api")
        return {
            "served": served,
            "accepted": accepted,
            # False if the server runs something the gate did not accept (e.g. the stub,
            # or GENERATOR_MODEL changed by hand): visible instead of silent.
            "matches_accepted": bool(accepted) and accepted["prompt_version"] == served["prompt_version"]
            and accepted["model"] == served["model"],
        }

    @api.get("/health")
    def health():
        return {"status": "ok"}

    @api.get("/ready")
    def ready():
        checks = {"git": shutil.which("git") is not None}
        try:
            find_actionlint()
            checks["actionlint"] = True
        except FileNotFoundError:
            checks["actionlint"] = False
        checks["llm"] = _llm_ready(pipeline.generator)
        ok = all(v is not False for v in checks.values())      # None = not needed (stub generator)
        return JSONResponse(status_code=200 if ok else 503, content={"ready": ok, "checks": checks})

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        # A bug, not a user error: logged with its type, answered without internals.
        request_id = uuid.uuid4().hex
        log_event("error", request_id=request_id, path=request.url.path, error=type(exc).__name__,
                  message=str(exc)[:500])
        return JSONResponse(status_code=500, content={"request_id": request_id, "error": "internal_error",
                                                      "message": "unexpected server error"})

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics():
        return Response(metrics.render(pipeline.version(), registry.current("api")), media_type=CONTENT_TYPE_LATEST)

    app.include_router(api)
    if frontend_dir and Path(frontend_dir).is_dir():
        app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
    return app


def _llm_ready(generator) -> bool | None:
    """Is Ollama up AND is the model downloaded? None if this generator uses no LLM."""
    # Member B's package keeps OLLAMA_URL in generator.core, not at its top level.
    url = getattr(generator, "OLLAMA_URL", None) or getattr(getattr(generator, "core", None), "OLLAMA_URL", None)
    model = getattr(generator, "MODEL", None)
    if not url:
        return None
    try:
        tags = requests.get(f"{url}/api/tags", timeout=3).json()
    except (requests.RequestException, ValueError):
        return False
    names = {m.get("name") for m in tags.get("models", [])}
    return model in names or f"{model}:latest" in names


app = create_app()
