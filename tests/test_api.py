"""Tests for api/: the template generator (no LLM) and a fake GitHub (a tiny repo on disk).

They check the API's own work: URL checks, errors and their HTTP codes, the cache,
the busy limit, the version check, the log line. The model's QUALITY is measured
by CT, not here.
"""
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import evaluation.stub_generator as stub
from api.main import create_app
from api.store import Store
from api.pipeline import Pipeline, RepoNotFound, parse_repo_url, InvalidRepoUrl
from evaluation.lint import find_actionlint

COMMIT = "a" * 40
URL = "https://github.com/owner/repo"


def _has_actionlint():
    try:
        find_actionlint()
        return True
    except FileNotFoundError:
        return False


class FakeGitHub(Pipeline):
    """The real pipeline, except that GitHub is replaced by a folder."""

    def __init__(self, repo_dir, generator=stub, **kw):
        super().__init__(generator, **kw)
        self.repo_dir = repo_dir
        self.downloads = 0

    def head_commit(self, url):
        if "missing" in url:
            raise RepoNotFound("repository not found, private, or empty")
        return COMMIT

    @contextmanager
    def download(self, url, commit):
        self.downloads += 1
        yield self.repo_dir


class FakeRegistry:
    def __init__(self, accepted=None):
        self.accepted = accepted

    def current(self, track="api"):
        return self.accepted


@pytest.fixture
def python_repo(tmp_path):
    (tmp_path / "requirements.txt").write_text("pytest\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text("def test_x():\n    assert True\n")
    return tmp_path


def client_for(pipeline, accepted=None):
    store = Store(Path(tempfile.mkdtemp()) / "api.db")       # outside the fake repo folder
    return TestClient(create_app(pipeline, FakeRegistry(accepted), frontend_dir=None, store=store))


# ---- URL checks ------------------------------------------------------------------

@pytest.mark.parametrize("url, name", [
    ("https://github.com/owner/repo", "owner/repo"),
    ("https://github.com/Owner-1/my.repo_x.git", "Owner-1/my.repo_x"),
    ("  https://github.com/owner/repo/  ", "owner/repo"),
])
def test_valid_urls(url, name):
    assert parse_repo_url(url) == name


@pytest.mark.parametrize("url", [
    "http://github.com/owner/repo",              # not https
    "https://gitlab.com/owner/repo",             # other host
    "https://github.com.evil.com/owner/repo",    # look-alike host
    "https://github.com/owner",                  # no repo
    "https://github.com/owner/repo/tree/main",   # extra path
    "https://github.com/owner/..",               # path tricks
    "file:///etc/passwd",
    "git@github.com:owner/repo.git",
    "https://github.com/owner/repo;rm -rf /",
])
def test_other_urls_are_refused(url):
    with pytest.raises(InvalidRepoUrl):
        parse_repo_url(url)


# ---- /generate -------------------------------------------------------------------

@pytest.mark.skipif(not _has_actionlint(), reason="actionlint not installed")
def test_generate_returns_a_valid_workflow(python_repo, capsys):
    client = client_for(FakeGitHub(python_repo))
    r = client.post("/api/generate", json={"repo_url": URL})
    assert r.status_code == 200
    body = r.json()
    assert body["repo"] == "owner/repo" and body["commit"] == COMMIT
    assert body["detected"]["language"] == "python"
    assert "pytest" in body["workflow"]
    assert body["lint_ok"] is True and body["lint_errors"] == []
    assert body["version"] == {"prompt_version": "template-v1", "model": "none"}
    assert body["cached"] is False and len(body["request_id"]) == 32
    # one JSON log line with the monitoring fields
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["event"] == "generate" and line["status"] == 200
    for field in ("language", "retries", "lint_ok", "total_seconds", "prompt_version", "model"):
        assert field in line


def test_same_commit_is_answered_from_the_cache(python_repo):
    pipeline = FakeGitHub(python_repo)
    client = client_for(pipeline)
    first = client.post("/api/generate", json={"repo_url": URL}).json()
    second = client.post("/api/generate", json={"repo_url": URL + ".git"}).json()
    assert pipeline.downloads == 1
    assert second["cached"] is True and second["workflow"] == first["workflow"]
    assert second["request_id"] != first["request_id"]


@pytest.mark.parametrize("url, status, error", [
    ("https://gitlab.com/a/b", 422, "invalid_repo_url"),
    ("https://github.com/owner/missing", 404, "repo_not_found"),
])
def test_errors_have_a_code_and_a_message(python_repo, url, status, error):
    r = client_for(FakeGitHub(python_repo)).post("/api/generate", json={"repo_url": url})
    assert r.status_code == status
    assert r.json()["error"] == error and r.json()["message"]


def test_non_python_repo_is_refused_not_guessed(tmp_path):
    (tmp_path / "package.json").write_text("{}")
    r = client_for(FakeGitHub(tmp_path)).post("/api/generate", json={"repo_url": URL})
    assert r.status_code == 422 and r.json()["error"] == "unsupported_repo"


def test_llm_down_is_503(python_repo):
    class DownGenerator:
        PROMPT_VERSION, MODEL = "v2", "m"

        class GeneratorInfraError(RuntimeError):
            pass

        @classmethod
        def generate_detailed(cls, detected):
            raise cls.GeneratorInfraError("Ollama not reachable")

    r = client_for(FakeGitHub(python_repo, generator=DownGenerator)).post("/api/generate", json={"repo_url": URL})
    assert r.status_code == 503 and r.json()["error"] == "unavailable"


def test_busy_server_says_so(python_repo):
    pipeline = FakeGitHub(python_repo, max_concurrent=1, queue_wait_seconds=0)
    pipeline._slots.acquire()                 # another request is generating
    r = client_for(pipeline).post("/api/generate", json={"repo_url": URL})
    assert r.status_code == 503 and r.json()["error"] == "busy"


# ---- other endpoints ---------------------------------------------------------------

def test_health_and_ready(python_repo):
    client = client_for(FakeGitHub(python_repo))
    assert client.get("/api/health").json() == {"status": "ok"}
    ready = client.get("/api/ready").json()
    assert ready["checks"]["llm"] is None          # the template generator needs no LLM


def test_version_says_if_it_serves_the_accepted_one(python_repo):
    accepted = {"experiment_id": "x", "prompt_version": "template-v1", "model": "none", "run_pass_rate": 0.4}
    assert client_for(FakeGitHub(python_repo), accepted).get("/api/version").json()["matches_accepted"] is True
    other = {**accepted, "prompt_version": "v2"}
    assert client_for(FakeGitHub(python_repo), other).get("/api/version").json()["matches_accepted"] is False


def test_feedback(python_repo, capsys):
    client = client_for(FakeGitHub(python_repo))
    request_id = client.post("/api/generate", json={"repo_url": "https://github.com/o/r"}).json()["request_id"]
    r = client.post("/api/feedback", json={"request_id": request_id, "rating": "down", "comment": "wrong test cmd"})
    assert r.status_code == 202
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["event"] == "feedback" and line["rating"] == "down"
    assert client.post("/api/feedback", json={"request_id": "f" * 32, "rating": "up"}).status_code == 404
    assert client.post("/api/feedback", json={"request_id": request_id, "rating": "meh"}).status_code == 422
    assert client.post("/api/feedback", json={"request_id": "nope", "rating": "up"}).status_code == 422


def test_down_rated_generations_are_kept_for_the_dataset(python_repo, tmp_path_factory):
    store = Store(tmp_path_factory.mktemp("db") / "api.db")
    client = TestClient(create_app(FakeGitHub(python_repo), FakeRegistry(None), frontend_dir=None, store=store))
    request_id = client.post("/api/generate", json={"repo_url": "https://github.com/o/r"}).json()["request_id"]
    client.post("/api/feedback", json={"request_id": request_id, "rating": "down", "comment": "bad"})
    [row] = store.down_rated()
    assert row["repo"] == "o/r" and row["comment"] == "bad"


def _metric(text, line_start):
    return [float(l.rsplit(" ", 1)[1]) for l in text.splitlines() if l.startswith(line_start)]


def test_metrics(python_repo):
    accepted = {"prompt_version": "template-v1", "model": "none", "lint_pass_rate": 0.9, "avg_retries": 0.5}
    client = client_for(FakeGitHub(python_repo), accepted)
    client.post("/api/generate", json={"repo_url": "https://github.com/o/r"})
    client.post("/api/generate", json={"repo_url": "https://github.com/o/r"})          # cache hit
    client.post("/api/generate", json={"repo_url": "https://github.com/o/missing"})    # 404
    text = client.get("/metrics").text
    assert _metric(text, 'cigen_requests_total{error="",status="200"}') == [2]
    assert _metric(text, 'cigen_requests_total{error="repo_not_found",status="404"}') == [1]
    assert _metric(text, "cigen_cache_hits_total") == [1]
    assert sum(_metric(text, "cigen_generations_total{")) == 1          # cached answers are not counted twice
    assert _metric(text, "cigen_generation_seconds_count") == [1]
    assert _metric(text, 'cigen_baseline{metric="lint_pass_rate"}') == [0.9]
    assert _metric(text, 'cigen_info{model="none",prompt_version="template-v1"}') == [1]

def test_ready_checks_the_llm_and_its_model(monkeypatch):
    import types
    import requests
    from api.main import _llm_ready

    # like Member B's package: OLLAMA_URL lives in generator.core
    gen = types.SimpleNamespace(MODEL="qwen2.5-coder:3b", core=types.SimpleNamespace(OLLAMA_URL="http://ollama"))
    tags = {"models": [{"name": "qwen2.5-coder:3b"}]}
    monkeypatch.setattr(requests, "get", lambda url, timeout: types.SimpleNamespace(json=lambda: tags))
    assert _llm_ready(gen) is True
    tags["models"] = [{"name": "other:7b"}]                     # Ollama up, model not pulled
    assert _llm_ready(gen) is False

    def down(url, timeout):
        raise requests.ConnectionError("refused")
    monkeypatch.setattr(requests, "get", down)
    assert _llm_ready(gen) is False
