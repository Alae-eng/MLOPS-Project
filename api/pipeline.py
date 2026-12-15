"""What one /generate request does: GitHub URL in, workflow file out. No web code here.

    1. check the URL (only https://github.com/<owner>/<repo>)
    2. ask GitHub for the repo's latest commit (git ls-remote): also tells us
       quickly if the repo does not exist or is private
    3. answer from the cache if this commit was already done by this generator version
    4. wait for a free slot (Ollama answers one request at a time)
    5. download only that commit, detect, generate, lint, delete the download

Not done here: running the workflow in Docker (run_ok). That takes minutes and
would run strangers' code on the server; it is offline evaluation (CT), not serving.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

from detectors import detect_with_reasons
from evaluation.checkout import checkout
from evaluation.lint import find_actionlint, lint

# GitHub's own rules: owner up to 39 letters, digits or dashes; repo name letters,
# digits, ".", "_", "-". Anything else (other hosts, ssh://, file://, extra path
# parts, ".." ...) is refused, so the server can't be made to fetch something else.
GITHUB_URL = re.compile(r"^https://github\.com/(?P<owner>[A-Za-z0-9][A-Za-z0-9-]{0,38})/"
                        r"(?P<name>[A-Za-z0-9._-]{1,100}?)(?:\.git)?/?$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
WORKFLOW_PATH = ".github/workflows/ci.yml"


class PipelineError(Exception):
    """An expected problem, shown to the user. http_status is what the API answers."""
    http_status = 400
    code = "bad_request"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class InvalidRepoUrl(PipelineError):
    http_status, code = 422, "invalid_repo_url"


class RepoNotFound(PipelineError):
    http_status, code = 404, "repo_not_found"


class UnsupportedRepo(PipelineError):
    http_status, code = 422, "unsupported_repo"


class Busy(PipelineError):
    http_status, code = 503, "busy"


class Unavailable(PipelineError):
    http_status, code = 503, "unavailable"


class GitHubTimeout(PipelineError):
    http_status, code = 504, "github_timeout"


def parse_repo_url(url: str) -> str:
    """'https://github.com/Owner/Repo(.git)(/)' -> 'Owner/Repo'."""
    m = GITHUB_URL.match(url.strip())
    if not m or m["name"] in {".", ".."}:
        raise InvalidRepoUrl("give a public GitHub repository URL like https://github.com/owner/repo")
    return f"{m['owner']}/{m['name']}"


def git_head_commit(url: str, timeout: int) -> str:
    """The commit the repo's default branch points to."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}     # never wait for a password
    try:
        out = subprocess.run(["git", "ls-remote", url, "HEAD"], capture_output=True, text=True,
                             timeout=timeout, env=env)
    except subprocess.TimeoutExpired as e:
        raise GitHubTimeout(f"GitHub did not answer within {timeout} s") from e
    except OSError as e:
        raise Unavailable(f"git is not available on the server: {e}") from e
    sha = out.stdout.split()[0] if out.returncode == 0 and out.stdout.strip() else ""
    if not COMMIT.match(sha):
        raise RepoNotFound("repository not found, private, or empty")
    return sha


class Pipeline:
    def __init__(self, generator, max_concurrent: int = 1, queue_wait_seconds: int = 60,
                 git_timeout_seconds: int = 60, cache_size: int = 256):
        self.generator = generator
        self.queue_wait_seconds = queue_wait_seconds
        self.git_timeout_seconds = git_timeout_seconds
        self.cache_size = cache_size
        self._slots = threading.BoundedSemaphore(max_concurrent)
        self._cache: OrderedDict[tuple, dict] = OrderedDict()
        self._cache_lock = threading.Lock()
        infra = getattr(generator, "GeneratorInfraError", None)
        self._infra_errors = (infra,) if infra else ()

    # ---- what identifies the generator being served ----------------------

    def version(self) -> dict:
        return {"prompt_version": self.generator.PROMPT_VERSION, "model": self.generator.MODEL}

    # ---- the steps (separate methods so tests can replace the GitHub ones) ----

    def head_commit(self, url: str) -> str:
        return git_head_commit(url, self.git_timeout_seconds)

    @contextmanager
    def download(self, url: str, commit: str):
        try:
            with checkout(url, commit, timeout=self.git_timeout_seconds) as path:
                yield path
        except subprocess.TimeoutExpired as e:
            raise GitHubTimeout(f"downloading the repository took more than {self.git_timeout_seconds} s") from e
        except subprocess.CalledProcessError as e:
            raise Unavailable(f"could not download the repository: {(e.stderr or '').strip()[:200]}") from e

    def generate(self, detected: dict) -> dict:
        gen = self.generator
        try:
            if hasattr(gen, "generate_detailed"):          # Member B's generator
                r = gen.generate_detailed(detected)
                return {"text": r["text"], "retries": r["retries"], "generator_ok": r["ok"],
                        "template_fallback": r["template_fallback"], "generator_errors": r["errors"]}
            text, retries = gen.generate(detected)          # any generate() -> (text, retries)
            return {"text": text, "retries": retries, "generator_ok": None,
                    "template_fallback": False, "generator_errors": []}
        except self._infra_errors as e:
            raise Unavailable(f"the language model is not reachable: {e}") from e

    @staticmethod
    def lint(text: str) -> tuple[bool | None, list[str]]:
        """actionlint, as in the evaluation. (None, [reason]) if actionlint is missing."""
        try:
            find_actionlint()
        except FileNotFoundError as e:
            return None, [str(e)]
        with tempfile.TemporaryDirectory(prefix="cigen-lint-") as d:
            f = Path(d) / "ci.yml"
            f.write_text(text, encoding="utf-8")
            errors = lint(f)
        return not errors, errors

    # ---- one request -------------------------------------------------------

    def run(self, repo_url: str) -> dict:
        """Everything the API returns, except the request id. Raises PipelineError."""
        seconds = {}
        t0 = time.perf_counter()
        full_name = parse_repo_url(repo_url)
        url = f"https://github.com/{full_name}"
        commit = self.head_commit(url)
        seconds["resolve"] = round(time.perf_counter() - t0, 2)

        key = (full_name.lower(), commit, self.generator.PROMPT_VERSION, self.generator.MODEL)
        cached = self._cache_get(key)
        if cached is not None:
            seconds["total"] = round(time.perf_counter() - t0, 2)
            return {**cached, "cached": True, "seconds": seconds}

        if not self._slots.acquire(timeout=self.queue_wait_seconds):
            raise Busy("the server is busy with other requests; try again in a minute")
        try:
            t = time.perf_counter()
            with self.download(url, commit) as path:
                seconds["download"] = round(time.perf_counter() - t, 2)
                t = time.perf_counter()
                detected, reasons = detect_with_reasons(path)
                seconds["detect"] = round(time.perf_counter() - t, 2)
            if not detected.get("language"):
                raise UnsupportedRepo(f"{full_name}: {reasons.get('language', 'language not detected')}")
            t = time.perf_counter()
            gen = self.generate(detected)
            seconds["generate"] = round(time.perf_counter() - t, 2)
            t = time.perf_counter()
            lint_ok, lint_errors = self.lint(gen["text"])
            seconds["lint"] = round(time.perf_counter() - t, 2)
        finally:
            self._slots.release()

        result = {
            "repo": full_name,
            "commit": commit,
            "workflow": gen["text"],
            "workflow_path": WORKFLOW_PATH,
            "detected": detected,
            "reasons": {k: str(v) for k, v in reasons.items()},
            "lint_ok": lint_ok,
            "lint_errors": lint_errors,
            "retries": gen["retries"],
            "generator_ok": gen["generator_ok"],
            "template_fallback": gen["template_fallback"],
            "version": self.version(),
        }
        self._cache_put(key, result)
        seconds["total"] = round(time.perf_counter() - t0, 2)
        return {**result, "cached": False, "seconds": seconds}

    # ---- cache: least recently used answers are dropped first ---------------

    def _cache_get(self, key: tuple) -> dict | None:
        with self._cache_lock:
            if key not in self._cache:
                return None
            self._cache.move_to_end(key)
            return self._cache[key]

    def _cache_put(self, key: tuple, value: dict) -> None:
        if self.cache_size <= 0:
            return
        with self._cache_lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
