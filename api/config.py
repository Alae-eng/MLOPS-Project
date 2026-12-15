"""API settings, read from environment variables (same image on a PC, in Docker, in CI).

    API_GENERATOR            module with generate() (default: Member B's "generator";
                             the tests use "evaluation.stub_generator", which needs no LLM)
    API_MAX_CONCURRENT       requests generating at the same time (default 1: Ollama
                             answers one at a time, so more would only queue inside it)
    API_QUEUE_WAIT_SECONDS   how long a request waits for a free slot before "busy" (503)
    API_GIT_TIMEOUT_SECONDS  limit per git command when downloading the repo
    API_CACHE_SIZE           finished answers kept in memory (same repo commit + same
                             generator version = same answer, since the LLM runs at temperature 0)
    API_DB_PATH              SQLite file keeping generations and user feedback (default data/api.db)

The generator's own settings (OLLAMA_URL, GENERATOR_MODEL, ...) are read by the generator.
Which prompt is served comes from prompts/CURRENT, which the gate sets when it promotes.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DB = str(Path(__file__).resolve().parent.parent / "data" / "api.db")


def _int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    return int(value) if value else default


@dataclass(frozen=True)
class Settings:
    generator: str = "generator"
    max_concurrent: int = 1
    queue_wait_seconds: int = 60
    git_timeout_seconds: int = 60
    cache_size: int = 256
    db_path: str = DEFAULT_DB

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            generator=os.environ.get("API_GENERATOR", "").strip() or cls.generator,
            max_concurrent=_int("API_MAX_CONCURRENT", cls.max_concurrent),
            queue_wait_seconds=_int("API_QUEUE_WAIT_SECONDS", cls.queue_wait_seconds),
            git_timeout_seconds=_int("API_GIT_TIMEOUT_SECONDS", cls.git_timeout_seconds),
            cache_size=_int("API_CACHE_SIZE", cls.cache_size),
            db_path=os.environ.get("API_DB_PATH", "").strip() or cls.db_path,
        )
