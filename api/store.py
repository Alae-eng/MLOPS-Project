"""SQLite store: each generation served, and the users' ratings of it.

Why keep them: a thumbs-down tells WHICH repo the model failed on. Those repos are
candidates for dataset/repos.json, so the next CT run measures that weakness (the loop).

    python -m api.store            list the down-rated generations (repo, commit, comment)

One connection per call: the API answers from several threads, and SQLite handles
that safely this way. Enough for one server; a shared database (Postgres) would be
the next step with several API replicas.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS generations (
    request_id TEXT PRIMARY KEY, at TEXT, repo TEXT, commit_sha TEXT, prompt_version TEXT,
    model TEXT, lint_ok INTEGER, retries INTEGER, template_fallback INTEGER, workflow TEXT);
CREATE TABLE IF NOT EXISTS feedback (
    request_id TEXT REFERENCES generations(request_id), at TEXT, rating TEXT, comment TEXT);
"""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def add_generation(self, request_id: str, result: dict) -> None:
        v = result["version"]
        with self._connect() as db:
            db.execute("INSERT INTO generations VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (request_id, _now(), result["repo"], result["commit"], v.get("prompt_version"),
                        v.get("model"), result["lint_ok"], result["retries"], result["template_fallback"],
                        result["workflow"]))

    def add_feedback(self, request_id: str, rating: str, comment: str) -> bool:
        """False if that request_id was never served (nothing to attach the rating to)."""
        with self._connect() as db:
            if not db.execute("SELECT 1 FROM generations WHERE request_id = ?", (request_id,)).fetchone():
                return False
            db.execute("INSERT INTO feedback VALUES (?,?,?,?)", (request_id, _now(), rating, comment))
        return True

    def down_rated(self) -> list[dict]:
        with self._connect() as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("""SELECT g.repo, g.commit_sha, g.prompt_version, g.model, f.comment, f.at
                                 FROM feedback f JOIN generations g USING (request_id)
                                 WHERE f.rating = 'down' ORDER BY f.at""").fetchall()
        return [dict(r) for r in rows]


if __name__ == "__main__":
    from .config import Settings
    for row in Store(sys.argv[1] if len(sys.argv) > 1 else Settings.from_env().db_path).down_rated():
        print(json.dumps(row, ensure_ascii=False))
