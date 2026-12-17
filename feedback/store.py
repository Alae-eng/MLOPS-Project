"""User feedback (thumbs up / down) and automatic rollback.

The API (Member A) calls three functions:

    serving_version()                 which version is answering now: put it in the
                                      /generate response, the UI sends it back with the vote
    record_feedback("down", experiment_id=..., request_id=...)
                                      save one vote, then check the rollback rule
    feedback_stats()                  counts for the current version (for /metrics, Grafana)

The rule (gate/policy.json, "feedback"):
    once the version the API serves has at least `min_votes` votes, and more than
    `max_down_rate` of them are thumbs down, roll back to the previously accepted version.

Only votes for the version being served, given since it became current, count:
votes made for an older version, or before a rollback, are kept but not mixed in.

If there is nothing to roll back to (only one version was ever accepted), an "alert"
line is written to registry/history.jsonl once, so a human sees it, and nothing changes.

Files:
    feedback/votes.jsonl     one line per vote (runtime data, not in git;
                             FEEDBACK_FILE env var to put it on a Docker volume)
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from registry import Registry, RegistryError

ROOT = Path(__file__).resolve().parent.parent
VOTES = ("up", "down")
TRACK = "api"           # feedback is about what the API serves
DEFAULT_POLICY = {"min_votes": 20, "max_down_rate": 0.5}

# One process (uvicorn) can serve several requests at once: saving a vote and
# rolling back must not interleave, or two votes could roll back twice.
_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class FeedbackError(ValueError):
    """Bad input from the caller (unknown vote, unknown version)."""


class FeedbackStore:
    def __init__(self, root: Path = ROOT, votes_file: Path | None = None):
        self.registry = Registry(root)
        self.root = Path(root)
        env_file = os.environ.get("FEEDBACK_FILE")
        self.votes_file = Path(votes_file or env_file or self.root / "feedback" / "votes.jsonl")

    # ---- settings -------------------------------------------------------

    def policy(self) -> dict:
        path = self.root / "gate" / "policy.json"
        policy = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        return {**DEFAULT_POLICY, **policy.get("feedback", {})}

    # ---- what is served -------------------------------------------------

    def serving_version(self) -> dict:
        """The accepted API version: send it back with the vote."""
        current = self.registry.current(TRACK) or {}
        return {k: current.get(k) for k in ("experiment_id", "prompt_version", "model")}

    def _since(self, experiment_id: str) -> str:
        """When this version last became current (promote or rollback to it)."""
        since = ""
        for h in self.registry.history():
            if h.get("track", "api") == TRACK and h["action"] in ("promote", "rollback") \
                    and h["experiment_id"] == experiment_id:
                since = h["at"]
        return since

    # ---- votes ----------------------------------------------------------

    def votes(self) -> list[dict]:
        if not self.votes_file.exists():
            return []
        return [json.loads(line) for line in self.votes_file.read_text(encoding="utf-8").splitlines()
                if line.strip()]

    def stats(self, experiment_id: str | None = None) -> dict:
        """Counts for one version (default: the one served), since it became current."""
        experiment_id = experiment_id or self.serving_version()["experiment_id"]
        since = self._since(experiment_id) if experiment_id else ""
        mine = [v for v in self.votes() if v["experiment_id"] == experiment_id and v["at"] >= since]
        up = sum(v["vote"] == "up" for v in mine)
        down = len(mine) - up
        return {
            "experiment_id": experiment_id,
            "since": since or None,
            "n_votes": len(mine),
            "up": up,
            "down": down,
            "down_rate": round(down / len(mine), 3) if mine else None,
        }

    def record(self, vote: str, experiment_id: str | None = None, request_id: str | None = None,
               repo_url: str | None = None, comment: str | None = None) -> dict:
        """Save one vote, then apply the rollback rule. Returns what happened."""
        vote = str(vote).strip().lower()
        if vote not in VOTES:
            raise FeedbackError(f"vote must be one of {VOTES}, got {vote!r}")
        with _LOCK:
            serving = self.serving_version()["experiment_id"]
            experiment_id = experiment_id or serving
            if not experiment_id:
                raise FeedbackError("no accepted version yet: nothing to vote on")
            try:
                self.registry.load(experiment_id)
            except RegistryError as e:
                raise FeedbackError(str(e)) from e
            entry = {"at": _now(), "vote": vote, "experiment_id": experiment_id,
                     "request_id": request_id, "repo_url": repo_url,
                     "comment": (comment or "")[:500] or None}
            self.votes_file.parent.mkdir(parents=True, exist_ok=True)
            with self.votes_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
            # A vote for an older version is kept but can't roll back the current one.
            action = self.check() if experiment_id == serving else None
        return {"saved": True, "vote": entry, "stats": self.stats(experiment_id), "action": action}

    # ---- rollback rule --------------------------------------------------

    def check(self) -> dict | None:
        """Roll back the served version if its feedback is bad. None = nothing to do."""
        policy = self.policy()
        stats = self.stats()
        if stats["n_votes"] < policy["min_votes"] or stats["down_rate"] <= policy["max_down_rate"]:
            return None
        reason = (f"feedback: {stats['down']}/{stats['n_votes']} thumbs down "
                  f"({stats['down_rate']:.0%} > {policy['max_down_rate']:.0%})")
        try:
            previous = self.registry.rollback(reason=reason, track=TRACK)
        except RegistryError as e:
            return self._alert(stats, f"{reason}; cannot roll back: {e}")
        return {"action": "rollback", "from": stats["experiment_id"],
                "to": previous["experiment_id"], "prompt_version": previous["prompt_version"],
                "reason": reason}

    def _alert(self, stats: dict, reason: str) -> dict:
        """Nothing to roll back to: tell a human, once per version."""
        exp = stats["experiment_id"]
        already = any(h["action"] == "alert" and h["experiment_id"] == exp and h["at"] >= (stats["since"] or "")
                      for h in self.registry.history())
        if not already:
            with self.registry.history_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"at": _now(), "action": "alert", "track": TRACK,
                                    "experiment_id": exp, "reason": reason}) + "\n")
        return {"action": "alert", "experiment_id": exp, "reason": reason, "new": not already}


# ---- the three functions for the API -------------------------------------

def _store() -> FeedbackStore:
    return FeedbackStore()


def serving_version() -> dict:
    return _store().serving_version()


def record_feedback(vote: str, experiment_id: str | None = None, request_id: str | None = None,
                    repo_url: str | None = None, comment: str | None = None) -> dict:
    return _store().record(vote, experiment_id, request_id, repo_url, comment)


def feedback_stats(experiment_id: str | None = None) -> dict:
    return _store().stats(experiment_id)
