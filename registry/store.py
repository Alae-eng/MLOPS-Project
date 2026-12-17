"""Experiment registry: one JSON record per scored run, plus the accepted version.

Files (all committed to git, so A's GitHub Action can read them):

    registry/experiments/<id>.json   one record per experiment (never edited)
    registry/current.json            the accepted version (the one to beat)
    registry/history.jsonl           every promote / rollback, in order
    prompts/CURRENT                  kept in step with current.json

Nothing is promoted here directly: gate/ checks a record first and then calls
Registry.promote(). Rollback undoes the last promotion.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Keys of current.json agreed in docs/HANDOFF_MEMBER_B.md (3.5), plus a few extras.
CURRENT_KEYS = [
    "experiment_id", "prompt_version", "model", "agent", "split", "n_repos",
    "repair", "run_pass_rate", "repaired_pass_rate", "lint_pass_rate", "first_try_pass_rate", "avg_retries",
    "avg_seconds", "avg_repairs", "avg_repair_seconds",
    "dataset_sha", "prompt_sha", "code_sha", "model_digest",
]


def _sha1_text(path: Path) -> str:
    """sha1 of a text file with line endings normalised.

    Git may check files out with CRLF on Windows and LF on Linux (the CI
    runner); hashing raw bytes would make the same file look different.
    """
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha1(data).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe(name: str) -> str:
    # Model tags contain ':' which Windows does not allow in file names.
    return "".join(c if c.isalnum() or c in ".-_" else "-" for c in name)


class RegistryError(Exception):
    pass


class Registry:
    def __init__(self, root: Path = ROOT):
        self.root = Path(root)
        self.repos_json = self.root / "dataset" / "repos.json"
        self.prompts_dir = self.root / "prompts"
        self.dir = self.root / "registry"
        self.experiments_dir = self.dir / "experiments"
        self.current_json = self.dir / "current.json"
        self.history_jsonl = self.dir / "history.jsonl"

    # ---- fingerprints ---------------------------------------------------

    def dataset_sha(self) -> str:
        return _sha1_text(self.repos_json)

    def prompt_sha(self, version: str) -> str | None:
        path = self.prompts_dir / f"{version}.txt"
        return _sha1_text(path) if path.exists() else None

    def current_prompt_version(self) -> str:
        return (self.prompts_dir / "CURRENT").read_text(encoding="utf-8").strip()

    def _splits(self) -> dict[str, str]:
        repos = json.loads(self.repos_json.read_text(encoding="utf-8"))
        return {r["full_name"]: r["split"] for r in repos}

    # ---- reading results ------------------------------------------------

    @staticmethod
    def read_rows(results_path: Path) -> list[dict]:
        rows = []
        for n, line in enumerate(Path(results_path).read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise RegistryError(f"{results_path}:{n}: not valid JSON ({e})") from e
        if not rows:
            raise RegistryError(f"{results_path} has no rows")
        return rows

    def summarize(self, rows: list[dict]) -> dict:
        """Turn scorer rows (HANDOFF 3.4) into the numbers the gate compares.

        A row with a truthy "error" key is an infrastructure error (Ollama down,
        clone failed...): it is counted in n_errors, not as a model failure.
        """
        for key in ("prompt_version", "model", "agent", "repair"):
            values = {r.get(key) for r in rows}
            if len(values) != 1:
                raise RegistryError(f"rows mix several {key} values: {sorted(map(str, values))}")

        splits_by_repo = self._splits()
        unknown = sorted({r["repo"] for r in rows} - splits_by_repo.keys())
        if unknown:
            raise RegistryError(f"repos not in dataset/repos.json: {unknown[:5]}")
        splits = {splits_by_repo[r["repo"]] for r in rows}
        if len(splits) != 1:
            raise RegistryError(f"rows mix splits: {sorted(splits)}")
        split = splits.pop()
        expected = sum(1 for s in splits_by_repo.values() if s == split)

        errors = [r for r in rows if r.get("error")]
        scored = [r for r in rows if not r.get("error")]
        n = len(scored)
        runs = [r["run_ok"] for r in scored if r.get("run_ok") is not None]

        def rate(count: int, total: int) -> float | None:
            return round(count / total, 4) if total else None

        return {
            "prompt_version": rows[0]["prompt_version"],
            "model": rows[0]["model"],
            "agent": rows[0].get("agent"),   # None = detectors only
            "repair": rows[0].get("repair"),  # None = no repair loop
            # Code version: check out code_sha to re-run this exact experiment.
            "code_sha": rows[0].get("code_sha"),
            "code_dirty": any(bool(r.get("code_dirty")) for r in rows),
            # Exact model file used (Ollama sha256); None for runs made before it was recorded.
            "model_digest": rows[0].get("model_digest"),
            "split": split,
            "n_repos": len({r["repo"] for r in rows}),
            "n_expected": expected,
            "complete": len({r["repo"] for r in rows}) == expected,
            "n_errors": len(errors),
            "error_repos": sorted(r["repo"] for r in errors),   # comparable runs must skip the same ones
            "lint_pass_rate": rate(sum(bool(r["lint_ok"]) for r in scored), n),
            # The CV metric: valid on the very first answer, no retry needed.
            "first_try_pass_rate": rate(sum(bool(r["lint_ok"]) and r["retries"] == 0 for r in scored), n),
            "run_pass_rate": rate(sum(map(bool, runs)), len(runs)),
            # With the repair loop: result after repairs (run_pass_rate stays the FIRST run).
            "repaired_pass_rate": rate(sum(bool(r.get("repaired_ok")) for r in scored if "repaired_ok" in r),
                                       sum(1 for r in scored if r.get("repaired_ok") is not None)),
            "avg_repairs": round(sum(r.get("repairs", 0) for r in scored) / n, 2)
            if n and any("repairs" in r for r in scored) else None,
            "avg_retries": round(sum(r["retries"] for r in scored) / n, 3) if n else None,
            "avg_seconds": round(sum(r.get("seconds", 0) for r in scored) / n, 2) if n else None,
            # Docker runs + repairs, per repo (repair runs only; older rows don't have it).
            "avg_repair_seconds": round(sum(r["repair_seconds"] for r in scored) / n, 1)
            if n and all("repair_seconds" in r for r in scored) else None,
        }

    # ---- experiments ----------------------------------------------------

    def register(self, results_path: Path, settings: dict | None = None, note: str = "") -> dict:
        """Record one scored run. Returns the stored record."""
        results_path = Path(results_path)
        summary = self.summarize(self.read_rows(results_path))
        created = _now()
        exp_id = "__".join([
            created.replace("-", "").replace(":", "").replace("T", "-").rstrip("Z"),
            summary["prompt_version"], _safe(summary["model"]),
            *([_safe("agent-" + summary["agent"])] if summary["agent"] else []),
            *([_safe(summary["repair"])] if summary["repair"] else []), summary["split"],
        ])
        base, n = exp_id, 2
        while (self.experiments_dir / f"{exp_id}.json").exists():  # never overwrite a record
            exp_id, n = f"{base}-{n}", n + 1
        record = {
            "experiment_id": exp_id,
            "created_at": created,
            **summary,
            "dataset_sha": self.dataset_sha(),
            "prompt_sha": self.prompt_sha(summary["prompt_version"]),
            "settings": settings,
            "results_file": str(results_path.resolve().relative_to(self.root))
            if results_path.resolve().is_relative_to(self.root) else str(results_path),
            "results_sha": _sha1_text(results_path),
            "note": note,
        }
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        (self.experiments_dir / f"{exp_id}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        return record

    def load(self, ref: str | Path) -> dict:
        """Load an experiment by id or by path to its JSON file."""
        path = Path(ref)
        if not path.exists():
            path = self.experiments_dir / f"{ref}.json"
        if not path.exists():
            raise RegistryError(f"no experiment {ref!r}")
        return json.loads(path.read_text(encoding="utf-8"))

    def experiments(self) -> list[dict]:
        if not self.experiments_dir.exists():
            return []
        return sorted(
            (json.loads(p.read_text(encoding="utf-8")) for p in self.experiments_dir.glob("*.json")),
            key=lambda r: r["created_at"],
        )

    # ---- accepted version: promote / rollback ---------------------------

    # Two tracks, each with its own accepted version and history:
    #   "api"    what the API serves: generator only, judged on the FIRST run.
    #            registry/current.json + prompts/CURRENT (read by A's GitHub Action).
    #   "repair" the offline repair loop, judged on the result AFTER repairs.
    #            registry/current-repair.json
    @staticmethod
    def track_of(record: dict) -> str:
        return "repair" if record.get("repair") else "api"

    def current_file(self, track: str = "api") -> Path:
        return self.current_json if track == "api" else self.dir / f"current-{track}.json"

    def current(self, track: str = "api") -> dict | None:
        path = self.current_file(track)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def history(self) -> list[dict]:
        if not self.history_jsonl.exists():
            return []
        return [json.loads(l) for l in self.history_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

    def _accepted_stack(self, track: str = "api") -> list[str]:
        """Replay one track's history: promote pushes an experiment id, rollback pops one."""
        stack: list[str] = []
        for h in self.history():
            if h.get("track", "api") != track:
                continue
            if h["action"] == "promote":
                stack.append(h["experiment_id"])
            elif h["action"] == "rollback" and stack:
                stack.pop()
        return stack

    def _make_current(self, record: dict, action: str, reason: str, extra: dict | None = None) -> None:
        track = self.track_of(record)
        current = {k: record.get(k) for k in CURRENT_KEYS}
        path = self.current_file(track)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        if track == "api":  # prompts/CURRENT is what the API's generator uses
            (self.prompts_dir / "CURRENT").write_text(record["prompt_version"] + "\n", encoding="utf-8")
        entry = {
            "at": _now(), "action": action, "track": track, "experiment_id": record["experiment_id"],
            "prompt_version": record["prompt_version"], "model": record["model"],
            "lint_pass_rate": record["lint_pass_rate"], "reason": reason, **(extra or {}),
        }
        with self.history_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def promote(self, record: dict, reason: str = "passed gate") -> None:
        """Make an experiment the accepted version. Call through gate/, not directly."""
        if (self.current(self.track_of(record)) or {}).get("experiment_id") == record["experiment_id"]:
            return  # already accepted; a second history entry would break rollback
        self._make_current(record, "promote", reason)

    def rollback(self, reason: str = "manual rollback", track: str = "api") -> dict:
        """Go back to the previously accepted version of a track. Returns its record."""
        stack = self._accepted_stack(track)
        if len(stack) < 2:
            raise RegistryError("nothing to roll back to: fewer than two versions were ever accepted")
        dropped = stack.pop()
        previous = self.load(stack[-1])
        self._make_current(previous, "rollback", reason, {"rolled_back": dropped})
        return previous
