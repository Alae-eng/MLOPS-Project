"""Turn a scorer results file into a summary (percentages), saved next to it.

    python -m evaluation.summarize evaluation/results/template-v1__none__dev.jsonl
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def dataset_sha(path):
    """Fingerprint of the exam: two scores are only comparable on the same repo list."""
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def calibrated(ran, rows, dataset):
    """run_pass_rate on the repos whose REAL CI passes in our container (see calibrate.py)."""
    from evaluation.calibrate import load      # local import: calibrate imports this module
    splits = {r["split"] for r in rows}
    calib = load(splits.pop(), dataset) if len(splits) == 1 else {}
    if not calib or not ran:
        return {"run_pass_rate_calibrated": None, "n_run_calibrated": 0, "not_judgeable": {}}
    judged = [r for r in ran if (calib.get(r["repo"]) or {}).get("reference_ok")]
    return {
        "n_run_calibrated": len(judged),
        "run_pass_rate_calibrated": round(sum(r["run_ok"] for r in judged) / len(judged), 3) if judged else None,
        # repos left out, with the reason the REAL CI failed in our container
        "not_judgeable": {r["repo"]: (calib.get(r["repo"]) or {}).get("reason", "not calibrated")
                          for r in ran if r not in judged},
    }


def summarize(results_file, dataset=ROOT / "dataset" / "repos.json"):
    rows = [json.loads(line) for line in Path(results_file).read_text(encoding="utf-8").splitlines() if line]
    scored = [r for r in rows if not r["error"]]
    n = len(scored)
    ran = [r for r in scored if r.get("run_ok") is not None]   # None = not run / Docker problem
    summary = {
        "prompt_version": rows[0]["prompt_version"] if rows else None,
        "model": rows[0]["model"] if rows else None,
        "split": ",".join(sorted({r["split"] for r in rows})),
        "n_repos": len(rows),
        "n_scored": n,
        "n_errors": len(rows) - n,
        "lint_pass_rate": round(sum(r["lint_ok"] for r in scored) / n, 3) if n else None,
        "avg_retries": round(sum(r["retries"] for r in scored) / n, 2) if n else None,
        "avg_seconds": round(sum(r["seconds"] for r in scored) / n, 1) if n else None,
        "n_run": len(ran),
        "run_pass_rate": round(sum(r["run_ok"] for r in ran) / len(ran), 3) if ran else None,
        "avg_run_seconds": round(sum(r.get("run_seconds") or 0 for r in ran) / len(ran), 1) if ran else None,
        "run_failures": {r["repo"]: r.get("run_reason") for r in scored
                         if r.get("run_ok") is False or (r.get("run_reason") or "").startswith("infra")},
        **calibrated(ran, rows, dataset),
        "dataset_sha": dataset_sha(dataset),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "failures": {r["repo"]: (r["error"] or r["lint_errors"][:3]) for r in rows
                     if r["error"] or not r["lint_ok"]},
    }
    Path(results_file).with_suffix(".summary.json").write_text(json.dumps(summary, indent=2),
                                                                encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results_file", type=Path)
    p.add_argument("--dataset", type=Path, default=ROOT / "dataset" / "repos.json")
    args = p.parse_args()
    print(json.dumps(summarize(args.results_file, args.dataset), indent=2))


if __name__ == "__main__":
    main()
