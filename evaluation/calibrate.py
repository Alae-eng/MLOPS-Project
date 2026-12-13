"""Calibrate the run_ok container: can it run each repo's REAL CI?

    python -m evaluation.calibrate --split dev

The real CI (original_workflow in repos.json) passed on GitHub at the pinned commit:
that is how the commit was chosen. So it is a known-good answer. We run it in our
container with exactly the same code as a generated workflow (run_check.run_workflow):

  real CI passes here  -> our container can judge this repo
  real CI fails here   -> our container cannot judge it (GitHub could run it, we cannot:
                          missing systemd, hardware, a step we cannot translate, ...)

summarize.py then reports two numbers:
  run_pass_rate              all repos (strict)
  run_pass_rate_calibrated   only repos our container can judge: every failure counted
                             there is the generated workflow's fault
and lists the repos left out, with the reason. Nothing is hidden.

Professional names: reference (oracle) run, validation of the evaluation environment.
"""
import argparse
import json
import subprocess
from pathlib import Path

from evaluation.checkout import checkout
from evaluation.run_check import RunInfraError, run_workflow
from evaluation.summarize import dataset_sha

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "evaluation" / "results"
CLONES = ROOT / "evaluation" / ".clones"


def calibration_file(split):
    return RESULTS / f"calibration_{split}.json"


def load(split, dataset):
    """{repo: {...}} for this split, or {} if there is none for this exact dataset."""
    path = calibration_file(split)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["repos"] if data.get("dataset_sha") == dataset_sha(dataset) else {}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["dev", "final", "all"], default="dev")
    p.add_argument("--dataset", type=Path, default=ROOT / "dataset" / "repos.json")
    args = p.parse_args()

    repos = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.split != "all":
        repos = [r for r in repos if r["split"] == args.split]
    log_dir = RESULTS / "calibration" / args.split
    log_dir.mkdir(parents=True, exist_ok=True)
    out_file = calibration_file(args.split)
    results = {}

    for i, repo in enumerate(repos, 1):
        name = repo["full_name"]
        try:
            # the clone is only used to read the real workflow file; the run itself
            # clones again inside the container, exactly like for a generated workflow
            with checkout(repo["url"], repo["commit"], keep_dir=CLONES) as path:
                text = (path / repo["original_workflow"]).read_text(encoding="utf-8")
            res = run_workflow(text, repo["url"], repo["commit"], log_dir / f"{name.replace('/', '__')}.log")
            entry = {"reference_ok": res["run_ok"], "reason": res["run_reason"],
                     "seconds": res["run_seconds"], "notes": res["run_notes"],
                     "workflow": repo["original_workflow"]}
        except (subprocess.SubprocessError, OSError) as exc:
            entry = {"reference_ok": None, "reason": f"checkout: {str(exc)[:200]}"}
        except RunInfraError as exc:
            entry = {"reference_ok": None, "reason": f"infra: {str(exc)[:200]}"}
        results[name] = entry
        print(f"[{i}/{len(repos)}] {name}: reference_ok={entry['reference_ok']} {entry['reason'] or ''} "
              f"({entry.get('seconds')}s)", flush=True)
        out_file.write_text(json.dumps({"split": args.split, "dataset_sha": dataset_sha(args.dataset),
                                        "repos": results}, indent=2), encoding="utf-8")

    ok = sum(1 for e in results.values() if e["reference_ok"])
    print(f"\nOur container can judge {ok}/{len(results)} repos. Saved: {out_file}")


if __name__ == "__main__":
    main()
