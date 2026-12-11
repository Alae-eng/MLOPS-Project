"""Measure the detectors against the real CI of each dataset repo.

Run from the project root:
    python -m evaluation.check_detectors --split dev            # tune rules on dev only
    python -m evaluation.check_detectors --split final          # report the honest number
    python -m evaluation.check_detectors --split dev --keep-clones   # reuse clones between runs

For each repo: check out the pinned commit, run the detectors on the project files,
read the repo's test workflows, and compare kinds of answers (see ci_facts.py):
  runner_ok  : the detected test runner is one the real CI uses
  install_ok : the detected install style is one the real CI uses
  version_ok : the detected Python version is one the real CI tests with
A value of null means "cannot be judged" (e.g. the real CI names no Python version).
"""
import argparse
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

from detectors import detect_with_reasons
from evaluation.checkout import checkout
from evaluation.ci_facts import install_styles, runners, workflow_facts

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "evaluation" / "results"
CLONES = ROOT / "evaluation" / ".clones"


def compare(detected, facts):
    det_runner = runners(detected["test_command"] or "")
    det_styles = install_styles(detected["install_command"] or "")

    runner_ok = bool(det_runner & facts["runners"]) if facts["runners"] else None
    if not facts["install_styles"] and not det_styles:
        install_ok = True          # both say: nothing of the project needs installing
    else:
        install_ok = bool(det_styles & facts["install_styles"])
    version_ok = (detected["version"] in facts["versions"]) if facts["versions"] else None
    return runner_ok, install_ok, version_ok


def check_repo(repo, keep_dir):
    with checkout(repo["url"], repo["commit"], keep_dir=keep_dir) as path:
        # read the answer key first; the detectors never look at .github/
        facts = {"runners": set(), "install_styles": set(), "versions": set()}
        for wf_path in repo.get("test_workflows") or [repo["original_workflow"]]:
            f = path / wf_path
            if f.is_file():
                for key, values in workflow_facts(f.read_text(encoding="utf-8", errors="replace")).items():
                    facts[key] |= values
        detected, reasons = detect_with_reasons(path)

    runner_ok, install_ok, version_ok = compare(detected, facts)
    return {
        "repo": repo["full_name"],
        "split": repo["split"],
        "runner_ok": runner_ok,
        "install_ok": install_ok,
        "version_ok": version_ok,
        "detected": detected,
        "reasons": reasons,
        "original": {k: sorted(v) for k, v in facts.items()},
    }


def rate(rows, key):
    judged = [r[key] for r in rows if r.get(key) is not None]
    return {"ok": sum(judged), "judged": len(judged),
            "percent": round(100 * sum(judged) / len(judged), 1) if judged else None}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["dev", "final", "all"], default="dev")
    p.add_argument("--dataset", type=Path, default=ROOT / "dataset" / "repos.json")
    p.add_argument("--keep-clones", action="store_true", help=f"keep checkouts in {CLONES}")
    args = p.parse_args()

    repos = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.split != "all":
        repos = [r for r in repos if r["split"] == args.split]
    keep_dir = CLONES if args.keep_clones else None

    rows, errors = [], Counter()
    for i, repo in enumerate(repos, 1):
        start = time.time()
        try:
            row = check_repo(repo, keep_dir)
        except (subprocess.SubprocessError, OSError) as exc:
            errors[type(exc).__name__] += 1
            print(f"[{i}/{len(repos)}] {repo['full_name']}: ERROR {str(exc)[:120]}", flush=True)
            continue
        row["seconds"] = round(time.time() - start, 1)
        rows.append(row)
        marks = " ".join(f"{k[:-3]}={'-' if row[k] is None else 'ok' if row[k] else 'NO'}"
                         for k in ("runner_ok", "install_ok", "version_ok"))
        print(f"[{i}/{len(repos)}] {repo['full_name']}: {marks}", flush=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"detector_check_{args.split}.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    summary = {
        "split": args.split,
        "repos": len(repos),
        "checked": len(rows),
        "errors": dict(errors),
        "runner": rate(rows, "runner_ok"),
        "install": rate(rows, "install_ok"),
        "version": rate(rows, "version_ok"),
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== summary ===")
    print(json.dumps(summary, indent=2))
    print(f"Rows: {out}")


if __name__ == "__main__":
    main()
