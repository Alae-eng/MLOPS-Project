"""The scorer: run the whole pipeline on every exam repo and write one row per repo.

Run from the project root:
    python -m evaluation.score --split dev                          # template baseline
    python -m evaluation.score --split dev --generator generator    # Member B's generator
    python -m evaluation.score --split dev --limit 3 --keep-clones  # quick try

For each repo:
  1. check out the pinned commit (shallow)
  2. delete .github/workflows (the answer key must not be visible)
  3. detect(repo)                -> detected dict          (detectors/)
  4. generate(detected)          -> (workflow text, retries) (generator module)
  5. actionlint on the result    -> lint_ok
  6. with --run: execute the workflow in a fresh Docker container -> run_ok  (run_check.py)
  7. write one row; the generated file is saved for inspection; the clone is deleted
Then summarize.py turns the rows into percentages.
"""
import argparse
import importlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

from detectors import detect
from evaluation.checkout import checkout
from evaluation.lint import find_actionlint, lint
from evaluation import run_check
from evaluation.summarize import summarize

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "evaluation" / "results"
CLONES = ROOT / "evaluation" / ".clones"


def safe(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(name))


def score_repo(repo, generator, keep_dir, out_dir, run=False):
    row = {"repo": repo["full_name"], "split": repo["split"], "lint_ok": None, "retries": None,
           "run_ok": None, "seconds": None, "prompt_version": generator.PROMPT_VERSION,
           "model": generator.MODEL, "lint_errors": [], "detected": None, "error": None}
    start = time.time()
    try:
        with checkout(repo["url"], repo["commit"], keep_dir=keep_dir) as path:
            if not keep_dir:
                # a kept clone is reused, so it is not modified; the detectors never
                # read .github/ and the generator only sees the detected dict anyway
                shutil.rmtree(path / ".github" / "workflows", ignore_errors=True)
            row["detected"] = detect(path)
    except (subprocess.SubprocessError, OSError) as exc:
        row["error"] = f"checkout: {str(exc)[:200]}"
        return row

    try:
        text, retries = generator.generate(row["detected"])
    except Exception as exc:          # infrastructure problem (e.g. LLM server down)
        row["error"] = f"generator: {type(exc).__name__}: {str(exc)[:200]}"
        return row
    row["retries"] = retries

    wf_file = out_dir / f"{safe(repo['full_name'])}.yml"
    wf_file.write_text(text, encoding="utf-8")
    row["lint_errors"] = lint(wf_file)
    row["lint_ok"] = not row["lint_errors"]
    row["seconds"] = round(time.time() - start, 1)   # generation time; run time is run_seconds
    if run:
        row.update(run_check.check(wf_file, repo))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["dev", "final", "all"], default="dev")
    p.add_argument("--generator", default="evaluation.stub_generator",
                   help="module with generate(), PROMPT_VERSION and MODEL (B's: 'generator')")
    p.add_argument("--dataset", type=Path, default=ROOT / "dataset" / "repos.json")
    p.add_argument("--limit", type=int, help="only the first N repos (quick tries)")
    p.add_argument("--keep-clones", action="store_true", help=f"reuse checkouts in {CLONES}")
    p.add_argument("--run", action="store_true",
                   help="also execute each workflow in Docker (run_ok); slow, minutes per repo")
    args = p.parse_args()

    find_actionlint()  # fail early with a clear message
    generator = importlib.import_module(args.generator)
    repos = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.split != "all":
        repos = [r for r in repos if r["split"] == args.split]
    repos = repos[:args.limit] if args.limit else repos

    run_name = f"{safe(generator.PROMPT_VERSION)}__{safe(generator.MODEL)}__{args.split}"
    out_dir = RESULTS / "workflows" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    results_file = RESULTS / f"{run_name}.jsonl"

    rows = []
    for i, repo in enumerate(repos, 1):
        row = score_repo(repo, generator, CLONES if args.keep_clones else None, out_dir, args.run)
        rows.append(row)
        status = "ERROR " + row["error"] if row["error"] else ("lint ok" if row["lint_ok"] else
                                                               f"lint FAILED: {row['lint_errors'][0]}")
        if args.run and not row["error"]:
            status += f" | run_ok={row['run_ok']} {row['run_reason'] or ''} ({row['run_seconds']}s)"
        print(f"[{i}/{len(repos)}] {repo['full_name']}: {status}", flush=True)
        # write after every repo, so a crash keeps the rows done so far
        results_file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                encoding="utf-8")

    summary = summarize(results_file, args.dataset)
    print("\n=== summary ===")
    print(json.dumps(summary, indent=2))
    print(f"Rows: {results_file}\nGenerated workflows: {out_dir}")


if __name__ == "__main__":
    main()
