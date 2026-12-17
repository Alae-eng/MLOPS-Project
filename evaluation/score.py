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


def code_version():
    """The git commit the code was at, and whether files differed from it.

    Recorded in every row so an accepted version can be checked out and re-run
    exactly (registry/ and gate/ use it). Results/registry folders are ignored:
    the scorer itself writes there.
    """
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--", ".", ":!evaluation/results",
                                 ":!registry", ":!prompts/CURRENT"], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        return {"code_sha": None, "code_dirty": None}
    return {"code_sha": sha, "code_dirty": bool(status.strip())}


def agent_name():
    """Label of Member B's repo agent, recorded in each row when --agent is used."""
    import agent
    return f"{agent.AGENT_PROMPT_VERSION}/{agent.AGENT_MODEL}"


def score_repo_with_repair(repo, generator, keep_dir, out_dir, use_agent, row):
    """--repair: Member B's LangGraph loop generates, runs in Docker, and repairs.

    run_ok keeps its meaning (the FIRST run, before any repair), so first-run scores
    stay comparable with every other run; repaired_ok is the result after repairs.
    """
    from agent.repair import repair
    start = time.time()
    try:
        with checkout(repo["url"], repo["commit"], keep_dir=keep_dir) as path:
            if not keep_dir:
                shutil.rmtree(path / ".github" / "workflows", ignore_errors=True)
            if use_agent:
                from agent import run_agent
                row["detected"] = run_agent(path)["detected"]
            else:
                row["detected"] = detect(path)
            prepared = time.time() - start          # clone + detect (+ agent)
            result = repair(repo, path, row["detected"])
    except (subprocess.SubprocessError, OSError) as exc:
        row["error"] = f"checkout: {str(exc)[:200]}"
        return row
    except Exception as exc:              # Docker / Ollama problem
        row["error"] = f"repair: {type(exc).__name__}: {str(exc)[:200]}"
        return row

    wf_file = out_dir / f"{safe(repo['full_name'])}.yml"
    wf_file.write_text(result["first_workflow"] or "", encoding="utf-8")
    (out_dir / f"{safe(repo['full_name'])}.repaired.yml").write_text(result["workflow"] or "", encoding="utf-8")
    row["lint_errors"] = lint(wf_file)
    row["lint_ok"] = not row["lint_errors"]
    row["retries"] = (result["first_gen"] or {}).get("retries")
    row["run_ok"], row["run_reason"] = result["first_run_ok"], result["first_run_reason"]
    row.update(repaired_ok=result["run_ok"], repaired_reason=result["run_reason"], repairs=result["repairs"],
               repair_fixes=result["fixes"], repair_rejected=result["rejected"], repair_trace=result["trace"])
    # Same meaning as without --repair: preparing the repo + generating the first file.
    # The Docker runs and repairs are counted separately in repair_seconds.
    row["seconds"] = round(prepared + ((result["first_gen"] or {}).get("seconds") or 0), 1)
    row["repair_seconds"] = round(time.time() - start, 1)
    return row


def score_repo(repo, generator, keep_dir, out_dir, run=False, use_agent=False, use_repair=False):
    row = {"repo": repo["full_name"], "split": repo["split"], "lint_ok": None, "retries": None,
           "run_ok": None, "seconds": None, "prompt_version": generator.PROMPT_VERSION,
           "model": generator.MODEL, "agent": agent_name() if use_agent else None,
           "lint_errors": [], "detected": None, "error": None}
    if use_repair:
        from agent.repair import MAX_REPAIRS, REPAIR_VERSION
        row["repair"] = f"{REPAIR_VERSION}/max{MAX_REPAIRS}"
        return score_repo_with_repair(repo, generator, keep_dir, out_dir, use_agent, row)
    start = time.time()
    try:
        with checkout(repo["url"], repo["commit"], keep_dir=keep_dir) as path:
            if not keep_dir:
                # a kept clone is reused, so it is not modified; the detectors never
                # read .github/ and the generator only sees the detected dict anyway
                shutil.rmtree(path / ".github" / "workflows", ignore_errors=True)
            if use_agent:
                # The agent reads the repo too (it can't see .github/), so it must
                # run while the checkout exists. Its result replaces detect().
                from agent import run_agent
                try:
                    found = run_agent(path)
                except Exception as exc:  # infrastructure problem (e.g. LLM server down)
                    row["error"] = f"agent: {type(exc).__name__}: {str(exc)[:200]}"
                    return row
                row["detected"] = found["detected"]
                row["agent_facts"] = found["facts"]
                row["agent_rejected"] = len(found["rejected"])
                row["agent_seconds"] = found["seconds"]
            else:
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
    p.add_argument("--agent", action="store_true",
                   help="complete the detector dict with Member B's repo agent (agent/); needs Ollama")
    p.add_argument("--repair", action="store_true",
                   help="run each workflow and let Member B's repair agent fix failures (implies --run; "
                        "needs Docker, Ollama and requirements-agent.txt). run_ok stays the first run.")
    args = p.parse_args()
    if args.repair and args.generator != "generator":
        p.error("--repair works with Member B's generator: add --generator generator")

    find_actionlint()  # fail early with a clear message
    generator = importlib.import_module(args.generator)
    repos = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.split != "all":
        repos = [r for r in repos if r["split"] == args.split]
    repos = repos[:args.limit] if args.limit else repos

    agent_part = f"__agent-{safe(agent_name())}" if args.agent else ""
    if args.repair:
        from agent.repair import MAX_REPAIRS, REPAIR_VERSION
        agent_part += f"__{safe(REPAIR_VERSION)}-max{MAX_REPAIRS}"
    run_name = f"{safe(generator.PROMPT_VERSION)}__{safe(generator.MODEL)}{agent_part}__{args.split}"
    out_dir = RESULTS / "workflows" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    results_file = RESULTS / f"{run_name}.jsonl"

    code = code_version()
    # exact model file (a tag can be re-pulled); the stub generator has none
    code["model_digest"] = generator.model_digest() if hasattr(generator, "model_digest") else None
    if code["code_dirty"]:
        print("warning: uncommitted code changes: the gate will not accept these results "
              "(commit first, then score)", flush=True)
    rows = []
    for i, repo in enumerate(repos, 1):
        row = score_repo(repo, generator, CLONES if args.keep_clones else None, out_dir, args.run, args.agent,
                         args.repair)
        row.update(code)
        rows.append(row)
        status = "ERROR " + row["error"] if row["error"] else ("lint ok" if row["lint_ok"] else
                                                               f"lint FAILED: {row['lint_errors'][0]}")
        if args.repair and not row["error"]:
            status += (f" | first run_ok={row['run_ok']} -> after {row['repairs']} repairs: {row['repaired_ok']} "
                       f"{row['repaired_reason'] or ''}")
        elif args.run and not row["error"]:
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
