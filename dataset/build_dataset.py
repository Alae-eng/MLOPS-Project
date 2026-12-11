"""Build dataset/repos.json: public repos whose original CI is a trustworthy answer key.

Run from the project root:
    python dataset/build_dataset.py --target 60        # search GitHub for new repos
    python dataset/build_dataset.py --from-existing    # re-check the repos already in repos.json

For each candidate repo the script keeps it only if it has a GitHub Actions workflow that
  - triggers on push / pull_request and actually runs tests,
  - needs no extra secrets, no service containers, and runs on Linux only,
  - had a successful run on the default branch recently, and
  - still looked the same (and passed the same checks) at the commit that run tested.
The commit of that successful run is pinned, so the benchmark never changes silently.
When several workflows qualify, the one that runs the most test steps is the answer key
(see "choosing the answer key" below).
"""
import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from github_client import GitHubClient

# ---- settings you may want to change --------------------------------------
LANGUAGES = ["python"]
TARGET_PER_LANGUAGE = 60
STAR_RANGES = ["stars:100..300", "stars:300..1000", "stars:1000..5000"]  # variety, not only famous repos
MAX_PAGES_PER_QUERY = 3          # 100 results per page; search is capped at 1000 results anyway
PUSHED_WITHIN_DAYS = 180
MAX_RUN_AGE_DAYS = 180
MAX_REPO_SIZE_KB = 100_000       # skip huge repos (slow to clone)
MAX_WORKFLOW_FILES = 100         # safety cap; 10 was too low (pythainlp's unittest.yml is its 14th file)
EXCLUDED_FILE = Path(__file__).parent / "excluded.json"   # manual review: {"owner/repo": "reason"}
DEV_PERCENT = 40                 # ~40% of repos go to the development split (prompt tuning)

TEST_PATTERNS = {
    "python": r"\b(pytest|py\.test|unittest|tox|nox)\b",
    "javascript": r"\b(npm (run )?test|yarn (run )?test|pnpm (run )?test|jest|vitest|mocha)\b",
    "typescript": r"\b(npm (run )?test|yarn (run )?test|pnpm (run )?test|jest|vitest|mocha)\b",
    "go": r"\bgo test\b",
    "rust": r"\bcargo test\b",
    "java": r"\b(mvn|gradle|gradlew)\b.*\btest\b",
}

# Order matters: when a repo has several workflow files, the reason that got
# furthest through the checks is reported for that repo.
STAGES = [
    "no_workflows", "workflow_unreadable", "no_trigger", "no_test_command",
    "uses_secrets", "uses_services", "non_ubuntu_runner",
    "no_successful_run", "stale_run", "changed_since_run",
]
STAGE_RANK = {name: i for i, name in enumerate(STAGES)}


# ---- filters ---------------------------------------------------------------
# The workflow file is parsed as YAML, so each check looks at the right place
# (the trigger list, the run: commands, runs-on:) and comments are ignored.

def load_workflow(text):
    """Parse workflow YAML. Return a dict with a jobs: mapping, or None."""
    try:
        wf = yaml.safe_load(text)
    except yaml.YAMLError:
        return None
    if not isinstance(wf, dict) or not isinstance(wf.get("jobs"), dict):
        return None
    return wf


def triggers(wf):
    """Event names under on:, which may be a string, a list or a mapping."""
    # PyYAML follows YAML 1.1, where a bare `on` means True, so the key `on:`
    # comes back as the boolean True.
    on = wf.get("on", wf.get(True))
    if isinstance(on, str):
        return {on}
    if isinstance(on, (list, dict)):
        return set(on)
    return set()


def strings_in(value):
    """Every string value inside a parsed YAML value."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from strings_in(v)
    elif isinstance(value, list):
        for v in value:
            yield from strings_in(v)


def run_commands(job):
    """The shell commands of a job's run: steps."""
    steps = job.get("steps") or []
    return [s["run"] for s in steps if isinstance(s, dict) and isinstance(s.get("run"), str)]


def runner_names(job):
    """runs-on values, plus matrix values, since runs-on is often ${{ matrix.os }}."""
    strategy = job.get("strategy")
    matrix = strategy.get("matrix") if isinstance(strategy, dict) else None
    return list(strings_in(job.get("runs-on"))) + list(strings_in(matrix))


def check_workflow_text(text, language, allow_secrets=False, allow_services=False,
                        allow_non_ubuntu=False):
    """Return None if the workflow is acceptable, else a reject-reason string."""
    wf = load_workflow(text)
    if wf is None:
        return "workflow_unreadable"
    jobs = [j for j in wf["jobs"].values() if isinstance(j, dict)]

    if not triggers(wf) & {"push", "pull_request"}:
        return "no_trigger"

    commands = "\n".join(cmd for job in jobs for cmd in run_commands(job))
    if not re.search(TEST_PATTERNS.get(language, r"\btest\b"), commands):
        return "no_test_command"

    if not allow_secrets:
        used = set()
        for s in strings_in(wf):
            used |= set(re.findall(r"secrets\.([A-Za-z0-9_]+)", s))
        if used - {"GITHUB_TOKEN"}:
            return "uses_secrets"

    if not allow_services and any("services" in job for job in jobs):
        return "uses_services"

    if not allow_non_ubuntu:
        names = " ".join(n for job in jobs for n in runner_names(job)).lower()
        if re.search(r"self-hosted|windows|macos", names):
            return "non_ubuntu_runner"
    return None


def split_for(url):
    """Stable dev/final split: depends only on the URL, not on the rest of the list."""
    bucket = int(hashlib.sha1(url.encode()).hexdigest(), 16) % 100
    return "dev" if bucket < DEV_PERCENT else "final"


def parse_time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


# ---- choosing the answer key ---------------------------------------------------
# A repo often splits its CI into several files (tests, release, docs, bots).
# Our generator is asked for one thing: a workflow that runs the test suite on
# push / pull_request. So:
#   1. a "test workflow" is any file that triggers on push/PR and runs the tests;
#      all of them are stored in test_workflows (the answer-key set);
#   2. the other files (release, docs, bots...) go to other_workflows, for information;
#   3. the MAIN test workflow is the one that does the most testing (see rank_key);
#   4. the repo is kept only if that main workflow passes every filter and has a
#      recent green run. If the main CI needs Windows or secrets, the repo is out
#      of scope: a side workflow (docs check, changelog check) is not a fair answer key.
NOT_A_TEST_WORKFLOW = {"workflow_unreadable", "no_trigger", "no_test_command"}


def matrix_size(job):
    """How many copies of a job its strategy.matrix runs (1 when there is no matrix)."""
    strategy = job.get("strategy")
    matrix = strategy.get("matrix") if isinstance(strategy, dict) else None
    if not isinstance(matrix, dict):
        return 1
    size = 1
    for key, values in matrix.items():
        if key not in ("include", "exclude") and isinstance(values, list):
            size *= max(len(values), 1)
    size += len(matrix.get("include") or []) if isinstance(matrix.get("include"), list) else 0
    size -= len(matrix.get("exclude") or []) if isinstance(matrix.get("exclude"), list) else 0
    return max(size, 1)


def count_test_steps(wf, language):
    """Amount of testing: run: steps that call the test runner, times the job's matrix size.

    A single pytest step run on 3 OSes x 4 Python versions tests more than 3 steps run once.
    """
    pattern = TEST_PATTERNS.get(language, r"\btest\b")
    return sum(matrix_size(job) for job in wf["jobs"].values() if isinstance(job, dict)
               for cmd in run_commands(job) if re.search(pattern, cmd))


def rank_key(info):
    """Higher is better: 1) runs the most test steps, 2) triggers on both push and PR,
    3) passes our filters (only decides between two equally "main" workflows).

    Remaining ties keep the alphabetically first file name (files are visited in
    name order and max() keeps the first best), so the choice never changes.
    """
    return (info["test_steps"], info["push_and_pr"], info["reason"] is None)


# ---- per-repo evaluation -----------------------------------------------------
def inspect_workflow(client, item, wf_file, language, opts):
    """Read one workflow file and describe it. Cheap: one API call, usually cached."""
    info = {"path": wf_file["path"], "name": wf_file["name"],
            "reason": None, "test_steps": 0, "push_and_pr": False}
    status, text = client.get_text(
        f"/repos/{item['full_name']}/contents/{wf_file['path']}", {"ref": item["default_branch"]})
    if status != 200 or not text:
        info["reason"] = "workflow_unreadable"
        return info
    wf = load_workflow(text)
    if wf:
        info["test_steps"] = count_test_steps(wf, language)
        info["push_and_pr"] = {"push", "pull_request"} <= triggers(wf)
    info["reason"] = check_workflow_text(text, language, **opts)
    return info


def pin_green_run(client, item, info, language, opts):
    """Return (reject_reason, None) or (None, commit of a recent green run of this workflow)."""
    full_name, branch = item["full_name"], item["default_branch"]
    status, data = client.get_json(
        f"/repos/{full_name}/actions/workflows/{info['name']}/runs",
        {"branch": branch, "status": "success", "per_page": 1},
    )
    runs = (data or {}).get("workflow_runs", []) if status == 200 else []
    if not runs:
        return "no_successful_run", None
    run = runs[0]
    age = datetime.now(timezone.utc) - parse_time(run["created_at"])
    if age > timedelta(days=MAX_RUN_AGE_DAYS):
        return "stale_run", None

    # the file at the tested commit must pass the same checks as today's file
    sha = run["head_sha"]
    status, text_at_sha = client.get_text(
        f"/repos/{full_name}/contents/{info['path']}", {"ref": sha})
    if status != 200 or not text_at_sha or check_workflow_text(text_at_sha, language, **opts):
        return "changed_since_run", None
    return None, sha


def evaluate_repo(client, item, language, opts):
    full_name, branch = item["full_name"], item["default_branch"]
    status, listing = client.get_json(
        f"/repos/{full_name}/contents/.github/workflows", {"ref": branch}
    )
    if status != 200 or not isinstance(listing, list):
        return None, "no_workflows"
    files = sorted(
        (f for f in listing if f.get("type") == "file" and f["name"].endswith((".yml", ".yaml"))),
        key=lambda f: f["name"],
    )[:MAX_WORKFLOW_FILES]
    if not files:
        return None, "no_workflows"

    infos = [inspect_workflow(client, item, f, language, opts) for f in files]
    tests = [i for i in infos if i["reason"] not in NOT_A_TEST_WORKFLOW]
    if not tests:
        return None, max((i["reason"] for i in infos), key=STAGE_RANK.get)

    main = max(tests, key=rank_key)
    if main["reason"]:
        return None, main["reason"]          # the main test CI is out of scope
    reason, commit = pin_green_run(client, item, main, language, opts)
    if reason:
        return None, reason

    record = {
        "url": item["html_url"],
        "commit": commit,
        "language": language,
        "split": split_for(item["html_url"]),
        "original_workflow": main["path"],
        "test_workflows": [i["path"] for i in tests],
        "other_workflows": [i["path"] for i in infos if i not in tests],
        "full_name": full_name,
        "default_branch": branch,
        "stars": item["stargazers_count"],
    }
    return record, None


# ---- candidate search ----------------------------------------------------------
def candidates(client, language, stars, pushed_after):
    query = (f"language:{language} {stars} pushed:>{pushed_after} "
             f"archived:false fork:false size:<{MAX_REPO_SIZE_KB}")
    for page in range(1, MAX_PAGES_PER_QUERY + 1):
        status, data = client.get_json(
            "/search/repositories",
            {"q": query, "sort": "updated", "order": "desc", "per_page": 100, "page": page},
        )
        if status != 200:
            sys.exit(f"Search failed with HTTP {status}. Check your token and the query: {query}")
        items = data.get("items", [])
        yield from items
        if len(items) < 100:
            return


# ---- main ------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--languages", nargs="+", default=LANGUAGES)
    p.add_argument("--target", type=int, default=TARGET_PER_LANGUAGE, help="repos to keep per language")
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "repos.json")
    p.add_argument("--allow-secrets", action="store_true", help="do not reject workflows using secrets")
    p.add_argument("--allow-services", action="store_true", help="do not reject workflows using services:")
    p.add_argument("--allow-non-ubuntu", action="store_true", help="do not reject Windows/macOS/self-hosted")
    p.add_argument("--from-existing", action="store_true",
                   help="re-check the repos already in --out instead of searching GitHub again "
                        "(search results change every day, this keeps the same repo list)")
    return p.parse_args()


def existing_items(path):
    """Turn the records of an existing repos.json back into search-like items."""
    for r in json.loads(path.read_text(encoding="utf-8")):
        yield r["language"], {
            "full_name": r["full_name"],
            "default_branch": r["default_branch"],
            "html_url": r["url"],
            "stargazers_count": r.get("stars"),
        }


def main():
    args = parse_args()
    opts = {
        "allow_secrets": args.allow_secrets,
        "allow_services": args.allow_services,
        "allow_non_ubuntu": args.allow_non_ubuntu,
    }
    client = GitHubClient()
    pushed_after = (datetime.now(timezone.utc) - timedelta(days=PUSHED_WITHIN_DAYS)).date().isoformat()

    records, rejections, seen = [], Counter(), set()
    excluded = json.loads(EXCLUDED_FILE.read_text(encoding="utf-8")) if EXCLUDED_FILE.exists() else {}

    def consider(item, language):
        if item["full_name"] in excluded:
            rejections[(language, "excluded_by_review")] += 1
            print(f"  - {item['full_name']}: excluded by review ({excluded[item['full_name']]})", flush=True)
            return False
        record, reason = evaluate_repo(client, item, language, opts)
        if record:
            records.append(record)
            print(f"  + {item['full_name']}  ->  {record['original_workflow']}", flush=True)
        else:
            rejections[(language, reason)] += 1
            print(f"  - {item['full_name']}: {reason}", flush=True)
        return record is not None

    if args.from_existing:
        for language, item in existing_items(args.out):
            consider(item, language)
    else:
        for language in args.languages:
            quota = math.ceil(args.target / len(STAR_RANGES))
            for stars in STAR_RANGES:
                kept = 0
                for item in candidates(client, language, stars, pushed_after):
                    if kept >= quota:
                        break
                    if item["full_name"] in seen:
                        continue
                    seen.add(item["full_name"])
                    kept += consider(item, language)
                print(f"[{language}] {stars}: kept {kept}/{quota}", flush=True)

    records.sort(key=lambda r: r["url"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    by_split = Counter((r["language"], r["split"]) for r in records)
    stats = {
        "kept": len(records),
        "by_language_and_split": {f"{l}/{s}": n for (l, s), n in sorted(by_split.items())},
        "rejections": {f"{l}/{reason}": n for (l, reason), n in sorted(rejections.items())},
        "api_calls": client.api_calls,
        "cache_hits": client.cache_hits,
    }
    args.out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== summary ===")
    print(json.dumps(stats, indent=2))
    print(f"Wrote {len(records)} repos to {args.out}")


if __name__ == "__main__":
    main()
