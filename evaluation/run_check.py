"""run_ok: does the generated workflow actually work?  (execution-based evaluation)

lint_ok says the file is *written* correctly; run_ok says it *works*: we execute the
workflow's steps on the repo, like GitHub would, and check that install + tests pass.

For one repo:
  1. read the generated workflow and pick the job that runs the tests
  2. start a NEW container from our runner image (runner.Dockerfile), built on the
     official python:<version> image (python-version from the workflow's setup-python step)
  3. inside it: clone the repo at the pinned commit (actions/checkout)
  4. run the job's steps in order, with bash -e like GitHub's default shell
  5. run_ok = True only if every step exits 0; otherwise the reason says which step failed
  6. the container is removed (--rm): every repo starts from zero, like a GitHub runner

Two ways to use it:
    python -m evaluation.score --split dev --run                                   # score + run
    python -m evaluation.run_check evaluation/results/v1__qwen2.5-coder-3b__dev.jsonl  # run only

The second one fills run_ok in an existing results file from its saved workflows, so
the LLM does not have to be run again (e.g. on files Member B generated).

Like a GitHub runner: a normal user "runner" with passwordless sudo, pip works without
sudo, git/gcc/make are present (see runner.Dockerfile).

Downloads (pip/uv caches) are shared between containers through the Docker volume
"runok-cache". This only saves time: the packages installed are exactly the same.

Known differences from a real GitHub runner (documented, same for every generator):
  * Debian (python:<version> image) instead of ubuntu-latest; no systemd (systemctl)
  * astral-sh/setup-uv, snok/install-poetry, pdm-project/setup-pdm are replaced by
    `pip install uv|poetry|pdm`; other actions (cache, upload...) are skipped and noted
  * only the first value of each matrix entry is used
"""
import argparse
import base64
import hashlib
import json
import re
import shlex
import subprocess
import time
import uuid
from pathlib import Path

import yaml

from evaluation.ci_facts import runners

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "evaluation" / ".runok_cache"

DOCKERFILE = Path(__file__).resolve().parent / "runner.Dockerfile"
REPO_DIR = "/home/runner/work/repo"

# 20 min per repo (clone + install + tests). 10 min cut off ML repos that download
# PyTorch; GitHub's own job limit is 6 h, but we have to run ~40 repos on one PC.
TIMEOUT_SECONDS = 1200
DEFAULT_PYTHON = "3.12"        # actions/setup-python without a version uses the runner's python
LOG_TAIL_LINES = 60
# Target: GitHub's standard runner for public repos (4 CPUs, 16 GB), which CT
# uses; there the limits are exactly 4 CPUs / 6 GiB. On a smaller machine they are
# capped by what the Docker daemon has (Docker refuses --cpus above its CPU count),
# and memory keeps 25% free for the host (Ollama, the scorer). See docker_limits().
TARGET_CPUS = 4
TARGET_MEMORY_BYTES = 6 * 1024 ** 3
HOST_MEMORY_SHARE = 0.75
DOWNLOAD_CACHE = ["-v", "runok-cache:/cache"]   # shared pip/uv download cache (speed only)
ENV = {"CI": "true", "GITHUB_ACTIONS": "true", "PIP_DISABLE_PIP_VERSION_CHECK": "1",
       "DEBIAN_FRONTEND": "noninteractive", "PIP_CACHE_DIR": "/cache/pip", "UV_CACHE_DIR": "/cache/uv"}

# actions that install a tool: replaced by the equivalent pip command
TOOL_ACTIONS = {"astral-sh/setup-uv": "pip install uv",
                "snok/install-poetry": "pip install poetry",
                "pdm-project/setup-pdm": "pip install pdm"}
EXPR = re.compile(r"\$\{\{\s*(.*?)\s*\}\}")


class RunInfraError(RuntimeError):
    """Docker itself is not working. Not the generator's fault."""


# ---------------------------------------------------------------- 1. workflow -> plan

def _first(value):
    return value[0] if isinstance(value, list) and value else value


def combinations(matrix, limit=256):
    """The jobs GitHub starts for a matrix, in order (each one a dict of values).

    Product of the list keys, minus `exclude` entries; an `include` entry is merged into
    the combinations it matches, or added as an extra job when it matches none.
    """
    if not isinstance(matrix, dict):
        return [{}]
    keys = [k for k in matrix if k not in ("include", "exclude")]
    combos = [{}]
    for k in keys:
        values = matrix[k] if isinstance(matrix[k], list) else [matrix[k]]
        combos = [{**c, k: v} for c in combos for v in values][:limit]
    excludes = [e for e in matrix.get("exclude") or [] if isinstance(e, dict)]
    combos = [c for c in combos if not any(all(c.get(k) == v for k, v in e.items()) for e in excludes)]
    if not keys:
        combos = []
    for entry in [e for e in matrix.get("include") or [] if isinstance(e, dict)]:
        matched = [c for c in combos if all(c[k] == v for k, v in entry.items() if k in keys)
                   and any(k in keys for k in entry)]
        for c in matched:
            c.update({k: v for k, v in entry.items() if k not in keys})
        if not matched:
            combos.append(dict(entry))
    return combos or [{}]


def first_combination(matrix):
    return combinations(matrix)[0]


# values GitHub provides that matter for a Linux runner on a push
CONTEXT = {"runner.os": "Linux", "runner.temp": "/tmp", "github.workspace": REPO_DIR,
           "github.event_name": "push"}


def _lookup(expr, combo):
    """Value of `matrix.a.b` (dotted path into the combination) or a CONTEXT name."""
    if expr in CONTEXT:
        return CONTEXT[expr]
    parts = expr.split(".")
    if parts[0] != "matrix":
        return None
    value = combo
    for part in parts[1:]:
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return None if isinstance(value, (dict, list)) else value


_TOKEN = re.compile(r"\s+|'(?:[^']|'')*'|==|!=|&&|\|\||!|\(|\)|[A-Za-z_][\w.-]*(?:\(\))?|\d+(?:\.\d+)?|.")
_STATUS = {"success()": True, "always()": True, "failure()": False, "cancelled()": False}


def condition(expr, combo):
    """Evaluate a step's `if:` for this combination: True, False, or None (cannot tell).

    Supports what CI files use for test steps: ==, !=, &&, ||, !, parentheses, strings,
    matrix.*, runner.os, github.event_name, success()/always()/failure()/cancelled().
    Comparisons ignore case, like GitHub's.
    """
    expr = EXPR.sub(lambda m: m.group(1), str(expr)).strip()
    out = []
    for tok in _TOKEN.findall(expr):
        if tok.isspace():
            continue
        if tok in ("==", "!=", "(", ")"):
            out.append(tok)
        elif tok in ("&&", "||", "!"):
            out.append({"&&": " and ", "||": " or ", "!": " not "}[tok])
        elif tok.startswith("'"):
            out.append(repr(tok[1:-1].replace("''", "'").lower()))
        elif tok in _STATUS:
            out.append(str(_STATUS[tok]))
        elif tok in ("true", "false"):
            out.append(str(tok == "true"))
        elif re.fullmatch(r"\d+(\.\d+)?", tok):
            out.append(repr(tok))
        else:
            value = _lookup(tok, combo)
            if value is None:
                return None                      # unknown name or function: cannot tell
            out.append(repr(str(value).lower()))
    try:
        # only the tokens above can reach eval: no names, no calls, no builtins
        return bool(eval("".join(out) or "True", {"__builtins__": {}}, {}))
    except Exception:
        return None


def _substitute(text, combo, notes):
    """Replace ${{ matrix.x }} / ${{ runner.os }}...; any other expression becomes ''."""
    def sub(m):
        value = _lookup(m.group(1), combo)
        if value is not None:
            return str(value)
        notes.append(f"expression ${{{{ {m.group(1)} }}}} replaced by ''")
        return ""
    return EXPR.sub(sub, str(text))


def _env(mapping, matrix, notes):
    if not isinstance(mapping, dict):
        return {}
    return {str(k): _substitute(v, matrix, notes) for k, v in mapping.items()}


def image_for(version):
    """python-version value -> docker image, or None if we cannot map it."""
    v = str(version).strip()
    if re.fullmatch(r"3(\.\d+){0,2}", v):
        return f"python:{v}"
    if re.fullmatch(r"3\.x", v):
        return "python:3"
    return None


def plan(text):
    """Turn a workflow into what we will execute.

    Returns {"image", "steps": [{"name","kind","script","env","cwd"}], "notes", "problem"}.
    problem is set (and run_ok will be False) when the workflow cannot be executed.
    kind is "test" if a line calls a test runner, otherwise "install" (setup/install steps).
    """
    result = {"image": None, "steps": [], "notes": [], "problem": None}
    notes = result["notes"]
    try:
        wf = yaml.load(text, Loader=yaml.BaseLoader)   # strings only: 3.10 stays "3.10"
    except yaml.YAMLError as exc:
        result["problem"] = f"unparseable: {str(exc).splitlines()[0]}"
        return result
    jobs = wf.get("jobs") if isinstance(wf, dict) else None
    if not isinstance(jobs, dict) or not jobs:
        result["problem"] = "unparseable: no jobs"
        return result

    def step_runs(step, combo):
        return condition(step["if"], combo) is not False if "if" in step else True

    def test_combo(job):
        """First matrix combination in which a test step of this job runs, or None."""
        if not isinstance(job, dict):
            return None
        strategy = job.get("strategy") if isinstance(job.get("strategy"), dict) else {}
        for combo in combinations(strategy.get("matrix")):
            if any(runners(line) for st in job.get("steps") or [] if isinstance(st, dict)
                   and step_runs(st, combo) for line in _substitute(st.get("run", ""), combo, []).splitlines()):
                return combo
        return None

    found = [(name, test_combo(job)) for name, job in jobs.items()]
    found = [(name, combo) for name, combo in found if combo is not None]
    if not found:
        result["problem"] = "no_test_step: no step runs pytest/unittest/tox/nox"
        return result
    job_name, matrix = found[0]
    notes += [f"job '{n}' not run (only the first test job is executed)" for n in jobs if n != job_name]
    job = jobs[job_name]
    if matrix:
        notes.append(f"matrix combination run: {json.dumps(matrix)}")
    base_env = {**_env(wf.get("env"), matrix, notes), **_env(job.get("env"), matrix, notes)}
    job_cwd = ((job.get("defaults") or {}).get("run") or {}).get("working-directory", "") \
        if isinstance(job.get("defaults"), dict) else ""

    version = None
    for i, step in enumerate(job.get("steps") or []):
        if not isinstance(step, dict):
            continue
        # unnamed steps are labelled like GitHub does: "Run <first line>"
        name = step.get("name") or step.get("uses") or \
            f"Run {str(step.get('run', '')).strip().splitlines()[0] if step.get('run') else i + 1}"
        if "if" in step:
            verdict = condition(step["if"], matrix)
            if verdict is False:
                continue                               # GitHub would skip this step too
            if verdict is None:
                notes.append(f"condition of step '{name}' not understood, step run: {step['if']}")
        if "uses" in step:
            action = str(step["uses"]).split("@")[0]
            with_ = step.get("with") if isinstance(step.get("with"), dict) else {}
            if action == "actions/checkout":
                continue                               # the clone is done before the steps
            if action == "actions/setup-python":
                if version is None:
                    if "python-version" not in with_:
                        notes.append(f"setup-python without python-version: {DEFAULT_PYTHON} used")
                    version = _substitute(with_.get("python-version", DEFAULT_PYTHON), matrix, notes)
                continue
            if action in TOOL_ACTIONS:
                result["steps"].append({"name": name, "kind": "install", "script": TOOL_ACTIONS[action],
                                        "env": base_env, "cwd": job_cwd})
                continue
            notes.append(f"action {step['uses']} skipped")
            continue
        if "run" in step:
            script = _substitute(step["run"], matrix, notes)
            kind = "test" if any(runners(line) for line in script.splitlines()) else "install"
            result["steps"].append({
                "name": str(name), "kind": kind, "script": script,
                "env": {**base_env, **_env(step.get("env"), matrix, notes)},
                "cwd": _substitute(step.get("working-directory", job_cwd), matrix, notes)})

    version = version or DEFAULT_PYTHON
    result["image"] = image_for(version)
    if result["image"] is None:
        result["problem"] = f"python_unavailable: python-version {version!r} cannot be mapped to an image"
    return result


# ---------------------------------------------------------------- 2. plan -> bash script

def build_script(url, commit, steps):
    """One bash script: clone, then each step in its own `bash -e` (GitHub's default shell).

    Markers (##runok ...) let us tell which step failed from the output.
    """
    q = shlex.quote
    lines = ["exec 2>&1", "echo '##runok clone start'",
             f"git init -q {REPO_DIR} && cd {REPO_DIR} && git fetch -q --depth 1 {q(url)} {q(commit)} "
             f"&& git checkout -q FETCH_HEAD",
             "rc=$?; echo \"##runok clone exit $rc\"; [ $rc -eq 0 ] || exit 0"]
    # GitHub gives every step files to pass values to the next steps: a line "DIR" in
    # $GITHUB_PATH is added to PATH, a line "KEY=value" in $GITHUB_ENV becomes a variable.
    lines += [f"export GITHUB_WORKSPACE={REPO_DIR} GITHUB_ENV=/tmp/gh/env GITHUB_PATH=/tmp/gh/path "
              "GITHUB_OUTPUT=/tmp/gh/output GITHUB_STEP_SUMMARY=/tmp/gh/summary",
              "mkdir -p /tmp/gh && touch /tmp/gh/env /tmp/gh/path /tmp/gh/output /tmp/gh/summary",
              'load_gh() { while IFS= read -r p; do [ -n "$p" ] && PATH="$p:$PATH"; done < "$GITHUB_PATH"; '
              'export PATH; while IFS= read -r l; do case "$l" in *=*) export "${l%%=*}=${l#*=}";; esac; '
              'done < "$GITHUB_ENV"; }']
    for i, step in enumerate(steps):
        exports = "".join(f"export {k}={q(v)}; " for k, v in step["env"].items()
                          if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k))
        cwd = q(f"{REPO_DIR}/" + step["cwd"].strip("/")) if step["cwd"] else REPO_DIR
        lines += [f"echo '##runok step {i} start'",
                  f"( load_gh; cd {cwd} && {exports}bash -e -c {q(step['script'])} ) < /dev/null",
                  f"rc=$?; echo \"##runok step {i} exit $rc\"; [ $rc -eq 0 ] || exit 0"]
    lines.append("echo '##runok done'")
    return "\n".join(lines) + "\n"


def read_markers(output, steps):
    """(run_ok, reason) from the ##runok markers in the container output."""
    exits = dict(re.findall(r"^##runok (clone|step \d+) exit (\d+)", output, re.M))
    if exits.get("clone", "0") != "0":
        return False, "clone_failed"
    for i, step in enumerate(steps):
        rc = exits.get(f"step {i}")
        if rc is None:
            break
        if rc != "0":
            return False, f"{step['kind']}_failed: step '{step['name']}' exited {rc}"
    if re.search(r"^##runok done", output, re.M):
        return True, None
    return None, None   # stopped without a marker: caller decides (timeout / infra)


# ---------------------------------------------------------------- 3. docker

def _docker(args, timeout=None):
    try:
        return subprocess.run(["docker", *args], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
    except FileNotFoundError as exc:
        raise RunInfraError("docker is not installed or not on PATH") from exc


_limits = None


def docker_limits() -> list[str]:
    """--cpus/--memory for each run: the targets, capped by the Docker daemon's resources."""
    global _limits
    if _limits is None:
        try:
            out = subprocess.run(["docker", "info", "--format", "{{.NCPU}} {{.MemTotal}}"],
                                 capture_output=True, text=True, timeout=60, check=True).stdout.split()
            ncpu, mem = int(out[0]), int(out[1])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:
            raise RunInfraError(f"docker info failed: {e}") from e
        _limits = limits_for(ncpu, mem)
    return _limits


def limits_for(ncpu: int, mem_bytes: int) -> list[str]:
    cpus = min(TARGET_CPUS, ncpu)
    memory = min(TARGET_MEMORY_BYTES, int(mem_bytes * HOST_MEMORY_SHARE))
    return ["--cpus", str(cpus), "--memory", f"{memory // 1024 ** 2}m"]


def runner_image(base):
    """Build (once) our runner image on top of python:<version>; returns its tag.

    None if the base tag does not exist (e.g. the workflow asks for a wrong version).
    The tag contains a hash of runner.Dockerfile, so editing it rebuilds the images.
    """
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    version = base.split(":", 1)[1]
    tag = f"runok-runner:py{version}-{hashlib.sha1(dockerfile.encode()).hexdigest()[:8]}"
    if _docker(["image", "inspect", tag]).returncode == 0:
        return tag
    try:
        proc = subprocess.run(["docker", "build", "-q", "-t", tag, "--build-arg", f"PY={version}", "-"],
                              input=dockerfile, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=1800)
    except FileNotFoundError as exc:
        raise RunInfraError("docker is not installed or not on PATH") from exc
    if proc.returncode == 0:
        return tag
    if re.search(r"not found|manifest unknown|does not exist", proc.stderr, re.I):
        return None
    raise RunInfraError(f"building {tag} failed: {proc.stderr.strip()[-300:]}")


def _tail(text, n=LOG_TAIL_LINES):
    return "\n".join(text.splitlines()[-n:])


def run_workflow(text, url, commit, log_file=None, use_cache=True):
    """Execute one workflow on one repo. Returns {"run_ok","run_reason","run_seconds","run_notes"}."""
    p = plan(text)
    out = {"run_ok": False, "run_reason": p["problem"], "run_seconds": 0.0, "run_notes": p["notes"]}
    if p["problem"]:
        return out

    script = build_script(url, commit, p["steps"])
    key = hashlib.sha1(json.dumps([url, commit, p["image"], script, TIMEOUT_SECONDS, docker_limits(),
                                   ENV, DOCKERFILE.read_text(encoding="utf-8")]).encode()).hexdigest()
    cache_file = CACHE / f"{key}.json"
    if use_cache and cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if log_file:
            Path(log_file).write_text(cached.pop("log", ""), encoding="utf-8")
        cached.pop("log", None)
        return {**cached, "run_notes": p["notes"] + ["result reused from cache (same commands)"]}

    image = runner_image(p["image"])
    if image is None:
        out["run_reason"] = f"python_unavailable: image {p['image']} does not exist"
        return out

    name = f"runok-{uuid.uuid4().hex[:12]}"
    env_args = [a for k, v in ENV.items() for a in ("-e", f"{k}={v}")]
    encoded = base64.b64encode(script.encode()).decode()
    cmd = ["run", "--rm", "--name", name, *docker_limits(), *DOWNLOAD_CACHE, *env_args,
           "-e", f"RUNOK_SCRIPT={encoded}",
           image, "bash", "-c", 'echo "$RUNOK_SCRIPT" | base64 -d > /tmp/runok.sh && bash /tmp/runok.sh']
    start = time.time()
    # Popen, not subprocess.run: on timeout we must stop the *container* first; killing only
    # the docker client leaves the container running and the output pipe open (on Windows
    # subprocess.run then waits for it, which made a 600 s limit last 1484 s).
    proc = subprocess.Popen(["docker", *cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    try:
        output, _ = proc.communicate(timeout=TIMEOUT_SECONDS)
        timed_out = False
    except subprocess.TimeoutExpired:
        _docker(["kill", name], timeout=60)
        output, _ = proc.communicate()
        timed_out = True
    out["run_seconds"] = round(time.time() - start, 1)

    ok, reason = read_markers(output, p["steps"])
    if ok is None:
        if timed_out:
            ok, reason = False, f"timeout: still running after {TIMEOUT_SECONDS}s"
        else:
            raise RunInfraError(f"container stopped without a result (exit {proc.returncode}): "
                                f"{_tail(output, 5)}")
    out.update(run_ok=ok, run_reason=reason)
    log = _tail(output, 400)
    if log_file:
        Path(log_file).write_text(log, encoding="utf-8")
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps({k: v for k, v in out.items() if k != "run_notes"} | {"log": log}),
                          encoding="utf-8")
    return out


def check(wf_file, repo, use_cache=True):
    """run_workflow for a saved workflow file; a Docker problem gives run_ok=None, not False."""
    try:
        return run_workflow(Path(wf_file).read_text(encoding="utf-8"), repo["url"], repo["commit"],
                            Path(wf_file).with_suffix(".log"), use_cache=use_cache)
    except RunInfraError as exc:
        return {"run_ok": None, "run_reason": f"infra: {str(exc)[:300]}", "run_seconds": None,
                "run_notes": []}


# ---------------------------------------------------------------- 4. fill an existing results file

def main():
    from evaluation.score import RESULTS, safe
    from evaluation.summarize import summarize

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results_file", type=Path, help="a scorer .jsonl; its workflows/<name>/ folder is used")
    p.add_argument("--dataset", type=Path, default=ROOT / "dataset" / "repos.json")
    p.add_argument("--no-cache", action="store_true", help="run again even if the same commands ran before")
    args = p.parse_args()

    repos = {r["full_name"]: r for r in json.loads(args.dataset.read_text(encoding="utf-8"))}
    rows = [json.loads(l) for l in args.results_file.read_text(encoding="utf-8").splitlines() if l]
    wf_dir = RESULTS / "workflows" / args.results_file.stem
    for i, row in enumerate(rows, 1):
        wf_file = wf_dir / f"{safe(row['repo'])}.yml"
        if row["error"] or not wf_file.exists():
            print(f"[{i}/{len(rows)}] {row['repo']}: skipped (no generated workflow)")
            continue
        row.update(check(wf_file, repos[row["repo"]], use_cache=not args.no_cache))
        print(f"[{i}/{len(rows)}] {row['repo']}: run_ok={row['run_ok']} "
              f"{row['run_reason'] or ''} ({row['run_seconds']}s)", flush=True)
        args.results_file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                     encoding="utf-8")
    print(json.dumps(summarize(args.results_file, args.dataset), indent=2))


if __name__ == "__main__":
    main()
