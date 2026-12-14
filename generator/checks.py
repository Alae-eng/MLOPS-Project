"""Checks run on every model answer, before it is accepted.

clean_output()  strips code fences and chatter around the YAML
pin_actions()   forces allowed actions to the pinned version
validate()      returns a list of problems in plain English (empty = OK);
                the list is sent back to the model on a retry
run_actionlint() optional: runs the actionlint binary if it is installed
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess

import yaml

# Latest majors, checked with `git ls-remote --tags` on 2026-12-11.
ALLOWED_ACTIONS = {
    "actions/checkout": "v7",
    "actions/setup-python": "v7",
}

_FENCE_LINE_RE = re.compile(r"^\s*```")
_TOP_KEY_RE = re.compile(r"""^(["']?[\w-]+["']?)\s*:""")
_INSTALL_RE = re.compile(
    r"\b(pip3? install|python3? -m pip install|poetry install|uv sync|uv pip install|pdm install|"
    r"pipenv install|conda install|apt(-get)? install)\b")
_PIP_UPGRADE_RE = re.compile(r"pip install (--upgrade|-U) pip\s*$")  # harmless, models love it
_USES_RE = re.compile(r"""(uses:\s*)(["']?)([^\s"'@#]+)(?:@([^\s"'#]+))?\2""")


def clean_output(raw: str) -> str:
    """Return just the YAML from a model answer.

    Removes ``` fence lines, any prose before the first top-level key, and any
    prose after the YAML (a line at column 0 that is not a key or a comment).
    """
    lines = [l for l in raw.replace("\r\n", "\n").split("\n") if not _FENCE_LINE_RE.match(l)]

    start = next((i for i, l in enumerate(lines) if _TOP_KEY_RE.match(l)), None)
    if start is None:
        return "\n".join(lines).strip() + "\n"

    kept = []
    for line in lines[start:]:
        at_col0 = line[:1] not in ("", " ", "\t")
        if at_col0 and not (_TOP_KEY_RE.match(line) or line.startswith("#")):
            break  # trailing explanation
        kept.append(line)
    return "\n".join(kept).strip() + "\n"


def pin_actions(text: str) -> str:
    """Rewrite `uses: actions/checkout@<anything>` to the pinned version.

    Actions not in ALLOWED_ACTIONS are left alone; validate() reports them.
    """
    def sub(m: re.Match) -> str:
        prefix, _quote, name, _version = m.groups()
        if name in ALLOWED_ACTIONS:
            return f"{prefix}{name}@{ALLOWED_ACTIONS[name]}"
        return m.group(0)

    return _USES_RE.sub(sub, text)


def _triggers(doc: dict):
    # PyYAML reads the bare key `on` as the boolean True.
    return doc.get("on", doc.get(True))


def _trigger_names(on) -> set[str]:
    if isinstance(on, str):
        return {on}
    if isinstance(on, list):
        return {str(x) for x in on}
    if isinstance(on, dict):
        return {str(k) for k in on}
    return set()


def validate(text: str, facts: dict) -> list[str]:
    """Check a cleaned, pinned workflow against the rules and the repo facts.

    `facts` is the dict built by generate._facts(): it holds the exact
    commands the workflow must run and the Python version.
    """
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as e:
        return [f"The file is not valid YAML: {str(e).splitlines()[0]}"]
    if not isinstance(doc, dict):
        return ["The file must be a YAML mapping with `on:` and `jobs:` keys."]

    errors: list[str] = []

    names = _trigger_names(_triggers(doc))
    if not ({"push", "pull_request"} <= names):
        errors.append("The workflow must trigger on both push and pull_request: `on: [push, pull_request]`.")

    jobs = doc.get("jobs")
    if not isinstance(jobs, dict) or not jobs:
        errors.append("The workflow must have a `jobs:` section with at least one job.")
        return errors

    run_texts: list[str] = []
    saw_setup_python = False

    for job_id, job in jobs.items():
        if not isinstance(job, dict):
            errors.append(f"Job `{job_id}` must be a mapping.")
            continue
        if "ubuntu" not in str(job.get("runs-on", "")):
            errors.append(f"Job `{job_id}` must use `runs-on: ubuntu-latest`.")
        if "services" in job or "container" in job:
            errors.append(f"Job `{job_id}` must not use services or container.")

        matrix = (job.get("strategy") or {}).get("matrix") or {}
        if isinstance(matrix, dict):
            for key, values in matrix.items():
                if isinstance(values, list) and any(isinstance(v, float) for v in values):
                    errors.append(
                        f"Matrix `{key}` in job `{job_id}` has unquoted versions; "
                        "quote them, e.g. [\"3.10\", \"3.11\"], or 3.10 becomes 3.1."
                    )

        steps = job.get("steps")
        if not isinstance(steps, list) or not steps:
            errors.append(f"Job `{job_id}` must have a non-empty `steps:` list.")
            continue

        for step in steps:
            if not isinstance(step, dict) or not ({"uses", "run"} & step.keys()):
                errors.append(f"Every step in job `{job_id}` needs `uses:` or `run:`.")
                continue
            if "run" in step:
                run_texts.append(str(step["run"]))
            if "uses" in step:
                name = str(step["uses"]).split("@")[0]
                if name not in ALLOWED_ACTIONS:
                    allowed = ", ".join(f"{a}@{v}" for a, v in ALLOWED_ACTIONS.items())
                    errors.append(f"Action `{step['uses']}` is not allowed. Only use: {allowed}.")
                if name == "actions/setup-python":
                    saw_setup_python = True
                    version = (step.get("with") or {}).get("python-version")
                    if isinstance(version, float):
                        errors.append(
                            f"python-version must be a quoted string: python-version: \"{facts['python_version']}\"."
                        )

    if not saw_setup_python:
        errors.append(
            f"Add a step `uses: actions/setup-python@v7` with python-version: \"{facts['python_version']}\"."
        )
    elif facts["python_version"] not in text:
        errors.append(f"Use Python {facts['python_version']}: python-version: \"{facts['python_version']}\".")

    all_runs = "\n".join(run_texts)
    for cmd in facts["required_commands"]:
        if cmd not in all_runs:
            errors.append(f"Missing step: add `run: {cmd}` exactly as written.")

    # v3+: an install command nobody asked for (e.g. `pip install -r requirements.txt` in a
    # repo without that file) makes the CI fail before the tests even start.
    if facts.get("strict_installs"):
        # Each command alone on its line: `uv sync && uv run pytest` hides the test step
        # from tools that read the workflow (and the prompt asks for one step each).
        lines = {l.strip() for t in run_texts for l in t.splitlines()}
        for cmd in facts["required_commands"]:
            if cmd != "docker build" and cmd in all_runs and cmd not in lines:
                errors.append(f"Put `{cmd}` alone in its own run: step, not joined with other commands.")
        for line in (l.strip() for t in run_texts for l in t.splitlines()):
            if (_INSTALL_RE.search(line) and not _PIP_UPGRADE_RE.search(line)
                    and not any(line in c or c in line for c in facts["required_commands"])):
                errors.append(f"Remove the step `{line}`: only run the install commands from the list.")

    # Environment variables (from the agent): set at workflow, job or step level, same value.
    env: dict[str, str] = {}
    scopes = [doc.get("env")] + [j.get("env") for j in jobs.values() if isinstance(j, dict)] + [
        s.get("env") for j in jobs.values() if isinstance(j, dict)
        for s in (j.get("steps") or []) if isinstance(s, dict)]
    for scope in scopes:
        if isinstance(scope, dict):
            env.update({str(k): str(v) for k, v in scope.items()})
    for name, value in facts.get("env_vars", {}).items():
        if env.get(name) != value:
            errors.append(f'The test job needs an env: block with {name}: "{value}" exactly.')

    if re.search(r"secrets\.(?!GITHUB_TOKEN\b)", text):
        errors.append("Do not use secrets.")

    return errors


def find_actionlint() -> str | None:
    return os.environ.get("ACTIONLINT") or shutil.which("actionlint")


def run_actionlint(text: str, binary: str | None = None) -> list[str] | None:
    """Return actionlint's messages ([] = clean), or None if it isn't installed."""
    binary = binary or find_actionlint()
    if not binary:
        return None
    proc = subprocess.run(
        [binary, "-oneline", "-no-color", "-"],
        input=text, capture_output=True, text=True, timeout=60,
    )
    if proc.returncode == 0:
        return []
    if proc.returncode == 1:  # 1 = problems found in the file
        # "<stdin>:12:9: message [rule]" -> "line 12: message [rule]"
        out = []
        for line in proc.stdout.splitlines():
            m = re.match(r"^<stdin>:(\d+):\d+:\s*(.*)$", line)
            out.append(f"line {m.group(1)}: {m.group(2)}" if m else line)
        return out
    raise RuntimeError(f"actionlint failed (exit {proc.returncode}): {proc.stderr.strip()}")
