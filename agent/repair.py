"""Repair agent (agent v2): fix a generated CI after it fails, using the error log.

    result = repair(repo, repo_path, detected)
    result["first_run_ok"], result["run_ok"], result["fixes"], result["workflow"]

It is a LangGraph state graph:

    generate ──► run ──► passed, or out of attempts? ──► END
       ▲                      │ failed
       │                      ▼
     apply ◄── verify ◄── rules ──(no rule matches)──► llm ──► verify

  generate  the normal generator, from the current facts
  run       Member A's run check: the workflow really runs in Docker
  rules     known errors -> known fixes, no LLM  (libGL.so.1 -> libgl1, ...)
  llm       the 7B model reads the log, may read/search the repo, proposes ONE fix
  verify    the fix must be proven by a line of the error log, be safe, be new,
            and never drop tests (-k, --ignore, || true...): fixing CI must not
            mean skipping the tests that fail
  apply     the fix changes the facts, and the generator runs again

Scores stay honest: first_run_ok is the result before any repair.
Bad model output never raises. Docker or Ollama being down raises.
"""
from __future__ import annotations

import copy
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from generator import generate_detailed
from evaluation import run_check

from . import declared
from .loop import AGENT_MODEL, ollama_chat, tool_calls
from .tools import SCHEMAS as READ_TOOLS, RepoTools

REPAIR_VERSION = os.environ.get("REPAIR_VERSION", "repair-v4")  # v4: declared deps first, pipreqs names, 4 rounds
MAX_REPAIRS = int(os.environ.get("MAX_REPAIRS", "4"))
# No new repair round starts after this many seconds on one repo (some test suites are slow).
REPAIR_TIME_BUDGET = int(os.environ.get("REPAIR_TIME_BUDGET", "2400"))
LLM_STEPS = 6

FIX_TYPES = ("add_system_package", "add_install", "set_test_command", "set_install_command",
             "add_env_var", "add_setup_step", "remove_system_package", "remove_install_package")
# Fix types the LLM may propose (removing a package is left to the rules).
LLM_FIX_TYPES = FIX_TYPES[:6]


class State(TypedDict, total=False):
    repo: dict             # {"url", "commit", "full_name"}
    repo_path: str
    detected: dict         # the facts the generator works from (changed by fixes)
    workflow: str
    gen: dict              # generator result of the latest generation
    first_gen: dict        # generator result of the first generation (first-run score)
    run_ok: bool
    run_reason: str
    log: str
    first_run_ok: bool
    first_run_reason: str
    first_workflow: str
    repairs: int
    proposal: dict | None  # the fix being considered
    fixes: list            # applied fixes
    rejected: list         # proposed fixes that failed verify
    tried: list            # keys of fixes already tried (never twice)
    trace: list            # one line per step, for the report
    started: float         # time.time() at the start (for the time budget)


# ---------------------------------------------------------------- rules: known error -> fix

# Python module name -> pip package name, when they differ.
PIP_NAMES = {"yaml": "pyyaml", "cv2": "opencv-python-headless", "PIL": "pillow", "sklearn": "scikit-learn",
             "bs4": "beautifulsoup4", "dateutil": "python-dateutil", "dotenv": "python-dotenv",
             "jwt": "pyjwt", "magic": "python-magic", "attr": "attrs", "google.protobuf": "protobuf"}


def _load_pip_names() -> dict[str, str]:
    """pipreqs' import -> PyPI table (agent/data/pip_names.txt), then our overrides on top."""
    table = {}
    path = Path(__file__).resolve().parent / "data" / "pip_names.txt"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#") and ":" in line:
            module, package = line.split(":", 1)
            table[module.strip()] = package.strip()
    return table | PIP_NAMES   # ours win: e.g. cv2 -> the headless build, no libGL needed


ALL_PIP_NAMES = _load_pip_names()
# Packages that must compile against system libraries; their ready-built wheels install anywhere.
PREFER_BINARY = {"psycopg2": "psycopg2-binary", "psycopg": "psycopg[binary]"}
# Shared library -> Ubuntu package.
APT_FOR_LIB = {"libGL.so.1": "libgl1", "libglib-2.0.so.0": "libglib2.0-0", "libgomp.so.1": "libgomp1",
               "libsndfile.so.1": "libsndfile1", "libEGL.so.1": "libegl1", "libX11.so.6": "libx11-6",
               "libxcb.so.1": "libxcb1", "libSM.so.6": "libsm6", "libXext.so.6": "libxext6",
               "libXrender.so.1": "libxrender1", "libzbar.so.0": "libzbar0", "libmagic.so.1": "libmagic1",
               "libportaudio.so.2": "libportaudio2", "libGLU.so.1": "libglu1-mesa"}
APT_FOR_COMMAND = {"ffmpeg": "ffmpeg", "git-lfs": "git-lfs", "make": "make", "redis-server": "redis-server",
                   "pandoc": "pandoc", "graphviz": "graphviz", "dot": "graphviz", "xvfb-run": "xvfb"}

_NO_MODULE = re.compile(r"No module named '?([A-Za-z_][\w.]*)'?")
_NO_LIB = re.compile(r"(lib[\w.+-]+\.so(?:\.\d+)*): cannot open shared object file")
_NO_CMD = re.compile(r"(?:^|\s)([\w.+-]+): (?:command )?not found|FileNotFoundError: .*'([\w.+-]+)'")
_NOX_NO_PY = re.compile(r"Python interpreter (3\.\d+) not found")
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_NO_PIP_PACKAGE = re.compile(
    r"(?:No matching distribution found for|Could not find a version that satisfies the requirement)\s+"
    r"([A-Za-z0-9][A-Za-z0-9_.\-]*)")
_NO_APT_PACKAGE = re.compile(r"E: (?:Unable to locate package\s+|Package '?)([a-z0-9][a-z0-9+.\-]*)'?")
FFMPEG_LIBS = {"libavutil", "libavcodec", "libavformat", "libavdevice", "libavfilter", "libswscale",
               "libswresample", "libpostproc"}
_QT = re.compile(r"\b(PySide6|PyQt5|PyQt6|PySide2)\b")
_QT_DISPLAY = re.compile(r"qt\.qpa\.(xcb|plugin)[^\n]*(could not connect to display|Could not load the Qt platform plugin)[^\n]*")
# Runtime libraries Qt 6 needs on a bare Ubuntu runner (the set the Qt docs list for xcb).
QT_RUNTIME = ["libgl1", "libegl1", "libxkbcommon0", "libxkbcommon-x11-0", "libdbus-1-3", "libfontconfig1",
              "libxcb-cursor0", "libxcb-icccm4", "libxcb-keysyms1", "libxcb-shape0", "libxcb-xinerama0",
              "libxcb-image0", "libxcb-render-util0", "libxcb-randr0"]


def _project_dir_for(module: str, repo_path: str) -> str | None:
    """If `module` is the repo's own package, the folder to `pip install -e` (else None)."""
    root = Path(repo_path)
    top = module.split(".")[0]
    for pkg in sorted(root.glob(f"**/{top}/__init__.py"), key=lambda p: len(p.parts))[:5]:
        rel_parts = pkg.relative_to(root).parts
        if any(p.startswith(".") or p in {"node_modules", "venv", ".venv"} for p in rel_parts):
            continue
        for parent in [pkg.parent.parent, *pkg.parent.parent.parents]:
            if (parent / "pyproject.toml").is_file() or (parent / "setup.py").is_file():
                rel = parent.relative_to(root).as_posix()
                return "." if rel == "." else rel
            if parent == root:
                break
    return None


def apt_package_for(soname: str) -> str:
    """Ubuntu package for a shared library, by Debian's naming rule.

    libxkbcommon.so.0 -> libxkbcommon0, libdbus-1.so.3 -> libdbus-1-3 (a '-' is added
    when the name already ends with a digit). The table handles the exceptions.
    """
    if soname in APT_FOR_LIB:
        return APT_FOR_LIB[soname]
    base, _, version = soname.partition(".so")
    if base in FFMPEG_LIBS:
        # Their package names change with every FFmpeg release (libavutil57, 58, 59...)
        # and differ between Debian and Ubuntu; the ffmpeg package pulls in the right ones.
        return "ffmpeg"
    version = version.lstrip(".").split(".")[0]
    base = base.lower().replace("_", "-")
    return f"{base}-{version}" if version and base[-1].isdigit() else f"{base}{version}"


_TEST_PATH = re.compile(r"(?:^|[\s'\"(])(?:/home/runner/work/repo/)?([A-Za-z0-9_.-]+)/[\w./-]*\.py\b", re.M)


def failing_test_dirs(log: str, root: Path) -> set[str]:
    """Top-level folders of the repo that the log's file paths point into."""
    return {m.group(1) for m in _TEST_PATH.finditer(log)
            if m.group(1) not in {"usr", "home", "tmp", ".venv", "site-packages"} and (root / m.group(1)).is_dir()}


def missing_modules_fix(log: str, state: State) -> dict | None:
    """ONE fix installing EVERY missing module the log names.

    A test run lists all its missing modules at once; installing them one per
    repair round wastes the rounds. For each module, in this order:
      1. the repo's own package           -> pip install -e <its folder>
      2. a dependency the repo DECLARES   -> its extra / group / requirements file
         (agent/declared.py): usually the real cause, test deps not installed
      3. otherwise its PyPI name          -> pipreqs' table, ready-built wheels preferred
    Anything an earlier fix already installed is skipped.
    """
    done = " ".join(state["detected"].get("extra_installs") or [])
    modules, first = [], None
    projects, names = [], []
    for m in _NO_MODULE.finditer(log):
        module = m.group(1)
        if module in modules:
            continue
        project = _project_dir_for(module, state["repo_path"])
        if project == ".":
            continue                      # the repo itself: its install command handles it
        if project:
            if f"-e {project}" not in done and project not in projects:
                projects.append(project)
                first = first or m.group(0)
            continue
        modules.append(module)
        first = first or m.group(0)

    root = Path(state["repo_path"])
    covered, picked = declared.choose(root, modules, ALL_PIP_NAMES, focus=failing_test_dirs(log, root))
    for module in modules:
        if module in covered:
            continue
        top = module.split(".")[0]
        name = ALL_PIP_NAMES.get(module, ALL_PIP_NAMES.get(top, top))
        name = PREFER_BINARY.get(name, name)
        if name not in names:
            names.append(name)

    parts = declared.install_parts(picked, also_dirs=projects) + names
    parts = [x for x in parts if f" {x}" not in f" {done}"]   # already installed by an earlier fix
    if not parts:
        return None
    return {"type": "add_install", "value": "pip install " + " ".join(parts), "evidence": first}


def rule_fixes(log: str, state: State) -> list[dict]:
    """All fixes the rules can derive from a log, most specific first."""
    detected, fixes = state["detected"], []
    # A package an earlier fix added doesn't exist here: take it out again (self-correction).
    for m in _NO_APT_PACKAGE.finditer(log):
        if m.group(1) in (detected.get("system_packages") or []):
            fixes.append({"type": "remove_system_package", "value": m.group(1), "evidence": m.group(0)})
    m = _QT_DISPLAY.search(log)
    if m:
        fixes.append({"type": "add_env_var", "value": "QT_QPA_PLATFORM=offscreen", "evidence": m.group(0)})
    for m in _NO_LIB.finditer(log):
        if _QT.search(log) and not set(QT_RUNTIME) <= set(detected.get("system_packages") or []):
            # A Qt app misses its runtime libraries one by one: install the known set at once.
            fixes.append({"type": "add_system_package", "value": " ".join(QT_RUNTIME), "evidence": m.group(0)})
        fixes.append({"type": "add_system_package", "value": apt_package_for(m.group(1)), "evidence": m.group(0)})
    # A pip package from an earlier fix doesn't exist: take it out again (self-correction).
    for m in _NO_PIP_PACKAGE.finditer(log):
        name = m.group(1)
        if any(name in c.split() for c in detected.get("extra_installs") or []):
            fixes.append({"type": "remove_install_package", "value": name, "evidence": m.group(0)})
    missing = missing_modules_fix(log, state)
    if missing:
        fixes.append(missing)
    for m in _NO_CMD.finditer(log):
        cmd = m.group(1) or m.group(2)
        if cmd in APT_FOR_COMMAND:
            fixes.append({"type": "add_system_package", "value": APT_FOR_COMMAND[cmd], "evidence": m.group(0).strip()})
    m = _NOX_NO_PY.search(log)
    test = str(detected.get("test_command") or "")
    if m and test.startswith("nox") and "--python" not in test:
        version = str(detected.get("version") or "3.12")
        fixes.append({"type": "set_test_command", "value": f"{test} --python {version}", "evidence": m.group(0)})
    return fixes


# ---------------------------------------------------------------- verify / apply

_DROPS_TESTS = re.compile(r"\|\|\s*(true|:|exit 0)|;\s*(true|exit 0)\b|\s-k\s|--ignore|--deselect|"
                          r"-m\s+['\"]?not\b|--exitfirst|\bcontinue-on-error\b|--co\b|--collect-only", re.I)
_DANGEROUS = re.compile(r"\brm\s+-rf\b|\|\s*(ba)?sh\b|\bcurl\b|\bwget\b|\$\{\{\s*secrets|\bsudo\s+(?!apt-get\b)", re.I)
_PACKAGE = re.compile(r"^[a-z0-9][a-z0-9+.\-]*$")
_ENV = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")


def _key(fix: dict) -> str:
    return f"{fix.get('type')}:{str(fix.get('value')).strip()}"


def check_fix(fix: dict, state: State) -> str | None:
    """Why a proposed fix is rejected, or None if it may be applied."""
    if not isinstance(fix, dict) or fix.get("type") not in FIX_TYPES:
        return f"unknown fix type {fix.get('type') if isinstance(fix, dict) else fix!r}"
    value, evidence = str(fix.get("value") or "").strip(), " ".join(str(fix.get("evidence") or "").split())
    if not value:
        return "empty value"
    if len(evidence) < 6 or evidence.lower() not in " ".join(state["log"].split()).lower():
        return "evidence is not a line of the error log"
    if _key(fix) in state.get("tried", []):
        return "this fix was already tried"
    t = fix["type"]
    if t == "add_system_package" and not all(_PACKAGE.match(v) for v in value.split()):
        return f"{value!r} is not a package name"
    if t == "add_system_package" and fix.get("source") == "llm" and not _package_backed(value, state):
        return f"{value!r} is not named in the error log or in an apt install line of the repo"
    if t == "remove_system_package" and value not in (state["detected"].get("system_packages") or []):
        return f"{value!r} is not in the packages to install"
    if t == "remove_install_package" and not any(
            value in c.split() for c in state["detected"].get("extra_installs") or []):
        return f"{value!r} is not in the extra installs"
    if t == "add_env_var" and (not _ENV.match(value) or re.search(r"KEY|TOKEN|SECRET|PASSWORD", value.split("=")[0], re.I)):
        return "env var must be NAME=value and not a secret"
    if t in ("add_install", "set_install_command") and not re.match(
            r"^(pip3? install|python3? -m pip install|uv (sync|pip install)|poetry install|pdm install|pipenv install)\b", value):
        return "an install fix must be an install command"
    if t in ("add_install", "set_install_command", "set_test_command", "add_setup_step"):
        if _DANGEROUS.search(value):
            return "command looks dangerous"
        if _DROPS_TESTS.search(value):
            return "a fix may not skip or ignore tests"
    if t == "set_test_command" and _DROPS_TESTS.search(value):
        return "a fix may not skip or ignore tests"
    return None


def _package_backed(value: str, state: State) -> bool:
    """An LLM-proposed apt package must be named in the log or in an apt install line of the repo
    (models invent package names, e.g. `journalctl`, which is a command, not a package)."""
    log = state["log"].lower()
    tools = RepoTools(state["repo_path"]) if state.get("repo_path") else None
    for package in value.split():
        if re.search(rf"(?<![\w-]){re.escape(package.lower())}(?![\w-])", log):
            continue
        hits = tools.search(package) if tools else ""
        if not any(_APT_LINE.search(h) for h in hits.splitlines()):
            return False
    return True


_APT_LINE = re.compile(r"\bapt(-get)?\s+(-\S+\s+)*install\b", re.I)


def apply_fix(detected: dict, fix: dict) -> dict:
    d = copy.deepcopy(detected)
    t, v = fix["type"], str(fix["value"]).strip()
    if t == "add_system_package":
        current = list(d.get("system_packages") or [])
        d["system_packages"] = current + [p for p in v.split() if p not in current]
    elif t == "add_install":
        d["extra_installs"] = [*(d.get("extra_installs") or []), v]
    elif t == "set_test_command":
        d["test_command"] = v
    elif t == "set_install_command":
        d["install_command"] = v
    elif t == "add_env_var":
        name, _, val = v.partition("=")
        d["env_vars"] = {**(d.get("env_vars") or {}), name.strip(): val.strip()}
    elif t == "add_setup_step":
        d["setup_steps"] = [*(d.get("setup_steps") or []), v]
    elif t == "remove_system_package":
        d["system_packages"] = [p for p in d.get("system_packages") or [] if p != v]
    elif t == "remove_install_package":
        kept = []
        for cmd in d.get("extra_installs") or []:
            words = cmd.split()
            words = [w for i, w in enumerate(words) if w != v and not (w == "-e" and i + 1 < len(words)
                                                                        and words[i + 1] == v)]
            if len(words) > 2:            # something left besides "pip install"
                kept.append(" ".join(words))
        d["extra_installs"] = kept
    return d


# ---------------------------------------------------------------- the LLM step

PROPOSE_FIX = {"type": "function", "function": {
    "name": "propose_fix",
    "description": "Propose ONE change that fixes the CI error. Stop after calling it.",
    "parameters": {"type": "object", "properties": {
        "type": {"type": "string", "enum": list(LLM_FIX_TYPES)},
        "value": {"type": "string", "description": "One package, one command, or NAME=value."},
        "evidence": {"type": "string", "description": "The exact line of the error log that shows the problem."}},
        "required": ["type", "value", "evidence"]}}}
LLM_TOOLS = [s for s in READ_TOOLS if s["function"]["name"] != "finish"] + [PROPOSE_FIX]

LLM_PROMPT = """A GitHub Actions CI for this Python project failed. Find the cause in the log and propose ONE fix.

The CI was generated from these facts:
{facts}

It failed: {reason}
The first error in the log, then its last lines:
-----
{log}
-----

Fixes already tried (do not repeat): {tried}

Possible fixes: add_system_package (Ubuntu apt package), add_install (an extra pip install command),
set_install_command, set_test_command, add_env_var (NAME=value), add_setup_step.
You may read or search the repository first. Never skip, ignore or deselect tests: fix the cause.
Call propose_fix with the exact log line as evidence. If you cannot find a fix, answer in plain text."""


_ERROR_LINE = re.compile(r"^E\s|Error\b|error:|Traceback|not found|No such file", re.I)


def error_excerpt(log: str, before: int = 5, after: int = 20, tail: int = 25) -> str:
    """The first error with its context, then the last lines: the cause is usually at
    the FIRST error, while the end of a log is often just a list of follow-up errors."""
    lines = log.splitlines()
    first = next((i for i, l in enumerate(lines) if _ERROR_LINE.search(l)), None)
    head = lines[max(0, first - before): first + after] if first is not None else []
    end = lines[-tail:]
    if first is not None and first + after >= len(lines) - tail:
        return "\n".join(lines[max(0, first - before):])
    return "\n".join(head + (["[...]"] if head else []) + end)


def llm_fix(state: State, chat=None, log=None) -> dict | None:
    chat = chat or (lambda m, t: ollama_chat(m, t))
    log = log or (lambda _l: None)
    tools = RepoTools(state["repo_path"])
    facts = {k: v for k, v in state["detected"].items() if v not in (None, [], {})}
    messages = [{"role": "user", "content": LLM_PROMPT.format(
        facts=json.dumps(facts, indent=2), reason=state["run_reason"],
        log=error_excerpt(state["log"]),
        tried=", ".join(state.get("tried", [])) or "none")}]
    seen = set()
    for _ in range(LLM_STEPS):
        message = chat(messages, LLM_TOOLS)
        messages.append({k: message[k] for k in ("content", "tool_calls") if k in message} | {"role": "assistant"})
        calls = tool_calls(message)
        if not calls:
            return None
        for name, args in calls:
            if name == "propose_fix":
                return {"type": args.get("type"), "value": args.get("value"),
                        "evidence": args.get("evidence"), "source": "llm"}
            key = (name, json.dumps(args, sort_keys=True))
            if key in seen:
                result = "You already did exactly this. Use the log above, or propose_fix now."
            else:
                seen.add(key)
                result = tools.call(name, args)
            log(f"    llm {name}({json.dumps(args)[:60]})")
            messages.append({"role": "tool", "tool_name": name, "content": result})
    return None


# ---------------------------------------------------------------- the graph

def build_graph(*, run=None, chat=None, log=None):
    """The LangGraph graph. `run` and `chat` are replaceable for tests."""
    log = log or (lambda _l: None)

    def run_workflow(text, repo):
        if run is not None:
            return run(text, repo)
        with tempfile.TemporaryDirectory() as tmp:
            out = run_check.run_workflow(text, repo["url"], repo["commit"], log_file=Path(tmp) / "run.log")
            out["log"] = (Path(tmp) / "run.log").read_text(encoding="utf-8", errors="replace") \
                if (Path(tmp) / "run.log").exists() else ""
        return out

    def generate_node(state: State) -> State:
        gen = generate_detailed(state["detected"])
        log(f"  generate: ok={gen['ok']} retries={gen['retries']}")
        update = {"workflow": gen["text"],
                  "gen": {k: gen.get(k) for k in ("ok", "retries", "template_fallback", "seconds")}}
        if "first_gen" not in state:
            update["first_gen"] = update["gen"]
        return update

    def run_node(state: State) -> State:
        out = run_workflow(state["workflow"], state["repo"])
        log(f"  run: ok={out['run_ok']} {out.get('run_reason') or ''}")
        clean_log = _ANSI.sub("", out.get("log", ""))   # terminal colour codes confuse the model
        update = {"run_ok": out["run_ok"], "run_reason": out.get("run_reason") or "", "log": clean_log,
                  "trace": [*state.get("trace", []), f"run {state.get('repairs', 0)}: {out['run_ok']} {out.get('run_reason') or ''}"]}
        if "first_run_ok" not in state:
            update |= {"first_run_ok": out["run_ok"], "first_run_reason": out.get("run_reason") or "",
                       "first_workflow": state["workflow"]}
        return update

    def rules_node(state: State) -> State:
        for fix in rule_fixes(state["log"], state):
            if check_fix(fix, state) is None:
                log(f"  rules: {fix['type']} {fix['value']}")
                return {"proposal": {**fix, "source": "rule"}}
        return {"proposal": None}

    def llm_node(state: State) -> State:
        fix = llm_fix(state, chat=chat, log=log)
        log(f"  llm: {fix}")
        return {"proposal": fix}

    def verify_node(state: State) -> State:
        fix = state.get("proposal")
        reason = check_fix(fix, state) if fix else "no fix proposed"
        if reason:
            log(f"  verify: rejected ({reason})")
            return {"proposal": None, "rejected": [*state.get("rejected", []), {**(fix or {}), "rejected_because": reason}]}
        return {}

    def apply_node(state: State) -> State:
        fix = state["proposal"]
        log(f"  apply: {fix['type']} {fix['value']}  [{fix['source']}]")
        return {"detected": apply_fix(state["detected"], fix), "fixes": [*state.get("fixes", []), fix],
                "tried": [*state.get("tried", []), _key(fix)], "repairs": state.get("repairs", 0) + 1,
                "proposal": None}

    def after_run(state: State) -> str:
        if state["run_ok"] is None:          # Docker problem: not the CI's fault, stop
            return "end"
        if state["run_ok"] or state.get("repairs", 0) >= MAX_REPAIRS:
            return "end"
        if time.time() - state.get("started", time.time()) > REPAIR_TIME_BUDGET:
            log(f"  time budget of {REPAIR_TIME_BUDGET}s used up: no more repairs")
            return "end"
        return "rules"

    g = StateGraph(State)
    for name, fn in [("generate", generate_node), ("run", run_node), ("rules", rules_node),
                     ("llm", llm_node), ("verify", verify_node), ("apply", apply_node)]:
        g.add_node(name, fn)
    g.add_edge(START, "generate")
    g.add_edge("generate", "run")
    g.add_conditional_edges("run", after_run, {"end": END, "rules": "rules"})
    g.add_conditional_edges("rules", lambda s: "verify" if s.get("proposal") else "llm",
                            {"verify": "verify", "llm": "llm"})
    g.add_edge("llm", "verify")
    g.add_conditional_edges("verify", lambda s: "apply" if s.get("proposal") else "end",
                            {"apply": "apply", "end": END})
    g.add_edge("apply", "generate")
    return g.compile()


def repair(repo: dict, repo_path, detected: dict, *, run=None, chat=None, log=None) -> dict:
    """Generate, run, and repair one repo. Returns first and final results."""
    graph = build_graph(run=run, chat=chat, log=log)
    initial = {"repo": repo, "repo_path": str(repo_path), "detected": copy.deepcopy(detected),
               "repairs": 0, "fixes": [], "rejected": [], "tried": [], "trace": [], "started": time.time()}
    s = graph.invoke(initial, config={"recursion_limit": 40})
    return {
        "first_run_ok": s.get("first_run_ok"), "first_run_reason": s.get("first_run_reason"),
        "first_workflow": s.get("first_workflow"), "first_gen": s.get("first_gen"),
        "run_ok": s.get("run_ok"), "run_reason": s.get("run_reason"),
        "workflow": s.get("workflow"), "detected": s.get("detected"),
        "repairs": s.get("repairs", 0), "fixes": s.get("fixes", []), "rejected": s.get("rejected", []),
        "trace": s.get("trace", []), "repair_version": REPAIR_VERSION, "max_repairs": MAX_REPAIRS,
        "agent_model": AGENT_MODEL,
    }
