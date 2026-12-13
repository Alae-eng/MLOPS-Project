"""scan(): the detectors' draft + the reading list for the agent, in one call.

    from detectors.inventory import scan
    result = scan("path/to/repo")
    result["detected"]         # A's detector dict + empty boxes the agent will fill
    result["reasons"]          # where each detector answer came from
    result["files_for_agent"]  # files worth reading, most useful first

The detectors read the *structured* files (pyproject.toml, setup.cfg...) with
fixed rules. This module finds the *free-text* files the rules can't
understand (README, Makefile, docs, conftest.py...) so the agent reads those
instead. Nothing here understands a file: it only matches names and words.

A file goes on the list if it matches one of three rules:
  1. a known name          README*, Makefile, Dockerfile, tox.ini, conftest.py, ...
  2. a known place         docs/*install*, scripts/*test*, ...
  3. signal words inside   apt-get, pytest, os.environ, make test, ...

Files the detectors already parse for their answers are left out (the agent
gets those answers and may still open the files with its own tools).
"""
from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path

from . import detect_with_reasons
from .python import SKIP_DIRS

MAX_FILES = 15            # length of the reading list
MAX_DEPTH = 4             # how deep to walk
MAX_SCAN_BYTES = 200_000  # bigger files are skipped by rule 3 (data, generated code)
MAX_WALK_FILES = 20_000   # stop walking huge repos

# Boxes the agent fills. The detectors can't see these (see HANDOFF 3.2).
AGENT_FIELDS = {
    "system_packages": [],   # e.g. ["libgeos-dev"]  -> apt-get install
    "env_vars": {},          # e.g. {"DJANGO_SETTINGS_MODULE": "app.settings"}
    "setup_steps": [],       # e.g. ["git submodule update --init"] before install
}

# Files the detectors parse fully to produce their answers. Files they only
# check for existence (conftest.py, noxfile.py, Dockerfile) or read for one
# detail (tox.ini) are NOT here: their content still matters to the agent.
DETECTOR_FILES = [
    "pyproject.toml", "setup.cfg", "setup.py", ".python-version", "Pipfile",
    "requirements*.txt", "requirements/*.txt", "*.lock", "Pipfile.lock",
]

# Rule 1: known names, in priority order (matched on the file name, any case).
KNOWN_NAMES = [
    "readme", "readme.*",                    # not README_zh.md: translations repeat it
    "agents.md", "claude.md",                # instructions for AI coding tools: exact commands
    "contributing*", "install*", "development*", "develop.*", "hacking*",
    "makefile", "justfile", "taskfile.y*ml",
    "tox.ini", "pytest.ini", "noxfile.py", "conftest.py",
    "dockerfile*", "docker-compose*.y*ml", "compose.y*ml",
    "environment.y*ml",                      # conda: often lists system libraries
    ".env.example", ".env.sample", ".env.template", ".env.test",
    ".gitmodules", "apt.txt", "aptfile", "packages.txt",
]
# Where rule 1 applies: the root for all names; one folder down for these
# (tests/conftest.py). Deeper conftest files only set up one test folder.
SHALLOW_NAMES = {"conftest.py"}

# Rule 2: known places. (folder, words one of which must be in the file name)
KNOWN_PLACES = [
    ({"docs", "doc"}, ("install", "test", "contribut", "develop", "setup", "getting", "quickstart")),
    ({"scripts", "script", "tools", "ci", "bin", "dev"}, ("test", "setup", "install", "ci", "bootstrap")),
]

# Rule 3: signal words. Each distinct word found adds 1 to a file's score.
SIGNALS = {
    "system packages": r"\bapt(-get)?\s+install\b|\bbrew install\b|\byum install\b|\bapk add\b",
    "pip": r"\bpip3? install\b",
    "other installers": r"\b(poetry install|uv sync|uv pip install|pdm install|pipenv install|conda install)\b",
    "test runner": r"\b(pytest|tox|nox|unittest)\b",
    "make": r"\bmake (test|check|install|dev|setup)\b",
    "env vars": r"\bos\.environ\b|\bos\.getenv\b|\bgetenv\(|\bexport [A-Z_]{3,}=",
    "services": r"\b(DATABASE_URL|REDIS_URL|postgres(ql)?|mysql|redis|mongodb|rabbitmq)\b",
    "submodules": r"\bgit submodule\b|\bgit lfs\b",
    "markers": r"-m ['\"]?not \w+|\bpytest\.mark\.(skipif|network|slow|gpu)\b",
}
_SIGNAL_RES = {name: re.compile(rx, re.I) for name, rx in SIGNALS.items()}
# Prose and scripts need one signal. Source code needs two, and "test runner" /
# "markers" don't count there: every test file imports pytest.
TEXT_SUFFIXES = {".md", ".rst", ".txt", ".sh", ".bash", ".cfg", ".ini", ".toml", ".yml", ".yaml", ""}
CODE_SUFFIXES = {".py"}
NOT_SIGNALS_IN_CODE = {"test runner", "markers"}

# Never useful, whatever words they contain.
SKIP_NAMES = [".gitignore", ".dockerignore", ".gitattributes", "license*", "changelog*",
              "history*", "news*", "readme[_-]??.*", "readme.??.*"]  # README_zh.md: a translation
# Rule 3 ignores these folders: example code mentions `pip install <the library>`, not how to test it.
SKIP_SIGNAL_DIRS = {"examples", "example", "samples", "sample", "benchmarks", "benchmark"}


def _match_any(name: str, patterns) -> str | None:
    lower = name.lower()
    return next((p for p in patterns if fnmatch.fnmatch(lower, p)), None)


def _is_detector_file(rel: str) -> bool:
    return any(fnmatch.fnmatch(rel.lower(), p.lower()) for p in DETECTOR_FILES)


def _walk(root: Path):
    """Yield (relative posix path, absolute path) for files up to MAX_DEPTH."""
    count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        depth = len(Path(dirpath).relative_to(root).parts)
        dirnames[:] = [] if depth >= MAX_DEPTH else sorted(
            d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            path = Path(dirpath) / name
            yield path.relative_to(root).as_posix(), path
            count += 1
            if count >= MAX_WALK_FILES:
                return


def _signals(path: Path) -> list[str]:
    try:
        if path.stat().st_size > MAX_SCAN_BYTES:
            return []
        text = path.read_text(encoding="utf-8", errors="strict")
    except (OSError, UnicodeDecodeError):  # unreadable or binary
        return []
    return [name for name, rx in _SIGNAL_RES.items() if rx.search(text)]


def inventory(repo_path) -> list[dict]:
    """The reading list: [{"path", "rule", "why"}], most useful first."""
    root = Path(repo_path)
    picked: dict[str, dict] = {}
    rank: dict[str, tuple] = {}

    for rel, path in _walk(root):
        parts = rel.split("/")
        name, top = parts[-1], parts[0]
        if _is_detector_file(rel) or _match_any(name, SKIP_NAMES):
            continue

        # Rule 1: known name (root, or any depth for a few)
        pattern = _match_any(name, KNOWN_NAMES)
        if pattern and (len(parts) == 1 or (len(parts) == 2 and name.lower() in SHALLOW_NAMES)):
            picked[rel] = {"path": rel, "rule": 1, "why": f"known name ({pattern})"}
            rank[rel] = (1, KNOWN_NAMES.index(pattern), len(parts), rel)
            continue

        # Rule 2: known place
        if len(parts) > 1:
            for folders, words in KNOWN_PLACES:
                if top.lower() in folders and any(w in name.lower() for w in words):
                    picked[rel] = {"path": rel, "rule": 2, "why": f"in {top}/ and name mentions setup/test"}
                    rank[rel] = (2, 0, len(parts), rel)
                    break
            if rel in picked:
                continue

        # Rule 3: signal words inside
        suffix = path.suffix.lower()
        if suffix not in TEXT_SUFFIXES | CODE_SUFFIXES or SKIP_SIGNAL_DIRS & {p.lower() for p in parts[:-1]}:
            continue
        found = _signals(path)
        if suffix in CODE_SUFFIXES:
            found = [s for s in found if s not in NOT_SIGNALS_IN_CODE]
        needed = 2 if suffix in CODE_SUFFIXES else 1
        if len(found) >= needed:
            picked[rel] = {"path": rel, "rule": 3, "why": "mentions " + ", ".join(found)}
            # More signals first, but each folder level costs one signal:
            # files near the root describe the whole project.
            rank[rel] = (3, len(parts) - len(found), rel)

    ordered = sorted(picked, key=rank.__getitem__)
    return [picked[rel] for rel in ordered[:MAX_FILES]]


def scan(repo_path) -> dict:
    """Detectors' draft + empty agent boxes + reading list, for one repo."""
    detected, reasons = detect_with_reasons(repo_path)
    draft = {**detected, **{k: type(v)() for k, v in AGENT_FIELDS.items()}}
    # A rule is enough here: submodules are listed in .gitmodules, but the
    # command to fetch them is written nowhere, so a model could never quote it.
    if (Path(repo_path) / ".gitmodules").is_file():
        draft["setup_steps"].append("git submodule update --init --recursive")
        reasons["setup_steps"] = ".gitmodules present"
    return {
        "detected": draft,
        "reasons": reasons,
        "files_for_agent": inventory(repo_path),
    }
