"""Which of the project's OWN dependency declarations provide a missing module.

When tests fail with "No module named X", the usual cause is not an unknown
package but test dependencies that were declared and not installed: an extra
like [test] or [dev], a dependency group, a requirements-dev.txt, or a
sub-project's pyproject.toml. Installing what the project declares is more
reliable than guessing a PyPI name, so the repair agent tries this first.

    covered, picked = choose(Path(repo), ["yaml", "pytest_asyncio"], pip_names, focus={"sub"})
    parts = install_parts(picked)   # ['-e "sub[test]"', '-r requirements-dev.txt', ...]
"""
from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path

SKIP_DIRS = {".git", ".venv", "venv", "env", "node_modules", ".tox", ".nox", "build", "dist",
             "site-packages", "__pycache__", ".github"}
MAX_DEPTH = 3
_REQ_FILE = re.compile(r"^(requirements[\w.-]*|[\w.-]*-requirements)\.txt$", re.I)
_NAME = re.compile(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
# Ties: which kind of declaration to prefer (test-ish extras first).
_KIND_ORDER = {"extra": 0, "req": 1, "group": 2, "deps": 3}
_TESTISH = ("test", "dev", "all", "full", "ci", "extra")


def norm(name: str) -> str:
    """PEP 503 name normalisation: PyYAML, pyyaml and py_yaml compare equal."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _names(specs) -> list[str]:
    """Package names from requirement strings ('numpy>=1.2; python_version<"4"' -> 'numpy')."""
    out = []
    for spec in specs or []:
        if not isinstance(spec, str):          # e.g. {"include-group": "test"}
            continue
        spec = spec.split("#")[0].strip()
        if not spec or spec.startswith("-") or "://" in spec:
            continue
        m = _NAME.match(spec)
        if m:
            out.append(m.group(1))
    return out


def _req_file_names(path: Path) -> list[str]:
    try:
        return _names(path.read_text(encoding="utf-8", errors="replace").splitlines())
    except OSError:
        return []


def sources(root: Path) -> list[dict]:
    """Every dependency declaration in the repo: {"kind", "dir", "name", "packages"}."""
    root = Path(root)
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root)
        depth = len(rel_dir.parts)
        dirnames[:] = [] if depth >= MAX_DEPTH else [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        here = rel_dir.as_posix() or "."
        for name in filenames:
            path = Path(dirpath) / name
            if name == "pyproject.toml":
                try:
                    data = tomllib.loads(path.read_text(encoding="utf-8"))
                except (tomllib.TOMLDecodeError, OSError, UnicodeDecodeError):
                    continue
                project = data.get("project") or {}
                if project.get("dependencies"):
                    found.append({"kind": "deps", "dir": here, "name": "", "packages": _names(project["dependencies"])})
                for extra, specs in (project.get("optional-dependencies") or {}).items():
                    found.append({"kind": "extra", "dir": here, "name": extra, "packages": _names(specs)})
                for group, specs in (data.get("dependency-groups") or {}).items():
                    found.append({"kind": "group", "dir": here, "name": group, "packages": _names(specs)})
                poetry = (data.get("tool") or {}).get("poetry") or {}
                groups = {g: (v or {}).get("dependencies") or {} for g, v in (poetry.get("group") or {}).items()}
                if poetry.get("dev-dependencies"):
                    groups["dev"] = poetry["dev-dependencies"]
                for group, deps in groups.items():
                    names = [n for n in deps if n.lower() != "python"]
                    found.append({"kind": "group", "dir": here, "name": group, "packages": names})
            elif name.endswith(".txt") and (_REQ_FILE.match(name) or rel_dir.name == "requirements"):
                rel = (rel_dir / name).as_posix()
                found.append({"kind": "req", "dir": here, "name": rel, "packages": _req_file_names(path)})
    return [s for s in found if s["packages"]]


def _candidates(module: str, pip_names: dict[str, str]) -> set[str]:
    """Package names that could provide an import name."""
    top = module.split(".")[0]
    out = {norm(top), norm(module)}
    for key in (module, top):
        if key in pip_names:
            out.add(norm(pip_names[key]))
    return out


def install_parts(picked: list[dict], also_dirs: list[str] = ()) -> list[str]:
    """pip install arguments for chosen declarations: one -e per folder, its extras merged.

    also_dirs: folders to install anyway (the repo's own sub-packages).
    """
    extras: dict[str, list[str]] = {}
    for d in also_dirs:
        extras.setdefault(d, [])
    reqs, names = [], []
    for s in picked:
        if s["kind"] == "extra":
            extras.setdefault(s["dir"], []).append(s["name"])
        elif s["kind"] == "deps":
            extras.setdefault(s["dir"], [])
        elif s["kind"] == "req":
            reqs.append(f"-r {s['name']}")
        else:                                   # group: list its packages explicitly
            names += [p for p in s["packages"] if p not in names]
    folders = [f'-e "{d}[{",".join(e)}]"' if e else f"-e {d}" for d, e in extras.items()]
    return folders + reqs + names


def choose(root: Path, modules: list[str], pip_names: dict[str, str],
           focus: set[str] | None = None) -> tuple[set[str], list[dict]]:
    """Greedy: the declarations covering the most missing modules, until none adds any.

    Returns (modules covered, declarations picked). The root project's main
    dependencies are skipped: the CI's own install command handles those.
    focus: top-level folders the failing tests live in. When given, only
    declarations from those folders (or the root) count: a monorepo's other
    sub-projects may list the same packages next to very heavy ones.
    """
    pool = [s for s in sources(root) if not (s["kind"] == "deps" and s["dir"] == ".")]
    if focus:
        pool = [s for s in pool if s["dir"] == "." or s["dir"].split("/")[0] in focus]
    for s in pool:
        s["_norm"] = {norm(p) for p in s["packages"]}
    want = {m: _candidates(m, pip_names) for m in modules}
    covered: set[str] = set()
    picked: list[dict] = []
    while True:
        def gain(s):
            return {m for m, cands in want.items() if m not in covered and cands & s["_norm"]}
        best = max(pool, key=lambda s: (len(gain(s)), -_KIND_ORDER[s["kind"]],
                                        any(t in s["name"].lower() for t in _TESTISH), -len(s["packages"])),
                   default=None)
        if best is None or not gain(best):
            return covered, picked
        covered |= gain(best)
        picked.append(best)
        pool.remove(best)
