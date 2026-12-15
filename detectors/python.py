"""Python detector: read a repo's project files and fill in the detector dict.

Design rules (see docs/HANDOFF_MEMBER_B.md, "How the detectors decide"):
  * Each answer comes from a field that a Python standard or a tool defines for
    that purpose (PEP 621 requires-python, PEP 735 dependency groups, lock files...).
  * Each answer comes with a reason: which file and which rule produced it.
  * When nothing is declared, the answer is None. The detectors never guess
    silently; the generator decides what to do with None.
The repo's CI files are never read here: in the scorer they are deleted first.
"""
import configparser
import os
import re
import tomllib
from pathlib import Path

from packaging.specifiers import InvalidSpecifier, SpecifierSet

# Versions we may pick inside a project's declared range, most preferred first:
# recent and available on GitHub's Ubuntu runners.
PREFERRED_VERSIONS = ["3.12", "3.13", "3.11", "3.10", "3.14", "3.9"]

# Names projects use for "the extra / group that contains the test tools".
TEST_EXTRAS = ["test", "tests", "testing", "dev"]

REQUIREMENTS = "requirements.txt"
TEST_REQUIREMENTS = [
    "requirements-dev.txt", "requirements_dev.txt", "dev-requirements.txt",
    "requirements-test.txt", "requirements_test.txt", "test-requirements.txt",
    "requirements-tests.txt", "requirements_tests.txt",
    "requirements/dev.txt", "requirements/test.txt", "requirements/tests.txt",
]

SKIP_DIRS = {".git", ".venv", "venv", "env", "node_modules", ".tox", ".nox",
             "build", "dist", "site-packages", "__pycache__", ".github"}
MAX_DEPTH = 4          # how deep to look for test files
MAX_TEST_FILES = 200   # stop scanning after this many


# ---- reading files ------------------------------------------------------------
class Repo:
    """Small read-only view of a checked-out repo."""

    def __init__(self, root):
        self.root = Path(root)
        self.pyproject = self.toml("pyproject.toml")

    def exists(self, rel):
        return (self.root / rel).is_file()

    def text(self, rel):
        try:
            return (self.root / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def toml(self, rel):
        try:
            return tomllib.loads(self.text(rel)) if self.exists(rel) else {}
        except tomllib.TOMLDecodeError:
            return {}

    def ini(self, rel):
        parser = configparser.ConfigParser(interpolation=None, strict=False)
        try:
            parser.read_string(self.text(rel)) if self.exists(rel) else None
        except configparser.Error:
            pass
        return parser

    @property
    def project(self):
        """PEP 621 [project] table."""
        return self.pyproject.get("project") or {}

    @property
    def tool(self):
        return self.pyproject.get("tool") or {}

    def walk_py_files(self):
        """Yield .py files up to MAX_DEPTH, skipping virtualenvs and build folders."""
        for dirpath, dirnames, filenames in os.walk(self.root):
            depth = len(Path(dirpath).relative_to(self.root).parts)
            dirnames[:] = [] if depth >= MAX_DEPTH else [d for d in dirnames if d not in SKIP_DIRS]
            for name in filenames:
                if name.endswith(".py"):
                    yield Path(dirpath) / name


def looks_like_python(root):
    repo = Repo(root)
    markers = ["pyproject.toml", "setup.py", "setup.cfg", REQUIREMENTS, "Pipfile"]
    return any(repo.exists(m) for m in markers) or next(repo.walk_py_files(), None) is not None


# ---- version --------------------------------------------------------------------
def pick_version(spec):
    """The most preferred Python version allowed by a version specifier, or None."""
    spec = spec.strip()
    # Poetry writes ^3.10 / ~3.10 (not PEP 440): both mean "at least 3.10".
    spec = re.sub(r"^[\^~](?=\d)", ">=", spec)
    try:
        allowed = SpecifierSet(spec)
    except InvalidSpecifier:
        return None
    for v in PREFERRED_VERSIONS:
        if allowed.contains(f"{v}.0") or allowed.contains(f"{v}.99"):
            return v
    return None


def detect_version(repo):
    pv = repo.text(".python-version").strip().splitlines()
    if pv:
        m = re.match(r"(3\.\d+)", pv[0].strip())
        if m:
            return m.group(1), ".python-version file (pyenv / uv convention)"

    sources = [
        (repo.project.get("requires-python"), "requires-python in pyproject.toml (PEP 621)"),
        (((repo.tool.get("poetry") or {}).get("dependencies") or {}).get("python"),
         "python in [tool.poetry.dependencies]"),
        (repo.ini("setup.cfg").get("options", "python_requires", fallback=None),
         "python_requires in setup.cfg"),
    ]
    m = re.search(r"python_requires\s*=\s*['\"]([^'\"]+)['\"]", repo.text("setup.py"))
    sources.append((m.group(1) if m else None, "python_requires in setup.py"))

    for spec, where in sources:
        if isinstance(spec, str) and spec.strip():
            version = pick_version(spec)
            if version:
                return version, f"{where}: '{spec}' -> newest preferred version allowed"
    return None, "no Python version declared"


# ---- package manager ------------------------------------------------------------
def detect_package_manager(repo):
    # A lock file belongs to exactly one tool, so it is the strongest signal.
    if repo.exists("uv.lock"):
        return "uv", "uv.lock present"
    if repo.exists("poetry.lock"):
        return "poetry", "poetry.lock present"
    if repo.exists("pdm.lock"):
        return "pdm", "pdm.lock present"
    if repo.exists("Pipfile.lock") or repo.exists("Pipfile"):
        return "pipenv", "Pipfile present"
    # No lock file committed: fall back to the project's declared build tool.
    backend = (repo.pyproject.get("build-system") or {}).get("build-backend", "")
    if backend.startswith("poetry") and "poetry" in repo.tool:
        return "poetry", f"[tool.poetry] with build-backend {backend}"
    if "uv" in repo.tool:
        return "uv", "[tool.uv] in pyproject.toml"
    return "pip", "no other tool's lock file or config (pip is the default installer)"


# ---- test runner ------------------------------------------------------------------
def declared_dependency_text(repo):
    """All files where dependencies are declared, as one string."""
    files = ["pyproject.toml", "setup.cfg", "setup.py", "Pipfile", REQUIREMENTS, *TEST_REQUIREMENTS]
    return "\n".join(repo.text(f) for f in files if repo.exists(f))


def find_test_files(repo):
    found = []
    for path in repo.walk_py_files():
        if path.name.startswith("test_") or path.name.endswith("_test.py"):
            found.append(path)
            if len(found) >= MAX_TEST_FILES:
                break
    return found


def detect_test_runner(repo):
    """Return (runner, reason) where runner is pytest | unittest | tox | nox | None."""
    # 1. A tox or nox file is the project's own declared way to run its test suite.
    if repo.exists("noxfile.py"):
        return "nox", "noxfile.py present"
    tox_ini = repo.ini("tox.ini")
    if tox_ini.has_section("tox") or any(s.startswith("testenv") for s in tox_ini.sections()):
        return "tox", "tox.ini with [tox]/[testenv] sections"
    if "tox" in repo.tool and (repo.tool["tox"].get("env_list") or repo.tool["tox"].get("legacy_tox_ini")):
        return "tox", "[tool.tox] in pyproject.toml"

    # 2. pytest configuration or dependency = the project chose pytest.
    if "pytest" in repo.tool and "ini_options" in repo.tool["pytest"]:
        return "pytest", "[tool.pytest.ini_options] in pyproject.toml"
    if repo.exists("pytest.ini"):
        return "pytest", "pytest.ini present"
    if repo.ini("setup.cfg").has_section("tool:pytest"):
        return "pytest", "[tool:pytest] in setup.cfg"
    if tox_ini.has_section("pytest"):
        return "pytest", "[pytest] in tox.ini"
    if repo.exists("conftest.py") or repo.exists("tests/conftest.py"):
        return "pytest", "conftest.py present"
    if re.search(r"\bpytest\b", declared_dependency_text(repo)):
        return "pytest", "pytest listed in the declared dependencies"

    # 3. Only test files (pytest's default discovery names: test_*.py, *_test.py).
    #    unittest only runs unittest.TestCase classes, so a unittest file must import
    #    unittest. A test file that does not can only be run by pytest (plain
    #    functions with assert). The majority decides; one stray file does not.
    tests = find_test_files(repo)
    if tests:
        n_unittest = sum(bool(re.search(r"^\s*(import unittest|from unittest\b)",
                                        p.read_text("utf-8", "replace"), re.M)) for p in tests)
        n_other = len(tests) - n_unittest
        counts = f"{len(tests)} test files: {n_unittest} unittest-style, {n_other} pytest-style"
        if n_unittest > n_other:
            return "unittest", counts
        # pytest also runs unittest-style tests, so it is the safe choice on a tie
        return "pytest", counts
    return None, "no test configuration and no test files found"


# ---- install command --------------------------------------------------------------
def first_present(names, available):
    return next((n for n in names if n in available), None)


def test_extra(repo):
    """Name of the extra that holds the test tools (PEP 621 or setup.cfg), or None."""
    extras = set((repo.project.get("optional-dependencies") or {}).keys())
    cfg = repo.ini("setup.cfg")
    if cfg.has_section("options.extras_require"):
        extras |= set(cfg.options("options.extras_require"))
    return first_present(TEST_EXTRAS, extras)


def test_group(repo, names=TEST_EXTRAS):
    """Name of the PEP 735 dependency group that holds the test tools, or None."""
    return first_present(names, set((repo.pyproject.get("dependency-groups") or {}).keys()))


def is_installable(repo):
    return bool(repo.project) or repo.exists("setup.py") or repo.exists("setup.cfg")


def detect_install(repo, manager, runner):
    """Return (install_command, reason)."""
    if runner in ("tox", "nox"):
        return f"pip install {runner}", f"{runner} creates its own environments; only {runner} is needed"

    if manager == "uv":
        cmd, why = "uv sync", ["uv sync installs the project and the 'dev' group"]
        extra, group = test_extra(repo), test_group(repo, ["test", "tests", "testing"])
        if extra:
            cmd += f" --extra {extra}"
            why.append(f"extra '{extra}' (PEP 621)")
        if group:
            cmd += f" --group {group}"
            why.append(f"group '{group}' (PEP 735)")
        return cmd, "; ".join(why)
    if manager == "poetry":
        return "poetry install", "poetry install includes the non-optional groups (dev/test)"
    if manager == "pdm":
        return "pdm install", "pdm install includes the dev dependencies"
    if manager == "pipenv":
        return "pipenv install --dev", "Pipfile with [dev-packages]"

    # pip: combine what the project declares
    parts, why = [], []
    if is_installable(repo):
        extra = test_extra(repo)
        # quoted: unquoted, the shell may read [extra] as a filename pattern (shellcheck SC2102)
        parts.append(f'-e ".[{extra}]"' if extra else "-e .")
        why.append(f"installable project with extra '{extra}'" if extra else "installable project")
        group = test_group(repo)
        if group:
            parts.append(f"--group {group}")
            why.append(f"dependency group '{group}' (PEP 735)")
    if repo.exists(REQUIREMENTS):
        parts.append(f"-r {REQUIREMENTS}")
        why.append(REQUIREMENTS)
    for f in TEST_REQUIREMENTS:
        if repo.exists(f):
            parts.append(f"-r {f}")
            why.append(f)
    if runner == "pytest" and not re.search(r"\bpytest\b", declared_dependency_text(repo)):
        parts.append("pytest")
        why.append("pytest is the test runner but is not declared anywhere")
    if not parts:
        return None, "nothing to install declared"
    return "pip install " + " ".join(parts), "pip: " + ", ".join(why)


def detect_test_command(repo, manager, runner):
    if runner is None:
        return None
    if runner in ("tox", "nox"):
        return runner
    base = "pytest" if runner == "pytest" else "python -m unittest discover"
    if runner == "unittest" and (repo.root / "tests").is_dir():
        base += " -s tests"
    prefix = {"uv": "uv run", "poetry": "poetry run", "pdm": "pdm run", "pipenv": "pipenv run"}.get(manager)
    if prefix:
        return f"{prefix} {base}"
    # with pip, "python -m pytest" also puts the repo root on sys.path
    return "python -m pytest" if runner == "pytest" else base


# ---- entry point ------------------------------------------------------------------
def detect(root):
    """Return (detected, reasons) for a Python repo checked out at root."""
    repo = Repo(root)
    version, why_version = detect_version(repo)
    manager, why_manager = detect_package_manager(repo)
    runner, why_runner = detect_test_runner(repo)
    install, why_install = detect_install(repo, manager, runner)
    dockerfiles = [p.name for p in repo.root.iterdir() if p.is_file() and p.name.lower().startswith("dockerfile")]

    detected = {
        "language": "python",
        "package_manager": manager,
        "install_command": install,
        "test_command": detect_test_command(repo, manager, runner),
        "version": version,
        "has_dockerfile": bool(dockerfiles),
    }
    reasons = {
        "version": why_version,
        "package_manager": why_manager,
        "install_command": why_install,
        "test_command": why_runner,
        "has_dockerfile": f"found {dockerfiles[0]}" if dockerfiles else "no Dockerfile at the root",
    }
    return detected, reasons
