"""Tests for detectors/: each test builds a tiny fake repo and checks one rule.

Run from the project root:  pytest tests/
"""
import textwrap

from detectors import detect, detect_with_reasons
from detectors.python import pick_version


def make_repo(tmp_path, files):
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(content), encoding="utf-8")
    return tmp_path


# ---- version ------------------------------------------------------------------
def test_version_from_requires_python(tmp_path):
    repo = make_repo(tmp_path, {"pyproject.toml": """
        [project]
        name = "x"
        requires-python = ">=3.10"
    """})
    assert detect(repo)["version"] == "3.12"   # newest preferred version allowed


def test_version_respects_upper_bound(tmp_path):
    repo = make_repo(tmp_path, {"pyproject.toml": """
        [project]
        name = "x"
        requires-python = ">=3.9,<3.12"
    """})
    assert detect(repo)["version"] == "3.11"


def test_python_version_file_wins(tmp_path):
    repo = make_repo(tmp_path, {".python-version": "3.11.4\n",
                                "pyproject.toml": "[project]\nname='x'\nrequires-python='>=3.9'\n"})
    assert detect(repo)["version"] == "3.11"


def test_poetry_caret_version():
    assert pick_version("^3.10") == "3.12"


def test_no_version_declared_is_none(tmp_path):
    repo = make_repo(tmp_path, {"requirements.txt": "requests\n"})
    assert detect(repo)["version"] is None


# ---- package manager and install --------------------------------------------------
def test_uv_lock_means_uv_sync(tmp_path):
    repo = make_repo(tmp_path, {"uv.lock": "", "pyproject.toml": """
        [project]
        name = "x"
        [project.optional-dependencies]
        test = ["pytest"]
    """})
    d = detect(repo)
    assert d["package_manager"] == "uv"
    assert d["install_command"] == "uv sync --extra test"
    assert d["test_command"] == "uv run pytest"


def test_poetry_lock_means_poetry(tmp_path):
    repo = make_repo(tmp_path, {"poetry.lock": "", "pyproject.toml": "[tool.poetry]\nname='x'\n",
                                "tests/test_a.py": "import pytest\n"})
    d = detect(repo)
    assert (d["package_manager"], d["install_command"], d["test_command"]) == \
        ("poetry", "poetry install", "poetry run pytest")


def test_pip_project_with_test_extra(tmp_path):
    repo = make_repo(tmp_path, {"pyproject.toml": """
        [project]
        name = "x"
        [project.optional-dependencies]
        dev = ["pytest", "ruff"]
    """})
    d = detect(repo)
    assert d["install_command"] == 'pip install -e ".[dev]"'
    assert d["test_command"] == "python -m pytest"


def test_requirements_files(tmp_path):
    repo = make_repo(tmp_path, {"requirements.txt": "requests\n",
                                "requirements-dev.txt": "pytest\n"})
    assert detect(repo)["install_command"] == "pip install -r requirements.txt -r requirements-dev.txt"


def test_pytest_added_when_not_declared(tmp_path):
    repo = make_repo(tmp_path, {"requirements.txt": "requests\n",
                                "tests/test_a.py": "import pytest\n"})
    assert detect(repo)["install_command"] == "pip install -r requirements.txt pytest"


# ---- test runner ------------------------------------------------------------------
def test_pytest_config_section(tmp_path):
    repo = make_repo(tmp_path, {"pyproject.toml": """
        [project]
        name = "x"
        [tool.pytest.ini_options]
        testpaths = ["tests"]
    """})
    d, reasons = detect_with_reasons(repo)
    assert d["test_command"] == "python -m pytest"
    assert "tool.pytest.ini_options" in reasons["test_command"]


def test_unittest_when_no_test_file_imports_pytest(tmp_path):
    repo = make_repo(tmp_path, {"tests/test_a.py": "import unittest\n"})
    d = detect(repo)
    assert d["test_command"] == "python -m unittest discover -s tests"
    assert d["install_command"] is None   # nothing declared, nothing to install


def test_majority_of_test_files_decides(tmp_path):
    files = {f"lab/test_{i}.py": "import unittest\n" for i in range(3)}
    files["data/test_stray.py"] = "import pytest\n"
    assert detect(make_repo(tmp_path, files))["test_command"] == "python -m unittest discover"


def test_plain_assert_files_count_as_pytest(tmp_path):
    files = {f"tests/test_{i}.py": "def test_x():\n    assert 1\n" for i in range(3)}
    files["tests/test_old.py"] = "import unittest\n"
    assert detect(make_repo(tmp_path, files))["test_command"] == "python -m pytest"


def test_tie_goes_to_pytest(tmp_path):
    repo = make_repo(tmp_path, {"t/test_a.py": "import unittest\n", "t/test_b.py": "import pytest\n"})
    assert detect(repo)["test_command"] == "python -m pytest"


def test_tox(tmp_path):
    repo = make_repo(tmp_path, {"tox.ini": "[tox]\nenvlist = py312\n[testenv]\ncommands = pytest\n",
                                "setup.py": "from setuptools import setup\nsetup()\n"})
    d = detect(repo)
    assert (d["install_command"], d["test_command"]) == ("pip install tox", "tox")


def test_tox_ini_with_only_pytest_config_is_pytest(tmp_path):
    repo = make_repo(tmp_path, {"tox.ini": "[pytest]\naddopts = -q\n", "setup.py": "setup()\n"})
    assert detect(repo)["test_command"] == "python -m pytest"


def test_nothing_found_is_none(tmp_path):
    repo = make_repo(tmp_path, {"main.py": "print('hi')\n"})
    d = detect(repo)
    assert d["test_command"] is None and d["install_command"] is None


# ---- other ------------------------------------------------------------------------
def test_dockerfile(tmp_path):
    repo = make_repo(tmp_path, {"Dockerfile": "FROM python:3.12\n", "main.py": ""})
    assert detect(repo)["has_dockerfile"] is True


def test_not_python(tmp_path):
    repo = make_repo(tmp_path, {"package.json": "{}"})
    assert detect(repo)["language"] is None


def test_virtualenv_is_ignored(tmp_path):
    repo = make_repo(tmp_path, {"main.py": "", ".venv/lib/test_x.py": "import pytest\n"})
    assert detect(repo)["test_command"] is None
