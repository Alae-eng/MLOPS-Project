"""Tests for agent/declared.py and the repair-v4 module rules (no Docker, no model).

Run from the project root:  pytest tests/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import declared  # noqa: E402
from agent import repair as rep  # noqa: E402


def write(root, files):
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    return root


PYPROJECT = """[project]
name = "app"
dependencies = ["requests"]
[project.optional-dependencies]
test = ["pytest>=8", "pytest-asyncio", "PyYAML"]
docs = ["sphinx"]
[dependency-groups]
lint = ["ruff"]
"""


def test_extra_that_declares_the_module_is_installed(tmp_path):
    write(tmp_path, {"pyproject.toml": PYPROJECT})
    covered, picked = declared.choose(tmp_path, ["yaml", "pytest_asyncio"], rep.ALL_PIP_NAMES)
    assert covered == {"yaml", "pytest_asyncio"} and declared.install_parts(picked) == ['-e ".[test]"']


def test_requirements_file_and_subproject(tmp_path):
    write(tmp_path, {"requirements-dev.txt": "numpy==1.26\n# comment\n-r requirements.txt\nmatplotlib\n",
                     "sub/pyproject.toml": '[project]\nname="sub"\ndependencies=["tabulate"]\n'})
    covered, picked = declared.choose(tmp_path, ["numpy", "matplotlib", "tabulate"], rep.ALL_PIP_NAMES)
    assert covered == {"numpy", "matplotlib", "tabulate"}
    assert declared.install_parts(picked) == ["-e sub", "-r requirements-dev.txt"]


def test_poetry_and_dependency_groups_are_listed_explicitly(tmp_path):
    write(tmp_path, {"pyproject.toml": '[tool.poetry.group.test.dependencies]\npython = "^3.10"\nhypothesis = "*"\n'})
    covered, picked = declared.choose(tmp_path, ["hypothesis"], rep.ALL_PIP_NAMES)
    assert covered == {"hypothesis"} and declared.install_parts(picked) == ["hypothesis"]


def test_root_main_dependencies_are_not_reinstalled(tmp_path):
    write(tmp_path, {"pyproject.toml": PYPROJECT})
    covered, picked = declared.choose(tmp_path, ["requests"], rep.ALL_PIP_NAMES)
    assert covered == set() and picked == []


def test_name_normalisation_matches_import_to_package():
    assert declared.norm("PyYAML") == declared.norm("pyyaml") == "pyyaml"
    assert declared.norm("pytest_asyncio") == declared.norm("pytest-asyncio")


def state(tmp_path, **detected):
    return {"detected": {"extra_installs": [], **detected}, "repo_path": str(tmp_path)}


def test_declared_first_then_pypi_names(tmp_path):
    write(tmp_path, {"pyproject.toml": PYPROJECT})
    log = "No module named 'yaml'\nNo module named 'git'\nNo module named 'psycopg2'\nNo module named 'skimage'"
    fix = rep.missing_modules_fix(log, state(tmp_path))
    # yaml is declared in [test]; the others come from pipreqs' table, psycopg2 as its ready-built wheel
    assert fix["value"] == 'pip install -e ".[test]" GitPython psycopg2-binary scikit-image'


def test_nothing_new_to_install_gives_no_fix(tmp_path):
    write(tmp_path, {"pyproject.toml": PYPROJECT})
    s = state(tmp_path, extra_installs=['pip install -e ".[test]"'])
    assert rep.missing_modules_fix("No module named 'yaml'", s) is None


def test_time_budget_stops_repairs(tmp_path, monkeypatch):
    monkeypatch.setattr(rep, "REPAIR_TIME_BUDGET", -1)          # already used up
    run_calls = []

    def run(text, repo):
        run_calls.append(text)
        return {"run_ok": False, "run_reason": "test_failed", "log": "No module named 'numpy'"}
    monkeypatch.setattr(rep, "generate_detailed", lambda d: {"text": "x", "ok": True, "retries": 0,
                                                              "template_fallback": False, "seconds": 0})
    r = rep.repair({"url": "u", "commit": "c"}, tmp_path, {"test_command": "pytest"}, run=run,
                   chat=lambda m, t: {"content": "no"})
    assert r["repairs"] == 0 and len(run_calls) == 1



def test_only_the_failing_tests_subproject_counts(tmp_path):
    write(tmp_path, {
        "app/pyproject.toml": '[project]\nname="app"\n[project.optional-dependencies]\nresults=["numpy"]\nplots=["matplotlib"]\n',
        "other/requirements.txt": "numpy\nmatplotlib\ntorch\n",            # covers more, but unrelated
        "app/app/__init__.py": "",
    })
    log = ("ImportError while importing test module '/home/runner/work/repo/app/tests/test_x.py'.\n"
           "E   ModuleNotFoundError: No module named 'numpy'\nE   ModuleNotFoundError: No module named 'matplotlib'")
    assert rep.failing_test_dirs(log, tmp_path) == {"app"}
    fix = rep.missing_modules_fix(log, state(tmp_path))
    assert fix["value"] == 'pip install -e "app[results,plots]"'
