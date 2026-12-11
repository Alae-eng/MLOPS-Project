"""Tests for the workflow filters in dataset/build_dataset.py.

Run from the project root:  pytest tests/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dataset"))

from build_dataset import check_workflow_text, count_test_steps, load_workflow, rank_key  # noqa: E402

GOOD = """
name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: pip install -e .
      - run: pytest
"""


def check(text):
    return check_workflow_text(text, "python")


def test_good_workflow_is_accepted():
    assert check(GOOD) is None


def test_on_as_mapping_is_understood():
    text = GOOD.replace("on: [push, pull_request]", "on:\n  push:\n    branches: [main]")
    assert check(text) is None


def test_invalid_yaml_is_unreadable():
    assert check("on: [push\njobs: {") == "workflow_unreadable"


def test_push_in_a_step_name_is_not_a_trigger():
    # the old keyword search accepted this because the word "push" appears
    text = GOOD.replace("on: [push, pull_request]", "on: workflow_dispatch").replace(
        "- run: pytest", "- name: push results\n        run: pytest")
    assert check(text) == "no_trigger"


def test_pytest_in_a_comment_is_not_a_test_command():
    # the old keyword search accepted this because the word "pytest" appears
    text = GOOD.replace("- run: pytest", "# TODO: add pytest later\n      - run: echo hi")
    assert check(text) == "no_test_command"


def test_github_token_is_allowed_but_other_secrets_are_not():
    allowed = GOOD.replace("- run: pytest", "- run: pytest\n        env:\n          T: ${{ secrets.GITHUB_TOKEN }}")
    assert check(allowed) is None
    other = allowed.replace("GITHUB_TOKEN", "PYPI_TOKEN")
    assert check(other) == "uses_secrets"


def test_services_are_rejected():
    text = GOOD.replace("runs-on: ubuntu-latest",
                        "runs-on: ubuntu-latest\n    services:\n      db:\n        image: postgres")
    assert check(text) == "uses_services"


def test_windows_in_matrix_is_rejected():
    text = GOOD.replace(
        "runs-on: ubuntu-latest",
        "runs-on: ${{ matrix.os }}\n    strategy:\n      matrix:\n        os: [ubuntu-latest, windows-latest]")
    assert check(text) == "non_ubuntu_runner"


def _info(path, steps, both=True, reason=None):
    return {"path": path, "test_steps": steps, "push_and_pr": both, "reason": reason}


def test_main_workflow_is_the_one_that_tests_most():
    docs = _info("docs.yml", 1)
    ci = _info("ci.yml", 3, reason="non_ubuntu_runner")
    # ci.yml is the main CI even though it fails a filter -> the repo will be rejected
    assert max([docs, ci], key=rank_key) is ci


def test_filters_only_break_ties():
    a = _info("a.yml", 2, reason="uses_secrets")
    b = _info("b.yml", 2)
    assert max([a, b], key=rank_key) is b


def test_full_tie_keeps_first_name():
    a, b = _info("a.yml", 2), _info("b.yml", 2)
    assert max([a, b], key=rank_key) is a


def test_matrix_counts_as_more_testing():
    matrix = GOOD.replace(
        "runs-on: ubuntu-latest",
        "runs-on: ubuntu-latest\n    strategy:\n      matrix:\n        py: ['3.11', '3.12']\n"
        "        include:\n          - py: '3.13'")
    assert count_test_steps(load_workflow(GOOD), "python") == 1
    assert count_test_steps(load_workflow(matrix), "python") == 3   # 2 values + 1 include


def test_flags_relax_the_rules():
    text = GOOD.replace("runs-on: ubuntu-latest", "runs-on: macos-latest")
    assert check(text) == "non_ubuntu_runner"
    assert check_workflow_text(text, "python", allow_non_ubuntu=True) is None
