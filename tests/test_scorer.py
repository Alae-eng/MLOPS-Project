"""Tests for the scorer pieces: template generator, actionlint wrapper, summary."""
import json

import pytest
import yaml

from evaluation import stub_generator
from evaluation.lint import find_actionlint, lint
from evaluation.summarize import summarize

SAMPLES = [
    {"language": "python", "package_manager": "pip", "install_command": "pip install -e .[dev]",
     "test_command": "python -m pytest", "version": "3.11", "has_dockerfile": False},
    {"language": "python", "package_manager": "uv", "install_command": "uv sync --extra test",
     "test_command": "uv run pytest", "version": "3.12", "has_dockerfile": False},
    {"language": "python", "package_manager": "poetry", "install_command": "poetry install",
     "test_command": "poetry run pytest", "version": None, "has_dockerfile": True},
    {"language": "python", "package_manager": "pip", "install_command": None,
     "test_command": None, "version": None, "has_dockerfile": False},
]


def test_template_uses_the_detected_commands():
    text, retries = stub_generator.generate(SAMPLES[1])
    wf = yaml.safe_load(text)
    runs = [s.get("run") for s in wf["jobs"]["test"]["steps"]]
    assert retries == 0
    assert "uv sync --extra test" in runs and "uv run pytest" in runs


def test_template_defaults_when_nothing_detected():
    wf = yaml.safe_load(stub_generator.generate(SAMPLES[3])[0])
    steps = wf["jobs"]["test"]["steps"]
    assert steps[1]["with"]["python-version"] == "3.12"
    assert steps[-1]["run"] == "python -m pytest"


def _has_actionlint():
    try:
        find_actionlint()
        return True
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not _has_actionlint(), reason="actionlint not installed")
@pytest.mark.parametrize("detected", SAMPLES)
def test_template_passes_actionlint(tmp_path, detected):
    f = tmp_path / "ci.yml"
    f.write_text(stub_generator.generate(detected)[0], encoding="utf-8")
    assert lint(f) == []


@pytest.mark.skipif(not _has_actionlint(), reason="actionlint not installed")
def test_actionlint_catches_errors(tmp_path):
    f = tmp_path / "ci.yml"
    f.write_text("on: push\njobs:\n  t:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@v4\n"
                 "        with:\n          not-an-input: 1\n", encoding="utf-8")
    assert lint(f)   # unknown input of a known action


def test_summary(tmp_path):
    rows = [
        {"repo": "a/a", "split": "dev", "lint_ok": True, "retries": 0, "seconds": 2.0,
         "prompt_version": "v1", "model": "m", "lint_errors": [], "error": None},
        {"repo": "b/b", "split": "dev", "lint_ok": False, "retries": 2, "seconds": 4.0,
         "prompt_version": "v1", "model": "m", "lint_errors": ["1:1 bad"], "error": None},
        {"repo": "c/c", "split": "dev", "lint_ok": None, "retries": None, "seconds": None,
         "prompt_version": "v1", "model": "m", "lint_errors": [], "error": "checkout: x"},
    ]
    results = tmp_path / "r.jsonl"
    results.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    dataset = tmp_path / "repos.json"
    dataset.write_text("[]", encoding="utf-8")
    s = summarize(results, dataset)
    assert (s["n_scored"], s["n_errors"], s["lint_pass_rate"], s["avg_retries"]) == (2, 1, 0.5, 1.0)
    assert set(s["failures"]) == {"b/b", "c/c"}
