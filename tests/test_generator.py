"""Tests for generator/ that don't need Ollama (the model is faked).

Run from the project root:  pytest tests/
"""
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generator import checks, core as gen_mod  # noqa: E402
from generator.core import GeneratorInfraError, _facts, generate, generate_detailed  # noqa: E402
from generator.samples import SAMPLES  # noqa: E402

GOOD = """name: CI
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.11"
      - run: pip install -r requirements.txt
      - run: pytest
"""

FACTS = _facts(SAMPLES[0])  # pip, requirements.txt, pytest, 3.11


@pytest.fixture(autouse=True)
def no_actionlint(monkeypatch):
    # Keep tests independent of whether actionlint is installed.
    monkeypatch.setattr(checks, "find_actionlint", lambda: None)


# ---- clean_output ---------------------------------------------------------

def test_clean_strips_fences_and_prose():
    raw = "Here is your workflow:\n```yaml\n" + GOOD + "```\nThis runs tests on push."
    assert checks.clean_output(raw) == GOOD


def test_clean_leaves_plain_yaml_alone():
    assert checks.clean_output(GOOD) == GOOD


# ---- pin_actions ----------------------------------------------------------

def test_pin_rewrites_wrong_versions():
    text = "- uses: actions/checkout@v9\n- uses: 'actions/setup-python@v2'\n- uses: actions/checkout\n"
    pinned = checks.pin_actions(text)
    assert pinned.count("actions/checkout@v7") == 2
    assert "actions/setup-python@v7" in pinned


def test_pin_leaves_unknown_actions_for_validate():
    text = "- uses: actions/cache@v4\n"
    assert checks.pin_actions(text) == text


# ---- validate -------------------------------------------------------------

def test_good_workflow_passes():
    assert checks.validate(GOOD, FACTS) == []


def test_bad_yaml():
    assert "not valid YAML" in checks.validate("jobs: [\n", FACTS)[0]


def test_missing_test_command():
    errors = checks.validate(GOOD.replace("      - run: pytest\n", ""), FACTS)
    assert any("run: pytest" in e for e in errors)


def test_unquoted_float_version():
    text = GOOD.replace('python-version: "3.11"', "python-version: 3.10")
    assert any("quoted" in e for e in checks.validate(text, _facts({**SAMPLES[0], "version": "3.10"})))


def test_unknown_action_rejected():
    text = GOOD.replace("      - run: pytest\n", "      - uses: actions/cache@v4\n      - run: pytest\n")
    assert any("not allowed" in e for e in checks.validate(text, FACTS))


def test_missing_trigger_and_windows():
    text = GOOD.replace("on: [push, pull_request]", "on: [push]").replace("ubuntu-latest", "windows-latest")
    errors = checks.validate(text, FACTS)
    assert any("pull_request" in e for e in errors)
    assert any("ubuntu" in e for e in errors)


def test_secrets_rejected():
    text = GOOD.replace("      - run: pytest\n", "      - run: pytest\n        env:\n          K: ${{ secrets.API_KEY }}\n")
    assert any("secrets" in e for e in checks.validate(text, FACTS))


# ---- _facts (defaults for None) -------------------------------------------

def test_defaults_when_everything_is_none():
    f = _facts(SAMPLES[6])
    assert f["python_version"] == "3.12"
    assert f["commands"] == ["pytest"]   # no install step is invented when none was detected


def test_no_install_detected_means_no_install_step():
    f = _facts(SAMPLES[5])   # pip, install None, unittest
    assert f["commands"] == ["python -m unittest discover"]


def test_poetry_gets_tool_install_and_docker():
    f = _facts(SAMPLES[2])
    assert f["commands"] == ["pip install poetry", "poetry install", "poetry run pytest"]
    assert "docker build" in f["required_commands"]


def test_given_commands_are_kept_as_is():
    f = _facts(SAMPLES[1])
    assert f["commands"] == ["pip install -e .[test]", "python -m pytest tests/"]


# ---- generate() retry loop ------------------------------------------------

def fake_model(monkeypatch, answers):
    calls = []

    def chat(messages):
        calls.append(messages)
        return answers[min(len(calls) - 1, len(answers) - 1)]

    monkeypatch.setattr(gen_mod, "_chat", chat)
    return calls


def test_first_answer_ok_means_zero_retries(monkeypatch):
    fake_model(monkeypatch, ["```yaml\n" + GOOD + "```"])
    text, retries = generate(SAMPLES[0])
    assert retries == 0 and text == GOOD


def test_retry_sends_errors_back(monkeypatch):
    bad = GOOD.replace("      - run: pytest\n", "")
    calls = fake_model(monkeypatch, [bad, GOOD])
    text, retries = generate(SAMPLES[0])
    assert retries == 1 and text == GOOD
    assert "run: pytest" in calls[1][-1]["content"]  # feedback mentions the problem


def test_never_raises_on_bad_output(monkeypatch):
    fake_model(monkeypatch, ["sorry, I cannot help"])
    r = generate_detailed(SAMPLES[0], max_retries=2)
    assert r["retries"] == 2 and not r["ok"] and r["errors"]


def test_returns_best_attempt(monkeypatch):
    very_bad = "on: [push]\njobs: {}\n"
    one_error = GOOD.replace("      - run: pytest\n", "")
    fake_model(monkeypatch, [one_error, very_bad, very_bad])
    r = generate_detailed(SAMPLES[0], max_retries=2)
    assert r["text"] == one_error


def test_infra_error_raises(monkeypatch):
    monkeypatch.setattr(gen_mod, "OLLAMA_URL", "http://127.0.0.1:9")  # nothing listens here
    with pytest.raises(GeneratorInfraError):
        generate(SAMPLES[0])


# ---- agent facts (system_packages, env_vars, setup_steps) -----------------------

AGENT_DETECTED = {**SAMPLES[0], "system_packages": ["libgeos-dev", "libpq-dev"],
                  "env_vars": {"APP_ENV": "test"}, "setup_steps": ["git submodule update --init --recursive"]}


def test_agent_facts_become_commands_in_order():
    f = _facts(AGENT_DETECTED)
    assert f["commands"] == [
        "git submodule update --init --recursive",
        "sudo apt-get update",
        "sudo apt-get install -y libgeos-dev libpq-dev",
        "pip install -r requirements.txt",
        "pytest",
    ]
    assert f["env_vars"] == {"APP_ENV": "test"}


def test_without_agent_fields_commands_are_unchanged():
    assert _facts(SAMPLES[0])["commands"] == ["pip install -r requirements.txt", "pytest"]


def test_env_vars_are_checked():
    f = _facts(AGENT_DETECTED)
    f["required_commands"] = ["pip install -r requirements.txt", "pytest"]   # only test env here
    assert any("APP_ENV" in e for e in checks.validate(GOOD, f))
    with_env = GOOD.replace("    runs-on: ubuntu-latest\n", "    runs-on: ubuntu-latest\n    env:\n      APP_ENV: test\n")
    assert checks.validate(with_env, f) == []


def test_v1_prompt_does_not_demand_env_vars(monkeypatch):
    monkeypatch.setattr(gen_mod, "PROMPT_VERSION", "v1")
    detected = {**SAMPLES[0], "env_vars": {"APP_ENV": "test"}}
    fake_model(monkeypatch, [GOOD])
    assert generate_detailed(detected)["ok"]


def test_v2_prompt_asks_for_env_vars(monkeypatch):
    monkeypatch.setattr(gen_mod, "PROMPT_VERSION", "v2")
    calls = fake_model(monkeypatch, [GOOD])
    generate_detailed({**SAMPLES[0], "env_vars": {"APP_ENV": "test"}}, max_retries=0)
    assert 'APP_ENV: "test"' in calls[0][-1]["content"]


# ---- v3: no install steps beyond the list ------------------------------------------

UNITTEST_311 = {**SAMPLES[5], "version": "3.11"}   # pip, no install command, unittest

def test_extra_install_step_rejected_when_strict():
    f = _facts(UNITTEST_311)                       # pip, no install command, unittest
    f["strict_installs"] = True
    text = GOOD.replace("      - run: pip install -r requirements.txt\n      - run: pytest\n",
                        "      - run: pip install -r requirements.txt\n      - run: python -m unittest discover\n")
    assert any("Remove the step `pip install -r requirements.txt`" in e for e in checks.validate(text, f))


def test_listed_installs_and_pip_upgrade_allowed_when_strict():
    f = _facts(SAMPLES[0])
    f["strict_installs"] = True
    text = GOOD.replace("      - run: pip install -r requirements.txt\n",
                        "      - run: python -m pip install --upgrade pip\n      - run: pip install -r requirements.txt\n")
    assert checks.validate(text, f) == []


def test_extra_install_tolerated_before_v3():
    f = _facts(UNITTEST_311)                       # strict_installs not set: v1/v2 behaviour
    text = GOOD.replace("      - run: pytest\n", "      - run: python -m unittest discover\n")
    assert checks.validate(text, f) == []


def test_v3_turns_strict_mode_on(monkeypatch):
    monkeypatch.setattr(gen_mod, "PROMPT_VERSION", "v3")
    bad = GOOD.replace("      - run: pytest\n", "      - run: python -m unittest discover\n")
    good = bad.replace("      - run: pip install -r requirements.txt\n", "")
    calls = fake_model(monkeypatch, [bad, good])
    r = generate_detailed(UNITTEST_311, max_retries=1)
    assert r["ok"] and r["retries"] == 1
    assert "Do not add any other install step" in calls[0][-1]["content"]


def test_v3_fallback_writes_the_commands_itself(monkeypatch):
    monkeypatch.setattr(gen_mod, "PROMPT_VERSION", "v3")
    split = GOOD.replace("      - run: pip install -r requirements.txt\n",
                         "      - run: pip install -r requirements.txt\n      - run: pip install -r extra.txt\n")
    fake_model(monkeypatch, [split])                     # never right, whatever the feedback
    detected = {**SAMPLES[0], "install_command": "pip install -r requirements.txt -r extra.txt",
                "env_vars": {"APP_ENV": "test"}}
    r = generate_detailed(detected, max_retries=2)
    assert r["ok"] and r["template_fallback"] and r["retries"] == 2
    doc = yaml.safe_load(r["text"])
    steps = doc["jobs"]["test"]["steps"]
    assert [s.get("run") for s in steps if "run" in s] == ["pip install -r requirements.txt -r extra.txt", "pytest"]
    assert steps[0]["uses"] == "actions/checkout@v7"     # the model's own uses: steps are kept
    assert doc["jobs"]["test"]["env"] == {"APP_ENV": "test"}
    assert "on" in doc or True in doc


def test_no_fallback_before_v3(monkeypatch):
    monkeypatch.setattr(gen_mod, "PROMPT_VERSION", "v2")
    fake_model(monkeypatch, [GOOD.replace("      - run: pytest\n", "")])
    r = generate_detailed(SAMPLES[0], max_retries=1)
    assert not r["ok"] and not r["template_fallback"]


def test_no_fallback_for_other_problems(monkeypatch):
    monkeypatch.setattr(gen_mod, "PROMPT_VERSION", "v3")
    fake_model(monkeypatch, [GOOD.replace("ubuntu-latest", "windows-latest").replace("      - run: pytest\n", "")])
    r = generate_detailed(SAMPLES[0], max_retries=1)
    assert not r["ok"] and not r["template_fallback"]


def test_joined_commands_rejected_when_strict():
    f = _facts(SAMPLES[0])
    f["strict_installs"] = True
    joined = GOOD.replace("      - run: pip install -r requirements.txt\n      - run: pytest\n",
                          "      - run: pip install -r requirements.txt && pytest\n")
    errors = checks.validate(joined, f)
    assert any("Put `pytest` alone" in e for e in errors)


def test_joined_commands_are_split_by_the_fallback(monkeypatch):
    monkeypatch.setattr(gen_mod, "PROMPT_VERSION", "v3")
    joined = GOOD.replace("      - run: pip install -r requirements.txt\n      - run: pytest\n",
                          "      - run: pip install -r requirements.txt && pytest\n")
    fake_model(monkeypatch, [joined])
    r = generate_detailed(SAMPLES[0], max_retries=1)
    assert r["ok"] and r["template_fallback"]
    assert [s.get("run") for s in yaml.safe_load(r["text"])["jobs"]["test"]["steps"] if "run" in s] == \
        ["pip install -r requirements.txt", "pytest"]


def test_prompt_version_follows_current_file(monkeypatch):
    """A rollback rewrites prompts/CURRENT: the running generator must follow it."""
    from generator import prompts as prompts_mod
    monkeypatch.setattr(gen_mod, "_PINNED_VERSION", None)
    monkeypatch.setattr(gen_mod, "PROMPT_VERSION", gen_mod._START_VERSION)
    monkeypatch.setattr(prompts_mod, "current_version", lambda: "v1")
    assert gen_mod.prompt_version() == "v1"
    monkeypatch.setattr(prompts_mod, "current_version", lambda: "v3")
    assert gen_mod.prompt_version() == "v3"
    monkeypatch.setattr(gen_mod, "_PINNED_VERSION", "v2")          # an experiment pins it
    assert gen_mod.prompt_version() == "v2"


def test_model_digest(monkeypatch):
    class Resp:
        def raise_for_status(self): pass
        def json(self): return {"models": [{"name": "other:1b", "digest": "x"},
                                           {"name": gen_mod.MODEL, "digest": "abc123"}]}
    monkeypatch.setattr(gen_mod.requests, "get", lambda *a, **k: Resp())
    assert gen_mod.model_digest() == "abc123"
    assert gen_mod.model_digest("missing:7b") is None

    def down(*a, **k):
        raise gen_mod.requests.ConnectionError("no ollama")
    monkeypatch.setattr(gen_mod.requests, "get", down)
    assert gen_mod.model_digest() is None          # never stops a run
