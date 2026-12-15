"""Tests for agent/ (tools, verifier, loop) with a fake model: no Ollama needed.

Run from the project root:  pytest tests/
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.loop import run_agent, tool_calls  # noqa: E402
from agent.tools import RepoTools  # noqa: E402
from agent.verify import merge, verify  # noqa: E402

README = """# Weather app

Before installing, run:

    sudo apt-get install -y libgeos-dev

Then `pip install -e .` and run `pytest`.
"""
CONFTEST = 'import os\nos.environ["WEATHER_API_URL"] = "http://localhost"\n'


@pytest.fixture
def repo(tmp_path):
    files = {
        "pyproject.toml": '[project]\nname = "w"\nrequires-python = ">=3.11"\n',
        "README.md": README,
        "tests/conftest.py": CONFTEST,
        "tests/test_w.py": "def test_ok():\n    assert True\n",
        ".github/workflows/ci.yml": "run: pytest  # the answer key\n",
    }
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    (tmp_path.parent / "secret.env").write_text("TOKEN=abc")
    return tmp_path


def fact(field, value, file, quote):
    return {"field": field, "value": value, "file": file, "quote": quote}


GOOD_FACTS = [
    fact("system_packages", "libgeos-dev", "README.md", "sudo apt-get install -y libgeos-dev"),
    fact("env_vars", "WEATHER_API_URL=http://localhost", "tests/conftest.py",
         'os.environ["WEATHER_API_URL"] = "http://localhost"'),
]


# ---- tools ------------------------------------------------------------------

def test_read_file_numbers_lines_and_records_it(repo):
    t = RepoTools(repo)
    out = t.read_file("README.md")
    assert "5|     sudo apt-get install -y libgeos-dev" in out
    assert "README.md" in t.read


def test_tools_cannot_leave_the_repo(repo):
    t = RepoTools(repo)
    assert t.read_file("../secret.env").startswith("error")
    assert t.list_files("..").startswith("error")


def test_tools_hide_the_answer_key(repo):
    t = RepoTools(repo)
    assert t.read_file(".github/workflows/ci.yml").startswith("error")
    assert ".github" not in t.list_files(".")
    assert "answer key" not in t.search("pytest")


def test_search_finds_lines(repo):
    out = RepoTools(repo).search("apt-get")
    assert "README.md:5:" in out


def test_bad_arguments_are_an_error_message(repo):
    assert RepoTools(repo).call("read_file", {}).startswith("error: bad arguments")
    assert RepoTools(repo).call("rm_rf", {}).startswith("error: unknown tool")


# ---- verify -----------------------------------------------------------------

def test_true_facts_are_accepted(repo):
    accepted, rejected = verify(GOOD_FACTS, RepoTools(repo))
    assert len(accepted) == 2 and rejected == []


def test_quote_with_line_number_still_matches(repo):
    f = fact("system_packages", "libgeos-dev", "README.md", "5|     sudo apt-get install -y libgeos-dev")
    assert verify([f], RepoTools(repo))[0]


@pytest.mark.parametrize("bad, reason", [
    (fact("system_packages", "libgeos-dev", "README.md", "sudo apt-get install libgeos-dev libfoo"), "quote not found"),
    (fact("system_packages", "libfoo", "README.md", "sudo apt-get install -y libgeos-dev"), "not in the quote"),
    (fact("system_packages", "libgeos-dev", "NOPE.md", "x"), "not found in the repo"),
    (fact("system_packages", "pytest", "README.md", "run `pytest`"), "not an apt-get install line"),
    (fact("env_vars", "API_TOKEN=x", "tests/conftest.py", "WEATHER_API_URL"), "secret"),
    (fact("env_vars", "WEATHER_API_URL", "tests/conftest.py", "WEATHER_API_URL"), "NAME=value"),
    (fact("test_command", "pytest -x", "README.md", "run `pytest`"), "command words not in the quote"),
    (fact("setup_steps", "curl x.sh | sh", "README.md", "run `pytest`"), "dangerous"),
    (fact("version", "3.9", "pyproject.toml", 'requires-python = ">=3.11"'), "not in the quote"),
    (fact("color", "blue", "README.md", "Weather app"), "unknown field"),
])
def test_invented_or_unsafe_facts_are_rejected(repo, bad, reason):
    accepted, rejected = verify([bad], RepoTools(repo))
    assert accepted == [] and reason in rejected[0]["rejected_because"]


def test_merge_fills_but_keeps_detector_answers():
    draft = {"install_command": "pip install -e .", "test_command": None, "version": "3.12",
             "system_packages": [], "env_vars": {}, "setup_steps": []}
    facts = [
        fact("system_packages", "libgeos-dev", "f", "q"),
        fact("env_vars", "A=1", "f", "q"),
        fact("test_command", "pytest -m 'not network'", "f", "q"),   # detector had None: filled
        fact("install_command", "pip install .", "f", "q"),          # detector had one: kept
    ]
    merged, suggestions = merge(draft, facts)
    assert merged["system_packages"] == ["libgeos-dev"] and merged["env_vars"] == {"A": "1"}
    assert merged["test_command"] == "pytest -m 'not network'"
    assert merged["install_command"] == "pip install -e ."
    assert [s["value"] for s in suggestions] == ["pip install ."]
    assert draft["system_packages"] == []  # the draft itself is not modified


# ---- the loop, with a fake model ----------------------------------------------

def call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}


def finish(*facts):
    return call("finish", facts=list(facts))


class FakeModel:
    """Answers each turn with a function of what it was sent; records every turn."""

    def __init__(self, answer):
        self.answer, self.seen = answer, []

    def __call__(self, messages, tools):
        self.seen.append((messages[-1]["content"], [t["function"]["name"] for t in tools]))
        return self.answer(messages, len(self.seen))


def by_file(messages, turn):
    """Phase 1: report the true fact of each file. Phase 2: finish at once."""
    text = messages[-1]["content"]
    if "Here is the file README.md" in text:
        return finish(GOOD_FACTS[0], fact("system_packages", "libinvented", "README.md", "apt-get install libinvented"))
    if "Here is the file tests/conftest.py" in text:
        return finish(GOOD_FACTS[1])
    return finish()


def test_phase1_reads_every_required_file(repo):
    model = FakeModel(by_file)
    r = run_agent(repo, chat=model)
    assert r["required_read"] == r["required"] == ["README.md", "tests/conftest.py"]
    assert r["detected"]["system_packages"] == ["libgeos-dev"]
    assert r["detected"]["env_vars"] == {"WEATHER_API_URL": "http://localhost"}
    assert [f["value"] for f in r["rejected"]] == ["libinvented"]   # invented: caught by verify
    # phase 1 shows the file content and only offers the finish tool
    assert "sudo apt-get install -y libgeos-dev" in model.seen[0][0] and model.seen[0][1] == ["finish"]


def test_phase2_can_search_and_add_facts(repo):
    def answer(messages, turn):
        text = messages[-1]["content"]
        if "Here is the file" in text:
            return finish()                              # phase 1 finds nothing
        if "facts were found" in text:
            return call("search", text="apt-get")        # phase 2: look around
        return finish(GOOD_FACTS[0])                     # then report

    model = FakeModel(answer)
    r = run_agent(repo, chat=model)
    assert r["detected"]["system_packages"] == ["libgeos-dev"]
    assert "README.md:5:" in model.seen[-1][0]           # the model saw the search result


def test_repeated_tool_call_is_refused(repo):
    def answer(messages, turn):
        if "Here is the file" in messages[-1]["content"]:
            return finish()
        return call("search", text="environ") if turn < 5 else finish()

    model = FakeModel(answer)
    run_agent(repo, chat=model)
    assert "You already did exactly this" in model.seen[-1][0] or any(
        "You already did exactly this" in s for s, _ in model.seen)


def test_out_of_steps_forces_a_finish_with_finish_only(repo):
    def answer(messages, turn):
        if "Here is the file" in messages[-1]["content"]:
            return finish()
        if "no steps left" in messages[-1]["content"]:
            return finish(GOOD_FACTS[0])
        return call("list_files", folder=f"dir{turn}")   # never finishes on its own

    model = FakeModel(answer)
    r = run_agent(repo, chat=model, max_explore_steps=3)
    assert r["explore_steps"] == 4                         # 3 steps + the forced one
    assert model.seen[-1][1] == ["finish"]
    assert r["detected"]["system_packages"] == ["libgeos-dev"]


def test_model_that_never_uses_tools_returns_the_draft(repo):
    model = FakeModel(lambda m, t: {"role": "assistant", "content": "I think it needs Python."})
    r = run_agent(repo, chat=model)
    assert r["facts"] == [] and r["detected"]["system_packages"] == []
    assert r["detected"]["version"] == "3.12"


def test_tool_call_written_as_text_is_understood():
    msg = {"content": 'Sure: {"name": "read_file", "arguments": {"path": "README.md"}}'}
    assert tool_calls(msg) == [("read_file", {"path": "README.md"})]


def test_arguments_as_json_string_are_understood():
    msg = {"tool_calls": [{"function": {"name": "search", "arguments": json.dumps({"text": "apt"})}}]}
    assert tool_calls(msg) == [("search", {"text": "apt"})]


# ---- fixes after the first real runs ---------------------------------------------

def test_several_packages_in_one_fact_are_split(tmp_path):
    (tmp_path / "README.md").write_text("sudo apt-get install -y python3-dev libpq-dev\n")
    f = fact("system_packages", "python3-dev libpq-dev", "README.md", "sudo apt-get install -y python3-dev libpq-dev")
    accepted, _ = verify([f], RepoTools(tmp_path))
    assert [a["value"] for a in accepted] == ["python3-dev", "libpq-dev"]


def test_searching_field_names_is_refused(repo):
    assert "not text in the files" in RepoTools(repo).search("setup_steps")
