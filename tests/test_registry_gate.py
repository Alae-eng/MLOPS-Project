"""Tests for registry/ and gate/, on a throwaway copy of the project layout.

Run from the project root:  pytest tests/
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gate import check, check_committed  # noqa: E402
from registry import Registry, RegistryError  # noqa: E402

DEV = ["a/one", "a/two", "a/three", "a/four"]
FINAL = ["b/five", "b/six"]
POLICY = {"split": "dev", "metric": "run_pass_rate", "min_run_pass_rate": 0.5, "min_lint_pass_rate": 0.5,
          "max_error_rate": 0.1, "max_slowdown_on_tie": 1.2}


@pytest.fixture
def reg(tmp_path):
    (tmp_path / "dataset").mkdir()
    repos = [{"full_name": r, "split": "dev"} for r in DEV] + [{"full_name": r, "split": "final"} for r in FINAL]
    (tmp_path / "dataset" / "repos.json").write_text(json.dumps(repos))
    (tmp_path / "prompts").mkdir()
    for v in ("v1", "v2", "v3"):
        (tmp_path / "prompts" / f"{v}.txt").write_text(f"prompt {v}")
    (tmp_path / "prompts" / "CURRENT").write_text("v1\n")
    (tmp_path / "gate").mkdir()
    (tmp_path / "gate" / "policy.json").write_text(json.dumps(POLICY))
    return Registry(tmp_path)


def results(reg, name, passes, prompt="v1", model="qwen2.5-coder:3b", repos=DEV, retries=0, error_on=(),
            seconds=10.0, run=True):
    """Write a fake scorer file: the first `passes` repos lint OK and run OK."""
    path = reg.root / f"{name}.jsonl"
    rows = []
    for i, repo in enumerate(repos):
        row = {"repo": repo, "lint_ok": i < passes, "retries": retries, "run_ok": (i < passes) if run else None,
               "seconds": seconds, "prompt_version": prompt, "model": model}
        if repo in error_on:
            row["error"] = "Ollama not reachable"
        rows.append(json.dumps(row))
    path.write_text("\n".join(rows) + "\n")
    return path


# ---- summarize / register -------------------------------------------------

def test_summary_numbers(reg):
    rec = reg.register(results(reg, "r", passes=3, retries=1))
    assert rec["split"] == "dev" and rec["complete"]
    assert rec["lint_pass_rate"] == 0.75
    assert rec["first_try_pass_rate"] == 0.0  # every pass needed a retry
    assert rec["avg_retries"] == 1
    assert rec["dataset_sha"] == reg.dataset_sha()
    assert ":" not in rec["experiment_id"]  # Windows-safe file name


def test_error_rows_are_not_model_failures(reg):
    rec = reg.register(results(reg, "r", passes=3, error_on={"a/four"}))
    assert rec["n_errors"] == 1 and rec["lint_pass_rate"] == 1.0


def test_mixed_versions_rejected(reg):
    path = results(reg, "r", passes=2)
    path.write_text(path.read_text().replace('"v1"', '"v2"', 1))
    with pytest.raises(RegistryError, match="prompt_version"):
        reg.register(path)


def test_unknown_repo_rejected(reg):
    with pytest.raises(RegistryError, match="not in dataset"):
        reg.register(results(reg, "r", passes=1, repos=["zz/unknown"]))


def test_same_second_does_not_overwrite(reg):
    a = reg.register(results(reg, "r", passes=2))
    b = reg.register(results(reg, "r", passes=2))
    assert a["experiment_id"] != b["experiment_id"]
    assert len(reg.experiments()) == 2


def test_dataset_sha_ignores_line_endings(reg):
    before = reg.dataset_sha()
    reg.repos_json.write_bytes(reg.repos_json.read_bytes().replace(b"\n", b"\r\n"))
    assert reg.dataset_sha() == before


# ---- gate -----------------------------------------------------------------

def test_first_version_accepted(reg):
    rec = reg.register(results(reg, "r", passes=3))
    assert check(rec, reg) == []


def test_below_minimum_rejected(reg):
    rec = reg.register(results(reg, "r", passes=1))
    assert any("below the minimum" in r for r in check(rec, reg))


def test_worse_than_current_rejected(reg):
    reg.promote(reg.register(results(reg, "r1", passes=4)))
    worse = reg.register(results(reg, "r2", passes=3, prompt="v2"))
    assert any("worse than the accepted" in r for r in check(worse, reg))


def test_tie_but_much_slower_rejected(reg):
    reg.promote(reg.register(results(reg, "r1", passes=3)))
    slow = reg.register(results(reg, "r2", passes=3, prompt="v2", seconds=30.0))
    assert any("slower" in r for r in check(slow, reg))


def test_no_run_results_rejected(reg):
    rec = reg.register(results(reg, "r", passes=4, run=False))
    assert any("no run results" in r for r in check(rec, reg))


def test_few_errors_tolerated_if_same_repos(reg, monkeypatch):
    policy = {**POLICY, "max_error_rate": 0.3}
    reg.promote(reg.register(results(reg, "r1", passes=3, error_on={"a/four"})))
    same = reg.register(results(reg, "r2", passes=3, prompt="v2", error_on={"a/four"}))
    other = reg.register(results(reg, "r3", passes=3, prompt="v3", error_on={"a/one"}))
    assert check(same, reg, policy) == []
    assert any("different" in r for r in check(other, reg, policy))


def test_equal_or_better_accepted(reg):
    reg.promote(reg.register(results(reg, "r1", passes=3)))
    assert check(reg.register(results(reg, "r2", passes=3, prompt="v2")), reg) == []


def test_incomplete_and_errors_rejected(reg):
    rec = reg.register(results(reg, "r", passes=3, repos=DEV[:3], error_on={"a/one"}))
    reasons = check(rec, reg)
    assert any("infrastructure errors" in r for r in reasons)
    assert any("covers 3 of 4" in r for r in reasons)


def test_wrong_split_rejected(reg):
    rec = reg.register(results(reg, "r", passes=2, repos=FINAL))
    assert any("split 'final'" in r for r in check(rec, reg))


def test_dataset_changed_rejected(reg):
    rec = reg.register(results(reg, "r", passes=3))
    reg.repos_json.write_text(reg.repos_json.read_text().replace("a/one", "a/uno"))
    assert any("changed since this run" in r for r in check(rec, reg))


def test_prompt_edited_after_scoring_rejected(reg):
    rec = reg.register(results(reg, "r", passes=3))
    (reg.prompts_dir / "v1.txt").write_text("sneaky edit")
    assert any("edited after it was scored" in r for r in check(rec, reg))


# ---- promote / rollback / CI check ----------------------------------------

def test_promote_updates_current_and_prompt_pointer(reg):
    rec = reg.register(results(reg, "r", passes=3, prompt="v2"))
    reg.promote(rec)
    assert reg.current()["experiment_id"] == rec["experiment_id"]
    assert reg.current_prompt_version() == "v2"
    assert check_committed(reg) == []


def test_rollback_goes_back_one_version_at_a_time(reg):
    v1 = reg.register(results(reg, "r1", passes=2, prompt="v1"))
    v2 = reg.register(results(reg, "r2", passes=3, prompt="v2"))
    v3 = reg.register(results(reg, "r3", passes=4, prompt="v3"))
    for rec in (v1, v2, v3):
        reg.promote(rec)
    assert reg.rollback()["experiment_id"] == v2["experiment_id"]
    assert reg.current_prompt_version() == "v2"
    assert reg.rollback()["experiment_id"] == v1["experiment_id"]
    with pytest.raises(RegistryError, match="nothing to roll back"):
        reg.rollback()


def test_promoting_current_again_is_a_no_op(reg):
    v1 = reg.register(results(reg, "r1", passes=2, prompt="v1"))
    v2 = reg.register(results(reg, "r2", passes=3, prompt="v2"))
    reg.promote(v1)
    reg.promote(v2)
    reg.promote(v2)  # again
    assert reg.rollback()["experiment_id"] == v1["experiment_id"]


def test_ci_check_catches_unscored_prompt_switch(reg):
    reg.promote(reg.register(results(reg, "r", passes=3)))
    (reg.prompts_dir / "CURRENT").write_text("v2\n")  # switched without scoring v2
    assert any("prompts/CURRENT says v2" in r for r in check_committed(reg))


def test_ci_check_with_nothing_accepted(reg):
    assert check_committed(reg) is None


def test_agent_runs_are_separate_experiments(reg):
    plain = reg.register(results(reg, "r1", passes=3))
    path = results(reg, "r2", passes=3)
    path.write_text("".join(
        json.dumps({**json.loads(l), "agent": "agent-v1/qwen2.5-coder:7b"}) + "\n"
        for l in path.read_text().splitlines()))
    with_agent = reg.register(path)
    assert plain["agent"] is None and with_agent["agent"] == "agent-v1/qwen2.5-coder:7b"
    assert "agent-agent-v1" in with_agent["experiment_id"]
    reg.promote(with_agent)
    assert reg.current()["agent"] == "agent-v1/qwen2.5-coder:7b"


def test_rescoring_the_accepted_version_is_not_compared(reg, monkeypatch):
    # accepted v1 was scored on a PC where a/four could not be cloned;
    # CT scores the same v1 again on another machine, where every repo works
    policy = {**POLICY, "max_error_rate": 0.3}
    reg.promote(reg.register(results(reg, "pc", passes=3, error_on={"a/four"})))
    again = reg.register(results(reg, "ci", passes=3))
    assert check(again, reg, policy) == []
    # a different prompt on that other set of repos is still not comparable
    other = reg.register(results(reg, "ci2", passes=3, prompt="v2"))
    assert any("different" in r for r in check(other, reg, policy))
    # and a re-score must still reach the minimums
    low = reg.register(results(reg, "ci3", passes=1))
    assert any("below the minimum" in r for r in check(low, reg, policy))
