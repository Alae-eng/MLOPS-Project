"""Tests for feedback/: votes, stats, automatic rollback, alert."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from feedback import FeedbackError, FeedbackStore  # noqa: E402
from registry import Registry  # noqa: E402

DEV = ["a/one", "a/two"]


@pytest.fixture
def root(tmp_path):
    (tmp_path / "dataset").mkdir()
    (tmp_path / "dataset" / "repos.json").write_text(json.dumps([{"full_name": r, "split": "dev"} for r in DEV]))
    (tmp_path / "prompts").mkdir()
    for v in ("v1", "v2"):
        (tmp_path / "prompts" / f"{v}.txt").write_text(f"prompt {v}")
    (tmp_path / "prompts" / "CURRENT").write_text("v1\n")
    (tmp_path / "gate").mkdir()
    (tmp_path / "gate" / "policy.json").write_text(json.dumps({"feedback": {"min_votes": 4, "max_down_rate": 0.5}}))
    return tmp_path


def accept(root, prompt):
    """Register and promote a fake experiment for this prompt version."""
    reg = Registry(root)
    path = root / f"{prompt}.jsonl"
    path.write_text("\n".join(json.dumps({"repo": r, "lint_ok": True, "retries": 0, "run_ok": True,
                                          "seconds": 1.0, "prompt_version": prompt, "model": "m"})
                              for r in DEV) + "\n")
    rec = reg.register(path)
    reg.promote(rec)
    return rec["experiment_id"]


def store(root):
    return FeedbackStore(root, votes_file=root / "feedback" / "votes.jsonl")


def test_vote_is_saved_for_the_served_version(root):
    v1 = accept(root, "v1")
    out = store(root).record("up", request_id="r1", comment="nice")
    assert out["vote"]["experiment_id"] == v1 and out["action"] is None
    assert out["stats"] == {"experiment_id": v1, "since": out["stats"]["since"], "n_votes": 1,
                            "up": 1, "down": 0, "down_rate": 0.0}


def test_bad_vote_and_unknown_version_rejected(root):
    accept(root, "v1")
    with pytest.raises(FeedbackError, match="vote must be"):
        store(root).record("meh")
    with pytest.raises(FeedbackError, match="no experiment"):
        store(root).record("up", experiment_id="nope")


def test_no_accepted_version(root):
    with pytest.raises(FeedbackError, match="nothing to vote on"):
        store(root).record("up")


def test_too_few_votes_do_nothing(root):
    accept(root, "v1")
    v2 = accept(root, "v2")
    s = store(root)
    for _ in range(3):  # min_votes is 4
        assert s.record("down")["action"] is None
    assert s.serving_version()["experiment_id"] == v2


def test_bad_feedback_rolls_back(root):
    v1 = accept(root, "v1")
    v2 = accept(root, "v2")
    s = store(root)
    s.record("up")
    s.record("down")
    s.record("down")
    out = s.record("down")       # 3/4 down = 75% > 50%
    assert out["action"]["action"] == "rollback"
    assert out["action"]["from"] == v2 and out["action"]["to"] == v1
    assert s.serving_version()["experiment_id"] == v1
    assert (root / "prompts" / "CURRENT").read_text().strip() == "v1"   # the API serves v1 now
    last = Registry(root).history()[-1]
    assert last["action"] == "rollback" and last["reason"].startswith("feedback: 3/4")


def test_exactly_at_threshold_does_not_roll_back(root):
    accept(root, "v1")
    v2 = accept(root, "v2")
    s = store(root)
    for vote in ("up", "up", "down", "down"):   # 50% is not MORE than 50%
        s.record(vote)
    assert s.serving_version()["experiment_id"] == v2


def test_votes_for_an_old_version_do_not_count(root):
    v1 = accept(root, "v1")
    v2 = accept(root, "v2")
    s = store(root)
    for _ in range(5):
        assert s.record("down", experiment_id=v1)["action"] is None
    assert s.serving_version()["experiment_id"] == v2
    assert s.stats()["n_votes"] == 0 and s.stats(v1)["n_votes"] == 5


def test_nothing_to_roll_back_to_writes_one_alert(root):
    v1 = accept(root, "v1")
    s = store(root)
    for _ in range(4):
        out = s.record("down")
    assert out["action"]["action"] == "alert" and out["action"]["new"] is True
    assert s.record("down")["action"]["new"] is False      # alert only once
    alerts = [h for h in Registry(root).history() if h["action"] == "alert"]
    assert len(alerts) == 1 and alerts[0]["experiment_id"] == v1
    assert s.serving_version()["experiment_id"] == v1


def test_policy_defaults_when_missing(root):
    (root / "gate" / "policy.json").write_text("{}")
    assert store(root).policy() == {"min_votes": 20, "max_down_rate": 0.5}
