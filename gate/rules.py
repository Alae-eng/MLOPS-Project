"""The quality gate: should a candidate generator version be accepted?

A candidate is an experiment record from registry/. It is accepted only if:

  1. the run is complete (every repo of the split, no infrastructure errors),
  2. it ran on the split named in gate/policy.json,
  3. it ran on today's dataset (same dataset_sha as dataset/repos.json),
  4. its prompt file was not edited after it was scored (same prompt_sha),
  5. its lint pass rate reaches the minimum in gate/policy.json,
  6. it is not worse than the accepted version (registry/current.json),
     which must have been scored on the same dataset to be comparable.

check() and check_committed() return a list of reasons to reject:
an empty list means accept.
"""
from __future__ import annotations

import json
from pathlib import Path

from registry import Registry


def load_policy(reg: Registry) -> dict:
    return json.loads((reg.root / "gate" / "policy.json").read_text(encoding="utf-8"))


def _pct(x) -> str:
    return "none" if x is None else f"{x:.1%}"


def _common(record: dict, reg: Registry, policy: dict) -> list[str]:
    """Rules 2-5, shared by both checks."""
    reasons = []
    if record["split"] != policy["split"]:
        reasons.append(f"scored on split '{record['split']}', the gate uses '{policy['split']}'")
    if record["dataset_sha"] != reg.dataset_sha():
        reasons.append("dataset/repos.json changed since this run: score it again")
    prompt_sha_now = reg.prompt_sha(record["prompt_version"])
    if prompt_sha_now is None:
        reasons.append(f"prompts/{record['prompt_version']}.txt does not exist")
    elif prompt_sha_now != record["prompt_sha"]:
        reasons.append(f"prompts/{record['prompt_version']}.txt was edited after it was scored: "
                       "copy it to a new version instead")
    rate, minimum = record["lint_pass_rate"], policy["min_lint_pass_rate"]
    if rate is None or rate < minimum:
        reasons.append(f"lint pass rate {_pct(rate)} is below the minimum {_pct(minimum)}")
    return reasons


def check(candidate: dict, reg: Registry, policy: dict | None = None) -> list[str]:
    """Run before promoting a candidate."""
    policy = policy or load_policy(reg)
    reasons = []
    if candidate["n_errors"]:
        reasons.append(f"{candidate['n_errors']} repos hit infrastructure errors: fix and score again")
    if not candidate["complete"]:
        reasons.append(f"covers {candidate['n_repos']} of {candidate['n_expected']} "
                       f"'{candidate['split']}' repos")
    reasons += _common(candidate, reg, policy)

    current = reg.current()
    if current and current["experiment_id"] != candidate["experiment_id"]:
        if current["dataset_sha"] != candidate["dataset_sha"] or current["split"] != candidate["split"]:
            reasons.append(f"the accepted version ({current['experiment_id']}) was scored on a different "
                           "dataset or split: score it again on this one so the two can be compared")
        elif (candidate["lint_pass_rate"] or 0) < (current["lint_pass_rate"] or 0):
            reasons.append(f"worse than the accepted version: {_pct(candidate['lint_pass_rate'])} < "
                           f"{_pct(current['lint_pass_rate'])} ({current['experiment_id']})")
    return reasons


def check_committed(reg: Registry, policy: dict | None = None) -> list[str] | None:
    """Run in CI: is the committed state consistent and good enough?

    Returns None when no version has been accepted yet (nothing to check).
    Rule 6 (not worse) is enforced when promoting, so it isn't repeated here:
    a rollback may legitimately return to a lower-scoring version.
    """
    policy = policy or load_policy(reg)
    current = reg.current()
    if current is None:
        return None
    reasons = []
    live = reg.current_prompt_version()
    if current["prompt_version"] != live:
        reasons.append(f"prompts/CURRENT says {live} but registry/current.json accepts "
                       f"{current['prompt_version']}: run the gate on a scored {live} experiment")
    reasons += _common(current, reg, policy)
    return reasons
