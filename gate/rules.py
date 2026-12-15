"""The quality gate: should a candidate generator version be accepted?

A candidate is an experiment record from registry/. It is accepted only if:

  1. it covers every repo of the split, and at most max_error_rate of them hit
     infrastructure errors (e.g. a repo that can't be cloned on this machine),
  2. it ran on the split named in gate/policy.json,
  3. it ran on today's dataset (same dataset_sha as dataset/repos.json),
  4. its prompt file was not edited after it was scored (same prompt_sha), and
     it was produced by committed code (code_sha, not code_dirty), so it can
     be re-run exactly,
  5. its scores reach the minimums: its track's metric (below) and the lint
     pass rate (the file is valid),
  6. compared with the accepted version OF THE SAME TRACK, scored on the same
     dataset and the same repos:
       - its metric is not lower, and
       - on a tie, it is not much slower (max_slowdown_on_tie): an equal
         score is no reason to switch to something slower.
     Rule 6 is skipped when the candidate is the accepted version itself scored
     again (same prompt, prompt text, model, agent and repair: see same_version()).

Two tracks (see registry.Registry.track_of), each with its own accepted version:
  api     the generator the API serves (no repairs): metric = run_pass_rate,
          the FIRST run. Accepting one updates registry/current.json and
          prompts/CURRENT.
  repair  the offline repair loop: metric = repaired_pass_rate, the result
          AFTER repairs. Accepting one updates registry/current-repair.json.

check() and check_committed() return a list of reasons to reject:
an empty list means accept.
"""
from __future__ import annotations

import json

from registry import Registry


def load_policy(reg: Registry) -> dict:
    return json.loads((reg.root / "gate" / "policy.json").read_text(encoding="utf-8"))


def _pct(x) -> str:
    return "none" if x is None else f"{x:.1%}"


def _track(record: dict, policy: dict) -> tuple[str, dict]:
    track = Registry.track_of(record)
    return track, policy["tracks"][track]


def _common(record: dict, reg: Registry, policy: dict) -> list[str]:
    """Rules 2-5, shared by both checks."""
    _, rules = _track(record, policy)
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
    if record.get("code_dirty"):
        reasons.append("scored with uncommitted code changes: nobody could re-run it exactly. "
                       "Commit, then score again")

    value = record.get(rules["metric"])
    if value is None:
        reasons.append(f"no {rules['metric']}: score it with --run (the gate compares workflows that really run)")
    elif value < rules["min"]:
        reasons.append(f"{rules['metric']} {_pct(value)} is below the minimum {_pct(rules['min'])}")
    lint_rate = record.get("lint_pass_rate")
    if lint_rate is None or lint_rate < policy["min_lint_pass_rate"]:
        reasons.append(f"lint pass rate {_pct(lint_rate)} is below the minimum {_pct(policy['min_lint_pass_rate'])}")
    return reasons


VERSION_FIELDS = ("prompt_version", "prompt_sha", "model", "agent", "repair")


def same_version(a: dict, b: dict) -> bool:
    """Same prompt (and same prompt text), model, agent and repair loop: the same generator.

    A candidate like that is the accepted version measured again (for example by CT
    on GitHub's runner instead of a PC), not a challenger: rule 6 is skipped, and
    promoting it makes this new measurement the baseline later candidates are compared with.
    """
    return all(a.get(k) == b.get(k) for k in VERSION_FIELDS)


def check(candidate: dict, reg: Registry, policy: dict | None = None) -> list[str]:
    """Run before promoting a candidate."""
    policy = policy or load_policy(reg)
    track, rules = _track(candidate, policy)
    metric, time_key = rules["metric"], rules["time"]
    reasons = []
    if not candidate["complete"]:
        reasons.append(f"covers {candidate['n_repos']} of {candidate['n_expected']} "
                       f"'{candidate['split']}' repos")
    error_rate = candidate["n_errors"] / max(candidate["n_repos"], 1)
    if error_rate > policy["max_error_rate"]:
        reasons.append(f"{candidate['n_errors']} repos hit infrastructure errors ({_pct(error_rate)}, "
                       f"max {_pct(policy['max_error_rate'])}): fix and score again")
    reasons += _common(candidate, reg, policy)

    current = reg.current(track)
    current_rec = reg.load(current["experiment_id"]) if current else None
    if current_rec and current["experiment_id"] != candidate["experiment_id"] \
            and not same_version(candidate, current_rec):
        same_data = (current_rec["dataset_sha"] == candidate["dataset_sha"]
                     and current_rec["split"] == candidate["split"]
                     and current_rec.get("error_repos", []) == candidate.get("error_repos", []))
        if not same_data:
            reasons.append(f"the accepted version ({current['experiment_id']}) was scored on a different "
                           "dataset, split or set of repos: score it again so the two can be compared")
        else:
            new, old = candidate.get(metric) or 0, current_rec.get(metric) or 0
            if new < old:
                reasons.append(f"worse than the accepted version: {metric} {_pct(new)} < {_pct(old)} "
                               f"({current['experiment_id']})")
            elif new == old and candidate.get(time_key) and current_rec.get(time_key):
                slowdown = candidate[time_key] / current_rec[time_key]
                if slowdown > policy["max_slowdown_on_tie"]:
                    reasons.append(f"same {metric} as the accepted version ({_pct(new)}) but {slowdown:.1f}x "
                                   f"slower ({candidate[time_key]} s vs {current_rec[time_key]} s "
                                   "per repo): no reason to switch")
    return reasons


def check_committed(reg: Registry, policy: dict | None = None) -> list[str] | None:
    """Run in CI: is the committed state consistent and good enough?

    Returns None when no version has been accepted yet (nothing to check).
    Rule 6 (not worse) is enforced when promoting, so it isn't repeated here:
    a rollback may legitimately return to a lower-scoring version.
    """
    policy = policy or load_policy(reg)
    current = reg.current("api")
    repair = reg.current("repair")
    if current is None and repair is None:
        return None
    reasons = []
    if current is not None:
        live = reg.current_prompt_version()
        if current["prompt_version"] != live:
            reasons.append(f"prompts/CURRENT says {live} but registry/current.json accepts "
                           f"{current['prompt_version']}: run the gate on a scored {live} experiment")
        reasons += _common(reg.load(current["experiment_id"]), reg, policy)
    if repair is not None:
        reasons += [f"repair track: {r}" for r in _common(reg.load(repair["experiment_id"]), reg, policy)]
    return reasons
