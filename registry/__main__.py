"""Registry command line.

    python -m registry register evaluation/results/v1__qwen...__dev.jsonl --note "baseline"
    python -m registry list
    python -m registry current
    python -m registry rollback --reason "v2 got bad feedback"

Promoting is done by the gate (python -m gate <experiment> --promote),
so nothing becomes the accepted version without passing it.
"""
from __future__ import annotations

import argparse
import json
import sys

from .store import Registry, RegistryError


def _generator_settings(prompt_version: str, model: str) -> dict | None:
    """The generator's settings, if they match the run being registered."""
    try:
        import generator
    except Exception:  # generator missing or broken: still allow registering
        return None
    s = generator.settings()
    if s["prompt_version"] != prompt_version or s["model"] != model:
        print(f"warning: generator is now {s['prompt_version']}/{s['model']}, results are "
              f"{prompt_version}/{model}; settings not recorded", file=sys.stderr)
        return None
    return s


def _fmt(x) -> str:
    return "-" if x is None else f"{x:.0%}" if isinstance(x, float) else str(x)


def main() -> int:
    p = argparse.ArgumentParser(prog="python -m registry", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register", help="record a scorer results file as an experiment")
    r.add_argument("results")
    r.add_argument("--note", default="")
    sub.add_parser("list", help="list all experiments")
    cur = sub.add_parser("current", help="show the accepted version")
    cur.add_argument("--track", choices=["api", "repair"], default="api")
    rb = sub.add_parser("rollback", help="go back to the previously accepted version")
    rb.add_argument("--reason", default="manual rollback")
    rb.add_argument("--track", choices=["api", "repair"], default="api")
    args = p.parse_args()

    reg = Registry()
    try:
        if args.cmd == "register":
            rows = reg.read_rows(args.results)
            settings = _generator_settings(rows[0].get("prompt_version"), rows[0].get("model"))
            if settings is not None and rows[0].get("agent"):
                import agent
                if rows[0]["agent"] == f"{agent.AGENT_PROMPT_VERSION}/{agent.AGENT_MODEL}":
                    settings["agent"] = agent.settings()
            rec = reg.register(args.results, settings=settings, note=args.note)
            print(f"registered {rec['experiment_id']}")
            print(f"  run pass {_fmt(rec['run_pass_rate'])}, lint pass {_fmt(rec['lint_pass_rate'])}, first try {_fmt(rec['first_try_pass_rate'])}, "
                  f"avg retries {rec['avg_retries']}, {rec['n_repos']}/{rec['n_expected']} repos, "
                  f"{rec['n_errors']} errors")
            print(f"next: python -m gate {rec['experiment_id']}")

        elif args.cmd == "list":
            accepted = {(reg.current(t) or {}).get("experiment_id") for t in ("api", "repair")}
            print("  * = accepted (api track: first run; repair track: after repairs)")
            print(f"{'':2}{'experiment':<64} {'run':>5} {'fixed':>5} {'lint':>5} {'sec':>6}  note")
            for e in reg.experiments():
                mark = "* " if e["experiment_id"] in accepted else "  "
                print(f"{mark}{e['experiment_id']:<64} {_fmt(e.get('run_pass_rate')):>5} "
                      f"{_fmt(e.get('repaired_pass_rate')):>5} {_fmt(e['lint_pass_rate']):>5} "
                      f"{e['avg_seconds']:>6}  {e['note']}")

        elif args.cmd == "current":
            cur = reg.current(args.track)
            print(json.dumps(cur, indent=2) if cur else "no accepted version yet")

        elif args.cmd == "rollback":
            prev = reg.rollback(args.reason, args.track)
            print(f"rolled back to {prev['experiment_id']} (prompts/CURRENT = {prev['prompt_version']})")
            import generator
            if prev["model"] != generator.MODEL:
                print(f"note: that version used model {prev['model']}; "
                      f"set GENERATOR_MODEL={prev['model']} to match")
    except RegistryError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
