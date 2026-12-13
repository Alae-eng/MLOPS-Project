"""Try the agent on one checked-out repo and see every step.

    python -m agent path/to/repo
    python -m agent path/to/repo --json      # full result as JSON
"""
from __future__ import annotations

import argparse
import json

from . import run_agent, settings


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m agent", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("repo", help="path to a checked-out repo")
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = p.parse_args()

    s = settings()
    print(f"agent prompt={s['agent_prompt_version']} model={s['agent_model']}")
    r = run_agent(args.repo, log=print)

    if args.json:
        print(json.dumps(r, indent=2))
        return
    print(f"\nrequired files read {len(r['required_read'])}/{len(r['required'])}, "
          f"explore steps {r['explore_steps']}, {r['seconds']} s")
    print("\nPROVEN facts:")
    for f in r["facts"]:
        print(f"  + {f['field']}: {f['value']}   ({f['file']}: {f['quote'][:70]!r})")
    print("REJECTED facts:")
    for f in r["rejected"]:
        print(f"  - {f.get('field')}: {f.get('value')}   because {f['rejected_because']}")
    if r["suggestions"]:
        print("Agent disagrees with the detectors (detectors kept):")
        for f in r["suggestions"]:
            print(f"  ? {f['field']}: {f['value']}   ({f['file']})")
    d = r["detected"]
    print("\nFINAL for the generator:")
    for k in ("version", "install_command", "test_command", "system_packages", "env_vars", "setup_steps"):
        print(f"  {k:<16} {d.get(k)}")


if __name__ == "__main__":
    main()
