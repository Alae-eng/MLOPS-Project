"""Quality gate command line. Exit code 0 = accept, 1 = reject.

    python -m gate <experiment-id-or-file>            check a candidate
    python -m gate <experiment-id-or-file> --promote  check, and accept it if it passes
    python -m gate --ci                               check the committed state (for GitHub Actions)
"""
from __future__ import annotations

import argparse
import sys

from registry import Registry, RegistryError

from .rules import check, check_committed


def main() -> int:
    p = argparse.ArgumentParser(prog="python -m gate", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment", nargs="?", help="experiment id or path to its JSON file")
    p.add_argument("--promote", action="store_true", help="make it the accepted version if it passes")
    p.add_argument("--ci", action="store_true", help="check registry/current.json against the repo")
    args = p.parse_args()
    if args.ci == bool(args.experiment):
        p.error("give either an experiment or --ci")

    reg = Registry()

    if args.ci:
        reasons = check_committed(reg)
        if reasons is None:
            print("gate: no accepted version yet (registry/current.json missing), nothing to check")
            return 0
        label = f"accepted version {reg.current()['experiment_id']}"
    else:
        try:
            candidate = reg.load(args.experiment)
        except RegistryError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        reasons = check(candidate, reg)
        label = candidate["experiment_id"]

    if reasons:
        print(f"gate: REJECT {label}")
        for r in reasons:
            print(f"  - {r}")
        return 1

    print(f"gate: ACCEPT {label}")
    if args.promote:
        reg.promote(candidate)
        if reg.track_of(candidate) == "api":
            print(f"promoted (api track): registry/current.json and prompts/CURRENT now point to "
                  f"{candidate['prompt_version']}")
        else:
            print(f"promoted (repair track): {reg.current_file('repair').relative_to(reg.root).as_posix()} "
                  f"now points to {candidate['experiment_id']}; the API version is unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
