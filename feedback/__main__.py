"""Feedback command line (the API uses the functions directly).

    python -m feedback stats                 votes for the version being served
    python -m feedback vote down --comment "wrong test command"
    python -m feedback check                 apply the rollback rule now
"""
import argparse
import json
import sys

from .store import FeedbackError, FeedbackStore


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats", help="vote counts")
    s.add_argument("--experiment", help="default: the version being served")
    v = sub.add_parser("vote", help="record one vote")
    v.add_argument("vote", choices=["up", "down"])
    v.add_argument("--experiment", help="default: the version being served")
    v.add_argument("--repo-url")
    v.add_argument("--comment")
    sub.add_parser("check", help="apply the rollback rule")
    args = p.parse_args()

    store = FeedbackStore()
    try:
        if args.cmd == "stats":
            out = {"serving": store.serving_version(), "policy": store.policy(),
                   "stats": store.stats(args.experiment)}
        elif args.cmd == "vote":
            out = store.record(args.vote, args.experiment, repo_url=args.repo_url, comment=args.comment)
        else:
            out = store.check() or {"action": None, "stats": store.stats()}
    except FeedbackError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
