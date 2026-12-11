"""Try the generator on the sample detector dicts.

    python -m generator                  # all samples
    python -m generator --sample 2       # one sample
    python -m generator --max-retries 0  # no retry loop (baseline)
    python -m generator --show           # print each workflow
"""
from __future__ import annotations

import argparse

from . import generate_detailed, settings
from .samples import SAMPLES


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", type=int, help="index into SAMPLES (default: all)")
    p.add_argument("--max-retries", type=int, help="override MAX_RETRIES")
    p.add_argument("--show", action="store_true", help="print the generated YAML")
    args = p.parse_args()

    s = settings()
    print(f"prompt={s['prompt_version']}  model={s['model']}  max_retries={args.max_retries if args.max_retries is not None else s['max_retries']}")

    indices = [args.sample] if args.sample is not None else range(len(SAMPLES))
    passed = 0
    for i in indices:
        r = generate_detailed(SAMPLES[i], max_retries=args.max_retries)
        passed += r["ok"]
        status = "OK  " if r["ok"] else "FAIL"
        print(f"[{i}] {status} retries={r['retries']} {r['seconds']:6.1f}s  "
              f"{SAMPLES[i]['package_manager']:<6} {SAMPLES[i]['test_command']}")
        for e in r["errors"]:
            print(f"      - {e}")
        if args.show:
            print("-" * 60 + "\n" + r["text"] + "-" * 60)

    if not r["actionlint_used"]:
        print("\nnote: actionlint not found on PATH (or ACTIONLINT), so only the built-in checks ran.")
    print(f"\n{passed}/{len(indices)} passed")


if __name__ == "__main__":
    main()
