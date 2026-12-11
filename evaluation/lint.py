"""Run actionlint on one workflow file.

actionlint is found via the ACTIONLINT environment variable, then the PATH, then
tools/actionlint/ (where it is downloaded on Windows; the folder is not committed).
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_actionlint():
    candidates = [os.environ.get("ACTIONLINT"), shutil.which("actionlint"),
                  ROOT / "tools" / "actionlint" / "actionlint.exe",
                  ROOT / "tools" / "actionlint" / "actionlint"]
    for c in candidates:
        if c and Path(c).is_file():
            return str(c)
    raise FileNotFoundError("actionlint not found: install it or set ACTIONLINT=/path/to/actionlint")


def lint(path):
    """Return the list of actionlint errors for a workflow file ([] means it passed)."""
    result = subprocess.run(
        [find_actionlint(), "-no-color", "-format", "{{json .}}", str(path)],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode == 0:
        return []
    if result.returncode == 1:      # lint errors found
        return [f"{e['line']}:{e['column']} {e['message']} [{e['kind']}]"
                for e in json.loads(result.stdout or "[]")]
    raise RuntimeError(f"actionlint failed ({result.returncode}): {result.stderr.strip()[:300]}")
