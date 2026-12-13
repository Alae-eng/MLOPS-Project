"""Load versioned prompt files from prompts/.

A prompt file (prompts/v1.txt, ...) has three sections:

    === SYSTEM ===   the system message
    === USER ===     the first request, filled with the repo facts
    === FIX ===      the follow-up sent with the errors of a bad answer

Placeholders are written <<name>>, not {name}, because workflow files use
${{ ... }} and that would clash with str.format.

Never edit a prompt file once it has been scored: copy it to a new version.
"""
from __future__ import annotations

import re
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

_SECTION_RE = re.compile(r"^=== ([A-Z]+) ===[ \t]*$", re.M)


def current_version() -> str:
    """The prompt version named in prompts/CURRENT (the rollback switch)."""
    return (PROMPTS_DIR / "CURRENT").read_text(encoding="utf-8").strip()


def load(version: str, required=("SYSTEM", "USER", "FIX")) -> dict[str, str]:
    """Return {"SYSTEM": ..., "USER": ..., "FIX": ...} for a prompt version.

    `required` lists the sections the caller needs (the agent's prompt has others).
    """
    path = PROMPTS_DIR / f"{version}.txt"
    text = path.read_text(encoding="utf-8")
    parts = _SECTION_RE.split(text)
    # parts = [before, name1, body1, name2, body2, ...]
    sections = {name: body.strip() for name, body in zip(parts[1::2], parts[2::2])}
    missing = set(required) - sections.keys()
    if missing:
        raise ValueError(f"{path} is missing sections: {sorted(missing)}")
    return sections


def render(template: str, values: dict[str, str]) -> str:
    """Replace every <<name>> with values[name]. Unknown names are an error."""
    def sub(match: re.Match) -> str:
        key = match.group(1)
        if key not in values:
            raise KeyError(f"prompt placeholder <<{key}>> has no value")
        return values[key]

    rendered = re.sub(r"<<(\w+)>>", sub, template)
    # A rule that renders empty leaves a blank line; collapse runs of them.
    return re.sub(r"\n{3,}", "\n\n", rendered)
