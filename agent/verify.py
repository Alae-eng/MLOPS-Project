"""Step 4: keep only the facts the repo really proves.

For every fact the model reports, plain Python checks that:
  1. the file exists in the repo,
  2. the quote really is in that file (ignoring spaces and line numbers),
  3. the value is backed by the quote (the package / variable / command is in it),
  4. the value has a sane shape and is safe to put in a CI file.
A fact that fails any check is rejected, with the reason, and never used.

merge() then adds the accepted facts to the detectors' draft.
"""
from __future__ import annotations

import copy
import re

from .tools import RepoTools

FIELDS = {"system_packages", "env_vars", "setup_steps", "install_command", "test_command", "version"}
COMMAND_FIELDS = {"setup_steps", "install_command", "test_command"}
DRAFT_FIELDS = {"install_command", "test_command", "version"}  # the detectors' own answers

_LINE_NO = re.compile(r"^\s*\d+\|\s?", re.M)          # "12| " added by read_file
_APT = re.compile(r"\bapt(-get)?\s+(-\S+\s+)*install\b", re.I)
_PACKAGE = re.compile(r"^[a-z0-9][a-z0-9+.\-]*$")
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL", re.I)
_DANGEROUS = re.compile(r"\brm\s+-rf\b|\|\s*(ba)?sh\b|\bcurl\b.*\|\s*\w|\bsudo\s+rm\b|\$\{\{\s*secrets", re.I)
_VERSION = re.compile(r"^3\.\d{1,2}$")


def _norm(text: str) -> str:
    """Lowercase, drop read_file's line numbers and surrounding quotes, collapse spaces."""
    text = _LINE_NO.sub("", text)
    return " ".join(text.split()).strip("'\"` ").lower()


def _check(fact: dict, tools: RepoTools) -> str | None:
    """Return why a fact is rejected, or None if it is proven."""
    if not isinstance(fact, dict):
        return "not an object"
    field = fact.get("field")
    value = str(fact.get("value") or "").strip()
    file = str(fact.get("file") or "").strip()
    quote = _norm(str(fact.get("quote") or ""))
    if field not in FIELDS:
        return f"unknown field {field!r}"
    if not value:
        return "empty value"
    text = tools.text_of(file)
    if text is None:
        return f"file {file!r} not found in the repo"
    if len(quote) < 3:
        return "quote too short"
    if quote not in _norm(text):
        return f"quote not found in {file}"

    if field == "system_packages":
        if not _PACKAGE.match(value):
            return f"{value!r} is not a package name"
        if not _APT.search(quote):
            return "quote is not an apt-get install line"
        if value.lower() not in quote.split():
            return f"{value!r} is not in the quote"
    elif field == "env_vars":
        name, sep, _ = value.partition("=")
        if not sep or not _ENV_NAME.match(name.strip()):
            return "env var must be NAME=value"
        if _SECRET.search(name):
            return "looks like a secret: never put secrets in CI files"
        if name.strip().lower() not in quote:
            return f"{name.strip()!r} is not in the quote"
    elif field in COMMAND_FIELDS:
        if _DANGEROUS.search(value):
            return "command looks dangerous"
        missing = [w for w in _norm(value).split() if w not in quote]
        if missing:
            return f"command words not in the quote: {missing}"
    elif field == "version":
        if not _VERSION.match(value):
            return f"{value!r} is not a Python version like 3.11"
        if value not in quote:
            return f"{value!r} is not in the quote"
    return None


def _one_package_each(facts: list) -> list:
    """'python3 python3-dev' in one system_packages fact -> two facts, same quote."""
    out = []
    for f in facts:
        value = str(f.get("value") or "") if isinstance(f, dict) else ""
        if isinstance(f, dict) and f.get("field") == "system_packages" and re.search(r"[\s,]", value.strip()):
            out += [{**f, "value": v} for v in re.split(r"[\s,]+", value.strip()) if v]
        else:
            out.append(f)
    return out


def verify(facts, tools: RepoTools) -> tuple[list[dict], list[dict]]:
    """Split the model's facts into (accepted, rejected). Duplicates are dropped."""
    accepted, rejected, seen = [], [], set()
    for fact in _one_package_each(facts if isinstance(facts, list) else []):
        reason = _check(fact, tools)
        if reason:
            rejected.append({**(fact if isinstance(fact, dict) else {"fact": fact}), "rejected_because": reason})
            continue
        clean = {k: str(fact[k]).strip() for k in ("field", "value", "file", "quote")}
        key = (clean["field"], clean["value"].lower())
        if key not in seen:
            seen.add(key)
            accepted.append(clean)
    return accepted, rejected


def merge(draft: dict, facts: list[dict]) -> tuple[dict, list[dict]]:
    """Add proven facts to the draft. Returns (merged, suggestions).

    Policy "fill": the agent fills the empty boxes and the detector answers
    that are None. When it disagrees with a detector answer, the detector
    wins and the agent's answer is kept as a suggestion (to measure later
    whether "agent wins" would be better).
    """
    out = copy.deepcopy(draft)
    out.setdefault("system_packages", [])
    out.setdefault("env_vars", {})
    out.setdefault("setup_steps", [])
    suggestions = []
    for f in facts:
        field, value = f["field"], f["value"]
        if field == "system_packages":
            if value not in out["system_packages"]:
                out["system_packages"].append(value)
        elif field == "env_vars":
            name, _, val = value.partition("=")
            out["env_vars"].setdefault(name.strip(), val.strip())
        elif field == "setup_steps":
            if value not in out["setup_steps"]:
                out["setup_steps"].append(value)
        elif field in DRAFT_FIELDS:
            if out.get(field) is None:
                out[field] = value
            elif str(out[field]) != value:
                suggestions.append(f)
    return out, suggestions
