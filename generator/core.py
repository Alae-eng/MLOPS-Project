"""Detector dict in, GitHub Actions workflow out (contract: docs/HANDOFF_MEMBER_B.md, 3.3).

    text, retries = generate(detected)

Flow for one repo:
  1. Fill missing facts with defaults (_facts).
  2. Ask the model with the prompt version in prompts/CURRENT.
  3. Clean the answer, pin action versions, validate it (+ actionlint if installed).
  4. On problems, send them back and ask again, up to MAX_RETRIES times.
  5. Return the first clean answer, or else the attempt with the fewest problems.

Bad model output never raises. Infrastructure problems (Ollama down, timeout,
model not pulled) raise GeneratorInfraError so the scorer can tell them apart.

Settings can be overridden with environment variables, so an experiment can
change them without editing code: GENERATOR_PROMPT_VERSION, GENERATOR_MODEL,
GENERATOR_MAX_RETRIES, OLLAMA_URL.
"""
from __future__ import annotations

import os
import subprocess
import time

import requests

from . import checks, prompts

PROMPT_VERSION = os.environ.get("GENERATOR_PROMPT_VERSION") or prompts.current_version()
MODEL = os.environ.get("GENERATOR_MODEL", "qwen2.5-coder:3b")
MAX_RETRIES = int(os.environ.get("GENERATOR_MAX_RETRIES", "3"))
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
REQUEST_TIMEOUT_SECONDS = 300

# temperature 0 + fixed seed: the same input gives the same output (reproducibility).
OLLAMA_OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192}

# Used when a detector returns None.
# pip has no default install: install_command None means the detector found no
# requirements file and no project file, so inventing `pip install -r requirements.txt`
# made CIs fail on a file that does not exist (run_ok, sybil-solutions/local-ai-registry).
# The other managers' defaults only use files the detector already saw (lock/pyproject).
DEFAULT_PYTHON_VERSION = "3.12"
_PM_DEFAULTS = {
    #           (tool install,          default install,                   default test)
    "pip":      (None,                  None,                              "pytest"),
    "poetry":   ("pip install poetry",  "poetry install",                  "poetry run pytest"),
    "uv":       ("pip install uv",      "uv sync",                         "uv run pytest"),
    "pdm":      ("pip install pdm",     "pdm install",                     "pdm run pytest"),
    "pipenv":   ("pip install pipenv",  "pipenv install --dev",            "pipenv run pytest"),
}


class GeneratorInfraError(RuntimeError):
    """Ollama (or another tool) is unavailable. Not the model's fault."""


def settings() -> dict:
    """Everything that defines this generator version, for the registry."""
    return {
        "prompt_version": PROMPT_VERSION,
        "model": MODEL,
        "max_retries": MAX_RETRIES,
        "options": dict(OLLAMA_OPTIONS),
        "allowed_actions": dict(checks.ALLOWED_ACTIONS),
    }


def _facts(detected: dict) -> dict:
    """Turn the detector dict into the exact values the workflow must use."""
    language = detected.get("language") or "python"
    if language != "python":
        raise ValueError(f"language {language!r} is not supported yet (python only)")

    pm = detected.get("package_manager") or "pip"
    tool_install, default_install, default_test = _PM_DEFAULTS.get(pm, _PM_DEFAULTS["pip"])

    install = detected.get("install_command") or default_install
    test = detected.get("test_command") or default_test
    version = str(detected.get("version") or DEFAULT_PYTHON_VERSION)

    commands = [c for c in (tool_install, install, test) if c]
    # Don't install the tool twice if the install command already does it.
    if tool_install and install and install.startswith(tool_install):
        commands.remove(tool_install)

    # Optional fields filled by scan() / the agent (absent in plain detect() output,
    # so runs without the agent produce exactly the same commands as before).
    # Order: fetch code (submodules...), then system libraries, then Python packages.
    packages = [str(p) for p in detected.get("system_packages") or []]
    apt = ["sudo apt-get update", "sudo apt-get install -y " + " ".join(packages)] if packages else []
    commands = [str(s) for s in detected.get("setup_steps") or []] + apt + commands

    has_docker = bool(detected.get("has_dockerfile"))
    required = list(commands) + (["docker build"] if has_docker else [])

    return {
        "python_version": version,
        "package_manager": pm,
        "has_dockerfile": has_docker,
        "commands": commands,
        "required_commands": required,
        "env_vars": {str(k): str(v) for k, v in (detected.get("env_vars") or {}).items()},
    }


def _messages_for(facts: dict, sections: dict) -> list[dict]:
    docker_rule = (
        "7. The project has a Dockerfile: add a second job named docker "
        "(runs-on: ubuntu-latest) with actions/checkout@v7 and a step "
        "`run: docker build -t app .`."
        if facts["has_dockerfile"] else ""
    )
    env_rule = (
        "8. The tests need these environment variables: add them to the test job in an env: block, exactly:\n"
        + "\n".join(f"   {k}: \"{v}\"" for k, v in facts["env_vars"].items())
        if facts["env_vars"] else ""
    )
    user = prompts.render(sections["USER"], {
        "env_rule": env_rule,
        "python_version": facts["python_version"],
        "package_manager": facts["package_manager"],
        "has_dockerfile": "yes" if facts["has_dockerfile"] else "no",
        "commands": "\n".join(f"   - {c}" for c in facts["commands"]),
        "docker_rule": docker_rule,
    })
    return [
        {"role": "system", "content": sections["SYSTEM"]},
        {"role": "user", "content": user},
    ]


def _chat(messages: list[dict]) -> str:
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={"model": MODEL, "messages": messages, "stream": False, "options": OLLAMA_OPTIONS},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except (requests.ConnectionError, requests.Timeout) as e:
        raise GeneratorInfraError(f"Ollama not reachable at {OLLAMA_URL}: {e}") from e
    if resp.status_code != 200:
        raise GeneratorInfraError(f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}")
    return resp.json().get("message", {}).get("content", "")


def _check(text: str, facts: dict) -> list[str]:
    errors = checks.validate(text, facts)
    if errors:
        return errors  # don't bother actionlint with a file that is already wrong
    try:
        lint = checks.run_actionlint(text)
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:  # broken actionlint install
        raise GeneratorInfraError(str(e)) from e
    return lint or []


def generate_detailed(detected: dict, max_retries: int | None = None) -> dict:
    """Same as generate(), but also returns every attempt (for debugging/registry)."""
    max_retries = MAX_RETRIES if max_retries is None else max_retries
    facts = _facts(detected)
    sections = prompts.load(PROMPT_VERSION)
    if "<<env_rule>>" not in sections["USER"]:
        facts["env_vars"] = {}  # older prompts (v1) can't ask for env vars: don't demand them
    messages = _messages_for(facts, sections)

    attempts = []
    start = time.perf_counter()
    for attempt in range(max_retries + 1):
        raw = _chat(messages)
        text = checks.pin_actions(checks.clean_output(raw))
        errors = _check(text, facts)
        attempts.append({"text": text, "errors": errors})
        if not errors:
            break
        messages = messages + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": prompts.render(
                sections["FIX"], {"errors": "\n".join(f"- {e}" for e in errors)})},
        ]

    ok = not attempts[-1]["errors"]
    # Fewest problems wins; on a tie, the later attempt.
    best = attempts[-1] if ok else min(reversed(attempts), key=lambda a: len(a["errors"]))
    return {
        "text": best["text"],
        "retries": len(attempts) - 1,
        "ok": ok,
        "errors": best["errors"],
        "attempts": attempts,
        "seconds": round(time.perf_counter() - start, 2),
        "actionlint_used": checks.find_actionlint() is not None,
        **settings(),
    }


def generate(detected: dict) -> tuple[str, int]:
    """Return (workflow_yaml_text, retries). retries = 0 means the first answer passed."""
    result = generate_detailed(detected)
    return result["text"], result["retries"]
