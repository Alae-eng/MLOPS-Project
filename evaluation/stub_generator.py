"""Template generator (no LLM): same interface as Member B's generator.

It lets the scorer run end to end before the real generator exists, and its score
is the BASELINE: the LLM generator has to beat a plain template to be worth it.

    text, retries = generate(detected)
"""
import yaml

PROMPT_VERSION = "template-v1"
MODEL = "none"

DEFAULT_VERSION = "3.12"
DEFAULT_TEST = "python -m pytest"

# Current major versions, as used by the repos in our dataset (checked 2026-12).
CHECKOUT = "actions/checkout@v7"
SETUP_PYTHON = "actions/setup-python@v7"
SETUP_UV = "astral-sh/setup-uv@v7"

TOOL_INSTALL = {"poetry": "pip install poetry", "pdm": "pip install pdm", "pipenv": "pip install pipenv"}


def build_workflow(detected):
    version = detected.get("version") or DEFAULT_VERSION
    manager = detected.get("package_manager") or "pip"

    steps = [
        {"uses": CHECKOUT},
        {"uses": SETUP_PYTHON, "with": {"python-version": version}},
    ]
    if manager == "uv":
        steps.append({"uses": SETUP_UV})
    if manager in TOOL_INSTALL:
        steps.append({"name": f"Install {manager}", "run": TOOL_INSTALL[manager]})
    if detected.get("install_command"):
        steps.append({"name": "Install dependencies", "run": detected["install_command"]})
    steps.append({"name": "Run tests", "run": detected.get("test_command") or DEFAULT_TEST})

    return {
        "name": "CI",
        "on": {"push": None, "pull_request": None},
        "jobs": {"test": {"runs-on": "ubuntu-latest", "steps": steps}},
    }


def generate(detected):
    text = yaml.safe_dump(build_workflow(detected), sort_keys=False, width=1000)
    # GitHub reads "push:" with no value as "all branches"; PyYAML writes it as "null".
    text = text.replace(": null\n", ":\n")
    return text, 0
