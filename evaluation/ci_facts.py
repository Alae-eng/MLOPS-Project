"""Extract comparable facts from a CI workflow or from a single command.

We compare *kinds* of answers, not exact strings:
  * test runner   : pytest | unittest | tox | nox
  * install style : uv | poetry | pdm | pipenv | pip-project | pip-requirements | pip-packages
  * Python version: "3.12", ...
Exact flags (-m "not slow", --cov, test paths) are the team's own choices and are not
declared in any project file, so no detector could be expected to reproduce them.
"""
import re

import yaml

# Packages that are tools, not the project's dependencies.
TOOLS = {"pip", "setuptools", "wheel", "uv", "tox", "nox", "build", "poetry", "pdm",
         "pipenv", "pre-commit", "twine", "virtualenv", "hatch", "tox-uv", "coverage"}

INSTALL_LINE = re.compile(r"\b(pip3?\s+install|uv\s+(sync|pip\s+install)|poetry\s+install|"
                          r"pdm\s+(install|sync)|pipenv\s+(install|sync))\b")


def install_styles(line):
    """Install styles used by one shell line (empty set if it installs nothing of the project)."""
    line = line.replace('"', "").replace("'", "")
    styles = set()
    # "uv run" installs the project and its dev group before running (uv's documented
    # behaviour), so a CI that only says "uv run pytest" still uses the uv install style.
    if re.search(r"\buv\s+(sync|pip\s+install|run)\b", line):
        styles.add("uv")
    if re.search(r"\bpoetry\s+install\b", line):
        styles.add("poetry")
    if re.search(r"\bpdm\s+(install|sync)\b", line):
        styles.add("pdm")
    if re.search(r"\bpipenv\s+(install|sync)\b", line):
        styles.add("pipenv")
    m = re.search(r"\bpip3?\s+install\b(.*)", line)
    if m and "uv" not in styles:
        args = m.group(1)
        if re.search(r"(^|\s)(-r|--requirement)(\s|=)", args):
            styles.add("pip-requirements")
        if re.search(r"(^|\s)(-e\s+|--editable\s+)?\.(/\S*)?(\[[^\]]*\])?(\s|$)", args):
            styles.add("pip-project")
        if not styles:
            words = [a for a in args.split() if not a.startswith("-") and not a.startswith("$")]
            names = {re.split(r"[<>=\[!~;@]", w)[0].lower() for w in words}
            if names - TOOLS - {""}:
                styles.add("pip-packages")
    return styles


def runners(line):
    """Test runners called by one shell line (install lines are ignored)."""
    if INSTALL_LINE.search(line):
        return set()
    found = set()
    if re.search(r"\b(pytest|py\.test)\b", line):
        found.add("pytest")
    if re.search(r"\bunittest\b", line):
        found.add("unittest")
    if re.search(r"(^|[\s/])tox(\s|$|@)", line):
        found.add("tox")
    if re.search(r"(^|[\s/])nox(\s|$|@)", line):
        found.add("nox")
    return found


def short_version(value):
    m = re.match(r"^\s*(3\.\d+)", str(value))
    return m.group(1) if m else None


def _resolve(value, matrix):
    """A with: value, with ${{ matrix.x }} replaced by the matrix values."""
    m = re.fullmatch(r"\$\{\{\s*matrix\.([\w-]+)\s*\}\}", str(value).strip())
    if m:
        values = matrix.get(m.group(1), [])
        return values if isinstance(values, list) else [values]
    return value if isinstance(value, list) else [value]


def workflow_facts(text):
    """Runners, install styles and Python versions used by one workflow file."""
    # BaseLoader keeps every value as a string, so 3.10 stays "3.10" (not the float 3.1)
    wf = yaml.load(text, Loader=yaml.BaseLoader)
    facts = {"runners": set(), "install_styles": set(), "versions": set()}
    jobs = wf.get("jobs") if isinstance(wf, dict) else None
    for job in (jobs or {}).values():
        if not isinstance(job, dict):
            continue
        strategy = job.get("strategy") if isinstance(job.get("strategy"), dict) else {}
        matrix = strategy.get("matrix") if isinstance(strategy.get("matrix"), dict) else {}
        for step in job.get("steps") or []:
            if not isinstance(step, dict):
                continue
            for line in str(step.get("run", "")).splitlines():
                facts["runners"] |= runners(line)
                facts["install_styles"] |= install_styles(line)
            with_ = step.get("with") if isinstance(step.get("with"), dict) else {}
            if "python-version" in with_:
                for v in _resolve(with_["python-version"], matrix):
                    if short_version(v):
                        facts["versions"].add(short_version(v))
    return facts
