"""Tests for evaluation/ci_facts.py (how the real CI is read for comparison)."""
from evaluation.ci_facts import install_styles, runners, workflow_facts


def test_install_styles():
    assert install_styles("uv sync --extra dev") == {"uv"}
    assert install_styles("python -m pip install -e '.[test]'") == {"pip-project"}
    assert install_styles("pip install -r requirements.txt -r requirements-dev.txt") == {"pip-requirements"}
    assert install_styles("pip install pyyaml pytest") == {"pip-packages"}
    assert install_styles("python -m pip install --upgrade pip") == set()      # tool only
    assert install_styles("uv pip install -e .") == {"uv"}
    assert install_styles("uv run pytest") == {"uv"}             # uv run syncs first
    assert install_styles("uv run --no-sync pytest") == {"uv"}   # still a uv project
    assert install_styles("poetry install --with dev") == {"poetry"}


def test_runners():
    assert runners("uv run pytest -m 'not slow'") == {"pytest"}
    assert runners("python -m unittest discover -s tests") == {"unittest"}
    assert runners("tox -e py312") == {"tox"}
    assert runners("pip install pytest") == set()       # installing is not running


def test_workflow_facts_reads_matrix_versions_as_strings():
    text = """
on: [push]
jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: [3.10, "3.11", "3.12"]
    steps:
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
      - run: |
          pip install -e .[test]
          pytest -q
"""
    facts = workflow_facts(text)
    assert facts["versions"] == {"3.10", "3.11", "3.12"}   # 3.10 not read as 3.1
    assert facts["runners"] == {"pytest"}
    assert facts["install_styles"] == {"pip-project"}
