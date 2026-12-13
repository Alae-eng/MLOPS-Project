"""Tests for detectors/inventory.py (scan + reading list), on tiny fake repos.

Run from the project root:  pytest tests/
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detectors.inventory import MAX_FILES, inventory, scan  # noqa: E402


def make_repo(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def paths(repo) -> list[str]:
    return [f["path"] for f in inventory(repo)]


@pytest.fixture
def repo(tmp_path):
    return make_repo(tmp_path, {
        "pyproject.toml": '[project]\nname = "x"\nrequires-python = ">=3.11"\n',
        "requirements-dev.txt": "pytest\n",
        "README.md": "Install with: sudo apt-get install libgeos-dev\n",
        "README_zh.md": "translation\n",
        "Makefile": "test:\n\tpytest\n",
        "tests/conftest.py": "import os\nos.environ['APP_ENV'] = 'test'\n",
        "tests/unit/deep/conftest.py": "import pytest\n",
        "tests/test_app.py": "import pytest\nimport os\ndef test_x(): assert os.environ\n",
        "docs/install.md": "steps\n",
        "docs/api.md": "nothing relevant\n",
        "scripts/setup_ci.sh": "echo hi\n",
        "notes/ci_guide.txt": "run git submodule update --init first\n",
        "examples/demo.py": "# pip install x\nimport os; os.environ\n",
        "src/x/core.py": "def f(): return 1\n",
        "src/x/config.py": "import os\nURL = os.getenv('DATABASE_URL')\n",
        ".gitignore": ".pytest_cache\n",
        ".github/workflows/ci.yml": "run: pytest\n",
        "logo.png": "",
    })


def test_rule1_known_names_at_root(repo):
    got = paths(repo)
    assert {"README.md", "Makefile", "tests/conftest.py"} <= set(got)


def test_rule2_known_places(repo):
    got = paths(repo)
    assert "docs/install.md" in got and "scripts/setup_ci.sh" in got
    assert "docs/api.md" not in got  # in docs/ but the name says nothing about setup


def test_rule3_signal_words(repo):
    got = paths(repo)
    assert "notes/ci_guide.txt" in got   # prose: one signal is enough (submodule)
    assert "src/x/config.py" in got      # code: two signals (env vars + services)
    assert "src/x/core.py" not in got


def test_detector_files_left_out(repo):
    got = paths(repo)
    assert "pyproject.toml" not in got and "requirements-dev.txt" not in got


def test_noise_left_out(repo):
    got = paths(repo)
    for noise in ["README_zh.md", ".gitignore", "examples/demo.py", "logo.png",
                  "tests/test_app.py",            # importing pytest is not a signal in code
                  "tests/unit/deep/conftest.py",  # only conftest one level down counts
                  ".github/workflows/ci.yml"]:    # the answer key: never shown
        assert noise not in got, noise


def test_known_names_come_first(repo):
    rules = [f["rule"] for f in inventory(repo)]
    assert rules == sorted(rules)
    assert inventory(repo)[0]["path"] == "README.md"


def test_list_is_capped(tmp_path):
    files = {f"docs/install_{i:02}.md": "x" for i in range(40)}
    assert len(paths(make_repo(tmp_path, files))) == MAX_FILES


def test_scan_returns_draft_with_empty_agent_boxes(repo):
    result = scan(repo)
    d = result["detected"]
    assert d["language"] == "python" and d["version"] == "3.12"
    assert d["system_packages"] == [] and d["env_vars"] == {} and d["setup_steps"] == []
    assert "version" in result["reasons"]
    assert result["files_for_agent"][0]["path"] == "README.md"


def test_scan_boxes_are_not_shared_between_calls(repo):
    a, b = scan(repo), scan(repo)
    a["detected"]["system_packages"].append("x")
    assert b["detected"]["system_packages"] == []


def test_gitmodules_adds_submodule_step(tmp_path):
    make_repo(tmp_path, {"setup.py": "", ".gitmodules": '[submodule "lib"]\n\tpath = lib\n'})
    result = scan(tmp_path)
    assert result["detected"]["setup_steps"] == ["git submodule update --init --recursive"]
    assert result["reasons"]["setup_steps"] == ".gitmodules present"
