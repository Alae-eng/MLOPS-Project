"""Sample detector dicts from docs/HANDOFF_MEMBER_B.md (3.2), for use until the real detectors exist."""

SAMPLES = [
    {"language": "python", "package_manager": "pip",    "install_command": "pip install -r requirements.txt", "test_command": "pytest",                      "version": "3.11", "has_dockerfile": False},
    {"language": "python", "package_manager": "pip",    "install_command": "pip install -e .[test]",          "test_command": "python -m pytest tests/",     "version": "3.12", "has_dockerfile": False},
    {"language": "python", "package_manager": "poetry", "install_command": "poetry install",                  "test_command": "poetry run pytest",           "version": "3.10", "has_dockerfile": True},
    {"language": "python", "package_manager": "uv",     "install_command": "uv sync",                         "test_command": "uv run pytest",               "version": "3.12", "has_dockerfile": False},
    {"language": "python", "package_manager": "pip",    "install_command": "pip install tox",                 "test_command": "tox",                         "version": None,   "has_dockerfile": False},
    {"language": "python", "package_manager": "pip",    "install_command": None,                              "test_command": "python -m unittest discover", "version": None,   "has_dockerfile": False},
    {"language": "python", "package_manager": "pip",    "install_command": None,                              "test_command": None,                          "version": None,   "has_dockerfile": False},
]
