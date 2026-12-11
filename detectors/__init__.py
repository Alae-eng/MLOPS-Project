"""Detectors: read a checked-out repo and return the dict given to the generator.

    from detectors import detect
    detected = detect("path/to/repo")
    # {"language", "package_manager", "install_command", "test_command", "version", "has_dockerfile"}

detect_with_reasons() also returns, for each field, the file and rule that produced it.
"""
from pathlib import Path

from . import python

FIELDS = ["language", "package_manager", "install_command", "test_command", "version", "has_dockerfile"]


def detect_with_reasons(repo_path):
    root = Path(repo_path)
    if python.looks_like_python(root):
        return python.detect(root)
    # Other languages are future work: say so instead of guessing.
    detected = dict.fromkeys(FIELDS)
    detected["has_dockerfile"] = (root / "Dockerfile").is_file()
    return detected, {"language": "no supported language found (only Python for now)"}


def detect(repo_path):
    return detect_with_reasons(repo_path)[0]
