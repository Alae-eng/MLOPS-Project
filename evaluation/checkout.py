"""Check out one repo at its pinned commit (shallow: only that commit is downloaded).

    with checkout(url, commit) as path:
        ...   # the folder is deleted afterwards

With keep_dir, the folder is kept and reused next time (handy while developing).
"""
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

GIT_TIMEOUT = 600  # seconds per git command


def _git(*args, cwd=None, timeout=GIT_TIMEOUT):
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}  # never hang on a password prompt
    subprocess.run(["git", "-c", "core.longpaths=true", "-c", "advice.detachedHead=false", *args],
                   cwd=cwd, env=env, check=True, capture_output=True, text=True, timeout=timeout)


def _force_remove(func, path, _exc):
    # git marks some files read-only, which blocks deletion on Windows
    os.chmod(path, stat.S_IWRITE)
    func(path)


def remove_tree(path):
    # onexc exists from Python 3.12; onerror (same idea) works on older versions.
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_force_remove)
    else:
        shutil.rmtree(path, onerror=_force_remove)


def _fetch(url, commit, path, timeout=GIT_TIMEOUT):
    path.mkdir(parents=True, exist_ok=True)
    _git("init", "-q", str(path))
    _git("remote", "add", "origin", url, cwd=path)
    _git("fetch", "-q", "--depth", "1", "origin", commit, cwd=path, timeout=timeout)
    _git("checkout", "-q", "FETCH_HEAD", cwd=path, timeout=timeout)


@contextmanager
def checkout(url, commit, keep_dir=None, timeout=GIT_TIMEOUT):
    """timeout: seconds per git command (the API uses a shorter one than evaluation)."""
    if keep_dir:
        name = url.rstrip("/").split("github.com/")[-1].replace("/", "__")
        path = Path(keep_dir) / f"{name}@{commit[:10]}"
        if not (path / ".git").is_dir():
            if path.exists():
                remove_tree(path)
            try:
                _fetch(url, commit, path, timeout)
            except BaseException:
                remove_tree(path)
                raise
        yield path
        return

    path = Path(tempfile.mkdtemp(prefix="cigen-"))
    try:
        _fetch(url, commit, path, timeout)
        yield path
    finally:
        remove_tree(path)
