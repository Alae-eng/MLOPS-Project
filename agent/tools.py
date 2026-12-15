"""The agent's tools: read-only access to ONE repo folder.

The model never touches files itself: it asks for a tool, this code runs it
and returns text. There is deliberately no tool that runs commands or writes
files: a README written by a stranger could tell the model to do anything,
so the worst the model can do here is read.
"""
from __future__ import annotations

import os
from pathlib import Path

from detectors.python import SKIP_DIRS

READ_LINES = 150          # lines returned by one read_file call
READ_MAX_CHARS = 6000     # and at most this many characters
LIST_MAX = 100            # entries returned by list_files
SEARCH_MAX_HITS = 20
SEARCH_MAX_BYTES = 200_000
SEARCH_MAX_DEPTH = 6
HIDDEN_DIRS = SKIP_DIRS | {".github"}  # .github holds the original CI: the answer key
# The checklist's own words: small models search for these instead of real file text.
FIELD_NAMES = {"system_packages", "env_vars", "setup_steps", "install_command", "test_command",
               "system packages", "env vars", "setup steps"}

# Tool descriptions sent to the model (Ollama / OpenAI "function" format).
SCHEMAS = [
    {"type": "function", "function": {
        "name": "list_files",
        "description": "List the files and folders inside a folder of the repository.",
        "parameters": {"type": "object", "properties": {
            "folder": {"type": "string", "description": "Folder path relative to the repo root, '.' for the root."}},
            "required": ["folder"]}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": f"Read a text file of the repository, {READ_LINES} lines at a time, with line numbers.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "File path relative to the repo root."},
            "start_line": {"type": "integer", "description": "First line to read (default 1)."}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "search",
        "description": "Find lines containing a text (case-insensitive) in all text files of the repository.",
        "parameters": {"type": "object", "properties": {
            "text": {"type": "string", "description": "Text to look for, e.g. 'apt-get' or 'environ'."}},
            "required": ["text"]}}},
    {"type": "function", "function": {
        "name": "finish",
        "description": "Report your findings and stop. Every fact needs the file and an exact quote from it.",
        "parameters": {"type": "object", "properties": {
            "facts": {"type": "array", "items": {"type": "object", "properties": {
                "field": {"type": "string", "enum": [
                    "system_packages", "env_vars", "setup_steps",
                    "install_command", "test_command", "version"]},
                "value": {"type": "string", "description": "One package, one NAME=value, one command, or one version."},
                "file": {"type": "string", "description": "File where you read it."},
                "quote": {"type": "string", "description": "The exact line copied from that file."}},
                "required": ["field", "value", "file", "quote"]}}},
            "required": ["facts"]}}},
]


class RepoTools:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.read: set[str] = set()      # files the model has opened (for "must read" checks)

    # ---- safety -----------------------------------------------------------

    def resolve(self, rel: str) -> Path | None:
        """The real path for a repo-relative path, or None if it leaves the repo or is hidden."""
        rel = (rel or ".").strip().lstrip("/\\") or "."
        path = (self.root / rel).resolve()
        try:
            parts = path.relative_to(self.root).parts
        except ValueError:          # ../../.env and friends
            return None
        if any(p in HIDDEN_DIRS for p in parts):
            return None
        return path

    def rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def text_of(self, rel: str) -> str | None:
        """Whole text of a repo file, or None (used by the verifier)."""
        path = self.resolve(rel)
        if path is None or not path.is_file():
            return None
        try:
            return path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    # ---- the tools ------------------------------------------------------------

    def list_files(self, folder: str = ".") -> str:
        path = self.resolve(folder)
        if path is None or not path.is_dir():
            return f"error: '{folder}' is not a folder of this repository"
        entries = sorted(path.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        names = [p.name + ("/" if p.is_dir() else "") for p in entries if p.name not in HIDDEN_DIRS]
        more = f"\n... and {len(names) - LIST_MAX} more" if len(names) > LIST_MAX else ""
        return "\n".join(names[:LIST_MAX]) + more if names else "(empty folder)"

    def read_file(self, path: str, start_line: int = 1) -> str:
        real = self.resolve(path)
        if real is None or not real.is_file():
            return f"error: '{path}' is not a file of this repository"
        try:
            lines = real.read_text(encoding="utf-8", errors="strict").splitlines()
        except UnicodeDecodeError:
            return f"error: '{path}' is not a text file"
        except OSError as e:
            return f"error: cannot read '{path}': {e}"
        self.read.add(self.rel(real))

        start = max(1, int(start_line or 1))
        out, size, end = [], 0, start - 1
        for n in range(start, min(len(lines), start + READ_LINES - 1) + 1):
            line = f"{n}| {lines[n - 1]}"
            if size + len(line) > READ_MAX_CHARS and out:
                break
            out.append(line)
            size += len(line) + 1
            end = n
        if not lines:
            return "(empty file)"
        tail = (f"\n[lines {start}-{end} of {len(lines)}; call read_file with start_line={end + 1} for more]"
                if end < len(lines) else f"\n[end of file, {len(lines)} lines]")
        return "\n".join(out) + tail

    def search(self, text: str) -> str:
        needle = (text or "").strip().lower()
        if len(needle) < 2:
            return "error: search text is too short"
        if needle in FIELD_NAMES:
            return (f"error: '{text}' is a name from your instructions, not text in the files. "
                    "Search for words like apt-get, environ, getenv, submodule.")
        hits = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            depth = len(Path(dirpath).relative_to(self.root).parts)
            dirnames[:] = [] if depth >= SEARCH_MAX_DEPTH else sorted(
                d for d in dirnames if d not in HIDDEN_DIRS and not d.startswith("."))
            for name in sorted(filenames):
                path = Path(dirpath) / name
                try:
                    if path.stat().st_size > SEARCH_MAX_BYTES:
                        continue
                    lines = path.read_text(encoding="utf-8", errors="strict").splitlines()
                except (OSError, UnicodeDecodeError):
                    continue
                for n, line in enumerate(lines, 1):
                    if needle in line.lower():
                        hits.append(f"{self.rel(path)}:{n}: {line.strip()[:160]}")
                        if len(hits) >= SEARCH_MAX_HITS:
                            return "\n".join(hits) + "\n[more results not shown: search for something more precise]"
        return "\n".join(hits) if hits else f"no file contains '{text}'"

    def call(self, name: str, args: dict) -> str:
        """Run one tool by name. Bad arguments become an error message, not a crash."""
        try:
            if name == "list_files":
                return self.list_files(str(args.get("folder", ".")))
            if name == "read_file":
                return self.read_file(str(args["path"]), int(args.get("start_line") or 1))
            if name == "search":
                return self.search(str(args["text"]))
        except (KeyError, TypeError, ValueError) as e:
            return f"error: bad arguments for {name}: {e}"
        return f"error: unknown tool '{name}'. Tools: list_files, read_file, search, finish"
