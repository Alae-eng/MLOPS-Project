"""Step 3: the agent, in two phases.

    result = run_agent("path/to/repo")
    result["detected"]   # the draft + proven facts, ready for the generator

Phase 1, guided reading (the code drives):
    for each required file of the reading list, the code reads it and gives
    it to the model in a short, fresh conversation: "report the facts in this
    file". Every required file is read, guaranteed, and each conversation
    stays small, which a 7B model handles far better than one long one.

Phase 2, free exploration (the model drives):
    the model gets what phase 1 found and MAX_EXPLORE_STEPS turns with the
    tools (list_files, read_file, search, finish) to look for anything
    missing. Repeating the same tool call is refused.

Then verify() throws away any fact the repo doesn't prove and merge() adds
the rest to the draft.

Why two phases: a first version left everything to the model. On a real repo
the 7B model read none of the 8 required files and spent its 20 turns
searching for the checklist's own field names.

Bad model output never raises: the draft is returned unchanged. Ollama being
down raises AgentInfraError, like the generator.
"""
from __future__ import annotations

import json
import os
import time

import requests

from detectors.inventory import scan
from generator import prompts

from .tools import SCHEMAS, RepoTools
from .verify import merge, verify

AGENT_PROMPT_VERSION = os.environ.get("AGENT_PROMPT_VERSION", "agent-v1")
AGENT_MODEL = os.environ.get("AGENT_MODEL", "qwen2.5-coder:7b")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 16384}
REQUEST_TIMEOUT_SECONDS = 300

MAX_REQUIRED = 8          # files read in phase 1
MAX_CHUNKS_PER_FILE = 3   # read_file chunks (150 lines each) shown per file in phase 1
MAX_EXPLORE_STEPS = 8     # model turns in phase 2
MAX_NUDGES = 2            # plain-text answers tolerated in phase 2

FINISH_ONLY = [s for s in SCHEMAS if s["function"]["name"] == "finish"]
DETECTOR_KEYS = ("language", "package_manager", "install_command", "test_command", "version", "has_dockerfile")


class AgentInfraError(RuntimeError):
    """Ollama is unavailable. Not the model's fault."""


def settings() -> dict:
    return {"agent_prompt_version": AGENT_PROMPT_VERSION, "agent_model": AGENT_MODEL,
            "options": dict(OLLAMA_OPTIONS), "max_required": MAX_REQUIRED,
            "max_explore_steps": MAX_EXPLORE_STEPS}


def ollama_chat(messages: list[dict], tools: list[dict]) -> dict:
    """One model turn. Returns the assistant message (may contain tool_calls)."""
    try:
        resp = requests.post(f"{OLLAMA_URL}/api/chat", json={
            "model": AGENT_MODEL, "messages": messages, "tools": tools,
            "stream": False, "options": OLLAMA_OPTIONS,
        }, timeout=REQUEST_TIMEOUT_SECONDS)
    except (requests.ConnectionError, requests.Timeout) as e:
        raise AgentInfraError(f"Ollama not reachable at {OLLAMA_URL}: {e}") from e
    if resp.status_code != 200:
        raise AgentInfraError(f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}")
    return resp.json().get("message", {}) or {}


# ---- understanding the model's answers ------------------------------------------

def _json_objects(text: str):
    """Yield every JSON object written inside a text."""
    decoder = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, end = decoder.raw_decode(text, i)
            yield obj
            i = text.find("{", end)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)


def tool_calls(message: dict) -> list[tuple[str, dict]]:
    """[(tool name, arguments)] from a model message.

    Uses the proper tool_calls field, or falls back to JSON like
    {"name": "read_file", "arguments": {...}} written in the text, which
    qwen2.5-coder sometimes does instead.
    """
    calls = []
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        calls.append((fn.get("name", ""), args if isinstance(args, dict) else {}))
    if not calls:
        for obj in _json_objects(message.get("content") or ""):
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                args = obj.get("arguments", obj.get("parameters", {}))
                calls.append((obj["name"], args if isinstance(args, dict) else {}))
    return calls


def _facts_from(args: dict) -> list:
    facts = args.get("facts", [])
    if isinstance(facts, str):  # some models send the list as a JSON string
        try:
            facts = json.loads(facts)
        except json.JSONDecodeError:
            return []
    return facts if isinstance(facts, list) else []


def _finish_facts(message: dict) -> list | None:
    """The facts of a finish call in this message, or None if it has none."""
    for name, args in tool_calls(message):
        if name == "finish":
            return _facts_from(args)
    return None


# ---- the two phases -----------------------------------------------------------

def _read_whole(tools: RepoTools, path: str) -> str:
    """Up to MAX_CHUNKS_PER_FILE read_file chunks of one file, joined."""
    chunks, start = [], 1
    for _ in range(MAX_CHUNKS_PER_FILE):
        chunk = tools.read_file(path, start)
        chunks.append(chunk)
        marker = "call read_file with start_line="
        if marker not in chunk:
            break
        start = int(chunk.rsplit(marker, 1)[1].split()[0].rstrip("]"))
    return "\n".join(chunks)


def _phase1(tools, required, sections, draft_json, chat, log) -> list:
    facts = []
    for path in required:
        content = _read_whole(tools, path)
        if content.startswith("error"):
            log(f"  [read] {path}: {content}")
            continue
        user = prompts.render(sections["EXTRACT"], {"draft": draft_json, "path": path, "content": content})
        message = chat([{"role": "system", "content": sections["SYSTEM"]},
                        {"role": "user", "content": user}], FINISH_ONLY)
        found = _finish_facts(message) or []
        for f in found:  # the file is known: don't let a wrong "file" field lose a true fact
            if isinstance(f, dict) and not f.get("file"):
                f["file"] = path
        log(f"  [read] {path}: {len(found)} facts")
        facts += found
    return facts


def _phase2(tools, optional, sections, draft_json, facts_so_far, n_read, chat, log, max_steps) -> tuple[list, int]:
    summary = "\n".join(f"- {f.get('field')}: {f.get('value')}" for f in facts_so_far
                        if isinstance(f, dict)) or "(none yet)"
    user = prompts.render(sections["EXPLORE"], {
        "draft": draft_json, "n_read": str(n_read), "facts": summary,
        "optional": "\n".join(f"- {p}" for p in optional) or "(none)", "steps": str(max_steps),
    })
    messages = [{"role": "system", "content": sections["SYSTEM"]}, {"role": "user", "content": user}]
    done_calls, nudges, steps = set(), 0, 0

    while steps <= max_steps:
        final = steps == max_steps
        if final:
            messages.append({"role": "user", "content": sections["FIX"]})
        steps += 1
        message = chat(messages, FINISH_ONLY if final else SCHEMAS)
        messages.append({k: message[k] for k in ("content", "tool_calls") if k in message} | {"role": "assistant"})
        calls = tool_calls(message)
        if not calls:
            nudges += 1
            log(f"  [explore] (no tool call) {str(message.get('content'))[:100]!r}")
            if nudges > MAX_NUDGES or final:
                return [], steps
            messages.append({"role": "user", "content": "Use a tool. When you are done, call finish."})
            continue
        for name, args in calls:
            if name == "finish":
                found = _facts_from(args)
                log(f"  [explore] finish with {len(found)} facts")
                return found, steps
            key = (name, json.dumps(args, sort_keys=True))
            if key in done_calls:
                result = "You already did exactly this. Try something else, or call finish."
            else:
                done_calls.add(key)
                result = tools.call(name, args)
            log(f"  [explore] {name}({json.dumps(args)[:70]}) -> {len(result)} chars")
            messages.append({"role": "tool", "tool_name": name, "content": result})
    return [], steps


def run_agent(repo_path, scan_result: dict | None = None, *, chat=None,
              max_explore_steps: int = MAX_EXPLORE_STEPS, log=None) -> dict:
    """Explore a repo and return the draft completed with proven facts.

    chat: function(messages, tools) -> assistant message (tests pass a fake one).
    log:  optional function called with one line of text per event (the CLI uses print).
    """
    chat = chat or ollama_chat
    log = log or (lambda _line: None)
    scan_result = scan_result or scan(repo_path)
    tools = RepoTools(repo_path)
    sections = prompts.load(AGENT_PROMPT_VERSION, required=("SYSTEM", "EXTRACT", "EXPLORE", "FIX"))

    listed = [f["path"] for f in scan_result["files_for_agent"]]
    required = [f["path"] for f in scan_result["files_for_agent"] if f["rule"] in (1, 2)][:MAX_REQUIRED]
    optional = [p for p in listed if p not in required]
    draft_json = json.dumps({k: scan_result["detected"].get(k) for k in DETECTOR_KEYS}, indent=2)

    start = time.perf_counter()
    found1 = _phase1(tools, required, sections, draft_json, chat, log)
    found2, steps = _phase2(tools, optional, sections, draft_json, found1,
                            len(tools.read), chat, log, max_explore_steps)

    accepted, rejected = verify(found1 + found2, tools)
    detected, suggestions = merge(scan_result["detected"], accepted)
    return {
        "detected": detected,
        "facts": accepted,
        "rejected": rejected,
        "suggestions": suggestions,
        "required": required,
        "required_read": [p for p in required if p in tools.read],
        "files_read": sorted(tools.read),
        "explore_steps": steps,
        "seconds": round(time.perf_counter() - start, 1),
        **settings(),
    }
