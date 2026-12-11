"""Tiny GitHub REST client: token auth, on-disk cache, rate-limit handling.

Every response is cached in dataset/cache/, so re-running the dataset script
is free. Delete the cache folder if you want fresh data from GitHub.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

API = "https://api.github.com"
CACHE_DIR = Path(__file__).parent / "cache"
SEARCH_INTERVAL = 2.2  # the search API allows 30 requests per minute
CORE_INTERVAL = 0.1
RAW = "application/vnd.github.raw+json"
CACHEABLE = {200, 404, 409, 410, 451}  # stable answers worth remembering


class GitHubClient:
    def __init__(self, cache_dir=CACHE_DIR):
        load_dotenv()  # reads GITHUB_TOKEN from the .env file
        token = os.environ.get("GITHUB_TOKEN", "").strip()
        if not token:
            print("WARNING: GITHUB_TOKEN not set. Anonymous limit is only 60 requests/hour.")
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "ci-generator-dataset",
        })
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.api_calls = 0
        self.cache_hits = 0
        self._last_call = 0.0

    # ---- public helpers -------------------------------------------------
    def get_json(self, path, params=None):
        """Return (status_code, parsed_json_or_None)."""
        return self._request(path, params)

    def get_text(self, path, params=None):
        """Return (status_code, raw_file_text_or_None) for a contents-API path."""
        return self._request(path, params, accept=RAW)

    # ---- internals ------------------------------------------------------
    def _cache_file(self, path, params, accept):
        key = json.dumps([path, sorted((params or {}).items()), accept])
        return self.cache_dir / (hashlib.sha1(key.encode()).hexdigest() + ".json")

    def _wait_for_reset(self, response):
        reset = int(response.headers.get("X-RateLimit-Reset", time.time() + 60))
        wait = max(reset - time.time(), 0) + 2
        print(f"  rate limit reached, sleeping {int(wait)}s ...", flush=True)
        time.sleep(wait)

    def _request(self, path, params=None, accept=None):
        cache_file = self._cache_file(path, params, accept)
        if cache_file.exists():
            self.cache_hits += 1
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            return cached["status"], cached["body"]

        interval = SEARCH_INTERVAL if path.startswith("/search/") else CORE_INTERVAL
        headers = {"Accept": accept} if accept else {}

        for attempt in range(6):
            pause = self._last_call + interval - time.time()
            if pause > 0:
                time.sleep(pause)
            try:
                r = self.session.get(API + path, params=params, headers=headers, timeout=30)
            except requests.RequestException as exc:
                print(f"  network error: {exc}; retrying", flush=True)
                time.sleep(2 ** attempt)
                continue
            self._last_call = time.time()
            self.api_calls += 1

            if r.status_code in (403, 429):
                if r.headers.get("Retry-After"):
                    time.sleep(int(r.headers["Retry-After"]) + 1)
                    continue
                if r.headers.get("X-RateLimit-Remaining") == "0":
                    self._wait_for_reset(r)
                    continue
            if r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue

            body = None
            if r.status_code == 200:
                body = r.text if accept == RAW else r.json()
            else:
                print(f"  note: HTTP {r.status_code} for {path} {r.text[:100]!r}", flush=True)
            if r.status_code in CACHEABLE:
                cache_file.write_text(
                    json.dumps({"status": r.status_code, "body": body}), encoding="utf-8"
                )
            return r.status_code, body

        raise RuntimeError(f"Giving up on {path} after repeated failures")
