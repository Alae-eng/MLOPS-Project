"""Prometheus metrics, served at GET /metrics (read by Prometheus, not exposed by nginx).

Three groups (see monitoring/README.md):
    service health   cigen_requests_total, cigen_generation_seconds
    model quality    cigen_generations_total, cigen_retries_total, cigen_feedback_total
                     + cigen_baseline: what CT measured for the accepted version (registry),
                       so alerts compare live numbers to it instead of to hand-typed thresholds
    input drift      cigen_detected_total: package managers seen in real requests

Labels only take a few known values (never the repo URL: one series per repo would blow
up Prometheus). Each app gets its own CollectorRegistry, so tests can build many apps.
"""
from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

# What CT measures and the live service can measure too (registry/current.json fields).
BASELINE_FIELDS = ("lint_pass_rate", "avg_retries")

# Generation time: from ~1 s (cache, stub) to nginx's 600 s limit.
SECONDS_BUCKETS = (0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600)


class Metrics:
    def __init__(self):
        self.registry = r = CollectorRegistry()
        self.requests = Counter("cigen_requests", "Generate requests by HTTP status and error code",
                                ["status", "error"], registry=r)
        self.seconds = Histogram("cigen_generation_seconds", "Time of new (not cached) generations",
                                 buckets=SECONDS_BUCKETS, registry=r)
        self.generations = Counter("cigen_generations", "New generations by lint result and template fallback",
                                   ["lint", "fallback"], registry=r)
        self.retries = Counter("cigen_retries", "LLM retries summed over new generations", registry=r)
        self.cache_hits = Counter("cigen_cache_hits", "Answers served from the cache", registry=r)
        self.detected = Counter("cigen_detected", "Package manager of the repos sent by users",
                                ["package_manager"], registry=r)
        self.feedback = Counter("cigen_feedback", "User ratings", ["rating"], registry=r)
        self.info = Gauge("cigen_info", "Version being served (value is always 1)",
                          ["prompt_version", "model"], registry=r)
        self.baseline = Gauge("cigen_baseline", "CT result of the version accepted by the gate",
                              ["metric"], registry=r)

    def observe_generation(self, result: dict) -> None:
        if result["cached"]:
            self.cache_hits.inc()
            return
        lint = {True: "ok", False: "fail", None: "none"}[result["lint_ok"]]
        self.generations.labels(lint=lint, fallback=str(result["template_fallback"]).lower()).inc()
        self.retries.inc(result["retries"] or 0)
        self.seconds.observe(result["seconds"]["total"])
        self.detected.labels(package_manager=result["detected"].get("package_manager") or "unknown").inc()

    def render(self, served: dict, accepted: dict | None) -> bytes:
        """Refresh the version gauges (cheap file read), then export everything."""
        self.info.clear()
        self.info.labels(prompt_version=str(served.get("prompt_version")), model=str(served.get("model"))).set(1)
        self.baseline.clear()
        for field in BASELINE_FIELDS:
            if accepted and accepted.get(field) is not None:
                self.baseline.labels(metric=field).set(accepted[field])
        return generate_latest(self.registry)
