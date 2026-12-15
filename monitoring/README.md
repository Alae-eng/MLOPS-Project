# Monitoring

```
API /metrics ──► Prometheus (stores numbers, evaluates alerts.yml) ──► Grafana (dashboard)
API feedback ──► SQLite (data/api.db) ──► python -m api.store ──► repos to add to the dataset ──► CT
```

Started by `docker compose up`: Grafana http://localhost:3000, Prometheus http://localhost:9090.

| What | Metric | Why |
|---|---|---|
| Service health | `cigen_requests_total{status,error}`, `cigen_generation_seconds` | traffic, errors, latency |
| Model quality | `cigen_generations_total{lint,fallback}`, `cigen_retries_total`, `cigen_feedback_total` | the model's behaviour on real repos |
| Baseline | `cigen_baseline{metric}` | what CT measured for the accepted version (registry), the reference for alerts |
| Input drift | `cigen_detected_total{package_manager}` | are users' repos like the dataset's? |

Alerts (`alerts.yml`): API down, LLM unavailable, lint pass rate below the CT baseline
by more than 2 standard errors. They show in Prometheus and Grafana; sending them
(mail, Slack) would need Alertmanager, not set up here.

Files: `prometheus.yml` (what to scrape), `alerts.yml`, `grafana/` (data source and
dashboard, loaded at startup: edit the JSON, not the UI).
