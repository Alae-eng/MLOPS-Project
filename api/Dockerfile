# Backend image: FastAPI + detectors + Member B's generator + actionlint.
# Build from the project root (it needs several folders):
#   docker build -f api/Dockerfile -t cigen-api .
# The LLM is NOT inside: the API calls Ollama at OLLAMA_URL (separate model server).
FROM python:3.12-slim

# git: download repos. shellcheck: actionlint uses it to check shell lines, as on
# GitHub's runners (CT), so lint results here match CT's. curl: healthcheck.
RUN apt-get update \
 && apt-get install -y --no-install-recommends git shellcheck curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# actionlint, same pinned version as CI/CT, checked against its published checksum.
ARG ACTIONLINT_VERSION=1.7.12
ARG ACTIONLINT_SHA256=8aca8db96f1b94770f1b0d72b6dddcb1ebb8123cb3712530b08cc387b349a3d8
RUN curl -fsSL -o /tmp/actionlint.tar.gz \
      "https://github.com/rhysd/actionlint/releases/download/v${ACTIONLINT_VERSION}/actionlint_${ACTIONLINT_VERSION}_linux_amd64.tar.gz" \
 && echo "${ACTIONLINT_SHA256}  /tmp/actionlint.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/actionlint.tar.gz -C /usr/local/bin actionlint \
 && rm /tmp/actionlint.tar.gz

WORKDIR /app

# Dependencies first: this layer is reused as long as requirements.txt is unchanged.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only the code the API runs (no tests, results, dataset cache, agent, frontend).
COPY api/ api/
COPY generator/ generator/
COPY detectors/ detectors/
COPY evaluation/ evaluation/
COPY prompts/ prompts/
COPY registry/ registry/

# Not root: the API downloads strangers' repositories.
# data/: the SQLite file of generations + feedback (a volume in docker-compose.yml).
RUN useradd --create-home --uid 1001 app && mkdir -p /app/data && chown app /app/data
USER app

ENV PYTHONUNBUFFERED=1 \
    OLLAMA_URL=http://ollama:11434

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD curl -fsS http://localhost:8000/api/health || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
