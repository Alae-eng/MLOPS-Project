# Image used by run_check.py to execute a generated workflow (run_ok).
# Goal: behave like a GitHub-hosted ubuntu runner where it matters for a Python CI.
#
#   GitHub runner                                  here
#   user "runner", not root                   ->   user "runner" (tests that behave differently as root)
#   passwordless sudo                         ->   same (workflows use `sudo apt-get install ...`)
#   setup-python's Python is owned by runner  ->   /usr/local (where python lives) owned by runner,
#     so `pip install` works without sudo           so `pip install` works without sudo
#   git, gcc, make preinstalled               ->   included in the official python:<version> image
#
# PY is the python-version the workflow asks for (3.12, 3.13, ...).
ARG PY=3.12
FROM python:${PY}

RUN apt-get update \
 && apt-get install -y --no-install-recommends sudo \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -m -u 1001 runner \
 && echo "runner ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/runner \
 && chown -R runner /usr/local \
 && mkdir -p /cache && chown runner /cache

USER runner
WORKDIR /home/runner
