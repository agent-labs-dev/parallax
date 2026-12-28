# Hermes at the commit the results are pinned to. It needs Python 3.14 and its own source checkout: upstream refuses to
# build a wheel outside Nix.
FROM python:3.13-slim
ARG HERMES_COMMIT=f0d94882e89ab8d4098b5bb2f166adfb9ee0a0ab
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python PYTHONDONTWRITEBYTECODE=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates procps \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir uv==0.13.5 pytest \
 && git clone --quiet https://github.com/NousResearch/hermes-agent /opt/hermes \
 && git -C /opt/hermes checkout --quiet "$HERMES_COMMIT" \
 && uv sync --no-cache --locked --python 3.14.9 --extra mcp --extra anthropic --directory /opt/hermes \
 && ln -s /opt/hermes/.venv/bin/hermes /usr/local/bin/hermes \
 && useradd --create-home --home-dir /home/agent --shell /bin/sh agent \
 && mkdir /workspace && chown agent:agent /workspace
USER agent
WORKDIR /workspace
