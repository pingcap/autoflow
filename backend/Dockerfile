FROM python:3.11.18-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34 AS python-base
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

FROM python-base AS dependencies
COPY --from=ghcr.io/astral-sh/uv:0.11.10@sha256:bca7f6959666f3524e0c42129f9d8bbcfb0c180d847f5187846b98ff06125ead /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
COPY uv.lock pyproject.toml ./
RUN uv sync --frozen --no-dev --no-cache

FROM python-base AS runtime
COPY --from=dependencies /app/.venv /app/.venv
ENV HOME=/home/autoflow PYTHONPATH=/app NLTK_DATA=/opt/nltk_data WEB_CONCURRENCY=4 AUTOFLOW_PORT=8080
RUN groupadd --gid 10001 autoflow \
    && useradd --uid 10001 --gid autoflow --create-home --shell /usr/sbin/nologin autoflow \
    && install -d -m 0700 -o autoflow -g autoflow /shared/data \
    && python -c 'import nltk; [nltk.download(name, download_dir="/opt/nltk_data", raise_on_error=True) for name in ("stopwords", "punkt", "punkt_tab")]'
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn app.api_server:app --host 0.0.0.0 --port \"${AUTOFLOW_PORT}\" --workers \"${WEB_CONCURRENCY}\""]

FROM runtime AS api
COPY . /app/
USER 10001:10001

# This final stage remains compatible with releases that share one image between
# API and Celery. The Compose API target omits the worker's browser and supervisor.
FROM runtime AS worker
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/playwright
RUN apt-get update && apt-get install -y --no-install-recommends supervisor libatomic1 \
    && playwright install --with-deps --only-shell chromium \
    && chmod -R a+rX /opt/playwright && rm -rf /var/lib/apt/lists/*
COPY . /app/
COPY supervisord.conf /etc/supervisor/supervisord.conf
# Existing single-image worker deployments use this path.
RUN mkdir -p /usr/etc && ln -s /etc/supervisor/supervisord.conf /usr/etc/supervisord.conf
USER 10001:10001
