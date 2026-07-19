# --- AI Doc Insights ------------------------------------------------------
FROM python:3.12-slim

# Don't buffer logs; don't write .pyc files.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv/app

# Install dependencies first for better layer caching.
COPY pyproject.toml README.md LICENSE ./
COPY app ./app
COPY static ./static
RUN pip install --no-cache-dir .

# Run as an unprivileged user; the database lives in a writable data dir.
RUN useradd --create-home appuser \
    && mkdir -p /srv/app/data \
    && chown -R appuser:appuser /srv/app
USER appuser

ENV DATABASE_PATH=/srv/app/data/analyses.db
EXPOSE 8000

CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
