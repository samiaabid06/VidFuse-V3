#!/bin/sh
# Production entry point: bring the database schema up to date, then serve the API.
# The API starts the analysis worker as a supervised child process (WORKER_AUTOSTART=true),
# which shares the persistent DATA_DIR volume with it.
set -e
cd /app/backend
mkdir -p "${DATA_DIR:-/data}"
alembic upgrade head
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-7860}" \
  --proxy-headers --forwarded-allow-ips='*' --timeout-keep-alive 75
