#!/usr/bin/env bash
# Start the API on localhost, wait until it has loaded the artefact, then serve the app on the Space's port.
set -euo pipefail

uvicorn api.main:app --host 127.0.0.1 --port 8000 &
api_pid=$!

until curl -fs http://127.0.0.1:8000/health > /dev/null; do
    kill -0 "$api_pid" 2> /dev/null || { echo "API exited before it was ready" >&2; exit 1; }
    sleep 2
done
echo "API ready"

exec streamlit run app/Home.py \
    --server.address=0.0.0.0 \
    --server.port=8501 \
    --server.headless=true \
    --browser.gatherUsageStats=false
