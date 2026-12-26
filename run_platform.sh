#!/usr/bin/env bash
# Scanvidence 1-Click Platform Launcher

set -e

PORT=8000
echo "==============================================================="
echo "   SCANVIDENCE — MRI RESEARCH WORKSTATION   "
echo "==============================================================="
echo "Starting local server on http://127.0.0.1:$PORT ..."
echo ""

# Check python environment
cd "$(dirname "$0")"
if [ -d ".venv" ]; then
    PYTHON_BIN=".venv/bin/python3"
else
    PYTHON_BIN="python3"
fi

# Run the server
exec "$PYTHON_BIN" server.py "$PORT"
