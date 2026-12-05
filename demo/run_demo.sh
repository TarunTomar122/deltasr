#!/bin/bash
# Start the DeltaSR live demo. Extra arguments go to server.py (e.g. --port 9000, --tau 3).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
fi
export PYTHONDONTWRITEBYTECODE=1
# Optional GPU memory cap (about 15% of unified memory). Set DEMO_MEM_CAP=1 to enable it.
if [ -n "${DEMO_MEM_CAP:-}" ]; then
  export PYTORCH_MPS_HIGH_WATERMARK_RATIO=${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.15}
  export PYTORCH_MPS_LOW_WATERMARK_RATIO=${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.1}
  export DEMO_MEM_FRACTION=${DEMO_MEM_FRACTION:-0.15}
fi
exec "$PY" server.py "$@"
