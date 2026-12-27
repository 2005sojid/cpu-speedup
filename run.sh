#!/usr/bin/env bash
# Run one module in the project environment, for example: bash run.sh detection.convert
cd "$(dirname "$0")"
export CPU_SPEEDUP_DATA="${CPU_SPEEDUP_DATA:-$HOME/cpu-speedup}" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
exec "$CPU_SPEEDUP_DATA/.venv/bin/python" -u -W ignore -m "$@"
