#!/usr/bin/env bash
# Read-only Kalshi public-data collection + offline evaluation. Places no orders.
# Usage: ./run_multihorizon.sh [path/to/python]   (default: python3)
set -euo pipefail
cd "$(dirname "$0")"
PY="${1:-python3}"
export PYTHONPATH="$PWD/src"
HORIZONS=(60 180 360)
for m in "${HORIZONS[@]}"; do
  out="data/obs_${m}min.csv"
  if [[ -s "$out" ]]; then echo "skip $out (exists)"; continue; fi
  "$PY" -m market_xgb.collect_public --max-markets 3000 --workers 4 \
        --decision-minutes-before-close "$m" --output "$out"
done
"$PY" -m market_xgb.eval_horizons \
  --inputs data/obs_60min.csv data/obs_180min.csv data/obs_360min.csv \
  --config skydiscover/best_config.json --output artifacts/horizon_eval.json
