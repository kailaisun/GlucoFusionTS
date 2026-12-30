#!/bin/sh
# Fit pooled coefficients only on training histories, separately for each horizon.
set -eu
cd "$(dirname "$0")/.."
for phase in fit test; do
    "${PYTHON:-python}" run.py "$phase" --data "${DATA:-raw_data}" \
        --out "${OUT:-runs/arima}" --models arima --seeds "${SEED:-0}"
done
