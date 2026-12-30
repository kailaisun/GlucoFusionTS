#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
read -r -a seeds <<< "${SEEDS:-${SEED:-0}}"
for kind in spectrogram rp gaf mtf line; do
    "${PYTHON:-python}" -u train_mamba_single_img.py \
        --data "${DATA:-raw_data}" --results_dir "${RESULTS_DIR:-runs/paper}" \
        --gpu "${GPU:-0}" --seeds "${seeds[@]}" --horizons "${HORIZONS:-15,30,45,60,75,90}" \
        --image_type "$kind" "$@"
done
