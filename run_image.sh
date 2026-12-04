#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_dir"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
exec "$repo_dir/.venv/bin/python" grounded_sam2_hf_model_demo.py   --grounding-model "$repo_dir/models/grounding-dino-tiny" "$@"
