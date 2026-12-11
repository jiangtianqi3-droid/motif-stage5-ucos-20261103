#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
repo=$(cd "$root/../.." && pwd)
export PYTHONPATH="$root/results/phase05_runtime/deps:$repo:/mnt/d/motif-phase4-work/motif-stage7-asymmetric-20261106/runtime"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_LAUNCH_BLOCKING=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$repo"
exec /mnt/d/ultra-phase1-env/env/bin/python "$@"
