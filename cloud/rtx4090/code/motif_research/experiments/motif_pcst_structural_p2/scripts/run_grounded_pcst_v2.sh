#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
env=/mnt/d/ultra-phase1-env/env
stage=/mnt/d/motif-phase4-work/motif-stage7-asymmetric-20261106
legacy=${MOTIF_LEGACY_REPO:-/mnt/d/motif-phase4-work/motif-pcst-api-poc-20261117-codex/motif-research}
runtime="$root/results/grounded_pcst_v2_pilot/runtime"
mkdir -p "$runtime/tmp"
export MOTIF_LEGACY_REPO="$legacy"
export PYTHONPATH="$root:$root/../p2a_evidence_audit_v21:$legacy/experiments/motif_pcst_diagnostic_p2:$legacy/experiments/motif_pcst_structural_p1:$legacy/experiments/motif_pcst_api_poc_v1:$legacy/experiments/motif_pcst_api_poc_v1/dependencies:$legacy/experiments:$stage/runtime:$stage"
export PYTHONDONTWRITEBYTECODE=1 MOTIF_EVAL_CACHE=0 CUDA_HOME="$env"
export TORCH_EXTENSIONS_DIR="$runtime/torch" TRITON_CACHE_DIR="$runtime/triton" TMPDIR="$runtime/tmp"
export CPATH=/mnt/d/ultra-phase1-env/cuda-headers/include PATH="$env/bin:$PATH"
export MAX_JOBS=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TORCH_CUDA_ARCH_LIST=8.6
export CC=/mnt/d/ultra-phase1-env/ubuntu-gcc/root/usr/bin/gcc-11 CXX=/mnt/d/ultra-phase1-env/ubuntu-gcc/root/usr/bin/g++-11
cd "$root"
exec "$env/bin/python" -u -m p2f.grounded_v2_run "$@"
