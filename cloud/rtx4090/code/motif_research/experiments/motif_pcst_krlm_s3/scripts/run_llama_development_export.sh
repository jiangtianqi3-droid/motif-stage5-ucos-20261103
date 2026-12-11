#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
repo=$(cd "$root/../.." && pwd)
output=$(realpath -- "$1")
shift
legacy=/mnt/d/motif-phase4-work/motif-pcst-api-poc-20261117-codex/motif-research
stage=/mnt/d/motif-phase4-work/motif-stage7-asymmetric-20261106
runtime_env=/mnt/d/ultra-phase1-env/env
upstream_runtime="$repo/experiments/motif_pcst_structural_p2/results/grounded_pcst_v2_pilot/runtime"
mkdir -p "$output/runtime/tmp"
for kind in torch triton; do
    if [[ -d "$upstream_runtime/$kind" && ! -e "$output/runtime/$kind" ]]; then
        cp -a -- "$upstream_runtime/$kind" "$output/runtime/$kind"
    fi
done
export MOTIF_LEGACY_REPO="$legacy"
export PYTHONPATH="$repo:$repo/experiments/motif_pcst_structural_p2:$repo/experiments/p2a_evidence_audit_v21:$legacy/experiments/motif_pcst_diagnostic_p2:$legacy/experiments/motif_pcst_structural_p1:$legacy/experiments/motif_pcst_api_poc_v1:$legacy/experiments/motif_pcst_api_poc_v1/dependencies:$legacy/experiments:$stage/runtime:$stage"
export PYTHONDONTWRITEBYTECODE=1 MOTIF_EVAL_CACHE=0 CUDA_HOME="$runtime_env"
export TORCH_EXTENSIONS_DIR="$output/runtime/torch" TRITON_CACHE_DIR="$output/runtime/triton"
export TMPDIR="$output/runtime/tmp"
export CPATH=/mnt/d/ultra-phase1-env/cuda-headers/include PATH="$runtime_env/bin:$PATH"
export MAX_JOBS=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TORCH_CUDA_ARCH_LIST=8.6
export CC=/mnt/d/ultra-phase1-env/ubuntu-gcc/root/usr/bin/gcc-11 CXX=/mnt/d/ultra-phase1-env/ubuntu-gcc/root/usr/bin/g++-11
cd "$repo"
exec "$runtime_env/bin/python" -u -m experiments.motif_pcst_krlm_s3.scripts.export_llama_development --output "$output" "$@"
