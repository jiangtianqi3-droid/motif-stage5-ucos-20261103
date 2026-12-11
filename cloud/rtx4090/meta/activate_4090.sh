#!/usr/bin/env bash
# Source this after activating your Linux Python 3.10 environment.
_krlm_ws="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export KRLM_WORKSPACE="$_krlm_ws"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export TORCH_CUDA_ARCH_LIST=8.9
export PYTHONPATH="$_krlm_ws/code/motif_research:$_krlm_ws/code/stage7_runtime/runtime:$_krlm_ws/code/motif_upstream:$_krlm_ws/code/motif_research/experiments/motif_pcst_structural_p2:$_krlm_ws/code/motif_research/experiments/p2a_evidence_audit_v21:$_krlm_ws/code/motif_research/experiments/motif_pcst_diagnostic_p2:$_krlm_ws/code/motif_research/experiments/motif_pcst_structural_p1:$_krlm_ws/code/motif_research/experiments/motif_pcst_api_poc_v1:$_krlm_ws/code/motif_research/experiments:$_krlm_ws/code/stage7_runtime:$_krlm_ws/code/stage7_runtime/runtime:$_krlm_ws/code/motif_research/experiments/motif_pcst_krlm_s3/scripts:$_krlm_ws/code/motif_research/experiments/motif_pcst_krlm_s3/tests${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$_krlm_ws/run/tmp"
export TORCH_EXTENSIONS_DIR="$_krlm_ws/run/torch_extensions"
export TRITON_CACHE_DIR="$_krlm_ws/run/triton"
mkdir -p "$TMPDIR" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR"
unset _krlm_ws
