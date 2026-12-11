#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$ROOT/logs"
# One GPU worker, sequential. Completed result identities are verified on resume.
exec 9>"$ROOT/gpu.lock"
flock -n 9 || { echo 'Stage7 is already running'; exit 1; }
for stage in init static query synergy source-controls rrf formal report; do
  echo "Starting $stage"
  bash "$ROOT/run.sh" experiment.py "$stage" >>"$ROOT/logs/$stage.log" 2>&1
done
# Plotting uses the already installed Windows matplotlib, not the ML environment.
PLOT_PYTHON=${STAGE7_PLOT_PYTHON:-/mnt/e/Python/Python39/python.exe}
"$PLOT_PYTHON" "$(wslpath -w "$ROOT/plot_results.py")" >>"$ROOT/logs/plots.log" 2>&1
