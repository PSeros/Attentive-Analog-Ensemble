#!/usr/bin/env bash
# Training of Deep Analog (Hu et al. 2023) on the DWD/IFS dataset with the DeepAnalogs package
# (https://github.com/uga-gaim/DeepAnalog): hyperparameter tuning (window T3/T5/T7 x model dimension 10/20) on the
# 8 stations of the A2E hyperparameter searches, selection on the validation period 2023, then one model per station
# with the selected hyperparameters, embeddings and evaluation on the test period. Windows, grid, tuning stations,
# periods and scaling: experiments/dwd_ifs/deepanalog/prepare_data.py.
#
# Usage, in a terminal on the server (from any directory; runs in the repository root):
#   bash experiments/dwd_ifs/run_deepanalog.sh setup [cpu]        PyTorch environment .venv-deepanalog (once; cpu: CPU
#                                                                 build of PyTorch)
#   bash experiments/dwd_ifs/run_deepanalog.sh prepare            input files, scaling and configurations (again); not
#                                                                 while training runs read the input files
#   bash experiments/dwd_ifs/run_deepanalog.sh smoke [WINDOW]     first tuning station, 1 epoch, 2 % of the triplets:
#                                                                 check, timing, memory (WINDOW T3, T5, T7; default T7)
#   bash experiments/dwd_ifs/run_deepanalog.sh tune               tuning runs: 6 configurations x 8 stations
#   bash experiments/dwd_ifs/run_deepanalog.sh select             validation scores, selected hyperparameters
#   bash experiments/dwd_ifs/run_deepanalog.sh final [STATION ...]
#                                                                 selected configuration on all (or these) stations;
#                                                                 the tuning stations are already trained
#   bash experiments/dwd_ifs/run_deepanalog.sh embed [STATION ...]
#                                                                 embeddings of the final models
#   bash experiments/dwd_ifs/run_deepanalog.sh metrics [STATION ...]
#                                                                 evaluation on 2024 (TensorFlow environment .venv)
#                                                                 with k selected per station on 2023 and with k = 500:
#                                                                 Models DeepAnalog_kstation and DeepAnalog_k500 in
#                                                                 metrics_evaluation.csv
#   bash experiments/dwd_ifs/run_deepanalog.sh all                tune, select, final, embed, metrics
#
# Environment variables:
#   JOBS=8               training runs in parallel (default 8); with JOBS > 1 the output goes only to the logs
#   THREADS=2            CPU threads per run (OMP_NUM_THREADS; default: cores / JOBS)
#   MEMORY_MAX=16G       memory limit per run (systemd user unit without swap); prints the memory peak
#   KEEP_INTERMEDIATE=1  keep the triplet and sorting pickles of finished runs (T3: about 4 GB per run)
# Memory per run: the sorted reverse analogs take about 3 GB for T3 and 3.5 GB for T7 (printed by prepare), held
# twice while the sorting processes are collected. Check the peak with `MEMORY_MAX=16G ... smoke T7` before the tuning.
#
# Output per run (dwd_ifs/Trained_Models/DeepAnalog/<configuration>/<station>, .../DeepAnalog/Smoke/<window>):
#   config.yaml                written by prepare_data.py
#   embedding_epoch-XXXXX.pt   TorchScript model after each epoch (with the scaler of the training period)
#   losses.pkl                 training and validation loss per epoch
#   complete                   marker of a finished run; runs with this file are skipped
#   embeddings.npz             embeddings of all windows (embed)
# Logs: logs/dwd_ifs_deepanalog/<configuration>_<station>.log. Failed runs are listed at the end; the other runs
# continue.
set -euo pipefail

SCRIPT="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")/../.."
VENV=".venv-deepanalog"
PY="$VENV/bin/python"
TF_PY=".venv/bin/python"
MODULE="experiments.dwd_ifs.deepanalog"
REQUIREMENTS="experiments/dwd_ifs/deepanalog/requirements.txt"
MODEL_DIR="experiments/dwd_ifs/Trained_Models/DeepAnalog"
SCALER_FILE="experiments/data/dwd_ifs/deepanalog/scaler.npz"
LOG_DIR="logs/dwd_ifs_deepanalog"
JOBS="${JOBS:-8}"
THREADS="${THREADS:-$(( $(nproc) / JOBS > 0 ? $(nproc) / JOBS : 1 ))}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$THREADS" VENV PY MODULE MODEL_DIR LOG_DIR JOBS

setup() {
  [[ -x "$PY" ]] || uv venv "$VENV" --python 3.11
  if [[ "${1:-}" == "cpu" ]]; then
    uv pip install --python "$PY" torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
  fi
  uv pip install --python "$PY" -r "$REQUIREMENTS"
  "$PY" -c "import torch; print('torch', torch.__version__, '- CUDA available:', torch.cuda.is_available())"
}

require_env() {
  if [[ ! -x "$VENV/bin/deep_analogs_train" ]]; then
    echo "No DeepAnalogs environment at $VENV (repository root: $(pwd)). Run: bash experiments/dwd_ifs/run_deepanalog.sh setup" >&2
    exit 1
  fi
}

check_window() {
  if [[ ! "$1" =~ ^T(3|5|7)$ ]]; then
    echo "Unknown window '$1' (T3, T5 or T7)." >&2
    exit 1
  fi
}

train_run() {  # $1 = run directory with config.yaml (relative to the repository root)
  local out="$1" name log start cmd
  name="${out#"$MODEL_DIR"/}"
  name="${name//\//_}"
  log="$LOG_DIR/$name.log"
  if [[ -f "$out/complete" ]]; then
    echo "$name: already trained, skipped"
    return 0
  fi
  start=$(date +%s)
  echo "$(date '+%F %T')  start $name  (log: $log)"
  cmd=("$(pwd)/$PY" -m "$MODULE.train" "$out/config.yaml")
  if [[ -n "${MEMORY_MAX:-}" ]]; then
    cmd=(systemd-run --user --wait --pipe --same-dir -E PYTHONUNBUFFERED=1 -E OMP_NUM_THREADS="$OMP_NUM_THREADS"
         -p MemoryMax="$MEMORY_MAX" -p MemorySwapMax=0 "${cmd[@]}")
  fi
  if (( JOBS > 1 )); then
    "${cmd[@]}" > "$log" 2>&1 || true
  else
    "${cmd[@]}" 2>&1 | tee "$log" || true
  fi
  if ! grep -q "Model training complete" "$log"; then
    echo "$(date '+%F %T')  FAILED $name, see $log" >&2
    return 1
  fi
  if [[ "${KEEP_INTERMEDIATE:-0}" != 1 ]]; then
    rm -f "$out"/samples.pkl "$out"/forecasts.pkl "$out"/sorted_members.pkl "$out"/sample_times.pkl \
          "$out"/train_validate_indices.pkl
  fi
  touch "$out/complete"
  local seconds=$(( $(date +%s) - start ))
  echo "$(date '+%F %T')  done  $name in $(( seconds / 60 )) min $(( seconds % 60 )) s ($(grep -c '^Epoch ' "$log") epochs)"
}
export -f train_run

train_all() {  # run directories as arguments
  local failed=() run
  local version
  version=$(git rev-parse --abbrev-ref HEAD 2>/dev/null)" @ "$(git rev-parse --short HEAD 2>/dev/null) || version="no git"
  echo "$(date '+%F %T')  $# runs, $JOBS in parallel, $OMP_NUM_THREADS threads each; DeepAnalogs in $(pwd) ($version)"
  printf '%s\0' "$@" | xargs -0 -P "$JOBS" -I{} bash -c 'train_run "$1"' _ {} || true
  for run in "$@"; do
    [[ -f "$run/complete" ]] || failed+=("$run")
  done
  if (( ${#failed[@]} )); then
    echo "$(date '+%F %T')  ${#failed[@]} of $# runs not finished:" >&2
    printf '  %s\n' "${failed[@]}" >&2
    exit 1
  fi
  echo "$(date '+%F %T')  all $# runs finished."
}

tune() {
  local runs
  mapfile -t runs < <("$PY" -m "$MODULE.prepare_data" --list tuning)
  (( ${#runs[@]} )) || exit 1
  train_all "${runs[@]}"
}

select_hyperparameters() {
  "$PY" -m "$MODULE.tuning"
}

final() {  # station IDs as arguments (default all)
  local runs
  "$PY" -m "$MODULE.prepare_data" --configs-only
  mapfile -t runs < <("$PY" -m "$MODULE.prepare_data" --list final "$@")
  (( ${#runs[@]} )) || exit 1
  train_all "${runs[@]}"
}

embed() {
  "$PY" -m "$MODULE.embed" "$@"
}

metrics() {
  if [[ ! -x "$TF_PY" ]]; then
    echo "No TensorFlow environment at $TF_PY (repository root: $(pwd))." >&2
    exit 1
  fi
  "$TF_PY" -m experiments.dwd_ifs.deepanalog_metrics --k station "$@"
  "$TF_PY" -m experiments.dwd_ifs.deepanalog_metrics "$@"
}

COMMAND="${1:-}"
case "$COMMAND" in
  setup) setup "${2:-}"; exit 0 ;;
  prepare|smoke|tune|select|final|embed|metrics|all) ;;
  *) sed -n '2,45p' "$SCRIPT"; exit 1 ;;
esac
ARGS=("${@:2}")
if [[ "$COMMAND" == metrics ]]; then
  metrics "${ARGS[@]}"
  exit 0
fi
require_env
mkdir -p "$LOG_DIR"
if [[ "$COMMAND" == prepare ]]; then
  "$PY" -m "$MODULE.prepare_data"
  exit 0
fi
[[ -f "$MODEL_DIR/Smoke/T7/config.yaml" && -f "$SCALER_FILE" ]] || "$PY" -m "$MODULE.prepare_data"

case "$COMMAND" in
  smoke)
    WINDOW="${2:-T7}"
    check_window "$WINDOW"
    rm -f "$MODEL_DIR/Smoke/$WINDOW/complete"
    JOBS=1 train_run "$MODEL_DIR/Smoke/$WINDOW"
    ;;
  tune)
    tune
    echo "Next: bash experiments/dwd_ifs/run_deepanalog.sh select"
    ;;
  select)
    select_hyperparameters
    echo "Next: bash experiments/dwd_ifs/run_deepanalog.sh final"
    ;;
  final)
    final "${ARGS[@]}"
    echo "Next: bash experiments/dwd_ifs/run_deepanalog.sh embed"
    ;;
  embed)
    embed "${ARGS[@]}"
    echo "Next: bash experiments/dwd_ifs/run_deepanalog.sh metrics"
    ;;
  all)
    echo "$(date '+%F %T')  ===== tune"
    tune
    echo "$(date '+%F %T')  ===== select"
    select_hyperparameters
    echo "$(date '+%F %T')  ===== final"
    final
    echo "$(date '+%F %T')  ===== embed"
    embed
    echo "$(date '+%F %T')  ===== metrics"
    metrics
    echo "$(date '+%F %T')  ===== all steps done."
    ;;
esac
