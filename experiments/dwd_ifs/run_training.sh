#!/usr/bin/env bash
# Training and evaluation of A2E, CA2E and SA2E on the DWD/IFS dataset with the settings of
# experiments/dwd_ifs/settings.py.
#
# Steps: reference forecasts (IFS, persistence, PeEn), AnEn, forward selection and evaluation of AnEn_FS, A2E training
# (all stations) and evaluation, CA2E training and evaluation, SA2E training (all stations, neighbours and kernel of
# settings.SPATIAL) and evaluation. Deep Analog: run_deepanalog.sh. All scores go to
# experiments/dwd_ifs/evaluation/metrics_evaluation.csv on the same machine.
#
# Usage, in a terminal on the server (from any directory; runs in the repository root):
#   bash experiments/dwd_ifs/run_training.sh             # all steps
#   bash experiments/dwd_ifs/run_training.sh 5           # from step 5 on (e.g. after an abort)
#   bash experiments/dwd_ifs/run_training.sh --list      # list the steps
#
# The output is shown in the terminal and written to logs/dwd_ifs/<step>_<module>.log. The script stops at the first
# failed step. Running it again continues: models with a history JSON (finished runs) are skipped. For a model that was
# interrupted (model file without history JSON), Api.train asks in the terminal: 1 = resume, 2 = start over.
set -euo pipefail

cd "$(dirname "$0")/../.."
PY=".venv/bin/python"
LOG_DIR="logs/dwd_ifs"
export PYTHONUNBUFFERED=1

STEPS=(
  "experiments.dwd_ifs.baselines_metrics"
  "experiments.dwd_ifs.anen_metrics"
  "experiments.dwd_ifs.AnEn_Train"
  "experiments.dwd_ifs.anen_fs_metrics"
  "experiments.dwd_ifs.A2E_Train"
  "experiments.dwd_ifs.a2e_metrics"
  "experiments.dwd_ifs.CA2E_Train"
  "experiments.dwd_ifs.ca2e_metrics"
  "experiments.dwd_ifs.SA2E_Train"
  "experiments.dwd_ifs.sa2e_metrics"
)

if [[ "${1:-}" == "--list" ]]; then
  for i in "${!STEPS[@]}"; do printf "%2d  %s\n" $((i + 1)) "${STEPS[$i]}"; done
  exit 0
fi

FIRST="${1:-1}"
if ! [[ "$FIRST" =~ ^[0-9]+$ ]] || (( FIRST < 1 || FIRST > ${#STEPS[@]} )); then
  echo "First step must be a number between 1 and ${#STEPS[@]} (see --list)." >&2
  exit 1
fi

if [[ ! -x "$PY" ]]; then
  echo "No Python environment at $PY (repository root: $(pwd))." >&2
  exit 1
fi

mkdir -p "$LOG_DIR"
echo "$(date '+%F %T')  DWD/IFS training in $(pwd), branch $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"

for (( i = FIRST - 1; i < ${#STEPS[@]}; i++ )); do
  module="${STEPS[$i]}"
  step=$(printf "%02d" $((i + 1)))
  log="$LOG_DIR/${step}_${module##*.}.log"
  start=$(date +%s)
  echo
  echo "$(date '+%F %T')  ===== [$step/${#STEPS[@]}] $module  (log: $log)"
  if ! "$PY" -m "$module" 2>&1 | tee "$log"; then
    echo "$(date '+%F %T')  ===== [$step/${#STEPS[@]}] FAILED after $(( ($(date +%s) - start) / 60 )) min, see $log" >&2
    echo "Continue with: bash experiments/dwd_ifs/run_training.sh $((i + 1))" >&2
    exit 1
  fi
  echo "$(date '+%F %T')  ===== [$step/${#STEPS[@]}] done in $(( ($(date +%s) - start) / 60 )) min"
done

echo
echo "$(date '+%F %T')  All steps done."
