#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

SEEDS="${SEEDS:-0}"
CELL_LEVELS="${CELL_LEVELS:-25 50 100 200 400 800}"
BATCH="${BATCH:-16}"
ACCUM="${ACCUM:-1}"
WORKERS="${WORKERS:-8}"
PREP_TIME="${PREP_TIME:-02:00:00}"
SMOKE_TIME="${SMOKE_TIME:-01:00:00}"
RUN_TIME="${RUN_TIME:-1-00:00:00}"
REPORT_TIME="${REPORT_TIME:-01:00:00}"

export BATCH ACCUM WORKERS

PREP_ID=$(sbatch --parsable --time="$PREP_TIME" --job-name=rf_lc_prep run.sbatch prepare "$@")
echo "Submitted prepare job: $PREP_ID"

SMOKE_ID=$(sbatch --parsable --dependency=afterok:"$PREP_ID" --time="$SMOKE_TIME" --job-name=rf_lc_smoke run.sbatch smoke "$@")
echo "Submitted smoke job:   $SMOKE_ID (afterok:$PREP_ID)"

JOB_IDS=()
for s in $SEEDS; do
    for c in $CELL_LEVELS; do
        JID=$(sbatch --parsable --dependency=afterok:"$SMOKE_ID" --time="$RUN_TIME" --job-name="rf_c${c}_s${s}" run.sbatch one --cells "$c" --seed "$s" "$@")
        JOB_IDS+=("$JID")
        echo "Submitted c${c}_s${s}: $JID (afterok:$SMOKE_ID)"
    done
done

DEPS=$(IFS=:; echo "${JOB_IDS[*]}")
REP_ID=$(sbatch --parsable --dependency=afterok:"$DEPS" --time="$REPORT_TIME" --job-name=rf_lc_report run.sbatch report "$@")
echo "Submitted report job:  $REP_ID (afterok:$DEPS)"
echo "Monitor with: squeue -u $USER"
