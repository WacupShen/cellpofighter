#!/bin/bash
#SBATCH --partition=A100q
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=9
#SBATCH --time=1-00:00:00
#SBATCH --job-name=rfdetr_lc
#SBATCH --output=Job_%j.txt

STEP="${1:-}"
if [ $# -gt 0 ]; then shift; fi
case "$STEP" in
    doctor|verify-data|prepare|smoke|one|train|dev|first-pass|all-seeds|report|final) ;;
    *)
        echo "Usage: sbatch run.sbatch {doctor|verify-data|prepare|smoke|one|train|dev|first-pass|all-seeds|report|final} [learning_curve.py args]"
        echo "Got: '$STEP'"
        exit 1
        ;;
esac

cd "${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
set -eo pipefail
export PYTHONUNBUFFERED=1

BATCH="${BATCH:-16}"
ACCUM="${ACCUM:-1}"
WORKERS="${WORKERS:-8}"
CONDA_ENV="${CONDA_ENV:-rfdetr}"
USE_VENV="${USE_VENV:-0}"

resolve_python() {
    if [ -n "${PYTHON_BIN:-}" ]; then
        PY="$PYTHON_BIN"
        return 0
    fi
    if [ "$USE_VENV" = "1" ] && [ -x ".venv/bin/python" ]; then
        PY=".venv/bin/python"
        return 0
    fi
    if command -v conda >/dev/null 2>&1; then
        eval "$(conda shell.bash hook)"
    elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
        source "$HOME/miniconda3/etc/profile.d/conda.sh"
    elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
        source "$HOME/anaconda3/etc/profile.d/conda.sh"
    elif [ -f "$HOME/.bashrc" ]; then
        source "$HOME/.bashrc"
    fi
    if command -v conda >/dev/null 2>&1 && conda env list | awk '{print $1}' | grep -Fxq "$CONDA_ENV"; then
        conda activate "$CONDA_ENV"
        PY="$(command -v python)"
        return 0
    fi
    if [ -x ".venv/bin/python" ]; then
        PY=".venv/bin/python"
        return 0
    fi
    echo "ERROR: Neither conda env '$CONDA_ENV' nor .venv/bin/python was found." >&2
    exit 1
}

resolve_python
echo "Job ${SLURM_JOB_ID:-local} on $(hostname), step=$STEP, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}, python=$PY, batch=$BATCH, accum=$ACCUM, workers=$WORKERS, args=$*"
"$PY" -c "import sys, torch; print('python', sys.version.split()[0], '| torch', torch.__version__, '| cuda_available', torch.cuda.is_available(), '| gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

case "$STEP" in
    doctor)
        "$PY" learning_curve.py doctor "$@"
        ;;
    verify-data)
        "$PY" learning_curve.py verify-data "$@"
        ;;
    prepare)
        "$PY" learning_curve.py prepare --workers "$WORKERS" "$@"
        ;;
    smoke)
        "$PY" learning_curve.py doctor "$@"
        "$PY" learning_curve.py smoke --workers "$WORKERS" --batch "$BATCH" --accum "$ACCUM" "$@"
        ;;
    one)
        "$PY" learning_curve.py train --workers "$WORKERS" --batch "$BATCH" --accum "$ACCUM" "$@"
        "$PY" learning_curve.py dev --workers "$WORKERS" "$@"
        "$PY" learning_curve.py final --confirm-final-protocol --workers "$WORKERS" "$@"
        ;;
    train)
        "$PY" learning_curve.py train --workers "$WORKERS" --batch "$BATCH" --accum "$ACCUM" "$@"
        ;;
    dev)
        "$PY" learning_curve.py dev --workers "$WORKERS" "$@"
        ;;
    first-pass)
        "$PY" learning_curve.py doctor "$@"
        "$PY" learning_curve.py smoke --workers "$WORKERS" --batch "$BATCH" --accum "$ACCUM" "$@"
        "$PY" learning_curve.py first-pass --workers "$WORKERS" --batch "$BATCH" --accum "$ACCUM" "$@"
        ;;
    all-seeds)
        "$PY" learning_curve.py doctor "$@"
        "$PY" learning_curve.py smoke --workers "$WORKERS" --batch "$BATCH" --accum "$ACCUM" "$@"
        "$PY" learning_curve.py all-seeds --workers "$WORKERS" --batch "$BATCH" --accum "$ACCUM" "$@"
        ;;
    report)
        "$PY" learning_curve.py report "$@"
        ;;
    final)
        "$PY" learning_curve.py final --confirm-final-protocol --workers "$WORKERS" "$@"
        ;;
esac
echo "Step $STEP done."
