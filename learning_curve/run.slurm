#!/bin/bash
#SBATCH --partition=A100q
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=9
#SBATCH --time=2-00:00:00
#SBATCH --job-name=RF_spacr_curve
#SBATCH --output=RF_curve_%j.log

set -eo pipefail
cd -- "${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
export PYTHONUNBUFFERED=1

BATCH="${BATCH:-16}"
ACCUM="${ACCUM:-1}"
WORKERS="${WORKERS:-8}"
CONDA_ENV="${CONDA_ENV:-rfdetr}"
USE_VENV="${USE_VENV:-0}"

if [ -n "${PYTHON_BIN:-}" ]; then
    PY="$PYTHON_BIN"
elif [ "$USE_VENV" = "1" ] && [ -x ".venv/bin/python" ]; then
    PY=".venv/bin/python"
else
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
    elif [ -x ".venv/bin/python" ]; then
        PY=".venv/bin/python"
    else
        echo "ERROR: Neither conda env '$CONDA_ENV' nor .venv/bin/python was found." >&2
        exit 1
    fi
fi

echo "Job ${SLURM_JOB_ID:-local} on $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}, python=$PY"
"$PY" learning_curve.py doctor "$@"
"$PY" learning_curve.py smoke --workers "$WORKERS" --batch "$BATCH" --accum "$ACCUM" "$@"
"$PY" learning_curve.py first-pass --workers "$WORKERS" --batch "$BATCH" --accum "$ACCUM" "$@"
# Resume the same command after wall-time expiry; completed runs are skipped.
