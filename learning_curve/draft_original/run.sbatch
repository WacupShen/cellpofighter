#!/bin/bash
#SBATCH --partition=A100q
#SBATCH --gres=gpu:1
#SBATCH --mem=64G                  # each data-loading worker keeps the training fields in memory
#SBATCH --cpus-per-task=9          # the augmentation runs on the CPU: 9 CPUs -> 8 data-loading workers
#SBATCH --time=1-00:00:00          # enough for "all"; a short step starts sooner with e.g.  sbatch --time=04:00:00 ...
#SBATCH --job-name=v2_rfdetr
#SBATCH --output=Job_%j.txt
#
# One job file for every step. Submit from this folder (Training_run1):
#
#   sbatch run.sbatch STEP [selection]
#
# STEP:
#   build      part 1: store + dataset (~5 min). Look at its audit and aug_preview.png before training.
#   train      smoke test (2 epochs) -> training -> part 3 (results)
#   resume     continue an interrupted training from its last.ckpt -> part 3
#   infer      part 3 only (results of a trained run; e.g. other test sources or --scope all)
#   baseline   stock Cellpose-SAM in the "cellpose" env (setup_cellpose_env.sh), then part 3 again in the rfdetr env
#              so every table shows both models
#   all        build -> train (with smoke test) -> part 3 -> baseline (if the cellpose env exists) -> part 3
#
# [selection] is passed to every run.py call (default: config.py), e.g.
#   sbatch run.sbatch build
#   sbatch run.sbatch train
#   sbatch run.sbatch all   --train ctc_bf_hsc_brightfield ctc_bf_musc_brightfield revvity_brightfield --test yeaz_brightfield
#   sbatch --time=04:00:00 run.sbatch infer --scope all

STEP="$1"
if [ $# -gt 0 ]; then shift; fi
case "$STEP" in
    build|train|resume|infer|baseline|all) ;;
    *) echo "Usage: sbatch run.sbatch {build|train|resume|infer|baseline|all} [--train ...] [--test ...] [--scope ...]"
       echo "Got: '$STEP'"; exit 1 ;;
esac

cd "$SLURM_SUBMIT_DIR"
# conda in a batch job: ~/.bashrc often stops early when the shell is not interactive, so load conda directly
if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
else
    source ~/.bashrc
fi
set -eo pipefail                   # stop at the first command that fails
export PYTHONUNBUFFERED=1          # write the log as it happens

echo "Job $SLURM_JOB_ID on $(hostname), step $STEP, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}, selection: ${*:-(config.py)}"

rfdetr_env() {
    conda activate rfdetr
    python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"
}

do_build()  { rfdetr_env; python run.py build "$@"; }
do_train()  { rfdetr_env
              python run.py train --smoke "$@"       # 2 epochs on 32 samples: GPU, weights, our transforms, validation
              python run.py train "$@"; }            # the real run (no --gpu: SLURM has already chosen the GPU)
do_resume() { rfdetr_env; python run.py train --resume "$@"; }
do_infer()  { rfdetr_env; python run.py infer "$@"; }
do_baseline() {
    conda activate cellpose
    python -m cellpose --version
    python run.py baseline "$@"
    rfdetr_env
    if ! python run.py infer "$@"; then
        echo "Part 3 did not run (has the RF-DETR run been trained?). The baseline labels are saved; part 3 adds them later."
    fi
}

case "$STEP" in
    build)    do_build "$@" ;;
    train)    do_train "$@"; do_infer "$@" ;;
    resume)   do_resume "$@"; do_infer "$@" ;;
    infer)    do_infer "$@" ;;
    baseline) do_baseline "$@" ;;
    all)      do_build "$@"
              do_train "$@"
              do_infer "$@"
              if conda env list | grep -E '^cellpose[[:space:]]' >/dev/null; then
                  do_baseline "$@"
              else
                  echo "No 'cellpose' conda env: baseline skipped (bash setup_cellpose_env.sh, then: sbatch run.sbatch baseline)."
              fi ;;
esac
echo "Step $STEP done."
