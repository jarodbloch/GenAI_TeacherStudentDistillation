#!/bin/bash
# Generic 1-GPU job. Don't sbatch this directly; use slurm/submit.sh (adds account/partition).
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48g
#SBATCH --output=logs/slurm/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
[[ -n "${PY_MODULE:-}" ]] && module load "$PY_MODULE"
source "$VENV/bin/activate"

# wandb is opt-in: active only if WANDB_PROJECT is set AND wandb is installed
if [[ -n "${WANDB_PROJECT:-}" ]]; then
  if python -c "import wandb" 2>/dev/null; then
    mkdir -p "$WANDB_DIR"
    if [[ -z "${WANDB_ENTITY:-}" ]]; then unset WANDB_ENTITY; fi   # empty -> wandb default
    export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-seed_runs}"
    echo "[job] wandb on: ${WANDB_ENTITY:-<default>}/$WANDB_PROJECT"
  else
    echo "[job] WANDB_PROJECT set but wandb not installed in venv; logging disabled"
    unset WANDB_PROJECT
  fi
fi

echo "[job] $(date -Is) host=$(hostname) job=$SLURM_JOB_ID cmd: python -m $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -m "$@"
echo "[job] $(date -Is) done"
