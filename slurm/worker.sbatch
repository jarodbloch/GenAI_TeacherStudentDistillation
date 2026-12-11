#!/bin/bash
# One worker job: runs the runnable tasks of a task file, up to K at a time on ONE GPU, until
# they finish or the job's time limit stops them (every task resumes next time).
# Started by slurm/worker_loop.sh; don't sbatch this by hand.
#   task file lines:  NAME|PREREQ|module args      (see slurm/tasks.sh; # comments allowed)
#   PREREQ: a path under $DISTILL_OUT that must exist first (e.g. ckpts/<run>/TRAINING_DONE), or -
# A task that exits 0 gets $DISTILL_OUT/worker_done/NAME and is never run again. A task that fails
# is not retried in the same job (the next job retries it). Task logs: logs/slurm/worker_<job>_<NAME>.out
# Every POLL seconds the worker starts newly runnable tasks (e.g. an eval whose checkpoint just
# appeared) into free slots, but none in the job's last MIN_LEFT minutes (it would only be killed).
# GPU memory use is logged every 5 min to this job's log (grep MEM).
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --output=logs/slurm/%x_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
[[ -n "${PY_MODULE:-}" ]] && module load "$PY_MODULE"
source "$VENV/bin/activate"
TASKS=${1:?task file}; K=${2:-1}
DONE="$DISTILL_OUT/worker_done"; mkdir -p "$DONE" logs/slurm
# vLLM processes share the GPU: give each 1/K of it (training ignores this).
export VLLM_GPU_UTIL=${VLLM_GPU_UTIL:-$(awk -v k="$K" 'BEGIN { printf "%.2f", 0.85 / k }')}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}  # less fragmentation when sharing
STAGGER=${WORKER_STAGGER:-60}    # seconds between launches (vLLM memory profiling must not overlap)
POLL=${WORKER_POLL:-60}
MIN_LEFT=$(( ${WORKER_MIN_LEFT_MIN:-20} * 60 ))
END=$(date -d "$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %e 2>/dev/null)" +%s 2>/dev/null || echo "")
echo "[worker] $(date -Is) job=${SLURM_JOB_ID:-} host=$(hostname) tasks=$TASKS K=$K vllm_util=$VLLM_GPU_UTIL"
echo "[worker] config=${DISTILL_CONFIG:-<unset: configs/baseline.yaml>} out=$DISTILL_OUT ends=${END:+$(date -d @"$END" -Is)}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
( while sleep 300; do echo "[worker] MEM $(date -Is) $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null)"; done ) &
MEMLOG=$!
trap 'pkill -P $MEMLOG 2>/dev/null; kill $MEMLOG 2>/dev/null' EXIT

mapfile -t LINES < <(grep -vE '^[[:space:]]*(#|$)' "$TASKS")
declare -A STARTED=()
PIDS=()
running() { local n=0 p; for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && n=$((n + 1)); done; echo "$n"; }
while :; do
  launched=0
  if [[ -z "$END" ]] || (( END - $(date +%s) > MIN_LEFT )); then
    for line in "${LINES[@]}"; do
      IFS='|' read -r name prereq cmd <<< "$line"
      [[ -e "$DONE/$name" || -n "${STARTED[$name]:-}" ]] && continue
      [[ "$prereq" != "-" && ! -e "$DISTILL_OUT/$prereq" ]] && continue
      (( $(running) >= K )) && break
      echo "[worker] $(date -Is) start $name: python -m $cmd"
      ( python -m $cmd > "logs/slurm/worker_${SLURM_JOB_ID:-local}_${name}.out" 2>&1 \
          && touch "$DONE/$name" && echo "[worker] $(date -Is) done  $name" \
          || echo "[worker] $(date -Is) FAILED or stopped $name (see its log)" ) &
      PIDS+=($!); STARTED[$name]=1; launched=1
      sleep "$STAGGER"
    done
  elif (( $(running) == 0 )); then
    echo "[worker] $(date -Is) under ${WORKER_MIN_LEFT_MIN:-20} min left: not starting new tasks"
  fi
  (( $(running) == 0 && launched == 0 )) && break   # nothing running, nothing new to start
  sleep "$POLL"
done
echo "[worker] $(date -Is) nothing left to run in this job"
