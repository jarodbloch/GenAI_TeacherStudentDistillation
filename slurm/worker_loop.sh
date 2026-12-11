#!/bin/bash
# Keep ONE worker job running for a task file until every task in it is done: submits a job,
# waits for it to end (sbatch --wait), submits the next. Fits a 1-job-per-user partition such as
# ghx4-interactive. Run it on the LOGIN node inside tmux, one loop per person:
#   tmux new -s work
#   slurm/worker_loop.sh tasks/train_1.5b_seed0.txt 1          # task file, tasks per GPU (K)
# Env: WORKER_PARTITION (default ghx4-interactive), WORKER_TIME (default 02:00:00).
# Stops when all tasks are done, or when a round makes no progress although tasks were runnable
# (then something crashes: read logs/slurm/worker_<job>_<task>.out). Waits (and polls) while the
# remaining tasks only wait on another person's tasks (e.g. evals waiting for training).
set -uo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh
TASKS=${1:?usage: $0 <task file> [K]}; K=${2:-1}
P=${WORKER_PARTITION:-ghx4-interactive}; T=${WORKER_TIME:-02:00:00}
[[ "${DISTILL_CONFIG:-}" == configs/full.yaml || -n "${ALLOW_CONFIG:-}" ]] || {
  echo "[loop] DISTILL_CONFIG='${DISTILL_CONFIG:-}' (not configs/full.yaml): fix slurm/env.sh"; exit 1; }
[[ -s "$DISTILL_OUT/sft/long.jsonl" ]] || { echo "[loop] no $DISTILL_OUT/sft/long.jsonl"; exit 1; }
DONE="$DISTILL_OUT/worker_done"; mkdir -p "$DONE" logs/slurm
echo "[loop] config=$DISTILL_CONFIG out=$DISTILL_OUT sft=$(readlink -f "$DISTILL_OUT/sft")"

count() {  # prints "<done> <runnable> <total>"
  local d=0 r=0 n=0 name prereq cmd
  while IFS='|' read -r name prereq cmd; do
    [[ -z "${name// }" || "$name" == \#* ]] && continue
    n=$((n + 1))
    if [[ -e "$DONE/$name" ]]; then d=$((d + 1))
    elif [[ "$prereq" == "-" || -e "$DISTILL_OUT/$prereq" ]]; then r=$((r + 1)); fi
  done < "$TASKS"
  echo "$d $r $n"
}

round=0
while :; do
  read -r d r n < <(count)
  echo "[loop] $(date -Is) $TASKS: $d/$n done, $r runnable"
  (( d == n )) && { echo "[loop] all tasks done"; break; }
  if (( r == 0 )); then sleep 300; continue; fi       # waiting on someone else's tasks
  round=$((round + 1)); start=$(date +%s)
  ARGS=(--wait -A "$ACCOUNT" -p "$P" -t "$T" -J "worker_$(basename "$TASKS" .txt)")
  [[ -n "${CONSTRAINT:-}" ]] && ARGS+=(--constraint "$CONSTRAINT")
  echo "[loop] round $round: sbatch ${ARGS[*]} slurm/worker.sbatch $TASKS $K"
  sbatch "${ARGS[@]}" slurm/worker.sbatch "$TASKS" "$K"
  rc=$?
  read -r d2 _ _ < <(count)
  if (( rc != 0 && $(date +%s) - start < 60 )); then   # sbatch itself refused (limit, typo, ...)
    echo "[loop] sbatch failed (rc=$rc); retrying in 120 s"; sleep 120; continue
  fi
  if (( d2 == d && $(date +%s) - start < 900 )); then
    echo "[loop] STOP: round $round ended in <15 min with no task finished; a task is probably crashing."
    echo "[loop] check: ls -t logs/slurm/worker_*.out | head"; exit 1
  fi
  sleep 10
done
