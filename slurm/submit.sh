#!/bin/bash
# Submit one pipeline step as a Slurm job.
#   slurm/submit.sh [--time HH:MM:SS] [--partition P] [--after JOBID | --after-any JOBID] <module> [args...]
# Examples:
#   slurm/submit.sh --time 04:00:00 src.generate --condition long --shard 0 --num-shards 3
#   slurm/submit.sh --time 03:00:00 src.train_sft --condition long --student 0.5b --seed 0
#   slurm/submit.sh --time 01:00:00 --after 12345 src.evaluate --model ... --name ...
#   slurm/submit.sh --partition ghx4-interactive --time 02:00:00 --after-any 12345 src.train_sft ...
# --after:     start only if JOBID succeeded (afterok).
# --after-any: start once JOBID ended, however it ended (afterany): chains resumable chunks,
#              where the previous chunk is expected to hit its time limit.
# --partition defaults to $PARTITION from slurm/env.sh.
# Prints the job id (so it can be chained).
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh
TIME=02:00:00; DEP=""; PART="$PARTITION"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --time) TIME="$2"; shift 2 ;;
    --partition) PART="$2"; shift 2 ;;
    --after) DEP="afterok:$2"; shift 2 ;;
    --after-any) DEP="afterany:$2"; shift 2 ;;
    *) break ;;
  esac
done
[[ $# -ge 1 ]] || { echo "usage: $0 [--time T] [--partition P] [--after|--after-any JOBID] <module> [args]"; exit 1; }
mkdir -p logs/slurm
NAME=$(echo "$1 ${*:2}" | sed -E 's/src\.//; s/--(condition|student|seed|name|shard) //g; s/--[a-z-]+ [^ ]+//g; s/[^A-Za-z0-9._]+/_/g' | cut -c1-60)
ARGS=(--parsable -A "$ACCOUNT" -p "$PART" --time "$TIME" -J "$NAME")
[[ -n "${CONSTRAINT:-}" ]] && ARGS+=(--constraint "$CONSTRAINT")
[[ -n "$DEP" ]] && ARGS+=(--dependency "$DEP")
sbatch "${ARGS[@]}" slurm/job.sbatch "$@"
