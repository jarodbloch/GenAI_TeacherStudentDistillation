#!/bin/bash
# Submit a RESUMABLE step (src.generate, src.evaluate, src.train_sft) as a chain of N short jobs
# that run one after another, so each fits a short-job partition (ghx4-interactive: 2 h max,
# much higher priority than ghx4). Each chunk continues where the previous one stopped; chunks
# that find nothing left to do exit within a minute or two.
#   slurm/chain.sh <N> [--after JOBID] <module> [args...]      prints the LAST chunk's job id
# --after JOBID: the first chunk waits for JOBID to SUCCEED (afterok); later chunks start when
# the previous chunk ends, however it ended (afterany: it is expected to hit its time limit).
# Per-chunk partition/time: $CHUNK_PARTITION (default ghx4-interactive), $CHUNK_TIME (02:00:00).
set -euo pipefail
cd "$(dirname "$0")/.."
N=${1:?usage: $0 <N> [--after JOBID] <module> [args...]}; shift
FIRST=()
if [[ "${1:-}" == --after ]]; then FIRST=(--after "$2"); shift 2; fi
[[ $# -ge 1 ]] || { echo "usage: $0 <N> [--after JOBID] <module> [args...]"; exit 1; }
P=${CHUNK_PARTITION:-ghx4-interactive}; T=${CHUNK_TIME:-02:00:00}
prev=""
for ((c = 1; c <= N; c++)); do
  if [[ -z "$prev" ]]; then dep=(${FIRST[@]+"${FIRST[@]}"}); else dep=(--after-any "$prev"); fi
  prev=$(slurm/submit.sh --partition "$P" --time "$T" ${dep[@]+"${dep[@]}"} "$@")
done
echo "$prev"
