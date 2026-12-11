#!/bin/bash
# After the SFT data exists in $DISTILL_OUT/sft/: train + eval every condition for ONE seed.
#   slurm/run_my_seed.sh <seed>            e.g. 0, 1, 2
# Conditions = every $DISTILL_OUT/sft/*.jsonl (long, short, small, + mix_long, mix_large when
# the config has `mix`), x both students. Training and eval all resume, so each runs as a chain
# of short jobs (slurm/chain.sh; default ghx4-interactive, 2 h each, high priority). After the
# last training chunk succeeds, two eval chains start in parallel: GSM-Symbolic / the rest.
# Overrides (env vars):
#   STUDENTS="0.5b" CONDS="long short"          subset (e.g. to redo one run)
#   TRAIN_CHUNKS=2 TRAIN_CHUNKS_LONG=3 EVAL_CHUNKS=3   chain lengths (extra chunks exit at once)
#   CHUNK_PARTITION=ghx4 CHUNK_TIME=10:00:00 TRAIN_CHUNKS=1 ...   old style: one long job each
# If a chain runs out of chunks before finishing, submit more with slurm/chain.sh (same command).
set -euo pipefail
cd "$(dirname "$0")/.."
SEED=${1:?usage: $0 <seed>}
source slurm/env.sh
for f in long short small; do
  [[ -s "$DISTILL_OUT/sft/$f.jsonl" ]] || { echo "missing $DISTILL_OUT/sft/$f.jsonl (run src.filter_traces)"; exit 1; }
done
CONDS=${CONDS:-$(cd "$DISTILL_OUT/sft" && ls *.jsonl | sed 's/\.jsonl$//' | tr '\n' ' ')}
STUDENTS=${STUDENTS:-0.5b 1.5b}
TRAIN_CHUNKS=${TRAIN_CHUNKS:-2}; TRAIN_CHUNKS_LONG=${TRAIN_CHUNKS_LONG:-3}; EVAL_CHUNKS=${EVAL_CHUNKS:-3}
SYM="gsm_symbolic_main gsm_symbolic_p1 gsm_symbolic_p2"
# = configs/*.yaml eval.sets minus GSM-Symbolic (kept literal: login-node python may lack yaml)
REST="math500 gsm8k_test amc23 aime22_24 olympiadbench aime25 aime26"
echo "chunks on ${CHUNK_PARTITION:-ghx4-interactive}, ${CHUNK_TIME:-02:00:00} each"
for student in $STUDENTS; do
  for cond in $CONDS; do
    n=$([[ $cond == long ]] && echo "$TRAIN_CHUNKS_LONG" || echo "$TRAIN_CHUNKS")
    run="${student}_${cond}_seed${SEED}"
    tid=$(slurm/chain.sh "$n" src.train_sft --condition "$cond" --student "$student" --seed "$SEED")
    e1=$(slurm/chain.sh "$EVAL_CHUNKS" --after "$tid" src.evaluate \
         --model "$DISTILL_OUT/ckpts/$run" --name "$run" --sets $REST)
    e2=$(slurm/chain.sh "$EVAL_CHUNKS" --after "$tid" src.evaluate \
         --model "$DISTILL_OUT/ckpts/$run" --name "$run" --sets $SYM)
    echo "$run: train(last chunk)=$tid eval(last chunks)=$e1,$e2"
  done
done
