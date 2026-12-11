#!/bin/bash
# Print a task file for slurm/worker_loop.sh.
#   slurm/tasks.sh train <seed> "<students>" "<conds>"  > tasks/train_....txt
#   slurm/tasks.sh eval  <seed> "<students>" "<conds>"  > tasks/eval_....txt
#   slurm/tasks.sh smoke <seed> "<students>" "<conds>"  > tasks/smoke.txt   (use seed 99: 5 steps,
#     20 problems/set; writes ckpts/<s>_<c>_seed99, results/<s>_<c>_seed99_smoke; delete after)
# e.g. slurm/tasks.sh train 0 "1.5b" "long short small mix_long mix_large" > tasks/train_1.5b_seed0.txt
# Eval tasks wait for their run's ckpts/<run>/TRAINING_DONE, so an eval loop can start before
# training ends (even when another person trains). Two eval tasks per run: GSM-Symbolic / the rest.
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh
KIND=${1:?train|eval|smoke}; SEED=${2:?seed}; STUDENTS=${3:?students}; CONDS=${4:?conditions}
SYM="gsm_symbolic_main gsm_symbolic_p1 gsm_symbolic_p2"
REST="math500 gsm8k_test amc23 aime22_24 olympiadbench aime25 aime26"
[[ $KIND == smoke && $SEED != 99 ]] && { echo "smoke must use seed 99 (it marks the run done)" >&2; exit 1; }
echo "# $KIND seed $SEED: students [$STUDENTS] conds [$CONDS]  (NAME|PREREQ under \$DISTILL_OUT|module args)"
for s in $STUDENTS; do
  for c in $CONDS; do
    run="${s}_${c}_seed${SEED}"
    case "$KIND" in
      train) echo "train_$run|-|src.train_sft --condition $c --student $s --seed $SEED" ;;
      eval)
        echo "evalrest_$run|ckpts/$run/TRAINING_DONE|src.evaluate --model $DISTILL_OUT/ckpts/$run --name $run --sets $REST"
        echo "evalsym_$run|ckpts/$run/TRAINING_DONE|src.evaluate --model $DISTILL_OUT/ckpts/$run --name $run --sets $SYM" ;;
      smoke)
        echo "smoketrain_$run|-|src.train_sft --condition $c --student $s --seed $SEED --max-steps 5"
        echo "smokeeval_$run|ckpts/$run/TRAINING_DONE|src.evaluate --model $DISTILL_OUT/ckpts/$run --name ${run}_smoke --limit 20 --sets math500 gsm8k_test gsm_symbolic_p2" ;;
      *) echo "unknown kind $KIND" >&2; exit 1 ;;
    esac
  done
done
