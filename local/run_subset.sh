#!/bin/bash
# Reduced-scale SFT on ONE local GPU (e.g. RTX 5080 Laptop, 16 GB): the same N problems for every
# condition (src.subset_sft), one student, full config otherwise (16k cap, 2 epochs, same hparams),
# eval on MATH-500 + GSM8K test. Train -> eval per condition, in priority order, so partial
# results are usable. Everything resumes: re-run the same command after a crash/stop.
#   local/run_subset.sh [N] [seed]          default N=2000 seed=0
#   CONDS="long short" SETS="math500" local/run_subset.sh 2000
#   STUDENT=1.5b local/run_subset.sh 2000 0          (needs ~30+ GB GPU, e.g. L40S)
# PY: python command (default: the conda env "genai" if present, else python from PATH).
# Outputs: outputs/ (gitignored); metrics in results/<student>_sub<N>_<cond>_seed<k>/ and results/train/.
# Run names carry the tag sub<N>, so src.results reports them as their own method row.
set -euo pipefail
cd "$(dirname "$0")/.."
N=${1:-2000}; SEED=${2:-0}
export DISTILL_CONFIG=${DISTILL_CONFIG:-configs/local.yaml}
unset DISTILL_OUT                      # -> outputs/
if [[ -z "${PY:-}" ]]; then
  if command -v conda >/dev/null && conda env list | grep -q "^genai "; then PY="conda run --no-capture-output -n genai python"
  else PY=python; fi
fi
STUDENT=${STUDENT:-0.5b}
CONDS=${CONDS:-long short small mix_long mix_large}
SETS=${SETS:-math500 gsm8k_test}
TAG="sub$N"
mkdir -p logs/local
[[ -s outputs/sft_sub$N/long.jsonl ]] || $PY -m src.subset_sft --n "$N"
for c in $CONDS; do
  run="${STUDENT}_${TAG}_${c}_seed${SEED}"
  echo "[local] $(date -Is) train $run"
  $PY -m src.train_sft --condition "$c" --student "$STUDENT" --seed "$SEED" --tag "$TAG" \
      --data "outputs/sft_sub$N/$c.jsonl" 2>&1 | grep --line-buffered -vE "it/s\]|s/it\]" >> "logs/local/train_$run.log"
  echo "[local] $(date -Is) eval  $run"
  $PY -m src.evaluate --model "outputs/ckpts/$run" --name "$run" --sets $SETS >> "logs/local/eval_$run.log" 2>&1
  grep -h "^\[evaluate\] $run" "logs/local/eval_$run.log" | tail -5 || true
done
echo "[local] $(date -Is) all done"
