#!/bin/bash
# Share teacher traces between teammates (different allocations) via a PRIVATE HF dataset repo.
# One-time: create an HF org for the team (or use one person's account and add the others),
#           then everyone runs `hf auth login` with a WRITE token.
#   export HF_SHARE_REPO=<org>/distill-traces      (put it in slurm/env.sh)
#   slurm/share.sh push     # upload your $DISTILL_OUT/traces/** (only your shard files change)
#   slurm/share.sh pull     # download everyone's traces into $DISTILL_OUT/traces
#   slurm/share.sh push-eval / pull-eval   # same for per-sample eval outputs ($DISTILL_OUT/eval),
#                           # so anyone can re-grade every run with `src.evaluate --regrade`
# Then everyone runs `python -m src.filter_traces` and compares the sha256s it prints.
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh
source "$VENV/bin/activate"
: "${HF_SHARE_REPO:?set HF_SHARE_REPO in slurm/env.sh}"
case "${1:-}" in
  push) hf upload "$HF_SHARE_REPO" "$DISTILL_OUT/traces" traces \
          --repo-type dataset --private --exclude "*_smoke*" ;;
  pull) hf download "$HF_SHARE_REPO" --repo-type dataset \
          --local-dir "$DISTILL_OUT" --include "traces/*" ;;
  push-eval) hf upload "$HF_SHARE_REPO" "$DISTILL_OUT/eval" eval \
          --repo-type dataset --private --exclude "*_limit*" ;;
  pull-eval) hf download "$HF_SHARE_REPO" --repo-type dataset \
          --local-dir "$DISTILL_OUT" --include "eval/*" ;;
  *) echo "usage: $0 push|pull|push-eval|pull-eval"; exit 1 ;;
esac
