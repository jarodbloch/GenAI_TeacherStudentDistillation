# Copy to slurm/env.sh (gitignored) and fill in YOUR values. Every slurm script sources it.
#   cp slurm/env.example.sh slurm/env.sh

# --- allocation (run `accounts`; your code is under "Project") ---
export ACCOUNT=TODO-delta-gpu          # Delta e.g. abcd-delta-gpu | Delta AI e.g. abcd-dtai-gh
export PARTITION=gpuA100x4             # Delta: gpuA100x4 | gpuA40x4 | gpuH200x8 ; Delta AI: ghx4
export CONSTRAINT=""                   # Delta AI only, if outputs live on /projects: "projects"

# --- python env: module loaded BEFORE the venv in every job (login shell and compute node) ---
# Delta AI: python/vllm/0.33.0 (prebuilt aarch64 vLLM+torch; the venv layers our extra packages on top)
# Delta:    leave empty and use `module load gcc python` yourself
export PY_MODULE=""                    # Delta AI: python/vllm/0.33.0

# --- experiment: which config every job uses (src.utils reads $DISTILL_CONFIG) ---
# configs/baseline.yaml = midway (MATH, 8k); configs/full.yaml = full baseline (MATH+GSM8K, 16k, Mix)
export DISTILL_CONFIG=configs/full.yaml

# --- storage: NOT $HOME (100 GB). Delta: /work/hdd/<acct>/$USER ; Delta AI: /projects/<acct>/$USER
export WORKDIR=/work/hdd/TODO/$USER
export VENV=$WORKDIR/venv
export HF_HOME=$WORKDIR/hf_cache
export DISTILL_OUT=$WORKDIR/distill_out_full   # traces, sft data, ckpts, eval samples (one dir per experiment)

# --- wandb (optional): leave WANDB_PROJECT empty to disable ---
# One-time on the login node: `pip install wandb && wandb login`
export WANDB_PROJECT=""                # e.g. genai-distill
export WANDB_ENTITY=""                 # shared team, so all 3 seeds land in one project
export WANDB_DIR=$WORKDIR/wandb        # keep run files off the 100 GB home
# export WANDB_MODE=offline            # only if compute nodes have no internet; `wandb sync` later

# --- misc ---
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
