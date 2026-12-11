# Full baseline runbook (final report): MATH + GSM8K, 16k cap, 3 seeds, Mix Distillation

Config: `configs/full.yaml` (selected by `DISTILL_CONFIG` in `slurm/env.sh`). Same pipeline as
the midway runbook below; differences: training data = MATH train + GSM8K train, 16k cap for
teacher generation / SFT length / eval, two Mix datasets (`mix_long` = long:short 1:4,
`mix_large` = short:small 1:4, chosen per problem, same problems and size as every other
condition), 5 datasets x 2 students x 3 seeds = 30 SFT runs. Midway (8k) results are frozen
in `results_midway_8k/`; the full baseline writes `results/`. No HF share repo needed: everyone
on the `bjop` allocation uses ONE shared `$DISTILL_OUT` on /projects.

**F0. Setup** (runner; teammates the same, but with the runner's `DISTILL_OUT`). In `slurm/env.sh`:
```bash
export ACCOUNT=bjop-dtai-gh PARTITION=ghx4 CONSTRAINT=projects PY_MODULE=python/vllm/0.33.0
export WORKDIR=/projects/bjop/$USER
export DISTILL_CONFIG=configs/full.yaml
export DISTILL_OUT=/projects/bjop/<runner>/distill_out_full   # NEW dir; 8k traces are not reused
```
Then step 0 below (venv, `src.data.raw`/`process`, `pytest -q`, model downloads incl. the two
UWNSL checkpoints). Runner only, so teammates' jobs can write into the shared dir:
```bash
mkdir -p $DISTILL_OUT/{traces,sft,ckpts,eval,trainer_tmp} && chmod -R g+rwxs $DISTILL_OUT
```

**F1. Smoke (~15 min):** `slurm/submit.sh --time 00:45:00 src.generate --condition long --limit 8 --tag smoke`
and `slurm/submit.sh --time 00:45:00 src.evaluate --model Qwen/Qwen2.5-0.5B-Instruct --name 0.5b_zeroshot --limit 20`.
Check `</think>` in the long outputs, `max_tokens: 16384` in the `.gen_log.jsonl`, all 10 eval sets.

**F2. Teacher traces (parallel, resumable; long is the critical path, ~2-3 h):**
```bash
for i in 0 1 2 3 4 5; do slurm/submit.sh --time 04:00:00 src.generate --condition long  --shard $i --num-shards 6; done
for i in 0 1;         do slurm/submit.sh --time 04:00:00 src.generate --condition short --shard $i --num-shards 2; done
slurm/submit.sh --time 04:00:00 src.generate --condition small
```

**F3. SFT data (login node):** `python -m src.filter_traces`. Check `results/sft_data_stats.json`:
`intersection_problems`, `by_source` (both math_train and gsm8k_train), `mix.*.counts` (1:4),
`too_long`. Commit it: its sha256s define the data of all 3 seeds.

**F4. Train + eval.** Every step resumes (training checkpoints every 30 min and just before
the job's time limit), so everything runs as chains of 2 h jobs on `ghx4-interactive`, whose
partition priority is 100x that of `ghx4` (`slurm/chain.sh`). Each run = 2-3 training chunks,
then two parallel 3-chunk eval chains (GSM-Symbolic / the rest); spare chunks exit in seconds.
```bash
slurm/run_my_seed.sh 0        # one seed per teammate (fairshare is per user: best fairshare first)
```
A chain that runs out of chunks (last training chunk TIMEOUT -> its evals show
DependencyNeverSatisfied): `scancel` those evals and rerun `STUDENTS=1.5b CONDS=long
slurm/run_my_seed.sh <seed>`; it resumes. Old style (one long job): `CHUNK_PARTITION=ghx4
CHUNK_TIME=10:00:00 TRAIN_CHUNKS=1 TRAIN_CHUNKS_LONG=1 EVAL_CHUNKS=1 slurm/run_my_seed.sh <seed>`.
Zero-shot + Li et al. checkpoints at 16k (3 chunks of 2 h each):
```bash
for pair in "Qwen/Qwen2.5-0.5B-Instruct 0.5b_zeroshot" "Qwen/Qwen2.5-1.5B-Instruct 1.5b_zeroshot" \
            "UWNSL/Qwen2.5-0.5B-Instruct_Long_CoT ref_0.5b_long" "UWNSL/Qwen2.5-0.5B-Instruct_Short_CoT ref_0.5b_short"; do
  set -- $pair; slurm/chain.sh 3 src.evaluate --model $1 --name $2; done
```
Teacher generation can be chained the same way (`slurm/chain.sh 2 src.generate --condition long
--shard 0 --num-shards 12`).

**F5. Report:** everyone commits `results/` + `logs/compute_$USER.csv`; then `python -m src.results`
and fix its WARNINGS. Priority if short on time: seed 0 complete -> 0.5B seeds 1-2 -> 1.5B seeds 1-2.

Estimate: ~107 jobs, ~130 GH200-hours, ~9-11 h wall-clock if the queue runs them concurrently.

---

# Midway baseline runbook: MATH only, 8k cap, 1 seed each

Goal: replicate the learnability gap (Li et al. 2025) with Qwen3 teachers.
3 teacher conditions (Short == Large), 2 students, 3 SFT runs per student per seed:

| Condition | Teacher | Mode | k samples |
|---|---|---|---|
| `long`  | Qwen3-8B  | thinking on  | 2 |
| `short` (= Large) | Qwen3-8B  | thinking off | 4 |
| `small` | Qwen3-1.7B | thinking off | 4 |

ΔLong = acc(long) − acc(short), ΔLarge = acc(short) − acc(small). Negative = gap replicated.

---

## 0. One-time setup (login node, ~20 min; no GPU needed)

```bash
git clone <repo> && cd GenAI_FinalProject
cp slurm/env.example.sh slurm/env.sh      # fill in ACCOUNT, PARTITION, WORKDIR (run `accounts`)
source slurm/env.sh
[[ -n "$PY_MODULE" ]] && module load "$PY_MODULE"   # Delta AI: python/vllm/0.33.0 (prebuilt ARM vLLM)
[[ -z "$PY_MODULE" ]] && module load gcc python     # Delta
python -m venv --system-site-packages $VENV && source $VENV/bin/activate   # layers on top of the module
pip install -r requirements.txt -r requirements-gpu.txt
python -m src.data.raw && python -m src.data.process   # data/processed/*.jsonl
pytest -q                                  # grader/filter tests; processed-data tests now run too
hf auth login                              # HF token (needed for the trace sharing step)
for m in Qwen/Qwen3-8B Qwen/Qwen3-1.7B Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct; do
  hf download $m; done
```
**GPU memory:** 1.5B full fine-tuning needs ~40 GB+ (fp32 Adam + 8k-token logits). Use
A40 (48 GB), A100x8 (80 GB), H200 or GH200. Delta `gpuA100x4` cards are 40 GB, so they're
fine for generation, eval and 0.5B training, but risky for 1.5B training.
**GH200 (Delta AI) is ARM:** if `pip install vllm` fails there, use an x86 partition.

## 1. Smoke test (≈10 min of GPU, do this before anything long)

```bash
slurm/submit.sh --time 00:30:00 src.generate --condition long --limit 8 --tag smoke
slurm/submit.sh --time 00:30:00 src.evaluate --model Qwen/Qwen2.5-0.5B-Instruct --name 0.5b_zeroshot --limit 20
squeue -u $USER ; tail -f logs/slurm/*.out
```
Check: the long smoke file's `text` fields contain `</think>` (no WARNING in the log),
accuracy is non-trivial, and `tok/s` looks sane. Use tok/s to sanity-check the times below.

## 2. Teacher traces, split across the three of us

`--shard i --num-shards 3` gives each person a disjoint third of the problems. Generation
can be re-run at any time: it resumes from where it stopped.

| Person | Jobs |
|---|---|
| Mary  | `long --shard 0 --num-shards 3`, `short` |
| Jarod | `long --shard 1 --num-shards 3`, `small` |
| Jerry | `long --shard 2 --num-shards 3`, harness validation evals (step 5) |

```bash
slurm/submit.sh --time 04:00:00 src.generate --condition long --shard 0 --num-shards 3
slurm/submit.sh --time 02:00:00 src.generate --condition short
```
Rough compute on one GH200 (A100: ×2–2.5): long third ≈ 1 h, short ≈ 30–40 min, small ≈ 20 min.

## 3. Share traces, then build the SFT data (everyone)

```bash
# put HF_SHARE_REPO=<team-org>/distill-traces in slurm/env.sh (private dataset repo)
slurm/share.sh push          # after your generation jobs finish
slurm/share.sh pull          # after everyone has pushed
python -m src.filter_traces  # CPU, a few minutes; prints stats + sha256 per condition
```
**Compare the three sha256s in Slack**: they must match across all of us (selection uses a
fixed seed), otherwise we're training on different data. `results/sft_data_stats.json`
holds teacher accuracy, truncation, drops and lengths for the report.

## 4. Train + eval your seed (Mary 0, Jarod 1, Jerry 2)

```bash
slurm/run_my_seed.sh 0
```
This submits 6 trainings (0.5b/1.5b × long/short/small), each followed by its eval
(greedy, 8k) on every set in `configs/baseline.yaml` `eval.sets`: MATH-500, GSM8K,
GSM-Symbolic (main/P1/P2), AMC23, AIME22-24, OlympiadBench, AIME25, AIME26. Checkpoints go to `$DISTILL_OUT/ckpts/`; metrics go to
`results/<run>/*.json` and `results/train/`. **Commit and push `results/` and `logs/compute_*.csv`**,
then `slurm/share.sh push-eval` so the per-sample outputs are shared too.

## 5. Harness validation + zero-shot (Jerry, any time after step 1)

```bash
slurm/submit.sh --time 01:30:00 src.evaluate --model Qwen/Qwen2.5-0.5B-Instruct --name 0.5b_zeroshot
slurm/submit.sh --time 01:30:00 src.evaluate --model Qwen/Qwen2.5-1.5B-Instruct --name 1.5b_zeroshot
slurm/submit.sh --time 01:30:00 src.evaluate --model UWNSL/Qwen2.5-0.5B-Instruct_Long_CoT  --name ref_0.5b_long
slurm/submit.sh --time 01:30:00 src.evaluate --model UWNSL/Qwen2.5-0.5B-Instruct_Short_CoT --name ref_0.5b_short
```
Zero-shot numbers should be near the Qwen2.5 report. Li et al.'s checkpoints should be near
their paper (ours slightly lower: they re-judge misses with a 32B LLM). This is the
"why our results are correct" evidence for §5.

## 6. Table + plot

```bash
git pull && python -m src.results   # results/report_tables.md, results/acc_vs_tokens.png
```
Seeds from all three of us are averaged (mean ± std) automatically. The report has: accuracy,
ΔLong/ΔLarge per (student, method), length + failure modes (median tokens, truncation,
no-box, mismatch), GSM8K under both grading policies, and GSM-Symbolic vs the *matched*
GSM8K questions. **Fix everything in its WARNINGS section before reporting numbers.**

Naming for later runs (so `src.results` groups them): `<student>_[<method>_]<data>_seed<k>`,
data ∈ long|short|small|mix_long|mix_large, method a tag without underscores
(`0.5b_kd_long_seed0`, `0.5b_gkd-l0.5-b0.9_short_seed0`). Plain SFT has no method tag.

## 7. After any grader change (no GPU)

Grading lives in one place, `src/eval/grader.py` (teacher filtering and evaluation both use
it). Every result records `GRADER_VERSION`; `src.results` warns about stale ones. To re-grade
the evals:
```bash
slurm/share.sh pull-eval                                 # everyone's per-sample outputs
for d in $DISTILL_OUT/eval/*/; do python -m src.evaluate --name $(basename $d) --regrade; done
```
`src.evaluate` never rewrites stored grades on its own: without `--regrade` it refuses to
report a set whose outputs came from another grader version.

**Teacher traces / SFT data are NOT re-graded by default.** `python -m src.filter_traces`
filters on the verdicts stored at generation time, so it always rebuilds the exact data the
existing seeds trained on (check the sha256s), and only *reports* what the current grader
would change (`regrade_check` in `results/sft_data_stats.json`; `flips_usable` > 0 means the
data would change). `--regrade` filters on the new verdicts: that is new training data, so
only for a new experiment, never between seeds of one.

---

## If something breaks
- **Job died / timed out:** resubmit the same command; generation and eval resume.
- **Wrong numbers everywhere:** `pytest -q` first (grader tests), then look at a few
  samples in `$DISTILL_OUT/eval/<run>/<set>.jsonl` (`text`, `pred`, `outcome`, `reason`).
- **Comparability:** each results JSON has `graded_with` (git sha, grader/prompt version,
  library versions, GPU) and `generation_sessions` (one entry per job that generated outputs).
- **OOM in training:** keep `per_device_batch_size: 1`; move 1.5B to a ≥48 GB GPU.
- **Running behind:** 0.5B runs are submitted first. 0.5B with all 3 conditions alone is a valid midway baseline.

## Deviations from Li et al. (put in Methods)
Qwen3-8B/1.7B teachers instead of QwQ-32B / Qwen2.5-32B/72B/3B; MATH train only; k samples
then 1 selected per problem; 8k cap with **overlong traces dropped** (they truncate);
math_verify instead of a 32B LLM judge (our grader: last `\boxed{}`, truncated outputs = no
answer; GSM headline = lm-eval flexible-extract last number, boxed reported alongside); effective batch 16; same hyperparameters for every
condition. Everything else (prompts, stop strings, full FT lr 1e-5, 2 epochs, cosine, bf16,
completion-only loss, greedy eval) matches their released configs.
