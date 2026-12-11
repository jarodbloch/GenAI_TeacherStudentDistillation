# Teacher–Student Distillation for Math Reasoning

Do small language models learn better from a **stronger teacher** or a **longer chain of thought**?
Li et al. (2025) found a *learnability gap*: small students fine-tuned on long reasoning traces or
on traces from much larger teachers can do *worse* than students trained on short traces from
smaller teachers. This project replicates that study at small scale with open Qwen models. It also
tests whether **on-policy distillation** (GKD) closes the gap compared with ordinary supervised
fine-tuning (SFT) on teacher traces.

Course project for 10-423/623 Generative AI, Carnegie Mellon University, Fall 2026.

> **Status:** completed course project, not maintained. The code and results are provided as-is
> for reference; issues and pull requests are not monitored.

## Key findings

All numbers are accuracy (%), mean ± std over 3 seeds (zero-shot rows are single greedy runs).
The training set has 2,000 problems (MATH + GSM8K), the same problems for every condition.
The headline evaluations use greedy decoding with a 16k-token cap.

- **The Long-CoT gap replicates strongly.** Students trained on the thinking teacher's long
  traces lose 21–36 points against short traces from the same teacher. Most of their answers
  (80–88% on MATH-500) hit the 16k cap. In a single 0.5B Long-CoT rerun, MATH-500 accuracy
  was 7.6% with a 30k cap versus 5.0% at 16k. Most of the gap to Short CoT remained.
- **The Large-teacher gap is small:** at most about 3 points for Qwen3-8B vs Qwen3-1.7B.
- **Mixing recovers most of the loss.** Mix-Long is within 3 points of Short-only, and Mix-Large
  within 2.5 points of Small-only.
- **On-policy distillation (GKD) gives no large gain over SFT** at the same teacher and number
  of updates. An exploratory GKD pilot with the thinking teacher answered 6 of 100
  MATH-500 problems correctly, with 70% of responses truncated.
  [Pilot evaluation record](results/0.5b_gkd-l1-b0.5-pilot_long_seed0/math500_limit100.json).

| Student | Method | Teacher data | MATH-500 | GSM8K |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | zero-shot | — | 32.4 | 47.8 |
| | SFT | Long CoT (Qwen3-8B, thinking) | 6.3 ± 1.2 | 17.6 ± 1.3 |
| | SFT | Short CoT = Large (Qwen3-8B) | 27.1 ± 1.1 | 44.8 ± 0.3 |
| | SFT | Small (Qwen3-1.7B) | 27.7 ± 0.6 | 45.2 ± 0.3 |
| | SFT | Mix-Long (long : short = 1 : 4) | 26.9 ± 1.3 | 42.5 ± 0.9 |
| | SFT | Mix-Large (short : small = 1 : 4) | 28.1 ± 1.2 | 45.5 ± 0.8 |
| | GKD | Short CoT = Large | 27.6 ± 0.7 | 47.3 ± 1.4 |
| | GKD | Small | 27.9 ± 0.5 | 47.6 ± 1.6 |
| Qwen2.5-1.5B-Instruct | zero-shot | — | 48.6 | 69.1 |
| | SFT | Long CoT | 15.7 ± 1.0 | 33.3 ± 2.2 |
| | SFT | Short CoT = Large | 48.0 ± 1.2 | 69.5 ± 0.8 |
| | SFT | Small | 51.1 ± 2.8 | 71.0 ± 0.3 |
| | SFT | Mix-Long | 50.8 ± 0.3 | 68.1 ± 0.5 |
| | SFT | Mix-Large | 48.7 ± 0.8 | 71.5 ± 0.4 |
| | GKD | Small | 50.7 ± 1.9 | 70.0 ± 0.6 |

For the 1.5B student, GKD was run with the Small teacher only. The 0.5B GKD and SFT runs were
evaluated on different GPUs, which alone shifts scores by 0.5–2 points, so differences of a point
or two shouldn't be over-read. Li et al.'s released checkpoints, evaluated with our harness,
reproduce the same Long < Short ordering.

Full tables (reference checkpoints, more evaluation sets, answer lengths, failure modes,
GSM-Symbolic) are in [results/report_tables.md](results/report_tables.md). See also the
[accuracy-vs-length plot](results/acc_vs_tokens.png) and the [poster figures](results/poster/).

## Setup

| | |
|---|---|
| Students | `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct` |
| Teachers | **Long**: `Qwen/Qwen3-8B` with thinking (k = 2 samples). **Short = Large**: `Qwen/Qwen3-8B` without thinking (k = 4). **Small**: `Qwen/Qwen3-1.7B` without thinking (k = 4). Sampling follows the Qwen3 model card. |
| Training problems | MATH train + GSM8K train, restricted to a deterministic subset of 2,000 problems where every teacher has a correct, complete trace. |
| Trace filtering | Correct by our grader, not truncated, and ≤ 16,384 tokens (longer traces are dropped, not cut). One trace per problem. |
| SFT | Full fine-tuning, lr 1e-5, 2 epochs, cosine schedule, bf16, effective batch 16 (250 updates), loss on the completion only. Hyperparameters follow Li et al.'s released configs. |
| GKD | On-policy generalized knowledge distillation (Agarwal et al., 2024) with TRL's `GKDTrainer`: λ = 1 (fully on-policy), β = 0.5 (Jensen–Shannon), student rollouts of up to 1,024 tokens at T = 1, lr 1e-5, 250 updates (same as SFT), starting from the base student. |
| Evaluation | Greedy decoding on MATH-500 and GSM8K with a 16k-token cap for the headline comparisons. Zero-shot models and the 0.5B reference checkpoints are also evaluated on GSM-Symbolic (main/P1/P2), AMC23, AIME 2022–24, OlympiadBench, AIME 2025 and AIME 2026. |
| Grading | The last `\boxed{}` answer, checked with exact match and then `math_verify`. A truncated output counts as no answer. GSM8K headline = last number in the output (as in lm-eval's flexible extract); boxed-only accuracy is reported alongside. |

**Deviations from Li et al.:**
- Qwen3-8B and Qwen3-1.7B teachers instead of QwQ-32B and Qwen2.5-32B/72B/3B.
- MATH + GSM8K training data, using a 2,000-problem subset.
- Overlong traces are dropped instead of truncated.
- A rule-based grader instead of an LLM judge.
- Effective batch 16.

An earlier MATH-only, 8k-cap version of the experiment is in
[results_midway_8k/](results_midway_8k/). Runs that used that configuration on AWS are in
[results_aws_8k/](results_aws_8k/).

## Repository layout

```
src/
  data/            download, clean and unify the datasets (python -m src.data.raw / src.data.process)
  eval/grader.py   the single grader used for teacher filtering and evaluation
  generate.py      teacher trace generation with vLLM (resumable, shardable)
  filter_traces.py build the SFT data for every condition, including the Mix datasets
  subset_sft.py    the same N problems from every condition (the 2,000-problem experiments)
  train_sft.py     full-parameter SFT (resumable)
  train_gkd.py     trainer used for the pre-Long GKD experiments
  evaluate.py      generation + grading on the evaluation sets, with run metadata
  results.py       aggregate results/ into report tables and plots
  poster_figs.py   poster figures
configs/           full.yaml (main experiment), local.yaml (same, for a single 16 GB GPU), baseline.yaml (midway)
slurm/             Slurm scripts for NCSA Delta / Delta AI (job chains, per-seed runs)
local/             run_subset.sh: the 2,000-problem SFT experiment on one local GPU
results/           per-run metrics (results/<run>/<set>.json), training summaries (results/train/), tables, figures
logs/              compute logs (GPU hours per job)
tests/             pytest suite (grader, data, filtering, GKD alignment, resumable training)
docs/AI_LOG.md     disclosure of AI assistance
```

## Reproducing

Requires Python ≥ 3.12 and an NVIDIA GPU:
- Teacher generation: enough memory for vLLM with an 8B model.
- 0.5B SFT: 16 GB with `configs/local.yaml`.
- 1.5B SFT and GKD: ≥ 40 GB.

```bash
pip install -r requirements.txt -r requirements-gpu.txt
python -m src.data.raw && python -m src.data.process   # download + clean -> data/processed/
pytest -q

export DISTILL_CONFIG=configs/full.yaml    # or configs/local.yaml on a 16 GB GPU
export DISTILL_OUT=/big/disk/distill_out   # traces, SFT data and checkpoints (default: outputs/)

# 1. Teacher traces (resumable; --shard i --num-shards n to split across jobs)
python -m src.generate --condition long
python -m src.generate --condition short
python -m src.generate --condition small

# 2. SFT data for every condition, then the shared 2,000-problem subset
python -m src.filter_traces                # writes results/sft_data_stats.json (sha256 per condition)
python -m src.subset_sft --n 2000          # -> $DISTILL_OUT/sft_sub2000/<condition>.jsonl

# 3a. SFT (condition: long | short | small | mix_long | mix_large)
python -m src.train_sft --condition short --student 0.5b --seed 0 --tag sub2000-repro \
    --data "$DISTILL_OUT/sft_sub2000/short.jsonl"

# 3b. On-policy GKD with the experiment trainer (condition: short | small)
python -m src.train_gkd --condition short --student 0.5b --seed 0 --lmbda 1 --beta 0.5 \
    --data "$DISTILL_OUT/sft_sub2000/short.jsonl" --limit 2000 --tag sub2000-repro --epochs 2

# 4. Evaluate both checkpoints, then aggregate
python -m src.evaluate --model "$DISTILL_OUT/ckpts/0.5b_sub2000-repro_short_seed0" \
    --name 0.5b_sub2000-repro_short_seed0 --sets math500 gsm8k_test
python -m src.evaluate --model "$DISTILL_OUT/ckpts/0.5b_gkd-l1-b0.5-sub2000-repro_short_seed0" \
    --name 0.5b_gkd-l1-b0.5-sub2000-repro_short_seed0 --sets math500 gsm8k_test
python -m src.results                      # results/report_tables.md, results/acc_vs_tokens.png
```

The `sub2000-repro` tag keeps these checkpoints and per-run summaries separate from the
published runs. `src.results` rebuilds the report and plot from the result files in the checkout.

`local/run_subset.sh` runs SFT and evaluation for every condition on one GPU.
`slurm/run_my_seed.sh` is the cluster version used for our runs. Some runs used single-GPU AWS
instances; those launch scripts are not included.

Run names follow `<student>_[<method>_]<data>_seed<k>`. `src.results` groups runs by that name
and averages seeds. Evaluation summaries include grading and generation-session metadata
(`graded_with`, `generation_sessions`). Some sessions lack a Git SHA, and the GKD training
summaries omit it. Where present, the recorded hashes refer to the private development
repository. For publication, host names, user names and absolute paths in result files and compute logs
were anonymized (`laptop`, `delta-node`, `aws-instance`, `anon`, `$DISTILL_ROOT/`), and the
per-user compute logs were renamed by platform (`logs/compute_{laptop,delta_N,aws_N}.csv`).

## Models and data

We release code and evaluation results only. No benchmark problems, teacher traces or model
weights are redistributed. `python -m src.data.raw` downloads the datasets at the revisions
pinned in [data/raw/manifest.json](data/raw/manifest.json).

| Resource | Use | License (per its Hugging Face card) |
|---|---|---|
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | Students | Apache-2.0 |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | Teachers | Apache-2.0 |
| [UWNSL Qwen2.5 Long/Short CoT checkpoints](https://huggingface.co/UWNSL) | Harness check | See model cards ("other") |
| [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math) (Hendrycks et al., 2021) | Training | MIT |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (Cobbe et al., 2021) | Training, evaluation | MIT |
| [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | Evaluation | Not stated (subset of MATH) |
| [GSM-Symbolic](https://huggingface.co/datasets/apple/GSM-Symbolic) (Mirzadeh et al., 2024) | Evaluation only | CC-BY-NC-ND-4.0 |
| [AMC23](https://huggingface.co/datasets/math-ai/amc23), [AIME 2022–24](https://huggingface.co/datasets/AI-MO/aimo-validation-aime), [AIME 2025](https://huggingface.co/datasets/math-ai/aime25), [AIME 2026](https://huggingface.co/datasets/math-ai/aime26) | Evaluation | Problems © Mathematical Association of America; see each card |
| [OlympiadBench](https://huggingface.co/datasets/Hothan/OlympiadBench) (He et al., 2024) | Evaluation | Apache-2.0 |

## Authors

Jarod Bloch, Mary Zaher and Jerry Cheng. All three of us contributed to the design,
implementation, experiments and analysis.

### Use of AI assistance

We used Claude (Anthropic) as a coding assistant.

- **Our work:** reading and ideating over the literature, the SFT and GKD implementations,
  debugging code and memory errors, planning compute, and interpreting and writing up the
  results.
- **AI-assisted:** conceptual explanations, boilerplate and pipeline scripts, vLLM
  batch-inference scripts, resumable training, AWS run scripts, and plotting scripts.
- **Verification:** reviewing diffs in pair programming, deterministic unit tests, and reading
  traces by hand.

[docs/AI_LOG.md](docs/AI_LOG.md) lists each file and task, what the AI did, what we did, and how
it was verified.

## Acknowledgments

- Compute was provided by NCSA Delta / Delta AI and AWS.
- The study design, hyperparameters and Mix Distillation follow Li et al. (2025), and an earlier
  version of our grader used their MATH normalization code (see
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
- Built on [vLLM](https://github.com/vllm-project/vllm),
  [Transformers](https://github.com/huggingface/transformers),
  [TRL](https://github.com/huggingface/trl) and
  [math-verify](https://github.com/huggingface/Math-Verify).

## References

- Y. Li et al. *Small Models Struggle to Learn from Strong Reasoners.* 2025. arXiv:2502.12143.
- R. Agarwal et al. *On-Policy Distillation of Language Models: Learning from Self-Generated
  Mistakes.* ICLR 2024. arXiv:2306.13649.
- D. Hendrycks et al. *Measuring Mathematical Problem Solving With the MATH Dataset.* NeurIPS 2021.
- K. Cobbe et al. *Training Verifiers to Solve Math Word Problems.* 2021. arXiv:2110.14168.
- I. Mirzadeh et al. *GSM-Symbolic: Understanding the Limitations of Mathematical Reasoning in
  Large Language Models.* 2024. arXiv:2410.05229.
- C. He et al. *OlympiadBench: A Challenging Benchmark for Promoting AGI with Olympiad-Level
  Bilingual Multimodal Scientific Problems.* ACL 2024. arXiv:2402.14008.

## Citation

To cite this repository, use GitHub's "Cite this repository" button, which reads
[CITATION.cff](CITATION.cff). Please also cite Li et al. (2025), whose study this replicates.

## License

The code is released under the [MIT License](LICENSE). Third-party code notices are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Datasets and models keep their own licenses
(see above).
