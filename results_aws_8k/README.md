# AWS runs with the midway config (kept for the record)

Jerry's AWS runs from 2026-12-03 (the first AWS 8k-config commit): 0.5B Long and Short, seed 0. They used
configs/baseline.yaml (MATH-only, 8k cap, 5,517 problems) because DISTILL_CONFIG was not set,
with training on an L40S and evals on an L4. They are NOT part of the full baseline (16k,
MATH+GSM8K, Mix), whose results live in results/. Moved here so they don't overwrite or mix
with the full-baseline runs of the same name.
