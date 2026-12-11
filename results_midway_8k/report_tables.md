## Accuracy (%; mean ± std over seeds)

| Student \| method \| data | MATH-500 | GSM8K | seeds |
|---|---|---|---|
| 0.5b | sft | Long CoT | 9.4 ± 0.6 | 28.5 ± 0.9 | 2 |
| 0.5b | sft | Short CoT = Large | 29.4 ± 0.8 | 45.2 ± 0.3 | 2 |
| 0.5b | sft | Small teacher | 33.0 ± 0.8 | 47.1 ± 0.7 | 2 |
| 0.5b | zero-shot | 31.8 | 48.1 | 1 |
| 1.5b | sft | Long CoT | 23.9 ± 1.3 | 52.0 ± 0.7 | 2 |
| 1.5b | sft | Short CoT = Large | 52.4 ± 0.3 | 71.9 ± 0.9 | 2 |
| 1.5b | sft | Small teacher | 52.3 ± 0.1 | 72.3 ± 0.9 | 2 |
| 1.5b | zero-shot | 49.4 | 69.4 | 1 |
| ref_0.5b_long | Li et al. ckpt | 22.2 | 40.4 | 1 |
| ref_0.5b_short | Li et al. ckpt | 30.4 | 46.1 | 1 |

## Learnability gap (percentage points; negative = gap replicated)

- 0.5b sft MATH-500: ΔLong = -20.0
- 0.5b sft MATH-500: ΔLarge = -3.6
- 0.5b sft GSM8K: ΔLong = -16.7
- 0.5b sft GSM8K: ΔLarge = -1.9
- 1.5b sft MATH-500: ΔLong = -28.5
- 1.5b sft MATH-500: ΔLarge = +0.1
- 1.5b sft GSM8K: ΔLong = -19.9
- 1.5b sft GSM8K: ΔLarge = -0.4

## Length and failure modes (rates as % of all problems)

**MATH-500**

| Student \| method \| data | acc | median tok | mean tok | mean tok (correct) | trunc | no box | mismatch |
|---|---|---|---|---|---|---|---|
| 0.5b | sft | Long CoT | 9.4 ± 0.6 | - | 6,977 | - | 81.0 ± 0.3 | - | - |
| 0.5b | sft | Short CoT = Large | 29.4 ± 0.8 | - | 1,681 | - | 14.9 ± 1.3 | - | - |
| 0.5b | sft | Small teacher | 33.0 ± 0.8 | - | 1,697 | - | 14.9 ± 4.1 | - | - |
| 0.5b | zero-shot | 31.8 | - | 1,277 | - | 9.2 | - | - |
| 1.5b | sft | Long CoT | 23.9 ± 1.3 | - | 6,520 | - | 72.1 ± 0.4 | - | - |
| 1.5b | sft | Short CoT = Large | 52.4 ± 0.3 | - | 1,567 | - | 12.7 ± 1.0 | - | - |
| 1.5b | sft | Small teacher | 52.3 ± 0.1 | - | 1,372 | - | 9.7 ± 0.1 | - | - |
| 1.5b | zero-shot | 49.4 | - | 895 | - | 4.8 | - | - |
| ref_0.5b_long | Li et al. ckpt | 22.2 | - | 3,981 | - | 40.4 | - | - |
| ref_0.5b_short | Li et al. ckpt | 30.4 | - | 995 | - | 6.2 | - | - |

**GSM8K**

| Student \| method \| data | acc | median tok | mean tok | mean tok (correct) | trunc | no box | mismatch |
|---|---|---|---|---|---|---|---|
| 0.5b | sft | Long CoT | 28.5 ± 0.9 | - | 4,835 | - | 52.1 ± 2.3 | - | - |
| 0.5b | sft | Short CoT = Large | 45.2 ± 0.3 | - | 433 | - | 2.2 ± 0.8 | - | - |
| 0.5b | sft | Small teacher | 47.1 ± 0.7 | - | 446 | - | 2.9 ± 0.5 | - | - |
| 0.5b | zero-shot | 48.1 | - | 460 | - | 2.1 | - | - |
| 1.5b | sft | Long CoT | 52.0 ± 0.7 | - | 4,613 | - | 48.7 ± 0.6 | - | - |
| 1.5b | sft | Short CoT = Large | 71.9 ± 0.9 | - | 322 | - | 0.9 ± 0.1 | - | - |
| 1.5b | sft | Small teacher | 72.3 ± 0.9 | - | 280 | - | 0.8 ± 0.2 | - | - |
| 1.5b | zero-shot | 69.4 | - | 340 | - | 0.6 | - | - |
| ref_0.5b_long | Li et al. ckpt | 40.4 | - | 2,487 | - | 24.0 | - | - |
| ref_0.5b_short | Li et al. ckpt | 46.1 | - | 348 | - | 1.1 | - | - |

## WARNINGS (fix before reporting)

- 0.5b_long_seed0/gsm8k_test: grader None != current 1.2 (run `python -m src.evaluate --name 0.5b_long_seed0 --regrade`)
- 0.5b_long_seed1/gsm8k_test: grader None != current 1.2 (run `python -m src.evaluate --name 0.5b_long_seed1 --regrade`)
- 0.5b_long_seed0/math500: grader None != current 1.2 (run `python -m src.evaluate --name 0.5b_long_seed0 --regrade`)
- 0.5b_long_seed1/math500: grader None != current 1.2 (run `python -m src.evaluate --name 0.5b_long_seed1 --regrade`)
- 0.5b_short_seed0/gsm8k_test: grader None != current 1.2 (run `python -m src.evaluate --name 0.5b_short_seed0 --regrade`)
- 0.5b_short_seed1/gsm8k_test: grader None != current 1.2 (run `python -m src.evaluate --name 0.5b_short_seed1 --regrade`)
- 0.5b_short_seed0/math500: grader None != current 1.2 (run `python -m src.evaluate --name 0.5b_short_seed0 --regrade`)
- 0.5b_short_seed1/math500: grader None != current 1.2 (run `python -m src.evaluate --name 0.5b_short_seed1 --regrade`)
- 0.5b_small_seed0/gsm8k_test: grader None != current 1.2 (run `python -m src.evaluate --name 0.5b_small_seed0 --regrade`)
- 0.5b_small_seed1/gsm8k_test: grader None != current 1.2 (run `python -m src.evaluate --name 0.5b_small_seed1 --regrade`)
- 0.5b_small_seed0/math500: grader None != current 1.2 (run `python -m src.evaluate --name 0.5b_small_seed0 --regrade`)
- 0.5b_small_seed1/math500: grader None != current 1.2 (run `python -m src.evaluate --name 0.5b_small_seed1 --regrade`)
- 0.5b_zeroshot/gsm8k_test: grader None != current 1.2 (run `python -m src.evaluate --name 0.5b_zeroshot --regrade`)
- 0.5b_zeroshot/math500: grader None != current 1.2 (run `python -m src.evaluate --name 0.5b_zeroshot --regrade`)
- 1.5b_long_seed0/gsm8k_test: grader None != current 1.2 (run `python -m src.evaluate --name 1.5b_long_seed0 --regrade`)
- 1.5b_long_seed1/gsm8k_test: grader None != current 1.2 (run `python -m src.evaluate --name 1.5b_long_seed1 --regrade`)
- 1.5b_long_seed0/math500: grader None != current 1.2 (run `python -m src.evaluate --name 1.5b_long_seed0 --regrade`)
- 1.5b_long_seed1/math500: grader None != current 1.2 (run `python -m src.evaluate --name 1.5b_long_seed1 --regrade`)
- 1.5b_short_seed0/gsm8k_test: grader None != current 1.2 (run `python -m src.evaluate --name 1.5b_short_seed0 --regrade`)
- 1.5b_short_seed1/gsm8k_test: grader None != current 1.2 (run `python -m src.evaluate --name 1.5b_short_seed1 --regrade`)
- 1.5b_short_seed0/math500: grader None != current 1.2 (run `python -m src.evaluate --name 1.5b_short_seed0 --regrade`)
- 1.5b_short_seed1/math500: grader None != current 1.2 (run `python -m src.evaluate --name 1.5b_short_seed1 --regrade`)
- 1.5b_small_seed0/gsm8k_test: grader None != current 1.2 (run `python -m src.evaluate --name 1.5b_small_seed0 --regrade`)
- 1.5b_small_seed1/gsm8k_test: grader None != current 1.2 (run `python -m src.evaluate --name 1.5b_small_seed1 --regrade`)
- 1.5b_small_seed0/math500: grader None != current 1.2 (run `python -m src.evaluate --name 1.5b_small_seed0 --regrade`)
- 1.5b_small_seed1/math500: grader None != current 1.2 (run `python -m src.evaluate --name 1.5b_small_seed1 --regrade`)
- 1.5b_zeroshot/gsm8k_test: grader None != current 1.2 (run `python -m src.evaluate --name 1.5b_zeroshot --regrade`)
- 1.5b_zeroshot/math500: grader None != current 1.2 (run `python -m src.evaluate --name 1.5b_zeroshot --regrade`)
- ref_0.5b_long/gsm8k_test: grader None != current 1.2 (run `python -m src.evaluate --name ref_0.5b_long --regrade`)
- ref_0.5b_long/math500: grader None != current 1.2 (run `python -m src.evaluate --name ref_0.5b_long --regrade`)
- ref_0.5b_short/gsm8k_test: grader None != current 1.2 (run `python -m src.evaluate --name ref_0.5b_short --regrade`)
- ref_0.5b_short/math500: grader None != current 1.2 (run `python -m src.evaluate --name ref_0.5b_short --regrade`)

