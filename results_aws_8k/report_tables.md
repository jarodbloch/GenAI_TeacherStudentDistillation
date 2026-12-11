## Accuracy (%; mean ± std over seeds)

| Student \| method \| data | MATH-500 | GSM8K | AMC23 | AIME22-24 | OlyBench | AIME25 | AIME26 | seeds |
|---|---|---|---|---|---|---|---|---|
| 0.5b | sft | Long CoT | 10.4 | 26.5 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 1 |
| 0.5b | sft | Short CoT = Large | 31.0 | 45.3 | 7.5 | 0.0 | 5.8 | 0.0 | 0.0 | 1 |
| 0.5b | zero-shot | 32.4 | 47.8 | 10.0 | 0.0 | 7.9 | 0.0 | 0.0 | 1 |
| 0.5b | gkd-l0.5-b0.5 | Long CoT | 2.0 | 8.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1 |
| 0.5b | gkd-l0.5-b0.5 | Short CoT = Large | 30.4 | 43.1 | 10.0 | 0.0 | 4.8 | 0.0 | 0.0 | 1 |
| 1.5b | zero-shot | 48.6 | 69.1 | 27.5 | 3.3 | 20.9 | 0.0 | 3.3 | 1 |
| ref_0.5b_long | Li et al. ckpt | 22.0 | 38.4 | 2.5 | 0.0 | 5.0 | 0.0 | 0.0 | 1 |
| ref_0.5b_short | Li et al. ckpt | 31.4 | 46.3 | 12.5 | 2.2 | 7.3 | 0.0 | 0.0 | 1 |

## Learnability gap (percentage points; negative = gap replicated)

- 0.5b gkd-l0.5-b0.5 MATH-500: ΔLong = -28.4
- 0.5b gkd-l0.5-b0.5 GSM8K: ΔLong = -34.3
- 0.5b gkd-l0.5-b0.5 AMC23: ΔLong = -10.0
- 0.5b gkd-l0.5-b0.5 AIME22-24: ΔLong = +0.0
- 0.5b gkd-l0.5-b0.5 OlyBench: ΔLong = -4.8
- 0.5b gkd-l0.5-b0.5 AIME25: ΔLong = +0.0
- 0.5b gkd-l0.5-b0.5 AIME26: ΔLong = +0.0
- 0.5b sft MATH-500: ΔLong = -20.6
- 0.5b sft GSM8K: ΔLong = -18.8
- 0.5b sft AMC23: ΔLong = -7.5
- 0.5b sft AIME22-24: ΔLong = +0.0
- 0.5b sft OlyBench: ΔLong = -4.8
- 0.5b sft AIME25: ΔLong = +0.0
- 0.5b sft AIME26: ΔLong = +0.0

## Length and failure modes (rates as % of all problems)

**MATH-500**

| Student \| method \| data | acc | median tok | mean tok | mean tok (correct) | trunc | no box | mismatch |
|---|---|---|---|---|---|---|---|
| 0.5b | sft | Long CoT | 10.4 | 8,192 | 6,913 | 1,482 | 80.0 | 0.0 | 9.6 |
| 0.5b | sft | Short CoT = Large | 31.0 | 522 | 1,896 | 343 | 16.8 | 0.0 | 52.2 |
| 0.5b | zero-shot | 32.4 | 498 | 2,072 | 410 | 9.6 | 0.6 | 57.4 |
| 0.5b | gkd-l0.5-b0.5 | Long CoT | 2.0 | 8,192 | 7,986 | 1,737 | 96.8 | 0.0 | 1.2 |
| 0.5b | gkd-l0.5-b0.5 | Short CoT = Large | 30.4 | 540 | 2,632 | 407 | 27.4 | 0.0 | 42.2 |
| 1.5b | zero-shot | 48.6 | 452 | 1,184 | 418 | 4.2 | 8.4 | 38.8 |
| ref_0.5b_long | Li et al. ckpt | 22.0 | 1,598 | 7,261 | 885 | 40.2 | 0.0 | 37.8 |
| ref_0.5b_short | Li et al. ckpt | 31.4 | 443 | 1,451 | 346 | 6.0 | 0.2 | 62.4 |

**GSM8K**

| Student \| method \| data | acc | median tok | mean tok | mean tok (correct) | trunc | no box | mismatch |
|---|---|---|---|---|---|---|---|
| 0.5b | sft | Long CoT | 26.5 | 8,192 | 4,696 | 1,062 | 50.0 | 0.0 | 23.4 |
| 0.5b | sft | Short CoT = Large | 45.3 | 239 | 441 | 216 | 2.4 | 0.0 | 52.3 |
| 0.5b | zero-shot | 47.8 | 287 | 533 | 272 | 1.4 | 0.0 | 50.7 |
| 0.5b | gkd-l0.5-b0.5 | Long CoT | 8.8 | 8,192 | 7,343 | 1,140 | 87.9 | 0.0 | 3.3 |
| 0.5b | gkd-l0.5-b0.5 | Short CoT = Large | 43.1 | 265 | 612 | 240 | 4.2 | 0.0 | 52.8 |
| 1.5b | zero-shot | 69.1 | 279 | 377 | 274 | 0.5 | 0.0 | 30.3 |
| ref_0.5b_long | Li et al. ckpt | 38.4 | 720 | 4,552 | 627 | 24.6 | 0.0 | 36.9 |
| ref_0.5b_short | Li et al. ckpt | 46.3 | 251 | 389 | 234 | 0.8 | 0.0 | 52.9 |

## GSM8K under both grading policies

| Student \| method \| data | last number | boxed |
|---|---|---|
| 0.5b | sft | Long CoT | 26.5 | 26.5 |
| 0.5b | sft | Short CoT = Large | 45.3 | 45.1 |
| 0.5b | zero-shot | 47.8 | 47.3 |
| 0.5b | gkd-l0.5-b0.5 | Long CoT | 8.8 | 8.8 |
| 0.5b | gkd-l0.5-b0.5 | Short CoT = Large | 43.1 | 44.8 |
| 1.5b | zero-shot | 69.1 | 53.8 |
| ref_0.5b_long | Li et al. ckpt | 38.4 | 38.4 |
| ref_0.5b_short | Li et al. ckpt | 46.3 | 46.3 |

## GSM-Symbolic robustness (matched GSM8K subset; drop = GSM8K − Symbolic)

| Student \| method \| data | GSM8K⊂Sym | Sym | drop | GSM8K⊂Sym-P1 | Sym-P1 | drop | GSM8K⊂Sym-P2 | Sym-P2 | drop |
|---|---|---|---|---|---|---|---|---|---|
| 0.5b | sft | Long CoT | 26.0 | 18.4 ± 3.4 | +7.6 | 26.0 | 9.1 ± 2.1 | +16.9 | 22.0 | 2.2 ± 1.6 | +19.8 |
| 0.5b | sft | Short CoT = Large | 46.0 | 38.5 ± 2.9 | +7.5 | 46.0 | 22.4 ± 2.9 | +23.6 | 46.0 | 6.7 ± 3.5 | +39.3 |
| 0.5b | zero-shot | 46.0 | 39.8 ± 3.7 | +6.2 | 46.0 | 22.2 ± 3.1 | +23.8 | 46.0 | 3.9 ± 2.4 | +42.1 |
| 0.5b | gkd-l0.5-b0.5 | Long CoT | 11.0 | 5.8 ± 2.0 | +5.2 | 11.0 | 1.4 ± 1.2 | +9.6 | 10.0 | 0.2 ± 0.5 | +9.8 |
| 0.5b | gkd-l0.5-b0.5 | Short CoT = Large | 41.0 | 37.9 ± 3.0 | +3.1 | 41.0 | 21.1 ± 3.1 | +19.9 | 42.0 | 6.2 ± 2.5 | +35.8 |
| 1.5b | zero-shot | 66.0 | 63.1 ± 3.5 | +2.9 | 66.0 | 45.7 ± 3.7 | +20.3 | 62.0 | 21.9 ± 3.6 | +40.1 |
| ref_0.5b_long | Li et al. ckpt | 36.0 | 29.8 ± 3.6 | +6.2 | 36.0 | 16.5 ± 2.7 | +19.5 | 36.0 | 4.3 ± 1.9 | +31.7 |
| ref_0.5b_short | Li et al. ckpt | 48.0 | 39.2 ± 3.2 | +8.8 | 48.0 | 20.1 ± 3.0 | +27.9 | 54.0 | 5.6 ± 2.8 | +48.4 |

