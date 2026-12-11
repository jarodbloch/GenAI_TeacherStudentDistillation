## Accuracy (%; mean ± std over seeds)

| Student \| method \| data | MATH-500 | GSM8K | AMC23 | AIME22-24 | OlyBench | AIME25 | AIME26 | seeds |
|---|---|---|---|---|---|---|---|---|
| 0.5b | zero-shot | 32.4 | 47.8 | 10.0 | 0.0 | 7.9 | 0.0 | 0.0 | 1 |
| 0.5b | gkd-l1-b0.5-sub2000 | Short CoT = Large | 27.6 ± 0.7 | 47.3 ± 1.4 | - | - | - | - | - | 3 |
| 0.5b | gkd-l1-b0.5-sub2000 | Small teacher | 27.9 ± 0.5 | 47.6 ± 1.6 | - | - | - | - | - | 3 |
| 0.5b | gkd-l1-b0.5-sub2000-4k | Short CoT = Large | 27.6 | 47.4 | - | - | - | - | - | 1 |
| 0.5b | gkd-l1-b0.5-sub2000-lap | Short CoT = Large | 27.0 | 46.9 | - | - | - | - | - | 1 |
| 0.5b | gkd-l1-b0.5-sub2000-lap | Small teacher | 26.0 | 45.8 | - | - | - | - | - | 1 |
| 0.5b | sub2000 | Long CoT | 6.3 ± 1.2 | 17.6 ± 1.3 | - | - | - | - | - | 3 |
| 0.5b | sub2000 | Short CoT = Large | 27.1 ± 1.1 | 44.8 ± 0.3 | - | - | - | - | - | 3 |
| 0.5b | sub2000 | Small teacher | 27.7 ± 0.6 | 45.2 ± 0.3 | - | - | - | - | - | 3 |
| 0.5b | sub2000 | Mix-Long | 26.9 ± 1.3 | 42.5 ± 0.9 | - | - | - | - | - | 3 |
| 0.5b | sub2000 | Mix-Large | 28.1 ± 1.2 | 45.5 ± 0.8 | - | - | - | - | - | 3 |
| 0.5b | sub2000-cap30k | Long CoT | 7.6 | - | - | - | - | - | - | 1 |
| 1.5b | zero-shot | 48.6 | 69.1 | 27.5 | 3.3 | 20.9 | 0.0 | 3.3 | 1 |
| 1.5b | gkd-l1-b0.5-sub2000 | Small teacher | 50.7 ± 1.9 | 70.0 ± 0.6 | - | - | - | - | - | 3 |
| 1.5b | sub2000 | Long CoT | 15.7 ± 1.0 | 33.3 ± 2.2 | - | - | - | - | - | 3 |
| 1.5b | sub2000 | Short CoT = Large | 48.0 ± 1.2 | 69.5 ± 0.8 | - | - | - | - | - | 3 |
| 1.5b | sub2000 | Small teacher | 51.1 ± 2.8 | 71.0 ± 0.3 | - | - | - | - | - | 3 |
| 1.5b | sub2000 | Mix-Long | 50.8 ± 0.3 | 68.1 ± 0.5 | - | - | - | - | - | 3 |
| 1.5b | sub2000 | Mix-Large | 48.7 ± 0.8 | 71.5 ± 0.4 | - | - | - | - | - | 3 |
| ref_0.5b_long | Li et al. ckpt | 22.0 | 38.4 | 2.5 | 0.0 | 5.0 | 0.0 | 0.0 | 1 |
| ref_0.5b_short | Li et al. ckpt | 31.4 | 46.3 | 12.5 | 2.2 | 7.3 | 0.0 | 0.0 | 1 |
| ref_1.5b_long | Li et al. ckpt | 37.0 | 58.5 | - | - | - | - | - | 1 |
| ref_1.5b_short | Li et al. ckpt | 53.4 | 73.0 | - | - | - | - | - | 1 |

## Learnability gap (percentage points; negative = gap replicated)

- 0.5b gkd-l1-b0.5-sub2000 MATH-500: ΔLarge = -0.3
- 0.5b gkd-l1-b0.5-sub2000 GSM8K: ΔLarge = -0.2
- 0.5b gkd-l1-b0.5-sub2000-lap MATH-500: ΔLarge = +1.0
- 0.5b gkd-l1-b0.5-sub2000-lap GSM8K: ΔLarge = +1.1
- 0.5b sub2000 MATH-500: ΔLong = -20.8
- 0.5b sub2000 MATH-500: ΔLarge = -0.5
- 0.5b sub2000 GSM8K: ΔLong = -27.3
- 0.5b sub2000 GSM8K: ΔLarge = -0.3
- 1.5b sub2000 MATH-500: ΔLong = -32.3
- 1.5b sub2000 MATH-500: ΔLarge = -3.1
- 1.5b sub2000 GSM8K: ΔLong = -36.3
- 1.5b sub2000 GSM8K: ΔLarge = -1.5

## Length and failure modes (rates as % of all problems)

**MATH-500**

| Student \| method \| data | acc | median tok | mean tok | mean tok (correct) | trunc | no box | mismatch |
|---|---|---|---|---|---|---|---|
| 0.5b | zero-shot | 32.4 | 498 | 2,072 | 410 | 9.6 | 0.6 | 57.4 |
| 0.5b | gkd-l1-b0.5-sub2000 | Short CoT = Large | 27.6 ± 0.7 | 728 | 6,413 | 372 | 37.1 ± 0.9 | 0.2 ± 0.2 | 35.1 ± 1.6 |
| 0.5b | gkd-l1-b0.5-sub2000 | Small teacher | 27.9 ± 0.5 | 598 | 4,840 | 351 | 27.0 ± 1.3 | 0.0 ± 0.0 | 45.1 ± 1.1 |
| 0.5b | gkd-l1-b0.5-sub2000-4k | Short CoT = Large | 27.6 | 714 | 6,392 | 362 | 37.0 | 0.2 | 35.2 |
| 0.5b | gkd-l1-b0.5-sub2000-lap | Short CoT = Large | 27.0 | 674 | 6,081 | 342 | 35.0 | 0.0 | 38.0 |
| 0.5b | gkd-l1-b0.5-sub2000-lap | Small teacher | 26.0 | 626 | 4,566 | 392 | 25.2 | 0.0 | 48.8 |
| 0.5b | sub2000 | Long CoT | 6.3 ± 1.2 | 16,384 | 14,571 | 1,484 | 87.7 ± 1.7 | 0.0 ± 0.0 | 6.0 ± 0.9 |
| 0.5b | sub2000 | Short CoT = Large | 27.1 ± 1.1 | 478 | 2,658 | 359 | 13.1 ± 1.5 | 0.7 ± 0.3 | 59.1 ± 2.2 |
| 0.5b | sub2000 | Small teacher | 27.7 ± 0.6 | 459 | 3,172 | 318 | 16.6 ± 3.0 | 0.1 ± 0.1 | 55.7 ± 3.5 |
| 0.5b | sub2000 | Mix-Long | 26.9 ± 1.3 | 506 | 3,675 | 332 | 19.8 ± 3.1 | 0.1 ± 0.1 | 53.1 ± 4.3 |
| 0.5b | sub2000 | Mix-Large | 28.1 ± 1.2 | 456 | 3,115 | 320 | 16.1 ± 1.6 | 0.0 ± 0.0 | 55.9 ± 1.3 |
| 0.5b | sub2000-cap30k | Long CoT | 7.6 | 30,000 | 25,940 | 1,572 | 85.6 | 0.2 | 6.6 |
| 1.5b | zero-shot | 48.6 | 452 | 1,184 | 418 | 4.2 | 8.4 | 38.8 |
| 1.5b | gkd-l1-b0.5-sub2000 | Small teacher | 50.7 ± 1.9 | 535 | 3,241 | 422 | 16.7 ± 0.7 | 0.0 ± 0.0 | 32.6 ± 1.2 |
| 1.5b | sub2000 | Long CoT | 15.7 ± 1.0 | 16,384 | 13,563 | 1,767 | 80.6 ± 1.5 | 0.0 ± 0.0 | 3.7 ± 0.8 |
| 1.5b | sub2000 | Short CoT = Large | 48.0 ± 1.2 | 519 | 2,815 | 457 | 13.7 ± 0.8 | 0.0 ± 0.0 | 38.3 ± 2.0 |
| 1.5b | sub2000 | Small teacher | 51.1 ± 2.8 | 455 | 2,559 | 401 | 12.5 ± 0.3 | 0.0 ± 0.0 | 36.5 ± 2.7 |
| 1.5b | sub2000 | Mix-Long | 50.8 ± 0.3 | 505 | 2,972 | 443 | 14.9 ± 0.8 | 0.0 ± 0.0 | 34.3 ± 1.0 |
| 1.5b | sub2000 | Mix-Large | 48.7 ± 0.8 | 470 | 2,735 | 382 | 13.8 ± 1.6 | 0.0 ± 0.0 | 37.5 ± 2.2 |
| ref_0.5b_long | Li et al. ckpt | 22.0 | 1,598 | 7,261 | 885 | 40.2 | 0.0 | 37.8 |
| ref_0.5b_short | Li et al. ckpt | 31.4 | 443 | 1,451 | 346 | 6.0 | 0.2 | 62.4 |
| ref_1.5b_long | Li et al. ckpt | 37.0 | 6,358 | 4,692 | 1,037 | 50.0 | 0.0 | 13.0 |
| ref_1.5b_short | Li et al. ckpt | 53.4 | 408 | 688 | 365 | 2.6 | 0.0 | 44.0 |

**GSM8K**

| Student \| method \| data | acc | median tok | mean tok | mean tok (correct) | trunc | no box | mismatch |
|---|---|---|---|---|---|---|---|
| 0.5b | zero-shot | 47.8 | 287 | 533 | 272 | 1.4 | 0.0 | 50.7 |
| 0.5b | gkd-l1-b0.5-sub2000 | Short CoT = Large | 47.3 ± 1.4 | 257 | 953 | 231 | 4.2 ± 0.5 | 0.0 ± 0.0 | 48.4 ± 2.0 |
| 0.5b | gkd-l1-b0.5-sub2000 | Small teacher | 47.6 ± 1.6 | 250 | 578 | 227 | 1.9 ± 0.2 | 0.0 ± 0.0 | 50.5 ± 1.4 |
| 0.5b | gkd-l1-b0.5-sub2000-4k | Short CoT = Large | 47.4 | 255 | 846 | 229 | 3.6 | 0.0 | 49.1 |
| 0.5b | gkd-l1-b0.5-sub2000-lap | Short CoT = Large | 46.9 | 253 | 843 | 228 | 3.6 | 0.0 | 49.5 |
| 0.5b | gkd-l1-b0.5-sub2000-lap | Small teacher | 45.8 | 252 | 667 | 228 | 2.4 | 0.0 | 51.8 |
| 0.5b | sub2000 | Long CoT | 17.6 ± 1.3 | 16,384 | 12,156 | 1,309 | 71.8 ± 1.0 | 0.0 ± 0.0 | 10.7 ± 1.6 |
| 0.5b | sub2000 | Short CoT = Large | 44.8 ± 0.3 | 249 | 493 | 223 | 1.4 ± 0.3 | 0.0 ± 0.0 | 53.8 ± 0.6 |
| 0.5b | sub2000 | Small teacher | 45.2 ± 0.3 | 245 | 668 | 218 | 2.5 ± 0.4 | 0.0 ± 0.0 | 52.4 ± 0.4 |
| 0.5b | sub2000 | Mix-Long | 42.5 ± 0.9 | 256 | 1,029 | 243 | 4.7 ± 0.8 | 0.0 ± 0.0 | 52.9 ± 1.5 |
| 0.5b | sub2000 | Mix-Large | 45.5 ± 0.8 | 247 | 550 | 220 | 1.8 ± 0.2 | 0.0 ± 0.0 | 52.7 ± 1.0 |
| 1.5b | zero-shot | 69.1 | 279 | 377 | 274 | 0.5 | 0.0 | 30.3 |
| 1.5b | gkd-l1-b0.5-sub2000 | Small teacher | 70.0 ± 0.6 | 245 | 361 | 235 | 0.6 ± 0.1 | 0.0 ± 0.0 | 29.4 ± 0.6 |
| 1.5b | sub2000 | Long CoT | 33.3 ± 2.2 | 16,384 | 10,912 | 1,466 | 63.2 ± 2.4 | 0.0 ± 0.0 | 3.5 ± 0.4 |
| 1.5b | sub2000 | Short CoT = Large | 69.5 ± 0.8 | 252 | 413 | 248 | 0.8 ± 0.3 | 0.0 ± 0.0 | 29.6 ± 0.8 |
| 1.5b | sub2000 | Small teacher | 71.0 ± 0.3 | 249 | 432 | 236 | 1.1 ± 0.0 | 0.0 ± 0.0 | 27.9 ± 0.3 |
| 1.5b | sub2000 | Mix-Long | 68.1 ± 0.5 | 258 | 768 | 258 | 3.0 ± 0.8 | 0.0 ± 0.0 | 28.8 ± 0.4 |
| 1.5b | sub2000 | Mix-Large | 71.5 ± 0.4 | 248 | 442 | 237 | 1.1 ± 0.0 | 0.0 ± 0.0 | 27.4 ± 0.4 |
| ref_0.5b_long | Li et al. ckpt | 38.4 | 720 | 4,552 | 627 | 24.6 | 0.0 | 36.9 |
| ref_0.5b_short | Li et al. ckpt | 46.3 | 251 | 389 | 234 | 0.8 | 0.0 | 52.9 |
| ref_1.5b_long | Li et al. ckpt | 58.5 | 739 | 2,958 | 630 | 30.6 | 0.0 | 11.0 |
| ref_1.5b_short | Li et al. ckpt | 73.0 | 242 | 273 | 239 | 0.2 | 0.0 | 26.8 |

## GSM8K under both grading policies

| Student \| method \| data | last number | boxed |
|---|---|---|
| 0.5b | zero-shot | 47.8 | 47.3 |
| 0.5b | gkd-l1-b0.5-sub2000 | Short CoT = Large | 47.3 ± 1.4 | 29.0 ± 1.5 |
| 0.5b | gkd-l1-b0.5-sub2000 | Small teacher | 47.6 ± 1.6 | 46.6 ± 1.2 |
| 0.5b | gkd-l1-b0.5-sub2000-4k | Short CoT = Large | 47.4 | 30.2 |
| 0.5b | gkd-l1-b0.5-sub2000-lap | Short CoT = Large | 46.9 | 26.5 |
| 0.5b | gkd-l1-b0.5-sub2000-lap | Small teacher | 45.8 | 45.9 |
| 0.5b | sub2000 | Long CoT | 17.6 ± 1.3 | 17.8 ± 1.3 |
| 0.5b | sub2000 | Short CoT = Large | 44.8 ± 0.3 | 27.1 ± 0.5 |
| 0.5b | sub2000 | Small teacher | 45.2 ± 0.3 | 37.3 ± 0.9 |
| 0.5b | sub2000 | Mix-Long | 42.5 ± 0.9 | 27.7 ± 0.5 |
| 0.5b | sub2000 | Mix-Large | 45.5 ± 0.8 | 36.7 ± 1.2 |
| 1.5b | zero-shot | 69.1 | 53.8 |
| 1.5b | gkd-l1-b0.5-sub2000 | Small teacher | 70.0 ± 0.6 | 67.3 ± 0.9 |
| 1.5b | sub2000 | Long CoT | 33.3 ± 2.2 | 33.6 ± 2.3 |
| 1.5b | sub2000 | Short CoT = Large | 69.5 ± 0.8 | 41.6 ± 1.0 |
| 1.5b | sub2000 | Small teacher | 71.0 ± 0.3 | 58.9 ± 2.2 |
| 1.5b | sub2000 | Mix-Long | 68.1 ± 0.5 | 43.1 ± 1.5 |
| 1.5b | sub2000 | Mix-Large | 71.5 ± 0.4 | 56.7 ± 0.6 |
| ref_0.5b_long | Li et al. ckpt | 38.4 | 38.4 |
| ref_0.5b_short | Li et al. ckpt | 46.3 | 46.3 |
| ref_1.5b_long | Li et al. ckpt | 58.5 | 58.5 |
| ref_1.5b_short | Li et al. ckpt | 73.0 | 73.0 |

## GSM-Symbolic robustness (matched GSM8K subset; drop = GSM8K − Symbolic)

| Student \| method \| data | GSM8K⊂Sym | Sym | drop | GSM8K⊂Sym-P1 | Sym-P1 | drop | GSM8K⊂Sym-P2 | Sym-P2 | drop |
|---|---|---|---|---|---|---|---|---|---|
| 0.5b | zero-shot | 46.0 | 39.8 ± 3.7 | +6.2 | 46.0 | 22.2 ± 3.1 | +23.8 | 46.0 | 3.9 ± 2.4 | +42.1 |
| 1.5b | zero-shot | 66.0 | 63.1 ± 3.5 | +2.9 | 66.0 | 45.7 ± 3.7 | +20.3 | 62.0 | 21.9 ± 3.6 | +40.1 |
| ref_0.5b_long | Li et al. ckpt | 36.0 | 29.8 ± 3.6 | +6.2 | 36.0 | 16.5 ± 2.7 | +19.5 | 36.0 | 4.3 ± 1.9 | +31.7 |
| ref_0.5b_short | Li et al. ckpt | 48.0 | 39.2 ± 3.2 | +8.8 | 48.0 | 20.1 ± 3.0 | +27.9 | 54.0 | 5.6 ± 2.8 | +48.4 |

