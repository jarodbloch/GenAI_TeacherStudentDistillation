| Student | Condition | gsm8k_test acc | math500 acc | mean tokens | trunc | seeds |
|---|---|---|---|---|---|---|
| 0.5b | Zero-shot | 48.1 | 31.8 | 460 | 2.1% | 1 |
| 0.5b | Long CoT | 29.1 | 9.8 | 4,724 | 50.5% | 1 |
| 0.5b | Short CoT = Large teacher | 45.4 | 28.8 | 387 | 1.7% | 1 |
| 0.5b | Small teacher | 47.6 | 33.6 | 476 | 3.3% | 1 |
| 1.5b | Zero-shot | 69.4 | 49.4 | 340 | 0.6% | 1 |
| 1.5b | Long CoT | 52.5 | 23.0 | 4,575 | 48.2% | 1 |
| 1.5b | Short CoT = Large teacher | 71.3 | 52.2 | 323 | 0.8% | 1 |
| 1.5b | Small teacher | 72.9 | 52.2 | 276 | 0.7% | 1 |
| ref_0.5b_long | reference | 40.4 | 22.2 | 2,487 | 24.0% | 1 |
| ref_0.5b_short | reference | 46.1 | 30.4 | 348 | 1.1% | 1 |

Deltas (percentage points; negative = learnability gap):

- 0.5b gsm8k_test: ΔLong = -16.3
- 0.5b gsm8k_test: ΔLarge = -2.2
- 0.5b math500: ΔLong = -19.0
- 0.5b math500: ΔLarge = -4.8
- 1.5b gsm8k_test: ΔLong = -18.8
- 1.5b gsm8k_test: ΔLarge = -1.7
- 1.5b math500: ΔLong = -29.2
- 1.5b math500: ΔLarge = +0.0
