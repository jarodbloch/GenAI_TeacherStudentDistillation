# Poster: learnability gaps across all experiments

**ΔLong** = acc(student trained on Long CoT) − acc(trained on Short CoT)  (same Qwen3-8B teacher, thinking vs not)
**ΔLarge** = acc(Large teacher, Qwen3-8B) − acc(Small teacher, Qwen3-1.7B)  (both non-thinking)
Negative = the student learns *worse* from the stronger / longer-reasoning source.

## Table 1: gaps (percentage points)

| Setting | Student | Training | ΔLong MATH-500 | ΔLong GSM8K | ΔLarge MATH-500 | ΔLarge GSM8K |
|---|---|---|---|---|---|---|
| Li et al. released checkpoints (full data), our eval | 0.5B | SFT | −9.4 | −7.9 | n/a | n/a |
| Midway: 8k cap, 5.5k MATH, 2 seeds | 0.5B | SFT | **−20.0** ± 1.4 | **−16.7** ± 0.6 | −3.6 ± 1.7 | −1.9 ± 0.4 |
| | 1.5B | SFT | **−28.5** ± 1.0 | **−19.9** ± 1.6 | +0.1 ± 0.1 | −0.4 ± 1.8 |
| Midway config on AWS, 1 seed | 0.5B | SFT | −20.6 | −18.8 | n/a | n/a |
| | 0.5B | SFT → GKD (λ=0.5)† | −28.4† | −34.3† | n/a | n/a |
| Final: 16k cap, 2k MATH+GSM8K, 3 seeds | 0.5B | SFT | **−20.8** ± 1.2 | **−27.3** ± 1.6 | −0.5 ± 0.9 | −0.3 ± 0.6 |
| | 0.5B | On-policy GKD (λ=1), 1 seed | n/a | n/a | +1.0 | +1.1 |

Caption: mean ± std over seeds of the per-seed difference; single-seed rows have no ±.
**Bold** = clearly nonzero (final: 95% paired-bootstrap CI over test problems excludes 0;
midway: the gap is ~10x its seed spread). ΔLong is large in every setting and method;
ΔLarge is small and gone in the final setup, for SFT and on-policy distillation alike.
n/a = condition not run in that setting.
† Preliminary: the GKD run on Long trained for only 2 steps (vs 345 for Short); confirm before use.

## Table 2: does on-policy distillation help? acc(GKD) − acc(SFT), same teacher data

| Setting | GKD variant | Short teacher MATH | Short teacher GSM8K | Small teacher MATH | Small teacher GSM8K | Long teacher MATH | Long teacher GSM8K |
|---|---|---|---|---|---|---|---|
| Midway config, AWS, 1 seed | λ=0.5, starts from the SFT model | −0.6 | −2.3 | n/a | n/a | −8.4† | −17.8† |
| Final, 1 seed (vs 3-seed SFT mean) | λ=1, starts from the base model, same # updates as SFT | −0.1 [−3.3, +3.1] | +2.1 [−0.1, +4.2] | −1.7 [−4.8, +1.5] | +0.6 [−1.5, +2.8] | n/a | n/a |

Caption: no reliable gain from on-policy distillation over SFT in either setup (final-row 95% CIs
all include 0). Both GKD variants use β=0.5 (Jensen-Shannon).

## Table 3 (optional): does mixing help? (final, 0.5B SFT, 3 seeds; 95% CI)

| Comparison | MATH-500 | GSM8K |
|---|---|---|
| Mix-Long − Long (recovery) | **+20.6** | **+24.9** |
| Mix-Long − Short | −0.2 [−2.5, +2.1] | **−2.4** [−4.0, −0.7] |
| Mix-Large − Small | +0.4 [−1.9, +2.6] | +0.4 [−1.1, +1.8] |

## Notes

- 95% CIs: paired bootstrap over test problems (10k resamples), seeds averaged per problem.
  - Final SFT ΔLong: [−23.9, −17.8] MATH, [−29.3, −25.2] GSM8K.
  - Final SFT ΔLarge: [−3.2, +2.1], [−2.1, +1.4].
  - Final GKD ΔLarge: [−2.4, +4.4], [−1.5, +3.8].
- Midway rows: per-problem outputs are on Delta, so seed std only.
- Midway-config AWS rows (Jerry): MATH-only 8k config, eval on a different GPU. They are not
  pooled with the midway seeds. That GKD starts from the SFT checkpoints, teacher in 8-bit,
  2,048-token rollouts.
- Li et al. checkpoints: their released Qwen2.5-0.5B Long/Short CoT models, evaluated with our
  16k harness (no ΔLarge: we only have their Long and Short checkpoints).
