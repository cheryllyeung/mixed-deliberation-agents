# Pre-registration addendum, Experiment 4 (activation steering)

Status. DRAFT, not frozen. To be reconciled with the code and with prereg.md section 10, then tagged `v1.1-exp4` before any confirmatory generation.

This addendum does not change prereg.md or prereg_exp5.md. Everything here was written after the results of Exp. 1 to 3 and Exp. 5 were known, and after two development pilots on the local model (notes/exp4_local_pilot_20261127.md and the Kaggle notebooks exp4-stage1-feasibility and exp4-stage2-dev-pilot). Those pilots are development data and are not part of any test below.

## 1. Question

In Exp. 1, 2 and 5, Qwen3-14B with reasoning off gives exactly 10 at every payoff, and with reasoning on it follows the payoff (about 0 when the marginal return is below 1, about 20 when it is above 1). Exp. 4 asks whether a single direction in the residual stream, taken from the difference between the two modes, is enough to move a reasoning-off agent toward the reasoning-on behaviour, without any reasoning tokens.

## 2. Target choice (deviation from the original priority order)

prereg.md section 10 gave first priority to the group amplification effect. That effect was measured on Haiku groups through an API, so there are no activations to steer. Exp. 4 therefore targets the individual-level compute-constraint effect on Qwen3-14B, which is the largest and cleanest effect in the study. This is logged in deviations.md before the tag.

## 3. Model and setting

- Qwen3-14B run locally, 4-bit (bitsandbytes nf4), on Kaggle T4 x2. This is not the DeepInfra endpoint used in Exp. 1 to 3 and 5, so results are about the quantised local model.
- Prompts are the frozen strategy-method prompts, byte-identical to the repo, at multiplier 1.6 and multiplier 4.8.
- Outcome is the unconditional contribution (0 to 20). The conditional schedule is recorded and reported descriptively.
- Seeds are new and disjoint from every pilot seed.

## 4. Steering vector

- Direction. Mean answer-position residual with reasoning on, minus the same with reasoning off, at layer 24, computed from the stage-2 pilot states (diff_vectors.npy).
- The vector file hash is recorded in this document before the tag and the vector is not re-estimated afterwards.
- SHA-256 of diff_vectors.npy: **TO FILL BEFORE TAG**
- Strength. alpha = 1 (one times the raw difference), added at layer 24 at every generated position. Layer and alpha were chosen on pilot data, which is why the confirmatory run uses new seeds.

## 5. Arms

All arms below run with reasoning off, at both multipliers, 100 agents per arm per multiplier.

| Arm | Intervention |
| --- | --- |
| N | none |
| S | steering vector, layer 24, alpha 1 |
| R | random direction with the same norm as the steering vector, layer 24, alpha 1. 20 random directions, 5 agents each |

Reference arm. Reasoning on, no intervention, 20 agents per multiplier. Runs that exceed the token cap are counted and reported, not replaced.

## 6. Manipulation checks (must hold, otherwise the experiment is reported as uninterpretable)

- M1. Arm N gives exactly 10 in at least 90% of agents at both multipliers.
- M2. The reference arm differs between multipliers in the expected direction (mean at 4.8 minus mean at 1.6 has a 95% CI above 0).

## 7. Hypotheses

Contrasts are differences in mean unconditional contribution with 95% percentile bootstrap CIs (10,000 resamples). For arm R the bootstrap resamples directions first, then agents.

- H6a (multiplier 1.6). S is lower than N and lower than R. Supported if both CIs exclude 0.
- H6b (multiplier 4.8, the key test). S is higher than N and higher than R. Supported if both CIs exclude 0.
- Holm correction across the four contrasts.

Reading of the outcomes, fixed in advance.

- H6a and H6b both supported. The direction carries payoff-sensitive behaviour, not a fixed answer.
- H6a supported, H6b not. The direction pushes toward giving less, whatever the payoff. It is a "give 0" direction and is reported as such.
- Neither supported. Null result, reported in full.

## 8. Unparseable outputs

- An output with no valid contribution is counted as unparseable and reported per arm.
- Primary analysis uses parseable outputs only. If any arm has more than 20% unparseable outputs, the contrasts that use that arm are reported as inconclusive.

## 9. Probe (gate item 3 of prereg.md section 10)

- A linear probe on the layer-24 answer-position state must predict the agent's contribution class better than two controls, shuffled labels and the same probe on layer-0 states.
- Known weakness, stated now. Reasoning mode is visible in the input, and behaviour is almost deterministic within a mode, so a probe may only detect the mode. The probe is reported as a gate, not as evidence for a mechanism.
- TO RECONCILE. The exact pass criterion must be copied from prereg.md section 10 and not weakened.

## 10. Stop rule

If the tag, the probe and the confirmatory generations are not all complete by end of day 2 December 2026 (Taipei), Exp. 4 stops and only the pilots are reported, labelled as development data.

## 11. Compute

Local GPU only, no API spend. Reasoning-on reference runs take about 9 minutes each, so the reference arm is split across sessions if needed, with seeds fixed in advance.
