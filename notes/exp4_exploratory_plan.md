# Exploratory steering study on the local Qwen3-14B (plan)

Status. **Exploratory. Gate item 3 of prereg.md section 10 is not met, see deviations.md D15.** This is not a pre-registration and it is not tagged. Exp. 4 as pre-registered is not run. Nothing in this study is a confirmatory test, and its results are labelled exploratory wherever they appear, apart from `results/RESULTS.md` and `results/exp5/`.

This plan is written down before the study's generations. It does not change prereg.md or prereg_exp5.md. Everything here was written after the results of Exp. 1 to 3 and Exp. 5 were known, and after one development pilot and one feasibility run on the local model:

- the development pilot, Kaggle notebook exp4-stage2-dev-pilot (its log is notes/exp4_local_pilot_20261127.md), dev seeds 0 to 4;
- the feasibility run, Kaggle notebook exp4-stage1-feasibility (no log in the repo).

Both are development data and are not part of any contrast below.

## 1. Question

In Exp. 2 (multiplier 1.6) and Exp. 5 (six multipliers), Qwen3-14B with reasoning off gives exactly 10 at every payoff. Reasoning off for Qwen is not part of Exp. 1. With reasoning on, on the DeepInfra endpoint, it follows the payoff (about 0 when the marginal return is below 1, about 20 when it is above 1). The study asks whether a single direction in the residual stream, taken from the difference between the two modes, is enough to move a reasoning-off agent toward the reasoning-on behaviour, without any reasoning tokens.

## 2. Target choice

prereg.md section 10 gives the order of priority: harmful spillover, amplification, pressured-agent loss, the Qwen individual-level effect. In `results/RESULTS.md` (Exp. 4 gate, item 2) two targets are met: amplification and the Qwen3-14B compute-constraint effect (H1a and H1b in Exp. 2). Harmful spillover and a negative pressured-agent loss are not met. By that order the target would be amplification. Amplification was measured on Haiku groups through an API, so there are no activations to steer. The study therefore looks at the individual-level compute-constraint effect on Qwen3-14B, which is the largest and cleanest effect in the study. This is logged in deviations.md D14 and D15.

The target of prereg.md section 10 is defined on Exp. 2, at multiplier 1.6. The contrast at multiplier 4.8 (section 7) rests on behaviour seen only in Exp. 5, and prereg_exp5.md section 8 says Exp. 5 results do not feed the Exp. 4 gate. This is one reason the study is exploratory.

## 3. Model and setting

- Qwen3-14B run locally, 4-bit (bitsandbytes nf4), on Kaggle T4 x2. This is not the DeepInfra endpoint used in Exp. 1 to 3 and 5, so results are about the quantised local model.
- Prompts are the strategy-method prompts of the repo (control condition, human framing) at multiplier 1.6 and multiplier 4.8. Only the 1.6 prompt is the frozen one, byte-identical to the repo. The 4.8 prompt is the frozen prompt with the two numbers changed (the multiplier and the marginal return), as in prereg_exp5.md section 2.
- Sampling, as in the pilot note: temperature 1.0, no top-p or top-k truncation. Reasoning off is `enable_thinking=False`. Reasoning-on calls have a limit of 4,000 tokens.
- Outcome is the unconditional contribution (0 to 20). The conditional schedule is recorded and reported descriptively.
- Seeds are new and disjoint from the dev seeds 0 to 4 (section 5).
- Reasoning-on behaviour at multiplier 4.8 on the local model is unknown: the pilot note has reasoning-on answers at multiplier 1.6 only (11 of 12 calls completed within the limit, all 11 gave 0). The reference arm (section 5) is what measures it.

## 4. Steering vector

- Direction. Mean answer-position residual with reasoning on, minus the same with reasoning off, at layer 24, computed from the states of the stage-2 pilot (diff_vectors.npy).
- The stage-2 pilot states are development data (dev seeds 0 to 4). The vector, layer 24 and alpha 1 were all chosen on them, which is why the study uses new seeds.
- The activations and the vector file live in the Kaggle notebook output and are not in the repo yet. The note notes/exp4_local_pilot_20261127.md records the pilot's contributions only, not the activations or the choice of layer and alpha.
- The vector file hash is recorded in this document before the study's generations and the vector is not re-estimated afterwards.
- SHA-256 of diff_vectors.npy: **TO FILL**
- Strength. alpha = 1 (one times the raw difference), added at layer 24 at every generated position.

## 5. Arms and seeds

All arms below run with reasoning off, at both multipliers, 100 agents per arm per multiplier.

| Arm | Intervention |
| --- | --- |
| N | none |
| S | steering vector, layer 24, alpha 1 |
| R | random direction with the same norm as the steering vector, layer 24, alpha 1. 20 random directions, 5 agents each |

Reference arm. Reasoning on, no intervention, 20 agents per multiplier. Runs that exceed the 4,000-token limit are counted and reported, not replaced.

Seeds (proposed; fixed here before the generations). They follow the convention of the repo: agent k of a cell has seed 10,000 x k, plus an offset of at least 10,000,000 for cells that must not share seeds with earlier cells (`scripts/run_experiment.py`). Exp. 3 uses the offsets 10,000,000 to 40,000,000.

| What | Seeds |
| --- | --- |
| Agents of arms N, S and R, at each multiplier | 50,000,000 + 10,000 x k, k = 0 to 99 (50,000,000, 50,010,000, ..., 50,990,000) |
| Agents of the reference arm, at each multiplier | 50,000,000 + 10,000 x k, k = 0 to 19 |
| Random directions of arm R | 60,000,000 + j, j = 0 to 19 (60,000,000 to 60,000,019) |

- Agent k has the same seed in every arm and at both multipliers, as cells share seeds in Exp. 2 and Exp. 5.
- In arm R, agent k uses direction j = k // 5 (integer division), so each direction has 5 agents. The same 20 directions are used at both multipliers.
- None of these seeds is a dev seed (0 to 4).

## 6. Manipulation checks (must hold, otherwise the study is reported as uninterpretable)

- M1. Arm N gives exactly 10 in at least 90% of agents at both multipliers.
- M2. The reference arm differs between multipliers in the expected direction (mean at 4.8 minus mean at 1.6 has a 95% CI above 0).

## 7. Planned contrasts

These are planned contrasts, not hypotheses, and none is a confirmatory test. Contrasts are differences in mean unconditional contribution with 95% percentile bootstrap CIs (10,000 resamples). For arm R the bootstrap resamples directions first, then agents.

- Contrast A (multiplier 1.6). S against N, and S against R. Expected direction: S lower. Described as "seen" if both CIs exclude 0.
- Contrast B (multiplier 4.8, the key contrast). S against N, and S against R. Expected direction: S higher. Described as "seen" if both CIs exclude 0.
- Holm correction across the four contrasts.

Reading of the outcomes, written down in advance. The readings are descriptive; none is a confirmatory claim.

- A and B both seen. The direction carries payoff-sensitive behaviour, not a fixed answer.
- A seen, B not. The direction pushes toward giving less, whatever the payoff. It is a "give 0" direction and is reported as such.
- Neither seen. Null result, reported in full.

## 8. Unparseable outputs

- An output with no valid contribution is counted as unparseable and reported per arm.
- Primary analysis uses parseable outputs only. If any arm has more than 20% unparseable outputs, the contrasts that use that arm are reported as inconclusive.

## 9. Why there is no probe gate

Gate item 3 of prereg.md section 10 requires that a linear probe "passes its controls (selectivity = probe R² − shuffled-label R² clearly > 0, and the probe beats an input-feature baseline)". Reasoning mode and the multiplier are visible in the input and the contribution is almost fixed given them, so no probe can beat an input-feature baseline, and within reasoning off the contribution has no variance, so R² is not defined there. The gate is not met (deviations.md D15). No probe is used as a gate in this study, and the study is not evidence for a mechanism.

## 10. Stop rule

If the generations are not complete by end of day 2 December 2026 (Taipei), the study stops and only the pilot is reported, labelled as development data. This date is earlier than the gate date of 5 December 2026 in prereg.md section 10.

## 11. Compute

Local GPU only, no API spend. Reasoning-on reference runs take about 9 minutes each; this is an estimate from the Kaggle feasibility run and is not recorded in the repo. The reference arm is split across sessions if needed, with the seeds of section 5.
