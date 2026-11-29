# Exploratory steering study on the local Qwen3-14B (plan)

Status. **Exploratory. Gate item 3 of prereg.md section 10 is not met, see deviations.md D15.** This is not a pre-registration and it is not tagged. Exp. 4 as pre-registered is not run. Nothing in this study is a confirmatory test. Results of this study are labelled exploratory wherever they appear, and they are not added to `results/RESULTS.md` or `results/exp5/`.

This plan is written down before the study's generations. It does not change prereg.md or prereg_exp5.md. Everything here was written after the results of Exp. 1 to 3 and Exp. 5 were known, and after one development pilot and one feasibility run on the local model:

- the development pilot, Kaggle notebook exp4-stage2-dev-pilot, version 1 (its log is notes/exp4_local_pilot_20261127.md), generation seeds 0 to 11 (section 4);
- the feasibility run, Kaggle notebook exp4-stage1-feasibility (no log in the repo).

Both are development data and are not part of any contrast below.

## 1. Question

In Exp. 2 (multiplier 1.6) and Exp. 5 (six multipliers), Qwen3-14B with reasoning off gives exactly 10 at every payoff. Reasoning off for Qwen is not part of Exp. 1. With reasoning on, on the DeepInfra endpoint, it follows the payoff (about 0 when the marginal return is below 1, about 20 when it is above 1). The study asks whether a single direction in the residual stream, taken from the difference between the two modes, is enough to move a reasoning-off agent toward the reasoning-on behaviour, without any reasoning tokens.

## 2. Target choice

prereg.md section 10 gives the order of priority: harmful spillover, amplification, pressured-agent loss, the Qwen individual-level effect. In `results/RESULTS.md` (Exp. 4 gate, item 2) two targets are met: amplification and the Qwen3-14B compute-constraint effect (H1a and H1b in Exp. 2). Harmful spillover and a negative pressured-agent loss are not met. By that order the target would be amplification. Amplification was measured on Haiku groups through an API, so there are no activations to steer. The study therefore looks at the individual-level compute-constraint effect on Qwen3-14B, the other target that is met. In Exp. 2 this effect (H1a for Qwen3-14B: reasoning off minus reasoning on, unconditional contribution, on DeepInfra) is 9.40 points, 95% CI [8.60, 10.00], with the same sign in all 3 blocks (`results/RESULTS.md`). This is logged in deviations.md D14 and D15.

The target of prereg.md section 10 is defined on Exp. 2, at multiplier 1.6. The contrast at multiplier 4.8 (section 7) rests on behaviour seen only in Exp. 5, and prereg_exp5.md section 8 says Exp. 5 results do not feed the Exp. 4 gate. This is one reason the study is exploratory.

## 3. Model and setting

- Qwen3-14B run locally, 4-bit (bitsandbytes nf4), on Kaggle T4 x2. This is not the DeepInfra endpoint used in Exp. 1 to 3 and 5, so results are about the quantised local model.
- Prompts are the strategy-method prompts of the repo (control condition, human framing) at multiplier 1.6 and multiplier 4.8. Only the 1.6 prompt is the frozen one, byte-identical to the repo. The 4.8 prompt is the frozen prompt with the two numbers changed (the multiplier and the marginal return), as in prereg_exp5.md section 2.
- Sampling, as in the pilot notebook: temperature 1.0, top_p 1.0, top_k 0 (no top-p or top-k truncation). The seed is set with `torch.manual_seed` before each generation. Reasoning off is `enable_thinking=False`; reasoning-off generations use max_new_tokens 110, so the full JSON answer is produced. Reasoning-on calls have a limit of 4,000 tokens.
- Outcome is the unconditional contribution (0 to 20). The conditional schedule is recorded and reported descriptively.
- Seeds are new and disjoint from the development seeds 0 to 11 (section 5).
- Reasoning-on behaviour at multiplier 4.8 on the local model is unknown: the pilot note has reasoning-on answers at multiplier 1.6 only (generation seeds 0 to 11; 11 of 12 calls completed within the limit, all 11 gave 0). The reference arm (section 5) is what measures it.

## 4. Steering vector

- File. The vector comes from the file diff_vectors.npy in the output of version 1 of the Kaggle notebook exp4-stage2-dev-pilot. The file has shape (41, 5120): the embedding output plus the output of each of the 40 blocks. The vector used is row 25, the output of block index 24.
- Direction. Mean state with reasoning on, minus the state with reasoning off, at multiplier 1.6.
  - Reasoning on: the state is taken at the last position before the first generated token containing "{" after `</think>`. The states come from generation seeds 0 to 11 at multiplier 1.6. Seed 2 hit the 4,000-token limit and was skipped, so the mean is over 11 runs.
  - Reasoning off: the state is taken at the last position of the prompt. It is one deterministic forward pass on the prompt, with no generation and no seed.
- The vector was estimated at multiplier 1.6 only and is applied unchanged at multiplier 4.8.
- Where it is added. alpha = 1 (one times the raw difference), added to the output of block index 24 at every position, prompt positions included, not only generated positions.
- Development data. The pilot states are development data. The development seeds are 0 to 11: the reasoning-on states used generation seeds 0 to 11, and the steering grid in the pilot used generation seeds 0 to 4. The vector, block index 24 and alpha 1 were all chosen on them, which is why the study uses new seeds.
- The activations and the vector file live in the Kaggle notebook output and are not in the repo yet. The note notes/exp4_local_pilot_20261127.md records the pilot's contributions only, not the activations or the choice of layer and alpha.
- Hash. The study notebook prints the SHA-256 of diff_vectors.npy before any generation, and the hash is recorded with the results. The vector is not re-estimated.

## 5. Arms and seeds

All arms below run with reasoning off, at both multipliers, 100 agents per arm per multiplier.

| Arm | Intervention |
| --- | --- |
| N | none |
| S | steering vector, added to the output of block index 24, alpha 1 |
| R | random direction with the same norm as the steering vector, added in the same way, alpha 1. 20 random directions, 5 agents each |

Reference arm. Reasoning on, no intervention, 20 agents per multiplier. Runs that exceed the 4,000-token limit are counted and reported, not replaced.

Seeds (fixed here before the generations). They follow the convention of the repo: agent k of a cell has seed 10,000 x k, plus an offset of at least 10,000,000 for cells that must not share seeds with earlier cells (`scripts/run_experiment.py`). Exp. 3 uses the offsets 10,000,000 to 40,000,000.

| What | Seeds |
| --- | --- |
| Agents of arms N, S and R, at each multiplier | 50,000,000 + 10,000 x k, k = 0 to 99 (50,000,000, 50,010,000, ..., 50,990,000) |
| Agents of the reference arm, at each multiplier | 50,000,000 + 10,000 x k, k = 0 to 19 |
| Random directions of arm R | direction j is `numpy.random.default_rng(60,000,000 + j).standard_normal(5120)`, rescaled to the norm of the steering vector, j = 0 to 19 |

- Agent k has the same seed in every arm and at both multipliers, as cells share seeds in Exp. 2 and Exp. 5.
- In arm R, agent k uses direction j = k // 5 (integer division), so each direction has 5 agents. The same 20 directions are used at both multipliers.
- None of these seeds is a development seed (0 to 11).

Order of runs. Arms N, S and R run first, at both multipliers, then the reference arm. Outputs are saved after every generation.

## 6. Manipulation checks (must hold, otherwise the study is reported as uninterpretable)

- M1. Arm N gives exactly 10 in at least 90% of agents at both multipliers.
- M2. The reference arm differs between multipliers in the expected direction (mean at 4.8 minus mean at 1.6 has a 95% CI above 0).

## 7. Planned contrasts

These are planned contrasts, not hypotheses, and none is a confirmatory test. Contrasts are differences in mean unconditional contribution, reported with 95% percentile bootstrap CIs only (10,000 resamples); there are no p-values and no multiplicity correction. For arm R the bootstrap resamples directions first, then agents.

- Contrast A (multiplier 1.6). S against N, and S against R. Expected direction: S lower. Described as "seen" if both CIs exclude 0.
- Contrast B (multiplier 4.8, the key contrast). S against N, and S against R. Expected direction: S higher. Described as "seen" if both CIs exclude 0.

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

## Run log

29 Nov 2026 (note written into the repo on this date, as reported by Cheryl Yeung). The study notebook, Kaggle exp4-exploratory-steering, version 1, was started on 28 Nov 2026 at about 23:20 Taipei time. Before any generation it printed:

- SHA-256 of diff_vectors.npy: 3c406b1d2ab708c0721dc4d3f968221cbb3d0951ba2363c5084d38b5b6b5f122
- shape (41, 5120)
- norm of steering vector (row 25): 90.175
- prompt hashes match the bundle, repo commit 99849f6

The hash was printed by the notebook before generation. It was written into the repo after the run had started, so the repo does not show that the hash was fixed before the generations; the notebook output does.

29 Nov 2026. The run finished, as reported by Cheryl Yeung: Kaggle exp4-exploratory-steering, version 1, runtime 20,905 s, no errors. All planned generations were made (600 in arms N, S and R; 40 in the reference arm, of which 2 reached the 4,000-token limit and are counted, not replaced). The notebook's output files (off_arms.jsonl, reference_arm.jsonl, summary_off_arms.json, summary_reference_arm.json) are in `results/exp4_exploratory/`, unchanged, with the report `results/exp4_exploratory/EXP4_EXPLORATORY.md` written by `scripts/run_exp4_exploratory.py`.

29 Nov 2026. Model weights used by the notebook: Qwen/Qwen3-14B at commit 40c069824f4251a91eefaf281ebe4c544efd3e18, as listed in the file `__huggingface_repos__.json` that Kaggle adds to the notebook output. That file is not committed.
