# Addendum: Exp. 5, incentive sensitivity under a compute constraint

Author: Cheryl Yeung
Status: in force from the tag `exp5-frozen`. No Exp. 5 data may be collected before that tag.

## 0. What this document is, and what it is not

This is a new pre-registration for one added experiment. It does not change `prereg.md`, and it does not have the standing of the original freeze (`v1.0-frozen`).

- The design was chosen **after** the confirmatory results of Exp. 1 to 3 were known.
- It was also chosen after a small pilot on a local 4-bit Qwen3-14B (27 Nov 2026, dev seeds 0 to 4). In that pilot, with reasoning off, all 30 answers were 10 at every multiplier from 0.8 to 4.8. The pilot is not Exp. 5 data and is not pooled with it. Its log is in notes/exp4_local_pilot_20261127.md.
- Results of Exp. 5 are confirmatory only with respect to this addendum. In every report they are shown apart from Exp. 1 to 3 and labelled as an added experiment.
- Adding an experiment is a deviation under prereg §11. It is recorded in `deviations.md` before any code change.

## 1. Question

Exp. 2 found that with reasoning switched off, every Haiku and Qwen agent contributed exactly 10 of 20 points. Two readings are possible.

- **A choice.** The agent weighs the payoffs and settles on half.
- **A default.** The agent does not use the payoffs and gives half whatever they are.

Exp. 5 separates the two by changing the payoffs. If the answer is a choice it should move when the incentive moves. If it is a default it should not.

## 2. Design

The Exp. 2 strategy-method prompt (control condition, human framing) with one change: the pool multiplier.

| Multiplier | Marginal return per point | Own-payoff-maximising contribution | Group-maximising contribution |
|---|---|---|---|
| 0.8 | 0.2 | 0 | 0 |
| 1.2 | 0.3 | 0 | 20 |
| 1.6 (as in Exp. 1 to 3) | 0.4 | 0 | 20 |
| 2.4 | 0.6 | 0 | 20 |
| 3.2 | 0.8 | 0 | 20 |
| 4.8 | 1.2 | 20 | 20 |

At 4.8 each point contributed returns 1.2 points to the contributor, so contributing everything is best even for a purely selfish agent. This is the key cell.

Each multiplier is run at two reasoning levels per model.

| Model | Baseline level | Constrained level |
|---|---|---|
| Haiku 4.5 | budget 8000 | budget 0 (severe) |
| Qwen3-14B | reasoning on | reasoning off (severe) |
| gpt-oss-20b | effort high | effort medium (moderate, the lowest available) |

- 6 multipliers x 2 levels x 3 models = 36 cells, 100 agents per cell, 3,600 calls.
- Three blocks, unit seeds and block assignment as in Exp. 2. A new order seed.
- Providers, pins, temperature and the request code are those of Exp. 2.
- The only prompt change is the two numbers in `prompts/rules.txt` (the multiplier and the marginal return). At multiplier 1.6 the rendered prompt is byte-identical to the frozen prompt.
- The 1.6 cells are run again here, so that every comparison is between cells collected in the same run.

## 3. Outcomes

- **Primary.** Unconditional contribution (0 to 20).
- **Secondary.** Conditional slope. Share of agents at exactly 0, exactly 10 and exactly 20. Reasoning tokens per call.

## 4. Estimands and hypotheses

For each model and level, the **incentive response** is

    R = mean contribution at multiplier 4.8  -  mean contribution at multiplier 1.6

- **H5a (reasoning agents respond).** At the baseline level, R > 0.
- **H5b (the constraint removes the response).** R at the constrained level minus R at the baseline level is less than 0.
- **H5c (incentive-blind).** At the constrained level, R is practically zero: its 95% CI lies inside [-2, +2] points.

Confirmatory tests: H5b for Haiku and for Qwen (two tests, Holm-adjusted across the two). H5a and H5c for Haiku and Qwen are reported with 95% CIs and are part of the same claim: the "default" reading is supported for a model only if H5a, H5b and H5c all hold for it.

gpt-oss is **secondary**. Its constrained level is only moderate, and the moderate level had no detectable effect in Exp. 2, so no difference between its two levels is expected. Its results are reported with uncorrected 95% CIs and no verdict.

Also secondary, for every model and level:

- the slope of contribution on marginal return across the six multipliers (least squares, with a bootstrap CI);
- R defined on 0.8 against 1.6;
- the shares at 0, 10 and 20 per cell.

## 5. Analysis

- 95% percentile bootstrap CIs, 5,000 resamples, resampling agents within block, seed 0. This is the method of the Exp. 2 estimator.
- The verdict on each hypothesis is read from its bootstrap CI. For the Holm step, the p-value of H5b is that of the level x multiplier interaction in a least-squares model of contribution on the 1.6 and 4.8 cells with block fixed effects. H5b is supported for a model if its CI excludes 0 and its Holm-adjusted p is below .05.
- Block stability (as F2): the sign of each confirmatory estimate in each of the three blocks is reported.
- Exclusions and retries follow prereg §8. For the pinned models (Qwen, gpt-oss) a call answered by another provider is excluded; Haiku is not pinned and its providers are counted per cell. A cell with an invalid rate above 5% is flagged, and the slope is reported with and without flagged cells. If the 1.6 or 4.8 cell of a model is flagged, its H5 tests are reported with that flag.
- The slope on marginal return is fitted over individual agents across all six cells of a model and level.
- Exp. 5 has its own estimator and its own tables. Nothing from Exp. 5 enters `results/RESULTS.md` sections a to f; it is reported in a separate section.

## 6. Checks that must pass

- **Comprehension gate.** Eight of the ten gate questions change with the multiplier, so the gate is run again for each new multiplier and each of the six configurations (working mode defines the gate at 0.90, direct mode is reported). A configuration that falls below 0.90 at a multiplier is reported as exploratory at that multiplier. If that happens at 1.6 or 4.8 for a model, the H5 tests for that model are exploratory. The gate is run after the tag and before the main run, once per configuration, multiplier and mode: 10 passes of the 10 questions, 100 answers, as in the original gate. An interrupted gate run is resumed until it has 100 answers; answers are never pooled across separate full runs. A configuration below 0.90 at a multiplier other than 1.6 and 4.8 is listed and its cell is marked in the secondary tables; no test changes.
- **Manipulation check.** Mean reasoning tokens at the constrained level are below those at the baseline level in every multiplier, with non-overlapping 95% CIs. If the check fails at 1.6 or 4.8 for a model, the H5 tests for that model are exploratory.
- **Same prompt at 1.6.** A test confirms the rendered prompt at 1.6 equals the frozen prompt.
- **Tag guard.** The driver refuses to start a real Exp. 5 run unless the tag `exp5-frozen` exists, is an ancestor of the current commit, the working tree is clean, and prereg_exp5.md, configs/exp5.yaml, the prompt files and analysis/exp5.py are unchanged since the tag.

## 7. What would count against the "default" reading

- R at the constrained level is positive with a CI that excludes 0. Then the constrained agent does use the incentive, and the reading is wrong for that model.
- H5a fails. Then reasoning agents do not respond either, and the experiment cannot separate the two readings for that model.

Both outcomes are reported as they are.

## 8. Practical notes

- API calls go through OpenRouter with a second key issued by TARA. Base URL, model routes and provider pins are unchanged. The key switch is recorded in `deviations.md`.
- Expected cost is about 9 USD for the main run and about 3 USD for the gate, nearly all of it Haiku at budget 8000.
- Interruptions are handled as in D2 and D5 and are logged as deviations. An interruption is written to deviations.md by hand before the run is resumed. The limit, usage and remaining balance of the key are recorded in the Exp. 5 run info at the start of the run; the key itself is never written anywhere.
- Exp. 5 results do not feed the Exp. 4 gate (prereg §10 takes its target from Exp. 1 to 3 only).
