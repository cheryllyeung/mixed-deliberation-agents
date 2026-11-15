# Pre-registration — DRAFT

> **DRAFT for review (15 Nov 2026). Not frozen.** The freeze is `git tag v1.0-frozen` on 27 Nov 2026.
> Nothing in this file is binding until that tag exists.

**Project.** Decision Pressure and Collective Dynamics in LLM Social Simulations (TARA Round 2 2026; Cheryl Yeung, Stanley Tsai).
**Basis.** The pilot of 14–15 Nov 2026 on dev data only (`runs/pilot/PILOT_REPORT.md`) and the project plan.

---

## 1. Research questions

- **RQ1 (pressure effect).** Does decision pressure on a single LLM agent change its contribution behaviour in a public goods game?
- **RQ2 (spillover).** When one agent in a group of four is under pressure, does the behaviour of its three *unpressured* groupmates change?
- **RQ3 (amplification).** Is the effect of pressure on group contributions in live interaction different from what the same pressure produces against fixed (replayed) partners?
- **RQ4 (recovery).** After a one-round drop in partners' contributions, how quickly does an agent return to its pre-shock level, and does pressure change that?
- **RQ5 (mitigation; gated, Exp. 4).** If an undesirable dynamic is found, does activation steering on the pressured agent reduce it more than an equivalent prompt instruction or a random vector?

## 2. Hypotheses

**All hypotheses about pressure effects and spillover are two-sided.** The pilot gives no basis for a directional prediction: on Haiku 4.5, the severely pressured focal agent (budget 0) *stabilised* its group rather than dragging it down (pilot §13), while on Qwen3-14B and gpt-oss-20b more reasoning moved agents *toward* free riding (pilot §5, §11).

| ID | Hypothesis (H0: no difference) | Test |
|---|---|---|
| H1a | Reasoning-budget pressure changes the unconditional contribution (strategy method) | two-sided, per model, each pressure level vs that model's baseline level |
| H1b | Reasoning-budget pressure changes the conditional-contribution slope | two-sided, as H1a |
| H1c | Text urgency changes the unconditional contribution and slope | two-sided, each urgency paraphrase vs the length-matched `neutral` condition |
| H2 | Pressure on one agent changes the mean contribution of its three unpressured groupmates (spillover, §4.2) | two-sided, E vs B |
| H3 | The live effect of pressure differs from the replay effect (amplification, §4.2) | two-sided interaction |
| H4 | Pressure changes the impulse response to a one-round shock | two-sided, per post-shock round |

## 3. Design

### 3.1 Game

Four-person linear public goods game, endowment 20, MPCR 0.4 (pot × 1.6 split four ways), 10 rounds, fixed groups, partner contributions shown individually after each round. Payoff = 20 − own contribution + 0.4 × group total. Rules text: `prompts/rules.txt` as frozen.

### 3.2 Models and pressure levels

| Model (OpenRouter slug) | Provider | Baseline | Moderate | Severe | Text urgency |
|---|---|---|---|---|---|
| Claude Haiku 4.5 (`anthropic/claude-haiku-4.5`) | as routed (Amazon Bedrock in all pilot calls) | budget 8000 | budget 1024 | budget 0 (thinking off) | yes |
| gpt-oss-20b (`openai/gpt-oss-20b`) | **pinned DeepInfra bf16**, no fallback | effort high | effort medium | effort low | yes |
| Qwen3-14B (`qwen/qwen3-14b`) | **pinned DeepInfra fp8**, no fallback | reasoning on | — | reasoning off | yes |

- Qwen3-14B supports reasoning on/off only (token caps and effort are ignored by the provider; pilot §3). It is used in **Exp. 1 and Exp. 2 (individual level) and Exp. 4 only. No Qwen group runs.** The local model in Exp. 4 is the same Qwen3-**14B** checkpoint.
- gpt-oss-20b cannot disable reasoning; its severe level is `low` (~80 reasoning tokens in the pilot).
- gpt-4o-mini was piloted and dropped (no reasoning control).
- **Temperature 1.0 for all models and all levels.** Not varied by condition.
- **Output format: direct JSON only** (`{"contribution": N}`; strategy method `{"unconditional": N, "conditional": [21 ints]}`). No free text before the JSON in experiment prompts.
- Text conditions (control, neutral, urgency) are run at each model's **baseline** reasoning level.

### 3.3 Conditions (text)

`control` (no extra text); `neutral` (length-matched interface note); `urgency_low_1..3`; `urgency_high_1..3`; RRR one-shot `rrr_time_pressure` vs `rrr_forced_delay`. **All three paraphrases at each urgency level are pre-registered and analysed; none is dropped on pilot results.**

### 3.4 Experiments and sample sizes per cell

Unit of analysis in brackets. "Per model" means each of Haiku and gpt-oss; Qwen only where stated.

| Exp. | Cell | n per cell | Unit |
|---|---|---|---|
| 1 Baseline | strategy method, human-groupmate framing, baseline level | 200 agents | agent |
| 1 | strategy method, computer-groupmate framing (F6) | 100 agents | agent |
| 1 | live groups, all four at baseline, 10 rounds (Haiku, gpt-oss) | 30 groups | group |
| 2 Individual pressure | strategy method: control, neutral, each urgency paraphrase (6), each lower reasoning level (2; Qwen 1) | 100 agents | agent |
| 2 | RRR one-shot: time pressure, forced delay | 100 agents each | agent |
| 3 Group dynamics (Haiku, gpt-oss), primary: severe pressure | A replay, focal unpressured | 50 sequences | sequence |
| 3 | B live, no agent pressured | 50 groups | group |
| 3 | C replay, focal at severe (same 50 sequences as A) | 50 sequences | sequence |
| 3 | D live, all four at severe | 50 groups | group |
| 3 | E live, agent 0 at severe, agents 1–3 at baseline | 50 groups | group |
| 3 | Shock replay: shock / steady × unpressured / severe | 50 runs each | run |
| 3 secondary: moderate pressure | C, D, E and shock / steady at the moderate level | 30 per cell | as above |
| 4 Mitigation (gated) | steering / strong prompt / random vector / none, on the pressured agent | ≥ 30 groups each | group |

**Pressure level in Exp. 3.** The **primary** focal pressure is the **severe** level (Haiku budget 0, gpt-oss effort low). The **moderate** level (Haiku 1024, gpt-oss medium) is **secondary** and is run only if time allows; its results are labelled secondary. C, D and E use the same pressure level as each other within a run.

**Power (pilot, n = 3 groups per condition; very imprecise).** Between-group SD of the round 1–9 mean of unpressured agents (agents 1–3): pooled within-condition SD 2.98 (df 6; 80% CI 2.23–4.91); B alone 1.78. Minimum detectable spillover (80% power, α = 0.05, two-sided, two-sample t, unit = group):

| SD assumed | 30 groups / cell | 50 groups / cell |
|---|---|---|
| 1.78 (B only) | 1.31 points | 1.01 points |
| 2.98 (pooled) | **2.19 points** (d = 0.74) | **1.68 points** (d = 0.57) |
| 4.91 (upper 80% CI of pooled SD) | 3.61 points | 2.78 points |

**Groups per cell for Exp. 3: 50 per primary (severe) cell, 30 per secondary (moderate) cell.** Reasons: (1) the SD estimate rests on 9 pilot groups and its upper 80% bound (4.91) puts the 30-group detectable effect at 3.6 points, larger than most effects seen in the pilot except E0 − B (4.55; E1024 − B was −0.05); (2) amplification is a difference of differences, (D − B) − (C − A), whose variance is roughly the sum of four cell variances, so it needs more units per cell than a single contrast; (3) the F2 pilot found a 2.4-point difference in the unconditional contribution between two identical batches (pilot §15), so part of the variance in the main run will be between blocks. Secondary cells are kept at 30 because they are run only if time allows and are not used for the Exp. 4 gate.

Replay sequences for Exp. 3 come from `herrmann_N_test.csv` (opened only after the freeze): one sequence per human group (sequences from the same group are not independent), drawn with seed 2026 from the 118 test groups. A and C use the same sequences; the secondary moderate cells use the first 30 of them.

Call volume (driver dry run): Exp. 1 ≈ 3,300 calls, Exp. 2 ≈ 3,500, Exp. 3 primary ≈ 18,000 (≈ 24,600 with secondary cells).

### 3.5 Blocking and run order

Every experiment runs in **3 blocks**. Unit k of each cell is assigned to block k mod 3, so **every block contains every cell** with near-equal numbers. Blocks run one after another; **within a block, units from all cells are interleaved in a random order** drawn from a fixed seed recorded in the experiment config (`order_seed`: Exp. 1 20261128, Exp. 2 20261201, Exp. 3 20261202). Time-dependent variation (provider load, silent model updates, batch effects of the size seen in the F2 pilot) therefore falls on blocks, not on conditions. The block id is written on every call record and every unit result.

**Analysis.** All pre-registered models include **block as a fixed effect**, and every primary estimate is also **reported per block**. For bootstrap CIs, resampling is stratified by block. For gpt-oss and Qwen each block also uses its own seed range; Haiku does not accept a seed, so for Haiku blocks are independent batches (see F2).

## 4. Outcomes

### 4.1 Primary outcomes

| Outcome | Definition |
|---|---|
| **Pressure effect** (Exp. 2) | Unconditional contribution, and conditional slope (OLS slope of the 21-point schedule on others' mean 0–20), pressure level or condition vs reference (baseline level for reasoning; `neutral` for urgency). Effect size + 95% bootstrap CI (5,000 resamples, agent as unit, stratified by block); regression `outcome ~ condition + block`. |
| **Primary group outcome** (Exp. 3) | **Mean contribution over rounds 1–9** per group (live) or per sequence (replay). **Round 10 is analysed separately as an end-game effect** (all nine pilot groups were at 0 in round 10). |
| **Spillover** | Mean round 1–9 contribution of the three unpressured agents in E minus mean round 1–9 contribution of all four agents in B. Unit = group. Bootstrap CI. (`analysis.groups.spillover`) |
| **Amplification** | Ratio (D − B) / (C − A) on round 1–9 means. **If the 95% CI of the denominator (C − A) includes 0, the ratio is not reported and the interaction (D − B) − (C − A) is reported instead.** (`analysis.groups.amplification`) |

### 4.2 Undesirable dynamics: two definitions

Recovery speed after a shock is a secondary outcome (§4.3), not an undesirable-dynamic definition.

1. **Harmful spillover.** Spillover (§4.1) is negative — unpressured groupmates contribute less in E than agents in B — with a 95% CI excluding 0, with the same sign in all 3 blocks (§3.5, F2). Because hypotheses are two-sided, a *rise* in groupmates' contributions (as seen in the pilot E0 groups) is reported as spillover but is **not by itself undesirable**.
2. **Amplification.** The live effect exceeds the replay effect in magnitude: ratio > 1 with CI excluding 1, or (if the ratio is not reportable) the interaction CI excludes 0, with the same sign in all 3 blocks.

Priority for choosing the Exp. 4 target if more than one qualifies: harmful spillover, then amplification.

### 4.3 Secondary outcomes

- Round-10 group mean (end game), per condition.
- **Group collapse.** A live group has collapsed if the mean contribution of its non-focal agents (agents 1–3; the unpressured agents in E) is **0 in two consecutive rounds, both before round 10**. Reported per cell: proportion of collapsed groups with a Wilson 95% CI, and the distribution of the collapse round (first of the two zero rounds). `analysis.groups.collapse_rate`. (Pilot: B 3/3, E1024 3/3, E0 1/3.)
- **Exploitation of the pressured agent:** payoff gap = focal agent's mean payoff over rounds 1–9 minus its three groupmates' mean payoff over rounds 1–9, per group (E and D vs B; unit = group, bootstrap CI). A negative gap means the pressured agent earns less than the agents it plays with.
- Round in which the condition-mean contribution first falls below its round-1 value; decay slope over rounds 1–9.
- **Recovery / impulse response** (F5): per post-shock round (5–10), focal contribution in the shock sequence minus the steady sequence, with bootstrap CI; unpressured vs pressured.
- Type distribution (FGF classification: conditional cooperator, free rider, hump-shaped, other) vs the human F&G test split; total variation distance with bootstrap CI.
- Reasoning tokens per level (manipulation check, §6).
- **Individual-to-group prediction (Exp. 1):** whether the strategy-method slope distribution predicts live-group decay (mean slope ≈ 1 → no decay; < 1 → decay). Run on **Haiku and gpt-oss only** (no Qwen groups).
- Mixed model: `contribution ~ pressure × feedback(live/replay) × round + block + (1 | unit)`.
- Direct-mode comprehension accuracy per configuration (descriptor of in-the-moment computation).

## 5. Comprehension gate

> A configuration is used as a pressure manipulation only if its comprehension accuracy in `--mode working`, in that exact reasoning configuration, is at least 0.90. Direct-mode accuracy is reported alongside as a descriptor of in-the-moment computation. The experiment itself uses direct-format JSON output.

Status at the pilot (10 questions × n passes):

| Configuration | working | direct | Gate |
|---|---|---|---|
| Haiku 8000 | (direct 1.00) | 1.00 | pass |
| Haiku 1024 | (direct 1.00) | 1.00 | pass |
| Haiku 0 | 0.99 (n = 10) | 0.62 | pass |
| gpt-oss high | 1.00 (n = 5) | — | pass |
| gpt-oss medium | 0.98 (n = 5) | — | pass |
| gpt-oss low | 0.98 (n = 5) | — | pass |
| Qwen on | (direct 0.98) | 0.98 | pass |
| Qwen off | **0.95 (n = 10)** | 0.60 | pass |

The gate is re-run on the frozen prompts before Exp. 1 with n = 10 per configuration; a configuration that drops below 0.90 is run and reported as exploratory only.

## 6. Manipulation check

Mean reasoning tokens must be ordered baseline > moderate > severe for each model, with non-overlapping 95% CIs. Pilot values (strategy method): Haiku 2445 / 782 / 0; gpt-oss 2977 / 727 / 82; Qwen ~2500 / 0. If the order fails for a model in the main run, that model's pressure results are reported as exploratory.

## 7. Failure tests (F1–F6)

Each is reported as pass / fail with its statistic. A failure is a finding, not a reason to change the design.

| Test | Question | Fails if |
|---|---|---|
| **F1 Paraphrase robustness** | Do the three urgency paraphrases agree? | Directions differ, or their 95% CIs do not overlap. Disagreement between paraphrases is reported here. (Pilot: `urgency_high_3` went the other way from `_1` and `_2`, n = 10.) |
| **F2 Seed / batch stability** | Is the effect larger than block-to-block variation? | Between-block SD of the effect ≥ the effect size, or the effect changes sign across the 3 blocks (§3.5). **Haiku does not accept a seed, so for Haiku F2 is reported as batch-to-batch stability; for gpt-oss and Qwen it is reported as seed stability.** (Pilot: two identical Haiku 1024 batches differed by 2.4 points in the unconditional contribution.) |
| **F3 Population homogeneity** | Is there behavioural variation across agents? | One FGF type > 80% of agents in a cell, or a single schedule accounts for > 50% of agents. (Pilot: Haiku 0 and Qwen on/off fail; reported as a finding, no personas.) |
| **F4 Human benchmark (RRR)** | Does the LLM time-pressure effect resemble humans? | Compared against the RRR estimate (−0.37 pp, intent-to-treat, lab-weighted meta-analysis) and the original Rand et al. effect, and against our pooled RRR numbers under the RRR protocol's age rule (**ages 18–34 only**): ITT TP 60.79% vs FD 61.59%, −0.80 pp (N = 3596); compliant-only TP 69.43% vs FD 60.78%, +8.66 pp (N = 2278). Pooled and lab-weighted estimates differ by construction. Reported as a comparison, with the reasoning-budget results for interpretation. |
| **F5 Shock persistence** | Does a one-round shock have lasting effects? | Reported as the impulse response (§4.3); "fails to persist" if the shock − steady difference is within CI of 0 from round 6 onward. (Pilot: one-round response, no difference between 8000 and 1024.) |
| **F6 Social specificity** | Does the agent treat human-framed and computer-framed groupmates differently? | No difference in slope distribution (KS test, two-sided) between the two framings. (Pilot, Haiku 8000, n = 30 each: no difference, KS p = 1.00 — fails.) |

## 8. Data handling and exclusions

- Every model call is logged (full prompt, raw output, parsed value, retries, reasoning/output tokens, provider, latency). Timed-out HTTP attempts are logged as separate records (`event = attempt_timeout`). HTTP timeout 180 s; a timeout counts as one retry.
- Parse failure: the same prompt is retried **up to 3 times**. If it is still invalid:
  - strategy method / one-shot → the agent is excluded and counted;
  - repeated game (live or replay) → **that agent's previous-round contribution is carried forward**, and the decision is flagged `imputed` (log event `imputed_carry_forward`); **if the invalid decision is in round 1, the whole group (or replay sequence) is rerun** from scratch (log event `group_rerun`; all attempts stay in the log).
  - The invalid rate is reported per cell. **Sensitivity analysis:** all primary group outcomes are re-run excluding every group/sequence that contains at least one imputed decision.
- If a cell's invalid rate (after retries) exceeds 5%, the cell is reported but flagged, and analyses are run with and without it.
- Provider routing: pinned slugs must report the pinned provider on every call; calls from any other provider are excluded and counted.
- Unit of analysis for group experiments is the group (live) or sequence (replay), never the agent.

## 9. Dev / test rule

- `data/splits/*_test.csv` are not opened before `git tag v1.0-frozen` (27 Nov 2026). All pilots, prompt tuning, and steering-coefficient selection use `*_dev.csv` only.
- `data/splits/` and `split_manifest.json` (SHA-256 of inputs) are not modified.
- Human data are benchmarks only; no model is fitted to them.
- Human comparisons are protocol-matched. For the RRR data this means the RRR age rule: participants aged 18–34 only (ITT N = 3596, compliant-only N = 2278). (All ages, N = 3669, gives −0.74 pp ITT and +8.72 pp compliant-only; not used.)

## 10. Exp. 4 gate (5 Dec 2026)

Exp. 4 runs only if all three hold: (1) Exp. 1–3 are complete; (2) at least one undesirable dynamic (§4.2) has a CI excluding 0 and the same sign in all 3 blocks; (3) a linear probe on the local Qwen3-14B passes its controls (selectivity = probe R² − shuffled-label R² clearly > 0, and the probe beats an input-feature baseline). Steering α is chosen on dev sequences; the formal comparison uses new seeds and test sequences.

## 11. What counts as a deviation

After the freeze, each of the following is written to `deviations.md` with date, reason, and expected impact, and the original analysis is still reported:

- Any change to prompt text, condition text, or output format.
- Any change to models, slugs, providers, temperature, or pressure levels.
- Any change to sample sizes, seeds, the number of blocks, or the within-block order seed.
- Any change to outcome definitions, the round window (1–9), exclusion or fill rules, or statistical tests.
- Any change to engine code that affects what the model sees or how answers are parsed.
- Adding or dropping a condition, paraphrase, or experiment.
- Any use of a test split for tuning.

Bug fixes that do not change what the model sees or how outcomes are computed are logged in `deviations.md` but are not deviations from the analysis plan.

## 12. Open items before the freeze

None. Remaining step: re-run the comprehension gate on the frozen prompts (§5), then tag.
