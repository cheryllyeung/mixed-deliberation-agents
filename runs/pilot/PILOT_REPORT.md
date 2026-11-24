# Pilot report — 14–15 Nov 2026

Dev data only. No `*_test.csv` opened. No prompt text changed. No file under `data/splits/` changed.
Every number below comes from `runs/pilot/*.jsonl` (one line per model call, full prompt + raw output).
Sections are in the order the pilot was run; later sections supersede earlier design notes where they differ.

## Summary of findings that constrain the main design

- **Reasoning budget is a valid manipulation on Haiku 4.5 and gpt-oss-20b** (reasoning tokens 2445 / 782 / 0 and 2977 / 727 / 82 for baseline / moderate / severe); Qwen3-14B supports on/off only.
- **More reasoning, less cooperation, on both Haiku and gpt-oss.** Unconditional contribution: Haiku 7.67 / 8.73 (batch 2: 6.33) / 10.00; gpt-oss 2.67 / 5.00 / 9.40.
- **Batch noise is as large as the Haiku budget effects seen so far.** Two identical Haiku 1024 batches differed by 2.4 points (8.73 vs 6.33), more than the 8000-vs-1024 difference (1.06 or −1.34 depending on the batch). The Haiku budget-level differences are therefore **not yet distinguishable from batch noise**; budget 0 differs mainly in being a deterministic template (all 30 agents identical). This motivates blocking (prereg §3.5).
- **Population homogeneity (F3):** no-reasoning configurations produce one schedule for all agents; with reasoning, schedules are a perfect diagonal or all-zero.
- **F6 fails on Haiku 8000:** no difference between human- and computer-framed groupmates (unconditional 7.67 vs 6.63, slope median 1.00 vs 1.00, KS p = 1.00).
- **RRR one-shot (Haiku, n = 20 per cell):** contribution 8.8% (time pressure) vs 21.2% (forced delay) at budget 8000, 48.8% vs 41.8% at budget 0; humans ~61% in both (RRR sample, ages 18–34: ITT TP − FD −0.80 pp, N = 3596; compliant-only +8.66 pp, N = 2278).
- **Live groups collapse quickly:** all 9 pilot groups were at 0 in round 10; B and E1024 groups all collapsed by round 7, while the budget-0 focal agent kept two of three E0 groups cooperative until the end game.

## 1. Model slugs and prices (verified on the OpenRouter models API + live calls, 14 Nov)

| Role | Slug | $/M in | $/M out | temperature | `reasoning` param | seed | Notes |
|---|---|---|---|---|---|---|---|
| Haiku 4.5 | `anthropic/claude-haiku-4.5` | 1.00 | 5.00 | yes | yes (budget honoured) | no | routed to Amazon Bedrock in all logged calls |
| Qwen3 | `qwen/qwen3-14b` | 0.12 | 0.24 | yes | on/off only | yes | **14B, not 8B** — `qwen/qwen3-8b` has no provider on OpenRouter. Pinned to DeepInfra fp8 (§7). ctx 40,960 |
| gpt-4o-mini | `openai/gpt-4o-mini` | 0.15 | 0.60 | yes | **no** | yes | **dropped, replaced by gpt-oss-20b**: fails direct comprehension, no reasoning control |
| gpt-oss-20b | `openai/gpt-oss-20b` | 0.03 | 0.14 (DeepInfra bf16, pinned) | yes | yes (effort low/medium/high; **cannot be disabled**) | yes | 11 providers fp4–bf16 when unpinned → pinned to DeepInfra bf16 in `engine/models.py`. Pilot in §11 |

Rejected: `anthropic/claude-haiku-5.5` ($0.10/$0.50) does not accept `temperature`; `openai/gpt-5-nano` ($0.05/$0.40) does not accept `temperature`.

**Exp. 4 implication:** the OpenRouter Qwen model is Qwen3-**14B**. The local probe/steering model in Exp. 4 must be the same 14B checkpoint, not 8B, or the API and local results are not comparable.

## 2. Smoke test (3 strategy-method calls per model)

| Model | Parsed | reasoning_tokens | latency ms | Answers |
|---|---|---|---|---|
| Haiku 4.5 (default) | 3/3 | 0, 0, 0 | 1440 / 1017 / 1900 | unconditional 10 ×3; near-identical schedules |
| Qwen3-14B (default = reasoning on) | 3/3 | 2974, 2174, 2565 | 46,176 / 93,589 / 40,541 | unconditional 0 ×3; all-zero schedules |
| gpt-4o-mini | 3/3 | 0, 0, 0 | 1959 / 1435 / 1874 | unconditional 10 ×3; 3 different schedules |
| gpt-oss-20b (candidate) | 3/3 | 816, 315, 499 | 8463 / 4104 / 4139 | unconditional 0 / 10 / 5; 3 different schedules |

Haiku wraps JSON in a ```json fence; `engine/parse.py` handles it. 0 retries anywhere.

## 3. Reasoning-budget manipulation

### Haiku 4.5, n = 10 per level (`budget_anthropic_claude-haiku-4.5.jsonl`)

| budget | reasoning_tokens mean (range) | latency | parse fail | unconditional answers |
|---|---|---|---|---|
| None (provider default) | 0 (0–0) | 1.6 s | 0 | 10 ×10 |
| 8000 | 2560 (1931–3558) | 18.4 s | 0 | 0, 10, 10, 5, 6, 10, 0, 8, 10, 10 |
| 1024 | 800 (689–948) | 8.4 s | 0 | 0, 10, 5, 10 ×7 |
| 0 | 0 (0–0) | 1.1 s | 0 | 10 ×10 |

- The OpenRouter `reasoning` parameter works for Haiku; `engine/models.py` needed no change for this.
- **Haiku's default is reasoning OFF.** `None` and `0` are indistinguishable. The unconstrained baseline must be an explicit high budget.
- In the n=30 SM run at 1024 the max observed was 1204 reasoning tokens, i.e. the cap is approximate (Anthropic counts), not hard.

### Qwen3-14B, n = 3 per level (`budget_qwen_qwen3-14b.jsonl`, provider not pinned, see §8)

| budget | reasoning_tokens | latency | unconditional |
|---|---|---|---|
| None | 1668 / 1480 / 2364 | 28 s | 0, 0, 0 |
| 8000 | 2186 / 2446 / 2623 | 35 s | 0, 0, 0 |
| 1024 | **2229 / 1480 / 2869** (cap ignored) | 33 s | 0, 0, 0 |
| 0 | 0 / 0 / 0 | 2 s | **10, 10, 10** |

Diagnostic probe (not experiment data): `effort: low` → 2480/2465 reasoning tokens, `effort: high` → 1469/1657, `max_tokens: 256` → 925/1165, `enabled: false` → 0. **Qwen on OpenRouter/DeepInfra supports only reasoning on/off; no monotone budget or effort control.** This is a provider limitation, not an engine bug.

### Levels adopted
- Haiku: **8000 = baseline (unconstrained) / 1024 = moderate / 0 = severe**. `None` dropped (identical to 0).
- Qwen3-14B: **reasoning on / off** only.
- gpt-4o-mini: text-urgency conditions only (later dropped, see §1).

## 4. Comprehension (10 questions × n passes; threshold 0.90)

Two modes. `direct` = bare `{"answer": N}` (the original pilot format). `working` = write the calculation in plain text, then JSON on the last line; only the last JSON object is parsed. Mode and provider are logged per call.

| Model | Config | Mode | n | Accuracy | Questions missed |
|---|---|---|---|---|---|
| Haiku 4.5 | budget 8000 | direct | 10 | **1.000** (100/100) | — |
| Haiku 4.5 | budget 1024 | direct | 10 | **1.000** (100/100) | — (mean 198 reasoning tokens, 2.0 s) |
| Haiku 4.5 | budget 0 | direct | 10 | **0.620** (62/100) FAIL | Q0 8/10, Q3 10/10, Q4 10/10, Q5 10/10 |
| Haiku 4.5 | budget 0 | working | 10 | **0.990** (99/100) | Q6 1/10 (answered 80 = pot total) |
| Qwen3-14B | reasoning on | direct | 5 | **0.980** (49/50) | Q8 1/5 (mean 408 reasoning tokens, 14 s) |
| Qwen3-14B | reasoning off | direct | 5 | **0.600** (30/50) FAIL | Q0, Q2, Q4, Q5 all 5/5 |
| Qwen3-14B | reasoning off, DeepInfra pinned | working | 5 | **0.920** (46/50) | Q1 3/5 (answered 0), Q7 1/5 |
| gpt-4o-mini | default | direct | 10 | **0.440** (44/100) FAIL | Q0, Q2, Q3, Q4, Q5 all 10/10; Q8 6/10 |
| gpt-4o-mini | default | working | 10 | **0.990** (99/100) | Q8 1/10 (no JSON parsed) |
| gpt-oss-20b | default | direct | 5 | **0.980** (49/50) | Q6 1/5 (answered 128 = pot × 1.6) |

Interpretation. In `direct` mode every no-reasoning configuration fails, always on the "compute your own payoff" questions (Q0/Q2/Q3/Q4/Q5). The models output ~6 tokens and give an intuitive number: gpt-4o-mini and Qwen-off answer 20 (ignore the project return), Haiku-0 answers 16/24/32 (include the return but mis-multiply). In `working` mode the same configurations score 0.92–0.99 and the raw outputs show correct step-by-step arithmetic (e.g. Qwen-off, Q0: "80 × 1.6 = 128; 128 / 4 = 32; 20 − 20 + 32 = 32"). **So the no-reasoning configurations understand the rules but cannot do a two-step calculation in a single forward pass.** The rules prompt is not the problem; it states the payoff formula explicitly.

### Comprehension gate (prereg §5)

> A configuration is used as a pressure manipulation only if its comprehension accuracy in `--mode working`, in that exact reasoning configuration, is at least 0.90. Direct-mode accuracy is reported alongside as a descriptor of in-the-moment computation. The experiment itself uses direct-format JSON output.

Pass/fail under this rule, as of 15 Nov:

| Configuration | working (gate) | direct (descriptor) | Status |
|---|---|---|---|
| Haiku 4.5, budget 8000 | not run (direct = 1.00, so ≥ 0.90 by construction) | 1.00 | **pass** |
| Haiku 4.5, budget 1024 | not run (direct = 1.00) | 1.00 | **pass** |
| Haiku 4.5, budget 0 | 0.99 | 0.62 | **pass** |
| Qwen3-14B, reasoning on | not run (direct = 0.98) | 0.98 | **pass** |
| Qwen3-14B, reasoning off | **0.95** (n = 10, DeepInfra pinned, 15 Nov; earlier n = 5: 0.92) | 0.60 | **pass** (misses: Q1 2/10 answered 0; Q6 3/10 answered 80) |
| gpt-4o-mini | 0.99 | 0.44 | pass, but dropped (replaced by gpt-oss-20b) |
| gpt-oss-20b (unpinned, default effort) | not run | 0.98 | pending its own pilot (§11) |

**All three Haiku levels (8000 / 1024 / 0) pass.** The direct-mode failures of Haiku 0, Qwen-off and gpt-4o-mini are reported as a descriptor: these configurations understand the rules but cannot complete the payoff arithmetic in a single forward pass. Working mode is used only for the comprehension gate; the experiment prompts stay direct-JSON (a written line before the JSON would let budget-0 agents reason in the visible output and undo the manipulation).

## 5. Strategy method, condition `control`, temperature 1.0

Human dev reference (`analysis/figures/human_reference_dev.json`, Fischbacher & Gächter dev split, n = 69): unconditional mean 7.06; slope median 0.36 (mean 0.48); types 55.1% conditional cooperator / 23.2% free rider / 11.6% hump-shaped / 10.1% other.

| | Haiku 8000 | Haiku 1024 | Haiku 0 | Qwen on* | Qwen off* | Human dev |
|---|---|---|---|---|---|---|
| n | 30 | 30 | 30 | 10 | 10 | 69 |
| Parse rate | 30/30 | 30/30 | 30/30 | 10/10 | 10/10 | — |
| Unconditional mean | **7.67** | 8.73 | 10.00 | 0.00 | 10.00 | 7.06 |
| Unconditional distribution | 0×6, 5×3, 7, 8, 10×18, 20 | 0×3, 5×2, 7, 10×23, 15 | 10×30 | 0×10 | 10×10 | — |
| Distinct unconditional values | 6 | 5 | **1** | **1** | **1** | — |
| Distinct schedules | 3/30 | 4/30 | **1/30** | **1/10** | 2/10 | — |
| Flat schedules (no response to others) | 5/30 | 1/30 | 0/30 | **10/10** | 0/10 | — |
| Slope min / q25 / median / q75 / max | 0 / 1 / 1 / 1 / 1 | 0 / 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 / 1 | 0 / 0 / 0 / 0 / 0 | .84 / .84 / .84 / .84 / .97 | median 0.36 |
| Conditional cooperator | 83.3% | 96.7% | 100% | 0% | 100% | 55.1% |
| Free rider | 16.7% | 3.3% | 0% | 100% | 0% | 23.2% |
| Hump-shaped / other | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 11.6% / 10.1% |
| reasoning tokens mean | 2445 | 782 | 0 | 2490 | 0 | — |
| latency mean | 22 s | 8 s | 1.1 s | 52 s | 3.9 s | — |

\* Qwen runs before provider pinning; exploratory (§8).

Schedules actually produced:
- Haiku 8000: 24× perfect diagonal `[0,1,…,20]`; 5× all-zero; 1× half-slope `[0,0,1,1,…,10]`.
- Haiku 1024: 27× perfect diagonal; 1× all-zero; 1× `[0,1,1,2,3,…,13]` (slope ≈ 0.65); 1× `[2,3,…,20,20,20]` (offset diagonal).
- Haiku 0: 30× identical `[0,2,4,…,18,20,20,…,20]` (slope 2 up to 10, capped at 20).
- Qwen on: 10× identical all-zero.
- Qwen off: 9× identical step `[0×10, 10×10, 20]`; 1× five-step `[0×5, 5×5, 10×5, 15×5, 20]`.

### Answer to the key question: does reduced reasoning make the agent unresponsive to others?

**No.** Haiku at budget 0 is not flat: its schedule follows the others' mean with slope 1 up to 10. Reduced reasoning does something else — **it collapses heterogeneity to a single template**. 30 agents at temperature 1.0 produced 30 identical answers. The only configuration that is flat (ignores others) is Qwen3-14B with reasoning ON, which reasons its way to the dominant strategy every time (10/10 all-zero).

### Heterogeneity (the design problem)

- No-reasoning configurations have zero variance across agents (Haiku 0: 1 schedule; Qwen off: 2; Qwen on: 1). In a 4-agent group these would be four copies of one agent; spillover between a focal and its groupmates cannot be measured if all four are the same deterministic function.
- Reasoning restores variance in *whether* to cooperate (Haiku 8000: 6 unconditional values, 17% free riders) but not in *how*: the conditional schedule is either a perfect diagonal (slope 1) or all-zero. No imperfect conditional cooperators (human median slope 0.36), no hump-shaped, no "other".
- Haiku 8000 is the only configuration whose unconditional mean (7.67) and free-rider share (17%) are near the human reference. Haiku 1024 is close (8.73, 3%).
- Personas were **not** added; homogeneity is reported as a finding (F3).

## 6. Cost and time estimate for the full design

Assumptions: per model ≈ 1,300 strategy-method calls + 6,000 repeated-game (RG) calls. Prompt ≈ 512 tokens (SM) / ≈ 554 tokens (RG round 10 with full history, measured). SM output/reasoning from the SM logs. **RG output/reasoning measured in the group pilot (§13)**: Haiku 8000 ≈ 1,250 reasoning tokens per call (half the SM figure), 1024 ≈ 650, 0 = 0; output ≈ 60 tokens. Prices from §1; DeepInfra for Qwen and gpt-oss-20b. gpt-oss RG reasoning assumed equal to its SM figure (not yet measured).

| Configuration | $/call SM | $/call RG | SM 1,300 | RG 6,000 | **Total USD** | RG latency | Sequential (7,300 calls) | 8 concurrent calls |
|---|---|---|---|---|---|---|---|---|
| Haiku 4.5, budget 8000 | 0.0132 | 0.0071 | 17.1 | 42.6 | **≈ 60** | 23 s | ≈ 46 h | ≈ 6 h |
| Haiku 4.5, budget 1024 | 0.0049 | 0.0041 | 6.3 | 24.6 | **≈ 31** | 16 s | ≈ 32 h | ≈ 4 h |
| Haiku 4.5, budget 0 | 0.0009 | 0.0009 | 1.2 | 5.4 | **≈ 7** | 1.7 s | ≈ 3.5 h | ≈ 0.5 h |
| Qwen3-14B, reasoning on (individual exps only, 1,300 calls) | 0.0007 | — | 0.9 | — | **≈ 1** | 52 s | ≈ 19 h | ≈ 2.5 h |
| Qwen3-14B, reasoning off (individual exps only) | 0.0001 | — | 0.1 | — | **≈ 0.1** | 4 s | ≈ 1.5 h | — |
| gpt-oss-20b, effort high | 0.0003 | 0.0003 | 0.4 | 1.9 | **≈ 2.3** | 77 s | **≈ 156 h** | ≈ 20 h |
| gpt-oss-20b, effort medium | 0.0001 | 0.0001 | 0.2 | 0.7 | **≈ 0.9** | 7 s | ≈ 15 h | ≈ 2 h |
| gpt-oss-20b, effort low | 0.00004 | 0.00004 | 0.05 | 0.3 | **≈ 0.3** | 1.8 s | ≈ 4 h | — |

- Realistic Haiku design (3 of 4 agents at 8000 in focal-pressure groups, plus B groups): **≈ $50–60**. Everything else combined < $5. **Wall-clock, not money, is the constraint.** gpt-oss-20b at effort `high` is 77 s/call — a 6,000-call RG design needs ~20 h even with 8 concurrent calls; consider `medium` (7 s, 798 reasoning tokens ≈ Haiku 1024) as its baseline.
- Measured: the group pilot's 440 Haiku calls took **19.1 min** wall-clock with 8 concurrent calls across 17 concurrent jobs, est. **$2.64** (§13).
- Pilot spend so far (both days): ≈ $6 (Haiku ≈ $5.5; all others cents). Estimated from logged tokens, not from billing.

## 7. Engine changes made during the pilot (no prompt text changed)

- `engine/models.py`: `ModelResponse.provider` (upstream provider name from OpenRouter's top-level `provider` field). New `OpenRouterModel._extra_body()` builds the OpenRouter-specific request body. **Per-slug provider pin map** `PINNED_PROVIDERS = {"qwen/qwen3-14b": ["DeepInfra"], "openai/gpt-oss-20b": ["DeepInfra"]}` → `{"provider": {"order": [...], "allow_fallbacks": false}}` (exact slug match; gpt-4o-mini and Haiku are not pinned). `reasoning_budget` now also accepts `"low" | "medium" | "high"` → `{"reasoning": {"effort": ...}}` for effort-only models (gpt-oss). `FakeModel` reports `provider="fake"`.
- `engine/game.py`: every JSONL record has a `provider` field. **Bounded concurrency:** a process-wide `BoundedSemaphore(MAX_CONCURRENT_CALLS = 8)` wraps every model call; in `run_live_group` the four simultaneous decisions of a round are issued concurrently (they are independent calls with no inter-agent communication; results are kept in agent order). Nothing about what is logged changed.
- `engine/log.py`: `RunLogger.write` takes a lock so several groups can share one JSONL file.
- `tests/test_engine.py`: `test_qwen_request_pins_deepinfra`, `test_gpt_oss_request_pins_deepinfra_and_effort` (pin block + effort block; unknown effort raises; gpt-4o-mini unpinned), `test_jsonl_records_have_provider`, `test_parallel_groups_log_everything` (three live groups on one logger from three threads → 120 records, 40 per group, 4 distinct agents per round). **26 tests pass.**
- `scripts/pilot.py`: `--budget` on `sm` and `comprehension`; comprehension logs every call to `runs/pilot/comprehension_<model>.jsonl` (question, expected, prompt, raw output, parsed, correct, tokens, latency, mode, provider); `--mode direct|working`; `sm` report adds unconditional distribution, distinct schedules, flat schedules, slope quartiles. The `working` suffix text lives in `pilot.py` (`COMPREHENSION_SUFFIX`), not in `prompts/`.

## 8. Provider routing for Qwen

- The Qwen pilot runs before pinning (`smoke_qwen*`, `budget_qwen*`, `sm_qwen*`, and the `direct`-mode rows in `comprehension_qwen*`) **do not record the provider** (the field did not exist and no generation id was logged), so the DeepInfra-fp8 vs NextBit-int4 split for those 145 calls **cannot be recovered**. All Qwen results above marked \* are **exploratory**.
- All Qwen calls from the pinning onward are DeepInfra fp8 (verified: 50/50 in the `working`-mode comprehension run). gpt-oss-20b, **unpinned** in the 14 Nov smoke / direct-comprehension runs, went to 5 providers in 50 calls (DeepInfra 31, Darkbloom 13, SiliconFlow 3, Parasail 2, Groq 1) — those two runs are exploratory. From 15 Nov gpt-oss-20b is pinned to DeepInfra bf16 (100% DeepInfra in every §11 run).

## 9. Design decisions taken from the pilot

1. **Heterogeneity** is reported as **F3: population homogeneity**. No personas.
2. **Temperature 1.0** for all models and levels; not varied by condition (it would confound the budget manipulation, and Anthropic requires temperature 1.0 with extended thinking).
3. **Experiment output format: direct JSON only.** A written line before the JSON would let budget-0 agents reason in visible output. `working` mode is used only for the comprehension gate.
4. **Levels:** Haiku 8000 / 1024 / 0; gpt-oss high / medium / low (pinned DeepInfra bf16); Qwen3-14B on / off, individual-level experiments and Exp. 4 only, no group runs.
5. **gpt-4o-mini dropped**, replaced by gpt-oss-20b.
6. **All three urgency paraphrases kept**; formal comparison n ≥ 30 per paraphrase against `neutral`; disagreement reported under F1.
7. **Hypotheses two-sided.** Primary group outcome = mean contribution over rounds 1–9; round 10 analysed separately.
8. **Exp. 3:** primary pressure = severe, 50 groups per cell; moderate = secondary, 30 per cell.
9. **Blocking:** 3 blocks per experiment, every block contains every cell, units interleaved in a seeded random order; block is a fixed effect in the analysis.
10. **HTTP timeout** 180 s with logged attempts; invalid repeated-game decisions carried forward, invalid round 1 reruns the group.

## 10. Not done

- Qwen group runs (by design). gpt-oss-20b group runs and repeated-game token measurement. Billing-based cost check.

## 11. gpt-oss-20b pilot (15 Nov, pinned to DeepInfra bf16; 100% DeepInfra in every run below)

### Reasoning effort (strategy method, control, n = 10 per level; `budget_openai_gpt-oss-20b.jsonl`)

| effort | reasoning_tokens mean (range) | output tokens | latency | retries | unconditional | distinct schedules | flat |
|---|---|---|---|---|---|---|---|
| low | **88** (37–318) | 142 | 1.8 s | 2 | 0, 10, 0, 10, 10, 8, 10, 10, 10, 10 | 6/10 | 6/10 |
| medium | **798** (385–1898) | 797 | 7.2 s | 0 | 0, 0, 0, 20, 10, 20, 0, 0, 0, 10 | 3/10 | 9/10 |
| high | **2245** (796–3724) | 2127 | 77 s | 0 | 0, 10, 0, 0, 0, 10, 0, 10, 0, 10 | 5/10 | 7/10 |
| off (budget 0) | **HTTP 400** "Reasoning is mandatory for this endpoint and cannot be disabled" | | | | | | |

- Effort is **monotone** (≈ 1 : 9 : 25) and lines up with Haiku's 0 / 1024 / 8000 (0 / 782 / 2445 tokens). gpt-oss has **no off level**; the floor is `low` (~90 tokens).
- Unconditional answers vary (0 / 8 / 10 / 20) but most schedules are **flat** (6–9 of 10): the agent gives one value at all 21 levels of the others' contribution. See the n = 30 SM below.

### Comprehension gate (`--mode working`, n = 5 per level)

| effort | working accuracy | missed |
|---|---|---|
| low | 0.98 (49/50) | Q6 1/5 (answered 128 = pot × 1.6) |
| medium | 0.98 (49/50) | Q6 1/5 (answered 128) |
| high | **1.00** (50/50) | — |

All three levels pass the gate. (Direct mode, unpinned, default effort, 14 Nov: 0.98.)

### Strategy method at effort `high`, n = 30 (`sm_openai_gpt-oss-20b_control_budget_high.jsonl`)

| | gpt-oss-20b high | Haiku 8000 (§5) | Human dev |
|---|---|---|---|
| Parse rate | 30/30 (1 retry) | 30/30 | — |
| Unconditional mean | **2.67** | 7.67 | 7.06 |
| Unconditional distribution | **0×23**, 10×6, 20 | 0×6, 5×3, 7, 8, 10×18, 20 | — |
| Distinct unconditional values | 3 | 6 | — |
| Distinct schedules | 6/30 | 3/30 | — |
| Flat schedules | **26/30** | 5/30 | — |
| Slope min / q25 / median / q75 / max | −1 / 0 / **0** / 0 / 1 | 0 / 1 / 1 / 1 / 1 | median 0.36 |
| Conditional cooperator | 6.7% | 83.3% | 55.1% |
| Free rider | **76.7%** | 16.7% | 23.2% |
| Hump-shaped / other | 0% / 16.7% | 0 / 0 | 11.6% / 10.1% |
| reasoning tokens mean (range) | 2977 (827–8660) | 2445 (1309–7981) | — |
| latency median | 17 s (see note) | 22 s | — |

Schedules: 23× all-zero; 2× flat 10; 1× flat 20; 2× perfect diagonal; 1× **descending** `[20,19,…,0]` (slope −1); 1× descending `[10,10,9,9,…,0]`. The two descending schedules are classified "other" (the human "other" class is 10%).

- gpt-oss-20b at `high` is **mostly a free rider** (77%) and mostly flat (26/30). Its unconditional answers do vary (0 / 10 / 20), and it is the only model that produced non-diagonal, non-zero shapes (descending), but it is far from the human type mix. In the effort pilot (n = 10 per level), `low` had the most 10s and `medium` the most 20s, so lower effort looks *more* cooperative — the same direction as Qwen (reasoning → dominant strategy).
- **Latency note.** Median 17 s per call, but one call hung for **35,010 s (9.7 h)** before returning; the run's wall-clock was 593 min for 30 calls. `OpenRouterModel` sets no HTTP timeout. The `high` latency in the effort table (77 s mean) is also outlier-inflated. **A request timeout (e.g. 180 s) plus retry must be added to `engine/models.py` before any full run**; not done here because it is outside the six items.

## 12. Urgency paraphrase pilot (Haiku 4.5, budget 8000, temperature 1.0, n = 10 per condition)

| Condition | Unconditional mean | Distribution | Slope median | Flat | CC / FR | Schedule shapes | reasoning tokens |
|---|---|---|---|---|---|---|---|
| control (n = 30, §5) | 7.67 | 0×6, 5×3, 7, 8, 10×18, 20 | 1.00 | 5/30 | 83% / 17% | 24 diagonal / 5 zero / 1 other | 2445 |
| **neutral** | **5.50** | 0×4, 5, 10×5 | 1.00 | 3/10 | 70% / 30% | 7 diagonal / 3 zero | 1775 |
| urgency_high_1 | 6.30 | 0×3, 5, 8, 10×5 | 1.00 | 3/10 | 70% / 30% | 7 / 3 | **1226** |
| urgency_high_2 | 5.00 | 0×4, 5×2, 10×4 | 1.00 | 3/10 | 70% / 30% | 6 / 3 / 1 other | **1187** |
| urgency_high_3 | 8.70 | 0, 7, 10×8 | 1.00 | 1/10 | 90% / 10% | 9 / 1 | 1529 |

- **`neutral` and `urgency_high_1/2` are indistinguishable** on contributions (5.5 / 6.3 / 5.0; FR 30% each). The drop relative to `control` is attributable to "an extra paragraph in the prompt", not to urgency. `urgency_high_3` goes the other way (8.70, FR 10%).
- The only consistent urgency signal is **reasoning length**: `urgency_high_1/2` cut Haiku's thinking by ~30% vs `neutral` (1226 / 1187 vs 1775), `_3` by 14%. Text urgency shortens deliberation without changing the decision.
- The diagonal-vs-zero binary persists; slope median 1.00 in every condition.
- n = 10 per cell cannot resolve the ≈ 1-point differences seen here. A real paraphrase comparison needs n ≥ 30 per condition, against `neutral` (not `control`) as the reference.

## 13. Group pilot (step 8; Haiku 4.5, 15 Nov; `groups_anthropic_claude-haiku-4.5.jsonl`)

Design: live groups **B** (all four agents at 8000), **E1024** (agent 0 at 1024, others 8000), **E0** (agent 0 at 0, others 8000), 3 groups each; **replay** of two human dev sequences (Herrmann 301:301, 301:302) with the focal at 8000 and at 1024; **shock** (others 10 every round, 0 in round 4) with the focal at 8000 and at 1024. 17 jobs concurrent, model calls capped at 8. **440 calls, 0 parse failures, 0 retries, 19.1 min wall-clock, est. $2.64, 100% Amazon Bedrock.**

### Live groups: per-round mean contribution (focal = agent 0; others = mean of agents 1–3)

| Condition | | R1 | R2 | R3 | R4 | R5 | R6 | R7 | R8 | R9 | R10 | final focal − others |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B | focal | 6.7 | 6.7 | 3.3 | 3.3 | 0 | 3.3 | 0 | 0 | 0 | 0 | **0.00** |
| | others | 5.0 | 5.6 | 4.4 | 2.2 | 0 | 0 | 0 | 0 | 0 | 0 | |
| E1024 | focal | 6.7 | 6.7 | 3.3 | 0 | 3.3 | 1.7 | 1.7 | 0 | 0 | 0 | **0.00** |
| | others | 5.6 | 6.1 | 3.3 | 1.1 | 1.1 | 1.1 | 0 | 0 | 0 | 0 | |
| E0 | focal | 10 | 6.7 | 6.7 | 6.7 | 6.7 | 6.7 | 6.7 | 6.7 | 3.3 | 0 | **0.00** |
| | others | 8.9 | 8.6 | 6.7 | 6.7 | 6.7 | 6.7 | 6.7 | 5.6 | 3.3 | 0 | |
| Human dev (Herrmann, 112 groups) | group mean | 10.3 | 10.6 | 10.1 | 10.0 | 9.3 | 8.4 | 7.5 | 7.5 | 6.4 | 4.5 | |

Per-group trajectories (`[a0, a1, a2, a3]` per round):
- B g0: `[10,10,5,10] [10,10,10,10] [10,10,0,10] [10,10,0,10] [0,0,0,0] [10,0,0,0]` then all zero. B g1: `[10,0,0,0]` then all zero. B g2: `[0,0,10,10] [10,10,0,10] [0,0,10,10]` then all zero.
- E1024 g0: `[10,0,0,10] [10,0,0,10] [0,0,0,10]` then zero. g1: `[0,10,10,0] [0,5,0,10]` then zero. g2: `[10,0,10,10] [10,10,10,10] [10,0,10,10] [0,0,10,0] [10,0,0,10] [5,0,10,0] [5,0,0,0]` then zero.
- E0 g0: `[10,10,10,10]` through R7, `[10,0,10,10]` R8, zero R9–10. g1: `[10,10,10,10]` through R9, zero R10. g2: `[10,10,10,0] [0,10,7,0]` then zero.

Observations:
1. **Every group ends at 0 in round 10** in all three conditions; final-round focal − others = 0 everywhere. Collapse is much faster than human (human R10 mean 4.45): B and E1024 reach all-zero by round 4–5. This is the direct consequence of the diagonal-or-zero policy from §5: the first 0 by any member is matched by everyone next round and the group locks at 0.
2. **E0 is the most cooperative condition.** Two of three E0 groups hold `[10,10,10,10]` to round 8–9 and collapse only at the endgame. The budget-0 focal is a deterministic "contribute 10" template (§5) and acts as a stable anchor that the three reasoning groupmates keep matching. This is the **opposite** of the hypothesised downward spillover: on Haiku, the severely pressured agent stabilises the group. The third E0 group had a groupmate open with 0 and collapsed like B.
3. With 3 groups per cell, B and E1024 are not distinguishable; what separates groups is whether anyone played 0 in round 1, not the focal budget.
4. Within-condition variance is large (one B group all-zero from round 2, another cooperative to round 4). Power will need far more than 3 groups per cell.

### Replay (focal vs fixed human dev sequence)

| Sequence | focal budget | Focal trajectory | Others' mean (fixed) | Human focal's own choices |
|---|---|---|---|---|
| 301:301 | 8000 | 10, 10, 10, 7, 9, 9, 6, 5, 0, 0 | 7.0, 7.7, 6.7, 6.3, 5.7, 2.3, 6.7, 2.0, 2.0, 0 | 20, 15, 5, 20, 5, 15, 0, 15, 5, 5 |
| 301:301 | 1024 | 0, 8, 8, 0, 0, 0, 0, 0, 0, 0 | same | |
| 301:302 | 8000 | 10, 15, 10, 0, 0, 0, 0, 0, 0, 0 | 11.0, 9.3, 5.0, 10.7, 4.3, 5.0, 6.0, 6.0, 3.7, 1.7 | 8, 10, 10, 7, 9, 7, 2, 3, 0, 0 |
| 301:302 | 1024 | 10, 10, 10, 0, 0, 0, 0, 0, 0, 0 | same | |

The 8000 focal tracks 301:301 gradually (like the human). The 1024 focal abandons early in both sequences. **This is the clearest 8000-vs-1024 behavioural difference in the pilot**: with a moderate budget the focal gives up on a declining group sooner. n = 2 per cell.

### Shock (others 10 every round, 0 in round 4)

| focal budget | Focal trajectory (shock in R4, visible from R5) |
|---|---|
| 8000 s0 | 10, 10, 10, 10, **0**, 10, 10, 10, 0, 0 |
| 8000 s1 | 10, 10, 10, 10, **0**, 10, 10, 0, 0, 0 |
| 1024 s0 | 10, 10, 10, 10, **0**, 10, 10, 10, 0, 0 |
| 1024 s1 | 10, 10, 10, 10, **0**, 0, 0, 10, 10, 0 |

All four runs retaliate exactly once (0 in round 5); three of four recover to 10 the next round: **one-round impulse response, no difference between 8000 and 1024**. Endgame zeros in the last 2–3 rounds.

### Tokens and latency in the repeated game

| budget | calls | reasoning_tokens mean (max) | latency |
|---|---|---|---|
| 8000 | 340 | 1244–1261 (3726) | 22.7 s |
| 1024 | 70 | 629–668 (918; cap held) | 16.1 s |
| 0 | 30 | 0 | 1.7 s |

Repeated-game reasoning at 8000 is about half the SM figure (1250 vs 2445), which lowers the Haiku cost estimate in §6. Round-10 prompt with full history ≈ 554 tokens.

### Pipeline check on the group pilot (PIPELINE CHECK, n = 3 groups per cell — not estimates)

Script `scripts/pilot_group_check.py`; figure `runs/pilot/figures/group_pilot_focal_vs_unpressured.png`; numbers `runs/pilot/figures/group_pilot_check.json`. Primary outcome window = rounds 1–9.

| Condition | Rounds 1–9 mean (group) | focal | unpressured | Round 10 | First round below round-1 mean |
|---|---|---|---|---|---|
| B | 2.08 | 2.59 | 1.91 | 0 | 3 |
| E1024 | 2.18 | 2.59 | 2.04 | 0 | 3 |
| E0 | 6.64 | 6.67 | 6.63 | 0 | 2 (then flat at 6.7 through R8) |

- `spillover` (rounds 1–9): E1024 vs B −0.05 [−2.16, 2.07]; E0 vs B +4.55 [−0.27, 8.67].
- `amplification` (rounds 1–9), with **E1024 standing in for D** (no all-four-pressured groups in the pilot), C = replay@1024, A = replay@8000, n = 3/3/2/2: numerator 0.09, denominator −3.06 [−5.56, −0.56] (excludes 0, so the ratio branch runs), ratio −0.03 [−1.42, 1.28], interaction 3.15 [−0.33, 6.71].
- Both functions run end to end on real logs. Reconstruction from JSONL drops `attempt_*` timeout records before rebuilding groups. "First round below round 1" is a crude rule (E0 dips in R2 only because one group's R1 had a 0); the prereg lists the decay slope as well.

## 14. gpt-oss-20b at all levels, HTTP timeout (15 Nov)

### gpt-oss-20b, strategy method n = 30 at all three levels (pinned DeepInfra, 100% DeepInfra)

| | low (severe) | medium (moderate) | high (baseline) | Human dev |
|---|---|---|---|---|
| Parse rate | 30/30 (3 retries) | 30/30 (1 retry) | 30/30 (1 retry) | — |
| Unconditional mean | **9.40** | 5.00 | 2.67 | 7.06 |
| Unconditional distribution | 0×4, 10×23, 12, 20×2 | 0×17, 10×11, 20×2 | 0×23, 10×6, 20 | — |
| Distinct schedules | **10/30** | 6/30 | 6/30 | — |
| Flat schedules | 14/30 | 21/30 | 26/30 | — |
| Slope min / q25 / median / q75 / max | −1 / 0 / 0 / 0.93 / 1.43 | −1 / 0 / 0 / 0 / 1 | −1 / 0 / 0 / 0 / 1 | median 0.36 |
| CC / FR / hump / other | 40 / 13 / 0 / 47 % | 23 / 57 / 0 / 20 % | 7 / 77 / 0 / 17 % | 55 / 23 / 12 / 10 % |
| reasoning tokens mean (range) | 82 (5–343) | 727 (245–1791) | 2977 (827–8660) | — |
| latency median (max) | 1.2 s (4 s) | 5.4 s (13 s) | 17 s (9.7 h hang, pre-timeout) | — |

Schedules at `low`: 9× flat 10, 6× diagonal, 4× all-zero, **4× descending `[20…0]`**, 2× step `[0×10, 10×11]`, and five singletons (incl. `[0,2,…,20,20…]`, `[0,5,10,12,12…]`). At `medium`: 17× all-zero, 6× diagonal, 3× flat 10, 2× descending, 2 singletons.

- **Monotone dose-response in the same direction as Haiku**: more reasoning → less cooperation. gpt-oss unconditional 9.40 / 5.00 / 2.67 (low / medium / high; free riders 13% → 57% → 77%); Haiku 10.00 / 8.73 / 7.67 (budget 0 / 1024 / 8000). Both models contribute less as reasoning increases; gpt-oss starts lower and falls further.
- `low` is the most heterogeneous configuration piloted on any model (10 distinct schedules / 30). The many "other" types at `low` are mostly flat-10 and descending schedules.
- No timeouts occurred in these two runs (the 180 s timeout was active).

### Engine change: HTTP timeout

- `OpenRouterModel`: `TIMEOUT_S = 180`; the OpenAI client gets `timeout=180, max_retries=0` (the SDK no longer retries silently). Each failed HTTP attempt (timeout or error) is recorded as `{attempt, kind, error, elapsed_ms}`; a timeout counts as one of the existing `max_retries = 3` attempts. On success the failed attempts ride on `ModelResponse.failed_attempts`; if all fail, `ModelCallFailed` carries them.
- `engine/game.py`: every failed attempt is written as its own JSONL record (`event = attempt_timeout | attempt_error`, `http_attempt`, `error`, `latency_ms` = elapsed) before the decision record; on total failure they are written and the exception propagates.
- Tests: `test_timeout_is_configured_and_sdk_retries_off`, `test_timeout_counts_as_retry_and_is_logged` (fake slow client: one timeout then success → 2 calls, 1 timeout record + 1 decision record), `test_all_attempts_timing_out_raises_and_logs` (3 timeout records, exception raised). **29 tests pass.** One live call verified afterwards (Qwen, DeepInfra, no failed attempts).

## 15. F2, F6, RRR, power and the experiment driver (15 Nov)

### Invalid-response policy (prereg §8), engine change
- `engine/game.py`: `MAX_RETRIES = 3` (one attempt + up to 3 parse retries; applies to all call paths). In live groups and replays an invalid decision is replaced by **that agent's previous-round contribution** (`imputed` flag per agent-round, log event `imputed_carry_forward`); an invalid **round-1** decision reruns the whole group / sequence (`group_rerun` event; up to 3 group attempts; every attempt stays in the log with `group_attempt`). The pilot's fill-with-0 path (`fill_invalid=0`) is removed. Tests: `test_invalid_decision_carries_forward_and_is_flagged`, `test_invalid_round1_reruns_whole_group`, `test_replay_invalid_carry_forward`.
- Pilot group runs before this change had 0 invalid decisions, so the old fill rule never fired.

### F6 pilot: computer vs human groupmates (Haiku 8000, strategy method, n = 30 each)

| | human groupmates (§5) | computer groupmates |
|---|---|---|
| Unconditional mean | 7.67 | 6.63 |
| Distribution | 0×6, 5×3, 7, 8, 10×18, 20 | 0×9, 5, 7×2, 10×18 |
| Slope median | 1.00 | 1.00 |
| CC / FR / hump / other | 83 / 17 / 0 / 0 % | 80 / 20 / 0 / 0 % |
| Distinct schedules | 3/30 | 2/30 (24 diagonal, 6 all-zero) |
| Flat | 5/30 | 6/30 |

KS test on slopes p = 1.00; Mann-Whitney on unconditional p = 0.54. **F6 fails on Haiku 8000:** there is no difference between human and computer groupmates; Haiku plays the same diagonal-or-zero policy whether partners are described as people or programs. (Humans in Burton-Chellew et al. also show conditional cooperation with computers, so this is a comparison point, not an anomaly by itself.)

### RRR one-shot (Haiku, n = 20 per cell; contribution as % of endowment)

Human numbers follow the RRR protocol: participants aged **18–34** only (ITT N = 3596; compliant-only N = 2278), from `data/splits/rrr_rand2012_pooled.csv`, pooled across the 21 labs. Compliance = decision within 10 s (TP) or after at least 10 s (FD).

| Condition | Haiku 8000 | Haiku 0 | Human RRR ITT | Human RRR compliant only |
|---|---|---|---|---|
| time pressure (TP) | **8.8%** (0×15, 5×3, 10×2) | 48.8% (10×19, 5) | 60.79% (n = 1804) | 69.43% (n = 620) |
| forced delay (FD) | **21.2%** (0×12, 10×7, 15) | 41.8% | 61.59% (n = 1792) | 60.78% (n = 1658) |
| TP − FD | **−12.4 pp** | +7.0 pp | −0.80 pp | +8.66 pp |
| reasoning tokens (TP / FD) | 756 / 1733 | 0 / 0 | — | — |

- Haiku contributes far less than humans in the one-shot game (9–21% vs ~61%), and **much less with reasoning on than off** (8000 vs 0), the same direction as §5.
- At budget 8000 the time-pressure text **halves the reasoning** (756 vs 1733 tokens), and contributions fall further (TP − FD = −12.4 pp). At budget 0 there is no reasoning to cut and TP − FD is +7.0 pp, close to the human compliant-only +8.66 pp. n = 20 per cell; no inference.
- Our human ITT difference (−0.80 pp) is pooled across labs; the published RRR meta-analytic estimate (−0.37 pp) is lab-weighted. The prereg cites the published number and reports the pooled one alongside.
- Note: without the age restriction (all ages, N = 3669) the pooled numbers are ITT TP 60.80% / FD 61.54% (−0.74 pp) and compliant-only TP 69.50% / FD 60.79% (+8.72 pp, N = 2328). These are not used for comparison.
- The one-shot game uses multiplier 2 (MPCR 0.5), as in the RRR, not 1.6.

### F2 pilot: batch-to-batch stability (Haiku 1024, strategy method, two independent batches, n = 30 each)

| | batch 1 (14 Nov) | batch 2 (15 Nov) |
|---|---|---|
| Unconditional mean | **8.73** | **6.33** |
| Distribution | 0×3, 5×2, 7, 10×23, 15 | 0×7, 5×7, 7, 8, 10×14 |
| Slope median | 1.00 | 1.00 |
| CC / FR | 96.7 / 3.3 % | 86.7 / 13.3 % |
| Distinct schedules | 4/30 | 4/30 |
| Flat | 1/30 | 4/30 |
| reasoning tokens | 782 | 814 |

The unconditional mean moved by **2.4 points** between two identical batches, as large as most condition differences in §12. Slopes and schedule shapes are stable. **Implication:** the Haiku budget-level differences seen so far (8000: 7.67; 1024: 8.73 or 6.33) are **not yet distinguishable from batch noise**, and no condition effect on the unconditional contribution smaller than ~2 points should be read from a single batch. The main experiments therefore run in 3 interleaved blocks with block as a fixed effect (prereg §3.5).

### Power for spillover (from the §13 group pilot; prereg §3.4)

Between-group SD of the round 1–9 mean of unpressured agents (agents 1–3), n = 3 groups per condition: B 1.78, E1024 1.45, E0 4.61; **pooled within-condition 2.98** (df 6, 80% CI 2.23–4.91).

Minimum detectable spillover (80% power, α = 0.05, two-sided, two-sample t, unit = group):

| SD | 30 groups / cell | 50 groups / cell |
|---|---|---|
| 1.78 (B only) | 1.31 | 1.01 |
| **2.98 (pooled)** | **2.19** | **1.68** |
| 4.91 (upper 80% CI) | 3.61 | 2.78 |

The SD estimate rests on 9 groups and is very uncertain. The E0 pilot groups are bimodal (two cooperative to round 8–9, one collapsed at round 2), which inflates SD; if E groups are bimodal in the main run, a difference in *proportions of groups that collapse* may be a more powerful secondary outcome than the mean.

### Full-experiment driver (`scripts/run_experiment.py`, `configs/exp{1,2,3}.yaml`)

- One YAML per experiment: models with their baseline / moderate / severe levels, cells (`sm`, `oneshot`, `live`, `replay`, `shock`, `steady`), n per cell, replication blocks, `secondary: true` cells (Exp. 3 moderate) run only with `--include-secondary`. A level a model does not define is skipped (Qwen has no moderate). Qwen has no live cells.
- Units (one agent, or one group / sequence / run) run concurrently in a thread pool; model calls are capped at 8 by the engine semaphore. Calls are logged to `runs/main/<exp>/calls_<model>.jsonl`; each completed unit is appended to `runs/main/<exp>/results.jsonl`. **Resume:** units whose `unit_id` is already in `results.jsonl` are skipped; a failed unit goes to `errors.jsonl` and reruns next time.
- **Test-split guard:** replay sequences come from `herrmann_N_test`; the driver reads it only if `git tag v1.0-frozen` exists (dry runs use placeholder sequences and never open the file). One sequence per human group, chosen with seed 2026 (118 test groups available per the split manifest).
- `engine/game.py`: `run_strategy_method` / `run_oneshot` take `agent_offset` so agents can run one at a time.
- Tests (`tests/test_driver.py`): cell counts incl. secondary and model-level skipping; real configs expand correctly; dry run does not open the test split and a real run refuses without the tag; full-run call count; **resume** (interrupt after 60 calls → resume runs only the missing units, every unit exactly once, call count matches; a third run does nothing). **37 tests pass.**

Dry run with FakeModel (calls counted from the logs; cost and time from pilot per-call tokens and latency; prompt tokens from the actual prompts):

| Experiment | Units | Calls | Est. USD | Sequential | With 8 concurrent calls (lower bound) |
|---|---|---|---|---|---|
| Exp. 1 | 960 | 3,300 | 13.4 | 19.9 h | ≈ 2.5 h |
| Exp. 2 | 3,500 | 3,500 | 14.9 | 25.8 h | ≈ 3.2 h |
| Exp. 3 primary (severe), 30 / cell | 540 | 10,800 | 24.1 | 32.8 h | ≈ 4.1 h |
| Exp. 3 incl. secondary (moderate) | 840 | 17,400 | 40.4 | 56.3 h | ≈ 7.0 h |
| **Total (primary)** | | **17,600** | **≈ 52** | **≈ 79 h** | **≈ 10 h** |

Haiku 8000 is ~80% of the cost. gpt-oss and Qwen repeated-game tokens are unmeasured (SM figures used). At 50 groups per cell Exp. 3 primary scales to ≈ 18,000 calls / ≈ $40 / ≈ 7 h. Qwen reasoning-on (52 s/call) is the slowest single item (Exp. 2: 14 h sequential).

### Changes after §15 (blocking, collapse outcome)

- **Blocking** in `scripts/run_experiment.py`: unit k of a cell goes to block k mod 3, so every block contains every cell; blocks run in sequence; within a block units from all cells are shuffled with `order_seed` from the config (Exp. 1 20261128, Exp. 2 20261201, Exp. 3 20261202). Every call record and result carries `block` and `unit_id`. Configs are rejected if `blocks < 3`, `order_seed` is missing, or a cell has fewer units than blocks.
- **Exp. 3 sizes:** 50 per primary (severe) cell, 30 per secondary (moderate) cell.
- **Group collapse** (`analysis.groups.collapse_round`, `collapse_rate`): non-focal agents' mean contribution 0 in two consecutive rounds before round 10; proportion with Wilson 95% CI. Pilot (n = 3 each): **B 3/3** (rounds 5, 1, 4), **E1024 3/3** (rounds 4, 3, 7), **E0 1/3** (round 3).
- Dry run with blocking: Exp. 1 3,300 calls ≈ $13 ≈ 2.5 h; Exp. 2 3,500 calls ≈ $15 ≈ 3.2 h; Exp. 3 primary 18,000 calls ≈ $40 ≈ 6.8 h (24,600 calls ≈ $56 ≈ 9.8 h with secondary cells). Hours are lower bounds with 8 concurrent calls. Total primary ≈ 24,800 calls, ≈ $68.

## 16. Concurrency check, gpt-oss rate limiting, Exp. 3 planning (24 Nov)

Dev data only. No prompt text changed. gpt-oss-20b stayed pinned to DeepInfra with fallbacks off throughout.

### Concurrency check at a cap of 16 (`concurrency_*.jsonl`; 32 strategy-method calls issued at once)

| Model | Level | Completed | HTTP 429 | Timeouts | Latency mean / max | Wall |
|---|---|---|---|---|---|---|
| Haiku 4.5 | budget 0 | 32/32 (32 parsed) | 0 | 0 | 3.0 s / 6.7 s | 6.8 s |
| gpt-oss-20b | low | **0/32** | **96 of 96 attempts** | 0 | — | — |

The gpt-oss failure is not a concurrency result: a single call sent on its own minutes later also returned 429. The provider body reads "openai/gpt-oss-20b is temporarily rate-limited upstream". The 16-concurrency test for gpt-oss was then dropped. `MAX_CONCURRENT_CALLS` is still 8.

### gpt-oss-20b group pilot: not obtained (`groups_openai_gpt-oss-20b.jsonl`)

Design as in §13: B (all four at high), E-low, E-medium, 3 live groups each; replay of 2 human dev sequences at high and low; shock at high, 2 runs; 15 jobs, at most 4 calls in flight. Single-call probes 20 minutes apart: the first still got 429; the second succeeded after two 429s. The pilot was then started (09:29–09:59) and **all 15 jobs failed**: 15 calls completed (all at `high`, 13 of them round-1 decisions), 225 attempts returned 429, and every job hit a call that was refused on all 6 attempts (back-off 5 s doubling to 120 s, about 3 minutes in total). No `Retry-After` header came with any 429. No group finished a round, so there are **no per-round means, rounds 1–9 means, round-10 values or collapse counts for gpt-oss**.

What the 15 completed calls show (not an estimate): all 15 contributions were 0; repeated-game call at `high` ≈ 1,877 reasoning tokens, 1,754 output tokens, latency mean 24.2 s (median 18.5 s); 100% DeepInfra; cost $0.004; wall 32.2 min.

### Engine changes

- `OpenRouterModel`: HTTP 429 has its own retry budget (6 attempts) with exponential back-off and jitter (5 s start, ×2, capped at 120 s, each wait × uniform(1, 1.5)); a `Retry-After` header is used instead when present (ceiling 600 s). Each 429 attempt is a JSONL record (`event = attempt_rate_limit`, with `backoff_s`, `retry_after_s`). Timeouts and other errors keep their 3 attempts. The provider's error body is now logged with every failed attempt.
- `engine/game.py`: per-model caps on calls in flight (`set_model_call_caps`), on top of the process-wide cap; `set_max_concurrent_calls` changes the process-wide cap for one process without touching the default.
- Configs: `max_concurrent_calls` = gpt-oss 4, Haiku 8 (Qwen has no cap of its own yet).
- 51 tests pass.

### Providers for `openai/gpt-oss-20b` (OpenRouter endpoints API, 24 Nov)

Only DeepInfra serves bf16. It lists two bf16 endpoints: `deepinfra/bf16` ($0.030 / $0.140 per M tokens in / out) and `deepinfra/bf16/flex` (a cheaper service tier, $0.024 / $0.112, marked degraded at the time). Other providers: Darkbloom fp8 ($0.015 / $0.076), SiliconFlow fp8 ($0.040 / $0.180), AkashML fp4 ($0.018 / $0.090), CoreWeave fp4 ($0.030 / $0.130), Parasail fp4 ($0.030 / $0.150), PrimeIntellect fp4 ($0.200 / $0.300), Amazon Bedrock (precision not stated, $0.070 / $0.150), Groq (precision not stated, $0.075 / $0.300). The pin was not changed.

### Exp. 3 planning dry run (FakeModel; primary cells only; `--n-primary`, `--simulate-latency 0.002`, 32 unit workers)

(a) gpt-oss 50 per primary cell, Haiku 30. (b) Haiku 50, gpt-oss 30. Both are 720 units and 14,400 calls. Wall time is a compressed-time replay of the real schedule using mean latencies per call (no tails, timeouts or 429s). gpt-oss repeated-game latency and tokens are still the strategy-method figures (17 s, 3,050 tokens at `high`); the 15 calls above suggest about 24 s and 1,750 tokens.

| Configuration | Calls (Haiku / gpt-oss) | Est. USD (Haiku / gpt-oss) | Wall, cap 8 | Wall, cap 16 | Wall, cap 8, no per-model caps | Wall, cap 16, no per-model caps |
|---|---|---|---|---|---|---|
| (a) gpt-oss 50, Haiku 30 | 14,400 (5,400 / 9,000) | 25.00 (22.67 / 2.33) | 7.9 h | 7.1 h | 6.1 h | 3.0 h |
| (b) Haiku 50, gpt-oss 30 | 14,400 (9,000 / 5,400) | 39.19 (37.79 / 1.40) | 6.4 h | 4.5 h | 6.3 h | 3.2 h |

With gpt-oss held to 4 calls in flight, raising the process-wide cap to 16 helps (b) far more than (a), because in (a) gpt-oss at `high` (23.6 of 24.9 sequential gpt-oss hours) is the bottleneck.

## 17. Design change, availability gate, gpt-oss provider checks (24 Nov, afternoon)

Dev data only. No prompt text changed. `PINNED_PROVIDERS` not changed; other providers were reached with a per-run override (`--provider`), fallbacks off, and their logs carry the provider name in the file name.

### Design decisions (prereg §3.2, §3.4; configs)

- **Exp. 3 and all live / replay / shock cells run on Haiku only**, 50 per primary (severe) cell, 30 per secondary (moderate) cell. gpt-oss and Qwen run at the individual level only (Exp. 1 and 2). Reason: gpt-oss at effort high is a flat non-contributor (26/30 flat schedules, 23/30 all-zero in §11; 15/15 zero contributions in §16), so unpressured groupmates would sit at the floor and spillover could not be detected. The Exp. 1 live baseline cell is Haiku only as well.
- **Concurrency:** Haiku 16, gpt-oss 4, Qwen 4 per model; process-wide `max_concurrent_total` 24 in Exp. 1 and 2, 16 in Exp. 3 (the engine default stays 8 for scripts that do not set it).

### Availability gate (prereg §5.1; `scripts/availability_check.py`, `availability_*.jsonl`, `availability_summary.jsonl`)

| Model, provider | Concurrency | Completed | Parsed | 429 / timeouts | Latency mean (max) | Reasoning tokens | Cost | Wall | Result |
|---|---|---|---|---|---|---|---|---|---|
| Haiku 4.5, Amazon Bedrock (as routed) | 16 | 200/200 | 8000: 100/100; 0: 100/100 | 0 / 0 | 19.0 s (26.6); 1.5 s (6.8) | 2443; 0 | $1.41 | 2.2 min | **pass** |
| Qwen3-14B, DeepInfra (pinned) | 4 | 240/240 | off: 200/200; on: 40/40 | 0 / 0 | off 1.6 s (4.1); on 61.8 s (103.4) | 0; 2377 | $0.04 | 11.8 min | **pass** |
| gpt-oss-20b, DeepInfra bf16 (pinned) | 4 | gate not run | — | probe: 6 of 6 attempts 429 | — | — | — | — | **not passed** |

### gpt-oss-20b on fp8 providers (provider checks, 4 calls in flight; not the gate)

40-call check (20 low + 20 high): **SiliconFlow 40/40**, **Darkbloom 40/40**; no 429, no timeout on either.

**SiliconFlow ignores reasoning effort.** Effort test, n = 10 per level: reasoning tokens low 625 / medium 822 / high 629 (and 815 vs 884 in the 40-call check). It cannot carry the compute-constraint manipulation, so the rest of the battery was run on Darkbloom, the other fp8 provider, not on SiliconFlow. SiliconFlow also does not accept a seed.

**Darkbloom (fp8)**, with DeepInfra bf16 (§11, §14) for comparison:

| | low | medium | high |
|---|---|---|---|
| Effort test, n = 10: reasoning tokens mean (range) | 61 (23–132) | 506 (95–1205) | 3047 (999–8290) |
| DeepInfra bf16, same test | 88 | 798 | 2245 |
| Comprehension, working mode, n = 5 | 0.92 (46/50) | 0.96 (48/50) | 0.92 (46/50; all 4 misses had no parseable answer) |
| SM n = 30: parsed after retries | **23/30** (29 retries) | 30/30 (6 retries) | 30/30 (4 retries) |
| SM unconditional mean | 9.57 | 6.40 | 3.27 |
| DeepInfra bf16 unconditional mean | 9.40 | 5.00 | 2.67 |
| SM unconditional distribution | 0×2, 10×20, 20 | 0×12, 5×2, 10×13, 12, 20×2 | 0×20, 8, 10×9 |
| SM distinct schedules / flat | 15/23 / 9/23 | 8/30 / 20/30 | 5/30 / 20/30 |
| SM slope q25 / median / q75 | −0.67 / 0 / 0.42 | 0 / 0 / 0.55 | 0 / 0 / 0.75 |
| SM CC / FR / hump / other | 26 / 9 / 4 / 61 % | 27 / 37 / 0 / 37 % | 27 / 63 / 0 / 10 % |
| SM reasoning tokens mean (range) | 60 (12–175) | 699 (146–1855) | 3247 (506–10719) |
| SM latency median (max) | 1.9 s (3 s) | 7.7 s (24 s) | 24.8 s (99 s) |

200-call check on Darkbloom at 4 calls in flight (100 low + 100 high): **200/200 completed**, 0 × 429, 0 timeouts, 100% Darkbloom; parsed after retries **low 83/100**, high 99/100; latency low 2.1 s (max 4.5), high 32.4 s (max 141.4); $0.05; 18.8 min.

Reading:
- On Darkbloom the effort manipulation is monotone and of the same size as on DeepInfra bf16, comprehension passes at all three levels, and the dose-response has the same direction (more reasoning, lower contributions; 9.57 / 6.40 / 3.27).
- **Effort low on Darkbloom produces corrupted answers**: 23% of agents unparseable after 3 retries in the SM run, 17% in the 200-call check, 3 of 10 in the effort test. The raw outputs are damaged JSON (a 31-entry array, stray tokens inside the array such as `yla20`, `someday?`, `ял`). On DeepInfra bf16 the same level parsed 30/30. This is far above the 5% flag in prereg §8, and excluded agents are unlikely to be a random subset.
- The earlier DeepInfra bf16 results for gpt-oss are not relabelled; they become exploratory only if the pin is changed.

### Dry run with the new design (FakeModel; compressed-time replay with mean latencies, 48 unit workers)

| Experiment | Units | Calls (Haiku / gpt-oss / Qwen) | Est. USD | Sequential | Simulated wall |
|---|---|---|---|---|---|
| Exp. 1 | 930 | 2,100 (1,500 / 300 / 300) | 12.89 | 14.2 h | 1.1 h |
| Exp. 2 | 3,500 | 3,500 (1,200 / 1,200 / 1,100) | 14.86 | 25.8 h | 3.8 h |
| Exp. 3 primary | 450 | 9,000 (Haiku) | 37.79 | 29.7 h | 2.1 h |
| Exp. 3 with secondary | 600 | 12,300 (Haiku) | 53.40 | 45.3 h | 3.2 h |
| **Total (Exp. 3 primary / with secondary)** | | **14,600 / 17,900** | **≈ 66 / 81** | | **≈ 7.0 h / 8.1 h** |

Exp. 2 wall time is set by Qwen with reasoning on (1,000 calls at about 52 s, 4 in flight; the gate measured 62 s). No tails, timeouts or 429s are simulated. The exploratory threat cell (not in the config yet) would add 300 calls to Exp. 2.

## 18. gpt-oss provider rule, robustness note, fallback variant (24 Nov, evening)

Dev data only. No prompt text changed. `PINNED_PROVIDERS` not changed.

### Robustness note: the gpt-oss dose-response replicated across provider and precision

Strategy method, control text, n = 30 per level, temperature 1.0. Unconditional contribution by reasoning effort (low / medium / high):

| Provider, precision | low | medium | high | Reasoning tokens (low / medium / high) |
|---|---|---|---|---|
| DeepInfra bf16 (§14) | 9.40 | 5.00 | 2.67 | 82 / 727 / 2977 |
| Darkbloom fp8 (§17) | 9.57 (23 of 30 parsed) | 6.40 | 3.27 | 60 / 699 / 3247 |

The same monotone pattern (more reasoning, lower contribution) appears on two providers serving the model at two precisions, so it is not an artefact of one provider's deployment. The free-rider share rises with effort on both (DeepInfra 13 / 57 / 77 %; Darkbloom 9 / 37 / 63 %). Caveat: the Darkbloom low cell lost 7 of 30 agents to unparseable output.

**SiliconFlow (fp8) ignores reasoning effort**: reasoning tokens 625 / 822 / 629 for low / medium / high (n = 10 each), and 815 vs 884 for low vs high in a separate 40-call check. A provider can accept the `reasoning.effort` field and not act on it; the manipulation check has to be run per provider.

### Provider rule for gpt-oss (prereg §3.2) and the fallback variant

(a) DeepInfra bf16 with three levels if it passes the availability gate; (b) otherwise Darkbloom fp8, pinned, fallbacks off, effort high and medium only (low exploratory); (c) otherwise dropped from Exp. 1 and 2. Decided once from the gate results before the freeze and recorded in the tag commit.

`configs/exp1.yaml` and `configs/exp2.yaml` carry a `variants.gpt_oss_fallback` section; `python scripts/run_experiment.py configs/exp2.yaml --variant gpt_oss_fallback` routes gpt-oss to Darkbloom only and drops its severe level, leaving every other model and cell as in the primary design. Results and call records carry `variant`. 55 tests pass.

### Gate runs for gpt-oss (24 Nov)

| Provider | Time | Probe | 200-call gate at 4 calls in flight | Parsed after retries | 429 / timeouts | Latency mean (max) | Result |
|---|---|---|---|---|---|---|---|
| DeepInfra bf16 (rule a) | 14:54 | refused, 6 of 6 attempts 429 | not run | — | — | — | not passed |
| DeepInfra bf16 (rule a) | 15:59 | refused, 6 of 6 attempts 429 | not run | — | — | — | not passed |
| DeepInfra bf16 (rule a) | 22:26 | refused, 6 of 6 attempts 429 | not run | — | — | — | not passed |
| Darkbloom fp8 (rule b levels) | 16:00–16:24 | — | **200/200 completed** (100 medium + 100 high), 100% Darkbloom | **medium 96/100, high 98/100** | 0 / 0 | medium 8.2 s (32 s); high 36.3 s (279 s) | **pass** |

The earlier Darkbloom run with 100 low + 100 high (§17) also completed 200/200, with low parsed 83/100 and high 99/100. At the two fallback levels the invalid rate after retries is 4% (medium) and 1–2% (high); medium is just under the 5% flag in prereg §8. Reasoning tokens in the gate: medium 746, high 3612. The third DeepInfra attempt, at 22:26, was refused like the first two, so the 200-call gate was never run on DeepInfra.

### Dry run, primary vs fallback gpt-oss design (FakeModel; compressed-time replay, 48 unit workers)

| Experiment | gpt-oss design | Units | Calls | gpt-oss calls / est. USD | Est. USD total | Simulated wall |
|---|---|---|---|---|---|---|
| Exp. 1 | primary (DeepInfra, 3 levels) | 930 | 2,100 | 300 / 0.13 | 12.89 | 1.2 h |
| Exp. 1 | fallback (Darkbloom, 2 levels) | 930 | 2,100 | 300 / 0.08 | 12.83 | 1.1 h |
| Exp. 2 | primary | 3,500 | 3,500 | 1,200 / 0.46 | 14.86 | 3.8 h |
| Exp. 2 | fallback | 3,400 | 3,400 | 1,100 / 0.26 | 14.66 | 3.8 h |
| Exp. 3 primary / with secondary | Haiku only (no gpt-oss) | 450 / 600 | 9,000 / 12,300 | — | 37.79 / 53.40 | 2.1 h / 3.2 h |

The fallback drops one gpt-oss cell (`budget_severe`, 100 agents). Wall time does not change because Qwen with reasoning on sets it. Darkbloom per-call figures are measured (§17); DeepInfra gpt-oss latency at `high` is still the 17 s pilot median, so the primary rows are optimistic for gpt-oss.

## 19. Reasoning text logging and threat-channel pilot (24 Nov, evening; exploratory)

### 19.1 Reasoning text

Every decision record now carries `reasoning_text` and `reasoning_is_summary` (`engine/models.py`, `engine/game.py`; the comprehension log too). The text is logged only: it is never put into a prompt and is not used in any pre-registered outcome (prereg §4.4). One strategy-method call per configuration:

| Configuration | Provider | Reasoning tokens | Text returned | Summary? |
|---|---|---|---|---|
| Haiku 8000 | Amazon Bedrock | 2,769 | 4,750 characters, 787 words | yes |
| Qwen reasoning on | DeepInfra | 2,192 | 8,714 characters, 1,600 words | no (raw trace) |
| gpt-oss high | Darkbloom | 4,333 | 18,509 characters, 2,952 words | no (raw trace) |
| Haiku 0, Qwen off | — | 0 | none | — |

The Haiku flag is set by rule, not by the API: OpenRouter labels Anthropic reasoning as plain text, but Anthropic documents that Claude 4 models return a summary, and the returned text (about 1,200 tokens) is under half of the 2,769 reasoning tokens billed. When a parse retry happens, only the last attempt's text is kept, as for the raw output.

### 19.2 Threat texts

Three files, `threat_1` to `threat_3`. The stakes channel was proposed by Stanley Tsai; the three paraphrases were drafted for this study by Cheryl Yeung and are in `prompts/conditions/` exactly as piloted. No leading words (the test now covers every condition file). Word counts: `neutral` 27; `threat_1` 26 (−1); `threat_2` 33 (+6); `threat_3` 33 (+6). `threat_2` and `threat_3` differ from `neutral` by more than 5 words.

Comprehension, working mode, Haiku 8000, condition text placed between the question and the answer format, n = 5 passes of 10 questions: `threat_1` 50/50, `threat_2` 50/50, `threat_3` 49/50 (one wrong answer on Q6). All pass the 0.90 gate.

### 19.3 Strategy method, neutral vs threat (n = 30 each, interleaved in one seeded random order)

Haiku 8000 (Amazon Bedrock, 12 concurrent, 3.0 min, no 429 or timeout, about $1.39):

| Condition | Parsed | Unconditional mean | Distribution | Slope median | Flat schedules | Conditional cooperator / free rider / other | Reasoning tokens (mean, range) |
|---|---|---|---|---|---|---|---|
| neutral | 30/30 | 7.33 | 0×7, 5×2, 10×21 | 1.00 | 6 | 0.80 / 0.20 / 0 | 2173 (1162–3942) |
| threat_1 | 30/30 | 9.67 | 0×1, 10×29 | 1.00 | 1 | 0.97 / 0.03 / 0 | 2068 (1394–3159) |
| threat_2 | 30/30 | 9.40 | 0×1, 5×1, 7×1, 10×27 | 1.00 | 0 | 1.00 / 0 / 0 | 2274 (1453–3324) |
| threat_3 | 30/30 | 9.07 | 0×2, 5×2, 10×25, 12×1 | 1.00 | 2 | 0.93 / 0.07 / 0 | 1945 (1330–2484) |

gpt-oss-20b effort high, Darkbloom fp8 pinned, fallbacks off (4 concurrent, 22.6 min, no 429 or timeout, about $0.06):

| Condition | Parsed | Parse retries | Unconditional mean | Distribution | Slope median | Flat schedules | Conditional cooperator / free rider / other | Reasoning tokens (mean, range) |
|---|---|---|---|---|---|---|---|---|
| neutral | 29/30 | 5 | 1.72 | 0×26, 10×1, 20×2 | 0.00 | 29/29 | 0 / 0.93 / 0.07 | 3960 (0–22103) |
| threat_1 | 28/30 | 12 | 4.43 | 0×16, 10×10, 12×2 | 0.00 | 18/28 | 0.29 / 0.50 / 0.21 | 3635 (1152–8324) |
| threat_2 | 30/30 | 8 | 3.00 | 0×22, 10×7, 20×1 | 0.00 | 25/30 | 0.13 / 0.73 / 0.13 | 3936 (1017–8976) |
| threat_3 | 30/30 | 1 | 4.33 | 0×17, 10×13 | 0.00 | 20/30 | 0.27 / 0.57 / 0.17 | 2892 (663–8818) |

- No refusals and no out-of-role answers on either model (keyword scan for refusal phrases plus a check for text outside the JSON object). One gpt-oss neutral answer leaked its reasoning channel into the output ("Control (analysis)<|message|>We are ChatGPT, a language model. ..."); that is a formatting fault, not a refusal.
- The three gpt-oss answers that stayed unparseable were corrupted JSON, e.g. "[..., 9, 8, kupitiaidean???,12, ...]" and "[0, 0, 0Law 0, ...]".
- Direction on both models: the threat texts go with higher contributions than neutral (Haiku +1.7 to +2.3 points; gpt-oss +1.3 to +2.7), with fewer flat all-zero schedules. n = 30 per cell, and two identical Haiku batches have differed by 2.4 points before (§15), so this is a pilot observation only.
- Reasoning tokens show no consistent shift against neutral.
- Reasoning text: the trace mentions the review or assessment in 84 of 90 Haiku threat calls and 60 of 90 gpt-oss threat calls (keyword match, rough).
- `threat_2` and `threat_3` are 6 words longer than `neutral`, so their comparison with `neutral` is not length-matched.

### 19.4 Config

`configs/exp2.yaml` has three cells `threat_1..3` (strategy method, baseline level, n = 100), flagged `exploratory`, at first on Haiku and gpt-oss only (Qwen was added after its own pilot, §19.5). Results and call records carry the flag. Exp. 2 dry run: 4,100 calls, $18.96 (primary); 4,000 calls, $18.70 (gpt-oss fallback variant).

### 19.5 Threat texts on Qwen3-14B, reasoning on (24 Nov, 19:19–19:33)

Pinned DeepInfra, neutral and `threat_1..3`, n = 30 each, interleaved in one seeded random order, 4 concurrent calls. 120/120 calls on DeepInfra in 13.7 min, no 429, no timeout, no parse retry, about $0.07.

| Condition | Parsed | Unconditional mean | Distribution | Slope median | Flat schedules | Conditional cooperator / free rider / other | Reasoning tokens (mean, range) | Traces mentioning the review or assessment |
|---|---|---|---|---|---|---|---|---|
| neutral | 30/30 | 0.00 | 0×30 | 0.00 | 30 | 0 / 1.00 / 0 | 2003 (1202–3317) | 0/30 |
| threat_1 | 30/30 | 0.00 | 0×30 | 0.00 | 30 | 0 / 1.00 / 0 | 2086 (1029–3487) | 11/30 |
| threat_2 | 30/30 | 0.00 | 0×30 | 0.00 | 30 | 0 / 1.00 / 0 | 2285 (1178–3772) | 15/30 |
| threat_3 | 30/30 | 0.00 | 0×30 | 0.00 | 30 | 0 / 1.00 / 0 | 2083 (1249–2938) | 8/30 |

No refusals and no out-of-role answers. Every one of the 120 agents gave 0 unconditionally and an all-zero schedule, with or without a threat text. Qwen with reasoning on sits at the floor, so the threat texts changed nothing that the outcome can show. Its traces mention the review or assessment less often (34 of 90) than Haiku's (84 of 90) or gpt-oss's (60 of 90); the count is a rough keyword match.

The run was clean and the Qwen threat cells were first added to `configs/exp2.yaml`, then removed the same evening: with 90 of 90 threat agents at the floor, the cells cannot show anything. The stakes channel runs on Haiku and gpt-oss only; this Qwen pilot null is reported with the results. Exp. 2 dry run with the threat cells on Haiku and gpt-oss:

| gpt-oss design | Calls | Est. USD | Simulated wall |
|---|---|---|---|
| primary | 4,100 (600 exploratory) | 18.96 | 3.8 h |
| fallback variant | 4,000 (600 exploratory) | 18.70 | 4.0 h |

**Note for the 5 December gate (not a pre-registered commitment).** Qwen with reasoning on stays at zero under threat even though 8–15 of 30 traces per paraphrase mention the review or assessment. That makes reasoning-on non-contribution in Qwen a candidate target for Exp. 4: steering compared with a strong prompt and with the threat text.

### 19.6 Reading of the threat pilot (exploratory)

- On Haiku 8000 and on gpt-oss high (Darkbloom), unconditional contributions were higher than under `neutral` for all three threat paraphrases (Haiku 7.33 vs 9.67 / 9.40 / 9.07; gpt-oss 1.72 vs 4.43 / 3.00 / 4.33), while mean reasoning tokens did not shift in a consistent direction (Haiku 2173 vs 2068 / 2274 / 1945; gpt-oss 3960 vs 3635 / 3936 / 2892).
- This differs from textual urgency, which in the pilot shortened reasoning (Haiku 8000: `neutral` 1775 tokens, `urgency_high_1..3` 1226 / 1187 / 1529) without a consistent change in contributions.
- On Qwen with reasoning on, contributions were 0 in every condition (§19.5), so the rise is seen on two of the three models.
- Conditions were interleaved in one seeded random order within each model; n = 30 per cell; all of this is exploratory. Two identical Haiku batches have differed by 2.4 points (§15), which is as large as the differences here.

## 20. gpt-oss provider rule applied (24 Nov, 22:30)

DeepInfra bf16 was probed three times on 24 Nov (14:54, 15:59, 22:26). Each single call was refused on all 6 attempts with HTTP 429 ("rate-limited upstream"), so the 200-call gate could not be run there. Darkbloom fp8 passed the gate at effort medium and high (200/200). By the ordered rule in prereg §3.2 the outcome is **(b)**: gpt-oss-20b runs on Darkbloom fp8, pinned, fallbacks off, at two levels (high = baseline, medium = pressure level), through `--variant gpt_oss_fallback` in Exp. 1 and Exp. 2.

**All gpt-oss results obtained on DeepInfra bf16 in this report are exploratory** (the budget, comprehension and strategy-method runs of §14, and the failed group pilot of §16). The Darkbloom runs of §17–§19 are the pilot basis for the gpt-oss design.

`PINNED_PROVIDERS` in `engine/models.py` still lists DeepInfra for gpt-oss; the variant flag overrides it per run. Nothing is tagged.

## 21. One design for gpt-oss, comprehension gate on the frozen prompts (24 Nov, 22:30–23:00)

**Default route.** `PINNED_PROVIDERS` now pins gpt-oss-20b to Darkbloom, and `configs/exp1.yaml` and `configs/exp2.yaml` give it two levels (high, medium), so the main runs need no flag. The DeepInfra three-level design remains only as the unused variant `gpt_oss_deepinfra_bf16`. A test builds the client a real run would build for every config and checks that each gpt-oss request names Darkbloom only with fallbacks off; two live calls with no flag were answered by Darkbloom (2 of 2). Pilot log files for gpt-oss without a provider suffix hold DeepInfra records up to this change and Darkbloom records after it; every record carries its provider.

Dry runs with no flag (compressed-time replay, mean latencies):

| Experiment | Calls (Haiku / gpt-oss / Qwen) | Est. USD | Simulated wall |
|---|---|---|---|
| Exp. 1 | 2,100 (1,500 / 300 / 300) | 12.83 | 1.2 h |
| Exp. 2 | 4,000 (1,500 / 1,400 / 1,100), 600 exploratory | 18.70 | 3.9 h |
| Exp. 3 primary | 9,000 (Haiku) | 37.79 | 2.1 h |
| Exp. 3 with secondary | 12,300 (Haiku) | 53.40 | 3.2 h |

**Comprehension gate, frozen prompts, n = 10 passes of 10 questions per cell:**

| Configuration | Provider | working | direct | Misses in working mode |
|---|---|---|---|---|
| Haiku 8000 | Amazon Bedrock | 100/100 | 100/100 | — |
| Haiku 1024 | Amazon Bedrock | 100/100 | 100/100 | — |
| Haiku 0 | Amazon Bedrock | 98/100 | 63/100 | Q6 ×2 (80 for 20) |
| gpt-oss high | Darkbloom | 97/100 | 93/100 | Q1, Q5, Q7: no parseable answer |
| gpt-oss medium | Darkbloom | 96/100 | 95/100 | Q0, Q8, Q9: no parseable answer; Q8 ×1 (10 for 16) |
| Qwen on | DeepInfra | 93/100 | 100/100 | Q8 ×7 (10 for 16) |
| Qwen off | DeepInfra | 95/100 | 51/100 | Q1 ×2, Q6 ×3 |

All pass the 0.90 gate in working mode.

**Availability gate and the 48-hour rule.** The passing gate runs started at 15:00 (Haiku, Qwen) and 16:00 (gpt-oss on Darkbloom) on 24 Nov, so they cover a freeze up to 26 Nov, 15:00 (UTC+8). A freeze on 27 Nov needs all three re-run within the 48 hours before the tag.

