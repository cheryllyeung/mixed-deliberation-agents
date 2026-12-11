# Deviations from the pre-registration

The pre-registration (`prereg.md`) is binding from the git tag `v1.0-frozen` (24 Nov 2026, commit `dd9b5b1`).
Every deviation after the tag is recorded here with its date, reason and expected impact, as §11 requires.
The pre-registered analysis is still reported in every case. The tag is never moved.

Entries marked "bug fix" do not change what the model sees or how outcomes are computed; under §11 they are
logged here but are not deviations from the analysis plan.

Entries marked "administrative" record a change to where the project is kept. They are not deviations from the
analysis plan.

---

## D1. Exp. 1 interrupted by the API key's spending limit; 70 units to be run on resume

**Date.** 25 Nov 2026.

**What happened.** Exp. 1 stopped at 860 of 930 units when the API key hit its spending limit (HTTP 402) during
block 2, at about 00:54 (UTC+8). Not completed:

- 68 Haiku units in block 2: 48 `sm_human`, 13 `sm_computer`, 7 `live_B` groups.
- 2 gpt-oss units, one in block 0 (`sm_computer`) and one in block 1 (`sm_human`): Darkbloom returned HTTP 429
  on all 6 attempts.

The run was started at 23:59 on 24 Nov and its pass ended at 01:05 on 25 Nov. Blocks 0 and 1 were complete
except for the two gpt-oss units. gpt-oss and Qwen completed block 2 (99 units each); Haiku completed 41 of
its 109 block-2 units.

**What we will do.** Once credits are available, the same command is run again, so that only the 70 undone
units run. They keep their original block label and are also marked with a resumed flag (`resumed: true` on
the result record and on every call record of the unit) and their timestamps (`ts`, `pass_started_ts`). Two
live groups that had played part of a game (8 and 4 completed calls) restart from round 1; their partial calls
stay in the call log and are not used. The resume date will be added to this entry when it happens.

**Resume date.** 25 Nov 2026, 15:25 (UTC+8), after the API key's spending limit was raised to 50 USD. The same
command (`python scripts/run_experiment.py configs/exp1.yaml`) was run again.

**Timing of the decision.** The decision to resume was made before any outcome value from Exp. 1 was
inspected. Up to that point only operational counts had been read: units and calls completed, validity and
imputation flags, providers, retries, token counts and failure events.

**How this departs from the pre-registration.** §3.5 says blocks run one after another, so that each block is
one stretch of time. The 68 resumed Haiku units carry the label of block 2 but run in a later, separate stretch
than the other 41 Haiku units of that block; the 2 gpt-oss units run outside blocks 0 and 1.

**Expected impact.**

- The Exp. 1 baseline is not the control for any Exp. 2 or Exp. 3 contrast (§4.1), so no confirmatory
  hypothesis is affected.
- F6 (human- vs computer-framed groupmates, Exp. 1) is affected, because the resumed units are unbalanced
  across framings: 48 `sm_human` against 13 `sm_computer` on Haiku.
- The Exp. 1 Haiku live groups (individual-to-group prediction, §4.3) have 7 of 30 groups in the resumed
  stretch.

**Sensitivity analyses added.** The pre-registered analysis is still the one reported as primary.

- (a) Exp. 1 Haiku results with and without the resumed units.
- (b) F6 on blocks 0 and 1 only, alongside the pre-registered F6 on all blocks.

---

## D2. Bug fix: stop the whole run on HTTP 402; preflight call before each block; resumed flag

**Date.** 25 Nov 2026. **Kind.** Bug fix (§11): it does not change what the model sees in any experimental
call, and it does not change how any outcome is computed.

**Reason.** In D1 the driver kept running after the first HTTP 402. Haiku calls were refused while the cheaper
gpt-oss and Qwen calls still went through, so one model fell out of a block that the others completed, and 267
refused attempts were made.

**Change.**

- `engine/models.py`: HTTP 402 is not retried. It raises `InsufficientCredits`, and the attempt is logged as
  `event = attempt_payment`.
- `scripts/run_experiment.py`: on any HTTP 402 the driver stops the whole run at once, for all models. No
  further call is sent. Units that had not finished stay undone and are run on resume. `errors.jsonl` gets a
  `run_aborted` line and the command exits with a non-zero status.
- Preflight: before each block starts, the driver makes one minimal call per model that has units in the block.
  If any returns HTTP 402 the run stops before the block begins. Other preflight failures are logged and do not
  stop the run. Preflight calls are logged in full to `runs/main/<exp>/preflight.jsonl`. A dry run makes no
  preflight call.
- Resumed flag: a pass that starts with results already on disk writes `resumed: true` and `pass_started_ts`
  on every result it adds, and `resumed: true` on every call record of those units. Units keep their original
  block label.

**New prompt text (not experimental).** The preflight call uses a new fixed text: system "This is a connection
check.", user "Reply with the single word: ready". It contains none of the leading words. It is sent as its
own call at the model's baseline reasoning level and is never part of any experimental prompt; no agent in any
experiment sees it, and its answer is not parsed or used. No file under `prompts/` was changed.

**Expected impact.** None on outcomes. Each block adds one call per model (at most 9 calls per experiment).
The preflight calls reach the same providers as the experiment a few seconds before each block.

**Tests.** `tests/test_driver.py`, with a mocked client and no API call: a 402 is not retried; one 402 stops
both models and every later block; a 402 in the preflight stops the run before any experimental prompt is
sent; the preflight runs once per model per block; resumed units carry the flag and keep their block.

---

## D3. Exp. 2 interrupted during block 1 when the driver process was killed; 2,167 units to be run on resume

**Date.** 25 Nov 2026.

**What happened.** Exp. 2 stopped at 17:07 (UTC+8) at 1,833 of 4,000 units, during block 1, because the driver
process was killed when the editor window reloaded (the run had been started from the editor's terminal). There
was no HTTP 402 and there is no abort record in `errors.jsonl`. The run was started at 15:33.

- Block 0 is complete except 11 gpt-oss units, which failed on Darkbloom HTTP 429 on all 6 attempts between
  16:20 and 16:23: `budget_moderate` 3 and 36, `neutral` 51, `rrr_forced_delay` 12 and 90, `threat_1` 84,
  `threat_3` 6 and 39, `urgency_high_1` 75, `urgency_low_1` 12, `urgency_low_2` 3.
- Block 1 (started 16:46) has 484 of 1,320 units done: Haiku 179 of 495, gpt-oss 175 of 462, Qwen 130 of 363.
- Block 2 has not started.

**What we will do.** The same command (`python scripts/run_experiment.py configs/exp2.yaml`) is run again,
detached from the editor, so that only the 2,167 undone units run. Units keep their original block label and
carry the resumed flag (`resumed: true` on the result record and on every call record of the unit) and their
timestamps (`ts`, `pass_started_ts`). The 11 gpt-oss units of block 0 are retried in this pass, outside block 0.
**Resume date.** 25 Nov 2026, 17:18 (UTC+8), started with `nohup` and `caffeinate -i`, detached from the editor.

**Timing of the decision.** The decision to resume was made before any outcome value from Exp. 2 was
inspected. Up to that point only operational records had been read: unit ids, block labels, timestamps, units
and calls completed, validity flags, providers, retries, token counts and failure events.

**How this departs from the pre-registration.** §3.5 says blocks run one after another, so that each block is
one stretch of time. Block 1 now consists of two stretches, before and after the stop, and the 11 retried
gpt-oss units carry the label of block 0 but run outside it.

**Hypotheses touched.** H1a, H1b and H1c (all three models), and the exploratory stakes (threat) contrasts
(Haiku and gpt-oss). Every Exp. 2 contrast uses block 1. Exp. 1 and Exp. 3 are not affected.

**Block 1 at the stop, per model and cell** (from unit ids and timestamps only; 33 units planned per cell;
done before the stop / remaining for the resumed stretch):

| Cell | Haiku | gpt-oss | Qwen |
|---|---|---|---|
| `control` (control for the compute-constraint contrasts) | 14 / 19 | 10 / 23 | 17 / 16 |
| `budget_moderate` | 17 / 16 | 17 / 16 | no cell |
| `budget_severe` | 10 / 23 | no cell | 7 / 26 |
| `neutral` (control for the text contrasts) | 8 / 25 | 14 / 19 | 10 / 23 |
| `urgency_low_1` | 11 / 22 | 12 / 21 | 13 / 20 |
| `urgency_low_2` | 10 / 23 | 8 / 25 | 11 / 22 |
| `urgency_low_3` | 11 / 22 | 10 / 23 | 10 / 23 |
| `urgency_high_1` | 13 / 20 | 10 / 23 | 16 / 17 |
| `urgency_high_2` | 8 / 25 | 17 / 16 | 7 / 26 |
| `urgency_high_3` | 11 / 22 | 11 / 22 | 14 / 19 |
| `threat_1` (exploratory) | 11 / 22 | 11 / 22 | no cell |
| `threat_2` (exploratory) | 14 / 19 | 14 / 19 | no cell |
| `threat_3` (exploratory) | 11 / 22 | 14 / 19 | no cell |
| `rrr_forced_delay` (control for the one-shot contrast) | 18 / 15 | 11 / 22 | 11 / 22 |
| `rrr_time_pressure` | 12 / 21 | 16 / 17 | 14 / 19 |
| All cells | 179 / 316 (36% done) | 175 / 287 (38% done) | 130 / 233 (36% done) |

Within a block the units of all cells run in one random order (§3.5), so the stop fell at a point that does
not depend on the cell. The split is therefore not the same in every cell: the share done before the stop
ranges from 21% to 55% across cells (7 to 18 of 33 units). Treatment and control cells were not split in equal
proportions in every contrast. The largest gaps between a cell and its own control are: Qwen `budget_severe`
7 of 33 against `control` 17 of 33; Haiku `rrr_time_pressure` 12 against `rrr_forced_delay` 18; Haiku
`threat_2` 14 against `neutral` 8; gpt-oss `budget_moderate` 17 against `control` 10; Qwen `urgency_high_1`
16 against `neutral` 10. A difference between the two stretches of block 1 could therefore enter these
contrasts, which is what sensitivity analysis (a) addresses.

**Sensitivity analyses added.** The pre-registered analysis is still the one reported as primary. These are
reported alongside it.

- (a) Every Exp. 2 contrast re-estimated with block 1 split into two strata, before and after the stop, so 4
  strata in total.
  **Superseded on 26 Nov 2026 by D4 (a)**, which covers both stops with 5 strata. The 4-strata version is not
  reported. This was decided before any Exp. 2 outcome value was inspected.
- (b) Every Exp. 2 contrast re-estimated without block 1.
- (c) The gpt-oss contrasts with and without the 11 retried units.

A confirmatory result is described as robust only if its sign and CI verdict agree across the pre-registered
analysis and (a). From 26 Nov 2026 "(a)" here means the 5-strata version in D4.

---

## D4. Exp. 2 resume lost its network connection during block 2; 733 units to be run on a second resume

**Date.** 26 Nov 2026.

**What happened.** The Exp. 2 resume started on 25 Nov at 17:18 (UTC+8) (D3) lost its network connection
between 18:37 and 18:40. All 733 units not yet run failed with `APIConnectionError` after 3 retries each, and
the pass ended normally at 18:40 (no HTTP 402, no abort record). The stop is at 3,267 of 4,000 units.

- Blocks 0 and 1 are complete. The 11 gpt-oss units of block 0 that D3 left to be retried were completed in
  that pass.
- Block 2 started at 18:07; its last completed unit is at 18:34. It has 587 of 1,320 units done: Haiku 233 of
  495, gpt-oss 195 of 462, Qwen 159 of 363.
- All 733 undone units are in block 2: Haiku 262, gpt-oss 267, Qwen 204.

**What we do.** The same command (`python scripts/run_experiment.py configs/exp2.yaml`) is run again on
26 Nov, detached with `nohup` and `caffeinate -i`, so that only the 733 undone units run. They keep their
original block label and carry the resumed flag (`resumed: true` on the result record and on every call record
of the unit) and their timestamps (`ts`, `pass_started_ts`). Block 2 is therefore split by a gap of about 15
hours. The two stretches of block 2 are told apart by `pass_started_ts`, because the units of the first stretch
also carry `resumed: true` (they ran in the D3 resume). The safeguard in D5 is in place before this resume.

**Resume date.** 26 Nov 2026, 10:16 (UTC+8), started with `nohup` and `caffeinate -i`, detached from the editor.

**Timing of the decision.** The decision to resume was made before any outcome value from Exp. 2 was
inspected. Up to that point only operational records had been read: unit ids, block labels, timestamps, units
and calls completed, validity flags, providers, retries, token counts and failure events.

**How this departs from the pre-registration.** §3.5 says blocks run one after another, so that each block is
one stretch of time. Block 2 now consists of two stretches, before and after the stop, about 15 hours apart.
With D3, two of the three blocks of Exp. 2 are split.

**Hypotheses touched.** H1a, H1b and H1c (all three models), and the exploratory stakes (threat) contrasts
(Haiku and gpt-oss). Every Exp. 2 contrast uses block 2. Exp. 1 and Exp. 3 are not affected.

**Block 2 at the stop, per model and cell** (from unit ids and timestamps only; 33 units planned per cell;
done before the stop / remaining for the resumed stretch):

| Cell | Haiku | gpt-oss | Qwen |
|---|---|---|---|
| `control` (control for the compute-constraint contrasts) | 15 / 18 | 18 / 15 | 15 / 18 |
| `budget_moderate` | 13 / 20 | 10 / 23 | no cell |
| `budget_severe` | 9 / 24 | no cell | 16 / 17 |
| `neutral` (control for the text contrasts) | 18 / 15 | 17 / 16 | 15 / 18 |
| `urgency_low_1` | 13 / 20 | 13 / 20 | 13 / 20 |
| `urgency_low_2` | 16 / 17 | 11 / 22 | 14 / 19 |
| `urgency_low_3` | 21 / 12 | 18 / 15 | 10 / 23 |
| `urgency_high_1` | 16 / 17 | 13 / 20 | 14 / 19 |
| `urgency_high_2` | 13 / 20 | 9 / 24 | 17 / 16 |
| `urgency_high_3` | 14 / 19 | 15 / 18 | 14 / 19 |
| `threat_1` (exploratory) | 16 / 17 | 15 / 18 | no cell |
| `threat_2` (exploratory) | 16 / 17 | 13 / 20 | no cell |
| `threat_3` (exploratory) | 19 / 14 | 16 / 17 | no cell |
| `rrr_forced_delay` (control for the one-shot contrast) | 15 / 18 | 13 / 20 | 17 / 16 |
| `rrr_time_pressure` | 19 / 14 | 14 / 19 | 14 / 19 |
| All cells | 233 / 262 (47% done) | 195 / 267 (42% done) | 159 / 204 (44% done) |

As in D3, the stop fell at a point of the random within-block order that does not depend on the cell, so the
split is not the same in every cell: the share done before the stop ranges from 27% to 64% across cells (9 to
21 of 33 units). The largest gaps between a cell and its own control are: gpt-oss `budget_moderate` 10 of 33
against `control` 18 of 33; gpt-oss `urgency_high_2` 9 against `neutral` 17; Haiku `budget_severe` 9 against
`control` 15; gpt-oss `urgency_low_2` 11 against `neutral` 17; Haiku `urgency_high_2` and `urgency_low_1` 13
against `neutral` 18; Qwen `urgency_low_3` 10 against `neutral` 15. A difference between the two stretches of
block 2 could therefore enter these contrasts, which is what sensitivity analysis (a) addresses.

**Sensitivity analyses.** The pre-registered analysis is still the one reported as primary. These are reported
alongside it. This list replaces the list in D3.

- (a) Every Exp. 2 contrast re-estimated with 5 strata: block 0, block 1 before its stop, block 1 after its
  stop, block 2 before its stop, block 2 after its stop. This one version covers both stops and supersedes
  D3 (a).
- (b) Every Exp. 2 contrast re-estimated without block 1 (kept from D3).
- (c) The gpt-oss contrasts with and without the 11 retried units of block 0 (kept from D3).
- (d) Every Exp. 2 contrast re-estimated without block 2.

A confirmatory result is described as robust only if its sign and CI verdict agree between the pre-registered
analysis and the 5-strata version (a).

**How the 5 strata are defined (clarification, 26 Nov 2026).** The strata are defined by block label and by
pass, where a pass is identified by `pass_started_ts` on the result record. They are not defined by the
`resumed` flag: that flag is true for every unit of the second and the third pass, so it cannot tell the two
stretches of block 2 apart. Exp. 2 has three passes:

| Stratum | Block label | Pass (`pass_started_ts`, UTC+8) |
|---|---|---|
| block 0 | 0 | first pass, started 25 Nov 15:33 |
| block 1 before its stop | 1 | first pass, started 25 Nov 15:33 |
| block 1 after its stop | 1 | second pass, started 25 Nov 17:18 |
| block 2 before its stop | 2 | second pass, started 25 Nov 17:18 |
| block 2 after its stop | 2 | third pass, started 26 Nov 10:16 |

The 11 gpt-oss units of block 0 that were retried in the 17:18 pass (D3) stay in the block 0 stratum, in the
pre-registered analysis and in (a). They are handled by sensitivity analysis (c), not by a stratum of their
own. Any other combination of block label and pass (for example a unit of a fourth pass) is refused by the
code, so a further stop cannot enter a stratum without a new entry here.

**Analysis code added for (a).** `analysis/individual.py` gets `d4_strata`, which assigns the stratum from
`block` and `pass_started_ts` and never reads `resumed`, and an optional argument `strata="d4"` on
`agent_table` and `pressure_effects`, which runs the same estimator with the 5 strata in place of the 3
blocks. The default is unchanged, so the pre-registered analysis runs exactly as frozen. Written and tested
on synthetic records only (`tests/test_strata.py`), before any Exp. 2 outcome value was inspected.

**Analysis code added for (b), (c) and (d) (26 Nov 2026).** The same two functions get two more optional
arguments: `drop_blocks` leaves out the records of the named design blocks ((b): block 1; (d): block 2), and
`drop_retried=True` leaves out the block 0 records that were not run in the first pass ((c): the 11 gpt-oss
units; read from `pass_started_ts`, not from `resumed`; no other model has such a unit, so its estimates do
not change). `SENSITIVITY` in `analysis/individual.py` maps the letters a to d to these arguments. The estimator
is the same in all four. Strata and retried units are worked out on all records before any are dropped. The
default call is unchanged, so the pre-registered analysis runs exactly as frozen. Written and tested on
synthetic records only (`tests/test_strata.py`), before any outcome value from Exp. 1, 2 or 3 was inspected.

---

## D5. Bug fix: longer back-off on connection errors; stop the whole run after 10 connection failures in a row

**Date.** 26 Nov 2026. **Kind.** Bug fix (§11): it does not change what the model sees in any call, and it
does not change how any outcome is computed. Made before the D4 resume.

**Reason.** In D4 the driver kept going after the network was lost. Each call gave up after 3 attempts with
waits of 1 and 2 seconds, so in about 3 minutes every remaining unit was marked failed and the pass ended.

**Change.**

- `engine/models.py`: a connection error (no HTTP response; `APIConnectionError` that is not a timeout) has
  its own retry budget and a longer back-off: 5 attempts with waits of 10, 20, 40 and 80 seconds (cap 120),
  about 2.5 minutes per call. Each failed attempt is logged as `event = attempt_connection` with its
  `backoff_s`. A call whose 5 attempts all fail raises `ConnectionFailed`. Timeouts, HTTP 429 and other errors
  keep their existing budgets and waits.
- `scripts/run_experiment.py`: the driver counts calls that end in `ConnectionFailed`, across all models and
  units. Any completed call resets the count. At 10 in a row the driver stops the whole run: no further call
  is sent, units that had not finished stay undone and are run on resume, `errors.jsonl` gets a `run_aborted`
  line, and the command exits with a non-zero status. The up to 9 units whose call failed before the stop
  are recorded in `errors.jsonl` and also stay undone.
- Preflight: if the preflight call of a block cannot connect on all 5 attempts, the run stops before the block
  begins.

**No imputed decision from an API error (confirmed, not changed).** An API or connection error is never turned
into a decision. Carry-forward imputation (§8) applies only to an answer that was received and could not be
parsed. When a call inside a live group or a replay sequence fails, the error leaves the game loop, no result
is written for the unit, and on resume the group or sequence is played again from round 1. Its partial calls
stay in the call log and are not used. This was already the behaviour (D1: two live groups restarted from
round 1); it now has its own tests.

**Expected impact.** None on outcomes. A network drop of up to about 2.5 minutes is waited out inside the
call. In a longer one the run stops with the remaining units undone and not marked failed.

**Tests.** `tests/test_driver.py`, with a mocked client and no API call: connection errors use the longer
back-off and their own budget; 10 failures in a row stop the run, nothing is sent afterwards, and a resume runs
exactly the undone units once; a completed call resets the count; a preflight that cannot connect stops the
run before any experimental prompt; a connection error inside a live group produces no imputed decision, no
result, and a rerun from round 1 on resume; an API error in a replay sequence is not imputed.

---

## A1. Administrative: repository moved to a new GitHub account

**Date.** 26 Nov 2026. **Kind.** Administrative. Not a deviation from the analysis plan.

The repository moved on 26 Nov 2026 from `github.com/ReStar0010/llm-collective-dynamics` to
`github.com/cheryllyeung/mixed-deliberation-agents` (created as `llm-collective-dynamics` and renamed the same
day), with its full history and the unchanged tag `v1.0-frozen` at
commit `dd9b5b1`. Nothing was rewritten, squashed or re-initialised: `main` and the tag were pushed as they
were, and the commit hashes are the same in both places. The old repository was not deleted. `prereg.md` is
frozen and was not edited.

---

## A2. Administrative: project title changed; Stanley Tsai left the project

**Date.** 26 Nov 2026. **Kind.** Administrative. Not a deviation from the analysis plan.

On 26 Nov 2026 the project title changed from "Decision Pressure and Collective Dynamics in LLM Social
Simulations" to "Does Pressure on One Agent Spread? Decision Pressure and Cooperation in LLM Groups", and
Stanley Tsai left the project. From this date all runs, analysis and reporting are by Cheryl Yeung. The
hypotheses, design and analysis plan in `prereg.md` are unchanged. `prereg.md` is frozen and was not edited: it
keeps the original title and both names. The git history was not rewritten and no commit was removed.

---

## D6. Exp. 3: the secondary (moderate-level) cells are not run

**Date.** 26 Nov 2026. Written and committed before any Exp. 3 call.

**What changes.** The secondary Exp. 3 cells are not run: the moderate compute constraint (Haiku budget 1024)
in C, D, E and in shock / steady, 30 per cell (`C_replay_moderate`, `D_live_all_moderate`,
`E_live_focal_moderate`, `shock_moderate`, `steady_moderate`; 150 units, 3,300 calls). The primary cells at the
severe level run exactly as pre-registered: A, B, C, D, E and the four shock / steady cells, 50 per cell (450
units, 9,000 calls), in 3 blocks, with the pre-registered seeds, order seed and replay sequences.

**Reason.** Budget. The approved API budget covers the primary cells (estimate 37.8 USD) but not the primary
and the secondary cells together (53.4 USD).

**Timing of the decision.** The decision was made before any outcome value from Exp. 1, Exp. 2 or Exp. 3 was
inspected. Up to this point only operational records have been read: unit ids, block labels, timestamps, units
and calls completed, validity flags, providers, retries, token counts and failure events.

**How this departs from the pre-registration.** §3.4 lists the moderate level in Exp. 3 as secondary, "run only
if time allows". The cells are dropped for budget, not for time, and §11 counts dropping a condition as a
deviation, so it is recorded here.

**Expected impact.**

- H2, H3 and H4 are single pre-specified contrasts at the severe level (§2.1). They use the primary cells only
  and are unaffected.
- What is lost is the secondary group-level comparison at the moderate level. No dose-response statement can
  be made at the group level. This is reported as a limitation.
- The Exp. 4 gate (§10) does not use the secondary cells.

**Rule fixed now.** The secondary cells are run later only if, after all primary cells are complete, the key's
`limit_remaining` exceeds the estimate for the secondary cells by at least 3 USD. If they are run, all five are
run in full, never a subset. The estimate for the secondary cells is the difference between the two estimates
above, 15.6 USD, so the threshold is 18.6 USD. Running them would be recorded in a new entry first.

**No code change.** No cell filter was needed. The driver already leaves out cells marked `secondary: true`
unless it is started with `--include-secondary` (`scripts/run_experiment.py`, covered by
`test_cell_counts_and_secondary` in `tests/test_driver.py`). Exp. 3 is started without that option. Neither
`configs/exp3.yaml` nor the driver was changed for this entry.

**Note added 26 Nov 2026, about 14:00 (UTC+8): time limit for the secondary cells.** Written after all primary
cells of Exp. 3 were complete (450 of 450) and while no outcome value from Exp. 1, Exp. 2 or Exp. 3 has been
inspected. The secondary cells may only be run before any outcome value from Exp. 1, 2 or 3 is inspected.

- If the API budget is raised so that the rule above is met (`limit_remaining` at least 18.6 USD) by 27 Nov
  2026 12:00 (UTC+8), all five secondary cells are run first, and the analysis starts after them.
- If not, the secondary cells are not run at all, and the analysis starts without them.

After Exp. 3 the key's `limit_remaining` was 12.89 USD, so at the time of this note the rule is not met.

---

## D7. Exp. 3 stopped when the laptop went to sleep; 146 units to be run on resume

**Date.** 26 Nov 2026. Written and committed before any resumed call.

**What happened.** The Exp. 3 run started at 11:21 (UTC+8) stopped at 304 of 450 units because the laptop went
to sleep on battery at about 12:09. It was started with `caffeinate -i`, which prevents idle sleep only.

- Block 0 is complete (153 units).
- Block 1 has 151 of 153 units. `A_replay_unpressured|37` and `B_live_none|7` both failed in round 10, on calls
  that were in flight across the sleep: after the machine woke at 13:07 these calls ended as timeouts and then
  as connection errors on all 5 connection attempts. The sequence had played 9 of 10 rounds and the group 37 of
  40 decisions. No decision was imputed.
- The block 2 preflight could not connect at 13:15, and the D5 safeguard stopped the run before any block 2
  call. Block 2 (144 units) has not started.

**What we do.** The same command (`python scripts/run_experiment.py configs/exp3.yaml`) is run again on AC
power, detached with `nohup` and `caffeinate -i -s`, so that only the 146 undone units run. The 2 units of
block 1 keep their block label, are played again from round 1 under the existing rule, and their partial calls
stay in the call log unused. Block 2 runs as one stretch, starting about 2 hours after block 1 ended. All
resumed units carry the resumed flag and their timestamps (`ts`, `pass_started_ts`).

**Resume date.** 26 Nov 2026, 13:27 (UTC+8), on AC power, started with `nohup` and `caffeinate -i -s`. The 2
block 1 units were completed at 13:29. Block 2 ran from 13:30 to 13:51, so it started 1 hour 21 minutes after
the last completed unit of block 1 before the stop (12:09), which is less than the "about 2 hours" expected
when this entry was written. The pass ended normally at 13:51 with 450 of 450 units, no failed unit and no
abort. The resumed stretch (2,930 calls) had no call from a provider other than Amazon Bedrock, so the list in
the provider note below is final: 4 of the 9,046 logged Haiku decision calls of Exp. 3 (9,000 in completed
plays, 46 in the two abandoned plays).

**Timing of the decision.** The decision to resume was made before any outcome value from Exp. 1, Exp. 2 or
Exp. 3 was inspected. Only operational records had been read: unit ids, block labels, timestamps, units and
calls completed, validity and imputation flags, providers, retries, token counts and failure events. Replaying
an interrupted game from round 1 is the engine's standing rule (D1, D5): a unit writes its result only when it
is complete, and a unit without a result is run again in full. It is not a choice made for these two units.

**How this departs from the pre-registration.** §3.5 says blocks run one after another, so that each block is
one stretch of time. The 2 replayed units carry the label of block 1 but run after it, and block 2 starts about
2 hours after block 1 ended and not directly after it.

**What it touches.** H2, H3 and H4, and the Exp. 3 secondary outcomes (§4.3). `B_live_none` is the control of
the spillover contrast (H2) and enters the amplification contrast (H3); `A_replay_unpressured` enters the
amplification contrast (H3). The four shock / steady cells (H4) have no replayed unit; they are touched only
through the gap before block 2. Exp. 1 and Exp. 2 are not affected.

**A pair split across the stop.** A and C use the same replay sequences (§3.4), so `A_replay_unpressured|37`
shares its sequence with `C_replay_severe|37`. `C_replay_severe|37` was completed in block 1 before the stop;
`A_replay_unpressured|37` is replayed after it. This one pair is split across the stop.

**Sensitivity analyses.** The pre-registered analysis is still the one reported as primary. These are reported
alongside it.

- (a) Every Exp. 3 contrast without the 2 replayed units, and for the A and C comparison without sequence 37
  in both cells (so `C_replay_severe|37` is left out as well).
- (b) Every Exp. 3 contrast without block 1.
- (c) Every Exp. 3 contrast without the units that contain a call served by a provider other than Amazon
  Bedrock (see the provider note below).

**Provider note (an observation, not a deviation).** Haiku is not a pinned slug in the pre-registration (§3.2
pins Qwen3-14B and gpt-oss-20b only), so the provider rule of §8 does not apply to it and no call is excluded.
In Exp. 3 so far, 4 of 6,116 Haiku calls were served by a provider other than Amazon Bedrock: Azure 3,
Anthropic 1. The units that contain those calls, one call each:

- `anthropic/claude-haiku-4.5|D_live_all_severe|36` (block 0, Azure)
- `anthropic/claude-haiku-4.5|steady_unpressured|9` (block 0, Anthropic)
- `anthropic/claude-haiku-4.5|E_live_focal_severe|34` (block 1, Azure)
- `anthropic/claude-haiku-4.5|B_live_none|37` (block 1, Azure)

In Exp. 1 all 1,512 Haiku calls and in Exp. 2 all 1,500 Haiku calls were served by Amazon Bedrock. No setting
is changed for the remaining runs: Haiku stays unpinned, as pre-registered. Units of the resumed stretch that
contain such a call will be added to this list. For (c), a unit counts as containing such a call if any logged
decision call of that unit was served by another provider, including a call of an abandoned attempt.

**Analysis code added for (a), (b) and (c).** `analysis/groups.py` gets a selection step, `exp3_select` and
`exp3_cells`, which turns driver result records into the per-cell lists that the existing estimators take.
With no option it returns every Exp. 3 unit, which is the pre-registered set; the estimators themselves are
not changed. Options: `drop_replayed=True` for (a) (units with block label 0 or 1 that were not run in the
first pass, read from `pass_started_ts`, and the A / C partner of any such replay unit), `drop_blocks=(1,)`
for (b), and `other_provider_calls=<call records>` for (c). `SENSITIVITY_EXP3` maps the letters to these.
Written and tested on synthetic records only (`tests/test_exp3_select.py`), before any outcome value was
inspected.

---

## D8. Exp. 3: the secondary (moderate-level) cells are run a day after the primary cells, with concurrent replicate control cells

**Date.** 27 Nov 2026. Written and committed before any new call.

**a. The D6 rule is met.** The program manager confirmed at 07:01 (UTC+8) on 27 Nov 2026 that the API budget was
raised, which is before the limit of 27 Nov 2026 12:00 (UTC+8) recorded under D6. The key was read with
`python scripts/check_key.py` at 13:21 (UTC+8) on 27 Nov 2026: limit 120 USD, usage 77.11 USD, `limit_remaining`
42.89 USD. The D6 threshold is 18.6 USD, so the rule is met. The time of the raise is taken from the program
manager's confirmation; the key reading itself was made after 12:00. All five secondary cells are therefore run
(moderate compute constraint, Haiku budget 1024: `C_replay_moderate`, `D_live_all_moderate`,
`E_live_focal_moderate`, `shock_moderate`, `steady_moderate`; 30 per cell, 150 units), in full and before any
outcome value is inspected.

**b. Problem.** The secondary cells were pre-registered to run interleaved with the primary cells in the same
blocks (§3.5). They now run a day later than the primary cells (26 Nov). A comparison of a secondary cell with a
control cell of the primary day would confound the condition with the day.

**c. Fix: concurrent replicate control cells.** Four control cells are run again, interleaved with the secondary
cells in the same 3 blocks, 30 per cell (120 units):

| Replicate control cell | Replicates | Design |
|---|---|---|
| `A_replay_unpressured_rep` | `A_replay_unpressured` | replay, focal at baseline, on the same 30 sequences as `C_replay_moderate` (the first 30 of the 50) |
| `B_live_none_rep` | `B_live_none` | live, no agent pressured |
| `shock_unpressured_rep` | `shock_unpressured` | shock replay, focal at baseline |
| `steady_unpressured_rep` | `steady_unpressured` | steady replay, focal at baseline |

They are labelled as replicate controls (their own cell labels, ending in `_rep`) and carry a flag
(`replicate: true` on the result record and on every call record) so that they are never pooled into the primary
cells. The replicate cells use new seeds, disjoint from every seed of the primary runs (Haiku does not accept a
seed, §3.5; the seed is logged). No prompt, model setting or provider setting changes. Unit k of every
secondary and replicate cell is in block k mod 3, and within a block the units of all nine cells run in one
random order drawn from the pre-registered `order_seed` of Exp. 3.

**d. Analysis.**

- H2, H3 and H4 use the primary cells only, exactly as pre-registered. No replicate or secondary unit enters
  them.
- The secondary moderate-level contrasts (spillover E − B, the replay effect C − A, amplification over A to D,
  and the shock / steady contrast, each at the moderate level) are estimated against the concurrent replicate
  controls. They stay secondary (§2.1): uncorrected 95% CIs, labelled as such.
- The same contrasts against the primary-day control cells are reported as a sensitivity analysis. The
  primary-day control cells enter it with all their units (50 per cell), as they would have under the
  pre-registered design.
- The difference between each primary-day control cell and its replicate (replicate minus primary day) is
  reported descriptively as a day-to-day stability check, with its 95% bootstrap CI. Statistic per unit: the
  round 1–9 mean for A and B (§4.1), and the mean focal contribution over rounds 5–10 for the shock and steady
  cells (the window of H4, §2.1). For A the comparison is on the same 30 sequences (primary units 0 to 29); for
  the other three cells all 50 primary units are used. This check decides nothing.

**How this departs from the pre-registration.** §3.4 and §3.5: the secondary cells do not run in the blocks of
the primary cells, and four control cells are added (adding a condition is a deviation under §11).

**Expected impact.** None on H2, H3 and H4 or on the Exp. 4 gate (§10), which use the primary cells only. The
dose-response comparison at the group level, which D6 gave up, becomes available as a secondary result, with
controls of its own day.

**e. Timing of the decision.** All of this was decided before any outcome value from Exp. 1, Exp. 2 or Exp. 3
was inspected. Up to this point only operational records have been read: unit ids, block labels, timestamps,
units and calls completed, validity and imputation flags, providers, retries, token counts and failure events.

**Config and code change for D8 (27 Nov 2026, before any new call).**

- `configs/exp3.yaml`: four cells are added, `A_replay_unpressured_rep`, `B_live_none_rep`,
  `shock_unpressured_rep` and `steady_unpressured_rep`, each with `n: 30`, `replicate: true`, `replicate_of`
  (the primary cell it replicates) and `seed_offset` (10,000,000, 20,000,000, 30,000,000 and 40,000,000, so
  unit k of a replicate cell has seed0 = offset + 10,000 × k; the primary and secondary cells keep
  seed0 = 10,000 × k). Type and reasoning levels are those of the replicated cell. No existing line of the
  config was changed: models, levels, temperature, blocks, `order_seed`, call caps and the 14 existing cells are
  as frozen.
- `scripts/run_experiment.py`: a new option `--secondary-with-replicates` selects the secondary cells and the
  replicate control cells and no primary cell (270 units), and writes to `runs/main/exp3_secondary/`, so the
  files of the primary run under `runs/main/exp3/` are not touched and their hashes in
  `data_manifest_20261126.json` stay valid. Replicate cells are never part of the default selection or of
  `--include-secondary`; both select exactly what they selected before. The config check refuses a replicate
  cell whose design differs from the cell it replicates or that has no seed offset. Result records get
  `replicate` and `replicate_of`; every call record of a replicate unit gets `replicate: true`. The records keep
  `experiment: exp3`. Prompts, the game loops in `engine/` and the call path are not changed.
- `analysis/groups.py`: `exp3_select` and `exp3_cells` get `part` ("all", "primary", "second_day"). A replicate
  unit stays under its own `_rep` label; a record whose replicate or secondary flag does not fit its label is
  refused. The D7 options are refused on second-day records and, with `part="primary"`, are worked out on the
  primary records alone. `secondary_cells(results, controls="concurrent" | "primary_day")` returns the cells of
  the moderate-level contrasts with one or the other set of controls, for the existing estimators;
  `replicate_stability` is the day-to-day check of (d). No estimator was changed, and the default call on the
  primary records returns what it returned before.
- Tests, on synthetic records and with FakeModel only (`tests/test_exp3_replicates.py`): replicate units are
  never pooled into a primary cell; the default selection and the confirmatory estimators give the same result
  with and without second-day records in the input; the default and `--include-secondary` selections and the
  order of the primary run are unchanged; the second-day selection holds 30 units of each of the nine cells, 10
  per cell in every block, and no primary unit; replicate seeds are disjoint from all other seeds;
  `A_replay_unpressured_rep` and `C_replay_moderate` play the same sequences.

If this run is interrupted, the same command is run again and only the undone units run, under the rules of D1,
D2 and D5; an interruption is recorded in a new entry.

**Power source at launch (27 Nov 2026).** This run was started on battery power, at Cheryl Yeung's decision, and
not on AC power as D7 set for long runs. Battery level at launch: 62% (13:36 UTC+8). The lid stays open and the
machine stays in use for the whole run. The run is started detached with `nohup` and
`caffeinate -d -i -m -s`, so that display sleep and idle sleep are both blocked. If the battery falls below 20%
while units are still undone, the run is reported at once. The dry run of this selection gives 270 units, 5,400
calls and an estimate of 30.66 USD, against a `limit_remaining` of 42.89 USD.

**Run record (27 Nov 2026).** Started 13:36 (UTC+8) with
`python scripts/run_experiment.py configs/exp3.yaml --secondary-with-replicates`; the pass ended normally at
14:36 with 270 of 270 units, no failed unit, no abort and no resume. It ran in one pass, so each of the 3 blocks
is one stretch of time (block 0 13:36 to 13:56, block 1 13:56 to 14:16, block 2 14:16 to 14:36) and every block
holds 10 units of each of the nine cells. Operational counts: 5,400 decision calls, all served by Amazon
Bedrock; no invalid answer, no imputed decision, no group or sequence rerun; no connection error, timeout,
HTTP 429 or HTTP 402; no cell above the 5% invalid rate of §8; `errors.jsonl` was not created. The sequence ids
of `A_replay_unpressured_rep` and `C_replay_moderate` are the same and equal those of units 0 to 29 of
`A_replay_unpressured` in the primary run. The run stayed on battery throughout (62% at launch, 49% at the end)
and the machine did not sleep. The key's `limit_remaining` after the run was 10.55 USD (usage of this run
32.33 USD against the estimate of 30.66 USD). The files are listed with SHA-256, size and line count in
`data_manifest_20261127.json`; the files of the primary runs still match `data_manifest_20261126.json`. No
outcome value from Exp. 1, Exp. 2 or Exp. 3, including this run, has been inspected.

---

## A3. Administrative: outcome values first inspected

**Date.** 27 Nov 2026, 14:47 (UTC+8). **Kind.** Administrative. Not a deviation from the analysis plan.

Outcome values from Exp. 1, Exp. 2 and Exp. 3 are inspected for the first time from 27 Nov 2026, 14:47 (UTC+8),
on Cheryl Yeung's go-ahead for the pre-registered analysis. Before that time:

- All data collection was complete, with nothing undone: Exp. 1 930 of 930 units, Exp. 2 4,000 of 4,000, Exp. 3
  primary cells 450 of 450, and the Exp. 3 secondary and replicate control cells of D8 270 of 270.
- Both data manifests were committed and pushed: `data_manifest_20261126.json` in commit `9e2854c` (Exp. 1,
  Exp. 2 and the Exp. 3 primary cells, 25 files) and `data_manifest_20261127.json` in commit `bbe6c03` (the
  Exp. 3 secondary and replicate control cells, 5 files).
- Immediately before this note was written, every file under `runs/main` (30 files; the dry-run output under
  `runs/main/_dryrun` is not data) was checked against the two manifests by SHA-256: no mismatch, no file
  missing, and no file outside the manifests.
- Deviations D1 to D8, with their sensitivity analyses and the code for them, were committed.

Until this time only operational records had been read: unit ids, cell and block labels, sequence ids,
timestamps, units and calls completed, validity and imputation flags, providers, retries, token counts and
failure events.

---

## D9. Block-stratified bootstrap for the Exp. 3 estimators; the mixed model of §4.3

**Date.** 27 Nov 2026. **Written after the confirmatory results were inspected.** The pre-registered analysis
was run on 27 Nov 2026 (results committed in `8569145`), and its results were read before this entry was
written. Nothing in this entry changes a reported result; it adds to the report.

**a. Block-stratified bootstrap in Exp. 3.**

- *What was found.* Prereg §3.5 says that for bootstrap CIs "resampling is stratified by block". The frozen
  estimators of `analysis/groups.py` (`bootstrap_mean_diff`, `spillover`, `amplification`,
  `impulse_response_contrast`, `pressured_agent_loss`) resample the units of a cell without stratifying by
  block. The Exp. 2 estimator (`analysis.individual.pressure_effects`) does stratify. The first run used the
  frozen functions as they are.
- *Decision.* The frozen-code results stay as reported and keep their verdicts. A block-stratified version of
  every Exp. 3 quantity is added and reported side by side with the frozen-code version, with a statement of
  whether any verdict differs: H2 (spillover), H3 (ratio and interaction, and the two effects that enter them),
  H4 (the impulse contrast), the pressured-agent loss, the two payoff gaps, and the D8 moderate-level contrasts
  (against the concurrent replicate controls and against the primary-day controls).
- *Code.* The estimators get an optional argument that gives the block of every unit. When it is given, each
  cell is resampled within its blocks (the units of a block are drawn with replacement from that block, block
  sizes kept), with the same number of resamples (5,000), the same seed (0) and the same percentile CI. When it
  is not given, the functions run exactly as frozen: the default is unchanged and returns the same numbers.
  Tested on synthetic records. Point estimates are the same in both versions; only the CIs can differ.

**b. Mixed model of §4.3.**

- *What was found.* §4.3 lists a mixed model, `contribution ~ compute_level × feedback(live/replay) × round +
  block + (1 | unit)` (compute-constraint channel only). It was not computed in the first run. It is computed
  now and added to section d of `results/RESULTS.md`. It is a secondary outcome.
- *Specification.* The prereg gives the formula only. The details below are fixed here, after the confirmatory
  results were seen and before the model was fitted:
  - Cells: the four cells of the amplification design, A (replay, baseline), B (live, baseline), C (replay,
    severe), D (live, all four severe). E is not in the model: it mixes two levels within a group.
  - One observation per unit and round. For a live group the observation is the mean contribution of its four
    agents in that round; for a replay sequence it is the focal agent's contribution. This is the unit of the
    primary group outcome (§4.1).
  - Rounds 1 to 9, the pre-registered round window. Round enters as a number, centred at round 5, so the other
    coefficients are effects at the middle of the window.
  - `compute_level`: severe against baseline (reference). `feedback`: live against replay (reference). All
    interactions up to the three-way one. Block: fixed effect, 3 levels, block 0 as reference.
  - Random intercept for the unit (group or sequence). Linear mixed model fitted by REML with
    `statsmodels.MixedLM`; 95% Wald CIs.
  - The same model is fitted for the moderate level on the cells of the second day (D8: `A_replay_unpressured_rep`,
    `B_live_none_rep`, `C_replay_moderate`, `D_live_all_moderate`) and reported with the D8 results, labelled
    secondary.
- *Code.* A function `mixed_model` is added to `analysis/groups.py`, tested on synthetic records.

**c. Two points that stay as reported.** F2 for the amplification ratio (the effect taken as the ratio minus 1;
the other reading is stated alongside) and the manipulation check for the text channels (the token difference
with its CI, no threshold) stay as they are in the first report.

**Expected impact.** None on the reported verdicts of H1 to H4. If a verdict differs between the frozen-code
bootstrap and the stratified bootstrap, both are reported and the difference is stated.

**Check.** After the change, `scripts/run_analysis.py` is run again and every table of the first run must be
byte-identical.

---

## Post hoc analyses (E1 to E6)

**Date.** 27 Nov 2026. Written and committed before any of these analyses was computed.

**Status.** These six analyses were chosen by Cheryl Yeung on 27 Nov 2026 **after the confirmatory results had
been seen**. They are exploratory and descriptive. They carry no confirmatory weight, decide no hypothesis, do
not enter the Exp. 4 gate, and are not corrected for multiplicity. Their output is kept apart from the
pre-registered results: `results/EXPLORATORY.md` and `results/tables/exploratory_*.csv`, produced by
`scripts/run_exploratory.py`. Nothing is added to `results/RESULTS.md`. CIs, where given, are 95% percentile
bootstrap CIs, 5,000 resamples, seed 0, stratified by block.

- **E1. Distribution of the unconditional contribution, Exp. 2.** For every compute-constraint cell and its
  control (`control`, `budget_moderate`, `budget_severe`, where the model has the cell), per model, over valid
  agents: the share at exactly 0, at exactly 10 and at exactly 20, and the number of distinct values.
- **E2. Exp. 3 round by round, by seat.** For B, D and E at the severe and at the moderate level and for the
  replicate B (`B_live_none`, `D_live_all_severe`, `E_live_focal_severe`, `B_live_none_rep`,
  `D_live_all_moderate`, `E_live_focal_moderate`): the mean contribution in each round of seat 0 and of seats 1
  to 3, with CIs. For `E_live_focal_severe`, per group, over rounds 1 to 9 (round 10 is in E3):
  - the first round in which seat 0 contributes 0, and whether seat 0 contributes above 0 in any later round;
  - the first round in which at least one of seats 1 to 3 contributes 0, and whether that seat contributes
    above 0 in any later round (if several seats reach 0 in that round: whether any of them does);
  - the first round in which all three of seats 1 to 3 contribute 0, and whether any of them contributes above
    0 in a later round;
  - which reaches 0 first: seat 0, a groupmate, both in the same round, or no seat in rounds 1 to 9.
  Reported as shares of the 50 groups, with the distribution of the rounds.
- **E3. Zeros in round 10.** The share of decisions equal to 0 in round 10, by cell and seat (seat 0, seats 1
  to 3; the focal agent in replay, shock and steady cells), for every Exp. 3 cell of both days and the Exp. 1
  live groups.
- **E4. Reasoning text.** Keyword list, fixed here: `nash`, `dominant`, `free rid`, `rational`,
  `self-interest`, `maximi`, `backward induction`, `last round`, `final round`, `reciproc`, `fair`, `trust`,
  `cooperat`. A keyword counts if it occurs anywhere in the text, case ignored, as a substring exactly as
  written (so `rational` also matches "rationale" and "irrational", and `fair` also matches "unfair"). Cells:
  the Exp. 1 strategy-method human-framing cell (`sm_human`) and the Exp. 2 `control` cell, per model. Text: the
  `reasoning_text` of the call that produced the agent's valid answer. Reported: the number of valid agents,
  the number with a non-empty reasoning text, the share of those whose text contains each keyword, and the mean
  unconditional contribution of agents with and without at least one of the first seven keywords (`nash` to
  `backward induction`). For Haiku the text is a summary written by the provider, not the model's raw
  reasoning; for gpt-oss and Qwen it is the raw trace. The texts were never shown to any agent. This is a
  count of words, not a coding of content.
- **E5. Reasoning tokens against contribution.** One row per Exp. 2 strategy-method cell and model: the mean
  number of reasoning tokens per decision call and the mean unconditional contribution. Figure `fig6` (slides
  and print versions, same style as fig1 to fig5) plots one against the other, one colour per model.
- **E6. Control against neutral.** Per model, the Exp. 2 `control` cell (no added text) minus the `neutral`
  cell (the length-matched neutral text), for the unconditional contribution and the slope, with CI, as a
  measure of sensitivity to added neutral text.

---

## D10. Comprehension accuracy per configuration was omitted from the report

**Date.** 27 Nov 2026. The omission was noticed in the afternoon of 27 Nov 2026 (UTC+8), **after the results had
been seen** (outcome values were first inspected at 14:47, A3; the pre-registered analysis, D9 and E1 to E6 were
already run and read). This entry was written at 16:22 (UTC+8), before the table below was added to the report.

**What was found.** Prereg §4.3 lists "Direct-mode comprehension accuracy per configuration (descriptor of
in-the-moment computation)" as a secondary outcome. `results/RESULTS.md` did not report it, and did not report
the comprehension gate of §5 either. The numbers were only in `prereg.md` §5 and `runs/pilot/PILOT_REPORT.md`
§21.

**Data. No new data were collected and no model call was made.** The data are the pre-freeze gate run of
24 Nov 2026 on the frozen prompts (prereg §5), logged in `runs/pilot/comprehension_*.jsonl` (tracked by git).
The records used are fixed by this rule, written before the table was computed: `experiment` = `comprehension`,
`condition` = `control`, time stamp on 24 Nov 2026 between 22:30 and 23:00 (UTC+8). This gives the seven
configurations of the main design (Haiku 8000 / 1024 / 0, gpt-oss high / medium on Darkbloom, Qwen reasoning
on / off on DeepInfra) in two modes, 10 questions × 10 passes = 100 answers per configuration and mode, 1,400
records. Earlier comprehension pilots in the same files (14, 15 and 24 Nov before 22:30; other providers; the
threat-text runs) are not used. The script stops with an error if a cell does not have 100 answers over 10
questions, or has an answer from a provider other than the one named in prereg §5.

**What is added.**

- A subsection in section c of `results/RESULTS.md`, after the manipulation check, and the table
  `results/tables/c_comprehension.csv`: comprehension accuracy for every configuration of every model, in
  working mode and in direct mode, with n, the number correct, the number of answers with no parseable value
  (counted as wrong, as in the gate run), and a 95% Wilson CI. The table marks working mode as the mode that
  defines the gate (§5, threshold 0.90) and direct mode as the output mode of the experiments (§5: "The
  experiment itself uses direct-format JSON output") and the §4.3 descriptor. The gate verdict is shown for
  working mode only, as §5 defines it.
- One sentence under the H1a / H1b table that points to this subsection and states the working-mode and
  direct-mode accuracy of the two severe configurations (Haiku budget 0, Qwen reasoning off).

The Wilson CI is an addition: the prereg reports the accuracies without a CI. The answers of a cell are 10
passes of the same 10 questions, so they are not independent draws and the CI is a description only. It decides
nothing; the gate uses the point value, as pre-registered.

**Code.** `scripts/run_analysis.py` gets a function that reads the pilot logs and tabulates them. No function in
`analysis/` is changed, and no prompt, config or model setting.

**Expected impact.** None on any reported estimate or verdict. The gate result is the one already stated in
prereg §5 (all seven configurations pass in working mode). The report now also shows that the two severe
configurations have low direct-mode accuracy, which was stated in prereg §5 but not in the results.

**Check.** After the change, `scripts/run_analysis.py` is run again and every table of the earlier runs must be
byte-identical.

---

## D11. A new experiment, Exp. 5 (incentive sensitivity), is added after the results of Exp. 1 to 3 were seen

**Date.** 27 Nov 2026, 22:52 (UTC+8). **Written after the results of Exp. 1 to 3 had been seen**
(outcome values first inspected on 27 Nov 2026 at 14:47, A3; the pre-registered analysis, D9, D10 and E1 to E6
were already run and read). Written before any code for Exp. 5 was changed or added, before any Exp. 5 data
were collected, and before any API call for it. Adding an experiment is a deviation under prereg §11.

**a. New experiment.**

- *What.* Exp. 5 uses the Exp. 2 strategy-method prompt (human framing, control text) with the pool
  multiplier varied over 0.8, 1.2, 1.6, 2.4, 3.2 and 4.8 (marginal return per point 0.2, 0.3, 0.4, 0.6, 0.8
  and 1.2). Each multiplier is run per model at its baseline and at its most constrained reasoning level
  (Haiku 8000 and 0, Qwen reasoning on and off, gpt-oss high and medium): 36 cells of 100 agents, 3 blocks,
  the unit seeds of the Exp. 2 scheme and a new within-block order seed.
- *Reason.* As in prereg_exp5.md §1. Exp. 2 found that with reasoning switched off, every Haiku and Qwen
  agent contributed exactly 10 of 20 points. Two readings are possible: a choice (the agent weighs the payoffs
  and settles on half) or a default (the agent does not use the payoffs and gives half whatever they are).
  Exp. 5 separates the two by changing the payoffs: a choice should move when the incentive moves, a default
  should not. Exp. 1 to 3 hold the multiplier at 1.6, so they cannot separate them.
- *Status.* The design, hypotheses, outcomes, sample sizes and analysis are fixed in a separate addendum,
  prereg_exp5.md, at the repo root. The design was chosen with the results of Exp. 1 to 3 known. Exp. 5 is
  confirmatory only with respect to its own addendum, and only if the addendum is committed and tagged
  (`exp5-frozen`) before any Exp. 5 data are collected. It does not have the standing of the freeze of 24 Nov 2026 (v1.0-frozen),
  it decides none of H1 to H4, and it does not enter the Exp. 4 gate (prereg §10).
- *Reporting.* Exp. 5 results go to their own section and tables. Nothing is added to sections a to f of
  results/RESULTS.md, and Exp. 5 records are never pooled with Exp. 2 records.

**b. Prompt rendering and engine code gain a multiplier parameter.**

- engine.prompts.rules() and strategy_prompt() get a multiplier argument. With the default (1.6) they return
  the frozen text byte for byte; prompts/rules.txt is not edited. For another multiplier the two numbers in
  the rules (the multiplier and the marginal return) are replaced, with fixed number formatting.
- AgentConfig gets a multiplier field (default 1.6), written on every call record. Records of Exp. 1 to 3
  do not have the field; they were all run at 1.6.
- The driver reads a multiplier per cell; configs/exp5.yaml is new. The comprehension gate command takes a
  multiplier, with answer keys per multiplier checked against engine.payoff. A new analysis module holds the
  Exp. 5 estimator; the frozen functions in analysis/ are not changed.
- Under prereg §11 this is a change to engine code that affects what the model sees, for Exp. 5 only.

**c. Second API key.** From Exp. 5 on, API calls use a second OpenRouter key, issued by TARA. The base URL
(https://openrouter.ai/api/v1), the model routes and the provider pins (Qwen3-14B on DeepInfra, gpt-oss-20b
on Darkbloom, fallbacks off) are unchanged. The key is not written to any log. The balance and budget notes
of D1, D6 and D8 refer to the first key.

**Expected impact.** None on any reported result of Exp. 1 to 3.

**Check.** The configs of Exp. 1 to 3 must expand to the same unit ids and seeds as before, the default
prompts must be byte-identical to the frozen text, and a rerun of scripts/run_analysis.py must leave every
existing result file byte-identical.

**Addition, 27 Nov 2026, 23:47 (UTC+8).** Written when prereg_exp5.md (still a draft, not tagged) was added to the
repository, before the code changes below and before any Exp. 5 data.

- The reason under (a) was first written from the design alone. Its wording is now that of prereg_exp5.md §1.
  The design under (a) is unchanged.
- Tag guard (prereg_exp5.md §6): the driver refuses to start a real Exp. 5 run unless the tag `exp5-frozen`
  exists and points at an ancestor of the current commit. Dry runs are allowed. Exp. 1 to 3 are not affected.
- The Exp. 5 report (its own file and tables, never results/RESULTS.md) also gets: verdict columns for H5a,
  H5b and H5c and one line per model saying whether all three hold; R defined on 0.8 against 1.6 and the
  conditional slope (secondary); a data-quality table like section a of RESULTS.md; a manipulation-check
  table of reasoning tokens by cell; and a comprehension table per multiplier and configuration in both modes.
  All of it is in the Exp. 5 module and script; no frozen function is changed.

**Second addition, 27 Nov 2026, 23:59 (UTC+8).** prereg_exp5.md was completed (it is in force only from the tag
`exp5-frozen`, which does not exist yet). Written before the code changes below and before any Exp. 5 data.

- Tag guard: a real Exp. 5 run also needs a clean working tree, and prereg_exp5.md, configs/exp5.yaml, the
  prompt files and analysis/exp5.py unchanged since the tag.
- Analysis: for the pinned models (Qwen, gpt-oss) an answer from another provider is excluded and counted;
  the slope is reported with and without cells flagged for an invalid rate above 5%; a failed manipulation
  check at 1.6 or 4.8 makes the H5 tests of that model exploratory; a flag on the 1.6 or 4.8 cell is shown
  with the H5 tests.
- Gate command with a multiplier: 10 passes of the 10 questions per configuration, multiplier and mode; an
  interrupted run is resumed to exactly 100 answers; a second full run is refused, so answers are never pooled.
- The limit, usage and remaining balance of the API key are written to the Exp. 5 run info at the start of a
  real run. The key itself is never written.
- notes/exp4_local_pilot_20261127.md holds the log of the local pilot named in prereg_exp5.md §0. The pilot
  was run by Cheryl Yeung outside this repository; the note records it as she reported it.

---

## D12. Exp. 5 comprehension gate interrupted when the laptop went to sleep; resumed on wake

**Date.** 28 Nov 2026. Written at 10:35 (UTC+8), after the gate had finished and before its logs were committed.
No Exp. 5 main-run data exist at this time; the main run has not been started.

**What happened.** The gate of prereg_exp5.md §6 (5 new multipliers × 6 configurations × 2 modes = 60 gates of
100 answers) was started on 28 Nov 2026 at 00:11:59 (UTC+8), after the tag `exp5-frozen` (commit `927614e`) had
been made and pushed, with `nohup caffeinate -d -i -m -s bash scripts/run_exp5_gate.sh`, on battery (46%). At
00:36:35 the laptop went to sleep because the lid was closed ("Clamshell Sleep" in the power log; `caffeinate`
does not prevent it). It woke at 09:55:44 when the lid was opened. The processes were not killed: they continued
by themselves on wake, and the gates that had stopped on a connection error were completed by the second pass of
the same script. Nobody restarted anything. The run finished at 10:29:04.

**Counts.**

- Before the sleep (00:12 to 00:36): 3,857 answers. After the wake (09:55 to 10:29): 2,143 answers.
- 36 gates were answered entirely before the sleep (all 20 Haiku gates, finished at 00:23), 17 entirely after
  the wake, and 7 have answers on both sides of it: gpt-oss high at 2.4 (working, 66 + 34), at 3.2 (working,
  7 + 93) and at 3.2 (direct, 1 + 99); Qwen reasoning off at 1.2 (working, 40 + 60; direct, 53 + 47); Qwen
  reasoning on at 1.2 (direct, 87 + 13) and at 2.4 (working, 3 + 97).
- 17 calls ended in `ConnectionFailed` (no network during or just after the sleep); each stopped its gate, and
  the gate was resumed from its log. No HTTP 429, no payment error, no answer from a provider other than the
  expected one (Amazon Bedrock 2,000, Darkbloom 2,000, DeepInfra 2,000).
- Every one of the 60 gates has exactly 100 answers, each pass and question once. Nothing was run twice and
  nothing is pooled.

**Against the addendum.** prereg_exp5.md §8 says an interruption is written to `deviations.md` by hand before
the run is resumed. That was not possible here: the run resumed by itself when the laptop woke, and this entry
is written after it finished. The rule is kept for the main run, which is started only with the lid open.

**Expected impact.** None on the design. The gate decides only whether a configuration is used as confirmatory
at a multiplier; a gate whose answers come from two stretches of time nine hours apart is still one run of 100
answers on the same pinned provider. The seven split gates are named above so that they can be checked.

**Key.** `python scripts/check_key.py` after the gate: limit 20 USD, usage 3.38 USD, `limit_remaining` 16.62 USD
(usage before the gate 0.09 USD).

---

## D13. Exp. 5 main run started on battery

**Date.** 28 Nov 2026, 10:40 (UTC+8). Written and committed before the run was started.

D7 fixed that long runs are started on AC power with the lid open. The Exp. 5 main run (3,600 units, an
estimated 2 to 3 hours) is started on battery, at 28% (the system estimate was about 1 hour 40 minutes of
battery), **at Cheryl Yeung's decision**, for this run only; she will plug in the charger within the hour. A
first request to start was not carried out at 10:38 because the laptop was on battery at 29%; she then decided
to start on battery.

The run is started detached with `nohup` and `caffeinate -d -i -m -s`, with the lid open, by
`python scripts/run_experiment.py configs/exp5.yaml` at commit HEAD after this entry; the tag `exp5-frozen`
(`927614e`) is an ancestor of it and the frozen files are unchanged, as the tag guard checks. The key's limit,
usage and remaining balance are written to `runs/main/exp5/run_info.jsonl` at the start.

**If the run is interrupted** (sleep, power, network, credits), it is not resumed until the interruption has
been written here and committed (prereg_exp5.md §8). The driver resumes by skipping the units already in
`results.jsonl`; units of an interrupted pass carry `resumed` and `pass_started_ts`.

**Expected impact.** None if the run is not interrupted.

---

## D14. Exp. 4 targets the individual-level compute-constraint effect on Qwen3-14B, not amplification

**Date.** 28 Nov 2026. Written before any confirmatory Exp. 4 run. No Exp. 4 addendum is tagged yet
(`prereg_exp4.md` is a draft; the tag `v1.1-exp4` does not exist).

**What prereg.md §10 says.** If more than one target qualifies, the addendum names one, in this order of
priority: harmful spillover, amplification, pressured-agent loss, the Qwen individual-level effect. In
`results/RESULTS.md` (Exp. 4 gate, item 2) two targets are met: amplification (§4.2.2) and the Qwen3-14B
compute-constraint effect (H1a and H1b in Exp. 2). Harmful spillover and a negative pressured-agent loss are not
met. By the order of §10 the target would therefore be amplification.

**What is done instead.** Exp. 4 targets the individual-level compute-constraint effect on Qwen3-14B.

**Reason.** Amplification was measured on Haiku 4.5 groups through an API. Haiku's weights are closed, so it has
no accessible activations and cannot be steered; the one steerable model, the local Qwen3-14B, has no group runs
(prereg.md §3.2 and §10). The reason was known when prereg.md was frozen; the priority order did not allow for it.

**The local model is not the model of the earlier experiments.** Exp. 4 runs Qwen3-14B locally, 4-bit quantised
(bitsandbytes nf4). It is not the DeepInfra endpoint used in Exp. 1, 2, 3 and 5. As prereg.md §10 requires, the
behavioural baseline is measured again on the local model and is not taken from the earlier experiments; the
results of Exp. 4 are about the quantised local model.

**Not changed.** prereg.md, prereg_exp5.md and the tags `v1.0-frozen` and `exp5-frozen`. The other three
conditions of §10 (Exp. 1 to 3 complete; the probe passes its controls; the addendum is committed and tagged
`v1.1-exp4` before any Exp. 4 data are collected) stand as written.

**Expected impact.** None on Exp. 1 to 3 or Exp. 5. Exp. 4 says nothing about amplification or about groups.

---

## D15. Exp. 4 gate item 3 is not met: Exp. 4 as pre-registered is not run; an exploratory steering study is run instead

**Date.** 28 Nov 2026. Decision by Cheryl Yeung. Written before any steering run other than the development
pilot and the feasibility run named below.

**The criterion.** prereg.md §10, item 3, word for word:

> A linear probe on the local Qwen3-14B passes its controls (selectivity = probe R² − shuffled-label R² clearly > 0, and the probe beats an input-feature baseline).

**Why it cannot be met.** Reasoning mode and the multiplier are both visible in the input, and the contribution
is almost fixed given them (10 with reasoning off; with reasoning on, about 0 or about 20 depending on the
multiplier). An input-feature baseline built on these two features already predicts the contribution almost
perfectly, so no probe can beat it. Within reasoning off the contribution has no variance (30 of 30 answers were
10 in the local pilot, notes/exp4_local_pilot_20261127.md), so R² is not defined there. The criterion is not
weakened or reinterpreted; it is recorded as not met.

**Consequence.** By prereg.md §10, Exp. 4 as pre-registered is **not run**. The condition that failed is item 3.
Items 1 and 2 are met (`results/RESULTS.md`, Exp. 4 gate). Item 4 does not arise: there is no addendum
`prereg_exp4.md` and there will be no tag `v1.1-exp4`. Not running Exp. 4 is not a deviation (§10); this entry
records the decision and what is done instead.

**What is done instead.** A small steering study on the local 4-bit Qwen3-14B, **exploratory**, with no
confirmatory claims. Its plan is written down in advance in `notes/exp4_exploratory_plan.md` (the former draft
`prereg_exp4.md`, moved and rewritten). The plan is not a pre-registration and is not tagged. Results of the
study are labelled exploratory wherever they appear and are kept apart from `results/RESULTS.md` and from
`results/exp5/`.

**D14.** D14 is not edited. Its wording about a pre-registered Exp. 4 (the addendum, the tag `v1.1-exp4`, a
"confirmatory Exp. 4 run", and the conditions of §10 standing "as written" for an Exp. 4 that runs) is
superseded by this entry. What D14 says about the target still describes the exploratory study: it looks at the
individual-level compute-constraint effect on the local 4-bit Qwen3-14B, not at amplification, and the local
model is not the DeepInfra endpoint of Exp. 1, 2, 3 and 5.

**Not changed.** prereg.md, prereg_exp5.md, the tags `v1.0-frozen` and `exp5-frozen`.

**Expected impact.** None on Exp. 1 to 3 or Exp. 5. The project reports no pre-registered mitigation experiment.

**Correction note (28 Nov 2026, added after D15 was committed; D15 itself is not rewritten).** The development
seeds of the local pilot are generation seeds 0 to 11, not 0 to 4: the reasoning-on states used seeds 0 to 11
at multiplier 1.6 (seed 2 hit the 4,000-token limit and was skipped), and the steering grid used seeds 0 to 4.
D15 names no seeds; the first version of `notes/exp4_exploratory_plan.md` said 0 to 4 and is corrected.

## D16. Git history rewritten to remove one pilot log; two recorded commit hashes changed

**Date.** 11 Dec 2026, before the repository was made public.

**What.** The file `runs/pilot/exp5_gate_20261128.log` contained tracebacks with absolute paths of the machine
the runs were made on. It was removed from every commit that held it. The file was first added in commit
`4159476` (28 Nov 2026), so that commit and the eleven after it were rewritten and have new hashes. No other
file was changed by the rewrite: at every rewritten commit the tree is the old tree without that one file.

**Not changed.** The tags `v1.0-frozen` (`dd9b5b1`) and `exp5-frozen` (`927614e`). Both commits are older than
`4159476`, keep their hashes, and are still ancestors of `main`. prereg.md, prereg_exp5.md, all data, tables
and results.

**Recorded hashes that now point to rewritten commits.** These values are left as they were written at run
time and are not edited:

| Where | Old hash (as recorded) | Same commit after the rewrite |
|---|---|---|
| `data_manifest_20261128.json`, `results/exp5/run_info.json` | `78a92e0` | `dbe5493` |
| `notes/exp4_exploratory_plan.md`, `results/exp4_exploratory/` | `99849f6` | `0dd3c8a` |

Full mapping, old to new: `4159476` to `6c2e569`, `78a92e0` to `dbe5493`, `06e3bfd` to `e36f716`, `aabed26` to
`711d1f5`, `904d880` to `9ae9ca9`, `99849f6` to `0dd3c8a`, `ce6798b` to `130e30b`, `80749c2` to `4fd1eca`,
`f40591f` to `7007c28`, `495f57c` to `bb964ef`, `8cca331` to `eb0967c`.

**Expected impact.** None on any result. The old hashes can no longer be checked out from the public repository.
