# Deviations from the pre-registration

The pre-registration (`prereg.md`) is binding from the git tag `v1.0-frozen` (24 Nov 2026, commit `dd9b5b1`).
Every deviation after the tag is recorded here with its date, reason and expected impact, as §11 requires.
The pre-registered analysis is still reported in every case. The tag is never moved.

Entries marked "bug fix" do not change what the model sees or how outcomes are computed; under §11 they are
logged here but are not deviations from the analysis plan.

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
