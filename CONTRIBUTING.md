# Contributing

Project: "Does Pressure on One Agent Spread? Decision Pressure and Cooperation in LLM Groups".

Rules for anyone (person or coding agent) who changes this repository. They protect the
pre-registration: once a rule is broken the result cannot be repaired afterwards.

## Data

- Never open, read or use any `data/splits/*_test.csv` file before the git tag `v1.0-frozen` exists.
  Pilots, prompt tuning and any other choice made before the freeze use the `*_dev.csv` files only.
- Do not edit anything in `data/splits/`, and do not change `scripts/split_human_data.py` or its
  output. The SHA-256 checksums in `split_manifest.json` must stay valid.
- Never commit `.env` (API keys) or `data/human/` (raw human data). Both are in `.gitignore`; keep
  them there.

## Prompts

- Prompts must not contain leading words: cooperate, defect, fair, selfish, free ride. A test checks
  the rules and every condition text.
- A text condition that is compared with `neutral` must be within 6 words of it. A test checks this.
- Every change to prompt text or to a condition is noted explicitly in the commit message and in the
  summary of the work. After the freeze, every such change is also written to `deviations.md` with
  the date, the reason and the expected impact.

## Model calls

- Every model call goes through the call paths in `engine/game.py`, so that it is logged with the
  full prompt, raw output, parsed value, retries and token counts. Do not call a model client
  directly from a script.
- Each agent is an independent model call. Agents never communicate with each other, and never see
  the research question or the hypotheses.
- Use the cheap models only (Haiku 4.5, gpt-oss-20b, Qwen3-14B class).
- Open-weight models are pinned to one provider with fallbacks off: gpt-oss-20b on Darkbloom,
  Qwen3-14B on DeepInfra (`PINNED_PROVIDERS` in `engine/models.py`). Do not change a pin, enable
  fallbacks or substitute another model. Main runs are started from the config with no `--variant`;
  the `gpt_oss_deepinfra_bf16` variant in the configs is a record of an abandoned design.

## Design and analysis

- The group (or the replay sequence) is the unit of analysis for group experiments, never the agent.
- Main runs use at least 3 interleaved blocks: every block contains every cell, and the units of all
  cells are mixed in a seeded random order within a block. The experiment driver rejects a config
  with fewer than 3 blocks.

## Before committing

- Run `python -m pytest -q`. All tests must pass.
- Check `git status` and make sure `.env`, `data/human/` and main-run logs are not staged.
- Use short lowercase commit messages.
