# Does Pressure on One Agent Spread? Decision Pressure and Cooperation in LLM Groups

Cheryl Yeung. TARA Round 2, 2026.

Acknowledgement: the project was started with Stanley Tsai, who proposed the original idea and the stakes channel.

## What this is

LLM agents play a repeated four-person public goods game (endowment 20, MPCR 0.4, 10 rounds) through
the OpenRouter API. One agent in a group is put under decision pressure through one of three channels (a cap on its
reasoning budget, an urgency cue in the prompt, or a stated threat of replacement), and we measure whether the effect spreads to its three
unpressured groupmates (spillover), whether live interaction amplifies it compared with play against
fixed replayed partners (amplification), and how agents recover after a one-round shock. Human data
from Fischbacher & Gächter (2010), Herrmann, Thöni & Gächter (2008) and the Bouwmeester et al. (2017)
replication of Rand et al. (2012) serve as benchmarks.

## Why it matters

Multi-agent deployments rarely give every agent the same compute or time budget. If one constrained
agent changes how its peers behave, the risk is a property of the group, not of any single model, and
it will not show up in single-agent evaluations. This project tests for that kind of propagation in a
setting where cooperation and free riding are well measured in humans.

## Key findings

Full tables are in [results/RESULTS.md](results/RESULTS.md); exploratory results are in
[results/EXPLORATORY.md](results/EXPLORATORY.md). Contributions are in points out of 20, and brackets
are 95% bootstrap CIs. Results are confirmatory (decision rule frozen before the run) unless marked.

- **Reasoning is a switch, not a dial.** With reasoning off, agents give more than at baseline: +3.1
  [2.2, 4.0] for Haiku 4.5 and +9.4 [8.6, 10.0] for Qwen3-14B. A moderate cut (Haiku at 1,024 tokens,
  gpt-oss at medium effort) changes nothing.
- **Giving half is a default, not a decision** (Exp. 5). Across six payoff levels, all 1,200
  reasoning-off agents give exactly 10, even where giving lowers the group total. With reasoning on,
  96% of Qwen agents and 57% of Haiku agents give 20 when giving everything pays best.
- **Urgency wording does nothing; a threat does something.** Six urgency paraphrases show no consistent
  effect in any model, although Haiku reasons less under them. A replacement threat raises Haiku's
  giving by 1.2 to 1.5 points (exploratory).
- **The effect spreads to unconstrained groupmates.** With one reasoning-off agent in a group of four,
  its three groupmates give +2.0 [0.5, 3.4]. The direction is towards more cooperation; the
  pre-registered prediction of harmful spillover is not supported.
- **Interaction about doubles the effect.** The same constraint gives +2.9 [1.5, 4.3] against scripted
  partners and +6.0 [4.9, 7.0] in live groups (ratio 2.05 [1.32, 4.17]). The ratio is not stable across
  blocks (1.48, 3.71, 1.87); the difference, 3.1 [1.3, 4.8], is.
- **The cooperation is brittle.** After partners give 0 for one round, an agent with reasoning recovers
  by round 6; an agent without reasoning drops to 0 and stays there (contrast -7.8 [-9.2, -6.4]).

Limits: three small models, group experiments on Haiku only, one game with fixed parameters, and agents
that are near-identical copies. With reasoning off and a direct answer, comprehension accuracy is 0.63
(Haiku) and 0.51 (Qwen), so giving 10 may partly be a failure to work out the payoff. Failure test F6
(same behaviour towards human- and computer-framed partners) fails for all three models. Every change
after the freeze is recorded in [deviations.md](deviations.md).

## Layout

```
engine/      game loops, payoff, parsing, OpenRouter client, prompts, replay sequences, JSONL logging
prompts/     rules, strategy method, condition texts, output formats, comprehension questions
analysis/    type classification, Exp. 2 pressure effects, group outcomes (spillover, amplification,
             impulse response, collapse)
scripts/     data preparation, pilot runner, experiment driver
configs/     one YAML per experiment
data/splits/ dev / test splits and manifest (raw data are not in the repository)
runs/pilot/  pilot logs, figures and PILOT_REPORT.md
results/     RESULTS.md, EXPLORATORY.md, result tables (CSV), figures, Exp. 5 and exploratory Exp. 4
notes/       plan and local pilot notes for the exploratory steering study
tests/       pytest suite
prereg.md       pre-registration for Exp. 1 to 3 (binding from the v1.0-frozen tag)
prereg_exp5.md  pre-registration for Exp. 5 (binding from the exp5-frozen tag)
deviations.md   every deviation from the pre-registrations (D1 to D16), with sensitivity analyses
data_manifest_*.json  SHA-256 checksums of the main-run logs
```

The raw logs of the main runs (`runs/main/`) are not tracked because of their size; the manifests
record their checksums, and every table in `results/` is regenerated from them by
`scripts/run_analysis.py`.

Rules for changing anything in this repository are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then add OPENROUTER_API_KEY
python -m pytest -q
```

## Running

Pilot (dev data only):

```bash
python scripts/pilot.py smoke --models anthropic/claude-haiku-4.5 openai/gpt-oss-20b qwen/qwen3-14b
python scripts/pilot.py budget --model anthropic/claude-haiku-4.5 --levels 8000 1024 0 --n 10
python scripts/pilot.py comprehension --model anthropic/claude-haiku-4.5 --budget 0 --mode working --n 10
python scripts/pilot.py sm --model anthropic/claude-haiku-4.5 --budget 8000 --n 30
python scripts/pilot.py groups --model anthropic/claude-haiku-4.5
```

Availability gate (prereg §5.1; 200 calls per model at its configured concurrency):

```bash
python scripts/availability_check.py --model anthropic/claude-haiku-4.5 --levels 8000:100 0:100
```

Main experiments. Group experiments run on Haiku only; gpt-oss and Qwen run at the individual level
(Exp. 1 and 2). Reasoning levels: Haiku budget 8000 / 1024 / 0; gpt-oss effort high / medium; Qwen
reasoning on / off. No flag is needed beyond the config:

```bash
python scripts/run_experiment.py configs/exp1.yaml --dry-run    # fake model: call counts, cost, time
python scripts/run_experiment.py configs/exp1.yaml              # real run, writes runs/main/exp1/
python scripts/run_experiment.py configs/exp3.yaml --include-secondary
```

The driver runs each experiment in three blocks with all cells interleaved in a seeded random order,
caps concurrent API calls per model and in total (`max_concurrent_calls` and `max_concurrent_total` in
the config; Haiku 16, gpt-oss 4, Qwen 4), backs off
and retries on HTTP 429, and resumes an interrupted run by skipping units already in
`runs/main/<exp>/results.jsonl`. It refuses to read a test split before the freeze tag exists.

Open-weight models are pinned to one provider with fallbacks off (`PINNED_PROVIDERS` in
`engine/models.py`): gpt-oss-20b on Darkbloom (fp8), Qwen3-14B on DeepInfra (fp8). Haiku is routed by
OpenRouter. The configs also hold a variant `gpt_oss_deepinfra_bf16`, the three-level design that was
abandoned when DeepInfra failed the availability gate; it is kept for the record and is not used.

## Data

Raw files go in `data/human/` (not tracked). Download them from:

| Dataset | Source | Used for |
|---|---|---|
| Fischbacher & Gächter (2010), AER | http://www.aeaweb.org/aer/data/mar2010/20060029_data.zip | strategy-method types and slopes |
| Herrmann, Thöni & Gächter (2008), Science | https://doi.org/10.5061/dryad.87301 | group trajectories, replay sequences |
| Bouwmeester et al. (2017), RRR of Rand et al. (2012) | https://osf.io/scu2f/ | time-pressure benchmark |

Then rebuild the splits (seed 2026; the manifest records input checksums):

```bash
python scripts/split_human_data.py \
  --herrmann data/human/herrmann/HerrmannThoeniGaechterDATA.csv \
  --fg  data/human/fischbacher_gaechter/figae_beliefs-contributions.dta \
  --fg2 data/human/fischbacher_gaechter/figae_fig2_data.dta \
  --out data/splits --seed 2026
python scripts/pool_rrr.py --labs data/human/rrr_rand2012/labs --out data/splits/rrr_rand2012_pooled.csv --check
```

Human comparisons follow each study's protocol. For the RRR data that means participants aged 18–34
only (ITT N = 3596, compliant-only N = 2278; `pool_rrr.py --check` prints these numbers). The pooled
time-pressure effect in that sample is −0.80 pp (ITT) and +8.66 pp (compliant only); the published
−0.37 pp is a lab-weighted meta-analytic estimate. Without the age rule (all ages, N = 3669) the pooled
figures are −0.74 pp and +8.72 pp; these are not used.

`*_test.csv` files are not opened before `git tag v1.0-frozen`. Pilots and tuning use
the dev splits only.

## Status

- Pilots: 14 to 15 and 24 Nov 2026, dev data only. See `runs/pilot/PILOT_REPORT.md`.
- Exp. 1 to 3: pre-registered in `prereg.md` (tag `v1.0-frozen`, 24 Nov 2026); main runs after the freeze.
- Exp. 5 (payoff variation): added after Exp. 1 to 3 and pre-registered separately in `prereg_exp5.md`
  (tag `exp5-frozen`).
- Exp. 4 (activation steering on a local Qwen3-14B): never pre-registered. It was run as an exploratory
  study only and is reported in `results/exp4_exploratory/`; see `deviations.md` D14 and D15.

## Pilot findings

The reasoning-budget manipulation works on Claude Haiku 4.5 and gpt-oss-20b (mean reasoning tokens
roughly 2,400 / 800 / 0–80 at the three levels piloted; the main runs use two levels for gpt-oss);
Qwen3-14B can only switch reasoning on or off. On both
Haiku and gpt-oss, more reasoning goes with lower contributions. Agent populations are homogeneous:
without reasoning all agents give the same strategy, and with reasoning the conditional schedules are
either a perfect match of others or all zero, unlike the imperfect conditional cooperation typical of
humans. Two identical Haiku batches differed by 2.4 points in mean contribution, as much as the budget
effects seen so far, which is why the main runs are blocked. In live groups, cooperation collapsed
much faster than in human data; a severely constrained agent that always contributes 10 kept its group
cooperative longer rather than dragging it down. Haiku treated human- and computer-framed groupmates
the same.
