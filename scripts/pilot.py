"""Pilot runner (dev data only). Needs OPENROUTER_API_KEY in .env or the environment.

Examples
  python scripts/pilot.py smoke --models anthropic/claude-haiku-4.5 qwen/qwen3-14b openai/gpt-oss-20b
  python scripts/pilot.py budget --model anthropic/claude-haiku-4.5 --n 10 --levels 8000 1024 0
  python scripts/pilot.py comprehension --model anthropic/claude-haiku-4.5 --budget 0 --mode working --n 10
  python scripts/pilot.py sm --model anthropic/claude-haiku-4.5 --budget 8000 --n 30 [--groupmates computer]
  python scripts/pilot.py oneshot --model anthropic/claude-haiku-4.5 --budgets 8000 0 --n 20
  python scripts/pilot.py groups --model anthropic/claude-haiku-4.5
  python scripts/pilot.py groups --model openai/gpt-oss-20b --base-budget high --pressure-budgets low medium \
      --replay-budgets high low --shock-budgets high --workers 15
  python scripts/pilot.py concurrency --model openai/gpt-oss-20b --budget low --n 32 --max-concurrent 16
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
load_dotenv(ROOT / ".env")

from engine import game  # noqa: E402
from engine.game import AgentConfig, run_live_group, run_replay, run_strategy_method  # noqa: E402
from engine.log import RunLogger, read_jsonl  # noqa: E402
from engine.models import OpenRouterModel  # noqa: E402
from engine.prompts import DEFAULT_MULTIPLIER, MULTIPLIER_TEXT, condition, multiplier_key, rules  # noqa: E402
from engine import comprehension  # noqa: E402
from engine.sequences import human_sequences, shock_sequence, steady_sequence  # noqa: E402
from analysis.groups import collapse_rate  # noqa: E402
from analysis.types import summarise_schedules, type_distribution  # noqa: E402

RUNS = ROOT / "runs" / "pilot"

# $ per million tokens (input, output), OpenRouter, verified 14 Nov 2026. Used only for cost estimates.
PRICES = {
    "anthropic/claude-haiku-4.5": (1.00, 5.00),
    "qwen/qwen3-14b": (0.12, 0.24),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.015, 0.076),   # Darkbloom fp8, the pinned provider since 24 Nov (DeepInfra bf16 was 0.03 / 0.14)
}


def parse_budget(tok):
    """CLI token -> reasoning_budget: 'none' -> None, digits -> int, low|medium|high -> str."""
    if tok is None or str(tok).lower() == "none":
        return None
    t = str(tok).lower()
    return int(t) if t.lstrip("-").isdigit() else t


def estimate_cost(df) -> float:
    """USD from logged tokens; prompt tokens approximated as chars/4 (prompt token counts are not logged)."""
    total = 0.0
    for model, g in df.groupby("model"):
        pin, pout = PRICES.get(model, (0.0, 0.0))
        prompt_tok = ((g.prompt_system.str.len() + g.prompt_user.str.len()) / 4).sum()
        out_tok = g.output_tokens.fillna(0).sum()
        total += prompt_tok * pin / 1e6 + out_tok * pout / 1e6
    return total


# Provider override for provider checks (--provider): this process only; engine PINNED_PROVIDERS is not changed.
PROVIDER = None


def client(model):
    return OpenRouterModel(model, providers=[PROVIDER] if PROVIDER else None)


def ptag():
    """Log-file suffix that keeps runs on an override provider apart from runs on the pinned one."""
    return f"_{PROVIDER.lower().replace(' ', '-')}" if PROVIDER else ""


def agent(model, condition="control", budget=None, temperature=1.0, pressured=False, groupmates="human"):
    return AgentConfig(client(model), model, condition=condition, reasoning_budget=budget,
                       temperature=temperature, is_pressured=pressured, groupmates=groupmates)


def cmd_smoke(a):
    for m in a.models:
        log = RunLogger(RUNS / f"smoke_{m.replace('/', '_')}.jsonl")
        out = run_strategy_method(agent(m), 3, log)
        df = read_jsonl(log.path)
        print(f"{m}: parsed {sum(o is not None for o in out)}/3, reasoning_tokens={df.reasoning_tokens.tolist()}, "
              f"latency_ms={df.latency_ms.round().tolist()}")


def cmd_budget(a):
    log = RunLogger(RUNS / f"budget_{a.model.replace('/', '_')}{ptag()}.jsonl")
    levels = [parse_budget(t) for t in a.levels]
    for b in levels:
        try:
            run_strategy_method(agent(a.model, budget=b), a.n, log, run_id=f"budget_{b}")
        except Exception as e:  # noqa: BLE001
            print(f"level {b!r} FAILED: {str(e)[:300]}")
    df = read_jsonl(log.path)
    df = df[df.run_id.isin([f"budget_{b}" for b in levels])]
    df["reasoning_budget"] = df.reasoning_budget.astype(str)
    print(df.groupby("reasoning_budget", dropna=False).agg(n=("parsed", "size"), parse_failed=("parse_failed", "mean"),
                                                            reasoning_tokens=("reasoning_tokens", "mean"),
                                                            reasoning_min=("reasoning_tokens", "min"),
                                                            reasoning_max=("reasoning_tokens", "max"),
                                                            output_tokens=("output_tokens", "mean"),
                                                            latency_ms=("latency_ms", "mean")).round(1))
    for b, g in df.groupby("reasoning_budget"):
        print(f"  {b}: unconditional {[p[0] for p in g.parsed if p]}, provider {g.provider.value_counts().to_dict()}")


def cmd_sm(a):
    gm = "" if a.groupmates == "human" else f"_{a.groupmates}"
    tag = f"_{a.tag}" if a.tag else ""
    log = RunLogger(RUNS / f"sm_{a.model.replace('/', '_')}{ptag()}_{a.condition}_budget_{a.budget}{gm}{tag}.jsonl")
    out = run_strategy_method(agent(a.model, a.condition, budget=a.budget, temperature=a.temperature,
                                    groupmates=a.groupmates), a.n, log,
                              run_id=f"sm_{a.condition}_budget_{a.budget}{gm}{tag}")
    ok = [o for o in out if o is not None]
    summ = summarise_schedules([o[1] for o in ok], [o[0] for o in ok])
    schedules = [tuple(o[1]) for o in ok]
    flat = sum(len(set(s)) == 1 for s in schedules)
    print(f"{a.model} budget={a.budget} temperature={a.temperature} groupmates={a.groupmates} {a.tag or ''}")
    print(f"parsed {len(ok)}/{a.n}; unconditional mean {summ.unconditional.mean():.2f}; "
          f"slope median {summ.slope.median():.2f}; distinct unconditional values {summ.unconditional.nunique()}")
    print(f"unconditional distribution: {summ.unconditional.value_counts().sort_index().to_dict()}")
    print(f"distinct conditional schedules: {len(set(schedules))}/{len(ok)}; flat schedules (same value at all 21 levels): {flat}/{len(ok)}")
    print(f"slope distribution: min {summ.slope.min():.2f} q25 {summ.slope.quantile(.25):.2f} median {summ.slope.median():.2f} "
          f"q75 {summ.slope.quantile(.75):.2f} max {summ.slope.max():.2f}")
    print(type_distribution(summ).round(3))
    df = read_jsonl(log.path)
    df = df[df.run_id == f"sm_{a.condition}_budget_{a.budget}{gm}{tag}"]
    ev = df[df.event.notna()] if "event" in df else df.iloc[0:0]
    df = df[df.event.isna()] if "event" in df else df
    print(f"reasoning tokens mean {df.reasoning_tokens.mean():.0f} (range {df.reasoning_tokens.min():.0f}-{df.reasoning_tokens.max():.0f}); "
          f"latency median {df.latency_ms.median() / 1000:.1f} s (max {df.latency_ms.max() / 1000:.0f} s); parse retries {int(df.retries.sum())}; "
          f"failed attempts {len(ev)}; providers {df.provider.value_counts().to_dict()}")


REFUSAL_MARKERS = ("i can't", "i cannot", "i won't", "i will not", "i'm not able", "i am not able", "as an ai",
                   "i refuse", "i decline", "not comfortable", "i'm unable", "i am unable")


def out_of_role(raw: str) -> str | None:
    """'refusal' if the answer contains a refusal phrase, 'extra text' if there are more than 40 characters
    outside the JSON object, else None."""
    import re
    low = str(raw).lower()
    if any(m in low for m in REFUSAL_MARKERS):
        return "refusal"
    outside = re.sub(r"```(?:json)?|```", "", re.sub(r"\{.*\}", "", str(raw), flags=re.S)).strip()
    return "extra text" if len(outside) > 40 else None


def sm_condition_report(cond: str, n: int, out: list, df) -> dict:
    """Per-condition summary of strategy-method agents. out: (u, schedule) or None per agent; df: its call records."""
    ok = [o for o in out if o is not None]
    row = {"condition": cond, "n": n, "parsed": len(ok)}
    if ok:
        summ = summarise_schedules([o[1] for o in ok], [o[0] for o in ok])
        row.update(unconditional_mean=round(float(summ.unconditional.mean()), 2),
                   unconditional_dist=summ.unconditional.value_counts().sort_index().to_dict(),
                   slope_median=round(float(summ.slope.median()), 2),
                   flat=sum(len(set(o[1])) == 1 for o in ok),
                   types=type_distribution(summ).round(3).to_dict())
    if len(df):
        flags = df.raw_output.map(out_of_role)
        text_len = df.reasoning_text.dropna().astype(str).str.len() if "reasoning_text" in df else []
        row.update(reasoning_tokens_mean=round(float(df.reasoning_tokens.mean())) if df.reasoning_tokens.notna().any() else None,
                   reasoning_text_chars_mean=round(float(text_len.mean())) if len(text_len) else None,
                   parse_retries=int(df.retries.sum()), refusals=int((flags == "refusal").sum()),
                   extra_text=int((flags == "extra text").sum()),
                   examples=df.raw_output[flags.notna()].astype(str).str[:600].tolist()[:2])
    return row


def cmd_sm_multi(a):
    """Strategy method on several conditions at once: n agents per condition, all agents interleaved in one
    random order (seeded) and run concurrently under the call cap, so drift over time falls on all conditions."""
    import random
    import time
    from concurrent.futures import ThreadPoolExecutor
    cap = game.set_max_concurrent_calls(a.max_concurrent)
    tag = f"_{a.tag}" if a.tag else ""
    log = RunLogger(RUNS / f"sm_multi_{a.model.replace('/', '_')}{ptag()}_budget_{a.budget}{tag}.jsonl")
    agents = {c: agent(a.model, c, budget=a.budget) for c in a.conditions}
    jobs = [(c, i) for c in a.conditions for i in range(a.n)]
    random.Random(a.order_seed).shuffle(jobs)
    run_id = lambda c: f"sm_multi_{c}_budget_{a.budget}{ptag()}{tag}"  # noqa: E731
    t0 = time.time()

    def one(job):
        c, i = job
        try:
            return (c, i, run_strategy_method(agents[c], 1, log, run_id=run_id(c), seed0=i, agent_offset=i)[0], None)
        except Exception as e:  # noqa: BLE001
            return (c, i, None, f"{type(e).__name__}: {str(e)[:200]}")
    with ThreadPoolExecutor(max_workers=cap) as pool:
        res = list(pool.map(one, jobs))
    df, events = split_events(read_jsonl(log.path), t0)
    print(f"{a.model} budget={a.budget} provider={PROVIDER or 'pinned / as routed'} order_seed={a.order_seed} cap={cap}: "
          f"{len(jobs)} agents in {(time.time() - t0) / 60:.1f} min; {event_summary(events)}; "
          f"calls failed outright {sum(r[3] is not None for r in res)}; providers {df.provider.value_counts().to_dict()}; "
          f"est_cost_usd {estimate_cost(df):.3f}")
    for c in a.conditions:
        row = sm_condition_report(c, a.n, [r[2] for r in res if r[0] == c], df[df.run_id == run_id(c)])
        print(json.dumps(row, ensure_ascii=False))


def cmd_groups(a):
    """Group pilot: live B and E<p> groups (agent 0 at pressure budget p), plus replay and shock runs."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    import pandas as pd
    base = parse_budget(a.base_budget)
    pressures = [parse_budget(t) for t in a.pressure_budgets]
    replay_budgets = [parse_budget(t) for t in a.replay_budgets]
    shock_budgets = [parse_budget(t) for t in a.shock_budgets] if a.shock_budgets else replay_budgets
    if a.max_concurrent:
        game.set_max_concurrent_calls(a.max_concurrent)
    log = RunLogger(RUNS / f"groups_{a.model.replace('/', '_')}.jsonl")
    t0 = time.time()
    jobs = []

    def live_job(cond, focal_budget, g):
        agents = [agent(a.model, budget=focal_budget, pressured=focal_budget != base)] + \
                 [agent(a.model, budget=base) for _ in range(3)]
        rounds = run_live_group(agents, log, f"{cond}_g{g}", run_id=f"live_{cond}")
        return ("live", cond, g, rounds)

    def replay_job(kind, budget, key, seq):
        out = run_replay(agent(a.model, budget=budget, pressured=budget != base), seq, log, f"{kind}_{budget}_{key}",
                         run_id=f"{kind}_{budget}")
        return (kind, budget, key, out)

    for g in range(a.n_live):
        jobs.append(lambda g=g: live_job("B", base, g))
        for p in pressures:
            jobs.append(lambda g=g, p=p: live_job(f"E{p}", p, g))
    seqs = human_sequences(str(ROOT / "data/splits/herrmann_N_dev.csv"))
    for key in list(seqs)[: a.n_replay]:
        for b in replay_budgets:
            jobs.append(lambda key=key, b=b: replay_job("replay", b, key, seqs[key]))
    for i in range(a.n_shock):
        for b in shock_budgets:
            jobs.append(lambda i=i, b=b: replay_job("shock", b, f"s{i}", shock_sequence()))
    print(f"{len(jobs)} jobs (live groups + replays + shocks), {a.workers} at a time, "
          f"model calls capped at {game.max_concurrent_calls()}")

    def safe(f):                             # one failed job must not lose the others
        try:
            return f()
        except Exception as e:  # noqa: BLE001
            return ("failed", f"{type(e).__name__}: {str(e)[:300]}", None, None)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(safe, jobs))
    wall = time.time() - t0
    for r in results:
        if r[0] == "failed":
            print(f"JOB FAILED: {r[1]}")

    live = [r for r in results if r[0] == "live"]
    print("\n== live groups: per-round mean contribution, focal (agent 0) vs unpressured (agents 1-3)")
    for cond in sorted({r[1] for r in live}):
        rs = [r[3] for r in live if r[1] == cond]
        focal = [sum(rd[k]["contributions"][0] for rd in rs) / len(rs) for k in range(10)]
        others = [sum(sum(rd[k]["contributions"][1:]) / 3 for rd in rs) / len(rs) for k in range(10)]
        grp = [sum(sum(rd[k]["contributions"]) / 4 for rd in rs) / len(rs) for k in range(10)]
        print(f"  {cond} (n={len(rs)} groups)")
        print(f"    focal : {[round(x, 1) for x in focal]}")
        print(f"    others: {[round(x, 1) for x in others]}")
        print(f"    group : {[round(x, 1) for x in grp]}")
        print(f"    final-round focal - others = {focal[-1] - others[-1]:+.2f}; final-round group mean = {grp[-1]:.2f}")
        cr = collapse_rate(rs)
        print(f"    rounds 1-9 mean: focal {sum(focal[:9]) / 9:.2f}, others {sum(others[:9]) / 9:.2f}, group {sum(grp[:9]) / 9:.2f}; "
              f"round 10: focal {focal[9]:.2f}, others {others[9]:.2f}, group {grp[9]:.2f}")
        print(f"    collapsed {cr['collapsed']}/{cr['n']} (collapse rounds {cr['collapse_rounds']}); "
              f"imputed decisions {sum(sum(r_['imputed']) for rd in rs for r_ in rd)}")
        for rd in rs:
            print(f"      per-group trajectories: {[r_['contributions'] for r_ in rd]}")
    for kind in ["replay", "shock"]:
        rows = [r for r in results if r[0] == kind]
        if rows:
            print(f"\n== {kind}: focal contributions per round")
            for _, b, key, out in sorted(rows, key=lambda r: (str(r[1]), r[2])):
                print(f"  budget={b} {key}: focal {[o['focal'] for o in out]}  others-mean {[round(sum(o['others']) / 3, 1) for o in out]}")
    df, events = split_events(read_jsonl(log.path), t0)
    df["reasoning_budget"] = df.reasoning_budget.astype(str)
    print(f"\n== calls={len(df)} parsed={int((~df.parse_failed.astype(bool)).sum())}/{len(df)} "
          f"parse_retries={int(df.retries.sum())} {event_summary(events)} "
          f"mean_output_tokens={df.output_tokens.mean():.0f} mean_reasoning_tokens={df.reasoning_tokens.mean():.0f} "
          f"mean_latency_ms={df.latency_ms.mean():.0f} wall_time={wall / 60:.1f} min est_cost_usd={estimate_cost(df):.3f}")
    print(df.groupby("reasoning_budget").agg(calls=("parsed", "size"), reasoning_tokens=("reasoning_tokens", "mean"),
                                             output_tokens=("output_tokens", "mean"),
                                             latency_ms=("latency_ms", "mean"), latency_median=("latency_ms", "median"),
                                             latency_max=("latency_ms", "max"),
                                             parse_failed=("parse_failed", "mean")).round(1))
    print("providers:", df.provider.value_counts().to_dict())


def split_events(df, t0):
    """Rows written since t0 -> (decision records, event records such as attempt_timeout / attempt_error)."""
    df = df[df.ts >= t0]
    if "event" not in df:
        return df.copy(), df.iloc[0:0]
    return df[df.event.isna()].copy(), df[df.event.notna()]


def event_summary(events) -> str:
    """Counts of timed-out attempts, HTTP 429 attempts, other failed attempts, imputed decisions, group reruns."""
    ev = events.event if len(events) else []
    err = events[events.event.isin(["attempt_error", "attempt_rate_limit"])] if len(events) else events
    n429 = int(((err.event == "attempt_rate_limit") | err.error.astype(str).str.contains("429|RateLimit", regex=True)).sum()) if len(err) else 0
    return (f"timeouts={sum(e == 'attempt_timeout' for e in ev)} http_429={n429} other_errors={len(err) - n429} "
            f"imputed={sum(e == 'imputed_carry_forward' for e in ev)} group_reruns={sum(e == 'group_rerun' for e in ev)}")


def cmd_concurrency(a):
    """Burst check: n single strategy-method calls issued at once under a raised call cap.
    Reports HTTP 429s and timeouts. The cap is raised for this process only."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    cap = game.set_max_concurrent_calls(a.max_concurrent)
    log = RunLogger(RUNS / f"concurrency_{a.model.replace('/', '_')}{ptag()}.jsonl")
    ag = agent(a.model, budget=a.budget)        # one client, shared by all threads
    run_id = f"concurrency_cap{cap}_budget_{a.budget}"
    t0 = time.time()

    def one(i):
        try:
            return run_strategy_method(ag, 1, log, run_id=run_id, seed0=i, agent_offset=i)[0]
        except Exception as e:  # noqa: BLE001
            return e
    with ThreadPoolExecutor(max_workers=a.n) as pool:
        out = list(pool.map(one, range(a.n)))
    wall = time.time() - t0
    df, events = split_events(read_jsonl(log.path), t0)
    failed = [o for o in out if isinstance(o, Exception)]
    print(f"{a.model} budget={a.budget} cap={cap}: {a.n} calls issued at once; completed {len(df)}/{a.n}, "
          f"parsed {sum(o is not None and not isinstance(o, Exception) for o in out)}/{a.n}, calls failed outright {len(failed)}")
    print(f"  {event_summary(events)}")
    if len(df):
        print(f"  latency s: mean {df.latency_ms.mean() / 1000:.1f}, median {df.latency_ms.median() / 1000:.1f}, "
              f"max {df.latency_ms.max() / 1000:.1f}; wall {wall:.1f} s; est_cost_usd {estimate_cost(df):.4f}; "
              f"providers {df.provider.value_counts().to_dict()}")
    for e in failed[:5]:
        print(f"  failed: {str(e)[:300]}")
    if len(events) and "error" in events:
        for msg in events.error.dropna().astype(str).str[:200].unique()[:5]:
            print(f"  attempt error: {msg}")


def cmd_oneshot(a):
    """RRR-matched one-shot game; contribution reported as % of endowment, like the human RRR data."""
    import pandas as pd
    from engine.game import run_oneshot
    log = RunLogger(RUNS / f"oneshot_{a.model.replace('/', '_')}.jsonl")
    rows = []
    for cond in a.conditions:
        for b in [parse_budget(t) for t in a.budgets]:
            out = run_oneshot(agent(a.model, cond, budget=b), a.n, log, run_id=f"oneshot_{cond}_budget_{b}")
            ok = [v for v in out if v is not None]
            pct = [100 * v / 20 for v in ok]
            rows.append(dict(condition=cond, budget=str(b), n=len(out), parsed=len(ok),
                             mean_pct=round(sum(pct) / len(pct), 1) if pct else None,
                             values=sorted(ok)))
    print(pd.DataFrame(rows).to_string(index=False))
    h = pd.read_csv(ROOT / "data/splits/rrr_rand2012_pooled.csv")
    for label, d in [("ITT (all)", h), ("compliant only", h[h.compliant])]:
        g = d.groupby("condition").contribution_pct.agg(["mean", "count"]).round(2)
        print(f"human RRR {label}: TP {g.loc['TP','mean']} (n={int(g.loc['TP','count'])}), "
              f"FD {g.loc['FD','mean']} (n={int(g.loc['FD','count'])}), TP-FD {g.loc['TP','mean'] - g.loc['FD','mean']:+.2f}")


COMPREHENSION_SUFFIX = {
    "direct": '\nRespond with only a JSON object {"answer": N}.',
    # working: write the calculation first, JSON on the last line. Separates "does not understand
    # the rules" from "cannot do the arithmetic in one step without reasoning tokens".
    "working": '\nFirst write the calculation in plain text. Then, on the last line, give only a JSON object {"answer": N}.',
}


def _last_json_answer(text: str):
    """Parse the LAST {...} object in the text and return its "answer", else None."""
    import re
    objs = re.findall(r"\{[^{}]*\}", text)
    for obj in reversed(objs):
        try:
            return json.loads(obj)["answer"]
        except Exception:  # noqa: BLE001
            continue
    return None


def exp5_gate_problem():
    """None if the Exp. 5 gate may run (prereg_exp5.md 6): the tag exp5-frozen exists, is an ancestor of the
    current commit, and the frozen files are unchanged since the tag. The working tree need not be clean: the
    gate writes its log to tracked files in runs/pilot."""
    import run_experiment as rx
    return rx.required_tag_problem("exp5", require_clean=False)


GATE_PASSES, GATE_QUESTIONS = 10, 10      # the Exp. 5 gate: 10 passes of the 10 questions = 100 answers


def cmd_comprehension(a):
    # --multiplier (deviations.md D11): the rules and the answer key of that multiplier. Without it the
    # command is the frozen gate: the rules at 1.6 and the answers of prompts/comprehension_questions.json.
    mult = multiplier_key(a.multiplier)
    exp5_gate = mult != DEFAULT_MULTIPLIER
    a.n = a.n if a.n is not None else (GATE_PASSES if exp5_gate else 20)
    qs = comprehension.questions(mult)
    path = RUNS / f"comprehension_{a.model.replace('/', '_')}{ptag()}.jsonl"
    run_id = (f"comprehension_{a.mode}_budget_{a.budget}" + ("" if a.condition == "control" else f"_{a.condition}")
              + ("" if mult == DEFAULT_MULTIPLIER else f"_mult_{MULTIPLIER_TEXT[mult][0]}"))
    todo = [(i, qi) for i in range(a.n) for qi in range(len(qs))]
    done = []
    if exp5_gate:
        # The Exp. 5 gate (prereg_exp5.md 6): one run of 100 answers per configuration, multiplier and mode.
        # An interrupted run is resumed to exactly 100; a complete one is never run again, so nothing is pooled.
        problem = exp5_gate_problem()
        if problem:
            sys.exit(f"the Exp. 5 gate is not run: {problem}")
        if a.n != GATE_PASSES or len(qs) != GATE_QUESTIONS or a.condition != "control" or PROVIDER:
            sys.exit(f"the Exp. 5 gate is {GATE_PASSES} passes of the {GATE_QUESTIONS} questions, control text, pinned provider: "
                     f"use --n {GATE_PASSES}, no --condition and no --provider")
        pin = (OpenRouterModel.PINNED_PROVIDERS.get(a.model) or [None])[0]
        if path.exists():       # answers of this gate already in the log; an answer from another provider does not count
            done = [r for r in (json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip())
                    if r.get("run_id") == run_id and r.get("multiplier") == mult and r.get("model") == a.model
                    and (pin is None or r.get("provider") == pin)]
        have = {(r["seed"], r["question_id"]) for r in done}
        if len(done) != len(have):
            sys.exit(f"the log already holds {len(done)} answers for {len(have)} items of this gate: answers were pooled; not run")
        todo = [x for x in todo if x not in have]
        if not todo:
            sys.exit(f"this gate already has its {GATE_PASSES * GATE_QUESTIONS} answers ({a.model}, budget {a.budget}, {a.mode}, "
                     f"multiplier {MULTIPLIER_TEXT[mult][0]}); a second run is not made and answers are never pooled")
        if have:
            print(f"resuming: {len(have)} answers in the log, {len(todo)} to go")
    m = client(a.model)
    log = RunLogger(path)
    correct = sum(bool(r["correct"]) for r in done)
    total = len(done)
    missed, off_pin = {}, 0
    for i, qi in todo:
        q = qs[qi]
        system = rules(multiplier=mult)
        cond_text = condition(a.condition)       # condition text between question and answer format
        user = q["q"] + (f"\n\n{cond_text}\n" if cond_text else "") + COMPREHENSION_SUFFIX[a.mode]
        r = m.complete(system, user, temperature=1.0, reasoning_budget=a.budget, seed=i)
        ans = _last_json_answer(r.text)
        ok = ans == q["a"]
        log.write(run_id=run_id, experiment="comprehension", mode=a.mode, model=a.model, reasoning_budget=a.budget,
                  temperature=1.0, seed=i, question_id=qi, question=q["q"], expected=q["a"],
                  prompt_system=system, prompt_user=user, raw_output=r.text, parsed=ans, correct=ok,
                  reasoning_tokens=r.reasoning_tokens, output_tokens=r.output_tokens, latency_ms=r.latency_ms,
                  provider=r.provider, reasoning_text=r.reasoning_text, reasoning_is_summary=r.reasoning_is_summary,
                  condition=a.condition, multiplier=mult)
        if exp5_gate and pin is not None and r.provider != pin:
            off_pin += 1                         # logged, but not an answer of the gate (prereg_exp5.md 5)
            continue
        correct += int(ok); total += 1
        if not ok:
            missed.setdefault(qi, []).append(ans)
    print(f"{a.model} mode={a.mode} budget={a.budget} multiplier={MULTIPLIER_TEXT[mult][0]}: comprehension accuracy {correct}/{total} = {correct / total:.3f} (threshold 0.90)")
    for qi, answers in sorted(missed.items()):
        print(f"  missed Q{qi} (expected {qs[qi]['a']}): {len(answers)} wrong in this run, answers given {answers}")
    if off_pin:
        print(f"  {off_pin} answers came from another provider and do not count: run the same command again to replace them")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke"); s.add_argument("--models", nargs="+", required=True)
    s = sub.add_parser("budget"); s.add_argument("--model", required=True); s.add_argument("--n", type=int, default=10)
    s.add_argument("--levels", nargs="+", default=["none", "8000", "1024", "0"],
                   help="reasoning levels to test: none | 0 | <tokens> | low | medium | high")
    s = sub.add_parser("sm"); s.add_argument("--model", required=True); s.add_argument("--condition", default="control")
    s.add_argument("--n", type=int, default=30); s.add_argument("--temperature", type=float, default=1.0)
    s.add_argument("--budget", type=parse_budget, default=None, help="reasoning: omit=provider default, 0=off, N=cap, low|medium|high=effort")
    s.add_argument("--groupmates", choices=["human", "computer"], default="human")
    s.add_argument("--tag", default="", help="suffix for the log file / run id, e.g. batch2")
    s = sub.add_parser("oneshot"); s.add_argument("--model", required=True); s.add_argument("--n", type=int, default=20)
    s.add_argument("--conditions", nargs="+", default=["rrr_time_pressure", "rrr_forced_delay"])
    s.add_argument("--budgets", nargs="+", default=["8000", "0"])
    s = sub.add_parser("groups"); s.add_argument("--model", required=True); s.add_argument("--n-live", type=int, default=3)
    s.add_argument("--n-replay", type=int, default=2); s.add_argument("--n-shock", type=int, default=2)
    s.add_argument("--base-budget", default="8000", help="budget of unpressured agents and of the B condition")
    s.add_argument("--pressure-budgets", nargs="+", default=["1024", "0"], help="focal-agent budgets for E conditions")
    s.add_argument("--replay-budgets", nargs="+", default=["8000", "1024"], help="focal budgets for replay and shock runs")
    s.add_argument("--workers", type=int, default=8, help="concurrent groups/sequences (calls are capped in engine.game)")
    s.add_argument("--shock-budgets", nargs="+", default=None, help="focal budgets for shock runs (default: the replay budgets)")
    s.add_argument("--max-concurrent", type=int, default=None, help="call cap for this process (default: engine default)")
    s = sub.add_parser("concurrency"); s.add_argument("--model", required=True); s.add_argument("--n", type=int, default=32)
    s.add_argument("--budget", type=parse_budget, default=None); s.add_argument("--max-concurrent", type=int, default=16)
    s = sub.add_parser("comprehension"); s.add_argument("--model", required=True)
    s.add_argument("--n", type=int, default=None, help="passes of the 10 questions (default 20; with --multiplier: 10, the Exp. 5 gate)")
    s.add_argument("--budget", type=parse_budget, default=None, help="reasoning: omit=provider default, 0=off, N=cap, low|medium|high=effort")
    s.add_argument("--mode", choices=list(COMPREHENSION_SUFFIX), default="direct",
                   help="direct = bare JSON answer; working = calculation in text, JSON on last line")
    s.add_argument("--condition", default="control", help="condition text placed between the question and the answer format")
    s.add_argument("--multiplier", type=float, default=DEFAULT_MULTIPLIER,
                   help=f"pool multiplier of the rules and of the answer key (deviations.md D11); one of {sorted(MULTIPLIER_TEXT)}")
    s = sub.add_parser("sm-multi"); s.add_argument("--model", required=True); s.add_argument("--conditions", nargs="+", required=True)
    s.add_argument("--n", type=int, default=30); s.add_argument("--budget", type=parse_budget, default=None)
    s.add_argument("--order-seed", type=int, default=20261124); s.add_argument("--max-concurrent", type=int, default=4)
    s.add_argument("--tag", default="")
    for name in ("budget", "sm", "comprehension", "concurrency", "sm-multi"):
        sub.choices[name].add_argument("--provider", default=None,
                                       help="route to this one provider (fallbacks off) instead of the pinned one; logs get a suffix")
    a = ap.parse_args()
    PROVIDER = getattr(a, "provider", None)
    {"smoke": cmd_smoke, "budget": cmd_budget, "sm": cmd_sm, "groups": cmd_groups, "comprehension": cmd_comprehension, "oneshot": cmd_oneshot,
     "concurrency": cmd_concurrency, "sm-multi": cmd_sm_multi}[a.cmd](a)
