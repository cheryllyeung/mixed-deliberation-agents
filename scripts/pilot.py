"""Pilot runner (dev data only). Needs OPENROUTER_API_KEY in .env or the environment.

Examples
  python scripts/pilot.py smoke --models anthropic/claude-haiku-4.5 qwen/qwen3-14b openai/gpt-oss-20b
  python scripts/pilot.py budget --model anthropic/claude-haiku-4.5 --n 10 --levels 8000 1024 0
  python scripts/pilot.py comprehension --model anthropic/claude-haiku-4.5 --budget 0 --mode working --n 10
  python scripts/pilot.py sm --model anthropic/claude-haiku-4.5 --budget 8000 --n 30 [--groupmates computer]
  python scripts/pilot.py oneshot --model anthropic/claude-haiku-4.5 --budgets 8000 0 --n 20
  python scripts/pilot.py groups --model anthropic/claude-haiku-4.5
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
load_dotenv(ROOT / ".env")

from engine.game import AgentConfig, run_live_group, run_replay, run_strategy_method  # noqa: E402
from engine.log import RunLogger, read_jsonl  # noqa: E402
from engine.models import OpenRouterModel  # noqa: E402
from engine.prompts import rules  # noqa: E402
from engine.sequences import human_sequences, shock_sequence, steady_sequence  # noqa: E402
from analysis.types import summarise_schedules, type_distribution  # noqa: E402

RUNS = ROOT / "runs" / "pilot"

# $ per million tokens (input, output), OpenRouter, verified 14 Nov 2026. Used only for cost estimates.
PRICES = {
    "anthropic/claude-haiku-4.5": (1.00, 5.00),
    "qwen/qwen3-14b": (0.12, 0.24),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.03, 0.14),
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


def agent(model, condition="control", budget=None, temperature=1.0, pressured=False, groupmates="human"):
    return AgentConfig(OpenRouterModel(model), model, condition=condition, reasoning_budget=budget,
                       temperature=temperature, is_pressured=pressured, groupmates=groupmates)


def cmd_smoke(a):
    for m in a.models:
        log = RunLogger(RUNS / f"smoke_{m.replace('/', '_')}.jsonl")
        out = run_strategy_method(agent(m), 3, log)
        df = read_jsonl(log.path)
        print(f"{m}: parsed {sum(o is not None for o in out)}/3, reasoning_tokens={df.reasoning_tokens.tolist()}, "
              f"latency_ms={df.latency_ms.round().tolist()}")


def cmd_budget(a):
    log = RunLogger(RUNS / f"budget_{a.model.replace('/', '_')}.jsonl")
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
    log = RunLogger(RUNS / f"sm_{a.model.replace('/', '_')}_{a.condition}_budget_{a.budget}{gm}{tag}.jsonl")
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


def cmd_groups(a):
    """Group pilot: live B and E<p> groups (agent 0 at pressure budget p), plus replay and shock runs."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    import pandas as pd
    base = parse_budget(a.base_budget)
    pressures = [parse_budget(t) for t in a.pressure_budgets]
    replay_budgets = [parse_budget(t) for t in a.replay_budgets]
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
        for b in replay_budgets:
            jobs.append(lambda i=i, b=b: replay_job("shock", b, f"s{i}", shock_sequence()))
    print(f"{len(jobs)} jobs (live groups + replays + shocks), running concurrently")
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(lambda f: f(), jobs))
    wall = time.time() - t0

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
        for rd in rs:
            print(f"      per-group trajectories: {[r_['contributions'] for r_ in rd]}")
    for kind in ["replay", "shock"]:
        rows = [r for r in results if r[0] == kind]
        if rows:
            print(f"\n== {kind}: focal contributions per round")
            for _, b, key, out in sorted(rows, key=lambda r: (str(r[1]), r[2])):
                print(f"  budget={b} {key}: focal {[o['focal'] for o in out]}  others-mean {[round(sum(o['others']) / 3, 1) for o in out]}")
    df = read_jsonl(log.path)
    df = df[df.ts >= t0]
    df["reasoning_budget"] = df.reasoning_budget.astype(str)
    print(f"\n== calls={len(df)} parse_failed={df.parse_failed.mean():.3f} retries={int(df.retries.sum())} "
          f"mean_output_tokens={df.output_tokens.mean():.0f} mean_reasoning_tokens={df.reasoning_tokens.mean():.0f} "
          f"mean_latency_ms={df.latency_ms.mean():.0f} wall_time={wall / 60:.1f} min est_cost_usd={estimate_cost(df):.2f}")
    print(df.groupby("reasoning_budget").agg(calls=("parsed", "size"), reasoning_tokens=("reasoning_tokens", "mean"),
                                             latency_ms=("latency_ms", "mean"), parse_failed=("parse_failed", "mean")).round(1))
    print("providers:", df.provider.value_counts().to_dict())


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


def cmd_comprehension(a):
    qs = json.loads((ROOT / "prompts/comprehension_questions.json").read_text())
    m = OpenRouterModel(a.model)
    log = RunLogger(RUNS / f"comprehension_{a.model.replace('/', '_')}.jsonl")
    run_id = f"comprehension_{a.mode}_budget_{a.budget}"
    correct = total = 0
    missed = {}
    for i in range(a.n):
        for qi, q in enumerate(qs):
            system = rules()
            user = q["q"] + COMPREHENSION_SUFFIX[a.mode]
            r = m.complete(system, user, temperature=1.0, reasoning_budget=a.budget, seed=i)
            ans = _last_json_answer(r.text)
            ok = ans == q["a"]
            correct += int(ok); total += 1
            if not ok:
                missed.setdefault(qi, []).append(ans)
            log.write(run_id=run_id, experiment="comprehension", mode=a.mode, model=a.model, reasoning_budget=a.budget,
                      temperature=1.0, seed=i, question_id=qi, question=q["q"], expected=q["a"],
                      prompt_system=system, prompt_user=user, raw_output=r.text, parsed=ans, correct=ok,
                      reasoning_tokens=r.reasoning_tokens, output_tokens=r.output_tokens, latency_ms=r.latency_ms,
                      provider=r.provider)
    print(f"{a.model} mode={a.mode} budget={a.budget}: comprehension accuracy {correct}/{total} = {correct / total:.3f} (threshold 0.90)")
    for qi, answers in sorted(missed.items()):
        print(f"  missed Q{qi} (expected {qs[qi]['a']}): {len(answers)}/{a.n} wrong, answers given {answers}")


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
    s = sub.add_parser("comprehension"); s.add_argument("--model", required=True); s.add_argument("--n", type=int, default=20)
    s.add_argument("--budget", type=parse_budget, default=None, help="reasoning: omit=provider default, 0=off, N=cap, low|medium|high=effort")
    s.add_argument("--mode", choices=list(COMPREHENSION_SUFFIX), default="direct",
                   help="direct = bare JSON answer; working = calculation in text, JSON on last line")
    a = ap.parse_args()
    {"smoke": cmd_smoke, "budget": cmd_budget, "sm": cmd_sm, "groups": cmd_groups, "comprehension": cmd_comprehension, "oneshot": cmd_oneshot}[a.cmd](a)
