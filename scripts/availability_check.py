"""Availability gate (prereg section 5.1). Dev data only.

A model is included in an experiment only if, in a 200-call test at its configured concurrency on its
pinned provider, at least 95% of calls complete within the retry policy (engine.models.OpenRouterModel:
3 attempts for timeouts and other errors, 6 attempts with back-off for HTTP 429).

    python scripts/availability_check.py --model anthropic/claude-haiku-4.5 --levels 8000:100 0:100
    python scripts/availability_check.py --model qwen/qwen3-14b --levels 0:200 none:40
    python scripts/availability_check.py --model openai/gpt-oss-20b --levels low:20 high:20 --provider SiliconFlow

--levels takes reasoning_level:calls pairs. Calls are single strategy-method decisions (control text) issued
through engine.game, so every attempt, failed or not, is one line in runs/pilot/availability_<model>.jsonl.
The concurrency is the model's max_concurrent_calls in --config unless --max-concurrent is given.
--provider routes to one other provider with fallbacks off, for this process only; it is a provider
check, not the gate, and its log file carries the provider name.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pilot  # noqa: E402  (loads .env; shares the client, log helpers and cost estimate)
from engine import game  # noqa: E402
from engine.game import run_strategy_method  # noqa: E402
from engine.log import RunLogger, read_jsonl  # noqa: E402
from engine.models import OpenRouterModel  # noqa: E402

THRESHOLD = 0.95


def verdict(completed: int, n: int, threshold: float = THRESHOLD) -> bool:
    return n > 0 and completed / n >= threshold


def level_key(b) -> str:
    """One spelling per reasoning level, whatever type the JSONL reader gave it (None / NaN, 0 / 0.0, "low")."""
    if b is None or (isinstance(b, float) and b != b):
        return "None"
    return str(int(b)) if isinstance(b, (int, float)) else str(b)


def run_check(model: str, levels: list[tuple], cap: int, log: RunLogger, make_agent, run_tag: str = "",
              expected_provider: str | None = None) -> dict:
    """levels: [(reasoning_budget, n_calls)]. All calls are queued at once; at most cap are in flight."""
    game.set_model_call_caps({model: cap})
    game.set_max_concurrent_calls(cap)
    jobs = [(b, i) for b, n in levels for i in range(n)]
    agents = {b: make_agent(model, b) for b, _ in levels}          # one client per level, shared by threads
    t0 = time.time()

    def one(job):
        b, i = job
        try:
            run_strategy_method(agents[b], 1, log, run_id=f"availability{run_tag}_budget_{b}", seed0=i, agent_offset=i)
            return (b, True, None)
        except Exception as e:  # noqa: BLE001  (retry policy exhausted)
            return (b, False, f"{type(e).__name__}: {str(e)[:200]}")
    with ThreadPoolExecutor(max_workers=max(cap * 2, 8)) as pool:
        out = list(pool.map(one, jobs))
    wall = time.time() - t0
    game.set_model_call_caps(None)
    game.set_max_concurrent_calls(game.MAX_CONCURRENT_CALLS)
    df, events = pilot.split_events(read_jsonl(log.path), t0) if log.path.exists() else (None, [])
    have = df is not None and len(df) > 0
    per_level = {}
    for b, n in levels:
        d = df[df.reasoning_budget.map(level_key) == level_key(b)] if have else None
        ok = d is not None and len(d) > 0
        per_level[str(b)] = {
            "calls": n, "completed": sum(done for lb, done, _ in out if lb == b),
            "parsed": int((~d.parse_failed.astype(bool)).sum()) if ok else 0,
            "latency_mean_s": round(float(d.latency_ms.mean()) / 1000, 1) if ok else None,
            "latency_max_s": round(float(d.latency_ms.max()) / 1000, 1) if ok else None,
            "reasoning_tokens_mean": round(float(d.reasoning_tokens.mean())) if ok and d.reasoning_tokens.notna().any() else None,
        }
    n, completed = len(jobs), sum(done for _, done, _ in out)
    # a call answered by a provider other than the expected one does not count as completed
    off_provider = int((df.provider != expected_provider).sum()) if have and expected_provider else 0
    completed -= off_provider
    return {"model": model, "concurrency": cap, "calls": n, "completed": completed,
            "completion_rate": round(completed / n, 4), "threshold": THRESHOLD, "passed": verdict(completed, n),
            "off_provider": off_provider, "per_level": per_level, "attempts": pilot.event_summary(events),
            "providers": df.provider.value_counts().to_dict() if have else {},
            "est_cost_usd": round(pilot.estimate_cost(df), 4) if have else 0.0,
            "wall_s": round(wall, 1), "first_errors": sorted({e for _, done, e in out if not done})[:3]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--levels", nargs="+", required=True, metavar="LEVEL:N", help="e.g. 8000:100 0:100, or none:40, or low:100 high:100")
    ap.add_argument("--config", default=str(ROOT / "configs/exp2.yaml"), help="config holding max_concurrent_calls")
    ap.add_argument("--max-concurrent", type=int, default=None)
    ap.add_argument("--provider", default=None, help="provider check on one other provider (fallbacks off); not the gate")
    a = ap.parse_args()
    levels = [(pilot.parse_budget(x.rsplit(":", 1)[0]), int(x.rsplit(":", 1)[1])) for x in a.levels]
    cap = a.max_concurrent or int((yaml.safe_load(Path(a.config).read_text()).get("max_concurrent_calls") or {})[a.model])
    pilot.PROVIDER = a.provider
    log = RunLogger(pilot.RUNS / f"availability_{a.model.replace('/', '_')}{pilot.ptag()}.jsonl")
    expected = a.provider or (OpenRouterModel.PINNED_PROVIDERS.get(a.model) or [None])[0]
    res = run_check(a.model, levels, cap, log, lambda m, b: pilot.agent(m, budget=b), run_tag=pilot.ptag(),
                    expected_provider=expected)
    res["provider_requested"] = expected or "as routed"
    res["kind"] = "provider check" if a.provider else "availability gate"
    res["ts"] = time.strftime("%Y-%m-%d %H:%M")
    with (pilot.RUNS / "availability_summary.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))
    print(f"{res['kind'].upper()} {'PASS' if res['passed'] else 'FAIL'}: {a.model} on {res['provider_requested']}, "
          f"{res['completed']}/{res['calls']} = {res['completion_rate']:.1%} at {cap} concurrent calls (threshold {THRESHOLD:.0%})")


if __name__ == "__main__":
    main()
