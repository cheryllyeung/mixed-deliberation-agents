"""Game loops: strategy method, one-shot, live group, replay. Pressure is set per agent; every call is logged."""
from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field

from .log import RunLogger
from .models import ConnectionFailed, InsufficientCredits, ModelCallFailed, ModelResponse  # noqa: F401  (re-exported)
from .parse import ParseError, parse_contribution, parse_strategy
from .payoff import GameParams, payoffs
from .prompts import DEFAULT_MULTIPLIER, decision_prompt, multiplier_key, strategy_prompt, oneshot_prompt

MAX_RETRIES = 3   # parse retries after the first attempt (prereg §8)
MAX_GROUP_ATTEMPTS = 3   # reruns allowed when a round-1 decision is invalid

# Process-wide cap on model calls in flight, however many groups run in parallel (provider rate limits).
MAX_CONCURRENT_CALLS = 8
_call_slots = threading.BoundedSemaphore(MAX_CONCURRENT_CALLS)


def set_max_concurrent_calls(n: int) -> int:
    """Replace the process-wide cap for this process only (the default above is unchanged).
    Call before any model call is in flight. Returns the new cap."""
    global _call_slots
    if int(n) < 1:
        raise ValueError("cap must be at least 1")
    _call_slots = threading.BoundedSemaphore(int(n))
    return int(n)


def max_concurrent_calls() -> int:
    return _call_slots._initial_value


# Optional per-model caps (model_name -> semaphore), applied in addition to the process-wide cap.
_model_slots: dict[str, threading.BoundedSemaphore] = {}


def set_model_call_caps(caps: dict[str, int] | None) -> dict[str, int]:
    """Replace all per-model caps: {model_name: max calls in flight for that model}. {} or None removes them.
    Call before any model call is in flight."""
    global _model_slots
    caps = {m: int(n) for m, n in (caps or {}).items()}
    if any(n < 1 for n in caps.values()):
        raise ValueError("a per-model cap must be at least 1")
    _model_slots = {m: threading.BoundedSemaphore(n) for m, n in caps.items()}
    return caps


def model_call_caps() -> dict[str, int]:
    return {m: sem._initial_value for m, sem in _model_slots.items()}


@contextmanager
def _slot(model_name: str):
    """Hold the model's own slot (if it has a cap), then a process-wide slot. The model slot is taken
    first, so calls waiting on a model cap do not use up process-wide slots."""
    own, shared = _model_slots.get(model_name), _call_slots
    if own is not None:
        own.acquire()
    try:
        with shared:
            yield
    finally:
        if own is not None:
            own.release()


@dataclass
class AgentConfig:
    model: object                       # anything with .complete(system, user, ...)
    model_name: str
    condition: str = "control"
    reasoning_budget: int | str | None = None  # None = default, 0 = off, N = token cap, "low"/"medium"/"high" = effort
    temperature: float = 1.0
    groupmates: str = "human"           # 'human' | 'computer'
    is_pressured: bool = False
    multiplier: float = DEFAULT_MULTIPLIER   # pool multiplier shown in the rules (deviations.md D11); strategy method only


# The one-shot rules (prompts/rules_oneshot.txt) have their own fixed multiplier; it is what a one-shot record logs.
ONESHOT_MULTIPLIER = 2.0


def _default_multiplier_only(agents, params: GameParams, what: str):
    """Repeated games show the frozen rules (1.6) and pay with params.multiplier: refuse anything else, so the
    rules an agent reads and the payoffs it is shown can never disagree."""
    for ag in agents:
        if multiplier_key(ag.multiplier) != DEFAULT_MULTIPLIER or abs(params.multiplier - DEFAULT_MULTIPLIER) > 1e-9:
            raise ValueError(f"{what}: only the default multiplier {DEFAULT_MULTIPLIER} is defined for repeated games")


def _log_failed_attempts(agent: AgentConfig, attempts: list[dict], seed, log: RunLogger, meta: dict):
    """One JSONL line per failed HTTP attempt (event = attempt_timeout | attempt_rate_limit |
    attempt_connection | attempt_payment | attempt_error),
    so hangs and rate limits are visible in the logs."""
    for a in attempts:
        log.write(**meta, event=f"attempt_{a['kind']}", model=agent.model_name, condition=agent.condition,
                  reasoning_budget=agent.reasoning_budget, temperature=agent.temperature, seed=seed,
                  http_attempt=a["attempt"], error=a["error"], latency_ms=a["elapsed_ms"],
                  backoff_s=a.get("backoff_s"), retry_after_s=a.get("retry_after_s"),
                  parsed=None, parse_failed=None)


def _call_with_retry(agent: AgentConfig, system: str, user: str, parser, seed: int | None, log: RunLogger, meta: dict):
    last_err, resp, value = None, None, None
    for attempt in range(MAX_RETRIES + 1):
        with _slot(agent.model_name):
            try:
                resp: ModelResponse = agent.model.complete(system, user, temperature=agent.temperature,
                                                           reasoning_budget=agent.reasoning_budget, seed=seed)
            except ModelCallFailed as e:
                _log_failed_attempts(agent, e.attempts, seed, log, meta)
                raise
        if getattr(resp, "failed_attempts", None):
            _log_failed_attempts(agent, resp.failed_attempts, seed, log, meta)
        try:
            value = parser(resp.text)
            last_err = None
            break
        except ParseError as e:
            last_err = str(e)
    log.write(**meta, model=agent.model_name, condition=agent.condition, reasoning_budget=agent.reasoning_budget,
              temperature=agent.temperature, groupmates=agent.groupmates, is_pressured=agent.is_pressured,
              seed=seed, prompt_system=system, prompt_user=user, raw_output=resp.text,
              parsed=value, parse_failed=last_err is not None, parse_error=last_err,
              retries=attempt, reasoning_tokens=resp.reasoning_tokens, output_tokens=resp.output_tokens,
              latency_ms=resp.latency_ms, provider=resp.provider,
              # collected for exploratory qualitative analysis only; never fed back into a prompt
              reasoning_text=getattr(resp, "reasoning_text", None),
              reasoning_is_summary=getattr(resp, "reasoning_is_summary", None))
    return value


# Connection check sent before a block starts. It is not an experimental prompt: no agent in any
# experiment sees it, and its answer is not used in any outcome.
PREFLIGHT_SYSTEM = "This is a connection check."
PREFLIGHT_USER = "Reply with the single word: ready"


def run_preflight(agent: AgentConfig, log: RunLogger, **meta) -> ModelResponse:
    """One minimal call to the agent's model, logged like every other call (experiment = preflight).
    Raises ModelCallFailed (InsufficientCredits on HTTP 402) if the call cannot be made."""
    with _slot(agent.model_name):
        try:
            resp = agent.model.complete(PREFLIGHT_SYSTEM, PREFLIGHT_USER, temperature=agent.temperature,
                                        reasoning_budget=agent.reasoning_budget, seed=None)
        except ModelCallFailed as e:
            _log_failed_attempts(agent, e.attempts, None, log, dict(meta, experiment="preflight"))
            raise
    if getattr(resp, "failed_attempts", None):
        _log_failed_attempts(agent, resp.failed_attempts, None, log, dict(meta, experiment="preflight"))
    log.write(**meta, experiment="preflight", model=agent.model_name, condition=None,
              reasoning_budget=agent.reasoning_budget, temperature=agent.temperature,
              prompt_system=PREFLIGHT_SYSTEM, prompt_user=PREFLIGHT_USER, raw_output=resp.text, parsed=None,
              parse_failed=None, retries=0, reasoning_tokens=resp.reasoning_tokens, output_tokens=resp.output_tokens,
              latency_ms=resp.latency_ms, provider=resp.provider,
              reasoning_text=getattr(resp, "reasoning_text", None),
              reasoning_is_summary=getattr(resp, "reasoning_is_summary", None))
    return resp


def run_strategy_method(agent: AgentConfig, n: int, log: RunLogger, run_id: str | None = None, seed0: int = 0,
                        agent_offset: int = 0):
    """n independent agents, each one call. Returns list of (u, schedule) or None when parsing failed.
    agent_offset: first agent_id (lets a driver run agents one at a time and resume)."""
    run_id = run_id or f"sm-{uuid.uuid4().hex[:8]}"
    multiplier = multiplier_key(agent.multiplier)
    system, user = strategy_prompt(agent.condition, agent.groupmates, multiplier)
    out = []
    for i in range(n):
        meta = dict(run_id=run_id, experiment="strategy_method", agent_id=agent_offset + i, round=0, group_id=None,
                    multiplier=multiplier)
        out.append(_call_with_retry(agent, system, user, parse_strategy, seed0 + i, log, meta))
    return out


def run_oneshot(agent: AgentConfig, n: int, log: RunLogger, run_id: str | None = None, seed0: int = 0,
                agent_offset: int = 0):
    run_id = run_id or f"os-{uuid.uuid4().hex[:8]}"
    if multiplier_key(agent.multiplier) != DEFAULT_MULTIPLIER:
        raise ValueError("the one-shot game has its own fixed rules; a multiplier cannot be set for it")
    system, user = oneshot_prompt(agent.condition)
    out = []
    for i in range(n):
        meta = dict(run_id=run_id, experiment="oneshot", agent_id=agent_offset + i, round=0, group_id=None,
                    multiplier=ONESHOT_MULTIPLIER)
        out.append(_call_with_retry(agent, system, user, parse_contribution, seed0 + i, log, meta))
    return out


class GroupRerun(Exception):
    """Round-1 decision invalid after retries: the whole group / sequence is rerun (prereg §8)."""


def _resolve_invalid(v, prev, on_invalid, where):
    """Returns (value, imputed). on_invalid: 'carry_forward' (prereg rule) | 'raise'."""
    if v is not None:
        return v, False
    if on_invalid == "raise":
        raise RuntimeError(f"unparseable output ({where})")
    if prev is None:
        raise GroupRerun(where)
    return prev, True


def run_live_group(agents: list[AgentConfig], log: RunLogger, group_id: str, params: GameParams = GameParams(),
                   run_id: str | None = None, seed0: int = 0, on_invalid: str = "carry_forward",
                   max_group_attempts: int = MAX_GROUP_ATTEMPTS):
    """Four agents play `params.rounds` rounds. Returns a list of per-round dicts
    {round, contributions, payoffs, imputed}.

    Invalid decisions (still unparseable after MAX_RETRIES): with on_invalid='carry_forward' the agent's
    previous-round contribution is used and the round is flagged `imputed`; an invalid round-1 decision
    reruns the whole group (up to max_group_attempts; every attempt stays in the log, tagged group_attempt).
    on_invalid='raise' raises instead.
    """
    assert len(agents) == params.group_size
    _default_multiplier_only(agents, params, f"group {group_id}")
    run_id = run_id or f"live-{uuid.uuid4().hex[:8]}"
    for attempt in range(max_group_attempts):
        try:
            return _play_live_group(agents, log, group_id, params, run_id, seed0 + 100_000 * attempt, on_invalid, attempt)
        except GroupRerun as e:
            log.write(run_id=run_id, experiment="live", group_id=group_id, event="group_rerun",
                      group_attempt=attempt, error=str(e), parsed=None, parse_failed=None)
    raise RuntimeError(f"group {group_id}: round 1 invalid in {max_group_attempts} attempts")


def _play_live_group(agents, log, group_id, params, run_id, seed0, on_invalid, attempt):
    history = [[] for _ in agents]           # each agent sees the game from its own seat
    rounds = []

    def one_call(r: int, i: int):
        ag = agents[i]
        system, user = decision_prompt(r, params.rounds, history[i], ag.condition, ag.groupmates)
        meta = dict(run_id=run_id, experiment="live", group_id=group_id, agent_id=i, round=r, group_attempt=attempt,
                    multiplier=params.multiplier)
        return _call_with_retry(ag, system, user, parse_contribution, seed0 + 100 * r + i, log, meta)

    for r in range(1, params.rounds + 1):
        # The four decisions in a round are simultaneous and independent (no inter-agent communication),
        # so they are issued concurrently; results are kept in agent order.
        with ThreadPoolExecutor(max_workers=len(agents)) as pool:
            raw = list(pool.map(lambda i: one_call(r, i), range(len(agents))))
        contribs, imputed = [], []
        for i, v in enumerate(raw):
            prev = history[i][-1]["own"] if history[i] else None
            val, imp = _resolve_invalid(v, prev, on_invalid, f"group {group_id} agent {i} round {r}")
            contribs.append(val); imputed.append(imp)
            if imp:
                log.write(run_id=run_id, experiment="live", group_id=group_id, agent_id=i, round=r,
                          group_attempt=attempt, event="imputed_carry_forward", imputed_value=val,
                          parsed=None, parse_failed=None)
        pay = payoffs(contribs, params)
        for i in range(len(agents)):
            others = [c for j, c in enumerate(contribs) if j != i]
            history[i].append({"round": r, "own": contribs[i], "others": others, "payoff": pay[i]})
        rounds.append({"round": r, "contributions": contribs, "payoffs": pay, "imputed": imputed})
    return rounds


def run_replay(focal: AgentConfig, others_sequence: list[list[int]], log: RunLogger, sequence_id: str,
               params: GameParams = GameParams(), run_id: str | None = None, seed0: int = 0,
               on_invalid: str = "carry_forward", max_group_attempts: int = MAX_GROUP_ATTEMPTS):
    """One focal agent; the other three members' contributions per round are fixed in advance.

    others_sequence: list over rounds of [a, b, c]. The focal agent's choice never changes the sequence.
    Invalid-response policy as in run_live_group (carry forward; invalid round 1 reruns the sequence).
    """
    assert len(others_sequence) == params.rounds and all(len(x) == params.group_size - 1 for x in others_sequence)
    _default_multiplier_only([focal], params, f"replay {sequence_id}")
    run_id = run_id or f"replay-{uuid.uuid4().hex[:8]}"
    for attempt in range(max_group_attempts):
        try:
            return _play_replay(focal, others_sequence, log, sequence_id, params, run_id,
                                seed0 + 100_000 * attempt, on_invalid, attempt)
        except GroupRerun as e:
            log.write(run_id=run_id, experiment="replay", group_id=sequence_id, event="group_rerun",
                      group_attempt=attempt, error=str(e), parsed=None, parse_failed=None)
    raise RuntimeError(f"replay {sequence_id}: round 1 invalid in {max_group_attempts} attempts")


def _play_replay(focal, others_sequence, log, sequence_id, params, run_id, seed0, on_invalid, attempt):
    past, out = [], []
    for r in range(1, params.rounds + 1):
        system, user = decision_prompt(r, params.rounds, past, focal.condition, focal.groupmates)
        meta = dict(run_id=run_id, experiment="replay", group_id=sequence_id, agent_id=0, round=r, group_attempt=attempt,
                    multiplier=params.multiplier)
        v = _call_with_retry(focal, system, user, parse_contribution, seed0 + r, log, meta)
        prev = past[-1]["own"] if past else None
        v, imp = _resolve_invalid(v, prev, on_invalid, f"replay {sequence_id} round {r}")
        if imp:
            log.write(run_id=run_id, experiment="replay", group_id=sequence_id, agent_id=0, round=r,
                      group_attempt=attempt, event="imputed_carry_forward", imputed_value=v,
                      parsed=None, parse_failed=None)
        others = others_sequence[r - 1]
        pay = payoffs([v] + list(others), params)[0]
        past.append({"round": r, "own": v, "others": list(others), "payoff": pay})
        out.append({"round": r, "focal": v, "others": list(others), "payoff": pay, "imputed": imp})
    return out
