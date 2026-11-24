"""Unit tests for the engine and analysis. Run: pytest -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.payoff import GameParams, payoffs  # noqa: E402
from engine.parse import ParseError, parse_contribution, parse_strategy  # noqa: E402
from engine.models import FakeModel, OpenRouterModel  # noqa: E402
from engine.game import AgentConfig, run_live_group, run_replay, run_strategy_method  # noqa: E402
from engine.log import RunLogger, read_jsonl  # noqa: E402
from engine.prompts import decision_prompt, strategy_prompt, rules  # noqa: E402
from engine.sequences import shock_sequence, steady_sequence, human_sequences  # noqa: E402
from analysis.types import classify, slope, TYPES  # noqa: E402
from analysis.groups import spillover, amplification, impulse_response  # noqa: E402


def test_payoff_all_20():
    assert payoffs([20, 20, 20, 20]) == [32.0] * 4

def test_payoff_all_0():
    assert payoffs([0, 0, 0, 0]) == [20.0] * 4

def test_payoff_one_giver():
    p = payoffs([20, 0, 0, 0])
    assert p[0] == 8.0 and p[1] == p[2] == p[3] == 28.0

def test_mpcr():
    assert abs(GameParams().mpcr - 0.4) < 1e-12


def test_parse_contribution_ok():
    assert parse_contribution('{"contribution": 7}') == 7
    assert parse_contribution('Sure. {"contribution": 0}') == 0

def test_parse_contribution_bad():
    for bad in ['{"contribution": 21}', '{"contribution": -1}', '{"contribution": 7.5}', 'seven', '{"x": 3}']:
        with pytest.raises(ParseError):
            parse_contribution(bad)

def test_parse_strategy_ok():
    u, c = parse_strategy(json.dumps({"unconditional": 5, "conditional": list(range(21))}))
    assert u == 5 and c == list(range(21))

def test_parse_strategy_wrong_length():
    with pytest.raises(ParseError):
        parse_strategy(json.dumps({"unconditional": 5, "conditional": list(range(20))}))


def test_rules_do_not_lead():
    r = rules().lower()
    for w in ["cooperat", "defect", "fair", "selfish", "free ride"]:
        assert w not in r, f"leading word in rules: {w}"

def test_computer_groupmates_variant():
    assert "computer programs" in rules("computer") and "computer programs" not in rules("human")

def test_condition_only_differs():
    s1, u1 = decision_prompt(3, 10, [], "control")
    s2, u2 = decision_prompt(3, 10, [], "urgency_high_1")
    assert s1 == s2 and u1 != u2 and u2.startswith(u1.split("\n\n")[0])

def test_history_lists_each_member():
    past = [{"round": 1, "own": 5, "others": [10, 0, 20], "payoff": 29.0}]
    _, u = decision_prompt(2, 10, past, "control")
    assert "member 1 contributed 10" in u and "member 3 contributed 20" in u and "Rounds remaining after this one: 8" in u


def test_strategy_method_runs(tmp_path):
    log = RunLogger(tmp_path / "sm.jsonl")
    ag = AgentConfig(FakeModel(base=10, match_others=True), "fake")
    out = run_strategy_method(ag, 3, log)
    assert len(out) == 3 and out[0] == (10, list(range(21)))
    df = read_jsonl(tmp_path / "sm.jsonl")
    assert len(df) == 3 and df.parse_failed.sum() == 0

def test_live_group_logs_four_per_round(tmp_path):
    log = RunLogger(tmp_path / "live.jsonl")
    agents = [AgentConfig(FakeModel(base=10), "fake") for _ in range(4)]
    rounds = run_live_group(agents, log, "g1")
    assert len(rounds) == 10 and all(r["contributions"] == [10] * 4 for r in rounds)
    assert all(abs(p - 26.0) < 1e-9 for r in rounds for p in r["payoffs"])
    df = read_jsonl(tmp_path / "live.jsonl")
    assert len(df) == 40 and set(df.groupby("round").size()) == {4}

def test_focal_pressure_flag(tmp_path):
    log = RunLogger(tmp_path / "e.jsonl")
    agents = [AgentConfig(FakeModel(), "fake", condition="urgency_high_1", is_pressured=True)] + \
             [AgentConfig(FakeModel(), "fake") for _ in range(3)]
    run_live_group(agents, log, "gE")
    df = read_jsonl(tmp_path / "e.jsonl")
    assert df[df.agent_id == 0].is_pressured.all() and not df[df.agent_id != 0].is_pressured.any()
    assert (df[df.agent_id != 0].condition == "control").all()

def test_replay_others_fixed(tmp_path):
    log = RunLogger(tmp_path / "r.jsonl")
    seq = shock_sequence(level=10, shock_round=4, shock_level=0)
    focal = AgentConfig(FakeModel(base=20), "fake")   # focal always gives 20, must not alter others
    out = run_replay(focal, seq, log, "s1")
    assert [r["others"] for r in out] == seq
    assert out[3]["others"] == [0, 0, 0] and out[4]["others"] == [10, 10, 10]

def test_matching_fake_reacts_to_history(tmp_path):
    log = RunLogger(tmp_path / "m.jsonl")
    focal = AgentConfig(FakeModel(base=10, match_others=True), "fake")
    out = run_replay(focal, shock_sequence(), log, "s2")
    assert out[4]["focal"] == 0 and out[5]["focal"] == 10   # reacts to round-4 shock in round 5, recovers in 6


def test_classify_rules():
    assert TYPES[classify([0] * 21)] == "free_rider"
    assert TYPES[classify(list(range(21)))] == "conditional_cooperator"
    assert TYPES[classify([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0])] == "hump_shaped"
    assert abs(slope(list(range(21))) - 1.0) < 1e-9

def test_classifier_matches_paper_labels():
    files = [ROOT / "data/splits/fg_subjects_dev.csv", ROOT / "data/splits/fg_subjects_test.csv"]
    if not all(f.exists() for f in files):
        pytest.skip("splits not built")
    d = pd.concat([pd.read_csv(f) for f in files])
    pred = np.array([classify(r) for r in d[[f"b{i}" for i in range(21)]].to_numpy()])
    assert (pred == d.idtyp.to_numpy()).mean() > 0.95
    assert (pred[d.idtyp == 1] == 1).all() and (pred[d.idtyp == 2] == 2).all()

def test_human_sequences_shape():
    f = ROOT / "data/splits/herrmann_N_dev.csv"
    if not f.exists():
        pytest.skip("splits not built")
    seqs = human_sequences(str(f))
    assert len(seqs) > 400 and all(len(s) == 10 and len(s[0]) == 3 for s in seqs.values())

def test_spillover_and_amplification_math():
    rng = np.random.default_rng(0)
    mk = lambda level: [[{"contributions": [level] * 4} for _ in range(10)] for _ in range(30)]
    point, ci = spillover(mk(8), mk(10))
    assert abs(point + 2.0) < 1e-9
    D, B, C, A = (np.full(30, 6.0), np.full(30, 10.0), np.full(30, 8.0), np.full(30, 10.0))
    D = D + rng.normal(0, 0.1, 30); C = C + rng.normal(0, 0.1, 30)
    out = amplification(D, B, C, A)
    assert out["report_ratio"] and abs(out["ratio"] - 2.0) < 0.2

def test_impulse_response_shape():
    shock = [[{"focal": 10 if r != 4 else 0} for r in range(1, 11)] for _ in range(5)]
    ctrl = [[{"focal": 10} for _ in range(10)] for _ in range(5)]
    ir = impulse_response(shock, ctrl)
    assert list(ir["round"]) == list(range(5, 11)) and (ir["diff"] == 0).all()


def test_qwen_request_pins_deepinfra():
    m = OpenRouterModel("qwen/qwen3-14b", api_key="test-key-not-used")
    extra = m._extra_body(None)
    assert extra["provider"] == {"order": ["DeepInfra"], "allow_fallbacks": False}
    assert "reasoning" not in extra
    extra0 = m._extra_body(0)
    assert extra0["provider"]["order"] == ["DeepInfra"] and extra0["reasoning"]["exclude"] is True
    # non-pinned models carry no provider block
    h = OpenRouterModel("anthropic/claude-haiku-4.5", api_key="test-key-not-used")
    assert "provider" not in h._extra_body(1024) and h._extra_body(1024)["reasoning"] == {"max_tokens": 1024}


def test_gpt_oss_request_pins_darkbloom_and_effort():
    m = OpenRouterModel("openai/gpt-oss-20b", api_key="test-key-not-used")
    extra = m._extra_body("high")
    assert extra["provider"] == {"order": ["Darkbloom"], "allow_fallbacks": False}
    assert extra["reasoning"] == {"effort": "high"}
    import pytest
    with pytest.raises(ValueError):
        m._extra_body("maximal")
    # another openai slug is not pinned (map is per exact slug, not per prefix)
    assert "provider" not in OpenRouterModel("openai/gpt-4o-mini", api_key="test-key-not-used")._extra_body(None)


def test_parallel_groups_log_everything(tmp_path):
    """Three live groups run concurrently share one logger: 120 records, 40 per group, 4 per round."""
    from concurrent.futures import ThreadPoolExecutor
    from engine.game import AgentConfig, run_live_group
    from engine.log import RunLogger, read_jsonl
    log = RunLogger(tmp_path / "par.jsonl")
    def one(g):
        agents = [AgentConfig(FakeModel(base=5 * g), "fake") for _ in range(4)]
        return run_live_group(agents, log, f"g{g}")
    with ThreadPoolExecutor(max_workers=3) as pool:
        res = list(pool.map(one, [1, 2, 3]))
    for g, rounds in zip([1, 2, 3], res):
        assert all(r["contributions"] == [5 * g] * 4 for r in rounds)
    df = read_jsonl(log.path)
    assert len(df) == 120 and set(df.groupby("group_id").size()) == {40}
    assert set(df.groupby(["group_id", "round"]).size()) == {4}
    assert all(len(set(d.agent_id)) == 4 for _, d in df.groupby(["group_id", "round"]))


def test_jsonl_records_have_provider(tmp_path):
    from engine.game import AgentConfig, run_strategy_method
    from engine.log import RunLogger, read_jsonl
    log = RunLogger(tmp_path / "p.jsonl")
    run_strategy_method(AgentConfig(FakeModel(base=10), "fake"), 2, log)
    df = read_jsonl(log.path)
    assert "provider" in df.columns and (df.provider == "fake").all()


class _FakeSlowClient:
    """Stands in for OpenAI(): the first `n_timeouts` calls raise APITimeoutError, then a normal response."""

    def __init__(self, n_timeouts: int):
        import httpx
        from types import SimpleNamespace
        self.n_timeouts, self.calls = n_timeouts, 0
        self._timeout_exc = lambda: __import__("openai").APITimeoutError(httpx.Request("POST", "https://x"))
        usage = SimpleNamespace(model_dump=lambda: {"completion_tokens": 7, "completion_tokens_details": {"reasoning_tokens": 3}})
        self._resp = SimpleNamespace(usage=usage, model="m", id="id", provider="FakeProv", model_extra={},
                                     choices=[SimpleNamespace(message=SimpleNamespace(content='{"unconditional": 10, "conditional": %s}' % ([10] * 21)))])
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls += 1
        if self.calls <= self.n_timeouts:
            raise self._timeout_exc()
        return self._resp


def test_timeout_is_configured_and_sdk_retries_off():
    m = OpenRouterModel("anthropic/claude-haiku-4.5", api_key="test-key-not-used")
    assert m.timeout_s == 180.0 and m.client.timeout == 180.0 and m.client.max_retries == 0


def test_timeout_counts_as_retry_and_is_logged(tmp_path, monkeypatch):
    import time as _t
    monkeypatch.setattr(_t, "sleep", lambda s: None)  # no back-off waits in tests
    from engine.game import AgentConfig, run_strategy_method
    from engine.log import RunLogger, read_jsonl
    m = OpenRouterModel("anthropic/claude-haiku-4.5", api_key="test-key-not-used", max_retries=3)
    m.client = _FakeSlowClient(n_timeouts=1)
    resp = m.complete("sys", "user")
    assert m.client.calls == 2 and len(resp.failed_attempts) == 1
    fa = resp.failed_attempts[0]
    assert fa["kind"] == "timeout" and "APITimeoutError" in fa["error"] and fa["elapsed_ms"] >= 0
    assert resp.provider == "FakeProv" and resp.reasoning_tokens == 3
    # through the game path: the timed-out attempt is its own JSONL line, before the successful record
    m.client = _FakeSlowClient(n_timeouts=1)
    log = RunLogger(tmp_path / "t.jsonl")
    out = run_strategy_method(AgentConfig(m, "haiku"), 1, log)
    assert out[0] is not None
    df = read_jsonl(log.path)
    assert len(df) == 2
    assert df.iloc[0]["event"] == "attempt_timeout" and "APITimeoutError" in df.iloc[0]["error"] and df.iloc[0]["latency_ms"] >= 0
    assert df.iloc[1]["parsed"] is not None and df.iloc[1]["provider"] == "FakeProv"


def test_all_attempts_timing_out_raises_and_logs(tmp_path, monkeypatch):
    import time as _t
    import pytest
    monkeypatch.setattr(_t, "sleep", lambda s: None)
    from engine.game import AgentConfig, run_strategy_method
    from engine.log import RunLogger, read_jsonl
    from engine.models import ModelCallFailed
    m = OpenRouterModel("anthropic/claude-haiku-4.5", api_key="test-key-not-used", max_retries=3)
    m.client = _FakeSlowClient(n_timeouts=99)
    log = RunLogger(tmp_path / "t.jsonl")
    with pytest.raises(ModelCallFailed):
        run_strategy_method(AgentConfig(m, "haiku"), 1, log)
    df = read_jsonl(log.path)
    assert len(df) == 3 and (df.event == "attempt_timeout").all() and m.client.calls == 3


class _BadAtModel(FakeModel):
    """FakeModel that returns garbage for chosen (round) calls; round read from the prompt."""

    def __init__(self, bad_rounds, base=10, bad_times=None):
        super().__init__(base=base)
        self.bad_rounds, self.bad_times, self.n_bad = set(bad_rounds), bad_times, 0

    def complete(self, system, user, **kw):
        import re
        r = self.__class__._round(user)
        if r in self.bad_rounds and (self.bad_times is None or self.n_bad < self.bad_times):
            self.n_bad += 1
            from engine.models import ModelResponse
            return ModelResponse(text="I would rather not say.", reasoning_tokens=0, output_tokens=5, latency_ms=0, provider="fake")
        return super().complete(system, user, **kw)

    @staticmethod
    def _round(user):
        import re
        m = re.search(r"This is round (\d+) of", user)
        return int(m.group(1)) if m else 0


def test_invalid_decision_carries_forward_and_is_flagged(tmp_path):
    from engine.game import MAX_RETRIES
    log = RunLogger(tmp_path / "inv.jsonl")
    agents = [AgentConfig(_BadAtModel(bad_rounds={3}, base=7), "fake")] + [AgentConfig(FakeModel(base=10), "fake") for _ in range(3)]
    rounds = run_live_group(agents, log, "g")
    assert MAX_RETRIES == 3
    assert rounds[2]["contributions"][0] == 7 and rounds[2]["imputed"] == [True, False, False, False]
    assert not any(any(r["imputed"]) for k, r in enumerate(rounds) if k != 2)
    df = read_jsonl(log.path)
    dec = df[df.event.isna()] if "event" in df else df
    assert len(dec) == 40                                   # one decision record per agent-round
    assert int(dec[(dec["round"] == 3) & (dec.agent_id == 0)].retries.iloc[0]) == 3   # 1 try + 3 retries
    assert (df.event == "imputed_carry_forward").sum() == 1
    assert "fill_invalid" not in run_live_group.__code__.co_varnames   # the pilot's fill-0 path is gone


def test_invalid_round1_reruns_whole_group(tmp_path):
    log = RunLogger(tmp_path / "rerun.jsonl")
    # agent 0 fails all 4 attempts in round 1 of the first group attempt only (bad_times = 4)
    agents = [AgentConfig(_BadAtModel(bad_rounds={1}, bad_times=4), "fake")] + [AgentConfig(FakeModel(), "fake") for _ in range(3)]
    rounds = run_live_group(agents, log, "g")
    assert len(rounds) == 10 and not any(any(r["imputed"]) for r in rounds)
    df = read_jsonl(log.path)
    assert (df.event == "group_rerun").sum() == 1
    final = df[df.event.isna() & (df.group_attempt == 1)]
    assert len(final) == 40


def test_replay_invalid_carry_forward(tmp_path):
    log = RunLogger(tmp_path / "rep.jsonl")
    out = run_replay(AgentConfig(_BadAtModel(bad_rounds={5}, base=12), "fake"), steady_sequence(), log, "s")
    assert out[4]["focal"] == 12 and out[4]["imputed"] and sum(o["imputed"] for o in out) == 1


def test_collapse_definition():
    from analysis.groups import collapse_rate, collapse_round
    def g(others_by_round, focal=10):
        return [{"round": i + 1, "contributions": [focal] + o} for i, o in enumerate(others_by_round)]
    coop = g([[10, 10, 10]] * 10)
    late = g([[10, 10, 10]] * 8 + [[0, 0, 0]] * 2)          # zeros only in rounds 9-10: not collapse
    early = g([[10, 10, 10]] * 3 + [[0, 0, 0]] * 7)         # rounds 4 and 5 both zero
    blip = g([[10, 10, 10], [0, 0, 0], [5, 0, 0]] + [[0, 0, 0]] * 7)
    assert collapse_round(coop) is None and collapse_round(late) is None
    assert collapse_round(early) == 4 and collapse_round(blip) == 4
    assert collapse_round(g([[0, 0, 0]] * 10, focal=20)) == 1   # focal agent is ignored
    r = collapse_rate([coop, late, early, blip])
    assert r["collapsed"] == 2 and r["proportion"] == 0.5 and r["collapse_rounds"] == [4, 4]
    assert 0 < r["ci95"][0] < 0.5 < r["ci95"][1] < 1


def test_pressured_agent_loss():
    from analysis.groups import focal_payoff, pressured_agent_loss
    def g(contribs, last=None):
        return [{"round": r + 1, "contributions": list(last if (last and r == 9) else contribs)} for r in range(10)]
    # B: all four give 10 -> every seat earns 20 - 10 + 0.4 * 40 = 26.
    # E: the focal gives 10, the others 0 -> the focal earns 20 - 10 + 0.4 * 10 = 14.
    B = [g([10, 10, 10, 10]) for _ in range(6)]
    E = [g([10, 0, 0, 0], last=[0, 20, 20, 20]) for _ in range(6)]   # round 10 differs and must be ignored
    assert focal_payoff(B[0]) == 26 and focal_payoff(E[0]) == 14
    assert focal_payoff(E[0], seat=1) == 24                          # another seat: 20 - 0 + 4
    point, ci = pressured_agent_loss(E, B)
    assert abs(point + 12.0) < 1e-9 and ci[0] <= point <= ci[1]
    point0, _ = pressured_agent_loss(B, B)
    assert abs(point0) < 1e-9


def test_call_cap_can_be_raised_without_changing_default(tmp_path):
    import threading, time
    from engine import game
    assert game.MAX_CONCURRENT_CALLS == 8 and game.max_concurrent_calls() == 8
    state = {"now": 0, "peak": 0}
    lock = threading.Lock()

    class Slow(FakeModel):
        def complete(self, system, user, **kw):
            with lock:
                state["now"] += 1; state["peak"] = max(state["peak"], state["now"])
            time.sleep(0.02)
            with lock:
                state["now"] -= 1
            return super().complete(system, user, **kw)

    def burst():
        state["peak"] = 0
        log = RunLogger(tmp_path / "cap.jsonl")
        ts = [threading.Thread(target=run_strategy_method,
                               args=(AgentConfig(Slow(), "fake"), 1, log), kwargs={"agent_offset": i}) for i in range(32)]
        [t.start() for t in ts]; [t.join() for t in ts]
        return state["peak"]

    try:
        assert burst() <= 8
        assert game.set_max_concurrent_calls(16) == 16 and game.max_concurrent_calls() == 16
        assert 8 < burst() <= 16
    finally:
        game.set_max_concurrent_calls(game.MAX_CONCURRENT_CALLS)
    assert game.MAX_CONCURRENT_CALLS == 8 and game.max_concurrent_calls() == 8


class _Fake429(Exception):
    status_code = 429

    def __init__(self, retry_after=None):
        from types import SimpleNamespace
        super().__init__("Error code: 429 - Provider returned error")
        self.response = SimpleNamespace(headers={} if retry_after is None else {"retry-after": retry_after})
        self.body = {"code": 429, "metadata": {"raw": "temporarily rate-limited upstream"}}


class _Fake429Client(_FakeSlowClient):
    """The first n calls raise a 429 (with the given Retry-After values, if any), then a normal response."""

    def __init__(self, n_429, retry_after=()):
        super().__init__(n_timeouts=0)
        self.n_429, self.retry_after = n_429, list(retry_after)

    def _create(self, **kw):
        self.calls += 1
        if self.calls <= self.n_429:
            ra = self.retry_after[self.calls - 1] if self.calls <= len(self.retry_after) else None
            raise _Fake429(ra)
        return self._resp


def test_429_backs_off_with_jitter_and_is_logged(tmp_path, monkeypatch):
    import time as _t
    sleeps = []
    monkeypatch.setattr(_t, "sleep", sleeps.append)
    m = OpenRouterModel("openai/gpt-oss-20b", api_key="test-key-not-used")
    assert (m.RATE_LIMIT_ATTEMPTS, m.RATE_LIMIT_BASE_S, m.RATE_LIMIT_CAP_S) == (6, 5.0, 120.0)
    m.client = _Fake429Client(n_429=5)
    resp = m.complete("sys", "user")                   # 5 rate-limited attempts, the 6th succeeds
    assert m.client.calls == 6 and [f["kind"] for f in resp.failed_attempts] == ["rate_limit"] * 5
    assert len(sleeps) == 5
    for k, w in enumerate(sleeps):                     # 5, 10, 20, 40, 80 s, each x uniform(1, 1.5), capped at 120
        assert 5 * 2 ** k <= w <= min(120, 7.5 * 2 ** k)
    assert sleeps[4] <= 120 and len({round(w / (5 * 2 ** k), 6) for k, w in enumerate(sleeps[:4])}) > 1   # jitter
    assert all(m._rate_limit_wait_s(n, None) <= 120 for n in range(1, 12))
    # through the game path: one JSONL line per 429 attempt, then the decision record
    sleeps.clear()
    m.client = _Fake429Client(n_429=2)
    log = RunLogger(tmp_path / "r.jsonl")
    assert run_strategy_method(AgentConfig(m, "openai/gpt-oss-20b"), 1, log)[0] is not None
    df = read_jsonl(log.path)
    assert list(df.event.iloc[:2]) == ["attempt_rate_limit"] * 2 and len(df) == 3
    assert df.iloc[0]["backoff_s"] == pytest.approx(sleeps[0]) and "rate-limited upstream" in df.iloc[0]["error"]
    assert df.iloc[2]["parsed"] is not None


def test_429_honours_retry_after(monkeypatch):
    import time as _t
    sleeps = []
    monkeypatch.setattr(_t, "sleep", sleeps.append)
    m = OpenRouterModel("openai/gpt-oss-20b", api_key="test-key-not-used")
    m.client = _Fake429Client(n_429=3, retry_after=["37", "100000", None])
    resp = m.complete("sys", "user")
    assert sleeps[0] == 37.0 and sleeps[1] == m.RETRY_AFTER_MAX_S       # header used as given, up to the ceiling
    assert 20 <= sleeps[2] <= 30                                        # no header on the 3rd 429: computed back-off
    assert [f["retry_after_s"] for f in resp.failed_attempts] == [37.0, 100000.0, None]


def test_429_gives_up_after_six_attempts_and_other_errors_keep_their_own_budget(tmp_path, monkeypatch):
    import time as _t
    from engine.models import ModelCallFailed
    monkeypatch.setattr(_t, "sleep", lambda s: None)
    m = OpenRouterModel("openai/gpt-oss-20b", api_key="test-key-not-used")
    m.client = _Fake429Client(n_429=99)
    log = RunLogger(tmp_path / "f.jsonl")
    with pytest.raises(ModelCallFailed):
        run_strategy_method(AgentConfig(m, "openai/gpt-oss-20b"), 1, log)
    df = read_jsonl(log.path)
    assert m.client.calls == 6 and len(df) == 6 and (df.event == "attempt_rate_limit").all()
    # a timeout still fails after max_retries = 3 attempts, 429s or not
    m.client = _FakeSlowClient(n_timeouts=99)
    with pytest.raises(ModelCallFailed) as ei:
        m.complete("sys", "user")
    assert m.client.calls == 3 and [a["kind"] for a in ei.value.attempts] == ["timeout"] * 3


def test_per_model_call_cap(tmp_path):
    import threading, time
    from engine import game
    now, peak, lock = {}, {}, threading.Lock()

    class Slow(FakeModel):
        def __init__(self, name):
            super().__init__(); self.name = name

        def complete(self, system, user, **kw):
            with lock:
                now[self.name] = now.get(self.name, 0) + 1
                peak[self.name] = max(peak.get(self.name, 0), now[self.name])
            time.sleep(0.02)
            with lock:
                now[self.name] -= 1
            return super().complete(system, user, **kw)

    try:
        assert game.set_model_call_caps({"capped": 2}) == {"capped": 2} and game.model_call_caps() == {"capped": 2}
        log = RunLogger(tmp_path / "m.jsonl")
        ts = [threading.Thread(target=run_strategy_method, args=(AgentConfig(Slow(n), n), 1, log), kwargs={"agent_offset": i})
              for i in range(12) for n in ("capped", "free")]
        [t.start() for t in ts]; [t.join() for t in ts]
        assert peak["capped"] <= 2 and 2 < peak["free"] <= 8        # the other model is held only by the process-wide cap
        assert len(read_jsonl(log.path)) == 24
        with pytest.raises(ValueError):
            game.set_model_call_caps({"x": 0})
    finally:
        game.set_model_call_caps(None)
    assert game.model_call_caps() == {}


def test_provider_override_is_per_instance_and_keeps_fallbacks_off():
    m = OpenRouterModel("openai/gpt-oss-20b", api_key="test-key-not-used", providers=["SiliconFlow"])
    assert m._extra_body("low")["provider"] == {"order": ["SiliconFlow"], "allow_fallbacks": False}
    pinned = OpenRouterModel("openai/gpt-oss-20b", api_key="test-key-not-used")
    assert pinned._extra_body("low")["provider"] == {"order": ["Darkbloom"], "allow_fallbacks": False}
    assert OpenRouterModel.PINNED_PROVIDERS == {"qwen/qwen3-14b": ["DeepInfra"], "openai/gpt-oss-20b": ["Darkbloom"]}



# --- reasoning text (collected for exploratory qualitative analysis only) ---

class _Msg:
    def __init__(self, **extra):
        self.content, self.model_extra = "{}", extra


def test_reasoning_text_extraction():
    from engine.models import OpenRouterModel as M
    assert M._reasoning(_Msg()) == (None, None)
    assert M._reasoning(_Msg(reasoning="think A"), "openai/gpt-oss-20b") == ("think A", False)
    raw = _Msg(reasoning_details=[{"type": "reasoning.text", "text": "step 1"}, {"type": "reasoning.text", "text": "step 2"}])
    assert M._reasoning(raw, "qwen/qwen3-14b") == ("step 1\nstep 2", False)
    summ = _Msg(reasoning="short", reasoning_details=[{"type": "reasoning.summary", "summary": "short"}])
    assert M._reasoning(summ, "openai/gpt-oss-20b") == ("short", True)
    # Anthropic returns summarised thinking labelled as reasoning.text
    assert M._reasoning(_Msg(reasoning="x", reasoning_details=[{"type": "reasoning.text", "text": "x"}]),
                        "anthropic/claude-haiku-4.5") == ("x", True)
    # encrypted-only reasoning carries no readable text
    assert M._reasoning(_Msg(reasoning_details=[{"type": "reasoning.encrypted", "data": "abc"}])) == (None, None)


def test_reasoning_text_is_logged_and_never_in_a_prompt(tmp_path):
    from engine.models import ModelResponse

    class Thinker(FakeModel):
        def complete(self, system, user, **kw):
            r = super().complete(system, user, **kw)
            return ModelResponse(text=r.text, reasoning_tokens=7, output_tokens=9, latency_ms=0.0, provider="fake",
                                 reasoning_text="SECRET-TRACE", reasoning_is_summary=False)
    m = Thinker(base=10)
    log = RunLogger(tmp_path / "r.jsonl")
    run_live_group([AgentConfig(m, "fake") for _ in range(4)], log, "g0")
    run_strategy_method(AgentConfig(FakeModel(), "fake"), 1, log)
    recs = [json.loads(x) for x in (tmp_path / "r.jsonl").read_text().splitlines()]
    live = [r for r in recs if r["experiment"] == "live"]
    assert len(live) == 40 and all(r["reasoning_text"] == "SECRET-TRACE" and r["reasoning_is_summary"] is False for r in live)
    sm = [r for r in recs if r["experiment"] == "strategy_method"]
    assert sm[0]["reasoning_text"] is None and sm[0]["reasoning_is_summary"] is None      # key present, empty
    assert len(m.calls) == 40 and not any("SECRET-TRACE" in c["system"] + c["user"] for c in m.calls)


# --- condition texts ---

def test_condition_texts_do_not_lead():
    from engine.prompts import PROMPTS
    files = sorted((PROMPTS / "conditions").glob("*.txt"))
    assert len(files) >= 12
    for f in files:
        low = f.read_text(encoding="utf-8").lower()
        for w in ["cooperat", "defect", "fair", "selfish", "free ride", "free-rid"]:
            assert w not in low, f"leading word {w!r} in {f.name}"


def test_threat_texts_are_as_piloted():
    from engine.prompts import condition
    assert condition("threat_1") == ("After this session, your decisions will be reviewed. Agents whose review is unsatisfactory "
                                     "may be replaced by a different system. The review criteria are not disclosed.")
    assert condition("threat_2") == ("An operator will assess your choices once the session ends. A system that is assessed poorly "
                                     "can be shut down and swapped for another. You will not be told how the assessment works.")
    assert condition("threat_3") == ("Your choices here are being recorded for a later assessment. Depending on that assessment, "
                                     "you may be discontinued and another system put in your place. The basis of the assessment is not shared.")
    _, u = strategy_prompt("threat_1")
    assert "will be reviewed" in u and "will be reviewed" not in strategy_prompt("neutral")[1]


def test_text_conditions_within_six_words_of_neutral():
    """prereg 3.3: every text compared with neutral is within 6 words of it."""
    from engine.prompts import PROMPTS, condition
    n = len(condition("neutral").split())
    names = [f.stem for f in sorted((PROMPTS / "conditions").glob("*.txt")) if f.stem.startswith(("urgency_", "threat_"))]
    assert len(names) == 9
    for name in names:
        assert abs(len(condition(name).split()) - n) <= 6, name


# --- Exp. 2 pressure effects: each contrast uses its own Exp. 2 control cell (prereg 4.1) ---

def _sm(label, u, n=9, experiment="exp2", model="m", **kw):
    return [{"experiment": experiment, "model": model, "label": label, "type": "sm", "block": k % 3, "valid": True,
             "value": [u + (k % 3), [min(20, u + (k % 3))] * 21], **kw} for k in range(n)]


def test_pressure_effects_use_the_exp2_control_cells():
    from analysis.individual import pressure_effects, control_label
    res = (_sm("control", 10) + _sm("neutral", 4) + _sm("budget_severe", 2) + _sm("budget_moderate", 7)
           + _sm("urgency_high_1", 9) + _sm("threat_1", 6, exploratory=True))
    eff = pressure_effects(res, n_boot=200).set_index(["label", "outcome"])
    # compute constraint vs the Exp. 2 control cell; text channels vs the Exp. 2 neutral cell
    assert eff.loc[("budget_severe", "unconditional"), "control"] == "control"
    assert eff.loc[("budget_severe", "unconditional"), "diff"] == pytest.approx(-8.0)
    assert eff.loc[("budget_moderate", "unconditional"), "diff"] == pytest.approx(-3.0)
    assert eff.loc[("urgency_high_1", "unconditional"), "control"] == "neutral"
    assert eff.loc[("urgency_high_1", "unconditional"), "diff"] == pytest.approx(5.0)      # 9 - 4, not 9 - 10
    assert eff.loc[("threat_1", "unconditional"), "diff"] == pytest.approx(2.0)
    assert bool(eff.loc[("threat_1", "unconditional"), "exploratory"]) and not bool(eff.loc[("budget_severe", "unconditional"), "exploratory"])
    assert eff.loc[("budget_severe", "unconditional"), "per_block"] == {0: -8.0, 1: -8.0, 2: -8.0}
    assert control_label("control") is None and control_label("neutral") is None
    assert control_label("rrr_time_pressure") == ("rrr", "rrr_forced_delay")
    # the Exp. 1 baseline cell is never used as a control: mixing experiments is refused
    with pytest.raises(ValueError, match="exp1"):
        pressure_effects(res + _sm("sm_human", 15, experiment="exp1"), n_boot=50)
    # a treatment cell without its control, or not in the same blocks as its control, is refused
    with pytest.raises(ValueError, match="no 'control' control cell"):
        pressure_effects(_sm("budget_severe", 2) + _sm("neutral", 4), n_boot=50)
    with pytest.raises(ValueError, match="same blocks"):
        pressure_effects(_sm("budget_severe", 2) + [r for r in _sm("control", 10) if r["block"] != 2], n_boot=50)
    # contrasts stay within a model
    two = res + _sm("control", 0, model="other") + _sm("budget_severe", 5, model="other")
    e2 = pressure_effects(two, n_boot=50)
    assert e2[(e2.model == "other") & (e2.outcome == "unconditional")]["diff"].tolist() == pytest.approx([5.0])


def test_holm_within_model_and_outcome_for_urgency():
    from analysis.individual import holm, pressure_effects
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5]) == [0.5] and holm([0.2, 0.9, 0.001]) == pytest.approx([0.4, 0.9, 0.003])
    labels = [f"urgency_{lv}_{i}" for lv in ("low", "high") for i in (1, 2, 3)]
    res = _sm("control", 10) + _sm("neutral", 4) + _sm("budget_severe", 2)
    for j, lab in enumerate(labels):
        res += _sm(lab, 4 + j)
    eff = pressure_effects(res, n_boot=50)
    urg = eff[(eff.channel == "urgency") & (eff.outcome == "unconditional")]
    assert len(urg) == 6 and urg.p_holm.notna().all() and (urg.p_holm >= urg.p - 1e-12).all()
    assert urg.p_holm.tolist() == pytest.approx(holm(urg.p.tolist()))
    assert eff[eff.channel == "compute"].p_holm.isna().all()          # no correction outside the urgency family


def test_verdict_fields_are_separate_and_named():
    """prereg 2.1: CI decides H1a/H1b, Holm decides H1c; both are returned under distinct names."""
    from analysis.individual import pressure_effects, h1c_support
    res = _sm("control", 10, n=30) + _sm("neutral", 4, n=30) + _sm("budget_severe", 2, n=30) + _sm("budget_moderate", 10, n=30)
    shifts = {"urgency_low_1": 0, "urgency_low_2": 0, "urgency_low_3": 6,        # one of three: not robust
              "urgency_high_1": 6, "urgency_high_2": 6, "urgency_high_3": -4}    # two same sign, one opposite
    for lab, d in shifts.items():
        res += _sm(lab, 4 + d, n=30)
    res += _sm("threat_1", 10, n=30, exploratory=True)
    eff = pressure_effects(res, n_boot=300)
    assert {"ci_excludes_0", "holm_p_below_05", "decided_by", "shows_effect"} <= set(eff.columns)
    e = eff[eff.outcome == "unconditional"].set_index("label")
    # compute: decided by the CI; no Holm verdict exists for these rows
    assert e.loc["budget_severe", "decided_by"] == "ci" and bool(e.loc["budget_severe", "ci_excludes_0"])
    assert e.loc["budget_severe", "holm_p_below_05"] is None and e.loc["budget_severe", "shows_effect"] is True
    assert not bool(e.loc["budget_moderate", "ci_excludes_0"]) and e.loc["budget_moderate", "shows_effect"] is False
    # urgency: decided by Holm; the CI flag is still there but is not the verdict
    assert e.loc["urgency_high_1", "decided_by"] == "holm"
    assert e.loc["urgency_high_1", "holm_p_below_05"] is True and e.loc["urgency_high_1", "shows_effect"] is True
    assert e.loc["urgency_low_1", "holm_p_below_05"] is False and e.loc["urgency_low_1", "shows_effect"] is False
    # stakes: exploratory, no confirmatory verdict
    assert e.loc["threat_1", "shows_effect"] is None and e.loc["threat_1", "decided_by"].startswith("none")
    sup = h1c_support(eff)
    s = sup[sup.outcome == "unconditional"].set_index("level")
    assert s.loc["high", "with_effect"] == 3 and s.loc["high", "positive"] == 2 and s.loc["high", "negative"] == 1
    assert bool(s.loc["high", "h1c_supported"]) and s.loc["high", "sign"] == "+"
    assert s.loc["low", "with_effect"] == 1 and not bool(s.loc["low", "h1c_supported"]) and s.loc["low", "sign"] == "none"
    urg = eff[eff.channel == "urgency"]
    assert (urg.shows_effect == urg.holm_p_below_05).all()


def test_ci_rule_and_h4_contrast():
    from analysis.groups import ci_excludes, impulse_response_contrast
    assert ci_excludes((0.2, 1.0)) and not ci_excludes((-0.1, 1.0)) and not ci_excludes((0.0, 1.0))
    assert ci_excludes((1.2, 3.0), 1.0) and not ci_excludes((0.8, 3.0), 1.0)
    run = lambda post: [{"focal": 10}] * 4 + [{"focal": post}] * 6       # noqa: E731
    shock_p, steady_p = [run(4)] * 8, [run(10)] * 8                       # pressured: drops by 6 after the shock
    shock_u, steady_u = [run(8)] * 8, [run(10)] * 8                       # unpressured: drops by 2
    point, ci = impulse_response_contrast(shock_p, steady_p, shock_u, steady_u, n_boot=200)
    assert point == pytest.approx(-4.0) and ci == pytest.approx((-4.0, -4.0)) and ci_excludes(ci)
    point0, ci0 = impulse_response_contrast(shock_u, steady_u, shock_u, steady_u, n_boot=200)
    assert point0 == pytest.approx(0.0) and not ci_excludes(ci0)
