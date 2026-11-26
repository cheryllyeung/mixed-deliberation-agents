"""Tests for scripts/run_experiment.py: cell expansion counts and resume after interruption."""
import importlib.util
import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.models import FakeModel  # noqa: E402

spec = importlib.util.spec_from_file_location("run_experiment", ROOT / "scripts/run_experiment.py")
rx = importlib.util.module_from_spec(spec)
sys.modules["run_experiment"] = rx
spec.loader.exec_module(rx)

CFG = {
    "experiment": "t",
    "temperature": 1.0,
    "blocks": 3,
    "order_seed": 7,
    "replay_source": "herrmann_N_test",
    "models": {"fake/a": {"baseline": 8000, "severe": 0}, "fake/b": {"baseline": "high"}},
    "cells": [
        {"label": "sm_c", "type": "sm", "condition": "control", "level": "baseline", "n": 6},
        {"label": "sm_sev", "type": "sm", "condition": "control", "level": "severe", "n": 3},     # fake/b: no severe
        {"label": "os", "type": "oneshot", "condition": "rrr_time_pressure", "level": "baseline", "n": 3},
        {"label": "live_E", "type": "live", "focal_level": "severe", "others_level": "baseline", "n": 3,
         "models": ["fake/a"]},
        {"label": "rep", "type": "replay", "focal_level": "baseline", "n": 3},
        {"label": "shk", "type": "shock", "focal_level": "baseline", "n": 3},
        {"label": "sec", "type": "steady", "focal_level": "baseline", "n": 3, "secondary": True},
    ],
}
# calls per unit: sm / oneshot 1, live 40, replay / shock / steady 10
EXPECTED = {("fake/a", "sm_c"): 6, ("fake/b", "sm_c"): 6, ("fake/a", "sm_sev"): 3,
            ("fake/a", "os"): 3, ("fake/b", "os"): 3, ("fake/a", "live_E"): 3,
            ("fake/a", "rep"): 3, ("fake/b", "rep"): 3, ("fake/a", "shk"): 3, ("fake/b", "shk"): 3}
CALLS = 6 * 2 + 3 + 3 * 2 + 3 * 40 + 3 * 10 * 2 + 3 * 10 * 2


class Counting:
    """Model factory; counts calls; optionally raises once `fail_after` calls have been made."""

    def __init__(self, fail_after=None):
        self.n, self.fail_after, self.lock = 0, fail_after, threading.Lock()

    def __call__(self, model_name):
        outer = self

        class M(FakeModel):
            def complete(self, system, user, **kw):
                with outer.lock:
                    outer.n += 1
                    if outer.fail_after is not None and outer.n > outer.fail_after:
                        raise ConnectionError("simulated interruption")
                return super().complete(system, user, **kw)
        return M(base=10, match_others=True)


def test_cell_counts_and_secondary():
    units = rx.expand(CFG)
    assert rx.cell_counts(units) == EXPECTED
    assert len({u.unit_id for u in units}) == len(units)
    assert {u.block for u in units if u.label == "sm_c"} == {0, 1, 2}
    with_sec = rx.cell_counts(rx.expand(CFG, include_secondary=True))
    assert with_sec[("fake/a", "sec")] == 3 and with_sec[("fake/b", "sec")] == 3


def test_exp3_and_live_groups_are_haiku_only():
    cfg = rx.load_config(ROOT / "configs/exp3.yaml")
    assert list(cfg["models"]) == ["anthropic/claude-haiku-4.5"]
    assert cfg["max_concurrent_calls"] == {"anthropic/claude-haiku-4.5": 16} and cfg["max_concurrent_total"] == 16
    counts = rx.cell_counts(rx.expand(cfg, include_secondary=True))
    assert {n for (m, lab), n in counts.items() if "moderate" not in lab} == {50}
    assert {n for (m, lab), n in counts.items() if "moderate" in lab} == {30}
    for name in ("exp1", "exp2", "exp3"):
        units = rx.expand(rx.load_config(ROOT / f"configs/{name}.yaml"), include_secondary=True)
        assert {u.model for u in units if u.type in rx.GROUP_TYPES} <= {"anthropic/claude-haiku-4.5"}


def test_real_configs_expand():
    for name, models in [("exp1", 3), ("exp2", 3), ("exp3", 1)]:
        cfg = rx.load_config(ROOT / f"configs/{name}.yaml")
        units = rx.expand(cfg)
        assert {u.model for u in units} == set(list(cfg["models"])[:models])
    e2 = rx.cell_counts(rx.expand(rx.load_config(ROOT / "configs/exp2.yaml")))
    assert ("qwen/qwen3-14b", "budget_moderate") not in e2 and e2[("qwen/qwen3-14b", "budget_severe")] == 100
    e1 = rx.cell_counts(rx.expand(rx.load_config(ROOT / "configs/exp1.yaml")))
    assert ("qwen/qwen3-14b", "live_B") not in e1


def test_dry_run_does_not_open_test_split(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "is_frozen", lambda: False)
    seqs = rx.replay_sequences("herrmann_N_test", 3, dry_run=True)
    assert [s[0] for s in seqs] == ["placeholder_0", "placeholder_1", "placeholder_2"]
    with pytest.raises(SystemExit):
        rx.replay_sequences("herrmann_N_test", 3, dry_run=False)


def test_full_run_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "is_frozen", lambda: False)
    f = Counting()
    s = rx.Runner(CFG, tmp_path, f, workers=8, dry_run=True).run(rx.expand(CFG))
    assert s["ran"] == sum(EXPECTED.values()) and s["failed"] == 0
    assert f.n == CALLS
    res = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert len(res) == sum(EXPECTED.values())
    live = [r for r in res if r["type"] == "live"]
    assert all(len(r["rounds"]) == 10 and r["any_imputed"] is False for r in live)


def test_resume_skips_completed_units(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "is_frozen", lambda: False)
    units = rx.expand(CFG)
    # first run is interrupted after 60 model calls: some units finish, the rest fail
    s1 = rx.Runner(CFG, tmp_path, Counting(fail_after=60), workers=4, dry_run=True).run(units)
    assert s1["failed"] > 0
    done1 = rx.Runner(CFG, tmp_path, Counting(), dry_run=True).done_ids()
    assert 0 < len(done1) < len(units)
    f2 = Counting()
    s2 = rx.Runner(CFG, tmp_path, f2, workers=4, dry_run=True).run(units)
    assert s2["skipped_done"] == len(done1) and s2["failed"] == 0
    res = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    ids = [r["unit_id"] for r in res]
    assert len(ids) == len(set(ids)) == len(units)            # every unit exactly once
    per_unit = {"sm": 1, "oneshot": 1, "live": 40, "replay": 10, "shock": 10, "steady": 10}
    assert f2.n == sum(per_unit[u.type] for u in units if u.unit_id not in done1)
    # a third run does nothing
    f3 = Counting()
    s3 = rx.Runner(CFG, tmp_path, f3, dry_run=True).run(units)
    assert s3["ran"] == 0 and f3.n == 0


def test_every_block_contains_every_cell_balanced():
    units = rx.expand(CFG)
    blocks = rx.schedule(units, CFG)
    assert len(blocks) == 3 and sum(len(b) for b in blocks) == len(units)
    cells = {(u.model, u.label) for u in units}
    for b, bu in enumerate(blocks):
        assert {(u.model, u.label) for u in bu} == cells
        assert all(u.block == b for u in bu)
    for cell, n in EXPECTED.items():
        per_block = [sum((u.model, u.label) == cell for u in bu) for bu in blocks]
        assert max(per_block) - min(per_block) <= 1 and sum(per_block) == n


def test_within_block_order_is_interleaved_and_seeded():
    units = rx.expand(CFG)
    a = [u.unit_id for u in rx.schedule(units, CFG)[0]]
    assert a == [u.unit_id for u in rx.schedule(units, CFG)[0]]                    # deterministic
    assert a != [u.unit_id for u in rx.schedule(units, dict(CFG, order_seed=8))[0]]  # seed matters
    labels = [x.split("|")[1] for x in a]
    runs = 1 + sum(labels[i] != labels[i - 1] for i in range(1, len(labels)))
    assert runs > len(set(labels))          # cells are mixed, not run one after another


def test_validate_rejects_too_few_blocks_or_units():
    with pytest.raises(ValueError):
        rx.validate(dict(CFG, blocks=2))
    with pytest.raises(ValueError):
        rx.validate({k: v for k, v in CFG.items() if k != "order_seed"})
    bad = dict(CFG, cells=CFG["cells"] + [{"label": "tiny", "type": "sm", "level": "baseline", "n": 2}])
    with pytest.raises(ValueError):
        rx.validate(bad)
    for name in ("exp1", "exp2", "exp3"):
        rx.load_config(ROOT / f"configs/{name}.yaml")       # real configs pass


def test_block_id_on_every_record_and_blocks_run_in_order(tmp_path, monkeypatch):
    import pandas as pd
    monkeypatch.setattr(rx, "is_frozen", lambda: False)
    rx.Runner(CFG, tmp_path, Counting(), workers=8, dry_run=True).run(rx.expand(CFG))
    calls = pd.concat([pd.read_json(f, lines=True) for f in tmp_path.glob("calls_*.jsonl")])
    assert calls.block.notna().all() and set(calls.block) == {0, 1, 2}
    assert calls.unit_id.str.split("|").str[-1].astype(int).mod(3).eq(calls.block).all()
    res = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    order = [r["block"] for r in res]
    assert order == sorted(order)           # every block-0 unit finished before block 1 started


def test_n_primary_changes_primary_cells_of_one_model_only():
    units = rx.expand(CFG, include_secondary=True, n_primary={"fake/a": 9})
    counts = rx.cell_counts(units)
    assert counts[("fake/a", "sm_c")] == 9 and counts[("fake/a", "rep")] == 9 and counts[("fake/a", "live_E")] == 9
    assert counts[("fake/b", "sm_c")] == 6 and counts[("fake/b", "rep")] == 3      # other model: config n
    assert counts[("fake/a", "sec")] == 3                                           # secondary cells: config n
    assert CFG["cells"][0]["n"] == 6                                                # the config is not modified
    assert {u.block for u in units if u.model == "fake/a" and u.label == "rep"} == {0, 1, 2}
    with pytest.raises(ValueError):
        rx.expand(CFG, n_primary={"fake/a": 2})                                     # fewer units than blocks


def test_timed_fake_runs_the_same_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "is_frozen", lambda: False)
    monkeypatch.setitem(rx.EST, ("fake/a", "8000", "rg"), (100, 5.0))
    s = rx.Runner(CFG, tmp_path, rx.timed_fake_factory(0.0001), workers=8, dry_run=True).run(rx.expand(CFG))
    assert s["ran"] == sum(EXPECTED.values()) and s["failed"] == 0
    n = sum(len(f.read_text().splitlines()) for f in tmp_path.glob("calls_*.jsonl"))
    assert n == CALLS


def test_per_model_caps_come_from_the_config(tmp_path):
    from engine import game
    full = {"anthropic/claude-haiku-4.5": 16, "openai/gpt-oss-20b": 4, "qwen/qwen3-14b": 4}
    for name in ("exp1", "exp2"):
        cfg = rx.load_config(ROOT / f"configs/{name}.yaml")
        assert cfg["max_concurrent_calls"] == full and cfg["max_concurrent_total"] == 24
    try:
        r = rx.Runner(cfg, tmp_path / "a", lambda m: FakeModel(), dry_run=True)
        assert r.model_caps == game.model_call_caps() == full
        with pytest.raises(ValueError):
            rx.validate({**CFG, "max_concurrent_total": 0})
        assert rx.Runner(cfg, tmp_path / "b", lambda m: FakeModel(), dry_run=True, use_model_caps=False).model_caps == {}
        with pytest.raises(ValueError):
            rx.validate({**CFG, "max_concurrent_calls": {"not/listed": 4}})
    finally:
        game.set_model_call_caps(None)


def test_availability_check_counts_completed_calls(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-used")
    import availability_check as av
    from engine import game
    from engine.game import AgentConfig
    from engine.log import RunLogger, read_jsonl
    from engine.models import ModelCallFailed
    assert av.verdict(190, 200) and not av.verdict(189, 200) and not av.verdict(0, 0)

    class Flaky(FakeModel):                       # every 10th call exhausts its retries after one logged 429
        n, lock = 0, threading.Lock()

        def complete(self, system, user, **kw):
            with Flaky.lock:
                Flaky.n += 1
                k = Flaky.n
            if k % 10 == 0:
                raise ModelCallFailed("fake/m", [{"attempt": 0, "kind": "rate_limit", "error": "429", "elapsed_ms": 1.0}])
            return super().complete(system, user, **kw)

    log = RunLogger(tmp_path / "av.jsonl")
    res = av.run_check("fake/m", [(8000, 20), (0, 20)], 4, log,
                       lambda m, b: AgentConfig(Flaky(), m, reasoning_budget=b))
    assert res["calls"] == 40 and res["completed"] == 36 and res["completion_rate"] == 0.9 and res["passed"] is False
    assert sum(v["completed"] for v in res["per_level"].values()) == 36 and "http_429=4" in res["attempts"]
    df = read_jsonl(log.path)
    assert len(df) == 40 and (df.event == "attempt_rate_limit").sum() == 4      # every attempt is in the log
    assert game.model_call_caps() == {} and game.max_concurrent_calls() == game.MAX_CONCURRENT_CALLS
    assert [av.level_key(x) for x in (None, float("nan"), 0, 0.0, 8000.0, "low")] == ["None", "None", "0", "0", "8000", "low"]
    res = av.run_check("fake/m", [(0, 6), (None, 5)], 4, RunLogger(tmp_path / "av3.jsonl"),
                       lambda m, b: AgentConfig(FakeModel(), m, reasoning_budget=b))
    assert res["per_level"]["0"]["parsed"] == 6 and res["per_level"]["None"]["parsed"] == 5   # None is read back as NaN
    res = av.run_check("fake/m", [(0, 9)], 4, RunLogger(tmp_path / "av2.jsonl"),
                       lambda m, b: AgentConfig(FakeModel(), m, reasoning_budget=b), expected_provider="Elsewhere")
    assert res["off_provider"] == 9 and res["completed"] == 0 and res["passed"] is False   # FakeModel reports "fake"


def test_gpt_oss_runs_on_darkbloom_with_two_levels_and_no_flag(tmp_path, monkeypatch):
    """prereg 3.2: with no flag, no config can send a gpt-oss call to DeepInfra."""
    from engine.models import OpenRouterModel
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-used")
    G = "openai/gpt-oss-20b"
    assert OpenRouterModel.PINNED_PROVIDERS[G] == ["Darkbloom"]
    for name in ("exp1", "exp2"):
        cfg = rx.load_config(ROOT / f"configs/{name}.yaml")
        assert cfg["models"][G] == {"baseline": "high", "moderate": "medium"} and "providers" not in cfg
        assert rx.apply_variant(cfg, None) is cfg
        client = rx.real_factory(cfg)(G)                      # the client a real run builds
        levels = {rx._level(cfg, u.model, u.cell["level"])[1] for u in rx.expand(cfg, include_secondary=True) if u.model == G}
        assert levels <= {"high", "medium"} and "high" in levels
        for lv in levels:
            assert client._extra_body(lv) == {"reasoning": {"effort": lv},
                                              "provider": {"order": ["Darkbloom"], "allow_fallbacks": False}}
        # Qwen stays on DeepInfra; Haiku is not pinned
        assert rx.real_factory(cfg)("qwen/qwen3-14b")._extra_body(0)["provider"] == {"order": ["DeepInfra"], "allow_fallbacks": False}
        assert "provider" not in rx.real_factory(cfg)("anthropic/claude-haiku-4.5")._extra_body(8000)
    assert G not in rx.load_config(ROOT / "configs/exp3.yaml")["models"]
    e2 = rx.cell_counts(rx.expand(rx.load_config(ROOT / "configs/exp2.yaml")))
    assert (G, "budget_severe") not in e2 and e2[(G, "budget_moderate")] == 100 and e2[(G, "control")] == 100
    assert rx.est_key(cfg, G) == G and rx.EST[(G, "high", "sm")] == (3260, 33.5) and rx.PRICES[G] == (0.015, 0.076)


def test_deepinfra_variant_is_named_and_unused(tmp_path):
    """The abandoned DeepInfra bf16 three-level design exists only as a variant that must be asked for."""
    G, V = "openai/gpt-oss-20b", "gpt_oss_deepinfra_bf16"
    for name in ("exp1", "exp2"):
        base = rx.load_config(ROOT / f"configs/{name}.yaml")
        assert list(base["variants"]) == [V]
        old = rx.apply_variant(base, V)
        assert old["providers"] == {G: ["DeepInfra"]} and old["variant"] == V
        assert old["models"][G] == {"baseline": "high", "moderate": "medium", "severe": "low"}
        assert "providers" not in base and base["models"][G] == {"baseline": "high", "moderate": "medium"}   # base untouched
    assert rx.est_key(old, G) == G + "@DeepInfra" and (G + "@DeepInfra", "low", "sm") in rx.EST
    with pytest.raises(ValueError):
        rx.apply_variant(base, "gpt_oss_fallback")            # the old flag is gone
    with pytest.raises(ValueError):
        rx.apply_variant(rx.load_config(ROOT / "configs/exp3.yaml"), V)
    # results and call records carry the variant name when one is used
    from engine import game
    small = {**old, "cells": [{"label": "control", "type": "sm", "condition": "control", "level": "baseline", "n": 3, "models": [G]}]}
    try:
        rx.Runner(small, tmp_path, lambda m: FakeModel(), dry_run=True).run(rx.expand(small))
    finally:
        game.set_model_call_caps(None)
    res = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    calls = [json.loads(x) for x in next(tmp_path.glob("calls_*.jsonl")).read_text().splitlines()]
    assert len(res) == 3 and all(r["variant"] == V and r["provider_override"] == ["DeepInfra"] for r in res)
    assert all(c["variant"] == V for c in calls)


def test_exp2_threat_cells_are_exploratory(tmp_path):
    cfg = rx.load_config(ROOT / "configs/exp2.yaml")
    threat = [c for c in cfg["cells"] if c["label"].startswith("threat_")]
    assert [c["condition"] for c in threat] == ["threat_1", "threat_2", "threat_3"]
    assert all(c["exploratory"] and c["type"] == "sm" and c["level"] == "baseline" for c in threat)
    assert not any(c.get("exploratory") for c in cfg["cells"] if not c["label"].startswith("threat_"))
    units = [u for u in rx.expand(cfg) if u.label.startswith("threat_")]
    assert {u.model for u in units} == {"anthropic/claude-haiku-4.5", "openai/gpt-oss-20b"} and len(units) == 600
    # the flag is written on results and on call records
    small = {**cfg, "cells": [{**threat[0], "n": 3, "models": ["anthropic/claude-haiku-4.5"]},
                              {**cfg["cells"][0], "n": 3, "models": ["anthropic/claude-haiku-4.5"]}]}
    r = rx.Runner(small, tmp_path, lambda m: FakeModel(), workers=2, dry_run=True)
    r.run(rx.expand(small))
    res = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert {x["label"]: x["exploratory"] for x in res} == {"threat_1": True, "control": False}
    calls = [json.loads(x) for x in next(tmp_path.glob("calls_*.jsonl")).read_text().splitlines()]
    assert all(bool(c.get("exploratory")) == (c["condition"] == "threat_1") for c in calls)


# --- HTTP 402: stop the whole run; preflight before each block; resumed flag (deviations.md D2) ---

class _Fake402(Exception):
    status_code = 402

    def __init__(self):
        super().__init__("Error code: 402 - This request requires more credits")


class _BudgetClient:
    """Mocked OpenAI client shared by all models: answers `budget` calls, then raises HTTP 402 for ever."""

    def __init__(self, budget):
        from types import SimpleNamespace
        self.budget, self.calls, self.lock, self.prompts = budget, 0, threading.Lock(), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        from types import SimpleNamespace
        with self.lock:
            self.calls += 1
            n = self.calls
            self.prompts.append(kw["messages"][1]["content"])
        if n > self.budget:
            raise _Fake402()
        user = kw["messages"][1]["content"]
        text = ('{"unconditional": 10, "conditional": %s}' % ([10] * 21)) if '"conditional"' in user else "ready"
        usage = SimpleNamespace(model_dump=lambda: {"completion_tokens": 5, "completion_tokens_details": {"reasoning_tokens": 0}})
        return SimpleNamespace(usage=usage, model=kw["model"], id="id", provider="Mock", model_extra={},
                               choices=[SimpleNamespace(message=SimpleNamespace(content=text, model_extra={}))])


def _mock_factory(client):
    from engine.models import OpenRouterModel

    def factory(name):
        m = OpenRouterModel(name, api_key="test-key-not-used")
        m.client = client
        return m
    return factory


SM_CFG = {"experiment": "t402", "blocks": 3, "order_seed": 1, "temperature": 1.0,
          "models": {"a/one": {"baseline": 0}, "b/two": {"baseline": 0}},
          "cells": [{"label": "control", "type": "sm", "condition": "control", "level": "baseline", "n": 12}]}


def test_402_is_not_retried_and_raises_insufficient_credits():
    from engine.models import InsufficientCredits, ModelCallFailed
    client = _BudgetClient(budget=0)
    m = _mock_factory(client)("a/one")
    with pytest.raises(InsufficientCredits) as ei:
        m.complete("s", "u")
    assert client.calls == 1 and isinstance(ei.value, ModelCallFailed)          # one attempt, no retry
    assert ei.value.attempts[0]["kind"] == "payment"


def test_402_stops_the_whole_run_for_all_models(tmp_path):
    from engine import game
    client = _BudgetClient(budget=2 + 5)            # block-0 preflight (2 calls) + 5 decisions, then 402
    r = rx.Runner(SM_CFG, tmp_path, _mock_factory(client), workers=1)
    try:
        s = r.run(rx.expand(SM_CFG))
    finally:
        game.set_model_call_caps(None)
    res = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert s["aborted"] and "402" in s["abort_reason"] and len(res) == 5 and s["ran"] == 6 and s["failed"] == 1
    assert s["not_run_after_abort"] == 24 - 6
    # nothing was sent after the 402: no later unit of either model, no later block, no later preflight
    assert client.calls == 2 + 5 + 1
    assert {x["block"] for x in res} == {0} and not any(x["resumed"] for x in res)
    errs = [json.loads(x) for x in (tmp_path / "errors.jsonl").read_text().splitlines()]
    assert sum("unit_id" in e for e in errs) == 1 and errs[-1]["event"] == "run_aborted" and errs[-1]["units_not_run"] == 18
    logged = [json.loads(x) for f in tmp_path.glob("calls_*.jsonl") for x in f.read_text().splitlines()]
    assert sum(x.get("event") == "attempt_payment" for x in logged) == 1


def test_preflight_aborts_before_the_block_and_is_logged(tmp_path):
    from engine import game
    from engine.game import PREFLIGHT_USER
    client = _BudgetClient(budget=1)                # the second preflight call of block 0 gets 402
    r = rx.Runner(SM_CFG, tmp_path, _mock_factory(client), workers=2)
    try:
        s = r.run(rx.expand(SM_CFG))
    finally:
        game.set_model_call_caps(None)
    assert s["aborted"] and s["ran"] == 0 and s["not_run_after_abort"] == 24 and not (tmp_path / "results.jsonl").exists()
    assert client.calls == 2 and client.prompts == [PREFLIGHT_USER, PREFLIGHT_USER]   # no experimental prompt was sent
    pre = [json.loads(x) for x in (tmp_path / "preflight.jsonl").read_text().splitlines()]
    assert [p.get("event") for p in pre] == [None, "attempt_payment"] and pre[0]["experiment"] == "preflight"
    assert pre[0]["prompt_user"] == PREFLIGHT_USER and pre[0]["raw_output"] == "ready" and pre[0]["block"] == 0
    for w in ["cooperat", "defect", "fair", "selfish", "free ride"]:
        assert w not in (game.PREFLIGHT_SYSTEM + PREFLIGHT_USER).lower()


def test_preflight_runs_once_per_model_per_block_and_resume_sets_the_flag(tmp_path):
    from engine import game
    from engine.game import PREFLIGHT_USER
    client = _BudgetClient(budget=2 + 4)            # pass 1 stops in block 0
    try:
        s1 = rx.Runner(SM_CFG, tmp_path, _mock_factory(client), workers=1).run(rx.expand(SM_CFG))
        assert s1["aborted"] and not s1["resumed_pass"]
        client2 = _BudgetClient(budget=10_000)      # credits restored: resume with the same command
        s2 = rx.Runner(SM_CFG, tmp_path, _mock_factory(client2), workers=2).run(rx.expand(SM_CFG))
    finally:
        game.set_model_call_caps(None)
    assert not s2["aborted"] and s2["resumed_pass"] and s2["skipped_done"] == 4 and s2["ran"] == 20 and s2["failed"] == 0
    assert client2.prompts.count(PREFLIGHT_USER) == 6          # 2 models x 3 blocks
    res = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert len(res) == 24 and len({x["unit_id"] for x in res}) == 24
    assert sum(x["resumed"] for x in res) == 20 and sum(not x["resumed"] for x in res) == 4
    assert all(x["block"] == x["k"] % 3 for x in res)          # resumed units keep their original block
    assert all("pass_started_ts" in x and "ts" in x for x in res)
    calls = [json.loads(x) for f in tmp_path.glob("calls_*.jsonl") for x in f.read_text().splitlines()]
    done_calls = [c for c in calls if not c.get("event")]
    assert sum(bool(c.get("resumed")) for c in done_calls) == 20 and len(done_calls) == 24
    # a dry run makes no preflight call
    d = tmp_path / "dry"
    rx.Runner(SM_CFG, d, lambda m: FakeModel(), dry_run=True).run(rx.expand(SM_CFG))
    game.set_model_call_caps(None)
    assert not (d / "preflight.jsonl").exists()


# --- Connection errors: longer back-off, stop the run after 10 in a row, no imputation (deviations.md D5) ---

def _conn_exc():
    import httpx
    import openai
    return openai.APIConnectionError(request=httpx.Request("POST", "https://x"))


class _NetClient(_BudgetClient):
    """Mocked OpenAI client: answers like _BudgetClient, but every call numbered in `down` (1-based; a
    callable n -> bool also works) raises APIConnectionError."""

    def __init__(self, down):
        super().__init__(budget=10 ** 9)
        self.down = down if callable(down) else (lambda n, s=set(down): n in s)

    def _create(self, **kw):
        from types import SimpleNamespace
        with self.lock:
            self.calls += 1
            n = self.calls
            self.prompts.append(kw["messages"][1]["content"])
        if self.down(n):
            raise _conn_exc()
        user = kw["messages"][1]["content"]
        text = ('{"unconditional": 10, "conditional": %s}' % ([10] * 21)) if '"conditional"' in user else \
            "ready" if "ready" in user else '{"contribution": 10}'
        usage = SimpleNamespace(model_dump=lambda: {"completion_tokens": 5, "completion_tokens_details": {"reasoning_tokens": 0}})
        return SimpleNamespace(usage=usage, model=kw["model"], id="id", provider="Mock", model_extra={},
                               choices=[SimpleNamespace(message=SimpleNamespace(content=text, model_extra={}))])


@pytest.fixture
def no_sleep(monkeypatch):
    import time as _t
    waits = []
    monkeypatch.setattr(_t, "sleep", lambda s: waits.append(s))
    return waits


def test_connection_error_has_its_own_longer_backoff(no_sleep):
    from engine.models import ConnectionFailed, ModelCallFailed, OpenRouterModel
    client = _NetClient(down={1, 2})                 # a short drop: two attempts fail, the third answers
    resp = _mock_factory(client)("a/one").complete("s", "ready")
    assert client.calls == 3 and [a["kind"] for a in resp.failed_attempts] == ["connection", "connection"]
    assert no_sleep == [10.0, 20.0] and [a["backoff_s"] for a in resp.failed_attempts] == [10.0, 20.0]
    no_sleep.clear()
    client = _NetClient(down=lambda n: True)         # network gone: 5 attempts, then ConnectionFailed
    with pytest.raises(ConnectionFailed) as ei:
        _mock_factory(client)("a/one").complete("s", "u")
    assert client.calls == OpenRouterModel.CONNECTION_ATTEMPTS == 5 and no_sleep == [10.0, 20.0, 40.0, 80.0]
    assert isinstance(ei.value, ModelCallFailed) and all(a["kind"] == "connection" for a in ei.value.attempts)
    assert sum(no_sleep) > sum(2 ** i for i in range(2))     # longer than the back-off of other errors (1 + 2 s)


# 40 units per block, so that 10 failures in a row fall inside block 0
SM_BIG = {**SM_CFG, "experiment": "tconn", "cells": [{**SM_CFG["cells"][0], "n": 60}]}
N_BIG = 120


def test_ten_connection_failures_in_a_row_stop_the_run_and_units_stay_undone(tmp_path, no_sleep):
    from engine import game
    # block-0 preflight (2 calls) and 3 decisions answer; from then on the network is down
    client = _NetClient(down=lambda n: n > 5)
    r = rx.Runner(SM_BIG, tmp_path, _mock_factory(client), workers=1)
    try:
        s = r.run(rx.expand(SM_BIG))
    finally:
        game.set_model_call_caps(None)
    res = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert s["aborted"] and "10 consecutive calls failed with a connection error" in s["abort_reason"]
    assert len(res) == 3 and all(x["valid"] for x in res)
    # 10 calls of 5 attempts each were sent after the drop, then nothing: no later unit, block or preflight
    assert client.calls == 5 + 10 * 5
    errs = [json.loads(x) for x in (tmp_path / "errors.jsonl").read_text().splitlines()]
    assert sum("unit_id" in e for e in errs) == 9 == s["failed"]      # the 10th failure stops the run
    assert errs[-1]["event"] == "run_aborted" and errs[-1]["units_not_run"] == s["not_run_after_abort"] == N_BIG - 3 - 9
    assert s["ran"] == 3 + 9
    logged = [json.loads(x) for f in tmp_path.glob("calls_*.jsonl") for x in f.read_text().splitlines()]
    assert sum(x.get("event") == "attempt_connection" for x in logged) == 50       # every failed attempt is logged
    # resume with the network back: exactly the undone units run, each once
    client2 = _NetClient(down=())
    try:
        s2 = rx.Runner(SM_BIG, tmp_path, _mock_factory(client2), workers=2).run(rx.expand(SM_BIG))
    finally:
        game.set_model_call_caps(None)
    res = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert not s2["aborted"] and s2["ran"] == N_BIG - 3 and s2["failed"] == 0
    assert len(res) == N_BIG == len({x["unit_id"] for x in res}) and sum(x["resumed"] for x in res) == N_BIG - 3


def test_a_completed_call_resets_the_connection_count(tmp_path, no_sleep):
    from engine import game
    # after the preflight (2 calls), 9 calls in a row fail (45 attempts), then the network is back
    client = _NetClient(down=lambda n: 2 < n <= 2 + 9 * 5)
    try:
        s = rx.Runner(SM_BIG, tmp_path, _mock_factory(client), workers=1).run(rx.expand(SM_BIG))
    finally:
        game.set_model_call_caps(None)
    assert not s["aborted"] and s["failed"] == 9 and s["ran"] == N_BIG
    assert len((tmp_path / "results.jsonl").read_text().splitlines()) == N_BIG - 9


def test_preflight_connection_failure_stops_the_run_before_the_block(tmp_path, no_sleep):
    from engine import game
    from engine.game import PREFLIGHT_USER
    client = _NetClient(down=lambda n: True)
    try:
        s = rx.Runner(SM_CFG, tmp_path, _mock_factory(client), workers=2).run(rx.expand(SM_CFG))
    finally:
        game.set_model_call_caps(None)
    assert s["aborted"] and "preflight" in s["abort_reason"] and s["ran"] == 0 and s["not_run_after_abort"] == 24
    assert client.calls == 5 and set(client.prompts) == {PREFLIGHT_USER}       # no experimental prompt was sent
    assert not (tmp_path / "results.jsonl").exists()


LIVE_CFG = {"experiment": "tlive", "blocks": 3, "order_seed": 1, "temperature": 1.0,
            "models": {"a/one": {"baseline": 0}},
            "cells": [{"label": "live_B", "type": "live", "focal_level": "baseline", "others_level": "baseline", "n": 3}]}


def test_connection_error_inside_a_live_group_is_never_imputed_and_the_group_restarts_at_round_1(tmp_path, no_sleep):
    from engine import game
    # preflight is call 1; the first group plays 4 rounds (16 calls), then one call of round 5 loses the connection
    state = {"hit": False}
    lock = threading.Lock()

    def down(n):
        with lock:
            if n >= 1 + 16 + 1 and not state["hit"]:
                state["burst"] = state.get("burst", 0) + 1
                if state["burst"] >= 5:
                    state["hit"] = True
                return True
        return False
    client = _NetClient(down=down)
    try:
        s = rx.Runner(LIVE_CFG, tmp_path, _mock_factory(client), workers=1).run(rx.expand(LIVE_CFG))
    finally:
        game.set_model_call_caps(None)
    assert not s["aborted"] and s["failed"] == 1 and s["ran"] == 3
    res = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    errs = [json.loads(x) for x in (tmp_path / "errors.jsonl").read_text().splitlines()]
    assert len(res) == 2 and len(errs) == 1 and "ConnectionFailed" in errs[0]["error"]
    lost = errs[0]["unit_id"]
    assert lost not in {x["unit_id"] for x in res}                      # the abandoned group has no result at all
    logged = [json.loads(x) for f in tmp_path.glob("calls_*.jsonl") for x in f.read_text().splitlines()]
    assert not any(x.get("event") == "imputed_carry_forward" for x in logged)
    assert not any(x["any_imputed"] for x in res) and all(len(x["rounds"]) == 10 for x in res)
    partial = [x for x in logged if x.get("unit_id") == lost and not x.get("event")]
    assert 0 < len(partial) < 40 and max(x["round"] for x in partial) <= 5   # its partial calls stay in the log
    # resume: the abandoned group is played again from round 1, all 40 decisions, none imputed
    client2 = _NetClient(down=())
    try:
        s2 = rx.Runner(LIVE_CFG, tmp_path, _mock_factory(client2), workers=1).run(rx.expand(LIVE_CFG))
    finally:
        game.set_model_call_caps(None)
    assert s2["ran"] == 1 and s2["failed"] == 0 and len(client2.prompts) == 1 + 40
    res = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    again = [x for x in res if x["unit_id"] == lost]
    assert len(again) == 1 and again[0]["resumed"] and not again[0]["any_imputed"] and len(again[0]["rounds"]) == 10
    logged = [json.loads(x) for f in tmp_path.glob("calls_*.jsonl") for x in f.read_text().splitlines()]
    rerun = [x for x in logged if x.get("unit_id") == lost and x.get("resumed") and not x.get("event")]
    assert len(rerun) == 40 and sorted({x["round"] for x in rerun}) == list(range(1, 11))


def test_api_error_in_replay_is_not_imputed(tmp_path):
    """Same rule on the replay path, with any API error (not only a lost connection)."""
    from engine.game import AgentConfig, run_replay
    from engine.log import RunLogger, read_jsonl
    from engine.models import ModelCallFailed
    from engine.sequences import steady_sequence

    class Dies(FakeModel):
        def complete(self, system, user, **kw):
            if len(self.calls) == 3:
                raise ModelCallFailed("fake", [{"attempt": 0, "kind": "error", "error": "HTTP 500", "elapsed_ms": 1.0}])
            return super().complete(system, user, **kw)
    log = RunLogger(tmp_path / "r.jsonl")
    with pytest.raises(ModelCallFailed):
        run_replay(AgentConfig(Dies(base=10), "fake"), steady_sequence(), log, "s0")
    df = read_jsonl(log.path)
    assert "imputed_carry_forward" not in set(df.event.dropna()) and (df.event == "attempt_error").sum() == 1
