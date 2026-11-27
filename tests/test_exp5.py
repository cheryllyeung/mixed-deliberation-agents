"""Exp. 5 (deviations.md D11): the multiplier parameter, configs/exp5.yaml, the comprehension keys, the Exp. 5
estimator, and the checks that nothing of Exp. 1-3 changed."""
import copy
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analysis import exp5 as E  # noqa: E402
from analysis import individual as I  # noqa: E402
from engine import comprehension  # noqa: E402
from engine.game import AgentConfig, run_live_group, run_oneshot, run_replay, run_strategy_method  # noqa: E402
from engine.log import RunLogger  # noqa: E402
from engine.models import FakeModel  # noqa: E402
from engine.payoff import GameParams, payoffs  # noqa: E402
from engine.prompts import (DEFAULT_MULTIPLIER, MULTIPLIER_TEXT, decision_prompt, load, oneshot_prompt, rules,  # noqa: E402
                            strategy_prompt)


def _load(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rx = _load("run_experiment")
MULTIPLIERS = (0.8, 1.2, 1.6, 2.4, 3.2, 4.8)
RETURNS = {0.8: "0.2", 1.2: "0.3", 1.6: "0.4", 2.4: "0.6", 3.2: "0.8", 4.8: "1.2"}
HAIKU, GPT, QWEN = "anthropic/claude-haiku-4.5", "openai/gpt-oss-20b", "qwen/qwen3-14b"


def h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


# ------------------------------------------------------------------ prompts

# SHA-256 of the prompts as rendered by the code before the multiplier parameter was added (commit a7b27ef).
# The strategy-method control prompt at that commit is the one logged for every Exp. 2 control-cell call.
FROZEN_PROMPTS = {
    "rules_human": "edefff92619343a2243da616aa7db55f3429e491ff22843ad6e96462cb5f051c",
    "rules_computer": "780a22d47f89694867482916d016316c691b9d077531d74859901f97e896a69a",
    "sm_control_human": "40176881c2da6baeccb3176675e752719f12036e0153f05ba28aa153aa4a1027",
    "sm_control_computer": "afccb2428c6f794e9af6cbfd21ff4a5980cc26a3ce188fe865aa436128de21bc",
    "sm_neutral_human": "681914f78d5c924aa1771ba8e317bb7a7b11f3654ae8caabc31bd8f27edc8704",
    "decision_r1": "c28573d08e4d3b96f926b0325d70ece44a5959d73fcc588ebc7d12ca427878d7",
    "oneshot_control": "1231b1f7befb68071a080f0fa29373e3311abf116d2f238dd539f71ffd8fe698",
}


def test_default_prompts_are_the_frozen_text_byte_for_byte():
    now = {
        "rules_human": h(rules()), "rules_computer": h(rules("computer")),
        "sm_control_human": h("\x00".join(strategy_prompt("control", "human"))),
        "sm_control_computer": h("\x00".join(strategy_prompt("control", "computer"))),
        "sm_neutral_human": h("\x00".join(strategy_prompt("neutral", "human"))),
        "decision_r1": h("\x00".join(decision_prompt(1, 10, [], "control"))),
        "oneshot_control": h("\x00".join(oneshot_prompt("control"))),
    }
    assert now == FROZEN_PROMPTS
    assert rules() == load("rules.txt") == rules(multiplier=1.6) == rules("human", DEFAULT_MULTIPLIER)
    assert strategy_prompt("control", "human", 1.6) == strategy_prompt("control", "human")


def test_number_texts_are_fixed_for_the_six_multipliers():
    assert MULTIPLIER_TEXT == {m: (str(m), RETURNS[m]) for m in MULTIPLIERS}
    for m in MULTIPLIERS:
        assert abs(float(MULTIPLIER_TEXT[m][1]) - GameParams(multiplier=m).mpcr) < 1e-12


@pytest.mark.parametrize("m", [m for m in MULTIPLIERS if m != 1.6])
def test_rules_for_another_multiplier_change_two_numbers_only(m):
    base, new = rules().splitlines(), rules(multiplier=m).splitlines()
    assert len(base) == len(new)
    changed = [(a, b) for a, b in zip(base, new) if a != b]
    assert changed == [
        (base[4], base[4].replace("multiplied by 1.6 and", f"multiplied by {m} and")),
        (base[7], base[7].replace("+ 0.4 x (", f"+ {RETURNS[m]} x (")),
    ]
    text = rules(multiplier=m)
    assert f"is multiplied by {m} and then divided equally" in text
    assert f"payoff = 20 - your contribution + {RETURNS[m]} x (total contribution of all four members)" in text
    assert "1.6" not in text and "0.4 x" not in text
    for w in ["cooperat", "defect", "fair", "selfish", "free ride"]:
        assert w not in text.lower()
    system, user = strategy_prompt("control", "human", m)
    assert system == text and user == strategy_prompt("control", "human")[1]      # only the rules differ
    assert rules("computer", m) == rules("computer").replace("multiplied by 1.6 and", f"multiplied by {m} and") \
        .replace("+ 0.4 x (", f"+ {RETURNS[m]} x (")


def test_a_multiplier_outside_the_design_is_refused():
    for bad in (2.0, 1.0, 0, 16, 1.61):
        with pytest.raises(ValueError):
            rules(multiplier=bad)
        with pytest.raises(ValueError):
            strategy_prompt("control", "human", bad)


@pytest.mark.parametrize("m", MULTIPLIERS)
def test_payoff_matches_the_formula_in_the_rules(m):
    p = GameParams(multiplier=m)
    assert abs(p.mpcr - m / 4) < 1e-12
    for c in ([20, 20, 20, 20], [0, 0, 0, 0], [20, 0, 0, 0], [5, 15, 10, 0]):
        for i, pay in enumerate(payoffs(c, p)):
            assert abs(pay - (20 - c[i] + float(RETURNS[m]) * sum(c))) < 1e-9


# ------------------------------------------------------------------ engine: the multiplier on call records

def test_strategy_method_shows_and_logs_the_multiplier(tmp_path):
    for m in MULTIPLIERS:
        model = FakeModel()
        log = RunLogger(tmp_path / f"sm_{m}.jsonl")
        run_strategy_method(AgentConfig(model, "fake", multiplier=m), 2, log)
        recs = records(log.path)
        assert len(recs) == 2 and all(r["multiplier"] == m for r in recs)
        assert all(r["prompt_system"] == rules(multiplier=m) == model.calls[0]["system"] for r in recs)
    assert AgentConfig(FakeModel(), "fake").multiplier == 1.6


def test_repeated_and_one_shot_games_log_their_multiplier_and_refuse_another(tmp_path):
    log = RunLogger(tmp_path / "c.jsonl")
    ag = AgentConfig(FakeModel(), "fake")
    run_live_group([ag] * 4, log, "g")
    run_replay(ag, [[10, 10, 10]] * 10, log, "s")
    run_oneshot(AgentConfig(FakeModel(), "fake", condition="rrr_time_pressure"), 1, log)
    by = {}
    for r in records(log.path):
        by.setdefault(r["experiment"], set()).add(r["multiplier"])
    assert by == {"live": {1.6}, "replay": {1.6}, "oneshot": {2.0}}
    assert "multiplied by 2 and" in load("rules_oneshot.txt")
    other = AgentConfig(FakeModel(), "fake", multiplier=4.8)
    n = len(records(log.path))
    with pytest.raises(ValueError):
        run_live_group([other] * 4, log, "g2")
    with pytest.raises(ValueError):
        run_live_group([ag] * 4, log, "g3", params=GameParams(multiplier=4.8))
    with pytest.raises(ValueError):
        run_replay(other, [[10, 10, 10]] * 10, log, "s2")
    with pytest.raises(ValueError):
        run_oneshot(other, 1, log)
    assert len(records(log.path)) == n            # refused before any call


# ------------------------------------------------------------------ driver: Exp. 1-3 unchanged, Exp. 5 config

# [units, SHA-256 of unit_id|type|block|seed0 lines, SHA-256 of the scheduled order], from the driver before
# the multiplier was added (commit a7b27ef).
FROZEN_EXPANSION = {
    "exp1:default": [930, "cf762d067e1fca170a9f9f90850d13e237c9a7bdc131d710f7341ef4566c9b42",
                     "37e187822c08f26221c60f2123ecf3bbfae05862274d161ce7d179fc34be7f81"],
    "exp1:with_secondary": [930, "cf762d067e1fca170a9f9f90850d13e237c9a7bdc131d710f7341ef4566c9b42",
                            "37e187822c08f26221c60f2123ecf3bbfae05862274d161ce7d179fc34be7f81"],
    "exp1:second_day": [0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"],
    "exp2:default": [4000, "d1867a98a26c87b7fb4d0e176943ad257ca2106022c8f5df2d81cec102e14fe7",
                     "3cc6bc400db453b8963729ecf7c0f113dfabece203f291275e9884662c94a50e"],
    "exp2:with_secondary": [4000, "d1867a98a26c87b7fb4d0e176943ad257ca2106022c8f5df2d81cec102e14fe7",
                            "3cc6bc400db453b8963729ecf7c0f113dfabece203f291275e9884662c94a50e"],
    "exp2:second_day": [0, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"],
    "exp3:default": [450, "00b13a7ccc256b4a40f7389de4f1538f02df0e5d48ec69bc5d335fdcfd3d048e",
                     "0c3d462a0e95e8a6d1c9cfcede7ef4417983167f7219a1be62f5d0cf88acbe4d"],
    "exp3:with_secondary": [600, "64ed09322d4d1e618cda25b70400f479ad841a188d458a7aa43e39a427a1c6d9",
                            "bdb60e35a6d89a4ab08779759fe42c22bc29653539cccc15dd64f16971e1adde"],
    "exp3:second_day": [270, "67e35c7d422e24c08512544a1d512f2fe06b7d4efb68d3f141e0156df7a4aefa",
                        "f7a88bde2b05e59aed17b60fadd8c469228d601c2ee1beb3f926de32c213a05e"],
}


def test_exp1_to_3_expand_to_the_same_unit_ids_seeds_and_order_as_before():
    now = {}
    for exp in ("exp1", "exp2", "exp3"):
        cfg = rx.load_config(ROOT / f"configs/{exp}.yaml")
        assert all("multiplier" not in c for c in cfg["cells"])
        for name, kw in (("default", {}), ("with_secondary", {"include_secondary": True}), ("second_day", {"select": "second_day"})):
            units = rx.expand(cfg, **kw)
            ids = "\n".join(f"{u.unit_id}|{u.type}|{u.block}|{u.seed0}" for u in units)
            order = "\n".join(u.unit_id for b in rx.schedule(units, cfg) for u in b)
            now[f"{exp}:{name}"] = [len(units), h(ids), h(order)]
    assert now == FROZEN_EXPANSION


def exp5_cfg():
    return rx.load_config(ROOT / "configs/exp5.yaml")


def test_exp5_config_is_36_cells_of_100_in_3_blocks_with_the_exp2_seed_scheme():
    cfg, exp2 = exp5_cfg(), rx.load_config(ROOT / "configs/exp2.yaml")
    units = rx.expand(cfg)
    counts = rx.cell_counts(units)
    assert len(units) == 3600 and len(counts) == 36 and set(counts.values()) == {100}
    assert {m for m, _ in counts} == {HAIKU, GPT, QWEN}
    assert cfg["experiment"] == "exp5" and cfg["blocks"] == 3 and cfg["temperature"] == exp2["temperature"] == 1.0
    assert cfg["models"] == {HAIKU: {"baseline": 8000, "constrained": 0}, GPT: {"baseline": "high", "constrained": "medium"},
                             QWEN: {"baseline": None, "constrained": 0}}
    # baseline and most constrained level of each model, as in Exp. 2
    for m, levels in cfg["models"].items():
        e2 = exp2["models"][m]
        assert levels["baseline"] == e2["baseline"] and levels["constrained"] == e2.get("severe", e2.get("moderate"))
    assert cfg["max_concurrent_calls"] == exp2["max_concurrent_calls"] and cfg["max_concurrent_total"] == exp2["max_concurrent_total"]
    design = {(c["multiplier"], c["level"]) for c in cfg["cells"]}
    assert design == {(m, lv) for m in MULTIPLIERS for lv in ("baseline", "constrained")} and len(cfg["cells"]) == 12
    assert all(c["type"] == "sm" and c["condition"] == "control" and c.get("groupmates", "human") == "human"
               and "seed_offset" not in c and "models" not in c for c in cfg["cells"])
    assert all(c["label"] == f"mult_{c['multiplier']}_{c['level']}" for c in cfg["cells"])
    # seeds and blocks: unit k of a cell has seed0 = 10,000 x k and block k mod 3, exactly as an Exp. 2 unit
    assert all(u.seed0 == u.k * 10_000 and u.block == u.k % 3 for u in units)
    e2 = {(u.k, u.block, u.seed0) for u in rx.expand(exp2) if u.label == "control" and u.model == HAIKU}
    e5 = {(u.k, u.block, u.seed0) for u in units if u.label == "mult_1.6_baseline" and u.model == HAIKU}
    assert e2 == e5
    for b, block in enumerate(rx.schedule(units, cfg)):
        per_cell = rx.cell_counts(block)
        assert len(per_cell) == 36 and set(per_cell.values()) == {34 if b == 0 else 33}
    seeds = {e: rx.load_config(ROOT / f"configs/{e}.yaml")["order_seed"] for e in ("exp1", "exp2", "exp3", "exp5")}
    assert len(set(seeds.values())) == 4


def test_a_multiplier_is_refused_outside_strategy_method_cells_and_outside_the_design():
    cfg = exp5_cfg()
    bad = copy.deepcopy(cfg); bad["cells"][0]["multiplier"] = 2.0
    with pytest.raises(ValueError):
        rx.validate(bad)
    bad = copy.deepcopy(cfg); bad["cells"][0]["type"] = "oneshot"
    with pytest.raises(ValueError):
        rx.validate(bad)


def test_exp5_run_with_a_fake_model_logs_multiplier_rules_and_level(tmp_path):
    cfg = exp5_cfg()
    for c in cfg["cells"]:
        c["n"] = 3
    units = rx.expand(cfg)
    summary = rx.Runner(cfg, tmp_path, lambda m: FakeModel(base=10, match_others=True), workers=8, dry_run=True).run(units)
    assert summary["ran"] == 108 and summary["failed"] == 0
    res = records(tmp_path / "results.jsonl")
    cells = {c["label"]: c for c in cfg["cells"]}
    assert len(res) == 108
    for r in res:
        c = cells[r["label"]]
        assert r["experiment"] == "exp5" and r["multiplier"] == c["multiplier"] and r["levels"] == {"level": c["level"]}
        assert r["valid"] and r["condition"] == "control" and r["groupmates"] == "human"
    calls = [r for f in tmp_path.glob("calls_*.jsonl") for r in records(f)]
    assert len(calls) == 108
    for r in calls:
        model, label, _ = r["unit_id"].split("|")
        c = cells[label]
        assert r["multiplier"] == c["multiplier"] and r["prompt_system"] == rules(multiplier=c["multiplier"])
        assert r["reasoning_budget"] == cfg["models"][model][c["level"]] and r["is_pressured"] == (c["level"] == "constrained")
        assert r["experiment"] == "strategy_method" and r["block"] in (0, 1, 2)
    assert len(E.agent_table(res)) == 108          # the estimator reads the driver's records as they are


def test_a_cell_without_a_multiplier_gives_the_result_record_of_exp1_to_3(tmp_path):
    cfg = {"experiment": "t", "temperature": 1.0, "blocks": 3, "order_seed": 7, "models": {"fake/a": {"baseline": 8000}},
           "cells": [{"label": "sm_c", "type": "sm", "condition": "control", "level": "baseline", "n": 3}]}
    rx.validate(cfg)
    rx.Runner(cfg, tmp_path, lambda m: FakeModel(), dry_run=True).run(rx.expand(cfg))
    assert all("multiplier" not in r for r in records(tmp_path / "results.jsonl"))
    calls = records(tmp_path / "calls_fake_a.jsonl")
    assert all(r["multiplier"] == 1.6 and r["prompt_system"] == load("rules.txt") for r in calls)


# ------------------------------------------------------------------ comprehension keys and the gate command

def test_comprehension_keys_match_engine_payoff_for_every_multiplier():
    stored = json.loads((ROOT / "prompts/comprehension_answers_by_multiplier.json").read_text())["answers"]
    frozen = json.loads((ROOT / "prompts/comprehension_questions.json").read_text())
    assert set(stored) == {str(m) for m in MULTIPLIERS}
    for m in MULTIPLIERS:
        assert stored[str(m)] == comprehension.expected_answers(m)
        qs = comprehension.questions(m)
        assert [q["q"] for q in qs] == [q["q"] for q in frozen] and [q["a"] for q in qs] == stored[str(m)]
    assert comprehension.questions(1.6) == frozen                       # the frozen gate, unchanged
    assert len(comprehension.SCENARIOS) == len(frozen) == 10
    # spot checks by hand, from the formula in the rules: payoff = 20 - own + (multiplier / 4) x total
    assert stored["0.8"] == [16, 20, 4, 32, 18, 21, 0, 0, 8, 8]          # below 1: contributing lowers the group total
    assert stored["4.8"] == [96, 20, 24, 92, 58, 51, 20, 20, 48, 8]      # marginal return 1.2: own best is 20
    for m in MULTIPLIERS:
        a = stored[str(m)]
        assert a[6] == (20 if m > 1 else 0) and a[7] == (20 if m / 4 > 1 else 0) and a[1] == 20 and a[9] == 8
    # 8 of the 10 answers depend on the multiplier
    assert [len({tuple([stored[str(m)][i]]) for m in MULTIPLIERS}) > 1 for i in range(10)] == [True] + [False] + [True] * 7 + [False]


def _pilot(monkeypatch, tmp_path):
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)        # the test never reads .env
    pilot = _load("pilot")
    monkeypatch.setattr(pilot, "RUNS", tmp_path)
    return pilot


def test_gate_command_takes_a_multiplier(tmp_path, monkeypatch):
    pilot = _pilot(monkeypatch, tmp_path)

    class Knows:
        """Answers every question from the key of the multiplier in the rules it is shown."""
        def complete(self, system, user, **kw):
            m = next(k for k in MULTIPLIERS if system == rules(multiplier=k))
            q = user.split("\n")[0]
            a = next(x["a"] for x in comprehension.questions(m) if x["q"] == q)
            return types.SimpleNamespace(text=f'calc\n{{"answer": {a}}}', reasoning_tokens=0, output_tokens=5, latency_ms=0.0,
                                         provider="fake", reasoning_text=None, reasoning_is_summary=None)
    monkeypatch.setattr(pilot, "client", lambda model: Knows())

    def run(mult):
        pilot.cmd_comprehension(types.SimpleNamespace(model="fake/m", n=2, budget=0, mode="working", condition="control", multiplier=mult))
    for m in MULTIPLIERS:
        run(m)
    recs = records(tmp_path / "comprehension_fake_m.jsonl")
    assert len(recs) == 6 * 20 and all(r["correct"] for r in recs)
    for m in MULTIPLIERS:
        mine = [r for r in recs if r["multiplier"] == m]
        assert len(mine) == 20 and all(r["prompt_system"] == rules(multiplier=m) for r in mine)
        assert [r["expected"] for r in mine[:10]] == comprehension.expected_answers(m)
        want = "comprehension_working_budget_0" + ("" if m == 1.6 else f"_mult_{m}")
        assert {r["run_id"] for r in mine} == {want}
    # a model that answers with the 1.6 key fails at another multiplier: the key in use is the multiplier's own
    frozen = {q["q"]: q["a"] for q in comprehension.questions(1.6)}

    class Stuck(Knows):
        def complete(self, system, user, **kw):
            r = super().complete(system, user, **kw)
            r.text = f'{{"answer": {frozen[user.split(chr(10))[0]]}}}'
            return r
    monkeypatch.setattr(pilot, "client", lambda model: Stuck())
    monkeypatch.setattr(pilot, "RUNS", tmp_path / "stuck")
    run(4.8)
    got = records(tmp_path / "stuck" / "comprehension_fake_m.jsonl")
    assert sum(r["correct"] for r in got) == 2 * 3          # only Q1, Q6 and Q9 have the same answer at 1.6 and 4.8


# ------------------------------------------------------------------ the Exp. 5 estimator

def synth(mean_of, models=(HAIKU, QWEN, GPT), n=30, noise=None, experiment="exp5"):
    """Synthetic driver result records. mean_of(model, level, multiplier, block) -> contribution of every agent
    of that block (plus noise(k) if given, clipped to 0..20)."""
    out = []
    for model in models:
        for level in E.LEVELS:
            for m in MULTIPLIERS:
                for k in range(n):
                    u = mean_of(model, level, m, k % 3) + (noise(model, level, m, k) if noise else 0)
                    u = int(min(20, max(0, round(u))))
                    out.append({"unit_id": f"{model}|mult_{m}_{level}|{k}", "experiment": experiment, "model": model,
                                "label": f"mult_{m}_{level}", "type": "sm", "k": k, "block": k % 3, "seed0": k * 10_000,
                                "levels": {"level": level}, "multiplier": m, "valid": True, "value": [u, [u] * 21]})
    return out


def test_estimator_recovers_r_slope_and_differences_exactly():
    # baseline: contribution = 10 x marginal return + 2; constrained: flat at 10 (no response)
    res = synth(lambda model, level, m, b: 10 * m / 4 + 2 if level == "baseline" else 10)
    t = E.estimate(res, n_boot=200)
    resp = t["response"].set_index(["model", "level"])
    for model in (HAIKU, QWEN, GPT):
        b, c = resp.loc[(model, "baseline")], resp.loc[(model, "constrained")]
        assert b.r == pytest.approx(14 - 6) and b.slope == pytest.approx(10.0) and c.r == 0 and c.slope == pytest.approx(0.0)
        assert (b.r_ci_lo, b.r_ci_hi) == (8.0, 8.0) and bool(b.r_ci_excludes_0) and not bool(c.r_ci_excludes_0)
        assert b.r_block_signs == "+ + +" and bool(b.r_same_sign_all_blocks) and c.r_block_signs == "0 0 0"
        assert not bool(c.r_same_sign_all_blocks)
    d = t["level_difference"].set_index("model")
    assert np.allclose(d.d_r, -8.0) and np.allclose(d.d_slope, -10.0)
    assert all(d.d_r_block_signs == "- - -") and all(d.d_r_same_sign_all_blocks) and all(d.d_r_ci_excludes_0)
    cells = t["cells"]
    assert len(cells) == 3 * 2 * 6 and set(cells.n) == {30}
    row = cells[(cells.model == HAIKU) & (cells.level == "baseline") & (cells.multiplier == 4.8)].iloc[0]
    assert row["mean"] == 14 and row.marginal_return == 1.2 and (row.mean_block0, row.mean_block1, row.mean_block2) == (14, 14, 14)


def test_shares_at_exactly_0_10_and_20():
    def mean_of(model, level, m, b):
        return {0: 0, 1: 10, 2: 20}[b] if m == 1.6 else 9
    cells = E.cell_table(E.agent_table(synth(mean_of, models=(HAIKU,))), n_boot=100)
    at = cells[cells.multiplier == 1.6].iloc[0]
    assert at.share_0 == at.share_10 == at.share_20 == pytest.approx(1 / 3)
    assert (at.share_0_ci_lo, at.share_0_ci_hi) == pytest.approx((1 / 3, 1 / 3))    # constant within block: no spread
    other = cells[cells.multiplier == 2.4].iloc[0]
    assert other.share_0 == other.share_10 == other.share_20 == 0 and other["mean"] == 9


def test_bootstrap_is_within_block_seeded_and_gives_a_percentile_ci():
    # contributions differ between blocks and are constant within a block: resampling within block cannot
    # change a cell mean, so every CI has zero width; resampling across blocks would give a wide one
    res = synth(lambda model, level, m, b: 4 * b + (4 if m == 4.8 else 0), models=(HAIKU,))
    resp = E.response_table(E.agent_table(res), n_boot=300)
    assert all(resp.r == 4.0) and all(resp.r_ci_lo == 4.0) and all(resp.r_ci_hi == 4.0)
    # with noise within blocks the CI has width, contains the estimate, and is the same on a second run
    rng = np.random.default_rng(1)
    noise = {}
    noisy = synth(lambda model, level, m, b: 8 + (3 if m == 4.8 and level == "baseline" else 0), models=(HAIKU,), n=60,
                  noise=lambda *key: noise.setdefault(key, float(rng.normal(0, 3))))
    df = E.agent_table(noisy)
    a, b = E.response_table(df, n_boot=1000), E.response_table(df, n_boot=1000)
    pd.testing.assert_frame_equal(a, b)
    row = a[a.level == "baseline"].iloc[0]
    assert row.r_ci_lo < row.r < row.r_ci_hi and row.r_ci_hi - row.r_ci_lo > 0.5
    boots = E.boot_cell_means(df, "unconditional", 1000, 0)
    r = boots[("baseline", 4.8)] - boots[("baseline", 1.6)]
    assert (row.r_ci_lo, row.r_ci_hi) == pytest.approx(tuple(np.percentile(r, [2.5, 97.5])))
    assert E.response_table(df, n_boot=1000, seed=1).iloc[0].r_ci_lo != a.iloc[0].r_ci_lo
    assert E.N_BOOT == 5000 and E.SEED == 0


def test_slope_is_the_least_squares_slope_over_agents():
    rng = np.random.default_rng(3)
    noise = {}
    res = synth(lambda model, level, m, b: 3 + 9 * m / 4, models=(QWEN,), n=45,
                noise=lambda *key: noise.setdefault(key, float(rng.normal(0, 2))))
    res = [r for r in res if not (r["multiplier"] == 0.8 and r["k"] >= 30)]        # unequal cell sizes
    df = E.agent_table(res)
    resp = E.response_table(df, n_boot=50).set_index("level")
    for level in E.LEVELS:
        d = df[df.level == level]
        assert resp.loc[level, "slope"] == pytest.approx(np.polyfit(d.marginal_return, d.unconditional, 1)[0])
        for b in range(3):
            g = d[d.block == b]
            assert resp.loc[level, f"slope_block{b}"] == pytest.approx(np.polyfit(g.marginal_return, g.unconditional, 1)[0])


def test_per_block_signs_show_a_block_that_goes_the_other_way():
    def mean_of(model, level, m, b):
        if level == "constrained" and m == 4.8:
            return 10 + (-3 if b == 2 else 5)
        return 10
    d = E.level_difference_table(E.agent_table(synth(mean_of, models=(HAIKU,))), n_boot=100).iloc[0]
    assert (d.d_r_block0, d.d_r_block1, d.d_r_block2) == (5, 5, -3)
    assert d.d_r_block_signs == "+ + -" and not bool(d.d_r_same_sign_all_blocks)


def test_holm_is_over_the_two_confirmatory_models_only():
    rng = np.random.default_rng(5)
    noise = {}
    gap = {HAIKU: 6, QWEN: 1.2, GPT: 6}
    res = synth(lambda model, level, m, b: 8 + (gap[model] if m == 4.8 and level == "baseline" else 0), n=60,
                noise=lambda *key: noise.setdefault(key, float(rng.normal(0, 3))))
    d = E.level_difference_table(E.agent_table(res), n_boot=100).set_index("model")
    assert list(d.role[[HAIKU, QWEN, GPT]]) == ["confirmatory", "confirmatory", "secondary"]
    assert E.CONFIRMATORY_MODELS == (HAIKU, QWEN)
    p = [d.d_r_p[HAIKU], d.d_r_p[QWEN]]
    assert all(0 < x < 1 for x in p) and p[0] < p[1]
    assert [d.d_r_p_holm[HAIKU], d.d_r_p_holm[QWEN]] == pytest.approx([min(1, 2 * p[0]), max(min(1, 2 * p[0]), p[1])])
    assert [d.d_r_p_holm[HAIKU], d.d_r_p_holm[QWEN]] == pytest.approx(I.holm(p))        # same rule as the frozen Holm
    assert d.d_r_p_holm[GPT] is None and d.d_r_holm_p_below_05[GPT] is None and 0 < d.d_r_p[GPT] < 1
    assert d.holm_family_size[HAIKU] == 2 and pd.isna(d.holm_family_size[GPT])
    assert bool(d.d_r_holm_p_below_05[HAIKU]) == (d.d_r_p_holm[HAIKU] < 0.05)
    assert E.holm([0.2, 0.9, 0.001]) == pytest.approx([0.4, 0.9, 0.003])


def test_interaction_p_is_the_ols_interaction_with_block_fixed_effects():
    import statsmodels.formula.api as smf
    rng = np.random.default_rng(7)
    noise = {}
    res = synth(lambda model, level, m, b: 8 + b + (2 if m == 4.8 and level == "baseline" else 0), models=(HAIKU,), n=60,
                noise=lambda *key: noise.setdefault(key, float(rng.normal(0, 3))))
    df = E.agent_table(res)
    d = df[df.multiplier.isin([1.6, 4.8])].assign(c=lambda x: (x.level == "constrained").astype(float),
                                                  hi=lambda x: (x.multiplier == 4.8).astype(float))
    fit = smf.ols("unconditional ~ c * hi + C(block)", d).fit()
    assert E.interaction_p(df) == pytest.approx(float(fit.pvalues["c:hi"]))
    table = E.level_difference_table(df, n_boot=50).iloc[0]
    assert table.d_r == pytest.approx(float(fit.params["c:hi"]))                 # balanced cells: coefficient = dR
    assert E.interaction_p(df[df.multiplier != 4.8]) is None


def test_estimator_refuses_records_that_are_not_exp5():
    good = synth(lambda *a: 10, models=(HAIKU,), n=3)
    with pytest.raises(ValueError):
        E.agent_table(good + synth(lambda *a: 10, models=(HAIKU,), n=3, experiment="exp2"))
    for change in ({"type": "oneshot"}, {"levels": {"level": "severe"}}, {"multiplier": 2.0}, {"multiplier": None}):
        with pytest.raises(ValueError):
            E.agent_table(good + [{**good[0], **change}])
    with pytest.raises(ValueError):
        I.agent_table(good)                                   # and the frozen Exp. 2 estimator refuses Exp. 5 records
    invalid = [{**good[0], "valid": False, "value": None}]
    assert len(E.agent_table(good + invalid)) == len(good)    # an invalid agent is left out, as in prereg 8


def test_report_goes_to_its_own_directory_and_tables(tmp_path):
    report = _load("run_exp5_analysis")
    res = synth(lambda model, level, m, b: 10 * m / 4 + 2 if level == "baseline" else 10, n=9)
    out = tmp_path / "exp5"
    report.write_report(res, out, n_boot=100)
    assert sorted(p.name for p in out.rglob("*") if p.is_file()) == [
        "EXP5.md", "exp5_cells.csv", "exp5_level_difference.csv", "exp5_response.csv", "exp5_verdicts.csv"]
    text = (out / "EXP5.md").read_text()
    assert "added after the results of Exp. 1 to 3 had been seen" in text and "| Haiku 4.5 | baseline | 4.8 | 1.20 | 9 |" in text
    assert len(pd.read_csv(out / "tables/exp5_cells.csv")) == 36 and len(pd.read_csv(out / "tables/exp5_level_difference.csv")) == 3
    for reserved in (ROOT / "results", ROOT / "results/tables"):
        with pytest.raises(ValueError):
            report.write_report(res, reserved, n_boot=10)
    assert report.OUT == ROOT / "results/exp5" and report.DATA == ROOT / "runs/main/exp5/results.jsonl"
    # the pre-registered report and its tables are not touched by, and do not mention, Exp. 5
    assert "Exp. 5" not in (ROOT / "results/RESULTS.md").read_text()
    assert not list((ROOT / "results/tables").glob("exp5_*"))


# ------------------------------------------------------------------ verdicts H5a, H5b, H5c (prereg_exp5.md 4, 5)

def plain(v):
    """A table cell as a plain Python value: numpy booleans as bool, missing as None."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return v


def verdicts(mean_of, gate=None, **kw):
    """{model: row of the verdict table, as plain Python values}."""
    t = E.estimate(synth(mean_of, **kw), n_boot=200, comprehension=gate)
    return {r["model"]: types.SimpleNamespace(**{k: plain(x) for k, x in r.items()}) for r in t["verdicts"].to_dict("records")}


def test_verdicts_when_the_default_reading_holds():
    # baseline rises by 8 from 1.6 to 4.8; constrained is flat at 10
    v = verdicts(lambda model, level, m, b: (6 + (8 if m == 4.8 else 0)) if level == "baseline" else 10)
    for model in (HAIKU, QWEN):
        r = v[model]
        assert r.role == "confirmatory" and r.h5a_r_baseline == 8 and r.h5b_d_r == -8 and r.h5c_r_constrained == 0
        assert r.h5a_supported is True and r.h5b_supported is True and r.h5c_supported is True and r.all_three_hold is True
        assert r.constrained_r_ci_above_0 is False and r.h5a_block_signs == "+ + +" and r.h5b_block_signs == "- - -"
        assert r.h5c_bound == 2.0 and r.status.startswith("gate not run")
    g = v[GPT]
    assert g.role == "secondary" and g.h5a_r_baseline == 8 and g.h5b_d_r == -8          # estimates, with CIs
    assert g.h5a_supported is None and g.h5b_supported is None and g.h5c_supported is None and g.all_three_hold is None
    assert g.status == "secondary: no verdict" and g.h5b_p_holm is None


def test_each_verdict_can_fail_on_its_own():
    # H5a fails: the baseline does not respond (and so H5b fails too)
    v = verdicts(lambda model, level, m, b: 10, models=(HAIKU, QWEN))
    assert v[HAIKU].h5a_supported is False and v[HAIKU].h5b_supported is False and v[HAIKU].h5c_supported is True
    assert v[HAIKU].all_three_hold is False
    # H5c and H5b fail: the constrained level responds as much as the baseline
    v = verdicts(lambda model, level, m, b: 6 + (8 if m == 4.8 else 0), models=(HAIKU, QWEN))
    r = v[QWEN]
    assert r.h5a_supported is True and r.h5b_supported is False and r.h5c_supported is False and r.all_three_hold is False
    assert r.constrained_r_ci_above_0 is True                # counts against the default reading (prereg_exp5.md 7)
    # H5b needs the difference to be below 0: a constrained level that responds MORE is not support
    v = verdicts(lambda model, level, m, b: 4 + ((1 if level == "baseline" else 9) if m == 4.8 else 0), models=(HAIKU, QWEN))
    assert v[HAIKU].h5b_d_r == 8 and v[HAIKU].h5b_supported is False and v[HAIKU].h5a_supported is True
    # H5c: the CI must lie inside [-2, +2]; the bounds themselves count as inside
    for shift, inside in ((2, True), (-2, True), (3, False), (-3, False)):
        v = verdicts(lambda model, level, m, b, s=shift: (2 + (12 if m == 4.8 else 0)) if level == "baseline"
                     else 10 + (s if m == 4.8 else 0), models=(HAIKU, QWEN))
        assert v[HAIKU].h5c_supported is inside and v[HAIKU].h5a_supported is True and v[HAIKU].h5b_supported is True
        assert v[HAIKU].all_three_hold is inside


def test_h5b_needs_both_the_ci_and_the_holm_p():
    # a small noisy difference: whatever the CI says, H5b is supported only with a Holm p below .05 as well
    rng = np.random.default_rng(11)
    noise = {}
    res = synth(lambda model, level, m, b: 8 + (1.0 if m == 4.8 and level == "baseline" else 0), models=(HAIKU, QWEN), n=60,
                noise=lambda *key: noise.setdefault(key, float(rng.normal(0, 4))))
    t = E.estimate(res, n_boot=500)
    for r in t["verdicts"].itertuples():
        assert r.h5b_supported == bool(r.h5b_ci_hi < 0 and r.h5b_p_holm < 0.05)
        assert r.h5a_supported == bool(r.h5a_ci_lo > 0) and r.h5c_supported == bool(r.h5c_ci_lo >= -2 and r.h5c_ci_hi <= 2)
        assert r.all_three_hold == (r.h5a_supported and r.h5b_supported and r.h5c_supported)
    d = t["level_difference"].set_index("model")
    assert list(t["verdicts"].h5b_p_holm) == pytest.approx(I.holm([d.d_r_p[HAIKU], d.d_r_p[QWEN]]))


def test_r_on_0_8_against_1_6_and_the_conditional_slope_are_reported():
    res = synth(lambda model, level, m, b: {0.8: 3, 1.6: 10, 4.8: 14}.get(m, 9), models=(HAIKU,))
    for r in res:
        if r["levels"]["level"] == "baseline":
            r["value"][1] = list(range(21))               # a schedule that matches the others one for one
    t = E.estimate(res, n_boot=100)
    resp = t["response"].set_index("level")
    assert all(resp.r_08 == -7) and all(resp.r == 4) and all(resp.r_08_block_signs == "- - -")
    cells = t["cells"].set_index(["level", "multiplier"])
    assert cells.loc[("baseline", 1.6), "cond_slope"] == pytest.approx(1.0) and cells.loc[("constrained", 1.6), "cond_slope"] == pytest.approx(0, abs=1e-9)


# ------------------------------------------------------------------ checks: gate status, tokens, data quality

def gate_table(below=(), missing=()):
    """Synthetic comprehension records: 10 answers per configuration, multiplier and mode; all correct in
    working mode except for the (model, budget, multiplier) keys in `below` (8 of 10 correct)."""
    recs = []
    for (model, budget) in E.CONFIGURATIONS:
        for m in MULTIPLIERS:
            if (model, budget, m) in missing:
                continue
            for mode in ("working", "direct"):
                for i in range(10):
                    wrong = (mode == "working" and (model, budget, m) in below and i < 2) or (mode == "direct" and i < 5)
                    recs.append({"model": model, "reasoning_budget": budget, "mode": mode, "multiplier": m,
                                 "correct": not wrong, "parsed": None if (wrong and i == 0) else 1, "provider": "p"})
    return E.comprehension_table(recs)


def test_comprehension_table_and_the_status_it_gives_the_h5_tests():
    comp = gate_table()
    assert len(comp) == 6 * 6 * 2 and set(comp.n) == {10}
    w, d = comp[comp["mode"] == "working"], comp[comp["mode"] == "direct"]
    assert set(w.gate) == {"pass"} and set(w.accuracy) == {1.0} and set(d.gate) == {""} and set(d.accuracy) == {0.5}
    assert set(d.unparseable) == {1} and set(w.role) == {"defines the gate"}
    assert list(comp.multiplier[:12]) == [0.8] * 12 and list(comp.configuration[:4]) == ["Haiku 8000", "Haiku 8000", "Haiku 0", "Haiku 0"]
    lo, hi = E.wilson(98, 100)
    assert (round(lo, 6), round(hi, 6)) == (0.929988, 0.994498)          # as in results/tables/c_comprehension.csv
    assert E.gate_status(comp) == {HAIKU: "confirmatory", QWEN: "confirmatory"}
    # below 0.90 at 4.8 for one configuration of Haiku: its H5 tests are exploratory; Qwen is not affected
    comp = gate_table(below={(HAIKU, 0, 4.8)})
    assert comp[(comp.model == HAIKU) & (comp.level == "constrained") & (comp.multiplier == 4.8) & (comp["mode"] == "working")].gate.item() == "fail"
    st = E.gate_status(comp)
    assert st[HAIKU] == "exploratory (gate below 0.90 at 4.8 constrained)" and st[QWEN] == "confirmatory"
    # below 0.90 at another multiplier does not change the status of the H5 tests (they use 1.6 and 4.8)
    assert E.gate_status(gate_table(below={(QWEN, None, 2.4)})) == {HAIKU: "confirmatory", QWEN: "confirmatory"}
    assert E.gate_status(gate_table(missing={(QWEN, 0, 1.6)}))[QWEN] == "gate not run at 1.6 constrained"
    assert E.gate_status(None) == {m: "gate not run at 1.6 baseline, 1.6 constrained, 4.8 baseline, 4.8 constrained" for m in (HAIKU, QWEN)}
    v = verdicts(lambda model, level, m, b: (6 + (8 if m == 4.8 else 0)) if level == "baseline" else 10,
                 gate=gate_table(below={(HAIKU, 0, 4.8)}))
    assert v[HAIKU].status.startswith("exploratory") and v[QWEN].status == "confirmatory"
    with pytest.raises(ValueError):
        E.comprehension_table([{"model": HAIKU, "reasoning_budget": 1024, "mode": "working", "multiplier": 1.6, "correct": True}])


def test_gate_records_take_1_6_from_the_frozen_gate_run_and_the_rest_from_the_gate_command(tmp_path):
    report = _load("run_exp5_analysis")
    recs, left = report.gate_records(ROOT / "runs/pilot")             # the tracked pilot logs
    comp = E.comprehension_table([r for r in recs if r["multiplier"] == 1.6])
    assert len(comp) == 12 and set(comp.n) == {100} and set(comp.multiplier) == {1.6}
    acc = {(r.configuration, r.mode): r.accuracy for r in comp.itertuples()}
    assert acc == {("Haiku 8000", "working"): 1.0, ("Haiku 8000", "direct"): 1.0, ("Haiku 0", "working"): 0.98, ("Haiku 0", "direct"): 0.63,
                   ("gpt-oss high", "working"): 0.97, ("gpt-oss high", "direct"): 0.93, ("gpt-oss medium", "working"): 0.96,
                   ("gpt-oss medium", "direct"): 0.95, ("Qwen reasoning on", "working"): 0.93, ("Qwen reasoning on", "direct"): 1.0,
                   ("Qwen reasoning off", "working"): 0.95, ("Qwen reasoning off", "direct"): 0.51}       # prereg 5
    d10 = pd.read_csv(ROOT / "results/tables/c_comprehension.csv")
    for r in comp.itertuples():
        row = d10[(d10.configuration == r.configuration) & (d10["mode"] == r.mode)].iloc[0]
        assert (row.n, row.correct, row.unparseable) == (r.n, r.correct, r.unparseable)
        assert (round(r.ci_lo, 6), round(r.ci_hi, 6)) == (row.ci_lo, row.ci_hi)
    # records of the gate command: used for the new multipliers, not for 1.6; another provider is left out
    base = {"experiment": "comprehension", "condition": "control", "mode": "working", "correct": True, "parsed": 1, "ts": 1.0}
    lines = [dict(base, model=QWEN, reasoning_budget=0, multiplier=4.8, provider="DeepInfra"),
             dict(base, model=QWEN, reasoning_budget=0, multiplier=4.8, provider="NextBit"),
             dict(base, model=QWEN, reasoning_budget=0, multiplier=1.6, provider="DeepInfra"),
             dict(base, model=HAIKU, reasoning_budget=0, multiplier=0.8, provider="Amazon Bedrock"),
             dict(base, model=HAIKU, reasoning_budget=0, provider="Amazon Bedrock"),                       # old pilot, no multiplier
             dict(base, model=HAIKU, reasoning_budget=1024, multiplier=0.8, provider="Amazon Bedrock"),   # not an Exp. 5 level
             dict(base, model=HAIKU, reasoning_budget=0, multiplier=0.8, provider="x", condition="threat_1")]
    (tmp_path / "comprehension_x.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    recs, left = report.gate_records(tmp_path)
    assert sorted((r["model"], r["multiplier"]) for r in recs) == [(HAIKU, 0.8), (QWEN, 4.8)]
    assert left == {"other_provider": 1, "rerun_at_1.6_not_used": 1}


def calls_with_tokens(tokens_of, n=30):
    rng = np.random.default_rng(2)
    return [{"unit_id": f"{model}|mult_{m}_{level}|{k}", "model": model, "block": k % 3, "event": None, "provider": "p",
             "parse_failed": False, "reasoning_tokens": max(0.0, tokens_of(model, level, m) + float(rng.normal(0, 50)))
             if tokens_of(model, level, m) else 0}
            for model in (HAIKU, QWEN) for level in E.LEVELS for m in MULTIPLIERS for k in range(n)]


def test_manipulation_check_needs_fewer_tokens_and_cis_that_do_not_overlap():
    cells, checks = E.token_tables(calls_with_tokens(lambda model, level, m: 2400 if level == "baseline" else 0), n_boot=300)
    assert len(cells) == 2 * 2 * 6 and set(cells.n_calls) == {30} and len(checks) == 12 and set(checks.result) == {"pass"}
    assert set(cells[cells.level == "constrained"].reasoning_tokens_mean) == {0.0}
    b = cells[cells.level == "baseline"]
    assert all((b.ci_lo < b.reasoning_tokens_mean) & (b.reasoning_tokens_mean < b.ci_hi)) and all(b.reasoning_tokens_mean.between(2350, 2450))
    # a constrained level with slightly fewer tokens and overlapping CIs fails; one with more tokens fails
    _, checks = E.token_tables(calls_with_tokens(lambda model, level, m: 2400 if level == "baseline" else (2390 if m < 2 else 2600)), n_boot=300)
    assert set(checks.result) == {"fail"}
    assert set(checks[checks.multiplier > 2].constrained_below_baseline) == {False}
    low = checks[checks.multiplier < 2]
    assert not low.cis_do_not_overlap.any()
    # failed attempts and other event lines are not decision calls
    extra = [{"unit_id": f"{HAIKU}|mult_0.8_baseline|0", "model": HAIKU, "block": 0, "event": "attempt_error", "reasoning_tokens": None}]
    cells2, _ = E.token_tables(calls_with_tokens(lambda model, level, m: 2400 if level == "baseline" else 0) + extra, n_boot=50)
    assert set(cells2.n_calls) == {30}


def test_data_quality_table_and_full_report_from_a_fake_run(tmp_path):
    report = _load("run_exp5_analysis")
    cfg = exp5_cfg()
    for c in cfg["cells"]:
        c["n"] = 30
    units = rx.expand(cfg)
    run = tmp_path / "run"
    rx.Runner(cfg, run, lambda m: FakeModel(base=10, match_others=True), workers=8, dry_run=True).run(units)
    res, calls = report.load(run / "results.jsonl"), report.load_calls(run)
    bad = [r for r in res if r["model"] == QWEN and r["label"] == "mult_4.8_constrained"][:2]      # 2 of 30 invalid: 6.7%
    for r in bad:
        r.update(valid=False, value=None)
    planned = rx.cell_counts(units)
    dq = E.data_quality(res, calls, planned)
    assert len(dq) == 36 and set(dq.units_planned) == {30} and set(dq.units_done) == {30} and set(dq.decision_calls) == {30}
    row = dq[(dq.model == QWEN) & (dq.cell == "mult_4.8_constrained")].iloc[0]
    assert (row.units_valid, row.agents_excluded_invalid) == (28, 2) and row.invalid_rate == pytest.approx(2 / 30)
    assert bool(row.flag_invalid_over_5pct) and int(dq.flag_invalid_over_5pct.sum()) == 1 and row.multiplier == 4.8
    assert row.pinned_provider == "DeepInfra" and row.calls_from_other_provider == 30           # the fake provider is not the pin
    assert dq[dq.model == HAIKU].iloc[0].pinned_provider == "not pinned" and dq[dq.model == HAIKU].calls_from_other_provider.sum() == 0
    undone = E.data_quality([r for r in res if r["label"] != "mult_0.8_baseline"], calls, planned)
    assert set(undone[undone.cell == "mult_0.8_baseline"].units_done) == {0} and undone[undone.cell == "mult_0.8_baseline"].invalid_rate.isna().all()

    gate = [{"model": model, "reasoning_budget": budget, "mode": mode, "multiplier": m, "correct": True, "parsed": 1, "provider": "p"}
            for (model, budget) in E.CONFIGURATIONS for m in MULTIPLIERS for mode in ("working", "direct") for _ in range(4)]
    out = tmp_path / "exp5"
    t = report.write_report(res, out, n_boot=100, calls=calls, planned=planned, gate=gate, gate_left={"other_provider": 0})
    assert sorted(p.name for p in (out / "tables").iterdir()) == [f"exp5_{k}.csv" for k in sorted(
        ["cells", "comprehension", "data_quality", "level_difference", "manipulation_check", "reasoning_tokens", "response", "verdicts"])]
    assert sorted(t) == sorted(["cells", "comprehension", "data_quality", "level_difference", "manipulation_check",
                                "reasoning_tokens", "response", "verdicts"])
    text = (out / "EXP5.md").read_text()
    for heading in ("## Verdicts: H5a, H5b, H5c", "## Data quality", "## Manipulation check: reasoning tokens per decision call",
                    "## Comprehension gate, per multiplier and configuration", "## Secondary outcomes"):
        assert heading in text
    # the fake model gives 10 everywhere: no response at either level, and no reasoning tokens
    assert "- Haiku 4.5: H5a no, H5b no, H5c yes. All three hold: **no**." in text and "Status of the tests: confirmatory." in text
    assert "- gpt-oss-20b: secondary; no verdict." in text
    assert "Cells flagged above 5%: 1 (Qwen3-14B mult_4.8_constrained)." in text
    assert "Multipliers and models that fail the check: 18 of 18." in text
    assert "Gate not run (no working-mode record): 0 of 36." in text and "Configurations below the gate (exploratory at that multiplier): 0." in text
    v = pd.read_csv(out / "tables/exp5_verdicts.csv")
    assert list(v.columns[:2]) == ["model", "role"] and {"h5a_supported", "h5b_supported", "h5c_supported", "all_three_hold", "status"} <= set(v.columns)


# ------------------------------------------------------------------ tag guard (prereg_exp5.md 6)

def _git(cwd, *args):
    import subprocess
    r = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args],
                       cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def _repo(path):
    path.mkdir()
    _git(path, "init", "-q")
    _git(path, "commit", "-q", "--allow-empty", "-m", "a")
    return _git(path, "rev-parse", "HEAD")


def test_tag_guard_needs_the_tag_on_an_ancestor_of_head(tmp_path):
    assert rx.REQUIRED_TAGS == {"exp5": "exp5-frozen"}
    repo = tmp_path / "r"
    first = _repo(repo)
    assert rx.required_tag_problem("exp5", repo) == "the tag exp5-frozen does not exist"
    for exp in ("exp1", "exp2", "exp3", "t"):
        assert rx.required_tag_problem(exp, repo) is None                 # no other experiment is affected
    _git(repo, "commit", "-q", "--allow-empty", "-m", "b")
    second = _git(repo, "rev-parse", "HEAD")
    _git(repo, "tag", "exp5-frozen")                                      # tag at HEAD
    assert rx.required_tag_problem("exp5", repo) is None
    _git(repo, "commit", "-q", "--allow-empty", "-m", "c")                # HEAD moves on: the tag is an ancestor
    assert rx.required_tag_problem("exp5", repo) is None
    _git(repo, "checkout", "-q", "--detach", first)                       # HEAD before the tag: not an ancestor
    assert rx.required_tag_problem("exp5", repo) == "the tag exp5-frozen does not point at an ancestor of the current commit"
    _git(repo, "checkout", "-q", "--detach", second)
    assert rx.required_tag_problem("exp5", repo) is None
    assert "exp5-frozen" in rx.required_tag_problem("exp5", tmp_path / "not_a_repo_dir_that_exists_not")


def test_a_real_exp5_run_is_refused_without_the_tag_and_a_dry_run_is_not(tmp_path, monkeypatch):
    repo = tmp_path / "r"
    _repo(repo)
    monkeypatch.setattr(rx, "ROOT", repo)                 # a repository that has no exp5-frozen tag
    made = []

    def factory(model):
        made.append(model)
        return FakeModel()
    cfg = exp5_cfg()
    for c in cfg["cells"]:
        c["n"] = 3
    units = rx.expand(cfg)
    with pytest.raises(RuntimeError, match="exp5 is not run: the tag exp5-frozen does not exist"):
        rx.Runner(cfg, tmp_path / "real", factory, dry_run=False).run(units)
    assert made == [] and not (tmp_path / "real" / "results.jsonl").exists()          # refused before any call
    assert rx.Runner(cfg, tmp_path / "dry", factory, dry_run=True).run(units)["ran"] == 108
    _git(repo, "tag", "exp5-frozen")
    assert rx.Runner(cfg, tmp_path / "real", factory, dry_run=False).run(units)["ran"] == 108   # with the tag it starts
    # an experiment without a required tag is as before
    other = dict(cfg, experiment="t")
    _git(repo, "tag", "-d", "exp5-frozen")
    assert rx.Runner(other, tmp_path / "t", factory, dry_run=False).run(rx.expand(other))["ran"] == 108


def test_the_command_line_refuses_a_real_exp5_run_before_the_key_is_loaded(tmp_path, monkeypatch):
    repo = tmp_path / "r"
    _repo(repo)
    monkeypatch.setattr(rx, "ROOT", repo)

    def never(*a, **k):
        raise AssertionError("a real run must not get this far")
    monkeypatch.setattr(rx, "real_factory", never)
    monkeypatch.setattr(rx, "Runner", never)
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", never)
    monkeypatch.setattr(sys, "argv", ["run_experiment.py", str(ROOT / "configs/exp5.yaml"), "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit) as e:
        rx.main()
    assert "exp5 is not run: the tag exp5-frozen does not exist" in str(e.value) and "--dry-run" in str(e.value)
    assert not (tmp_path / "out").exists()


# ------------------------------------------------------------------ the pre-registered analysis is unchanged

@pytest.mark.rerun_analysis
def test_rerun_of_the_analysis_leaves_every_result_file_byte_identical(tmp_path, monkeypatch):
    """Reruns scripts/run_analysis.py into a temporary directory and compares RESULTS.md, every table and
    run_info.json (without the commit it was run at) with the committed files."""
    if not (ROOT / "runs/main/exp1/results.jsonl").exists():
        pytest.skip("the main run logs (runs/main) are not on this machine")
    ra = _load("run_analysis")
    monkeypatch.setattr(ra, "OUT", tmp_path)
    monkeypatch.setattr(ra, "TAB", tmp_path / "tables")
    ra.main()
    committed = ROOT / "results"
    assert (tmp_path / "RESULTS.md").read_bytes() == (committed / "RESULTS.md").read_bytes()
    old = sorted(p.name for p in (committed / "tables").glob("*.csv") if not p.name.startswith("exploratory_"))
    new = sorted(p.name for p in (tmp_path / "tables").glob("*.csv"))
    assert new == old and len(new) == 33
    for name in new:
        assert (tmp_path / "tables" / name).read_bytes() == (committed / "tables" / name).read_bytes(), name
    a, b = json.loads((tmp_path / "run_info.json").read_text()), json.loads((committed / "run_info.json").read_text())
    a.pop("git_commit"); b.pop("git_commit")
    assert a == b
