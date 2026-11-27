"""deviations.md D8: replicate control cells and the second-day selection.

Synthetic records and FakeModel only; no file under runs/ is opened and no API call is made.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.groups import (REPLICATE_CONTROLS, SECONDARY_CELLS, exp3_cells, exp3_select, impulse_response_contrast,  # noqa: E402
                             replicate_stability, secondary_cells, spillover)
from engine.models import FakeModel  # noqa: E402

if "run_experiment" in sys.modules:
    rx = sys.modules["run_experiment"]
else:
    spec = importlib.util.spec_from_file_location("run_experiment", ROOT / "scripts/run_experiment.py")
    rx = importlib.util.module_from_spec(spec)
    sys.modules["run_experiment"] = rx
    spec.loader.exec_module(rx)

M = "anthropic/claude-haiku-4.5"
PRIMARY = ("A_replay_unpressured", "B_live_none", "C_replay_severe", "D_live_all_severe", "E_live_focal_severe",
           "shock_unpressured", "steady_unpressured", "shock_severe", "steady_severe")
P1, P2, P3 = 1000.0, 2000.0, 9000.0          # primary first pass, primary resumed pass, second day


def rounds(label, v):
    if "live" in label:
        return [{"round": r, "contributions": [v] * 4, "imputed": [False] * 4} for r in range(1, 11)]
    return [{"round": r, "focal": v, "others": [0, 0, 0], "imputed": False} for r in range(1, 11)]


def rec(label, k, v, ts, **flags):
    return {"unit_id": f"{M}|{label}|{k}", "experiment": "exp3", "model": M, "label": label, "k": k, "block": k % 3,
            "pass_started_ts": ts, "rounds": rounds(label, v), "any_imputed": False, **flags}


def primary_records(n=6):
    """Primary run: every unit contributes its unit index. Block 2 and one block 1 unit ran in the resumed pass."""
    return [rec(lab, k, k, P2 if k % 3 == 2 or (lab, k) == ("B_live_none", 1) else P1, secondary=False)
            for lab in PRIMARY for k in range(n)]


def second_day_records(n=3):
    """Second day: secondary units contribute 100 + k, replicate control units 200 + k."""
    out = [rec(lab, k, 100 + k, P3, secondary=True, replicate=False) for lab in SECONDARY_CELLS for k in range(n)]
    out += [rec(lab, k, 200 + k, P3, secondary=False, replicate=True, replicate_of=src)
            for lab, src in REPLICATE_CONTROLS.items() for k in range(n)]
    return out


def vals(cell):
    return [u[0]["contributions"][0] if "contributions" in u[0] else u[0]["focal"] for u in cell]


# ---------------------------------------------------------------- analysis: selection

def test_default_analysis_is_unchanged_by_the_second_day_records():
    prim, both = primary_records(), primary_records() + second_day_records()
    before, after = exp3_cells(prim), exp3_cells(both)
    assert sorted(before) == sorted(PRIMARY)
    for lab in PRIMARY:                                   # every primary cell: the same units, the same order
        assert after[lab] == before[lab] and vals(after[lab]) == list(range(6))
    assert exp3_cells(both, part="primary") == before
    assert exp3_select(both, part="primary") == exp3_select(prim)
    # the confirmatory estimators give the same numbers with and without the second-day records in the input
    assert spillover(after["E_live_focal_severe"], after["B_live_none"]) == \
        spillover(before["E_live_focal_severe"], before["B_live_none"])
    h4 = [("shock_severe", "steady_severe", "shock_unpressured", "steady_unpressured")]
    for labs in h4:
        assert impulse_response_contrast(*[after[x] for x in labs]) == impulse_response_contrast(*[before[x] for x in labs])


def test_replicate_units_are_never_pooled_into_a_primary_cell():
    both = primary_records() + second_day_records()
    for part in ("all", "primary", "second_day"):
        cells = exp3_cells(both, part=part)
        for lab in PRIMARY:                               # no value of 100 or more in any primary cell
            assert all(v < 100 for v in vals(cells.get(lab, [])))
        for lab in REPLICATE_CONTROLS:
            assert all(v >= 200 for v in vals(cells.get(lab, [])))
    second = exp3_cells(both, part="second_day")
    assert sorted(second) == sorted(SECONDARY_CELLS + tuple(REPLICATE_CONTROLS))
    assert all(len(u) == 3 for u in second.values())
    assert {r["label"] for r in exp3_select(both, part="primary")} == set(PRIMARY)
    with pytest.raises(ValueError, match="part must be"):
        exp3_select(both, part="replicate")


def test_a_replicate_record_under_a_primary_label_is_refused():
    both = primary_records() + second_day_records()
    # flagged replicate, but carrying the label of the primary cell
    bad = rec("B_live_none", 99, 250, P3, secondary=False, replicate=True, replicate_of="B_live_none")
    with pytest.raises(ValueError, match="replicate flag"):
        exp3_cells(both + [bad])
    with pytest.raises(ValueError, match="replicate flag"):
        exp3_cells(both + [bad], part="primary")
    # a _rep label without the flag, and a wrong replicate_of
    with pytest.raises(ValueError, match="replicate flag"):
        exp3_cells(both + [rec("B_live_none_rep", 99, 250, P3, secondary=False)])
    with pytest.raises(ValueError, match="replicate_of"):
        exp3_cells(both + [rec("B_live_none_rep", 99, 250, P3, replicate=True, replicate_of="A_replay_unpressured")])
    with pytest.raises(ValueError, match="secondary flag"):
        exp3_cells(both + [rec("D_live_all_severe", 99, 150, P3, secondary=True)])


def test_d7_options_apply_to_the_primary_run_only():
    prim, both = primary_records(), primary_records() + second_day_records()
    for opt in ({"drop_replayed": True}, {"drop_blocks": (1,)}, {"other_provider_calls": []}):
        with pytest.raises(ValueError, match="primary run only"):
            exp3_select(both, **opt)
        with pytest.raises(ValueError, match="primary run only"):
            exp3_select(both, part="second_day", **opt)
        # with part="primary" the result is the one obtained from the primary records alone: the second-day
        # pass is not taken for a replay of the primary run
        assert exp3_select(both, part="primary", **opt) == exp3_select(prim, **opt)
    kept = {r["unit_id"] for r in exp3_select(both, part="primary", drop_replayed=True)}
    assert len(kept) == len(prim) - 1 and f"{M}|B_live_none|1" not in kept


# ---------------------------------------------------------------- analysis: secondary contrasts and stability

def test_secondary_contrasts_use_concurrent_controls_and_primary_day_controls_as_sensitivity():
    both = primary_records() + second_day_records()
    conc, prim = secondary_cells(both), secondary_cells(both, controls="primary_day")
    assert set(conc) == set(prim) == {"A", "B", "C", "D", "E", "shock_p", "steady_p", "shock_u", "steady_u"}
    for role in ("C", "D", "E", "shock_p", "steady_p"):
        assert vals(conc[role]) == vals(prim[role]) == [100, 101, 102]
    for role in ("A", "B", "shock_u", "steady_u"):
        assert vals(conc[role]) == [200, 201, 202]            # replicate controls only
        assert vals(prim[role]) == list(range(6))             # primary-day controls only, all their units
    point, _ = spillover(conc["E"], conc["B"])
    assert point == pytest.approx(101 - 201)
    point, _ = spillover(prim["E"], prim["B"])
    assert point == pytest.approx(101 - 2.5)
    with pytest.raises(ValueError, match="controls must be"):
        secondary_cells(both, controls="pooled")
    with pytest.raises(ValueError, match="no result record"):
        secondary_cells(primary_records())


def test_stability_check_is_replicate_minus_primary_day():
    both = primary_records() + second_day_records()
    st = replicate_stability(both, n_boot=200)
    assert set(st) == set(REPLICATE_CONTROLS)
    for lab, src in REPLICATE_CONTROLS.items():
        assert st[lab]["replicates"] == src and st[lab]["n_replicate"] == 3
        assert st[lab]["ci"][0] <= st[lab]["diff"] <= st[lab]["ci"][1]
    # A: the same sequences only (primary units 0, 1, 2); the other cells: all 6 primary units
    assert st["A_replay_unpressured_rep"]["n_primary_day"] == 3
    assert st["A_replay_unpressured_rep"]["diff"] == pytest.approx(201 - 1)
    for lab in ("B_live_none_rep", "shock_unpressured_rep", "steady_unpressured_rep"):
        assert st[lab]["n_primary_day"] == 6 and st[lab]["diff"] == pytest.approx(201 - 2.5)
    with pytest.raises(ValueError, match="no result record"):
        replicate_stability(primary_records())


# ---------------------------------------------------------------- driver: config and selection

def exp3():
    return rx.load_config(ROOT / "configs/exp3.yaml")


def test_default_and_include_secondary_selections_are_unchanged():
    cfg = exp3()
    default = rx.expand(cfg)
    assert len(default) == 450 and {u.label for u in default} == set(PRIMARY)
    assert all(u.seed0 == u.k * 10_000 and u.block == u.k % 3 for u in default)
    with_sec = rx.expand(cfg, include_secondary=True)
    assert len(with_sec) == 600 and {u.label for u in with_sec} == set(PRIMARY) | set(SECONDARY_CELLS)
    assert not any(u.cell.get("replicate") for u in with_sec)
    # the order of the primary run is the one a config without the replicate cells gives
    old = {**cfg, "cells": [c for c in cfg["cells"] if not c.get("replicate")]}
    assert [[u.unit_id for u in b] for b in rx.schedule(default, cfg)] == \
        [[u.unit_id for u in b] for b in rx.schedule(rx.expand(old), old)]


def test_second_day_selection_has_no_primary_unit():
    cfg = exp3()
    units = rx.expand(cfg, select="second_day")
    counts = rx.cell_counts(units)
    assert counts == {(M, lab): 30 for lab in SECONDARY_CELLS + tuple(REPLICATE_CONTROLS)}
    assert len(units) == 270 and not {u.label for u in units} & set(PRIMARY)
    assert not {u.unit_id for u in units} & {u.unit_id for u in rx.expand(cfg, include_secondary=True) if not u.cell.get("secondary")}
    # 3 blocks, every block holds 10 units of every cell, interleaved
    for b in rx.schedule(units, cfg):
        assert rx.cell_counts(b) == {(M, lab): 10 for lab in SECONDARY_CELLS + tuple(REPLICATE_CONTROLS)}
        assert len({u.label for u in b[:30]}) > 3
    calls = {"live": 40, "replay": 10, "shock": 10, "steady": 10}
    assert sum(calls[u.type] for u in units) == 3300 + 2100
    with pytest.raises(ValueError, match="select must be"):
        rx.expand(cfg, select="replicates")


def test_replicate_cells_copy_the_design_and_use_new_seeds():
    cfg = exp3()
    by = {c["label"]: c for c in cfg["cells"]}
    assert {c["label"]: c["replicate_of"] for c in cfg["cells"] if c.get("replicate")} == REPLICATE_CONTROLS
    for lab, src in REPLICATE_CONTROLS.items():
        for key in ("type", "focal_level", "others_level"):
            assert by[lab].get(key) == by[src].get(key)
        assert by[lab]["n"] == 30 and not by[lab].get("secondary")
    # seeds: a unit's calls use seed0 .. seed0 + 100 * 10 + 3, plus 100,000 per rerun of the unit
    other = rx.expand(cfg, include_secondary=True)
    top = max(u.seed0 for u in other) + 50 * 100_000 + 1_003            # room for 50 reruns of a primary unit
    reps = [u for u in rx.expand(cfg, select="second_day") if u.cell.get("replicate")]
    assert min(u.seed0 for u in reps) > top
    spans = sorted((u.seed0, u.seed0 + 1_003) for u in reps)
    assert all(a[1] < b[0] for a, b in zip(spans, spans[1:]))           # replicate units do not share seeds either
    offsets = sorted(by[lab]["seed_offset"] for lab in REPLICATE_CONTROLS)
    assert all(b - a >= 10_000_000 for a, b in zip(offsets, offsets[1:]))   # nor do the four replicate cells
    # the moderate cells keep the pre-registered seeds
    assert all(u.seed0 == u.k * 10_000 for u in rx.expand(cfg, select="second_day") if u.cell.get("secondary"))


def test_validate_refuses_a_bad_replicate_cell():
    cfg = exp3()
    def with_cell(**change):
        cells = [dict(c) for c in cfg["cells"]]
        assert cells[-3]["label"] == "B_live_none_rep"
        cells[-3].update(change)
        return {**cfg, "cells": cells}
    rx.validate(with_cell())
    for change in ({"others_level": "moderate"}, {"replicate_of": "E_live_focal_moderate"}, {"replicate_of": "nope"},
                   {"seed_offset": 0}, {"label": "B_live_none"}, {"replicate": False}):
        with pytest.raises(ValueError):
            rx.validate(with_cell(**change))


def test_replay_replicate_plays_the_first_sequences_of_the_longer_draw():
    # dev split only: the first n sequences of a draw of 50 are the draw of n
    assert rx.replay_sequences("herrmann_N_dev", 5, dry_run=True) == rx.replay_sequences("herrmann_N_dev", 12, dry_run=True)[:5]


def test_second_day_run_writes_the_flags_and_leaves_the_primary_results_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(rx, "is_frozen", lambda: False)
    cfg = exp3()
    cfg = {**cfg, "cells": [{**c, "n": 3} for c in cfg["cells"]]}
    factory = lambda m: FakeModel(base=10, match_others=True)  # noqa: E731
    prim_dir, sec_dir = tmp_path / "exp3", tmp_path / "exp3_secondary"
    rx.Runner(cfg, prim_dir, factory, dry_run=True).run(rx.expand(cfg))
    before = (prim_dir / "results.jsonl").read_bytes()
    s = rx.Runner(cfg, sec_dir, factory, dry_run=True).run(rx.expand(cfg, select="second_day"))
    assert s["ran"] == 27 and s["failed"] == 0 and s["resumed_pass"] is False
    assert (prim_dir / "results.jsonl").read_bytes() == before
    res = [json.loads(x) for x in (sec_dir / "results.jsonl").read_text().splitlines()]
    assert all(r["experiment"] == "exp3" for r in res)
    for r in res:
        assert r["replicate"] == (r["label"] in REPLICATE_CONTROLS) and r["secondary"] == (r["label"] in SECONDARY_CELLS)
        assert r["replicate_of"] == REPLICATE_CONTROLS.get(r["label"])
    prim = [json.loads(x) for x in before.decode().splitlines()]
    assert all(r["replicate"] is False and r["replicate_of"] is None for r in prim)
    calls = [json.loads(x) for x in next(sec_dir.glob("calls_*.jsonl")).read_text().splitlines()]
    assert len(calls) == 3 * (3 * 10 + 2 * 40) + 3 * (3 * 10 + 40)
    for c in calls:                                        # the flag is on every call record of a replicate unit
        assert c.get("replicate", False) == (c["unit_id"].split("|")[1] in REPLICATE_CONTROLS)
    # A_rep and C_moderate play the same sequences, in the same unit order
    seq = {r["label"]: {} for r in res}
    for r in res:
        if r["type"] == "replay":
            seq[r["label"]][r["k"]] = r["sequence_id"]
    assert seq["A_replay_unpressured_rep"] == seq["C_replay_moderate"] and len(seq["C_replay_moderate"]) == 3
    # the records feed the analysis selection, each unit in its own cell
    cells = exp3_cells(prim + res)
    assert all(len(cells[lab]) == 3 for lab in PRIMARY + SECONDARY_CELLS + tuple(REPLICATE_CONTROLS))
