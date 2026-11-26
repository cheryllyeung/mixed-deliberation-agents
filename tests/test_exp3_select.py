"""deviations.md D7: selection of Exp. 3 units for the pre-registered analysis and sensitivity analyses (a)-(c).

Synthetic records only; no file under runs/ is opened.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.groups import (SENSITIVITY_EXP3, exp3_cells, exp3_select, replayed_out_of_block,  # noqa: E402
                             spillover, units_with_other_provider)

P1, P2 = 1000.0, 2000.0          # first pass, resumed pass (synthetic start times)
M = "anthropic/claude-haiku-4.5"
LIVE = ("B_live_none", "D_live_all_severe", "E_live_focal_severe")
REPLAY = ("A_replay_unpressured", "C_replay_severe", "shock_unpressured", "steady_unpressured")
N = 6                             # units per cell: k % 3 is the block, as in the driver


def uid(label, k):
    return f"{M}|{label}|{k}"


def records(replayed=((("A_replay_unpressured", 4)), ("B_live_none", 1))):
    """Synthetic Exp. 3 results laid out like the real run: blocks 0 and 1 in the first pass, except the
    replayed units; all of block 2 in the resumed pass. Every unit of the resumed pass has resumed = True.
    The stored rounds encode the unit index, so a test can see which units a cell list holds."""
    out = []
    for label in LIVE + REPLAY:
        for k in range(N):
            b = k % 3
            late = b == 2 or (label, k) in replayed
            rounds = ([{"round": r, "contributions": [k, k, k, k], "imputed": [False] * 4} for r in range(1, 11)]
                      if label in LIVE else
                      [{"round": r, "focal": k, "others": [0, 0, 0], "imputed": False} for r in range(1, 11)])
            out.append({"unit_id": uid(label, k), "experiment": "exp3", "model": M, "label": label, "k": k,
                        "block": b, "type": "live" if label in LIVE else "replay", "resumed": late,
                        "pass_started_ts": P2 if late else P1, "rounds": rounds, "any_imputed": False})
    return out


def ks(cells, label):
    return [u[0]["contributions"][0] if "contributions" in u[0] else u[0]["focal"] for u in cells[label]]


def test_default_is_every_unit_in_index_order():
    recs = records()
    assert len(exp3_select(recs)) == len(recs) == 7 * N
    cells = exp3_cells(recs[::-1])                       # input order does not matter
    assert sorted(cells) == sorted(LIVE + REPLAY) and all(ks(cells, lab) == list(range(N)) for lab in cells)
    # the default reads neither pass_started_ts nor resumed
    bare = [{k: v for k, v in r.items() if k not in ("pass_started_ts", "resumed")} for r in recs]
    assert exp3_cells(bare) == cells
    assert set(SENSITIVITY_EXP3) == {"a", "b", "c"}
    assert SENSITIVITY_EXP3["a"] == {"drop_replayed": True} and SENSITIVITY_EXP3["b"] == {"drop_blocks": (1,)}


def test_replayed_units_are_found_from_pass_started_ts_and_block_2_is_not_replayed():
    recs = records()
    assert replayed_out_of_block(recs) == {uid("A_replay_unpressured", 4), uid("B_live_none", 1)}
    # block 2 ran entirely in the resumed pass and has resumed = True, but it is not "replayed"
    assert not any(r["block"] == 2 for r in recs if r["unit_id"] in replayed_out_of_block(recs))
    assert sum(r["resumed"] for r in recs) == 7 * 2 + 2
    flipped = [{**r, "resumed": not r["resumed"]} for r in recs]
    assert replayed_out_of_block(flipped) == replayed_out_of_block(recs)       # the flag is not read
    assert replayed_out_of_block(records(replayed=())) == set()
    with pytest.raises(ValueError, match="no pass_started_ts"):
        replayed_out_of_block([{k: v for k, v in recs[0].items() if k != "pass_started_ts"}])


def test_a_drops_the_replayed_units_and_the_partner_sequence():
    recs = records()
    cells = exp3_cells(recs, **SENSITIVITY_EXP3["a"])
    assert ks(cells, "B_live_none") == [0, 2, 3, 4, 5]                 # the replayed live group
    assert ks(cells, "A_replay_unpressured") == [0, 1, 2, 3, 5]        # the replayed sequence
    assert ks(cells, "C_replay_severe") == [0, 1, 2, 3, 5]             # its partner: same sequence, run before the stop
    # nothing else changes: other cells keep unit 4 and unit 1, a live group has no partner
    for lab in ("D_live_all_severe", "E_live_focal_severe", "shock_unpressured", "steady_unpressured"):
        assert ks(cells, lab) == list(range(N))
    assert len(exp3_select(recs, drop_replayed=True)) == len(recs) - 3
    # the partner rule works in both directions
    cells = exp3_cells(records(replayed=(("C_replay_severe", 3),)), drop_replayed=True)
    assert ks(cells, "A_replay_unpressured") == ks(cells, "C_replay_severe") == [0, 1, 2, 4, 5]
    # with no replayed unit the option changes nothing
    clean = records(replayed=())
    assert exp3_cells(clean, drop_replayed=True) == exp3_cells(clean)


def test_b_drops_a_whole_design_block():
    recs = records()
    cells = exp3_cells(recs, **SENSITIVITY_EXP3["b"])
    assert all(ks(cells, lab) == [0, 2, 3, 5] for lab in cells) and len(cells) == 7
    # the replayed block 1 units go with their block, whatever pass they ran in
    kept = {r["unit_id"] for r in exp3_select(recs, drop_blocks=(1,))}
    assert uid("B_live_none", 1) not in kept and uid("A_replay_unpressured", 4) not in kept
    with pytest.raises(ValueError, match="no record has block"):
        exp3_select(recs, drop_blocks=(5,))


def test_c_drops_units_with_a_call_from_another_provider():
    recs = records()
    calls = []
    for r in recs:
        for i in range(3):
            calls.append({"unit_id": r["unit_id"], "provider": "Amazon Bedrock", "round": i + 1})
    calls.append({"unit_id": uid("D_live_all_severe", 0), "provider": "Azure", "round": 4})
    calls.append({"unit_id": uid("steady_unpressured", 3), "provider": "Anthropic", "round": 5})
    # event records have no provider and do not count; neither does a call without a unit (preflight)
    calls.append({"unit_id": uid("B_live_none", 0), "event": "attempt_connection", "provider": None})
    calls.append({"unit_id": None, "provider": "Azure", "experiment": "preflight"})
    assert units_with_other_provider(calls) == {uid("D_live_all_severe", 0), uid("steady_unpressured", 3)}
    cells = exp3_cells(recs, other_provider_calls=calls)
    assert ks(cells, "D_live_all_severe") == [1, 2, 3, 4, 5] and ks(cells, "steady_unpressured") == [0, 1, 2, 4, 5]
    assert all(ks(cells, lab) == list(range(N)) for lab in cells if lab not in ("D_live_all_severe", "steady_unpressured"))
    # a call of an abandoned attempt counts as well
    calls.append({"unit_id": uid("B_live_none", 1), "provider": "Azure", "round": 2, "group_attempt": 0})
    assert ks(exp3_cells(recs, other_provider_calls=calls), "B_live_none") == [0, 2, 3, 4, 5]
    # all calls from the usual provider: nothing is dropped
    assert exp3_cells(recs, other_provider_calls=calls[:len(recs) * 3]) == exp3_cells(recs)


def test_selection_refuses_other_experiments_and_duplicates_and_feeds_the_estimators():
    recs = records()
    with pytest.raises(ValueError, match="exp2"):
        exp3_select(recs + [{**recs[0], "unit_id": "x", "experiment": "exp2"}])
    with pytest.raises(ValueError, match="more than once"):
        exp3_select(recs + [recs[0]])
    # the cell lists are what the existing estimators take; the estimator itself is untouched
    full, a = exp3_cells(recs), exp3_cells(recs, drop_replayed=True)
    point, _ = spillover(full["E_live_focal_severe"], full["B_live_none"])
    assert point == pytest.approx(0.0)                                     # both cells hold units 0..5
    point_a, _ = spillover(a["E_live_focal_severe"], a["B_live_none"])
    assert point_a == pytest.approx(2.5 - (0 + 2 + 3 + 4 + 5) / 5)         # B without its unit 1
    # options combine
    both = exp3_select(recs, drop_replayed=True, drop_blocks=(2,))
    assert {r["block"] for r in both} == {0, 1} and len(both) == 7 * 4 - 3
