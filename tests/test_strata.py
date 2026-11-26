"""deviations.md D4: the 5 strata of sensitivity analysis (a) are defined by pass_started_ts.

Synthetic records only; no file under runs/ is opened.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.individual import D4_STRATA, agent_table, d4_strata, pressure_effects  # noqa: E402

P1, P2, P3 = 1000.0, 2000.0, 3000.0      # three passes (synthetic start times)


def records(label, u, model="m"):
    """Synthetic Exp. 2 records laid out like the real run: block 0 in pass 1 (one unit retried in pass 2),
    block 1 split between passes 1 and 2, block 2 split between passes 2 and 3. As in the real logs, every
    unit of pass 2 and of pass 3 has resumed = True."""
    plan = ([(0, P1, False)] * 3 + [(0, P2, True)] + [(1, P1, False)] * 2 + [(1, P2, True)] * 2
            + [(2, P2, True)] * 2 + [(2, P3, True)] * 2)
    return [{"experiment": "exp2", "model": model, "label": label, "type": "sm", "block": b, "valid": True,
             "unit_id": f"{model}|{label}|{k}", "pass_started_ts": ts, "resumed": res,
             "value": [u + k % 2, [u + k % 2] * 21]} for k, (b, ts, res) in enumerate(plan)]


def test_strata_are_assigned_by_pass_started_ts_not_by_the_resumed_flag():
    recs = records("control", 10)
    assert d4_strata(recs) == ["0"] * 4 + ["1_before"] * 2 + ["1_after"] * 2 + ["2_before"] * 2 + ["2_after"] * 2
    assert D4_STRATA == ("0", "1_before", "1_after", "2_before", "2_after")
    # the block 0 unit retried in the second pass stays in the block 0 stratum
    assert d4_strata(recs)[3] == "0" and recs[3]["pass_started_ts"] == P2 and recs[3]["resumed"]
    # block 2: both stretches have resumed = True; only the pass separates them
    b2 = [(r["resumed"], s) for r, s in zip(recs, d4_strata(recs)) if r["block"] == 2]
    assert b2 == [(True, "2_before")] * 2 + [(True, "2_after")] * 2
    # the flag is not read at all: flipping or dropping it changes nothing
    flipped = [{**r, "resumed": not r["resumed"]} for r in recs]
    dropped = [{k: v for k, v in r.items() if k != "resumed"} for r in recs]
    assert d4_strata(flipped) == d4_strata(dropped) == d4_strata(recs)
    # passes are told apart by order in time, whatever the order of the records
    assert d4_strata(recs[::-1]) == d4_strata(recs)[::-1]
    # the table: block becomes the stratum index, the design block is kept
    t = agent_table(recs, strata="d4")
    assert t.block.tolist() == [0] * 4 + [1, 1, 2, 2, 3, 3, 4, 4]
    assert t.design_block.tolist() == [0] * 4 + [1] * 4 + [2] * 4 and t.stratum.tolist() == d4_strata(recs)
    # the pre-registered table is unchanged: design blocks, no stratum columns
    t0 = agent_table(recs)
    assert t0.block.tolist() == [0] * 4 + [1] * 4 + [2] * 4 and "stratum" not in t0 and "design_block" not in t0


def test_strata_refuse_what_d4_does_not_describe():
    recs = records("control", 10)
    with pytest.raises(ValueError, match="no pass_started_ts"):
        d4_strata(recs[:-1] + [{k: v for k, v in recs[-1].items() if k != "pass_started_ts"}])
    with pytest.raises(ValueError, match="3 passes"):                       # a fourth pass needs a new entry
        d4_strata(recs + [{**recs[-1], "pass_started_ts": 4000.0}])
    with pytest.raises(ValueError, match="3 passes"):
        d4_strata([r for r in recs if r["pass_started_ts"] != P3])
    with pytest.raises(ValueError, match="not described in D4"):            # block 2 never ran in the first pass
        d4_strata(recs + [{**recs[-1], "pass_started_ts": P1}])
    with pytest.raises(ValueError, match="not described in D4"):            # block 1 never ran in the third pass
        d4_strata(recs + [{**recs[4], "pass_started_ts": P3}])
    with pytest.raises(ValueError, match="unknown strata"):
        agent_table(recs, strata="resumed")


def test_pressure_effects_with_d4_strata_uses_five_strata_and_default_is_unchanged():
    recs = records("control", 10) + records("budget_severe", 4)
    pre = pressure_effects(recs, n_boot=100).set_index("outcome").loc["unconditional"]
    sens = pressure_effects(recs, n_boot=100, strata="d4").set_index("outcome").loc["unconditional"]
    assert sorted(pre["per_block"]) == [0, 1, 2] and sorted(sens["per_block"]) == [0, 1, 2, 3, 4]
    assert pre["diff"] == pytest.approx(-6.0) == sens["diff"] and pre["n"] == sens["n"] == 12
    assert all(v == pytest.approx(-6.0) for v in sens["per_block"].values())
    # the default call is the pre-registered one and ignores pass_started_ts and resumed altogether
    bare = [{k: v for k, v in r.items() if k not in ("pass_started_ts", "resumed")} for r in recs]
    again = pressure_effects(bare, n_boot=100).set_index("outcome").loc["unconditional"]
    assert again["diff"] == pre["diff"] and (again["ci_lo"], again["ci_hi"]) == (pre["ci_lo"], pre["ci_hi"])
