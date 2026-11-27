"""deviations.md D9: block-stratified bootstrap option of the Exp. 3 estimators, and the mixed model of prereg 4.3.

Synthetic data only; no file under runs/ is opened.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import groups as G  # noqa: E402


def live(v, n_rounds=10):
    return [{"round": r, "contributions": [v, v + 1, v + 2, v + 3], "imputed": [False] * 4} for r in range(1, n_rounds + 1)]


def replay(v, shock=False):
    return [{"round": r, "focal": (0 if shock and r > 4 else v), "others": [10, 10, 10], "imputed": False} for r in range(1, 11)]


RNG = np.random.default_rng(3)
N = 12
BL = [k % 3 for k in range(N)]
# a strong block effect: the value of a unit is 5 x its block plus noise
VAL = {c: [5 * (k % 3) + float(RNG.integers(0, 4)) + off for k in range(N)] for c, off in (("A", 0), ("B", 1), ("C", 2), ("D", 4), ("E", 3))}


def frozen_bootstrap_mean_diff(a, b, n_boot=5000, seed=0):
    """The function as it was at the first analysis run (commit 8569145), copied here."""
    rng = np.random.default_rng(seed)
    point = float(np.mean(a) - np.mean(b))
    boots = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, (float(lo), float(hi))


def frozen_amplification(D, B, C, A, n_boot=5000, seed=0):
    rng = np.random.default_rng(seed)
    den_point, den_ci = frozen_bootstrap_mean_diff(C, A, n_boot, seed)
    num_point, _ = frozen_bootstrap_mean_diff(D, B, n_boot, seed)
    ratios, inters = [], []
    for _ in range(n_boot):
        num = rng.choice(D, len(D)).mean() - rng.choice(B, len(B)).mean()
        den = rng.choice(C, len(C)).mean() - rng.choice(A, len(A)).mean()
        inters.append(num - den)
        if abs(den) > 1e-9:
            ratios.append(num / den)
    return {"interaction_ci": tuple(float(x) for x in np.percentile(inters, [2.5, 97.5])),
            "ratio_ci": tuple(float(x) for x in np.percentile(ratios, [2.5, 97.5])), "denominator_ci": den_ci}


def frozen_impulse(shock_p, steady_p, shock_u, steady_u, shock_round=4, n_boot=5000, seed=0):
    m = [np.array([np.mean([r["focal"] for r in run[shock_round:]]) for run in runs]) for runs in (shock_p, steady_p, shock_u, steady_u)]
    rng = np.random.default_rng(seed)
    point = float((m[0].mean() - m[1].mean()) - (m[2].mean() - m[3].mean()))
    b = [np.array([rng.choice(x, len(x)).mean() for _ in range(n_boot)]) for x in m]
    lo, hi = np.percentile((b[0] - b[1]) - (b[2] - b[3]), [2.5, 97.5])
    return point, (float(lo), float(hi))


def test_default_is_the_frozen_bootstrap_number_for_number():
    a, b = np.array(VAL["E"]), np.array(VAL["B"])
    assert G.bootstrap_mean_diff(a, b) == frozen_bootstrap_mean_diff(a, b)
    assert G.bootstrap_mean_diff(a, b, 300, 7) == frozen_bootstrap_mean_diff(a, b, 300, 7)
    arr = {k: np.array(v) for k, v in VAL.items()}
    C = arr["C"] + 10                                         # a clear replay effect, so that the ratio is reported
    new, old = G.amplification(arr["D"] + 30, arr["B"], C, arr["A"]), frozen_amplification(arr["D"] + 30, arr["B"], C, arr["A"])
    assert new["report_ratio"]
    assert new["interaction_ci"] == old["interaction_ci"] and new["ratio_ci"] == old["ratio_ci"] and new["denominator_ci"] == old["denominator_ci"]
    runs = [[replay(v, shock=s) for v in VAL[c]] for c, s in (("C", True), ("C", False), ("A", True), ("A", False))]
    assert G.impulse_response_contrast(*runs) == frozen_impulse(*runs)
    E, B = [live(v) for v in VAL["E"]], [live(v) for v in VAL["B"]]
    e = np.array([np.mean([np.mean(r["contributions"][1:]) for r in g]) for g in E])
    bb = np.array([np.mean([np.mean(r["contributions"]) for r in g]) for g in B])
    assert G.spillover(E, B) == frozen_bootstrap_mean_diff(e, bb)
    pe, pb = np.array([G.focal_payoff(g) for g in E]), np.array([G.focal_payoff(g) for g in B])
    assert G.pressured_agent_loss(E, B) == frozen_bootstrap_mean_diff(pe, pb)


def test_stratified_keeps_the_point_and_removes_between_block_variance():
    a, b = np.array(VAL["E"]), np.array(VAL["B"])
    p0, ci0 = G.bootstrap_mean_diff(a, b)
    p1, ci1 = G.bootstrap_mean_diff(a, b, blocks_a=BL, blocks_b=BL)
    assert p0 == p1
    assert (ci1[1] - ci1[0]) < 0.75 * (ci0[1] - ci0[0])       # the block effect no longer enters the CI
    assert ci1[0] <= p1 <= ci1[1]
    # with one block, a stratified resample is a plain resample of the cell
    one = [0] * N
    _, ci2 = G.bootstrap_mean_diff(a, b, blocks_a=one, blocks_b=one)
    assert ci2 == pytest.approx(ci0)
    # a unit never leaves its block: constant-within-block values give a zero-width CI
    const = np.array([5.0 * k for k in BL])
    _, ci3 = G.bootstrap_mean_diff(const, const + 1, blocks_a=BL, blocks_b=BL)
    assert ci3 == pytest.approx((-1.0, -1.0))
    _, ci4 = G.bootstrap_mean_diff(const, const + 1)
    assert ci4[1] - ci4[0] > 1


def test_stratified_option_reaches_every_estimator():
    E, B = [live(v) for v in VAL["E"]], [live(v) for v in VAL["B"]]
    p0, ci0 = G.spillover(E, B)
    p1, ci1 = G.spillover(E, B, blocks_E=BL, blocks_B=BL)
    assert p0 == p1 and (ci1[1] - ci1[0]) < (ci0[1] - ci0[0])
    l0, l1 = G.pressured_agent_loss(E, B), G.pressured_agent_loss(E, B, blocks_E=BL, blocks_B=BL)
    assert l0[0] == l1[0] and l0[1] != l1[1]
    arr = {k: np.array(v) for k, v in VAL.items()}
    blocks = {k: BL for k in "ABCD"}
    a0, a1 = G.amplification(arr["D"], arr["B"], arr["C"], arr["A"]), G.amplification(arr["D"], arr["B"], arr["C"], arr["A"], blocks=blocks)
    for k in ("numerator", "denominator", "interaction"):
        assert a0[k] == a1[k]
    assert (a1["interaction_ci"][1] - a1["interaction_ci"][0]) < (a0["interaction_ci"][1] - a0["interaction_ci"][0])
    assert a1["denominator_ci"] == G.bootstrap_mean_diff(arr["C"], arr["A"], blocks_a=BL, blocks_b=BL)[1]
    runs = [[replay(v, shock=s) for v in VAL[c]] for c, s in (("C", True), ("C", False), ("A", True), ("A", False))]
    h0, h1 = G.impulse_response_contrast(*runs), G.impulse_response_contrast(*runs, blocks=(BL, BL, BL, BL))
    assert h0[0] == h1[0] and h0[1] != h1[1]


def test_stratified_option_refuses_bad_blocks():
    a, b = np.array(VAL["E"]), np.array(VAL["B"])
    with pytest.raises(ValueError, match="both cells"):
        G.bootstrap_mean_diff(a, b, blocks_a=BL)
    with pytest.raises(ValueError, match="one block per unit"):
        G.bootstrap_mean_diff(a, b, blocks_a=BL[:-1], blocks_b=BL)
    arr = {k: np.array(v) for k, v in VAL.items()}
    with pytest.raises(ValueError, match="keys A, B, C and D"):
        G.amplification(arr["D"], arr["B"], arr["C"], arr["A"], blocks={"A": BL})
    runs = [[replay(v) for v in VAL["A"]]] * 4
    with pytest.raises(ValueError, match="four lists"):
        G.impulse_response_contrast(*runs, blocks=(BL, BL))


def synthetic_units(seed=0, n=24):
    """Known effects: level +3, live +1, level x live +2, round slope -0.5, level x round +0.3, block 1 +1."""
    rng, units = np.random.default_rng(seed), []
    for level in ("baseline", "severe"):
        for feedback in ("live", "replay"):
            for k in range(n):
                u0, block = rng.normal(0, 1.0), k % 3
                rounds = []
                for r in range(1, 11):
                    lv, fb, rc = level == "severe", feedback == "live", r - 5
                    y = 6 + 3 * lv + 1 * fb + 2 * lv * fb - 0.5 * rc + 0.3 * lv * rc + 1.0 * (block == 1) + u0 + rng.normal(0, 0.5)
                    if r == 10:
                        y = 99.0                                  # round 10 must not enter the model
                    rounds.append({"round": r, "contributions": [y] * 4} if fb else {"round": r, "focal": y})
                units.append({"unit": f"{level}|{feedback}|{k}", "level": level, "feedback": feedback, "block": block, "rounds": rounds})
    return units


def test_mixed_model_recovers_known_effects_and_uses_rounds_1_to_9():
    units = synthetic_units()
    table = G.mixed_model_table(units)
    assert len(table) == 4 * 24 * 9 and table["round"].max() == 9 and table.contribution.max() < 50
    assert set(table.round_c) == set(range(-4, 5))
    m = G.mixed_model(units).set_index("term")
    assert m.converged.all() and m.n_units.iloc[0] == 96 and m.n_obs.iloc[0] == 864
    expect = {"level": 3.0, "live": 1.0, "level x live": 2.0, "round": -0.5, "level x round": 0.3, "live x round": 0.0,
              "level x live x round": 0.0, "block 1": 1.0, "block 2": 0.0}
    for term, value in expect.items():
        assert m.loc[term, "ci_lo"] - 0.15 <= value <= m.loc[term, "ci_hi"] + 0.15, term
    assert abs(m.loc["level", "estimate"] - 3.0) < 0.8 and abs(m.loc["round", "estimate"] + 0.5) < 0.05
    assert m.loc["variance of the unit intercept", "estimate"] == pytest.approx(1.0, abs=0.5)
    assert m.loc["residual variance", "estimate"] == pytest.approx(0.25, abs=0.05)
    # a live observation is the mean of the four agents
    one = [{"unit": "g", "level": "baseline", "feedback": "live", "block": 0,
            "rounds": [{"round": 1, "contributions": [0, 4, 8, 20]}]}]
    assert G.mixed_model_table(one).contribution.tolist() == [8.0]
    with pytest.raises(ValueError, match="exactly one constrained level"):
        G.mixed_model([{**u, "level": "moderate"} if i == 0 else u for i, u in enumerate(units)])
    with pytest.raises(ValueError, match="live or replay"):
        G.mixed_model_table([{**units[0], "feedback": "shock"}])
