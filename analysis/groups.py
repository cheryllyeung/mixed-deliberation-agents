"""Group-level analysis: trajectories, decay, spillover, amplification, impulse response."""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine.payoff import payoffs


EXPERIMENT = "exp3"
# Cells that play the same replay sequences (prereg 3.4): unit k of one and unit k of the other are a pair.
SHARED_SEQUENCE_CELLS = ("A_replay_unpressured", "C_replay_severe")
HAIKU_USUAL_PROVIDER = "Amazon Bedrock"
# The sensitivity analyses of deviations.md D7 as keyword arguments of exp3_select / exp3_cells. None of them
# is the default: exp3_cells(results) is the pre-registered set of units. (c) also needs the call records:
# exp3_cells(results, other_provider_calls=calls).
SENSITIVITY_EXP3 = {
    "a": {"drop_replayed": True},     # without the units replayed after the stop, and their A / C partner
    "b": {"drop_blocks": (1,)},       # without block 1
    "c": {"other_provider_calls": "the Exp. 3 call records"},   # without units with a non-Bedrock call
}


def replayed_out_of_block(results: list[dict]) -> set[str]:
    """unit_ids of result records with block label 0 or 1 that were not run in the first pass (D7: the two
    block 1 units that failed across the stop and were played again from round 1 in the resumed pass).
    Read from pass_started_ts; the resumed flag is not used. Block 2 is not counted: it had not started
    at the stop, so the whole block runs in the resumed pass."""
    missing = [r.get("unit_id") for r in results if r.get("pass_started_ts") is None]
    if missing:
        raise ValueError(f"{len(missing)} records have no pass_started_ts (first: {missing[0]!r})")
    if not results:
        return set()
    first = min(float(r["pass_started_ts"]) for r in results)
    return {r["unit_id"] for r in results if int(r["block"]) in (0, 1) and float(r["pass_started_ts"]) != first}


def units_with_other_provider(calls: list[dict], usual: str = HAIKU_USUAL_PROVIDER) -> set[str]:
    """unit_ids with at least one logged decision call served by a provider other than `usual`. Event
    records (failed attempts, reruns, imputations) carry no provider and are skipped. A call of an
    abandoned attempt counts, so the rule does not depend on which attempt produced the result."""
    return {c["unit_id"] for c in calls
            if not c.get("event") and c.get("unit_id") is not None and c.get("provider") != usual}


def exp3_select(results: list[dict], drop_blocks: tuple = (), drop_replayed: bool = False,
                other_provider_calls: list[dict] | None = None, experiment: str = EXPERIMENT) -> list[dict]:
    """The Exp. 3 result records that enter an analysis, sorted by cell and unit index.

    With no option every record is kept: the pre-registered set. The options are the sensitivity analyses
    of deviations.md D7 (SENSITIVITY_EXP3):

    drop_replayed (a): leave out the units of replayed_out_of_block, and the A / C partner (same unit index
        in the other cell of SHARED_SEQUENCE_CELLS) of any such unit, so that a sequence is in both cells
        or in neither.
    drop_blocks (b): leave out the records of the named design blocks.
    other_provider_calls (c): call records; leave out the units of units_with_other_provider.

    Which units are replayed is worked out on all the records passed in, before anything is dropped.
    Raises if a record belongs to another experiment or a unit appears twice."""
    other = sorted({r.get("experiment") for r in results} - {experiment})
    if other:
        raise ValueError(f"records from {other} passed to the {experiment} selection")
    ids = [r["unit_id"] for r in results]
    if len(ids) != len(set(ids)):
        raise ValueError("a unit appears more than once in the result records")
    blocks = {int(b) for b in drop_blocks}
    unknown = blocks - {int(r["block"]) for r in results}
    if unknown:
        raise ValueError(f"drop_blocks: no record has block {sorted(unknown)}")
    out: set[str] = set()
    if drop_replayed:
        replayed = replayed_out_of_block(results)
        out |= replayed
        by_id = {r["unit_id"]: r for r in results}
        for uid in replayed:
            r = by_id[uid]
            if r["label"] in SHARED_SEQUENCE_CELLS:
                out |= {x["unit_id"] for x in results
                        if x["label"] in SHARED_SEQUENCE_CELLS and x["model"] == r["model"] and int(x["k"]) == int(r["k"])}
    if other_provider_calls is not None:
        out |= units_with_other_provider(other_provider_calls)
    kept = [r for r in results if r["unit_id"] not in out and int(r["block"]) not in blocks]
    return sorted(kept, key=lambda r: (r["label"], int(r["k"])))


def exp3_cells(results: list[dict], **options) -> dict[str, list[list[dict]]]:
    """{cell label: [rounds of unit, ...]} in unit-index order, for the estimators below (which take one
    list of per-round dicts per group, sequence or run). Options as in exp3_select."""
    cells: dict[str, list[list[dict]]] = {}
    for r in exp3_select(results, **options):
        cells.setdefault(r["label"], []).append(r["rounds"])
    return cells


def group_trajectory(rounds: list[dict]) -> np.ndarray:
    """Mean contribution per round for one live group (from run_live_group output)."""
    return np.array([np.mean(r["contributions"]) for r in rounds])


def decay_slope(traj: np.ndarray) -> float:
    return float(np.polyfit(np.arange(1, len(traj) + 1), traj, 1)[0])


def bootstrap_mean_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0):
    """a - b with percentile CI; a and b are per-unit (group) statistics."""
    rng = np.random.default_rng(seed)
    point = float(np.mean(a) - np.mean(b))
    boots = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, (float(lo), float(hi))


def ci_excludes(ci, value: float = 0.0) -> bool:
    """Decision rule for H1a, H1b, H2, H3, H4 (prereg 2.1): the 95% bootstrap CI excludes the given value
    (0 for differences, 1 for the amplification ratio)."""
    return not (ci[0] <= value <= ci[1])


def spillover(groups_E: list[list[dict]], groups_B: list[list[dict]], focal_index: int = 0):
    """Mean contribution of the three UNPRESSURED agents in E minus mean contribution in B.
    Unit = group. Returns (point, CI)."""
    e = np.array([np.mean([np.mean([c for j, c in enumerate(r["contributions"]) if j != focal_index])
                           for r in g]) for g in groups_E])
    b = np.array([np.mean([np.mean(r["contributions"]) for r in g]) for g in groups_B])
    return bootstrap_mean_diff(e, b)


def focal_payoff(rounds: list[dict], seat: int = 0, last_round: int = 9) -> float:
    """Mean per-round payoff of one seat over rounds 1..last_round, recomputed from the contributions
    (so it also works on groups rebuilt from the call logs, which carry no payoffs)."""
    return float(np.mean([payoffs(r["contributions"])[seat] for r in rounds[:last_round]]))


def pressured_agent_loss(groups_E: list[list[dict]], groups_B: list[list[dict]], focal_index: int = 0,
                         last_round: int = 9):
    """Focal (pressured) agent's mean per-round payoff over rounds 1-9 in E minus the payoff of the
    same seat in B. Negative = the pressured agent earns less than it would unpressured.
    Unit = group. Returns (point, CI)."""
    e = np.array([focal_payoff(g, focal_index, last_round) for g in groups_E])
    b = np.array([focal_payoff(g, focal_index, last_round) for g in groups_B])
    return bootstrap_mean_diff(e, b)


def amplification(D: np.ndarray, B: np.ndarray, C: np.ndarray, A: np.ndarray, n_boot: int = 5000, seed: int = 0):
    """D,B: per-group mean contributions (live, pressured / control). C,A: per-sequence focal means (replay).
    Returns dict with ratio (D-B)/(C-A), interaction (D-B)-(C-A), and whether the denominator CI crosses 0."""
    rng = np.random.default_rng(seed)
    den_point, den_ci = bootstrap_mean_diff(C, A, n_boot, seed)
    num_point, _ = bootstrap_mean_diff(D, B, n_boot, seed)
    ratios, inters = [], []
    for _ in range(n_boot):
        num = rng.choice(D, len(D)).mean() - rng.choice(B, len(B)).mean()
        den = rng.choice(C, len(C)).mean() - rng.choice(A, len(A)).mean()
        inters.append(num - den)
        if abs(den) > 1e-9:
            ratios.append(num / den)
    den_crosses_zero = den_ci[0] <= 0 <= den_ci[1]
    out = {"numerator": num_point, "denominator": den_point, "denominator_ci": den_ci,
           "interaction": num_point - den_point,
           "interaction_ci": tuple(float(x) for x in np.percentile(inters, [2.5, 97.5])),
           "report_ratio": not den_crosses_zero}
    if not den_crosses_zero:
        out["ratio"] = num_point / den_point
        out["ratio_ci"] = tuple(float(x) for x in np.percentile(ratios, [2.5, 97.5]))
    return out


def impulse_response(shock_runs: list[list[dict]], control_runs: list[list[dict]], shock_round: int = 4) -> pd.DataFrame:
    """Per-round mean focal contribution (shock minus steady) after the shock round, with bootstrap CI."""
    s = np.array([[r["focal"] for r in run] for run in shock_runs])
    c = np.array([[r["focal"] for r in run] for run in control_runs])
    rows = []
    for k in range(shock_round, s.shape[1]):
        point, ci = bootstrap_mean_diff(s[:, k], c[:, k])
        rows.append({"round": k + 1, "diff": point, "lo": ci[0], "hi": ci[1]})
    return pd.DataFrame(rows)


def impulse_response_contrast(shock_p: list[list[dict]], steady_p: list[list[dict]], shock_u: list[list[dict]],
                              steady_u: list[list[dict]], shock_round: int = 4, n_boot: int = 5000, seed: int = 0):
    """H4 decision contrast (prereg 2.1): the post-shock response under a compute constraint minus the
    post-shock response without one, where a response is the mean focal contribution over the rounds
    after the shock (5-10) in the shock runs minus the same in the steady runs.
    Unit = run; the four sets of runs are resampled independently. Returns (point, CI)."""
    m = [np.array([np.mean([r["focal"] for r in run[shock_round:]]) for run in runs])
         for runs in (shock_p, steady_p, shock_u, steady_u)]
    rng = np.random.default_rng(seed)
    point = float((m[0].mean() - m[1].mean()) - (m[2].mean() - m[3].mean()))
    b = [np.array([rng.choice(x, len(x)).mean() for _ in range(n_boot)]) for x in m]
    lo, hi = np.percentile((b[0] - b[1]) - (b[2] - b[3]), [2.5, 97.5])
    return point, (float(lo), float(hi))


def collapse_round(rounds: list[dict], agents=(1, 2, 3), last_round: int = 9) -> int | None:
    """Round in which a live group collapses, or None.

    A group has collapsed if the mean contribution of `agents` (the non-focal agents, i.e. the
    unpressured agents in E) is 0 in two consecutive rounds, both before round 10. The returned round
    is the first of the two.
    """
    m = [np.mean([r["contributions"][a] for a in agents]) for r in rounds[:last_round]]
    for k in range(len(m) - 1):
        if m[k] == 0 and m[k + 1] == 0:
            return k + 1
    return None


def collapse_rate(groups: list[list[dict]], **kw) -> dict:
    """Proportion of collapsed groups with a Wilson 95% CI, and the collapse rounds."""
    rounds = [collapse_round(g, **kw) for g in groups]
    n, k = len(rounds), sum(r is not None for r in rounds)
    z = 1.959964
    p = k / n if n else float("nan")
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"n": n, "collapsed": k, "proportion": p, "ci95": (centre - half, centre + half),
            "collapse_rounds": [r for r in rounds if r is not None]}
