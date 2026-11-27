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

# deviations.md D8: the secondary (moderate) cells ran a day after the primary cells, together with replicate
# control cells. A replicate cell has its own label and is never pooled into the primary cell it replicates.
SECONDARY_CELLS = ("C_replay_moderate", "D_live_all_moderate", "E_live_focal_moderate", "shock_moderate",
                   "steady_moderate")
REPLICATE_CONTROLS = {"A_replay_unpressured_rep": "A_replay_unpressured", "B_live_none_rep": "B_live_none",
                      "shock_unpressured_rep": "shock_unpressured", "steady_unpressured_rep": "steady_unpressured"}
PARTS = ("all", "primary", "second_day")
# Roles of the cells in the secondary (moderate-level) contrasts, and the control cells for the two versions
# of D8: "concurrent" (the replicate controls; the version reported as the secondary result) and
# "primary_day" (the control cells of the primary run; sensitivity analysis).
SECONDARY_TREATED = {"C": "C_replay_moderate", "D": "D_live_all_moderate", "E": "E_live_focal_moderate",
                     "shock_p": "shock_moderate", "steady_p": "steady_moderate"}
SECONDARY_CONTROLS = {
    "concurrent": {"A": "A_replay_unpressured_rep", "B": "B_live_none_rep",
                   "shock_u": "shock_unpressured_rep", "steady_u": "steady_unpressured_rep"},
    "primary_day": {"A": "A_replay_unpressured", "B": "B_live_none",
                    "shock_u": "shock_unpressured", "steady_u": "steady_unpressured"},
}


def exp3_part(r: dict) -> str:
    """"primary" or "second_day" (a secondary or replicate control unit, D8) for one result record. The
    flags and the label must agree: a record flagged replicate under a primary label, or a `_rep` label
    without the flag, is refused, so a replicate unit cannot enter a primary cell under any name."""
    label, rep_flag, sec_flag = r["label"], bool(r.get("replicate")), bool(r.get("secondary"))
    if rep_flag != (label in REPLICATE_CONTROLS):
        raise ValueError(f"{r.get('unit_id')!r}: replicate flag {rep_flag} does not fit the label {label!r}")
    if rep_flag and r.get("replicate_of") not in (None, REPLICATE_CONTROLS[label]):
        raise ValueError(f"{r.get('unit_id')!r}: replicate_of {r.get('replicate_of')!r} does not fit the label")
    if sec_flag != (label in SECONDARY_CELLS):
        raise ValueError(f"{r.get('unit_id')!r}: secondary flag {sec_flag} does not fit the label {label!r}")
    return "second_day" if rep_flag or sec_flag else "primary"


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
                other_provider_calls: list[dict] | None = None, experiment: str = EXPERIMENT,
                part: str = "all") -> list[dict]:
    """The Exp. 3 result records that enter an analysis, sorted by cell and unit index.

    With no option every record is kept: the pre-registered set. The options are the sensitivity analyses
    of deviations.md D7 (SENSITIVITY_EXP3):

    drop_replayed (a): leave out the units of replayed_out_of_block, and the A / C partner (same unit index
        in the other cell of SHARED_SEQUENCE_CELLS) of any such unit, so that a sequence is in both cells
        or in neither.
    drop_blocks (b): leave out the records of the named design blocks.
    other_provider_calls (c): call records; leave out the units of units_with_other_provider.

    Which units are replayed is worked out on all the records passed in, before anything is dropped.
    Raises if a record belongs to another experiment or a unit appears twice.

    part (D8): "primary" keeps only the units of the primary run, "second_day" only the secondary and
    replicate control units, "all" (default) both. A replicate control unit always stays under its own
    `_rep` label and is never returned under the label of a primary cell, whatever the part. The three D7
    options are defined for the primary run only: they are refused unless the selection is part="primary"
    or holds no second-day record, and they are worked out on the primary records alone."""
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}")
    other = sorted({r.get("experiment") for r in results} - {experiment})
    if other:
        raise ValueError(f"records from {other} passed to the {experiment} selection")
    ids = [r["unit_id"] for r in results]
    if len(ids) != len(set(ids)):
        raise ValueError("a unit appears more than once in the result records")
    parts = {r["unit_id"]: exp3_part(r) for r in results}
    if part != "all":
        results = [r for r in results if parts[r["unit_id"]] == part]
    if (drop_blocks or drop_replayed or other_provider_calls is not None) and \
            any(parts[r["unit_id"]] == "second_day" for r in results):
        raise ValueError("the D7 options are defined for the primary run only: use part='primary'")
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


def secondary_cells(results: list[dict], controls: str = "concurrent") -> dict[str, list[list[dict]]]:
    """The cells of the secondary (moderate-level) contrasts of D8, by role: C, D, E, shock_p, steady_p
    (moderate) and A, B, shock_u, steady_u (controls). controls="concurrent" takes the replicate control
    cells that ran in the same blocks as the secondary cells; controls="primary_day" takes the control
    cells of the primary run with all their units (sensitivity analysis). The estimators are the existing
    ones (spillover, amplification, impulse_response_contrast). The primary hypotheses do not use this."""
    if controls not in SECONDARY_CONTROLS:
        raise ValueError(f"controls must be one of {sorted(SECONDARY_CONTROLS)}")
    cells = exp3_cells(results)
    roles = {**SECONDARY_TREATED, **SECONDARY_CONTROLS[controls]}
    missing = sorted(lab for lab in roles.values() if lab not in cells)
    if missing:
        raise ValueError(f"no result record for {missing}")
    return {role: cells[lab] for role, lab in roles.items()}


def _unit_stat(label: str, rounds: list[dict]) -> float:
    """Per-unit statistic of the D8 stability check: round 1-9 mean (group mean for a live group, focal
    contribution for a replay sequence); for shock and steady runs the mean focal contribution over
    rounds 5-10."""
    if label.startswith(("shock", "steady")):
        return float(np.mean([r["focal"] for r in rounds[4:]]))
    if "contributions" in rounds[0]:
        return float(np.mean(group_trajectory(rounds)[:9]))
    return float(np.mean([r["focal"] for r in rounds[:9]]))


def replicate_stability(results: list[dict], n_boot: int = 5000, seed: int = 0) -> dict[str, dict]:
    """D8 day-to-day stability check, descriptive: for each replicate control cell, the mean of its units
    minus the mean of the primary-day cell it replicates, with a bootstrap CI. For the replay cell A the
    primary-day units are those with the unit index of a replicate unit (the same sequences); for the other
    cells all primary-day units are used."""
    recs = exp3_select(results)
    out = {}
    for rep_label, label in REPLICATE_CONTROLS.items():
        rep = [r for r in recs if r["label"] == rep_label]
        prim = [r for r in recs if r["label"] == label]
        if label in SHARED_SEQUENCE_CELLS:
            ks = {int(r["k"]) for r in rep}
            prim = [r for r in prim if int(r["k"]) in ks]
        if not rep or not prim:
            raise ValueError(f"no result record for {rep_label if not rep else label}")
        a = np.array([_unit_stat(label, r["rounds"]) for r in rep])
        b = np.array([_unit_stat(label, r["rounds"]) for r in prim])
        point, ci = bootstrap_mean_diff(a, b, n_boot, seed)
        out[rep_label] = {"replicates": label, "n_replicate": len(a), "n_primary_day": len(b), "diff": point, "ci": ci}
    return out


def group_trajectory(rounds: list[dict]) -> np.ndarray:
    """Mean contribution per round for one live group (from run_live_group output)."""
    return np.array([np.mean(r["contributions"]) for r in rounds])


def decay_slope(traj: np.ndarray) -> float:
    return float(np.polyfit(np.arange(1, len(traj) + 1), traj, 1)[0])


def _resampled_mean(rng, x: np.ndarray, blocks=None) -> float:
    """Mean of one bootstrap resample of x. blocks None: the units are drawn from the whole cell (the frozen
    behaviour, same random draws as before). blocks given (the block of every unit, deviations.md D9): the units
    of each block are drawn from that block, in block order, and block sizes are kept."""
    if blocks is None:
        return rng.choice(x, len(x)).mean()
    x, blocks = np.asarray(x, float), np.asarray(blocks)
    if len(blocks) != len(x):
        raise ValueError("blocks must give one block per unit")
    return float(np.sum([rng.choice(x[blocks == b], int(np.sum(blocks == b))).sum() for b in np.unique(blocks)]) / len(x))


def bootstrap_mean_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0, blocks_a=None, blocks_b=None):
    """a - b with percentile CI; a and b are per-unit (group) statistics.
    blocks_a, blocks_b (optional, D9): the block of every unit; resampling is then stratified by block."""
    if (blocks_a is None) != (blocks_b is None):
        raise ValueError("give the blocks of both cells or of neither")
    rng = np.random.default_rng(seed)
    point = float(np.mean(a) - np.mean(b))
    boots = [_resampled_mean(rng, a, blocks_a) - _resampled_mean(rng, b, blocks_b) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, (float(lo), float(hi))


def ci_excludes(ci, value: float = 0.0) -> bool:
    """Decision rule for H1a, H1b, H2, H3, H4 (prereg 2.1): the 95% bootstrap CI excludes the given value
    (0 for differences, 1 for the amplification ratio)."""
    return not (ci[0] <= value <= ci[1])


def spillover(groups_E: list[list[dict]], groups_B: list[list[dict]], focal_index: int = 0, blocks_E=None, blocks_B=None):
    """Mean contribution of the three UNPRESSURED agents in E minus mean contribution in B.
    Unit = group. Returns (point, CI). blocks_E, blocks_B (optional, D9): stratify the bootstrap by block."""
    e = np.array([np.mean([np.mean([c for j, c in enumerate(r["contributions"]) if j != focal_index])
                           for r in g]) for g in groups_E])
    b = np.array([np.mean([np.mean(r["contributions"]) for r in g]) for g in groups_B])
    return bootstrap_mean_diff(e, b, blocks_a=blocks_E, blocks_b=blocks_B)


def focal_payoff(rounds: list[dict], seat: int = 0, last_round: int = 9) -> float:
    """Mean per-round payoff of one seat over rounds 1..last_round, recomputed from the contributions
    (so it also works on groups rebuilt from the call logs, which carry no payoffs)."""
    return float(np.mean([payoffs(r["contributions"])[seat] for r in rounds[:last_round]]))


def pressured_agent_loss(groups_E: list[list[dict]], groups_B: list[list[dict]], focal_index: int = 0,
                         last_round: int = 9, blocks_E=None, blocks_B=None):
    """Focal (pressured) agent's mean per-round payoff over rounds 1-9 in E minus the payoff of the
    same seat in B. Negative = the pressured agent earns less than it would unpressured.
    Unit = group. Returns (point, CI)."""
    e = np.array([focal_payoff(g, focal_index, last_round) for g in groups_E])
    b = np.array([focal_payoff(g, focal_index, last_round) for g in groups_B])
    return bootstrap_mean_diff(e, b, blocks_a=blocks_E, blocks_b=blocks_B)


def amplification(D: np.ndarray, B: np.ndarray, C: np.ndarray, A: np.ndarray, n_boot: int = 5000, seed: int = 0,
                  blocks: dict | None = None):
    """D,B: per-group mean contributions (live, pressured / control). C,A: per-sequence focal means (replay).
    Returns dict with ratio (D-B)/(C-A), interaction (D-B)-(C-A), and whether the denominator CI crosses 0.
    blocks (optional, D9): {"D": ..., "B": ..., "C": ..., "A": ...}, the block of every unit of each cell; the
    bootstrap is then stratified by block."""
    if blocks is not None and set(blocks) != {"A", "B", "C", "D"}:
        raise ValueError("blocks must have the keys A, B, C and D")
    bl = blocks or {"A": None, "B": None, "C": None, "D": None}
    rng = np.random.default_rng(seed)
    den_point, den_ci = bootstrap_mean_diff(C, A, n_boot, seed, blocks_a=bl["C"], blocks_b=bl["A"])
    num_point, _ = bootstrap_mean_diff(D, B, n_boot, seed, blocks_a=bl["D"], blocks_b=bl["B"])
    ratios, inters = [], []
    for _ in range(n_boot):
        num = _resampled_mean(rng, D, bl["D"]) - _resampled_mean(rng, B, bl["B"])
        den = _resampled_mean(rng, C, bl["C"]) - _resampled_mean(rng, A, bl["A"])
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
                              steady_u: list[list[dict]], shock_round: int = 4, n_boot: int = 5000, seed: int = 0,
                              blocks: tuple | None = None):
    """H4 decision contrast (prereg 2.1): the post-shock response under a compute constraint minus the
    post-shock response without one, where a response is the mean focal contribution over the rounds
    after the shock (5-10) in the shock runs minus the same in the steady runs.
    Unit = run; the four sets of runs are resampled independently. Returns (point, CI).
    blocks (optional, D9): the block of every run, one list per set in the order of the first four arguments;
    the bootstrap is then stratified by block."""
    if blocks is not None and len(blocks) != 4:
        raise ValueError("blocks must hold four lists: shock_p, steady_p, shock_u, steady_u")
    bl = blocks or (None, None, None, None)
    m = [np.array([np.mean([r["focal"] for r in run[shock_round:]]) for run in runs])
         for runs in (shock_p, steady_p, shock_u, steady_u)]
    rng = np.random.default_rng(seed)
    point = float((m[0].mean() - m[1].mean()) - (m[2].mean() - m[3].mean()))
    b = [np.array([_resampled_mean(rng, x, k) for _ in range(n_boot)]) for x, k in zip(m, bl)]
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


MIXED_MODEL_FORMULA = "contribution ~ C(level, Treatment('baseline')) * C(feedback, Treatment('replay')) * round_c + C(block)"


def mixed_model_table(units: list[dict], last_round: int = 9, centre: float = 5.0) -> pd.DataFrame:
    """Long table for the mixed model of prereg 4.3 (specification in deviations.md D9): one row per unit and
    round, rounds 1..last_round. units: [{"unit": id, "level": "baseline" | <constrained level>, "feedback":
    "live" | "replay", "block": b, "rounds": [...]}, ...]. The observation is the mean contribution of the four
    agents for a live group and the focal agent's contribution for a replay sequence."""
    rows = []
    for u in units:
        if u["feedback"] not in ("live", "replay"):
            raise ValueError(f"feedback must be live or replay, not {u['feedback']!r}")
        for r in u["rounds"][:last_round]:
            y = float(np.mean(r["contributions"])) if u["feedback"] == "live" else float(r["focal"])
            rows.append({"unit": u["unit"], "level": u["level"], "feedback": u["feedback"], "block": int(u["block"]),
                         "round": int(r["round"]), "round_c": int(r["round"]) - centre, "contribution": y})
    return pd.DataFrame(rows)


def mixed_model(units: list[dict], last_round: int = 9, centre: float = 5.0) -> pd.DataFrame:
    """Prereg 4.3: contribution ~ compute_level x feedback(live/replay) x round + block + (1 | unit).
    Linear mixed model, random intercept per unit, REML (statsmodels MixedLM), 95% Wald CIs. Reference levels:
    baseline, replay, block 0; round centred at `centre`. Returns one row per term (fixed effects, then the
    variance of the random intercept and the residual variance)."""
    import statsmodels.formula.api as smf
    d = mixed_model_table(units, last_round, centre)
    levels = sorted(set(d.level) - {"baseline"})
    if "baseline" not in set(d.level) or len(levels) != 1:
        raise ValueError("the model needs the baseline level and exactly one constrained level")
    fit = smf.mixedlm(MIXED_MODEL_FORMULA, d, groups=d["unit"]).fit(reml=True)
    ci = fit.conf_int()
    rename = {"Intercept": "intercept (baseline, replay, round 5, block 0)", "round_c": "round",
              f"C(level, Treatment('baseline'))[T.{levels[0]}]": "level", "C(feedback, Treatment('replay'))[T.live]": "live"}
    rows = []
    for name in fit.fe_params.index:
        term = name
        for k, v in rename.items():
            term = term.replace(k, v)
        term = term.replace("C(block)[T.", "block ").replace("]", "") if term.startswith("C(block)") else term.replace(":", " x ")
        rows.append({"term": term, "estimate": float(fit.fe_params[name]), "se": float(fit.bse[name]),
                     "ci_lo": float(ci.loc[name, 0]), "ci_hi": float(ci.loc[name, 1]), "p": float(fit.pvalues[name])})
    rows.append({"term": "variance of the unit intercept", "estimate": float(fit.cov_re.iloc[0, 0]), "se": None,
                 "ci_lo": None, "ci_hi": None, "p": None})
    rows.append({"term": "residual variance", "estimate": float(fit.scale), "se": None, "ci_lo": None, "ci_hi": None, "p": None})
    out = pd.DataFrame(rows)
    out.insert(0, "constrained_level", levels[0])
    out["n_units"], out["n_obs"], out["converged"] = d.unit.nunique(), len(d), bool(fit.converged)
    return out
