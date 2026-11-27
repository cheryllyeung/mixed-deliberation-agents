"""Exp. 5, incentive sensitivity (prereg_exp5.md; deviations.md D11). Not part of the analysis frozen on 24 Nov 2026.

Design: the strategy method at six pool multipliers, each at a model's baseline and constrained reasoning level.
The outcome is the unconditional contribution (0 to 20). x is the marginal return per point, multiplier / 4.

Per model and level:
    R      mean contribution at multiplier 4.8 minus mean contribution at multiplier 1.6
    R_08   mean contribution at multiplier 0.8 minus mean contribution at multiplier 1.6 (secondary)
    slope  least-squares slope of the contribution on the marginal return, over the agents of all six cells
    shares of agents at exactly 0, 10 and 20, per multiplier
Per model:
    dR      R at the constrained level minus R at the baseline level
    dslope  slope at the constrained level minus slope at the baseline level

Every CI is a 95% percentile bootstrap CI: 5,000 resamples, seed 0, agents resampled within block and cell.
One set of resampled cell means is used for R, slope, dR and dslope of a model, so they are consistent.
The test of dR is the interaction in  contribution ~ level * (multiplier is 4.8) + block  on the four cells at
1.6 and 4.8; its p-values are Holm-adjusted over the confirmatory models (Haiku and Qwen), one test each.
Per-block values are point estimates within each design block.

Verdicts (prereg_exp5.md 4 and 5), for the confirmatory models only:
    H5a  R at the baseline level: its CI excludes 0 and lies above 0
    H5b  dR: its CI excludes 0 and lies below 0, and its Holm-adjusted p is below .05
    H5c  R at the constrained level: its CI lies inside [-2, +2]
The "default" reading is supported for a model only if all three hold. gpt-oss is secondary and gets no verdict.

Checks (prereg_exp5.md 5 and 6): data quality per cell, reasoning tokens per cell (manipulation check), and
comprehension accuracy per multiplier and configuration.

Exclusions (prereg_exp5.md 5): an agent with no valid answer after the retries of prereg 8; and, for the pinned
models (Qwen, gpt-oss), an agent whose answer came from a provider other than the pinned one. A cell with an
invalid rate above 5% is flagged; the slope is given with and without flagged cells. The H5 tests of a model are
exploratory if a configuration is below the comprehension gate, or the manipulation check fails, at 1.6 or 4.8.

Only records with experiment = exp5 are accepted. Nothing here reads or changes an Exp. 1-3 result.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .types import slope as schedule_slope

EXPERIMENT = "exp5"
HAIKU, GPT, QWEN = "anthropic/claude-haiku-4.5", "openai/gpt-oss-20b", "qwen/qwen3-14b"
LEVELS = ("baseline", "constrained")
MULTIPLIERS = (0.8, 1.2, 1.6, 2.4, 3.2, 4.8)
LOW, HIGH = 1.6, 4.8                      # R = mean at HIGH - mean at LOW
LOWEST = 0.8                              # R_08 = mean at LOWEST - mean at LOW (secondary)
H5C_BOUND = 2.0                           # H5c: the CI of R at the constrained level lies inside [-2, +2]
GATE = 0.90                               # comprehension gate, working mode (prereg 5)
GATE_PASSES, GATE_QUESTIONS = 10, 10      # the gate: 10 passes of the 10 questions per configuration, multiplier, mode
GATE_ANSWERS = GATE_PASSES * GATE_QUESTIONS
INVALID_FLAG = 0.05                       # a cell with an invalid rate above this is flagged (prereg 8)
PINNED = {GPT: "Darkbloom", QWEN: "DeepInfra"}       # prereg 3.2; Haiku is not pinned
# (model, reasoning_budget) -> (configuration, level), as in configs/exp5.yaml
CONFIGURATIONS = {(HAIKU, 8000): ("Haiku 8000", "baseline"), (HAIKU, 0): ("Haiku 0", "constrained"),
                  (GPT, "high"): ("gpt-oss high", "baseline"), (GPT, "medium"): ("gpt-oss medium", "constrained"),
                  (QWEN, None): ("Qwen reasoning on", "baseline"), (QWEN, 0): ("Qwen reasoning off", "constrained")}
GROUP_SIZE = 4                            # marginal return per point = multiplier / GROUP_SIZE
SHARES = (0, 10, 20)
ALPHA = 0.05
CONFIRMATORY_MODELS = (HAIKU, QWEN)       # the Holm family: one test of dR per model
N_BOOT, SEED = 5000, 0


def marginal_return(multiplier: float) -> float:
    return round(float(multiplier) / GROUP_SIZE, 6)


def _multiplier(value) -> float:
    for m in MULTIPLIERS:
        if abs(float(value) - m) < 1e-9:
            return m
    raise ValueError(f"multiplier {value!r} is not part of the Exp. 5 design {MULTIPLIERS}")


def off_pin_units(calls: list[dict]) -> set[str]:
    """unit_ids of the pinned models (Qwen, gpt-oss) whose answer came from another provider. The answer of a
    unit is its last decision call (a record with no `event`). Haiku is not pinned and is never in the set."""
    last = {}
    for c in calls:
        if c.get("event") or not c.get("unit_id"):
            continue
        last[c["unit_id"]] = c
    return {u for u, c in last.items() if PINNED.get(c.get("model")) and c.get("provider") != PINNED[c["model"]]}


def flagged_cells(results: list[dict]) -> set[tuple]:
    """{(model, level, multiplier)} of the cells whose invalid rate (agents with no valid answer after the
    retries of prereg 8 / units done) is above 5%."""
    done, bad = {}, {}
    for r in results:
        key = (r["model"], (r.get("levels") or {}).get("level"), _multiplier(r["multiplier"]))
        done[key] = done.get(key, 0) + 1
        bad[key] = bad.get(key, 0) + (not r.get("valid") or r.get("value") is None)
    return {k for k in done if bad[k] / done[k] > INVALID_FLAG}


def agent_table(results: list[dict], exclude: frozenset | set = frozenset()) -> pd.DataFrame:
    """One row per valid agent from driver result records. Raises if a record belongs to another experiment,
    is not a strategy-method record, or has a level or multiplier outside the design.
    exclude: unit_ids left out (see off_pin_units)."""
    other = sorted({str(r.get("experiment")) for r in results} - {EXPERIMENT})
    if other:
        raise ValueError(f"records from {other} passed to the {EXPERIMENT} analysis; Exp. 5 uses its own cells only")
    rows = []
    for r in results:
        if r.get("type") != "sm":
            raise ValueError(f"unit {r.get('unit_id')!r}: Exp. 5 has strategy-method cells only")
        level = (r.get("levels") or {}).get("level")
        if level not in LEVELS:
            raise ValueError(f"unit {r.get('unit_id')!r}: level {level!r} is not one of {LEVELS}")
        if r.get("multiplier") is None:
            raise ValueError(f"unit {r.get('unit_id')!r}: the record has no multiplier")
        m = _multiplier(r["multiplier"])
        if not r.get("valid") or r.get("value") is None or r.get("unit_id") in exclude:
            continue
        u = float(r["value"][0])
        rows.append({"model": r["model"], "level": level, "multiplier": m, "marginal_return": marginal_return(m),
                     "block": int(r["block"]), "unconditional": u, "cond_slope": float(schedule_slope(r["value"][1])),
                     **{f"at_{s}": float(u == s) for s in SHARES}})
    return pd.DataFrame(rows, columns=["model", "level", "multiplier", "marginal_return", "block", "unconditional",
                                       "cond_slope", *[f"at_{s}" for s in SHARES]])


# ------------------------------------------------------------------ cell means and their bootstrap

def _cell_means(df: pd.DataFrame, col: str) -> dict:
    return {k: float(g[col].mean()) for k, g in df.groupby(["level", "multiplier"])}


def _cell_n(df: pd.DataFrame) -> dict:
    return {k: len(g) for k, g in df.groupby(["level", "multiplier"])}


def boot_cell_means(df: pd.DataFrame, col: str, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """{(level, multiplier): array of n_boot resampled cell means} for one model. Agents are resampled with
    replacement within each block of each cell (block sizes kept). Cells and blocks are visited in sorted order
    with one generator, so the result depends only on the data, n_boot and seed."""
    rng = np.random.default_rng(seed)
    out = {}
    for key, cell in sorted(df.groupby(["level", "multiplier"]), key=lambda kv: kv[0]):
        total = np.zeros(n_boot)
        for _, g in sorted(cell.groupby("block"), key=lambda kv: kv[0]):
            x = g[col].to_numpy(float)
            total += x[rng.integers(0, len(x), size=(n_boot, len(x)))].sum(axis=1)
        out[key] = total / len(cell)
    return out


def _ci(boots: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


# ------------------------------------------------------------------ statistics as functions of cell means

def _r(means: dict, level: str, other: float = HIGH):
    """R for one level: mean at `other` minus mean at LOW; means may hold floats or arrays. None if a cell is missing."""
    if (level, other) not in means or (level, LOW) not in means:
        return None
    return means[(level, other)] - means[(level, LOW)]


def _slope(means: dict, n: dict, level: str, multipliers: tuple = MULTIPLIERS):
    """Least-squares slope of the contribution on the marginal return over the agents of the cells of a level
    at `multipliers` (default: all six). x is constant within a cell, so the slope is a function of the cell
    means and cell sizes. None unless every one of those cells is present and there are at least two."""
    if len(multipliers) < 2 or any((level, m) not in means for m in multipliers):
        return None
    x = np.array([marginal_return(m) for m in multipliers])
    w = np.array([n[(level, m)] for m in multipliers], float)
    xc = x - (w * x).sum() / w.sum()
    return sum(w[i] * xc[i] * means[(level, m)] for i, m in enumerate(multipliers)) / float((w * xc * xc).sum())


def _diff(a, b):
    return None if a is None or b is None else a - b


def _signs(values: list) -> tuple[str, bool]:
    """Signs of the per-block values as text ('+ + -'), and whether all are strictly the same sign."""
    if not values or any(v is None or np.isnan(v) for v in values):
        return "", False
    return " ".join("+" if v > 0 else "-" if v < 0 else "0" for v in values), bool(all(v > 0 for v in values) or all(v < 0 for v in values))


def _per_block(df: pd.DataFrame, fn) -> list:
    """fn(cell means, cell sizes) evaluated within each design block, blocks in sorted order."""
    out = []
    for _, g in sorted(df.groupby("block"), key=lambda kv: kv[0]):
        v = fn(_cell_means(g, "unconditional"), _cell_n(g))
        out.append(None if v is None else float(v))
    return out


def interaction_p(df: pd.DataFrame) -> float | None:
    """Two-sided p of the level x multiplier interaction in
        contribution ~ constrained + high + constrained:high + block   (block as fixed effect)
    on the agents of the four cells at multipliers LOW and HIGH. The interaction coefficient equals dR when
    the cells are balanced over blocks. None if a cell is missing."""
    d = df[df.multiplier.isin([LOW, HIGH])]
    if len(d.groupby(["level", "multiplier"])) != 4:
        return None
    c = (d.level == "constrained").to_numpy(float)
    h = (d.multiplier == HIGH).to_numpy(float)
    blocks = sorted(d.block.unique())
    X = np.column_stack([np.ones(len(d)), c, h, c * h] + [(d.block == b).to_numpy(float) for b in blocks[1:]])
    y = d.unconditional.to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = float(resid @ resid) / dof if dof > 0 else np.nan
    if not s2 > 1e-12:
        return 1.0 if abs(beta[3]) < 1e-9 else 0.0     # no residual variance: no difference, or an exact one
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[3, 3])
    return float(2 * stats.t.sf(abs(beta[3] / se), dof))


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m, order = len(pvalues), np.argsort(pvalues)
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj


# ------------------------------------------------------------------ tables

def _block_cols(name: str, values: list) -> dict:
    return {f"{name}_block{b}": v for b, v in enumerate(values)}


def cell_table(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED, flagged: set = frozenset(),
               comprehension: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per model, level and multiplier: n, mean contribution and the shares at exactly 0, 10 and 20,
    each with its CI, and the mean in each block. Marks: flag_invalid_over_5pct (see flagged_cells) and
    gate_working, the comprehension gate of the cell's configuration at its multiplier ('pass', 'fail',
    'incomplete' or 'not run')."""
    gate = {}
    if comprehension is not None and len(comprehension):
        w = comprehension[comprehension["mode"] == "working"]
        gate = {(r.model, r.level, r.multiplier): r.gate for r in w.itertuples()}
    rows = []
    for model, d in sorted(df.groupby("model"), key=lambda kv: kv[0]):
        cols = ["unconditional"] + [f"at_{s}" for s in SHARES] + ["cond_slope"]
        point = {c: _cell_means(d, c) for c in cols}
        boots = {c: boot_cell_means(d, c, n_boot, seed) for c in cols}
        for key in sorted(point["unconditional"]):
            level, m = key
            cell = d[(d.level == level) & (d.multiplier == m)]
            row = {"model": model, "level": level, "multiplier": m, "marginal_return": marginal_return(m), "n": len(cell)}
            for c, name in zip(cols, ["mean"] + [f"share_{s}" for s in SHARES] + ["cond_slope"]):
                lo, hi = _ci(boots[c][key])
                row.update({name: point[c][key], f"{name}_ci_lo": lo, f"{name}_ci_hi": hi})
            row.update(_block_cols("mean", [float(g.unconditional.mean()) for _, g in sorted(cell.groupby("block"), key=lambda kv: kv[0])]))
            row.update(flag_invalid_over_5pct=(model, level, m) in flagged, gate_working=gate.get((model, level, m), "not run"))
            rows.append(row)
    return pd.DataFrame(rows)


def response_table(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED, flagged: set = frozenset()) -> pd.DataFrame:
    """One row per model and level: R, the slope and R_08, each with CI, per-block values and their signs; and
    the slope without the cells flagged for an invalid rate above 5% (equal to the slope if none is flagged)."""
    rows = []
    for model, d in sorted(df.groupby("model"), key=lambda kv: kv[0]):
        point, n, boots = _cell_means(d, "unconditional"), _cell_n(d), boot_cell_means(d, "unconditional", n_boot, seed)
        for level in LEVELS:
            if not any(k[0] == level for k in point):
                continue
            row = {"model": model, "level": level}
            for name, fn in (("r", lambda mm, nn, lv=level: _r(mm, lv)), ("slope", lambda mm, nn, lv=level: _slope(mm, nn, lv)),
                             ("r_08", lambda mm, nn, lv=level: _r(mm, lv, LOWEST))):
                est, b = fn(point, n), fn(boots, n)
                lo, hi = _ci(b) if b is not None else (None, None)
                per = _per_block(d, fn)
                signs, same = _signs(per)
                row.update({name: None if est is None else float(est), f"{name}_ci_lo": lo, f"{name}_ci_hi": hi,
                            f"{name}_ci_excludes_0": None if est is None else bool(lo > 0 or hi < 0),
                            **_block_cols(name, per), f"{name}_block_signs": signs, f"{name}_same_sign_all_blocks": same})
            out = sorted(m for (mod, lv, m) in flagged if mod == model and lv == level)
            kept = tuple(m for m in MULTIPLIERS if m not in out)
            est, b = _slope(point, n, level, kept), _slope(boots, n, level, kept)
            lo, hi = _ci(b) if b is not None else (None, None)
            row.update(flagged_multipliers=" ".join(str(m) for m in out), slope_without_flagged=None if est is None else float(est),
                       slope_without_flagged_ci_lo=lo, slope_without_flagged_ci_hi=hi)
            rows.append(row)
    return pd.DataFrame(rows)


def level_difference_table(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """One row per model: dR and dslope (constrained minus baseline) with CIs, per-block values and signs, the
    p of the interaction test of dR, and its Holm-adjusted value over CONFIRMATORY_MODELS."""
    rows = []
    for model, d in sorted(df.groupby("model"), key=lambda kv: kv[0]):
        point, n, boots = _cell_means(d, "unconditional"), _cell_n(d), boot_cell_means(d, "unconditional", n_boot, seed)
        row = {"model": model, "role": "confirmatory" if model in CONFIRMATORY_MODELS else "secondary"}
        fns = {"d_r": lambda mm, nn: _diff(_r(mm, "constrained"), _r(mm, "baseline")),
               "d_slope": lambda mm, nn: _diff(_slope(mm, nn, "constrained"), _slope(mm, nn, "baseline"))}
        for name, fn in fns.items():
            est, b = fn(point, n), fn(boots, n)
            lo, hi = _ci(b) if b is not None else (None, None)
            per = _per_block(d, fn)
            signs, same = _signs(per)
            row.update({name: None if est is None else float(est), f"{name}_ci_lo": lo, f"{name}_ci_hi": hi,
                        f"{name}_ci_excludes_0": None if est is None else bool(lo > 0 or hi < 0),
                        **_block_cols(name, per), f"{name}_block_signs": signs, f"{name}_same_sign_all_blocks": same})
        row["d_r_p"] = interaction_p(d)
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["d_r_p_holm"] = None
    family = out[(out.role == "confirmatory") & out.d_r_p.notna()]
    for i, p in zip(family.index, holm(family.d_r_p.tolist())):
        out.loc[i, "d_r_p_holm"] = p
    out["d_r_holm_p_below_05"] = [None if p is None else bool(p < ALPHA) for p in out.d_r_p_holm]
    out["holm_family_size"] = [len(family) if r == "confirmatory" else None for r in out.role]
    return out


def gate_status(comprehension: pd.DataFrame | None) -> dict:
    """{model: status} for the H5 tests, from the comprehension table (prereg_exp5.md 6):
    'confirmatory' if both configurations of the model pass the gate (working mode, at least GATE) at 1.6 and at
    4.8; 'exploratory (gate below 0.90 at ...)' if one is below; 'gate not run at ...' if a gate result is missing."""
    out = {}
    for model in CONFIRMATORY_MODELS:
        missing, below = [], []
        for m in (LOW, HIGH):
            for level in LEVELS:
                row = None if comprehension is None or comprehension.empty else comprehension[
                    (comprehension.model == model) & (comprehension.level == level) & (comprehension.multiplier == m)
                    & (comprehension["mode"] == "working")]
                if row is None or row.empty:
                    missing.append(f"{m} {level}")
                elif row.iloc[0].gate == "incomplete":
                    missing.append(f"{m} {level} (incomplete)")
                elif not row.iloc[0].accuracy >= GATE:
                    below.append(f"{m} {level}")
        out[model] = (f"exploratory (gate below {GATE:.2f} at {', '.join(below)})" if below
                      else f"gate not run at {', '.join(missing)}" if missing else "confirmatory")
    return out


def manipulation_status(manipulation_check: pd.DataFrame | None) -> dict:
    """{model: 'pass' | 'fail at <multipliers>' | 'not run at <multipliers>'} for the confirmatory models, from the
    second table of token_tables, at multipliers 1.6 and 4.8 (prereg_exp5.md 6)."""
    out = {}
    for model in CONFIRMATORY_MODELS:
        failed, missing = [], []
        for m in (LOW, HIGH):
            row = None if manipulation_check is None or manipulation_check.empty else manipulation_check[
                (manipulation_check.model == model) & (manipulation_check.multiplier == m)]
            if row is None or row.empty:
                missing.append(str(m))
            elif row.iloc[0].result != "pass":
                failed.append(str(m))
        out[model] = f"fail at {', '.join(failed)}" if failed else f"not run at {', '.join(missing)}" if missing else "pass"
    return out


def test_status(model: str, comprehension: pd.DataFrame | None, manipulation_check: pd.DataFrame | None) -> str:
    """Status of the H5 tests of a confirmatory model (prereg_exp5.md 6): 'exploratory (...)' if a configuration is
    below the comprehension gate, or the manipulation check fails, at 1.6 or 4.8; 'not established: ...' if neither
    is the case but a gate or the check has not been run; otherwise 'confirmatory'."""
    gate, check = gate_status(comprehension)[model], manipulation_status(manipulation_check)[model]
    reasons, pending = [], []
    if gate.startswith("exploratory ("):
        reasons.append(gate[len("exploratory ("):-1])
    elif gate != "confirmatory":
        pending.append(gate)
    if check.startswith("fail"):
        reasons.append(f"manipulation check failed at {check[len('fail at '):]}")
    elif check != "pass":
        pending.append(f"manipulation check {check}")
    if reasons:
        return f"exploratory ({'; '.join(reasons)})"
    return f"not established: {'; '.join(pending)}" if pending else "confirmatory"


test_status.__test__ = False          # not a pytest test


def verdict_table(response: pd.DataFrame, level_difference: pd.DataFrame, comprehension: pd.DataFrame | None = None,
                  manipulation_check: pd.DataFrame | None = None, flagged: set = frozenset()) -> pd.DataFrame:
    """One row per model: the three estimates with their CIs and, for the confirmatory models, the verdicts on
    H5a, H5b and H5c, whether all three hold, the status of the tests (test_status), and the flagged cells among
    the four the tests use (1.6 and 4.8 at both levels; see flagged_cells).
    A secondary model (gpt-oss) gets the estimates and no verdict."""
    if response.empty or level_difference.empty:
        return pd.DataFrame()
    resp = response.set_index(["model", "level"])
    rows = []
    for _, d in level_difference.iterrows():
        model, conf = d.model, d.role == "confirmatory"
        b = resp.loc[(model, "baseline")] if (model, "baseline") in resp.index else None
        c = resp.loc[(model, "constrained")] if (model, "constrained") in resp.index else None
        have = lambda x: x is not None and x.r is not None and not pd.isna(x.r)  # noqa: E731
        row = {"model": model, "role": d.role,
               "h5a_r_baseline": b.r if have(b) else None, "h5a_ci_lo": b.r_ci_lo if have(b) else None,
               "h5a_ci_hi": b.r_ci_hi if have(b) else None, "h5a_block_signs": b.r_block_signs if have(b) else "",
               "h5b_d_r": d.d_r, "h5b_ci_lo": d.d_r_ci_lo, "h5b_ci_hi": d.d_r_ci_hi, "h5b_p": d.d_r_p,
               "h5b_p_holm": d.d_r_p_holm, "h5b_block_signs": d.d_r_block_signs,
               "h5c_r_constrained": c.r if have(c) else None, "h5c_ci_lo": c.r_ci_lo if have(c) else None,
               "h5c_ci_hi": c.r_ci_hi if have(c) else None, "h5c_block_signs": c.r_block_signs if have(c) else "",
               "h5c_bound": H5C_BOUND,
               "flagged_cells_1_6_or_4_8": "; ".join(f"{m} {lv}" for m in (LOW, HIGH) for lv in LEVELS if (model, lv, m) in flagged)}
        complete = conf and have(b) and have(c) and d.d_r is not None and not pd.isna(d.d_r) and d.d_r_p_holm is not None
        if complete:
            a_ok = bool(b.r_ci_lo > 0)
            b_ok = bool(d.d_r_ci_hi < 0 and d.d_r_p_holm < ALPHA)
            c_ok = bool(c.r_ci_lo >= -H5C_BOUND and c.r_ci_hi <= H5C_BOUND)
            row.update(h5a_supported=a_ok, h5b_supported=b_ok, h5c_supported=c_ok, all_three_hold=a_ok and b_ok and c_ok,
                       constrained_r_ci_above_0=bool(c.r_ci_lo > 0), status=test_status(model, comprehension, manipulation_check))
        else:
            row.update(h5a_supported=None, h5b_supported=None, h5c_supported=None, all_three_hold=None,
                       constrained_r_ci_above_0=None,
                       status="secondary: no verdict" if not conf else "not estimable: a cell is missing")
        rows.append(row)
    return pd.DataFrame(rows)


def estimate(results: list[dict], n_boot: int = N_BOOT, seed: int = SEED, comprehension: pd.DataFrame | None = None,
             calls: list[dict] | None = None) -> dict[str, pd.DataFrame]:
    """The Exp. 5 tables from driver result records: {'cells', 'response', 'level_difference', 'verdicts'}, and
    with calls also {'reasoning_tokens', 'manipulation_check'}.

    calls: the call records of the run. With them, agents of the pinned models whose answer came from another
    provider are excluded (off_pin_units), and the manipulation check is computed and enters the status of the
    H5 tests. comprehension: the table of comprehension_table; it marks the cells and enters the status."""
    excluded = off_pin_units(calls) if calls is not None else set()
    flagged = flagged_cells(results)
    df = agent_table(results, exclude=excluded)
    t = {"cells": cell_table(df, n_boot, seed, flagged, comprehension), "response": response_table(df, n_boot, seed, flagged),
         "level_difference": level_difference_table(df, n_boot, seed)}
    check = None
    if calls is not None:
        t["reasoning_tokens"], check = token_tables(calls, n_boot, seed)
        t["manipulation_check"] = check
    t["verdicts"] = verdict_table(t["response"], t["level_difference"], comprehension, check, flagged)
    return t


# ------------------------------------------------------------------ checks: data quality, tokens, comprehension

def _label_parts(label: str) -> tuple[float, str]:
    """'mult_0.8_constrained' -> (0.8, 'constrained'), the cell labels of configs/exp5.yaml."""
    head, m, level = label.split("_")
    if head != "mult" or level not in LEVELS:
        raise ValueError(f"cell label {label!r} is not an Exp. 5 label")
    return _multiplier(m), level


def boot_mean(x, blocks, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    """Mean with a 95% percentile CI; values resampled within block. Returns (mean, lo, hi)."""
    x, blocks = np.asarray(x, float), np.asarray(blocks)
    rng, total = np.random.default_rng(seed), np.zeros(n_boot)
    for b in sorted(set(blocks.tolist())):
        xb = x[blocks == b]
        total += xb[rng.integers(0, len(xb), size=(n_boot, len(xb)))].sum(axis=1)
    lo, hi = np.percentile(total / len(x), [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def data_quality(results: list[dict], calls: list[dict], planned: dict) -> pd.DataFrame:
    """One row per model and cell, like section a of RESULTS.md. planned: {(model, label): units planned}.
    calls: call records (decision calls have no `event`; failed HTTP attempts have one).
    Invalid rate = agents excluded as invalid after the retries of prereg 8 / units done. An agent of a pinned
    model whose answer came from another provider is excluded too and counted in its own column; it does not
    enter the invalid rate."""
    rows, off_pin = [], off_pin_units(calls)
    for (model, label), n_plan in sorted(planned.items()):
        m, level = _label_parts(label)
        R = [r for r in results if r["model"] == model and r["label"] == label]
        C = [c for c in calls if c.get("unit_id") and c["unit_id"].split("|")[:2] == [model, label]]
        dec = [c for c in C if not c.get("event")]
        events = pd.Series([c["event"] for c in C if c.get("event")]).value_counts().to_dict() if C else {}
        excluded = sum(not r.get("valid") for r in R)
        off = sum(bool(r.get("valid")) and r["unit_id"] in off_pin for r in R)
        rate = excluded / len(R) if R else None
        prov = pd.Series([str(c.get("provider")) for c in dec]).value_counts().to_dict() if dec else {}
        pin = PINNED.get(model)
        rows.append(dict(
            model=model, cell=label, level=level, multiplier=m, units_planned=n_plan, units_done=len(R),
            units_valid=len(R) - excluded, agents_excluded_invalid=excluded, agents_excluded_other_provider=off,
            units_analysed=len(R) - excluded - off, decision_calls=len(dec),
            calls_parse_failed=sum(bool(c.get("parse_failed")) for c in dec), invalid_rate=rate,
            flag_invalid_over_5pct=None if rate is None else bool(rate > INVALID_FLAG),
            providers="; ".join(f"{k} {v}" for k, v in sorted(prov.items())), pinned_provider=pin or "not pinned",
            calls_from_other_provider=sum(c.get("provider") != pin for c in dec) if pin else 0,
            units_resumed_pass=sum(bool(r.get("resumed")) for r in R),
            failed_attempts="; ".join(f"{k} {v}" for k, v in sorted(events.items()) if k.startswith("attempt_"))))
    return pd.DataFrame(rows)


def token_tables(calls: list[dict], n_boot: int = N_BOOT, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Manipulation check (prereg_exp5.md 6). First table: mean reasoning tokens per decision call by model,
    level and multiplier, with CI. Second: per model and multiplier, whether the constrained mean is below the
    baseline mean with non-overlapping 95% CIs. A call of a pinned model answered by another provider is left out."""
    rows = []
    for c in calls:
        if c.get("event") or not c.get("unit_id"):
            continue
        model, label, _ = c["unit_id"].split("|")
        if PINNED.get(model) and c.get("provider") != PINNED[model]:
            continue
        m, level = _label_parts(label)
        rows.append({"model": model, "level": level, "multiplier": m, "block": int(c["block"]),
                     "tok": float(c.get("reasoning_tokens") or 0)})
    d = pd.DataFrame(rows, columns=["model", "level", "multiplier", "block", "tok"])
    cells, checks = [], []
    for (model, level, m), g in d.groupby(["model", "level", "multiplier"], sort=True):
        mean, lo, hi = boot_mean(g.tok, g.block, n_boot, seed)
        cells.append(dict(model=model, level=level, multiplier=m, n_calls=len(g), reasoning_tokens_mean=mean, ci_lo=lo, ci_hi=hi))
    cells = pd.DataFrame(cells, columns=["model", "level", "multiplier", "n_calls", "reasoning_tokens_mean", "ci_lo", "ci_hi"])
    by = cells.set_index(["model", "level", "multiplier"])
    for model in sorted(set(cells.model)):
        for m in MULTIPLIERS:
            if (model, "baseline", m) not in by.index or (model, "constrained", m) not in by.index:
                continue
            b, c = by.loc[(model, "baseline", m)], by.loc[(model, "constrained", m)]
            below, apart = bool(c.reasoning_tokens_mean < b.reasoning_tokens_mean), bool(c.ci_hi < b.ci_lo)
            checks.append(dict(model=model, multiplier=m, baseline_mean=b.reasoning_tokens_mean, baseline_ci_lo=b.ci_lo,
                               baseline_ci_hi=b.ci_hi, constrained_mean=c.reasoning_tokens_mean, constrained_ci_lo=c.ci_lo,
                               constrained_ci_hi=c.ci_hi, constrained_below_baseline=below, cis_do_not_overlap=apart,
                               result="pass" if below and apart else "fail"))
    return cells, pd.DataFrame(checks)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def comprehension_table(records: list[dict], expected_n: int = GATE_ANSWERS) -> pd.DataFrame:
    """Comprehension accuracy per model, configuration, multiplier and mode from gate records (the log lines of
    `scripts/pilot.py comprehension`). Each record needs model, reasoning_budget, mode, correct, parsed and
    multiplier; the caller selects the records. Working mode defines the gate (at least GATE); direct mode is the
    output mode of the experiments and has no threshold. An answer with no parseable value counts as wrong.

    A gate is one run of expected_n answers (10 passes of the 10 questions). A cell with fewer answers is
    'incomplete' and has no gate result. Answers are never pooled across runs: a cell with more than expected_n
    answers, or with the same pass and question twice, raises."""
    rows = []
    for r in records:
        key = (r["model"], r["reasoning_budget"])
        if key not in CONFIGURATIONS:
            raise ValueError(f"comprehension record for {key}: not a configuration of Exp. 5")
        if r["mode"] not in ("working", "direct"):
            raise ValueError(f"comprehension record with mode {r['mode']!r}")
        name, level = CONFIGURATIONS[key]
        rows.append({"model": r["model"], "configuration": name, "level": level, "multiplier": _multiplier(r["multiplier"]),
                     "mode": r["mode"], "correct": bool(r["correct"]), "unparseable": r.get("parsed") is None,
                     "provider": str(r.get("provider")), "item": (r.get("seed"), r.get("question_id"))})
    cols = ["model", "configuration", "level", "multiplier", "mode", "role", "n", "correct", "unparseable", "accuracy",
            "ci_lo", "ci_hi", "complete", "gate", "providers"]
    if not rows:
        return pd.DataFrame(columns=cols)
    d, out = pd.DataFrame(rows), []
    order = {name: i for i, (name, _) in enumerate(CONFIGURATIONS.values())}
    for (model, name, level, m, mode), g in d.groupby(["model", "configuration", "level", "multiplier", "mode"], sort=False):
        k, n = int(g.correct.sum()), len(g)
        items = [i for i in g["item"] if i != (None, None)]
        if n > expected_n or len(items) != len(set(items)):
            raise ValueError(f"comprehension gate, {name} at {m}, {mode}: {n} answers ({len(items) - len(set(items))} repeated "
                             f"pass and question); a gate is one run of {expected_n} answers and runs are never pooled")
        complete = n == expected_n
        lo, hi = wilson(k, n)
        out.append(dict(model=model, configuration=name, level=level, multiplier=m, mode=mode,
                        role="defines the gate" if mode == "working" else "output mode of the experiments; descriptor",
                        n=n, correct=k, unparseable=int(g.unparseable.sum()), accuracy=k / n, ci_lo=lo, ci_hi=hi,
                        complete=complete,
                        gate=(("pass" if k / n >= GATE else "fail") if complete else "incomplete") if mode == "working" else "",
                        providers="; ".join(f"{p} {c}" for p, c in sorted(g.provider.value_counts().items()))))
    out = pd.DataFrame(out, columns=cols)
    out["_o"] = out.configuration.map(order)
    out["_m"] = out["mode"].map({"working": 0, "direct": 1})
    return out.sort_values(["multiplier", "_o", "_m"]).drop(columns=["_o", "_m"]).reset_index(drop=True)
