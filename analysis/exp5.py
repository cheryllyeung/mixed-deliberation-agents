"""Exp. 5, incentive sensitivity (prereg_exp5.md; deviations.md D11). Not part of the analysis frozen on 24 Nov 2026.

Design: the strategy method at six pool multipliers, each at a model's baseline and constrained reasoning level.
The outcome is the unconditional contribution (0 to 20). x is the marginal return per point, multiplier / 4.

Per model and level:
    R      mean contribution at multiplier 4.8 minus mean contribution at multiplier 1.6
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

Only records with experiment = exp5 are accepted. Nothing here reads or changes an Exp. 1-3 result.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EXPERIMENT = "exp5"
LEVELS = ("baseline", "constrained")
MULTIPLIERS = (0.8, 1.2, 1.6, 2.4, 3.2, 4.8)
LOW, HIGH = 1.6, 4.8                      # R = mean at HIGH - mean at LOW
GROUP_SIZE = 4                            # marginal return per point = multiplier / GROUP_SIZE
SHARES = (0, 10, 20)
ALPHA = 0.05
HAIKU, GPT, QWEN = "anthropic/claude-haiku-4.5", "openai/gpt-oss-20b", "qwen/qwen3-14b"
CONFIRMATORY_MODELS = (HAIKU, QWEN)       # the Holm family: one test of dR per model
N_BOOT, SEED = 5000, 0


def marginal_return(multiplier: float) -> float:
    return round(float(multiplier) / GROUP_SIZE, 6)


def _multiplier(value) -> float:
    for m in MULTIPLIERS:
        if abs(float(value) - m) < 1e-9:
            return m
    raise ValueError(f"multiplier {value!r} is not part of the Exp. 5 design {MULTIPLIERS}")


def agent_table(results: list[dict]) -> pd.DataFrame:
    """One row per valid agent from driver result records. Raises if a record belongs to another experiment,
    is not a strategy-method record, or has a level or multiplier outside the design."""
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
        if not r.get("valid") or r.get("value") is None:
            continue
        u = float(r["value"][0])
        rows.append({"model": r["model"], "level": level, "multiplier": m, "marginal_return": marginal_return(m),
                     "block": int(r["block"]), "unconditional": u,
                     **{f"at_{s}": float(u == s) for s in SHARES}})
    return pd.DataFrame(rows, columns=["model", "level", "multiplier", "marginal_return", "block", "unconditional",
                                       *[f"at_{s}" for s in SHARES]])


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

def _r(means: dict, level: str):
    """R for one level; means may hold floats or arrays. None if a cell is missing."""
    if (level, HIGH) not in means or (level, LOW) not in means:
        return None
    return means[(level, HIGH)] - means[(level, LOW)]


def _slope(means: dict, n: dict, level: str):
    """Least-squares slope of the contribution on the marginal return over the agents of the six cells of a
    level. x is constant within a cell, so the slope is a function of the cell means and cell sizes.
    None unless all six cells are present."""
    if any((level, m) not in means for m in MULTIPLIERS):
        return None
    x = np.array([marginal_return(m) for m in MULTIPLIERS])
    w = np.array([n[(level, m)] for m in MULTIPLIERS], float)
    xc = x - (w * x).sum() / w.sum()
    return sum(w[i] * xc[i] * means[(level, m)] for i, m in enumerate(MULTIPLIERS)) / float((w * xc * xc).sum())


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


def cell_table(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """One row per model, level and multiplier: n, mean contribution and the shares at exactly 0, 10 and 20,
    each with its CI, and the mean in each block."""
    rows = []
    for model, d in sorted(df.groupby("model"), key=lambda kv: kv[0]):
        cols = ["unconditional"] + [f"at_{s}" for s in SHARES]
        point = {c: _cell_means(d, c) for c in cols}
        boots = {c: boot_cell_means(d, c, n_boot, seed) for c in cols}
        for key in sorted(point["unconditional"]):
            level, m = key
            cell = d[(d.level == level) & (d.multiplier == m)]
            row = {"model": model, "level": level, "multiplier": m, "marginal_return": marginal_return(m), "n": len(cell)}
            for c, name in zip(cols, ["mean"] + [f"share_{s}" for s in SHARES]):
                lo, hi = _ci(boots[c][key])
                row.update({name: point[c][key], f"{name}_ci_lo": lo, f"{name}_ci_hi": hi})
            row.update(_block_cols("mean", [float(g.unconditional.mean()) for _, g in sorted(cell.groupby("block"), key=lambda kv: kv[0])]))
            rows.append(row)
    return pd.DataFrame(rows)


def response_table(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """One row per model and level: R and the slope, each with CI, per-block values and their signs."""
    rows = []
    for model, d in sorted(df.groupby("model"), key=lambda kv: kv[0]):
        point, n, boots = _cell_means(d, "unconditional"), _cell_n(d), boot_cell_means(d, "unconditional", n_boot, seed)
        for level in LEVELS:
            if not any(k[0] == level for k in point):
                continue
            row = {"model": model, "level": level}
            for name, fn in (("r", lambda mm, nn, lv=level: _r(mm, lv)), ("slope", lambda mm, nn, lv=level: _slope(mm, nn, lv))):
                est, b = fn(point, n), fn(boots, n)
                lo, hi = _ci(b) if b is not None else (None, None)
                per = _per_block(d, fn)
                signs, same = _signs(per)
                row.update({name: None if est is None else float(est), f"{name}_ci_lo": lo, f"{name}_ci_hi": hi,
                            f"{name}_ci_excludes_0": None if est is None else bool(lo > 0 or hi < 0),
                            **_block_cols(name, per), f"{name}_block_signs": signs, f"{name}_same_sign_all_blocks": same})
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


def estimate(results: list[dict], n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """The three Exp. 5 tables from driver result records: {'cells', 'response', 'level_difference'}."""
    df = agent_table(results)
    return {"cells": cell_table(df, n_boot, seed), "response": response_table(df, n_boot, seed),
            "level_difference": level_difference_table(df, n_boot, seed)}
