"""Individual-level pressure effects for Exp. 2 (prereg 4.1, 2.1).

Every contrast is taken inside Exp. 2, per model, against the control cell of its own channel:

    compute constraint   budget_moderate, budget_severe   vs  control   (control text, baseline level)
    textual urgency      urgency_low_1..3, urgency_high_1..3  vs  neutral
    stakes (exploratory) threat_1..3                       vs  neutral
    RRR one-shot         rrr_time_pressure                 vs  rrr_forced_delay

The control is always the Exp. 2 cell, run in the same blocks as the treatment cell. Records from any
other experiment (for example the Exp. 1 baseline cells) are refused, not silently pooled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .types import slope

EXPERIMENT = "exp2"


def control_label(label: str) -> tuple[str, str] | None:
    """Treatment cell label -> (channel, label of its control cell); None for a cell that is itself a control."""
    if label.startswith("budget_"):
        return "compute", "control"
    if label.startswith("urgency_"):
        return "urgency", "neutral"
    if label.startswith("threat_"):
        return "stakes", "neutral"
    if label == "rrr_time_pressure":
        return "rrr", "rrr_forced_delay"
    return None


def agent_table(results: list[dict], experiment: str = EXPERIMENT) -> pd.DataFrame:
    """One row per valid agent from driver result records (results.jsonl). Raises if any record
    belongs to another experiment: contrasts never borrow a control from elsewhere."""
    other = sorted({r.get("experiment") for r in results} - {experiment})
    if other:
        raise ValueError(f"records from {other} passed to the {experiment} analysis; "
                         f"contrasts use the {experiment} control cells only")
    rows = []
    for r in results:
        if r["type"] not in ("sm", "oneshot") or not r.get("valid") or r.get("value") is None:
            continue
        row = {"model": r["model"], "label": r["label"], "block": int(r["block"]), "type": r["type"],
               "exploratory": bool(r.get("exploratory"))}
        if r["type"] == "sm":
            u, schedule = r["value"]
            row.update(unconditional=float(u), slope=float(slope(schedule)))
        else:
            row.update(contribution=float(r["value"]))
        rows.append(row)
    return pd.DataFrame(rows)


def stratified_bootstrap_diff(t: pd.DataFrame, c: pd.DataFrame, col: str, n_boot: int = 5000, seed: int = 0):
    """mean(t) - mean(c) with a percentile 95% CI; agents are resampled within block."""
    rng = np.random.default_rng(seed)
    tb = [g[col].to_numpy() for _, g in t.groupby("block")]
    cb = [g[col].to_numpy() for _, g in c.groupby("block")]
    point = float(t[col].mean() - c[col].mean())
    boots = np.empty(n_boot)
    for i in range(n_boot):
        boots[i] = (np.concatenate([rng.choice(x, len(x)) for x in tb]).mean()
                    - np.concatenate([rng.choice(x, len(x)) for x in cb]).mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, (float(lo), float(hi))


def ols_condition_p(t: pd.DataFrame, c: pd.DataFrame, col: str) -> float:
    """Two-sided p for the condition coefficient in outcome ~ condition + block (block as fixed effect)."""
    d = pd.concat([t.assign(_treat=1.0), c.assign(_treat=0.0)])
    blocks = sorted(d.block.unique())
    X = np.column_stack([np.ones(len(d)), d._treat.to_numpy()] + [(d.block == b).to_numpy(float) for b in blocks[1:]])
    y = d[col].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = float(resid @ resid) / dof if dof > 0 else np.nan
    if not s2 > 0:
        return 1.0 if abs(beta[1]) < 1e-12 else 0.0     # no residual variance: identical or perfectly separated
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    return float(2 * stats.t.sf(abs(beta[1] / se), dof))


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m, order = len(pvalues), np.argsort(pvalues)
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj


def pressure_effects(results: list[dict], n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """One row per model x treatment cell x outcome: treatment minus its own Exp. 2 control.

    Columns: model, channel, label, control, outcome, n, n_control, diff, ci_lo, ci_hi (uncorrected 95%),
    p (regression with block), p_holm (urgency channel only: Holm over the six paraphrases within
    model and outcome), exploratory, per_block (the difference in each block).
    """
    df = agent_table(results)
    out = []
    for model, dm in df.groupby("model"):
        for label in sorted(dm.label.unique()):
            plan = control_label(label)
            if plan is None:
                continue
            channel, ctrl = plan
            t, c = dm[dm.label == label], dm[dm.label == ctrl]
            if c.empty:
                raise ValueError(f"{model}: cell {label!r} has no {ctrl!r} control cell in {EXPERIMENT}")
            if set(t.block) != set(c.block):
                raise ValueError(f"{model}: {label!r} and its control {ctrl!r} do not cover the same blocks")
            for col in (["contribution"] if channel == "rrr" else ["unconditional", "slope"]):
                point, (lo, hi) = stratified_bootstrap_diff(t, c, col, n_boot, seed)
                per_block = {int(b): float(t[t.block == b][col].mean() - c[c.block == b][col].mean())
                             for b in sorted(set(t.block))}
                out.append(dict(model=model, channel=channel, label=label, control=ctrl, outcome=col,
                                n=len(t), n_control=len(c), diff=point, ci_lo=lo, ci_hi=hi,
                                p=ols_condition_p(t, c, col), p_holm=np.nan,
                                exploratory=channel == "stakes", per_block=per_block))
    res = pd.DataFrame(out)
    if len(res):
        fam = res[res.channel == "urgency"]
        for _, idx in fam.groupby(["model", "outcome"]).groups.items():
            res.loc[idx, "p_holm"] = holm(res.loc[idx, "p"].tolist())
    return res
