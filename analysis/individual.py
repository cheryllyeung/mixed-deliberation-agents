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
ALPHA = 0.05
# Which criterion decides the verdict for a channel (prereg 2.1). The other one is reported alongside only.
DECIDED_BY = {"compute": "ci", "urgency": "holm", "stakes": "none (exploratory)", "rrr": "none (comparison)"}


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


# Sensitivity analysis (a) of deviations.md D4: the 3 blocks of Exp. 2 become 5 strata, because blocks 1 and 2
# were each interrupted and finished in a later pass. Order = order in time.
D4_STRATA = ("0", "1_before", "1_after", "2_before", "2_after")
# (block label, pass index) -> stratum. A pass is one run of the driver, identified by pass_started_ts
# (index = rank among the distinct values, earliest first). Block 0 units retried in the second pass
# (11 gpt-oss units, D3) stay in the block 0 stratum; sensitivity analysis (c) handles them.
_D4_MAP = {(0, 0): "0", (0, 1): "0", (1, 0): "1_before", (1, 1): "1_after", (2, 1): "2_before", (2, 2): "2_after"}


def d4_strata(results: list[dict]) -> list[str]:
    """Stratum (one of D4_STRATA) of each driver result record, in input order.

    Defined by the block label and the pass, read from pass_started_ts. The resumed flag is not used:
    it is true in the second and in the third pass alike, so it cannot separate the two stretches of block 2.
    Raises if a record has no pass_started_ts, if there are not exactly three passes, or if a record
    combines a block and a pass that D4 does not describe."""
    missing = [r.get("unit_id") for r in results if r.get("pass_started_ts") is None]
    if missing:
        raise ValueError(f"{len(missing)} records have no pass_started_ts (first: {missing[0]!r})")
    passes = sorted({float(r["pass_started_ts"]) for r in results})
    if len(passes) != 3:
        raise ValueError(f"deviations.md D4 describes 3 passes; these records have {len(passes)}")
    out = []
    for r in results:
        key = (int(r["block"]), passes.index(float(r["pass_started_ts"])))
        if key not in _D4_MAP:
            raise ValueError(f"unit {r.get('unit_id')!r}: block {key[0]} in pass {key[1]} is not described in D4")
        out.append(_D4_MAP[key])
    return out


def retried_out_of_block(results: list[dict]) -> list[bool]:
    """True for a record of block 0 that was not run in the first pass (the 11 gpt-oss units of D3, which
    failed on HTTP 429 in block 0 and were completed in the second pass). Read from pass_started_ts; the
    resumed flag is not used. Raises if a record has no pass_started_ts."""
    missing = [r.get("unit_id") for r in results if r.get("pass_started_ts") is None]
    if missing:
        raise ValueError(f"{len(missing)} records have no pass_started_ts (first: {missing[0]!r})")
    first = min(float(r["pass_started_ts"]) for r in results) if results else None
    return [int(r["block"]) == 0 and float(r["pass_started_ts"]) != first for r in results]


# The sensitivity analyses of deviations.md D3 / D4 as keyword arguments of pressure_effects (and agent_table).
# None of them is the default: pressure_effects(results) is the pre-registered analysis.
SENSITIVITY = {
    "a": {"strata": "d4"},            # D4 (a): 5 strata in place of the 3 blocks
    "b": {"drop_blocks": (1,)},       # D3 (b): without block 1
    "c": {"drop_retried": True},      # D3 (c): without the block 0 units retried in the second pass (gpt-oss)
    "d": {"drop_blocks": (2,)},       # D4 (d): without block 2
}


def agent_table(results: list[dict], experiment: str = EXPERIMENT, strata: str | None = None,
                drop_blocks: tuple = (), drop_retried: bool = False) -> pd.DataFrame:
    """One row per valid agent from driver result records (results.jsonl). Raises if any record
    belongs to another experiment: contrasts never borrow a control from elsewhere.

    The defaults give the pre-registered table. The other arguments are the sensitivity analyses (SENSITIVITY):

    strata: None keeps `block` as the design block. "d4" replaces it by the index of the record's D4 stratum
    (0..4, see D4_STRATA), so that every estimator that stratifies on `block` uses the 5 strata; the design
    block is kept in `design_block` and the name in `stratum`.
    drop_blocks: design-block labels whose records are left out (D3 (b): (1,); D4 (d): (2,)).
    drop_retried: leave out the block 0 records run after the first pass (D3 (c), see retried_out_of_block).

    Strata and retried units are worked out on all the records passed in, before anything is dropped."""
    if strata not in (None, "d4"):
        raise ValueError(f"unknown strata {strata!r}; use None or 'd4'")
    drop_blocks = {int(b) for b in drop_blocks}
    unknown = drop_blocks - {int(r["block"]) for r in results}
    if unknown:
        raise ValueError(f"drop_blocks: no record has block {sorted(unknown)}")
    stratum_of = d4_strata(results) if strata == "d4" else None
    retried = retried_out_of_block(results) if drop_retried else None
    other = sorted({r.get("experiment") for r in results} - {experiment})
    if other:
        raise ValueError(f"records from {other} passed to the {experiment} analysis; "
                         f"contrasts use the {experiment} control cells only")
    rows = []
    for i, r in enumerate(results):
        if r["type"] not in ("sm", "oneshot") or not r.get("valid") or r.get("value") is None:
            continue
        if int(r["block"]) in drop_blocks or (retried is not None and retried[i]):
            continue
        row ={"model": r["model"], "label": r["label"], "block": int(r["block"]), "type": r["type"],
               "exploratory": bool(r.get("exploratory"))}
        if stratum_of is not None:
            row.update(design_block=row["block"], stratum=stratum_of[i], block=D4_STRATA.index(stratum_of[i]))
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


def pressure_effects(results: list[dict], n_boot: int = 5000, seed: int = 0, strata: str | None = None,
                     drop_blocks: tuple = (), drop_retried: bool = False) -> pd.DataFrame:
    """One row per model x treatment cell x outcome: treatment minus its own Exp. 2 control.

    pressure_effects(results) is the pre-registered analysis (all records, stratified on the 3 design
    blocks). The sensitivity analyses of deviations.md D3 / D4 use the same estimator with one option each,
    pressure_effects(results, **SENSITIVITY[key]):

      "a"  strata="d4"        the 5 strata of d4_strata; per_block is keyed by stratum index (D4_STRATA)
      "b"  drop_blocks=(1,)   without block 1
      "c"  drop_retried=True  without the block 0 units retried in the second pass (only gpt-oss has any)
      "d"  drop_blocks=(2,)   without block 2

    Columns: model, channel, label, control, outcome, n, n_control, diff, ci_lo, ci_hi (uncorrected 95%),
    p (regression with block), p_holm (urgency channel only: Holm over the six paraphrases within
    model and outcome), exploratory, per_block (the difference in each block), and the verdict fields:

      ci_excludes_0     True if the 95% bootstrap CI excludes 0. Decides H1a / H1b (compute channel).
      holm_p_below_05   True if the Holm-adjusted p is below 0.05; None outside the urgency channel.
                        Decides whether an urgency paraphrase "shows an effect" (H1c, see h1c_support).
      decided_by        "ci" | "holm" | "none (...)": which of the two is the verdict for this row.
      shows_effect      the verdict under decided_by; None where no confirmatory rule applies.
    """
    df = agent_table(results, strata=strata, drop_blocks=drop_blocks, drop_retried=drop_retried)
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
                                p=ols_condition_p(t, c, col), p_holm=np.nan, ci_excludes_0=not (lo <= 0.0 <= hi),
                                exploratory=channel == "stakes", per_block=per_block))
    res = pd.DataFrame(out)
    if len(res):
        fam = res[res.channel == "urgency"]
        for _, idx in fam.groupby(["model", "outcome"]).groups.items():
            res.loc[idx, "p_holm"] = holm(res.loc[idx, "p"].tolist())
        res["holm_p_below_05"] = pd.Series([bool(ph < ALPHA) if ch == "urgency" else None
                                            for ch, ph in zip(res.channel, res.p_holm)], dtype=object, index=res.index)
        res["decided_by"] = res.channel.map(DECIDED_BY)
        res["shows_effect"] = pd.Series([bool(ci) if d == "ci" else h if d == "holm" else None
                                         for d, ci, h in zip(res.decided_by, res.ci_excludes_0, res.holm_p_below_05)],
                                        dtype=object, index=res.index)
    return res


def h1c_support(effects: pd.DataFrame) -> pd.DataFrame:
    """H1c verdict per model x outcome x urgency level (low | high), from pressure_effects output:
    supported only if at least two of the three paraphrases at that level show an effect (Holm-adjusted
    p < 0.05) with the same sign. Otherwise it is reported as not paraphrase-robust."""
    u = effects[effects.channel == "urgency"].copy()
    u["level"] = u.label.str.split("_").str[1]
    rows = []
    for (model, outcome, level), g in u.groupby(["model", "outcome", "level"]):
        hit = g[g.holm_p_below_05.astype(bool)]
        pos, neg = int((hit["diff"] > 0).sum()), int((hit["diff"] < 0).sum())
        rows.append(dict(model=model, outcome=outcome, level=level, paraphrases=len(g), with_effect=len(hit),
                         positive=pos, negative=neg, h1c_supported=max(pos, neg) >= 2,
                         sign="+" if pos >= 2 else "-" if neg >= 2 else "none"))
    return pd.DataFrame(rows)
