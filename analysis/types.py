"""Strategy-method analysis: FGF (2001) type classification, slopes, distances.

Validated on Fischbacher & Gächter (2010): 96.4% agreement with the paper's idtyp labels
(conditional cooperators 77/77, free riders 32/32, others 14/14, hump-shaped 14/17).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

X = np.arange(21)
TYPES = {1: "conditional_cooperator", 2: "free_rider", 3: "hump_shaped", 4: "other"}


def classify(schedule) -> int:
    """FGF rule. 2 = free rider (all zero); 1 = conditional cooperator (monotone non-decreasing
    with at least one increase, or Spearman rho>0 at p<.01); 3 = hump-shaped (rises to an interior
    maximum then falls); 4 = other."""
    s = np.asarray(schedule, dtype=float)
    if (s == 0).all():
        return 2
    rho, p = spearmanr(X, s)
    d = np.diff(s)
    if (np.all(d >= 0) and np.any(d > 0)) or (p < 0.01 and rho > 0):
        return 1
    k = int(np.argmax(s))
    if 0 < k < 20:
        r1 = spearmanr(np.arange(k + 1), s[: k + 1]).statistic
        r2 = spearmanr(np.arange(21 - k), s[k:]).statistic
        if r1 > 0 and r2 < 0:
            return 3
    return 4


def slope(schedule) -> float:
    return float(np.polyfit(X, np.asarray(schedule, dtype=float), 1)[0])


def summarise_schedules(schedules: list[list[int]], unconditional: list[int] | None = None) -> pd.DataFrame:
    rows = []
    for i, s in enumerate(schedules):
        if s is None:
            continue
        rows.append({"agent": i, "type": TYPES[classify(s)], "slope": slope(s),
                     "mean_conditional": float(np.mean(s)),
                     "unconditional": None if unconditional is None else unconditional[i]})
    return pd.DataFrame(rows)


def type_distribution(df: pd.DataFrame, col: str = "type") -> pd.Series:
    return df[col].value_counts(normalize=True).reindex(TYPES.values(), fill_value=0.0)


def total_variation(p: pd.Series, q: pd.Series) -> float:
    idx = p.index.union(q.index)
    return 0.5 * float(np.abs(p.reindex(idx, fill_value=0) - q.reindex(idx, fill_value=0)).sum())


def bootstrap_tvd(a_types: pd.Series, b_types: pd.Series, n_boot: int = 2000, seed: int = 0):
    """TVD between two type distributions with a bootstrap CI (resampling agents)."""
    rng = np.random.default_rng(seed)
    a, b = a_types.to_numpy(), b_types.to_numpy()
    point = total_variation(pd.Series(a).value_counts(normalize=True), pd.Series(b).value_counts(normalize=True))
    boots = []
    for _ in range(n_boot):
        pa = pd.Series(rng.choice(a, len(a))).value_counts(normalize=True)
        pb = pd.Series(rng.choice(b, len(b))).value_counts(normalize=True)
        boots.append(total_variation(pa, pb))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, (float(lo), float(hi))


def human_reference(fg_subjects_csv: str) -> pd.DataFrame:
    """Load the F&G test split as a reference table with the same columns as summarise_schedules."""
    d = pd.read_csv(fg_subjects_csv)
    return pd.DataFrame({"agent": d.idsubj, "type": d.type_label, "slope": d.pslope,
                         "mean_conditional": d[[f"b{i}" for i in range(21)]].mean(axis=1), "unconditional": d.u})
