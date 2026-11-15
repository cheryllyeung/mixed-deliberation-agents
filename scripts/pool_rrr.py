"""
Pool the 21 lab files of the Registered Replication Report of Rand, Greene & Nowak (2012)
(Bouwmeester et al., 2017) into one tidy CSV.

Usage:
    python scripts/pool_rrr.py --labs data/human/rrr_rand2012/labs --out data/splits/rrr_rand2012_pooled.csv

Column positions follow the original Rand_Analysis.R (1-based 18 = TP contribution,
22 = TP decision time, 24 = FD contribution, 28 = FD decision time), because one lab
(Paga) named the TP contribution column differently.

Checks against the paper (run with --check):
  - intent-to-treat sample, age 18-34, should be N = 3,596
  - compliance in TP should be about 34%, in FD about 92%
  - simple pooled TP-FD difference is around -1 pp (ITT) and about +9 pp (compliant only);
    the paper reports -0.37 and 10.37 using a random-effects meta-analysis across labs,
    so the raw pooled numbers will not match exactly.
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd


def load_lab(path: str) -> pd.DataFrame:
    lab = os.path.basename(path).split("_")[0]
    try:
        d = pd.read_csv(path, low_memory=False, encoding="utf-8")
    except UnicodeDecodeError:
        d = pd.read_csv(path, low_memory=False, encoding="latin-1")
    d = d.iloc[1:].reset_index(drop=True)  # drop Qualtrics' second header row
    num = lambda s: pd.to_numeric(s, errors="coerce")
    cols = list(d.columns)
    byname = lambda n: num(d[n]) if n in cols else pd.Series(np.nan, index=d.index)
    return pd.DataFrame({
        "lab": lab,
        "tp_c": num(d.iloc[:, 17]), "tp_t": num(d.iloc[:, 21]),
        "fd_c": num(d.iloc[:, 23]), "fd_t": num(d.iloc[:, 27]),
        "Un1": byname("Un1"), "Un2": byname("Un2"),
        "yearborn": byname("yearborn"), "gender": byname("gender"),
        "Mot": d["Mot"] if "Mot" in cols else np.nan,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    df = pd.concat([load_lab(f) for f in sorted(glob.glob(str(a.labs / "*_PAEX_Rand_Data.csv")))], ignore_index=True)
    df["condition"] = np.where(df.tp_c.notna(), "TP", np.where(df.fd_c.notna(), "FD", None))
    df = df[df.condition.notna()].copy()
    df["contribution_local"] = df.tp_c.fillna(df.fd_c)
    df["decision_time"] = df.tp_t.fillna(df.fd_t)
    endow = df.groupby("lab").contribution_local.max()  # each lab's endowment in local currency
    df["endowment"] = df.lab.map(endow)
    df["contribution_pct"] = 100 * df.contribution_local / df.endowment
    df["age"] = 2015 - (df.yearborn + 1919)
    df["comprehension_ok"] = (df.Un1 == 9) & (df.Un2 == 1)
    df["compliant"] = np.where(df.condition == "TP", df.decision_time <= 10, df.decision_time >= 10)

    out = df[["lab", "condition", "contribution_local", "endowment", "contribution_pct",
              "decision_time", "compliant", "comprehension_ok", "age", "gender", "Mot"]]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"saved {a.out} {out.shape}")

    if a.check:
        itt = df[(df.age >= 18) & (df.age <= 34)]
        m = itt.groupby("condition").contribution_pct.mean()
        print(f"ITT N={len(itt)}  TP={m['TP']:.2f}  FD={m['FD']:.2f}  diff={m['TP']-m['FD']:.2f} pp")
        co = itt[itt.compliant]
        m2 = co.groupby("condition").contribution_pct.mean()
        print(f"compliant-only N={len(co)}  TP={m2['TP']:.2f}  FD={m2['FD']:.2f}  diff={m2['TP']-m2['FD']:.2f} pp")
        print(f"compliance TP={itt[itt.condition=='TP'].compliant.mean():.3f}  FD={itt[itt.condition=='FD'].compliant.mean():.3f}")


if __name__ == "__main__":
    main()
