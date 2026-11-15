"""
Split the two human PGG datasets into development and held-out test sets.

Usage:
    python split_human_data.py --herrmann PATH/HerrmannThoeniGaechterDATA.csv \
                               --fg PATH/figae_beliefs-contributions.dta \
                               --fg2 PATH/figae_fig2_data.dta \
                               --out data/splits --seed 2026

Rules (also written to prereg.md):
  - Herrmann et al. (2008): keep only N-experiment (no punishment) groups that
    played the N-experiment FIRST (secseq == 0). Split by GROUP, stratified by CITY,
    50/50. Every row of a group goes to the same split.
  - Fischbacher & Gaechter (2010): split by SUBJECT, 50/50, stratified by the
    paper's own type label (idtyp) so both halves have the same type mix.
  - The test files must not be opened before the freeze on 27 Nov 2026.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def split_herrmann(csv_path: Path, seed: int):
    # The CSV has three lines of notes before the header.
    df = pd.read_csv(csv_path, skiprows=3, low_memory=False)
    df = df[(df["p"] == "N-experiment") & (df["secseq"] == 0)].copy()

    # One row per sender-period-other; collapse to one row per subject-period,
    # keeping the three others' contributions as separate columns.
    df = df.sort_values(["groupid", "period", "subjectid"])
    df["other_idx"] = df.groupby(["subjectid", "period"]).cumcount() + 1
    wide = (
        df.pivot_table(
            index=["sessionid", "groupid", "subjectid", "city", "period",
                   "senderscontribution"],
            columns="other_idx",
            values="otherscontribution",
            aggfunc="first",
        )
        .reset_index()
    )
    wide.columns = [
        f"other{c}" if isinstance(c, (int, np.integer)) else c for c in wide.columns
    ]
    wide = wide.rename(columns={"senderscontribution": "contribution"})
    wide["others_mean"] = wide[["other1", "other2", "other3"]].mean(axis=1)

    # Stratified split by group within city.
    rng = np.random.default_rng(seed)
    groups = wide[["groupid", "city"]].drop_duplicates()
    dev_groups = []
    for city, g in groups.groupby("city"):
        ids = g["groupid"].to_numpy().copy()
        rng.shuffle(ids)
        n_dev = len(ids) // 2
        dev_groups.extend(ids[:n_dev].tolist())
    wide["split"] = np.where(wide["groupid"].isin(dev_groups), "dev", "test")
    return wide


def split_fg(dta_path: Path, dta2_path: Path, seed: int):
    d = pd.read_stata(dta_path)
    f2 = pd.read_stata(dta2_path).rename(columns={"subjid": "idsubj"})

    # One row per subject: unconditional contribution u, schedule b0..b20, type.
    sched_cols = [f"b{i}" for i in range(21)]
    subj = d.drop_duplicates("idsubj")[["idsubj", "idsess", "idtyp", "sequencePC", "u"] + sched_cols].copy()
    subj = subj.merge(f2[["idsubj", "pslope", "cslope", "paveragecontribution", "caveragecontribution"]],
                      on="idsubj", how="left")
    type_map = {1: "conditional_cooperator", 2: "free_rider", 3: "hump_shaped", 4: "other"}
    subj["type_label"] = subj["idtyp"].map(type_map)

    # Our own slope, to check against the paper's pslope.
    x = np.arange(21)
    B = subj[sched_cols].to_numpy(dtype=float)
    subj["slope_ours"] = [np.polyfit(x, row, 1)[0] for row in B]

    # Stratified split by type.
    rng = np.random.default_rng(seed)
    dev_ids = []
    for _, g in subj.groupby("idtyp"):
        ids = g["idsubj"].to_numpy().copy()
        rng.shuffle(ids)
        dev_ids.extend(ids[: len(ids) // 2].tolist())
    subj["split"] = np.where(subj["idsubj"].isin(dev_ids), "dev", "test")

    # Also the repeated-game rows (random re-matching; use only for individual
    # dynamics, not for group trajectories).
    rep = d[["idsubj", "idsess", "group", "period", "contribution", "belief", "otherscontrib"]].copy()
    rep = rep.merge(subj[["idsubj", "split"]], on="idsubj", how="left")
    return subj, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--herrmann", required=True, type=Path)
    ap.add_argument("--fg", required=True, type=Path)
    ap.add_argument("--fg2", required=True, type=Path)
    ap.add_argument("--out", default="data/splits", type=Path)
    ap.add_argument("--seed", default=2026, type=int)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    h = split_herrmann(args.herrmann, args.seed)
    fg_subj, fg_rep = split_fg(args.fg, args.fg2, args.seed)

    for name, frame in {
        "herrmann_N_dev": h[h.split == "dev"],
        "herrmann_N_test": h[h.split == "test"],
        "fg_subjects_dev": fg_subj[fg_subj.split == "dev"],
        "fg_subjects_test": fg_subj[fg_subj.split == "test"],
        "fg_repeated_dev": fg_rep[fg_rep.split == "dev"],
        "fg_repeated_test": fg_rep[fg_rep.split == "test"],
    }.items():
        frame.drop(columns="split").to_csv(args.out / f"{name}.csv", index=False)

    # Manifest: seed, counts, checksums, so the split is auditable.
    manifest = {
        "seed": args.seed,
        "herrmann": {
            "rule": "N-experiment only, secseq == 0, split by groupid stratified by city",
            "groups_dev": int(h[h.split == "dev"].groupid.nunique()),
            "groups_test": int(h[h.split == "test"].groupid.nunique()),
            "subjects_dev": int(h[h.split == "dev"].subjectid.nunique()),
            "subjects_test": int(h[h.split == "test"].subjectid.nunique()),
            "mean_contribution_by_period_dev": h[h.split == "dev"].groupby("period").contribution.mean().round(2).to_dict(),
            "mean_contribution_by_period_test": h[h.split == "test"].groupby("period").contribution.mean().round(2).to_dict(),
        },
        "fischbacher_gaechter": {
            "rule": "split by idsubj stratified by idtyp",
            "n_dev": int((fg_subj.split == "dev").sum()),
            "n_test": int((fg_subj.split == "test").sum()),
            "type_counts_dev": fg_subj[fg_subj.split == "dev"].type_label.value_counts().to_dict(),
            "type_counts_test": fg_subj[fg_subj.split == "test"].type_label.value_counts().to_dict(),
            "slope_check_max_abs_diff_vs_paper": float((fg_subj.slope_ours - fg_subj.pslope).abs().max()),
        },
        "input_sha256": {
            "herrmann_csv": sha256(args.herrmann),
            "fg_dta": sha256(args.fg),
            "fg2_dta": sha256(args.fg2),
        },
    }
    (args.out / "split_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(json.dumps(manifest, indent=2, default=str))


if __name__ == "__main__":
    main()
