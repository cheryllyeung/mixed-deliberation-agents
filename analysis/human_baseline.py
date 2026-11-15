"""Human reference figures and numbers from the splits. Run once; outputs go to analysis/figures/.

    python analysis/human_baseline.py --split dev     # during development
    python analysis/human_baseline.py --split test    # only after the freeze
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.types import TYPES, classify  # noqa: E402

FIG = ROOT / "analysis" / "figures"


def main(split: str):
    FIG.mkdir(parents=True, exist_ok=True)
    out = {}

    # --- Fischbacher & Gächter: types and slopes
    fg = pd.read_csv(ROOT / f"data/splits/fg_subjects_{split}.csv")
    dist = fg.type_label.value_counts(normalize=True).reindex(TYPES.values(), fill_value=0)
    out["fg_type_distribution"] = dist.round(3).to_dict()
    out["fg_unconditional_mean"] = round(float(fg.u.mean()), 2)
    out["fg_slope_median"] = round(float(fg.pslope.median()), 3)
    out["fg_slope_mean"] = round(float(fg.pslope.mean()), 3)
    out["fg_n"] = int(len(fg))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].bar(range(4), dist.values, color="#999")
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels([t.replace("_", "\n") for t in dist.index], fontsize=8)
    ax[0].set_ylabel("share of subjects"); ax[0].set_title(f"Human types, F&G 2010 ({split}, n={len(fg)})")
    ax[1].hist(fg.pslope, bins=20, color="#999"); ax[1].axvline(1, ls="--", c="k", lw=1)
    ax[1].set_xlabel("strategy-method slope"); ax[1].set_title("Human slopes (dashed = perfect matching)")
    fig.tight_layout(); fig.savefig(FIG / f"human_fg_types_slopes_{split}.png", dpi=150); plt.close(fig)

    # mean conditional schedule (the "average human response curve")
    sched = fg[[f"b{i}" for i in range(21)]].mean().to_numpy()
    out["fg_mean_schedule"] = [round(float(v), 2) for v in sched]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(range(21), sched, marker="o", color="#333", label="human mean")
    ax.plot([0, 20], [0, 20], ls="--", c="grey", lw=1, label="perfect matching")
    ax.set_xlabel("others' average contribution"); ax.set_ylabel("own conditional contribution")
    ax.set_title(f"Mean response curve, F&G 2010 ({split})"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / f"human_fg_response_curve_{split}.png", dpi=150); plt.close(fig)

    # --- Herrmann et al.: trajectories
    h = pd.read_csv(ROOT / f"data/splits/herrmann_N_{split}.csv")
    traj = h.groupby("period").contribution.mean()
    out["herrmann_mean_by_period"] = traj.round(2).to_dict()
    out["herrmann_groups"] = int(h.groupid.nunique())
    gtraj = h.groupby(["groupid", "period"]).contribution.mean().unstack()
    out["herrmann_decay_slope_mean"] = round(float(np.mean([np.polyfit(gtraj.columns, row, 1)[0] for row in gtraj.values])), 3)
    out["herrmann_city_period10"] = h[h.period == 10].groupby("city").contribution.mean().round(1).to_dict()

    fig, ax = plt.subplots(figsize=(6, 4))
    for _, row in gtraj.sample(min(40, len(gtraj)), random_state=0).iterrows():
        ax.plot(row.index, row.values, color="grey", alpha=0.25, lw=0.8)
    ax.plot(traj.index, traj.values, color="k", lw=2.5, label=f"mean of {len(gtraj)} groups")
    ax.set_xlabel("round"); ax.set_ylabel("mean contribution (0-20)"); ax.set_ylim(0, 20)
    ax.set_title(f"Human group trajectories, Herrmann et al. 2008 N-exp ({split})"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / f"human_herrmann_trajectories_{split}.png", dpi=150); plt.close(fig)

    # natural shocks in human data (for F5 reference): rounds where others' mean drops >= 6 then rebounds
    ev = []
    for (g, s), d in h.sort_values("period").groupby(["groupid", "subjectid"]):
        om = d.others_mean.to_numpy(); own = d.contribution.to_numpy()
        for t in range(1, len(om) - 2):
            if om[t - 1] - om[t] >= 6 and om[t + 1] - om[t] >= 4:
                base = own[t - 1]
                ev.append({"k1": own[t + 1] - base, "k2": own[t + 2] - base})
    if ev:
        e = pd.DataFrame(ev)
        out["herrmann_natural_shock_events"] = int(len(e))
        out["herrmann_shock_response_mean_k1_k2"] = [round(float(e.k1.mean()), 2), round(float(e.k2.mean()), 2)]

    # --- RRR: human time-pressure benchmark (whole dataset; it is a benchmark, not split)
    r = pd.read_csv(ROOT / "data/splits/rrr_rand2012_pooled.csv")
    itt = r[(r.age >= 18) & (r.age <= 34)]
    m = itt.groupby("condition").contribution_pct.mean()
    out["rrr_itt"] = {"n": int(len(itt)), "TP": round(float(m["TP"]), 2), "FD": round(float(m["FD"]), 2),
                      "diff_pp": round(float(m["TP"] - m["FD"]), 2), "paper_meta_analytic_diff_pp": -0.37}
    co = itt[itt.compliant]; m2 = co.groupby("condition").contribution_pct.mean()
    out["rrr_compliant_only"] = {"n": int(len(co)), "diff_pp": round(float(m2["TP"] - m2["FD"]), 2),
                                 "paper_meta_analytic_diff_pp": 10.37}

    (FIG / f"human_reference_{split}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="dev", choices=["dev", "test"])
    a = ap.parse_args()
    if a.split == "test":
        print("WARNING: test split. Only run this after the freeze (git tag v1.0-frozen).")
    main(a.split)
