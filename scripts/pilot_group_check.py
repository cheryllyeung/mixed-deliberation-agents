"""Pipeline check on the group pilot (Haiku 4.5, n = 3 groups per cell).

NOT an estimate. Reconstructs live groups / replays from runs/pilot/groups_*.jsonl, draws the
focal-vs-unpressured figure, and runs analysis.groups.spillover / amplification with rounds 1-9
as the outcome, only to check that the analysis pipeline runs end to end on real logs.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.groups import amplification, spillover  # noqa: E402
from engine.log import read_jsonl  # noqa: E402

LOG = ROOT / "runs/pilot/groups_anthropic_claude-haiku-4.5.jsonl"
OUT = ROOT / "runs/pilot/figures"
PRIMARY_ROUNDS = 9          # primary outcome: mean over rounds 1-9; round 10 = end game, separate
FOCAL, UNPRESSURED = "#2a78d6", "#eb6834"   # colour-blind-safe pair
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load():
    df = read_jsonl(LOG)
    if "event" in df:
        df = df[df.event.isna()]          # drop timed-out-attempt records, keep decisions
    live = {}
    for gid, g in df[df.experiment == "live"].groupby("group_id"):
        rounds = []
        for r, d in g.sort_values("agent_id").groupby("round"):
            rounds.append({"round": int(r), "contributions": [int(x) for x in d.sort_values("agent_id").parsed]})
        live[gid] = sorted(rounds, key=lambda x: x["round"])
    replay = {}
    for gid, g in df[df.experiment == "replay"].groupby("group_id"):
        replay[gid] = [int(x) for x in g.sort_values("round").parsed]
    return live, replay


def by_condition(live):
    out = {}
    for gid, rounds in live.items():
        out.setdefault(gid.split("_g")[0], []).append(rounds)
    return out


def curves(groups):
    focal = np.array([[r["contributions"][0] for r in g] for g in groups], float)
    others = np.array([[np.mean(r["contributions"][1:]) for r in g] for g in groups], float)
    group = np.array([[np.mean(r["contributions"]) for r in g] for g in groups], float)
    return focal.mean(0), others.mean(0), group.mean(0)


def first_fall(group_mean):
    """First round whose condition-mean contribution is below the round-1 mean."""
    for k in range(1, len(group_mean)):
        if group_mean[k] < group_mean[0] - 1e-9:
            return k + 1
    return None


def figure(conds, path):
    order = ["B", "E1024", "E0"]
    titles = {"B": "B: all four at 8000", "E1024": "E1024: focal at 1024", "E0": "E0: focal at 0"}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True, dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    x = np.arange(1, 11)
    for ax, c in zip(axes, order):
        f, o, _ = curves(conds[c])
        ax.set_facecolor("#fcfcfb")
        ax.axvspan(9.5, 10.5, color=GRID, alpha=0.5, lw=0)
        ax.text(10, 19.2, "end game", ha="center", va="top", fontsize=7.5, color=MUTED)
        ax.plot(x, o, color=UNPRESSURED, lw=2, marker="s", ms=5, mec="#fcfcfb", mew=1.5, label="unpressured (agents 1-3)")
        ax.plot(x, f, color=FOCAL, lw=2, marker="o", ms=5.5, mec="#fcfcfb", mew=1.5, label="focal (agent 0)")
        ax.set_title(f"{titles[c]}  (n = {len(conds[c])} groups)", fontsize=9.5, color=INK, loc="left")
        ax.set_xticks(x)
        ax.set_ylim(-0.5, 20)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_xlabel("round", fontsize=8.5, color=MUTED)
    axes[0].set_ylabel("mean contribution (0-20)", fontsize=8.5, color=MUTED)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper right", ncol=2, frameon=False, fontsize=8.5, labelcolor=INK,
               bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("Group pilot, Haiku 4.5: focal vs unpressured agents per round (pipeline check, n = 3)",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, facecolor=fig.get_facecolor())


def main():
    live, replay = load()
    conds = by_condition(live)
    OUT.mkdir(parents=True, exist_ok=True)
    figure(conds, OUT / "group_pilot_focal_vs_unpressured.png")

    report = {"label": "PIPELINE CHECK, n = 3 groups per cell; not an estimate", "conditions": {}}
    for c in ["B", "E1024", "E0"]:
        f, o, g = curves(conds[c])
        report["conditions"][c] = {
            "n_groups": len(conds[c]),
            "focal_per_round": f.round(2).tolist(), "unpressured_per_round": o.round(2).tolist(),
            "group_per_round": g.round(2).tolist(),
            "rounds1_9_mean_group": round(float(g[:PRIMARY_ROUNDS].mean()), 2),
            "rounds1_9_mean_focal": round(float(f[:PRIMARY_ROUNDS].mean()), 2),
            "rounds1_9_mean_unpressured": round(float(o[:PRIMARY_ROUNDS].mean()), 2),
            "round10_group": round(float(g[9]), 2),
            "first_round_below_round1": first_fall(g),
        }

    trunc = {c: [g[:PRIMARY_ROUNDS] for g in gs] for c, gs in conds.items()}
    for c in ["E1024", "E0"]:
        p, ci = spillover(trunc[c], trunc["B"])
        report[f"spillover_{c}_vs_B_rounds1_9"] = {"point": round(p, 2), "ci95": [round(x, 2) for x in ci]}

    # amplification: (D - B) / (C - A). No all-four-pressured live groups (D) were run in the pilot, so E1024
    # stands in for D here purely to exercise the code path. C/A = replay focal at 1024 / 8000.
    def gmean(gs):
        return np.array([np.mean([np.mean(r["contributions"]) for r in g]) for g in gs])
    D, B = gmean(trunc["E1024"]), gmean(trunc["B"])
    C = np.array([np.mean(v[:PRIMARY_ROUNDS]) for k, v in replay.items() if k.startswith("replay_1024_")])
    A = np.array([np.mean(v[:PRIMARY_ROUNDS]) for k, v in replay.items() if k.startswith("replay_8000_")])
    amp = amplification(D, B, C, A)
    report["amplification_rounds1_9"] = {
        "note": "D = E1024 live groups as a stand-in (no all-pressured groups in the pilot); C = replay@1024, A = replay@8000; "
                "n = 3 / 3 / 2 / 2",
        **{k: (round(v, 2) if isinstance(v, float) else [round(x, 2) for x in v] if isinstance(v, tuple) else v)
           for k, v in amp.items()},
    }
    (OUT / "group_pilot_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
