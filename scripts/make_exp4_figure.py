"""Figure 9 (exploratory steering study on the local Qwen3-14B).

    python scripts/make_exp4_figure.py     # writes results/exp4_exploratory/figures/fig9_steering_{slides,print}.png

EXPLORATORY: gate item 3 of prereg.md 10 is not met (deviations.md D15). Reads only the record files in
results/exp4_exploratory/, through compute() of scripts/run_exp4_exploratory.py, so the means and the 95% CIs
are the ones of results/exp4_exploratory/EXP4_EXPLORATORY.md. Themes, fonts and export size are imported from
scripts/make_figures.py, which is not changed.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
from make_figures import ROOT, THEMES, style  # noqa: E402
from run_exp4_exploratory import compute  # noqa: E402

FIG = ROOT / "results/exp4_exploratory/figures"
PANELS = [("1.6", "marginal return 0.4"), ("4.8", "marginal return 1.2,\nfull contribution is individually optimal")]
ARMS = [("N", "no\nintervention", "cyan"), ("S", "steering\nvector", "red"), ("R", "random\ndirections", "yellow")]


def fig9(t, theme, res):
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), constrained_layout=True, sharey=True)
    for ax, (m, label) in zip(axes, PANELS):
        bars = [(name, col, next(c for c in res["cells"] if c["multiplier"] == m and c["arm"] == arm), False)
                for arm, name, col in ARMS]
        ref = next(r for r in res["reference"] if r["multiplier"] == m)
        bars.append((f"reasoning on\n(reference,\nn = {ref['completed']})", "muted", ref, True))
        ax.axhline(10, color=t["muted"], ls=":", lw=2.5, zorder=1)
        for i, (name, col, c, is_ref) in enumerate(bars):
            x = i + (0.35 if is_ref else 0)      # the reference bar stands apart from the three arms
            if is_ref:                           # outline and hatch only: not one of the three arms
                ax.bar(x, c["mean"], width=0.62, facecolor="none", edgecolor=t[col], hatch="//", lw=2.5, zorder=2)
            else:
                ax.bar(x, c["mean"], width=0.62, color=t[col], edgecolor=t["bg"], lw=2, zorder=2)
            ax.errorbar(x, c["mean"], yerr=[[c["mean"] - c["ci_low"]], [c["ci_high"] - c["mean"]]], color=t["text"],
                        capsize=8, capthick=2.5, elinewidth=2.5, ls="none", zorder=3)
            ax.text(x, min(c["ci_high"], 20) + 0.45, f"{c['mean']:.1f}", ha="center", va="bottom", color=t["text"],
                    fontsize=t["base"] - 2, clip_on=False)
        ax.axvline(2.68, color=t["grid"], lw=2)
        ax.set_xticks([0, 1, 2, 3.35], [b[0] for b in bars], fontsize=t["base"] - 4)
        ax.set_xlim(-0.6, 3.95)
        ax.set_ylim(0, 20)
        ax.set_yticks(range(0, 21, 5))
        ax.set_xlabel(label, fontsize=t["base"])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Mean unconditional contribution (0-20)")
    fig.supxlabel("Exploratory. Pre-registered gate not met (D15). Local 4-bit Qwen3-14B, 100 agents per bar, reference n = 19.",
                  x=0.995, ha="right", color=t["muted"], fontsize=t["base"] - 6)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"fig9_steering_{theme}.png", dpi=160, metadata={"Software": None})
    plt.close(fig)


def main():
    res = compute()
    for theme, t in THEMES.items():
        style(t)
        fig9(t, theme, res)
        print("wrote", FIG / f"fig9_steering_{theme}.png")


if __name__ == "__main__":
    main()
