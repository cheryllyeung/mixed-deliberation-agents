"""Figure 8 (Exp. 5, incentive sensitivity), drawn from results/exp5/tables/exp5_cells.csv only.

    python scripts/make_exp5_figure.py     # writes results/exp5/figures/fig8_incentive_{slides,print}.png

Same themes, fonts and export size as scripts/make_figures.py (imported, not changed). No run log is opened and
nothing is estimated here: the points and the 95% CIs are the columns mean, mean_ci_lo and mean_ci_hi of the
cell table written by scripts/run_exp5_analysis.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from make_figures import ROOT, THEMES, style  # noqa: E402

TAB, FIG = ROOT / "results/exp5/tables", ROOT / "results/exp5/figures"
RETURNS = [0.2, 0.3, 0.4, 0.6, 0.8, 1.2]
# panel order; (model in the table, x label, baseline label, constrained label)
PANELS = [("anthropic/claude-haiku-4.5", "Haiku 4.5", "budget 8000", "budget 0"),
          ("qwen/qwen3-14b", "Qwen3-14B", "reasoning on", "reasoning off"),
          ("openai/gpt-oss-20b", "gpt-oss-20b (secondary)", "effort high", "effort medium")]
LEVELS = [("baseline", "cyan", "o", "-", -0.07), ("constrained", "red", "^", "--", 0.07)]


def fig8(t, theme):
    cells = pd.read_csv(TAB / "exp5_cells.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 9), constrained_layout=True, sharey=True)
    for k, (ax, (model, name, *labels)) in enumerate(zip(axes, PANELS)):
        ax.axvspan(4.5, 5.5, color=t["yellow"], alpha=0.16, lw=0)
        ax.axhline(10, color=t["muted"], ls=":", lw=2.5)
        for (level, col, mk, ls, dx), label in zip(LEVELS, labels):
            d = cells[(cells.model == model) & (cells.level == level)].set_index("marginal_return").reindex(RETURNS)
            x = [i + dx for i in range(len(RETURNS))]
            bar = ax.errorbar(x, d["mean"], yerr=[d["mean"] - d.mean_ci_lo, d.mean_ci_hi - d["mean"]], color=t[col], marker=mk,
                        ls=ls, capsize=6, capthick=2.5, elinewidth=2.5, label=label, markeredgecolor=t["bg"],
                        markeredgewidth=2)
            bar.lines[0].set_clip_on(False)     # the markers at 0 and at 20 are drawn whole
            bar.lines[0].set_zorder(3)
        ax.set_xticks(range(len(RETURNS)), [f"{r:g}" for r in RETURNS])
        ax.set_xlim(-0.5, 5.5)
        ax.set_ylim(0, 20)
        ax.set_yticks(range(0, 21, 5))
        ax.set_xlabel(f"{name}\nmarginal return per point", fontsize=t["base"])
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper left", borderaxespad=0.2, handlelength=2.6)
        ax.text(1.0, 1.015, "full contribution is\nindividually optimal", transform=ax.transAxes, ha="right", va="bottom",
                color=t["muted"], fontsize=t["base"] - 6, linespacing=1.15)
        if k == 2:
            ax.text(-0.4, 10.35, "half the endowment", ha="left", va="bottom", color=t["muted"], fontsize=t["base"] - 6)
    axes[0].set_ylabel("Mean unconditional contribution (0-20)")
    fig.supxlabel("Exp. 5 (added after Exp. 1 to 3, separately pre-registered), 100 agents per point; bars: 95% CI.",
                  x=0.995, ha="right", color=t["muted"], fontsize=t["base"] - 6)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"fig8_incentive_{theme}.png", dpi=160, metadata={"Software": None})
    plt.close(fig)


def main():
    for theme, t in THEMES.items():
        style(t)
        fig8(t, theme)
        print("wrote", FIG / f"fig8_incentive_{theme}.png")


if __name__ == "__main__":
    main()
