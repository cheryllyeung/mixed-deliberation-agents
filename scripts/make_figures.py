"""Figures 1-5, drawn from the CSV files in results/tables/ only (no run log is opened).

    python scripts/make_figures.py        # writes results/figures/fig{1..5}_{slides,print}.png

Two versions of each figure: slides (dark background, 16:9, large labels) and print (white background).
No title text is drawn inside an image. Series are told apart by colour, marker and line style, and are
labelled in a legend, so no figure depends on colour alone.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG = ROOT / "results/tables", ROOT / "results/figures"

FONTS = ["Fira Code", "JetBrains Mono", "Menlo", "DejaVu Sans Mono", "monospace"]
THEMES = {
    "slides": dict(bg="#2e323b", text="#f2f2f2", muted="#aab0bd", grid="#454a56",
                   red="#ff5858", green="#a5cf27", plum="#dba0db", cyan="#72d9f0", yellow="#fcc642", base=20),
    # the same hues, darkened so that they keep at least 3:1 contrast on white
    "print": dict(bg="#ffffff", text="#1a1a1a", muted="#5a5f6a", grid="#d9dce1",
                  red="#d62f2f", green="#5f8a00", plum="#a04fa0", cyan="#1583a8", yellow="#b07800", base=20),
}
MODELS = [("Haiku 4.5", "red", "o", "-"), ("gpt-oss-20b", "cyan", "s", "--"), ("Qwen3-14B", "yellow", "^", ":")]


def font_family() -> str:
    have = {f.name for f in font_manager.fontManager.ttflist}
    return next((f for f in FONTS if f in have), "monospace")


def style(t: dict):
    plt.rcParams.update({
        "font.family": font_family(), "font.size": t["base"], "figure.facecolor": t["bg"], "axes.facecolor": t["bg"],
        "savefig.facecolor": t["bg"], "text.color": t["text"], "axes.labelcolor": t["text"], "axes.edgecolor": t["muted"],
        "xtick.color": t["text"], "ytick.color": t["text"], "grid.color": t["grid"], "axes.grid": True, "grid.linewidth": 1,
        "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": t["base"] + 2,
        "xtick.labelsize": t["base"], "ytick.labelsize": t["base"], "legend.fontsize": t["base"] - 2,
        "legend.frameon": False, "lines.linewidth": 3, "lines.markersize": 11, "axes.axisbelow": True,
    })


def save(fig, name: str, theme: str):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}_{theme}.png", dpi=160, metadata={"Software": None})
    plt.close(fig)


def new(t, **kw):
    return plt.subplots(figsize=(16, 9), constrained_layout=True, **kw)


# ------------------------------------------------------------------ fig1

def fig1(t, theme):
    """Mean unconditional contribution by reasoning level, one line per model; human benchmark dashed."""
    m = pd.read_csv(TAB / "c_exp2_cell_means.csv")
    h = pd.read_csv(TAB / "b_exp1_individual.csv")
    h = h[h.analysis == "benchmark"].iloc[0]
    levels = {"control": 0, "budget_moderate": 1, "budget_severe": 2}
    fig, ax = new(t)
    for i, (model, col, mk, ls) in enumerate(MODELS):
        d = m[(m.model == model) & m.cell.isin(levels)].copy()
        d["x"] = d.cell.map(levels) + (i - 1) * 0.04
        d = d.sort_values("x")
        ax.errorbar(d.x, d.unconditional_mean, yerr=[d.unconditional_mean - d.unconditional_ci_lo, d.unconditional_ci_hi - d.unconditional_mean],
                    color=t[col], marker=mk, ls=ls, capsize=7, capthick=2.5, elinewidth=2.5, label=model,
                    markeredgecolor=t["bg"], markeredgewidth=2)
    ax.axhline(h.unconditional_mean, color=t["muted"], ls=(0, (6, 4)), lw=2.5,
               label=f"Human benchmark (F&G 2010, n = {int(h.n)})")
    ax.set_xticks([0, 1, 2], ["baseline", "moderate", "severe"])
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(0, 12)
    ax.set_xlabel("Reasoning level (compute constraint)")
    ax.set_ylabel("Mean unconditional contribution (0-20)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncols=2)
    ax.text(0.995, 0.02, "Exp. 2, 100 agents per point; bars: 95% CI. Dashed: human mean.", transform=ax.transAxes,
            ha="right", va="bottom", color=t["muted"], fontsize=t["base"] - 5)
    save(fig, "fig1", theme)


# ------------------------------------------------------------------ fig2

def fig2(t, theme):
    """Forest plot of the Exp. 2 text effects: one row per paraphrase and level; urgency and stakes panels."""
    e = pd.read_csv(TAB / "c_exp2_effects.csv")
    rows = {"urgency": [f"urgency_{lv}_{i}" for lv in ("low", "high") for i in (1, 2, 3)], "stakes": [f"threat_{i}" for i in (1, 2, 3)]}
    names = {"urgency": "Urgency\n(confirmatory)", "stakes": "Stakes\n(EXPLORATORY)"}
    outcomes = {"unconditional": "Difference in unconditional contribution\n(points, vs neutral text)",
                "slope": "Difference in conditional slope\n(vs neutral text)"}
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), constrained_layout=True, height_ratios=[6, 3.4], sharex="col")
    for r, (ch, labels) in enumerate(rows.items()):
        for c, (out, xl) in enumerate(outcomes.items()):
            ax = axes[r, c]
            for i, (model, col, mk, _) in enumerate(MODELS):
                d = e[(e.model == model) & (e.channel == ch) & (e.outcome == out)].set_index("label").reindex(labels).dropna(subset=["diff"])
                y = [labels.index(k) + (i - 1) * 0.24 for k in d.index]
                ax.errorbar(d["diff"], y, xerr=[d["diff"] - d.ci_lo, d.ci_hi - d["diff"]], color=t[col], marker=mk, ls="none",
                            capsize=5, capthick=2, elinewidth=2.5, markersize=10, markeredgecolor=t["bg"], markeredgewidth=1.5,
                            label=model if (r, c) == (0, 0) else None)
            ax.axvline(0, color=t["text"], lw=2)
            ax.set_yticks(range(len(labels)), [k.replace("urgency_", "").replace("threat_", "threat ").replace("_", " ") for k in labels])
            ax.set_ylim(len(labels) - 0.5, -0.5)
            ax.grid(axis="y", visible=False)
            if c == 0:
                ax.set_ylabel(names[ch], fontsize=t["base"])
            else:
                ax.tick_params(labelleft=False)
            if r == 1:
                ax.set_xlabel(xl, fontsize=t["base"])
    fig.legend(loc="outside upper center", ncols=3)
    fig.supxlabel("Exp. 2; bars: 95% CI (uncorrected). Qwen3-14B has no stakes cell.", x=0.995, ha="right",
                  color=t["muted"], fontsize=t["base"] - 6)
    save(fig, "fig2", theme)


# ------------------------------------------------------------------ fig3, fig4

def rounds_figure(t, theme, name, cells, note):
    """Round-by-round mean contribution for B, D and E (pressured agent and its three groupmates separately),
    with 95% bands, and total payoff of the pressured agent and its groupmates in E."""
    r = pd.read_csv(TAB / "d_exp3_rounds.csv")
    p = pd.read_csv(TAB / "d_exp3_total_payoff.csv")
    series = [(cells["B"], "all four agents", "B: no agent constrained", "cyan", "o", "-"),
              (cells["D"], "all four agents", f"D: all four {cells['level']}", "yellow", "s", "--"),
              (cells["E"], "seat 0", f"E: the constrained agent ({cells['level']})", "red", "^", "-"),
              (cells["E"], "seats 1-3", "E: its three unconstrained groupmates", "green", "D", ":")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(16, 9), constrained_layout=True, width_ratios=[3.0, 1.15])
    for cell, s, label, col, mk, ls in series:
        d = r[(r.cell == cell) & (r.series == s)].sort_values("round")
        ax.fill_between(d["round"], d.ci_lo, d.ci_hi, color=t[col], alpha=0.18, lw=0)
        ax.plot(d["round"], d["mean"], color=t[col], marker=mk, ls=ls, label=f"{label} (n = {int(d.n.iloc[0])})",
                markeredgecolor=t["bg"], markeredgewidth=2)
    ax.set_xticks(range(1, 11))
    ax.set_ylim(0, 12)
    ax.set_xlabel("Round")
    ax.set_ylabel("Mean contribution (0-20)")
    ax.grid(axis="x", visible=False)
    fig.legend(loc="outside upper left", ncols=2)
    d = p[p.cell == cells["E"]].set_index("role").loc[["seat 0", "seats 1-3 (mean)"]]
    cols = [t["red"], t["green"]]
    bx.bar([0, 1], d.total_payoff_10_rounds_mean, width=0.62, color=cols, edgecolor=t["bg"], linewidth=2)
    bx.errorbar([0, 1], d.total_payoff_10_rounds_mean, yerr=[d.total_payoff_10_rounds_mean - d.ci_lo, d.ci_hi - d.total_payoff_10_rounds_mean],
                color=t["text"], ls="none", capsize=8, capthick=2.5, elinewidth=2.5)
    for x, v in zip([0, 1], d.total_payoff_10_rounds_mean):
        bx.text(x, v / 2, f"{v:.0f}", ha="center", va="center", color=t["bg"], fontsize=t["base"] + 2, fontweight="bold")
    bx.set_xticks([0, 1], ["constrained\nagent", "its group-\nmates"], fontsize=t["base"] - 4)
    bx.set_xlim(-0.6, 1.6)
    bx.set_ylabel("Total payoff over 10 rounds, cell E")
    bx.grid(axis="x", visible=False)
    fig.supxlabel(note, x=0.995, ha="right", color=t["muted"], fontsize=t["base"] - 6)
    save(fig, name, theme)


# ------------------------------------------------------------------ fig5

def fig5(t, theme):
    """Per-round impulse response, shock minus steady, severe against unpressured."""
    d = pd.read_csv(TAB / "d_exp3_impulse_response.csv")
    fig, ax = new(t)
    for i, (cond, label, col, mk, ls) in enumerate([("unpressured", "Unpressured (baseline reasoning)", "cyan", "o", "-"),
                                                    ("severe", "Severe compute constraint", "red", "^", "--")]):
        g = d[d.condition == cond].sort_values("round")
        x = g["round"] + (i - 0.5) * 0.08
        ax.errorbar(x, g["diff"], yerr=[g["diff"] - g.lo, g.hi - g["diff"]], color=t[col], marker=mk, ls=ls, capsize=7, capthick=2.5,
                    elinewidth=2.5, label=f"{label} (n = {int(g.n_shock.iloc[0])} + {int(g.n_steady.iloc[0])})",
                    markeredgecolor=t["bg"], markeredgewidth=2)
    ax.axhline(0, color=t["text"], lw=2)
    ax.set_xticks(range(5, 11))
    ax.set_xlim(4.6, 10.4)
    ax.set_ylim(-11.5, 4)
    ax.set_xlabel("Round (partners contribute 0 in round 4 of the shock runs, 10 otherwise)")
    ax.set_ylabel("Focal contribution: shock minus steady")
    ax.grid(axis="x", visible=False)
    fig.legend(loc="outside upper left", ncols=2)
    ax.text(0.005, 0.02, "Exp. 3 shock and steady replay runs; bars: 95% CI.", transform=ax.transAxes, ha="left", va="bottom",
            color=t["muted"], fontsize=t["base"] - 5)
    save(fig, "fig5", theme)


# ------------------------------------------------------------------ fig6 (post hoc exploratory, E5)

def fig6(t, theme):
    """Mean reasoning tokens against mean unconditional contribution, one point per Exp. 2 strategy-method cell."""
    d = pd.read_csv(TAB / "exploratory_e5_tokens_and_contribution.csv")
    fig, ax = new(t)
    for model, col, mk, _ in MODELS:
        g = d[d.model == model]
        ax.errorbar(g.reasoning_tokens_mean, g.unconditional_mean,
                    xerr=[g.reasoning_tokens_mean - g.tokens_ci_lo, g.tokens_ci_hi - g.reasoning_tokens_mean],
                    yerr=[g.unconditional_mean - g.unconditional_ci_lo, g.unconditional_ci_hi - g.unconditional_mean],
                    color=t[col], marker=mk, ls="none", capsize=4, capthick=1.5, elinewidth=1.5, markersize=13,
                    markeredgecolor=t["bg"], markeredgewidth=2, label=f"{model} ({len(g)} cells)")
    ax.set_xlim(left=-150)
    ax.set_ylim(-0.4, 12)
    ax.set_xlabel("Mean reasoning tokens per call")
    ax.set_ylabel("Mean unconditional contribution (0-20)")
    fig.legend(loc="outside upper left", ncols=3)
    ax.text(0.995, 0.975, "POST HOC, EXPLORATORY. Exp. 2, one point per cell (about 100 agents); bars: 95% CI.",
            transform=ax.transAxes, ha="right", va="top", color=t["muted"], fontsize=t["base"] - 5)
    save(fig, "fig6", theme)


# ------------------------------------------------------------------ revised figures (presentation only)

LEVELS = {"Haiku 4.5": ("Reasoning budget (tokens)", [("control", "8000"), ("budget_moderate", "1024"), ("budget_severe", "0")]),
          "gpt-oss-20b": ("Reasoning effort", [("control", "high"), ("budget_moderate", "medium")]),
          "Qwen3-14B": ("Reasoning", [("control", "on"), ("budget_severe", "off")])}


def fig1b(t, theme):
    """One panel per model, only the levels that model has, labelled with the real settings."""
    m = pd.read_csv(TAB / "c_exp2_cell_means.csv")
    h = pd.read_csv(TAB / "b_exp1_individual.csv")
    h = h[h.analysis == "benchmark"].iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(16, 9), constrained_layout=True, sharey=True, width_ratios=[3, 2, 2])
    for ax, (model, col, mk, _) in zip(axes, MODELS):
        xlabel, levels = LEVELS[model]
        d = m[m.model == model].set_index("cell").loc[[c for c, _ in levels]]
        x = list(range(len(levels)))
        ax.axhline(10, color=t["muted"], ls=":", lw=1.5)
        ax.axhline(h.unconditional_mean, color=t["text"], ls=(0, (6, 4)), lw=2.5,
                   label=f"Human benchmark (F&G 2010, n = {int(h.n)})" if ax is axes[0] else None)
        ax.errorbar(x, d.unconditional_mean, yerr=[d.unconditional_mean - d.unconditional_ci_lo, d.unconditional_ci_hi - d.unconditional_mean],
                    color=t[col], marker=mk, ls="-", capsize=8, capthick=2.5, elinewidth=2.5, markersize=13,
                    markeredgecolor=t["bg"], markeredgewidth=2, label=model)
        ax.set_xticks(x, [lab for _, lab in levels])
        ax.set_xlim(-0.5, len(levels) - 0.5)
        ax.set_xlabel(f"{model}\n{xlabel}")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(0, 20)
    axes[0].set_yticks(range(0, 21, 5))
    axes[0].set_ylabel("Mean unconditional contribution (0-20)")
    axes[0].text(-0.45, 10.25, "half the endowment", color=t["muted"], fontsize=t["base"] - 5, va="bottom", ha="left")
    fig.legend(loc="outside upper left", ncols=4)
    fig.supxlabel("Exp. 2, 100 agents per point; bars: 95% CI. Dashed: human mean. Left to right: baseline to most constrained.",
                  x=0.995, ha="right", color=t["muted"], fontsize=t["base"] - 6)
    save(fig, "fig1b", theme)


def fig2b(t, theme):
    """Slides only: the unconditional-contribution panel of fig2 alone, full width."""
    e = pd.read_csv(TAB / "c_exp2_effects.csv")
    e = e[e.outcome == "unconditional"]
    rows = {"urgency": [f"urgency_{lv}_{i}" for lv in ("low", "high") for i in (1, 2, 3)], "stakes": [f"threat_{i}" for i in (1, 2, 3)]}
    names = {"urgency": "Urgency\n(confirmatory)", "stakes": "Stakes\n(EXPLORATORY)"}
    fig, axes = plt.subplots(2, 1, figsize=(16, 9), constrained_layout=True, height_ratios=[6, 3.4], sharex=True)
    for ax, (ch, labels) in zip(axes, rows.items()):
        for i, (model, col, mk, _) in enumerate(MODELS):
            d = e[(e.model == model) & (e.channel == ch)].set_index("label").reindex(labels).dropna(subset=["diff"])
            y = [labels.index(k) + (i - 1) * 0.24 for k in d.index]
            ax.errorbar(d["diff"], y, xerr=[d["diff"] - d.ci_lo, d.ci_hi - d["diff"]], color=t[col], marker=mk, ls="none", capsize=6,
                        capthick=2.5, elinewidth=3, markersize=12, markeredgecolor=t["bg"], markeredgewidth=1.5,
                        label=model if ch == "urgency" else None)
        ax.axvline(0, color=t["text"], lw=2)
        ax.set_yticks(range(len(labels)), [k.replace("urgency_", "").replace("threat_", "threat ").replace("_", " ") for k in labels])
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.grid(axis="y", visible=False)
        ax.set_ylabel(names[ch], fontsize=t["base"])
    axes[1].set_xlabel("Difference in unconditional contribution (points, vs neutral text)")
    fig.legend(loc="outside upper center", ncols=3)
    fig.supxlabel("Exp. 2; bars: 95% CI (uncorrected). Qwen3-14B has no stakes cell.", x=0.995, ha="right",
                  color=t["muted"], fontsize=t["base"] - 6)
    save(fig, "fig2b", theme)


def rounds_figure_b(t, theme, name, cells, note):
    """As fig3 / fig4, with 95% bands only for the two series compared in the spillover contrast (B, and the three
    unconstrained groupmates in E); right panel: collapse rate per cell with Wilson 95% CIs."""
    r = pd.read_csv(TAB / "d_exp3_rounds.csv")
    c = pd.read_csv(TAB / "d_exp3_cells.csv").set_index("cell")
    series = [(cells["B"], "all four agents", "B: no agent constrained", "cyan", "o", "-", True),
              (cells["D"], "all four agents", f"D: all four {cells['level']}", "yellow", "s", "--", False),
              (cells["E"], "seat 0", f"E: the constrained agent ({cells['level']})", "red", "^", "-", False),
              (cells["E"], "seats 1-3", "E: its three unconstrained groupmates", "green", "D", ":", True)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(16, 9), constrained_layout=True, width_ratios=[3.0, 1.15])
    for cell, s, label, col, mk, ls, band in series:
        d = r[(r.cell == cell) & (r.series == s)].sort_values("round")
        if band:
            ax.fill_between(d["round"], d.ci_lo, d.ci_hi, color=t[col], alpha=0.22, lw=0)
        ax.plot(d["round"], d["mean"], color=t[col], marker=mk, ls=ls, label=f"{label} (n = {int(d.n.iloc[0])})",
                markeredgecolor=t["bg"], markeredgewidth=2)
    ax.set_xticks(range(1, 11))
    ax.set_ylim(0, 12)
    ax.set_xlabel("Round")
    ax.set_ylabel("Mean contribution (0-20)")
    ax.grid(axis="x", visible=False)
    fig.legend(loc="outside upper left", ncols=2)
    bars = [("B", cells["B"], "cyan"), ("E", cells["E"], "green"), ("D", cells["D"], "yellow")]
    for x, (lab, cell, col) in enumerate(bars):
        v, lo, hi = c.loc[cell, ["collapse_proportion", "collapse_ci_lo", "collapse_ci_hi"]]
        bx.bar(x, v, width=0.62, color=t[col], edgecolor=t["bg"], linewidth=2)
        bx.errorbar(x, v, yerr=[[v - lo], [hi - v]], color=t["text"], ls="none", capsize=8, capthick=2.5, elinewidth=2.5)
        bx.text(x, hi + 0.03, f"{v:.2f}", ha="center", va="bottom", color=t["text"], fontsize=t["base"], fontweight="bold")
    bx.set_xticks(range(3), [b[0] for b in bars])
    bx.set_xlim(-0.6, 2.6)
    bx.set_ylim(0, 1.12)
    bx.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    bx.set_ylabel("Share of groups that collapse")
    bx.grid(axis="x", visible=False)
    fig.supxlabel(note, x=0.995, ha="right", color=t["muted"], fontsize=t["base"] - 7)
    save(fig, name, theme)


def fig5b(t, theme):
    """Mean focal contribution by round in the steady and shock runs, unpressured and severely constrained agent."""
    r = pd.read_csv(TAB / "d_exp3_rounds.csv")
    series = [("steady_unpressured", "Unpressured, steady run", "cyan", "o", "-"),
              ("shock_unpressured", "Unpressured, shock run", "green", "s", "--"),
              ("steady_severe", "Severe constraint, steady run", "yellow", "^", "-"),
              ("shock_severe", "Severe constraint, shock run", "red", "D", "--")]
    fig, ax = new(t)
    ax.axvline(4, color=t["muted"], lw=2, ls=(0, (2, 3)))
    ax.text(4.08, 11.6, "partners contribute 0", color=t["muted"], fontsize=t["base"] - 3, va="top", ha="left")
    for cell, label, col, mk, ls in series:
        d = r[(r.cell == cell) & (r.series == "focal")].sort_values("round")
        ax.fill_between(d["round"], d.ci_lo, d.ci_hi, color=t[col], alpha=0.2, lw=0)
        ax.plot(d["round"], d["mean"], color=t[col], marker=mk, ls=ls, label=f"{label} (n = {int(d.n.iloc[0])})",
                markeredgecolor=t["bg"], markeredgewidth=2)
    ax.set_xticks(range(1, 11))
    ax.set_ylim(-0.3, 12)
    ax.set_xlabel("Round")
    ax.set_ylabel("Mean focal contribution (0-20)")
    ax.grid(axis="x", visible=False)
    fig.legend(loc="outside upper left", ncols=2)
    fig.supxlabel("Exp. 3 replay runs, Haiku 4.5: partners contribute 10 in every round, except 0 in round 4 of the shock runs. Bands: 95% CI.",
                  x=0.995, ha="right", color=t["muted"], fontsize=t["base"] - 7)
    save(fig, "fig5b", theme)


def fig7(t, theme):
    """Replay effect C - A and live effect D - B at the severe level, rounds 1-9; the ratio is in the footnote."""
    d = pd.read_csv(TAB / "d_exp3_contrasts.csv")
    d = d[d.analysis == "pre-registered"]
    rep = d[d.quantity.str.startswith("replay effect")].iloc[0]
    live = d[d.quantity.str.startswith("live effect")].iloc[0]
    ratio = d[d.quantity.str.startswith("amplification ratio")].iloc[0]
    fig, ax = new(t)
    bars = [(rep, "Replay: C minus A\n(one agent, fixed partners)", "plum"), (live, "Live: D minus B\n(four agents interacting)", "yellow")]
    for x, (row, lab, col) in enumerate(bars):
        ax.bar(x, row.estimate, width=0.5, color=t[col], edgecolor=t["bg"], linewidth=2)
        ax.errorbar(x, row.estimate, yerr=[[row.estimate - row.ci_lo], [row.ci_hi - row.estimate]], color=t["text"], ls="none",
                    capsize=12, capthick=3, elinewidth=3)
        ax.text(x + 0.3, row.estimate, f"{row.estimate:+.2f}\n[{row.ci_lo:.2f}, {row.ci_hi:.2f}]", ha="left", va="center",
                color=t["text"], fontsize=t["base"] + 2)
    ax.axhline(0, color=t["text"], lw=2)
    ax.set_xticks([0, 1], [b[1] for b in bars])
    ax.set_xlim(-0.6, 1.9)
    ax.set_ylim(0, 8)
    ax.set_ylabel("Effect of the severe constraint on the\nmean contribution, rounds 1-9 (points)")
    ax.grid(axis="x", visible=False)
    note = (f"Exp. 3 primary cells, Haiku 4.5, 50 units per cell; bars: 95% CI. Ratio live / replay = {ratio.estimate:.2f}, "
            f"95% CI [{ratio.ci_lo:.2f}, {ratio.ci_hi:.2f}].") if ratio.status == "confirmatory" else \
        "Exp. 3 primary cells, Haiku 4.5, 50 units per cell; bars: 95% CI. Ratio not reported (the CI of C minus A includes 0)."
    fig.supxlabel(note, x=0.995, ha="right", color=t["muted"], fontsize=t["base"] - 6)
    save(fig, "fig7", theme)


def main():
    for theme, t in THEMES.items():
        style(t)
        fig1(t, theme)
        fig2(t, theme)
        rounds_figure(t, theme, "fig3", dict(B="B_live_none", D="D_live_all_severe", E="E_live_focal_severe", level="severe"),
                      "Exp. 3 primary cells (26 Nov), Haiku 4.5; bands and bars: 95% CI.")
        rounds_figure(t, theme, "fig4", dict(B="B_live_none_rep", D="D_live_all_moderate", E="E_live_focal_moderate", level="moderate"),
                      "Exp. 3 secondary cells against the concurrent replicate control (27 Nov), Haiku 4.5; bands and bars: 95% CI.")
        fig5(t, theme)
        if (TAB / "exploratory_e5_tokens_and_contribution.csv").exists():
            fig6(t, theme)
        fig1b(t, theme)
        if theme == "slides":
            fig2b(t, theme)
        rounds_figure_b(t, theme, "fig3b", dict(B="B_live_none", D="D_live_all_severe", E="E_live_focal_severe", level="severe"),
                        "Exp. 3 primary cells (26 Nov), Haiku 4.5. Bands: 95% CI (B and E groupmates only).\n"
                        "Collapse: seats 1-3 at 0 in two rounds in a row, before round 10; Wilson 95% CI.")
        rounds_figure_b(t, theme, "fig4b", dict(B="B_live_none_rep", D="D_live_all_moderate", E="E_live_focal_moderate", level="moderate"),
                        "Exp. 3 secondary cells and replicate control (27 Nov), Haiku 4.5. Bands: 95% CI (B and E groupmates only).\n"
                        "Collapse: seats 1-3 at 0 in two rounds in a row, before round 10; Wilson 95% CI.")
        fig5b(t, theme)
        fig7(t, theme)
    print(f"font: {font_family()}; wrote {len(list(FIG.glob('*.png')))} files to {FIG}")


if __name__ == "__main__":
    main()
