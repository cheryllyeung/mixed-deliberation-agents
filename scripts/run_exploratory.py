"""Post hoc exploratory analyses E1 to E6 (deviations.md, section "Post hoc analyses").

    python scripts/run_exploratory.py     # writes results/EXPLORATORY.md and results/tables/exploratory_*.csv

These analyses were chosen after the confirmatory results had been seen. They are descriptive, carry no
confirmatory weight and are kept apart from results/RESULTS.md. Definitions are those fixed in deviations.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analysis import groups as G  # noqa: E402
from analysis import individual as I  # noqa: E402
import run_analysis as RA  # noqa: E402

OUT, TAB = RA.OUT, RA.TAB
SHORT = RA.SHORT
KEYWORDS = ["nash", "dominant", "free rid", "rational", "self-interest", "maximi", "backward induction",
            "last round", "final round", "reciproc", "fair", "trust", "cooperat"]
FIRST_SEVEN = KEYWORDS[:7]
E2_CELLS = ["B_live_none", "D_live_all_severe", "E_live_focal_severe", "B_live_none_rep", "D_live_all_moderate",
            "E_live_focal_moderate"]


def save(df: pd.DataFrame, name: str):
    assert name.startswith("exploratory_")
    RA.save(df, name)


# ------------------------------------------------------------------ E1

def e1(df2: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, label), g in df2[df2.label.isin(["control", "budget_moderate", "budget_severe"])].groupby(["model", "label"], sort=True):
        u = g.unconditional
        rows.append(dict(model=SHORT[model], cell=label, n=len(g), mean=float(u.mean()), share_at_0=float((u == 0).mean()),
                         share_at_10=float((u == 10).mean()), share_at_20=float((u == 20).mean()),
                         distinct_values=int(u.nunique()), values=" ".join(f"{int(v)}:{int(c)}" for v, c in u.value_counts().sort_index().items())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ E2

def e2_rounds(labelled: dict) -> pd.DataFrame:
    rows = []
    for label in E2_CELLS:
        cell, blocks = labelled[label]
        bl = np.array(blocks)
        series = {"seat 0": np.array([[r["contributions"][0] for r in g] for g in cell], float),
                  "seats 1-3": np.array([[np.mean(r["contributions"][1:]) for r in g] for g in cell], float)}
        for name, arr in series.items():
            for k in range(10):
                m, lo, hi = RA.boot_mean(arr[:, k], bl)
                rows.append(dict(cell=label, seat=name, round=k + 1, n=len(cell), mean=m, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def first_zero(x) -> int | None:
    """First round (1-based) with a contribution of 0, or None."""
    z = [k + 1 for k, v in enumerate(x) if v == 0]
    return z[0] if z else None


def e2_groups(cell: list[list[dict]]) -> pd.DataFrame:
    """One row per E group, rounds 1-9, definitions as in deviations.md E2."""
    rows = []
    for i, g in enumerate(cell):
        c = np.array([r["contributions"] for r in g[:9]], float)          # 9 rounds x 4 seats
        s0 = first_zero(c[:, 0])
        s0_back = None if s0 is None else bool((c[s0:, 0] > 0).any())
        per_seat = {j: first_zero(c[:, j]) for j in (1, 2, 3)}
        reached = [v for v in per_seat.values() if v is not None]
        any_first = min(reached) if reached else None
        any_back = None
        if any_first is not None:
            seats = [j for j, v in per_seat.items() if v == any_first]
            any_back = bool(any((c[any_first:, j] > 0).any() for j in seats))
        all_zero = first_zero(c[:, 1:].sum(axis=1))
        all_back = None if all_zero is None else bool((c[all_zero:, 1:] > 0).any())
        if s0 is None and any_first is None:
            who = "no seat reaches 0 in rounds 1-9"
        elif any_first is None or (s0 is not None and s0 < any_first):
            who = "seat 0 first"
        elif s0 is None or any_first < s0:
            who = "a groupmate first"
        else:
            who = "same round"
        rows.append(dict(group=i, seat0_first_zero_round=s0, seat0_above_0_later=s0_back,
                         groupmate_first_zero_round=any_first, that_groupmate_above_0_later=any_back,
                         all_groupmates_zero_round=all_zero, any_groupmate_above_0_after_all_zero=all_back, first_to_zero=who))
    return pd.DataFrame(rows)


def e2_summary(gr: pd.DataFrame) -> pd.DataFrame:
    n = len(gr)

    def share(mask):
        return float(np.sum(mask)) / n

    def dist(col):
        return " ".join(f"r{int(k)}:{int(v)}" for k, v in gr[col].dropna().astype(int).value_counts().sort_index().items())

    def back(flag, reach):
        r = gr[gr[reach].notna()]
        return (int(r[flag].astype(bool).sum()), len(r))

    rows = []
    for name, reach, flag in (("seat 0 (the constrained agent) contributes 0", "seat0_first_zero_round", "seat0_above_0_later"),
                              ("at least one of seats 1-3 contributes 0", "groupmate_first_zero_round", "that_groupmate_above_0_later"),
                              ("all three of seats 1-3 contribute 0", "all_groupmates_zero_round", "any_groupmate_above_0_after_all_zero")):
        k, m = back(flag, reach)
        rows.append(dict(event=name, groups=n, groups_with_event=int(gr[reach].notna().sum()), share_with_event=share(gr[reach].notna()),
                         first_round_distribution=dist(reach), median_first_round=float(gr[reach].median()) if gr[reach].notna().any() else None,
                         above_0_in_a_later_round=k, of_groups_with_event=m, share_above_0_later=k / m if m else None))
    who = gr.first_to_zero.value_counts()
    order = pd.DataFrame([dict(first_to_zero=k, groups=int(who.get(k, 0)), share=float(who.get(k, 0)) / n)
                          for k in ("seat 0 first", "a groupmate first", "same round", "no seat reaches 0 in rounds 1-9")])
    return pd.DataFrame(rows), order


# ------------------------------------------------------------------ E3

def e3(labelled: dict, types: dict, exp1_live: list[dict]) -> pd.DataFrame:
    rows = []
    cells = dict(labelled)
    cells["live_B (Exp. 1)"] = ([r["rounds"] for r in exp1_live], [int(r["block"]) for r in exp1_live])
    types = {**types, "live_B (Exp. 1)": "live"}
    for label in sorted(cells):
        cell, _ = cells[label]
        last = [g[9] for g in cell]
        if types[label] == "live":
            s0 = [r["contributions"][0] for r in last]
            rest = [c for r in last for c in r["contributions"][1:]]
            rows.append(dict(cell=label, seat="seat 0", decisions=len(s0), zeros=int(np.sum(np.array(s0) == 0)), share_zero=float(np.mean(np.array(s0) == 0))))
            rows.append(dict(cell=label, seat="seats 1-3", decisions=len(rest), zeros=int(np.sum(np.array(rest) == 0)), share_zero=float(np.mean(np.array(rest) == 0))))
        else:
            f = np.array([r["focal"] for r in last])
            rows.append(dict(cell=label, seat="focal", decisions=len(f), zeros=int(np.sum(f == 0)), share_zero=float(np.mean(f == 0))))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ E4

def reasoning_texts(run: str) -> dict:
    """unit_id -> (reasoning text of the call that produced the valid answer, is_summary)."""
    out = {}
    for f in sorted((ROOT / "runs/main" / run).glob("calls_*.jsonl")):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("event") or r.get("parse_failed") or r.get("unit_id") is None:
                continue
            out[r["unit_id"]] = (r.get("reasoning_text") or "", bool(r.get("reasoning_is_summary")))
    return out


def e4(tables: dict, texts: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    kw_rows, split_rows = [], []
    for (exp, label), df in tables.items():
        for model, g in df[(df.label == label) & (df.type == "sm")].groupby("model", sort=True):
            t = [texts[exp].get(u, ("", False)) for u in g.unit_id]
            g = g.assign(text=[x[0].lower() for x in t], is_summary=[x[1] for x in t])
            w = g[g.text.str.len() > 0]
            kind = "provider summary" if w.is_summary.all() and len(w) else ("raw trace" if len(w) and not w.is_summary.any() else "mixed")
            base = dict(experiment=exp, cell=label, model=SHORT[model], valid_agents=len(g), agents_with_text=len(w), text_kind=kind,
                        mean_text_length_chars=float(w.text.str.len().mean()) if len(w) else None)
            for k in KEYWORDS:
                hit = w.text.str.contains(k, regex=False)
                kw_rows.append({**base, "keyword": k, "agents_with_keyword": int(hit.sum()), "share": float(hit.mean()) if len(w) else None})
            any7 = np.zeros(len(w), bool)
            for k in FIRST_SEVEN:
                any7 |= w.text.str.contains(k, regex=False).to_numpy()
            a, b = w[any7], w[~any7]
            row = {**base, "n_with_any_of_first_seven": len(a), "n_without": len(b)}
            for name, d in (("with", a), ("without", b)):
                if len(d):
                    m, lo, hi = RA.boot_mean(d.unconditional, d.block)
                else:
                    m = lo = hi = None
                row.update({f"unconditional_{name}": m, f"ci_lo_{name}": lo, f"ci_hi_{name}": hi})
            split_rows.append(row)
    return pd.DataFrame(kw_rows), pd.DataFrame(split_rows)


# ------------------------------------------------------------------ E5, E6

def e5(df2: pd.DataFrame, calls2: list[dict]) -> pd.DataFrame:
    c = pd.DataFrame([x for x in calls2 if not x["event"] and x["unit_id"]])
    c["label"] = c.unit_id.str.split("|").str[1]
    c["tok"] = c.reasoning_tokens.fillna(0).astype(float)
    rows = []
    for (model, label), g in df2[df2.type == "sm"].groupby(["model", "label"], sort=True):
        k = c[(c.model == model) & (c.label == label)]
        tm, tlo, thi = RA.boot_mean(k.tok, k.block)
        um, ulo, uhi = RA.boot_mean(g.unconditional, g.block)
        plan = I.control_label(label)
        rows.append(dict(model=SHORT[model], cell=label, channel=plan[0] if plan else "control cell", n_agents=len(g), n_calls=len(k),
                         reasoning_tokens_mean=tm, tokens_ci_lo=tlo, tokens_ci_hi=thi,
                         unconditional_mean=um, unconditional_ci_lo=ulo, unconditional_ci_hi=uhi))
    return pd.DataFrame(rows)


def e6(df2: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in df2[df2.type == "sm"].groupby("model", sort=True):
        c, n = g[g.label == "control"], g[g.label == "neutral"]
        for col in ("unconditional", "slope"):
            d, (lo, hi) = I.stratified_bootstrap_diff(c, n, col)
            per = {int(b): float(c[c.block == b][col].mean() - n[n.block == b][col].mean()) for b in sorted(set(c.block))}
            rows.append(dict(model=SHORT[model], outcome=col, n_control=len(c), n_neutral=len(n), control_mean=float(c[col].mean()),
                             neutral_mean=float(n[col].mean()), diff_control_minus_neutral=d, ci_lo=lo, ci_hi=hi,
                             ci_excludes_0=not (lo <= 0 <= hi), p=I.ols_condition_p(c, n, col),
                             block0=per[0], block1=per[1], block2=per[2]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main

def main():
    TAB.mkdir(parents=True, exist_ok=True)
    results = {run: RA.load(ROOT / "runs/main" / d / "results.jsonl") for run, d in RA.RUN_DIRS.items()}
    for r in results.values():
        RA.check_values(r)
    df1, df2 = RA.sm_table(results["exp1"], "exp1"), RA.sm_table(results["exp2"], "exp2")
    all3 = results["exp3"] + results["exp3_secondary"]
    sel, cells = G.exp3_select(all3), G.exp3_cells(all3)
    labelled = {lab: (cells[lab], [int(r["block"]) for r in sel if r["label"] == lab]) for lab in cells}
    types = {r["label"]: r["type"] for r in sel}
    live1 = sorted([r for r in results["exp1"] if r["type"] == "live"], key=lambda r: int(r["k"]))

    t1 = e1(df2)
    t2 = e2_rounds(labelled)
    t2g = e2_groups(labelled["E_live_focal_severe"][0])
    t2s, t2o = e2_summary(t2g)
    t3 = e3(labelled, types, live1)
    t4k, t4s = e4({("exp1", "sm_human"): df1, ("exp2", "control"): df2}, {"exp1": reasoning_texts("exp1"), "exp2": reasoning_texts("exp2")})
    t5 = e5(df2, RA.load_calls("exp2"))
    t6 = e6(df2)
    for d, name in ((t1, "e1_unconditional_distribution"), (t2, "e2_rounds_by_seat"), (t2g, "e2_e_severe_groups"),
                    (t2s, "e2_e_severe_first_zero"), (t2o, "e2_e_severe_order"), (t3, "e3_round10_zeros"),
                    (t4k, "e4_keywords"), (t4s, "e4_contribution_by_keyword"), (t5, "e5_tokens_and_contribution"),
                    (t6, "e6_control_minus_neutral")):
        save(d, f"exploratory_{name}")

    md = RA.md
    S = ["# Post hoc exploratory analyses (E1 to E6)\n\n",
         "Generated by `scripts/run_exploratory.py`. **These analyses were chosen after the confirmatory results had been seen.** "
         "They are descriptive, carry no confirmatory weight, decide no hypothesis and are not corrected for multiplicity. "
         "Definitions are fixed in `deviations.md`, section \"Post hoc analyses\". The pre-registered results are in "
         "`results/RESULTS.md` and are not changed by anything here. Tables only; no interpretation. CIs are 95% percentile "
         "bootstrap CIs (5,000 resamples, seed 0, stratified by block). Every table is also a CSV file, "
         "`results/tables/exploratory_*.csv`.\n"]
    S.append("\n## E1. Distribution of the unconditional contribution, Exp. 2 compute-constraint and control cells\n\n" + md(t1, {
        "model": "Model", "cell": "Cell", "n": "n", "mean": "Mean", "share_at_0": "Share at 0", "share_at_10": "Share at 10",
        "share_at_20": "Share at 20", "distinct_values": "Distinct values", "values": "Value:count"}))
    S.append("\n## E2. Exp. 3 round by round, by seat\n\nMean contribution per round; seat 0 is the constrained agent in E.\n\n")
    wide = t2.assign(cell_seat=t2.cell + ", " + t2.seat).pivot(index="cell_seat", columns="round", values="mean")
    order = [f"{c}, {s}" for c in E2_CELLS for s in ("seat 0", "seats 1-3")]
    wide = wide.loc[order].reset_index()
    wide.columns = [str(c) for c in wide.columns]
    S.append(md(wide, {"cell_seat": "Cell, seat", **{str(k): f"R{k}" for k in range(1, 11)}}))
    S.append("\nCIs for every round are in `exploratory_e2_rounds_by_seat.csv`.\n")
    S.append("\n### `E_live_focal_severe`, per group, rounds 1-9 (50 groups)\n\n" + md(t2s, {
        "event": "Event", "groups_with_event": "Groups with event", "share_with_event": "Share of 50",
        "first_round_distribution": "First round (round:groups)", "median_first_round": "Median first round",
        "above_0_in_a_later_round": "Above 0 in a later round", "of_groups_with_event": "of", "share_above_0_later": "Share"}))
    S.append("\nWhich reaches 0 first:\n\n" + md(t2o, {"first_to_zero": "First to 0", "groups": "Groups", "share": "Share of 50"}))
    S.append("\n## E3. Share of decisions equal to 0 in round 10\n\n" + md(t3, {
        "cell": "Cell", "seat": "Seat", "decisions": "Decisions", "zeros": "Zeros", "share_zero": "Share at 0"}))
    S.append("\n## E4. Keywords in the reasoning text\n\n**For Haiku 4.5 the text is a summary written by the provider, not the model's raw "
             "reasoning.** For gpt-oss-20b and Qwen3-14B it is the raw trace. Keywords are matched as substrings, case ignored "
             "(`rational` also matches \"rationale\" and \"irrational\"; `fair` also matches \"unfair\"). Shares are among agents "
             "with a non-empty text. This is a count of words, not a coding of content.\n\n")
    share = t4k.assign(col=t4k.experiment + " " + t4k.cell + ", " + t4k.model).pivot(index="keyword", columns="col", values="share")
    share = share.loc[KEYWORDS].reset_index()
    S.append(md(share, {c: ("Keyword" if c == "keyword" else c) for c in share.columns}))
    S.append("\nMean unconditional contribution of agents with and without at least one of the first seven keywords "
             "(" + ", ".join(FIRST_SEVEN) + "):\n\n" + md(t4s, {
                 "experiment": "Exp.", "cell": "Cell", "model": "Model", "valid_agents": "Valid agents", "agents_with_text": "With text",
                 "text_kind": "Text", "n_with_any_of_first_seven": "n with", "unconditional_with": "Mean, with", "ci_lo_with": "CI lo",
                 "ci_hi_with": "CI hi", "n_without": "n without", "unconditional_without": "Mean, without", "ci_lo_without": "CI lo ",
                 "ci_hi_without": "CI hi "}))
    S.append("\n## E5. Reasoning tokens and unconditional contribution, every Exp. 2 strategy-method cell\n\nFigure: "
             "`results/figures/fig6_slides.png`, `fig6_print.png`.\n\n" + md(t5, {
                 "model": "Model", "cell": "Cell", "channel": "Channel", "n_agents": "Agents", "reasoning_tokens_mean": "Mean reasoning tokens",
                 "tokens_ci_lo": "CI lo", "tokens_ci_hi": "CI hi", "unconditional_mean": "Mean unconditional",
                 "unconditional_ci_lo": "CI lo ", "unconditional_ci_hi": "CI hi "}, nd=2))
    S.append("\n## E6. Control cell minus neutral cell (sensitivity to added neutral text)\n\n" + md(t6, {
        "model": "Model", "outcome": "Outcome", "n_control": "n control", "n_neutral": "n neutral", "control_mean": "Control",
        "neutral_mean": "Neutral", "diff_control_minus_neutral": "Control - neutral", "ci_lo": "CI lo", "ci_hi": "CI hi",
        "ci_excludes_0": "CI excludes 0", "p": "p", "block0": "Block 0", "block1": "Block 1", "block2": "Block 2"}, nd=3))
    (OUT / "EXPLORATORY.md").write_text("".join(S))
    print(f"wrote {OUT / 'EXPLORATORY.md'} and {len(list(TAB.glob('exploratory_*.csv')))} exploratory tables")


if __name__ == "__main__":
    main()
