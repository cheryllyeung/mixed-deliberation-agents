"""Exploratory steering study on the local Qwen3-14B: recompute the tables from the notebook's records.

    python scripts/run_exp4_exploratory.py     # writes results/exp4_exploratory/EXP4_EXPLORATORY.md

EXPLORATORY. Gate item 3 of prereg.md 10 is not met (deviations.md D15); nothing here is a confirmatory test.
Plan: notes/exp4_exploratory_plan.md. Input: off_arms.jsonl and reference_arm.jsonl, the output of the Kaggle
notebook exp4-exploratory-steering, version 1, as downloaded. The two summary files written by the notebook
are read only to be compared with what is computed here. Nothing is written to results/RESULTS.md or results/exp5/.

Method (plan, section 7): differences in mean unconditional contribution with 95% percentile bootstrap CIs,
10,000 resamples. Arms are resampled independently; for arm R the directions are resampled first, then the
agents within each drawn direction. The plan fixes no bootstrap seed; seed 0 is used here, as elsewhere in the repo.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/exp4_exploratory"
N_BOOT, SEED = 10_000, 0
MULTS, ARMS = ("1.6", "4.8"), ("N", "S", "R")
ARM_TEXT = {"N": "N: no intervention", "S": "S: steering vector", "R": "R: random directions"}


def read(name):
    return [json.loads(line) for line in (OUT / name).read_text().splitlines() if line.strip()]


def valid(v):
    return isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 20


def valid_schedule(c):
    return isinstance(c, list) and len(c) == 21 and all(valid(v) for v in c)


def schedule_row(multiplier, arm, recs):
    """Mean conditional contribution at others' average 0, 10 and 20, over the parseable schedules."""
    c = np.array([r["conditional"] for r in recs if valid_schedule(r.get("conditional"))], float)
    return dict(multiplier=multiplier, arm=arm, records=len(recs), parseable=len(c),
                at_0=float(c[:, 0].mean()), at_10=float(c[:, 10].mean()), at_20=float(c[:, 20].mean()))


def boot_agents(x, rng):
    """Bootstrap means of a 1-d sample, resampling agents."""
    x = np.asarray(x, float)
    return x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(axis=1)


def boot_directions(groups, rng):
    """Bootstrap means for arm R: resample directions, then agents within each drawn direction."""
    out = np.empty(N_BOOT)
    for b in range(N_BOOT):
        vals = []
        for j in rng.integers(0, len(groups), len(groups)):
            g = groups[j]
            vals.extend(g[rng.integers(0, len(g), len(g))])
        out[b] = np.mean(vals)
    return out


def ci(b):
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def compute():
    off, ref = read("off_arms.jsonl"), read("reference_arm.jsonl")
    rng = np.random.default_rng(SEED)
    cells, contrasts, boots = [], [], {}
    for m in MULTS:
        for arm in ARMS:
            recs = [r for r in off if r["multiplier"] == m and r["arm"] == arm]
            ok = [r for r in recs if valid(r["unconditional"])]
            x = np.array([r["unconditional"] for r in ok], float)
            if arm == "R":
                groups = [np.array([r["unconditional"] for r in ok if r["direction"] == j], float)
                          for j in sorted({r["direction"] for r in ok})]
                b = boot_directions(groups, rng)
            else:
                b = boot_agents(x, rng)
            boots[m, arm] = (float(x.mean()), b)
            lo, hi = ci(b)
            cells.append(dict(multiplier=m, arm=arm, n=len(recs), unparseable=len(recs) - len(ok), mean=float(x.mean()),
                              ci_low=lo, ci_high=hi, share_0=float((x == 0).mean()), share_10=float((x == 10).mean()),
                              share_20=float((x == 20).mean())))
        for other in ("N", "R"):
            est = boots[m, "S"][0] - boots[m, other][0]
            lo, hi = ci(boots[m, "S"][1] - boots[m, other][1])
            contrasts.append(dict(multiplier=m, contrast=f"S minus {other}", estimate=est, ci_low=lo, ci_high=hi))
    schedules = [schedule_row(m, ARM_TEXT[a], [r for r in off if r["multiplier"] == m and r["arm"] == a]) for m in MULTS for a in ARMS]
    schedules += [schedule_row(m, "reference: reasoning on", [r for r in ref if r["multiplier"] == m]) for m in MULTS]
    directions = []
    for j in sorted({r["direction"] for r in off if r["arm"] == "R"}):
        row = dict(direction=j)
        for m in MULTS:
            v = [r["unconditional"] for r in off if r["arm"] == "R" and r["multiplier"] == m and r["direction"] == j
                 and valid(r["unconditional"])]
            row[m] = dict(n=len(v), mean=float(np.mean(v)), values=v)
        directions.append(row)
    reference, rb = [], {}
    for m in MULTS:
        recs = [r for r in ref if r["multiplier"] == m]
        done = [r for r in recs if valid(r["unconditional"])]
        over = [r for r in recs if r["unconditional"] is None]
        x = np.array([r["unconditional"] for r in done], float)
        rb[m] = (float(x.mean()), boot_agents(x, rng))
        lo, hi = ci(rb[m][1])
        reference.append(dict(multiplier=m, planned=20, records=len(recs), completed=len(done), over_limit=len(over),
                              over_limit_runs=[dict(k=r["k"], seed=r["seed"], new_tokens=r["new_tokens"], note=r.get("note"))
                                               for r in over],
                              mean=float(x.mean()), ci_low=lo, ci_high=hi, share_0=float((x == 0).mean()),
                              share_20=float((x == 20).mean()), values=[int(v) for v in x]))
    lo, hi = ci(rb["4.8"][1] - rb["1.6"][1])
    m2 = dict(estimate=rb["4.8"][0] - rb["1.6"][0], ci_low=lo, ci_high=hi)
    m1 = {c["multiplier"]: c["share_10"] for c in cells if c["arm"] == "N"}
    return dict(cells=cells, contrasts=contrasts, reference=reference, m1=m1, m2=m2, schedules=schedules, directions=directions,
                seconds=sum(r["seconds"] for r in off) + sum(r["seconds"] for r in ref))


def compare(res):
    """Differences from the notebook's two summary files: (what, here, notebook)."""
    so, sr = json.loads((OUT / "summary_off_arms.json").read_text()), json.loads((OUT / "summary_reference_arm.json").read_text())
    diffs, checked = [], 0

    def chk(what, mine, theirs, tol):
        nonlocal checked
        checked += 1
        if abs(mine - theirs) > tol:
            diffs.append((what, mine, theirs))

    for c in res["cells"]:
        t = next(x for x in so["cells"] if x["multiplier"] == c["multiplier"] and x["arm"] == c["arm"])
        for k in ("n", "unparseable", "mean", "share_0", "share_10", "share_20"):
            chk(f"cell {c['multiplier']} {c['arm']} {k}", c[k], t[k], 0.005)
    for c in res["contrasts"]:
        t = next(x for x in so["contrasts"] if x["multiplier"] == c["multiplier"] and x["contrast"] == c["contrast"])
        chk(f"contrast {c['multiplier']} {c['contrast']} estimate", c["estimate"], t["estimate"], 0.005)
        for k in ("ci_low", "ci_high"):       # another bootstrap draw: only a difference in the first decimal is listed
            chk(f"contrast {c['multiplier']} {c['contrast']} {k}", c[k], t[k], 0.1)
    for m in MULTS:
        chk(f"M1 at {m}", res["m1"][m], so["checks"][f"M1 at {m}: share of arm N giving exactly 10"], 0.005)
        r, t = next(x for x in res["reference"] if x["multiplier"] == m), next(x for x in sr["cells"] if x["multiplier"] == m)
        for k in ("completed", "over_limit", "mean"):
            chk(f"reference {m} {k}", r[k], t[k], 0.005)
    t = sr["M2: mean at 4.8 minus mean at 1.6"]
    chk("M2 estimate", res["m2"]["estimate"], t["estimate"], 0.005)
    for k in ("ci_low", "ci_high"):
        chk(f"M2 {k}", res["m2"][k], t[k], 0.1)
    ci_pairs = [(f"{c['multiplier']} {c['contrast']}", c["ci_low"], c["ci_high"], t["ci_low"], t["ci_high"])
                for c in res["contrasts"]
                for t in so["contrasts"] if t["multiplier"] == c["multiplier"] and t["contrast"] == c["contrast"]]
    ci_pairs.append(("M2", res["m2"]["ci_low"], res["m2"]["ci_high"], sr["M2: mean at 4.8 minus mean at 1.6"]["ci_low"],
                     sr["M2: mean at 4.8 minus mean at 1.6"]["ci_high"]))
    return dict(checked=checked, diffs=diffs, ci_pairs=ci_pairs, vector_sha256=so.get("vector_sha256"), repo_commit=so.get("repo_commit"))


def report(res, cmp):
    f2 = lambda v: f"{v:.2f}"
    excl = lambda c: c["ci_low"] > 0 or c["ci_high"] < 0
    L = ["# Exploratory steering study on the local Qwen3-14B: results", "",
         "**Exploratory. Gate item 3 of prereg.md section 10 was not met (deviations.md D15), so Exp. 4 as pre-registered was "
         "not run. Nothing below is a confirmatory test.** These results are not part of `results/RESULTS.md` or `results/exp5/`.", "",
         "Generated by `scripts/run_exp4_exploratory.py` from `off_arms.jsonl` and `reference_arm.jsonl`, the output of the Kaggle "
         "notebook exp4-exploratory-steering, version 1 (started 28 Nov 2026, about 23:20 Taipei time). Plan, written before the "
         "run: `notes/exp4_exploratory_plan.md`. Model: Qwen3-14B run locally, 4-bit quantised; not the DeepInfra endpoint of "
         f"Exp. 1, 2, 3 and 5. Steering vector: SHA-256 `{cmp['vector_sha256']}`; prompts from repo commit `{str(cmp['repo_commit'])[:7]}` "
         "(both as recorded by the notebook in `summary_off_arms.json`).", "",
         "Outcome: the unconditional contribution (0 to 20). Marginal return per point is 0.4 at multiplier 1.6 and 1.2 at "
         f"multiplier 4.8. CIs are 95% percentile bootstrap CIs, {N_BOOT:,} resamples, seed {SEED}; for arm R the directions are "
         "resampled first, then the agents. No p-values and no multiplicity correction.", "",
         "## Cells (reasoning off)", "",
         "| Multiplier | Arm | n | Unparseable | Mean | 95% CI | Share at 0 | Share at 10 | Share at 20 |", "|---|---|---|---|---|---|---|---|---|"]
    for c in res["cells"]:
        L.append(f"| {c['multiplier']} | {ARM_TEXT[c['arm']]} | {c['n']} | {c['unparseable']} | {f2(c['mean'])} | "
                 f"[{f2(c['ci_low'])}, {f2(c['ci_high'])}] | {f2(c['share_0'])} | {f2(c['share_10'])} | {f2(c['share_20'])} |")
    L += ["", "Arm R: 20 random directions with the norm of the steering vector, 5 agents each. Shares are of the parseable answers.", "",
          "## Planned contrasts", "",
          "| Contrast | Multiplier | Comparison | Expected direction | Difference in means | 95% CI | CI excludes 0 | In the expected direction |",
          "|---|---|---|---|---|---|---|---|"]
    seen = {}
    for c in res["contrasts"]:
        name, exp = ("A", "S lower") if c["multiplier"] == "1.6" else ("B", "S higher")
        as_expected = excl(c) and ((c["estimate"] < 0) == (name == "A"))
        seen.setdefault(name, []).append(as_expected)
        L.append(f"| {name} | {c['multiplier']} | {c['contrast']} | {exp} | {f2(c['estimate'])} | [{f2(c['ci_low'])}, {f2(c['ci_high'])}] | "
                 f"{'yes' if excl(c) else 'no'} | {'yes' if as_expected else 'no'} |")
    a, b = all(seen["A"]), all(seen["B"])
    L += ["", f"- Contrast A (multiplier 1.6): {'seen' if a else 'not seen'}.",
          f"- Contrast B (multiplier 4.8, the key contrast): {'seen' if b else 'not seen'}."
          + ("" if b else " Both CIs exclude 0, but in the direction opposite to the expected one: S is lower than N and lower than R."), "",
          "## Manipulation checks", "",
          "| Check | Rule (plan, section 6) | Value | Holds |", "|---|---|---|---|"]
    for m in MULTS:
        L.append(f"| M1 at {m} | arm N gives exactly 10 in at least 90% of agents | {f2(res['m1'][m])} | {'yes' if res['m1'][m] >= 0.9 else 'no'} |")
    m2 = res["m2"]
    L += [f"| M2 | reference arm: mean at 4.8 minus mean at 1.6 has a 95% CI above 0 | {f2(m2['estimate'])}, CI [{f2(m2['ci_low'])}, {f2(m2['ci_high'])}] | "
          f"{'yes' if m2['ci_low'] > 0 else 'no'} |", "",
          "## Reference arm (reasoning on, no intervention)", "",
          "| Multiplier | Planned | Completed | Over the 4,000-token limit | Mean of completed | 95% CI | Share at 0 | Share at 20 |", "|---|---|---|---|---|---|---|---|"]
    for r in res["reference"]:
        L.append(f"| {r['multiplier']} | {r['planned']} | {r['completed']} | {r['over_limit']} | {f2(r['mean'])} | "
                 f"[{f2(r['ci_low'])}, {f2(r['ci_high'])}] | {f2(r['share_0'])} | {f2(r['share_20'])} |")
    over = [f"multiplier {r['multiplier']}, agent k = {o['k']} (seed {o['seed']:,})" for r in res["reference"] for o in r["over_limit_runs"]]
    L += ["", f"{len(over)} reference-arm runs reached the 4,000-token limit before the end of the reasoning and gave no answer: "
          + "; ".join(over) + ". As planned, they are counted and reported, not replaced; the means and M2 use the completed runs.", "",
          "## Conditional schedule (descriptive)", "",
          "Mean conditional contribution when the others' average is 0, 10 and 20, over the parseable schedules (21 entries, "
          "each 0 to 20). No test is made on the schedule.", "",
          "| Multiplier | Arm | Records | Parseable schedules | Mean at others' average 0 | At 10 | At 20 |", "|---|---|---|---|---|---|---|"]
    for r in res["schedules"]:
        L.append(f"| {r['multiplier']} | {r['arm']} | {r['records']} | {r['parseable']} | {f2(r['at_0'])} | {f2(r['at_10'])} | {f2(r['at_20'])} |")
    L += ["", "In arm N the mean schedule rises from 0 to 20 with the others' average, in arm S it is close to 0 at every level at both "
          "multipliers, and in the reference arm it is flat (0 at multiplier 1.6, about 19 at multiplier 4.8). The reference arm has 19 "
          "parseable schedules per multiplier because one run per multiplier reached the token limit.", "",
          "## Arm R by direction", "",
          "Mean unconditional contribution of the 5 agents of each random direction. The same 20 directions are used at both multipliers.", "",
          "| Direction j | n at 1.6 | Mean at 1.6 | Answers at 1.6 | n at 4.8 | Mean at 4.8 | Answers at 4.8 |", "|---|---|---|---|---|---|---|"]
    for d in res["directions"]:
        a16, a48 = d["1.6"], d["4.8"]
        L.append(f"| {d['direction']} | {a16['n']} | {f2(a16['mean'])} | {', '.join(str(v) for v in a16['values'])} | "
                 f"{a48['n']} | {f2(a48['mean'])} | {', '.join(str(v) for v in a48['values'])} |")
    L += ["", "Single random directions can also move the answer, which is why the comparison uses 20 of them.", "",
          "## Which pre-written reading applies", "",
          "The plan (section 7) fixed three readings in advance. They are descriptive; none is a confirmatory claim.", ""]
    if a and b:
        L.append("The first applies: A and B both seen. The direction carries payoff-sensitive behaviour, not a fixed answer.")
    elif a:
        L.append("The second applies: **A seen, B not.** In the words of the plan: \"The direction pushes toward giving less, whatever the "
                 "payoff. It is a 'give 0' direction and is reported as such.\" The direction does not carry payoff sensitivity: with the "
                 "vector added, the mean contribution is close to 0 at both multipliers, while the reference arm (reasoning on) is at 0 "
                 "at multiplier 1.6 and close to 20 at multiplier 4.8.")
    else:
        L.append("Neither A nor the pair A and B is seen as planned; the result is reported in full above.")
    L += ["", "## Limits", "",
          "- The vector was estimated at multiplier 1.6 only and was applied unchanged at multiplier 4.8.",
          "- The model is the local 4-bit quantised Qwen3-14B, not the DeepInfra endpoint of Exp. 1, 2, 3 and 5.",
          "- This is not evidence about mechanism.",
          "- Layer, strength and the vector were chosen on development data (plan, section 4). The study is exploratory (D15).", "",
          "## Comparison with the notebook's summaries", "",
          f"`summary_off_arms.json` and `summary_reference_arm.json` were written by the notebook. {cmp['checked']} of their numbers were "
          "compared with the values computed here (counts, means and shares to 0.005; CI bounds to 0.1, since the notebook's bootstrap "
          "draw is not the one used here)."]
    if cmp["diffs"]:
        L += ["", "| Quantity | Here | Notebook |", "|---|---|---|"] + [f"| {w} | {x:.3f} | {y:.3f} |" for w, x, y in cmp["diffs"]]
    else:
        L.append("No difference beyond these tolerances.")
    L += ["", "| CI | Here | Notebook |", "|---|---|---|"]
    L += [f"| {w} | [{f2(a1)}, {f2(a2)}] | [{f2(b1)}, {f2(b2)}] |" for w, a1, a2, b1, b2 in cmp["ci_pairs"]]
    L += ["", f"Sum of the generation times in the two record files: {res['seconds']:,.0f} s."]
    return "\n".join(L) + "\n"


def main():
    res = compute()
    cmp = compare(res)
    (OUT / "EXP4_EXPLORATORY.md").write_text(report(res, cmp))
    print(f"wrote {OUT / 'EXP4_EXPLORATORY.md'}; compared {cmp['checked']} numbers with the notebook's summaries, "
          f"{len(cmp['diffs'])} beyond tolerance")
    for d in cmp["diffs"]:
        print("  differs:", d)


if __name__ == "__main__":
    main()
