"""The pre-registered analysis of Exp. 1-3 in one run (prereg.md, deviations.md D1-D10).

    python scripts/run_analysis.py            # writes results/RESULTS.md, results/tables/*.csv, results/run_info.json

Every estimate comes from the frozen functions in analysis/ with their default arguments (5,000 bootstrap
resamples, seed 0); the sensitivity analyses use the options that deviations.md names. The script only loads
records, calls those functions, and tabulates. It never chooses an analysis from the size or sign of a number;
the only branches are rules written in the pre-registration (for example ratio vs interaction for H3).
It stops with an error if a value is impossible (a contribution outside 0-20, a schedule that is not 21 values).

Descriptive means that have no frozen function (cell means, token means, type shares) use a percentile
bootstrap stratified by block (prereg 3.5), 5,000 resamples, seed 0, defined here in boot_mean / boot_diff.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analysis import groups as G  # noqa: E402
from analysis import individual as I  # noqa: E402
from analysis import types as T  # noqa: E402
import run_experiment as rx  # noqa: E402

OUT = ROOT / "results"
TAB = OUT / "tables"
N_BOOT, SEED = 5000, 0
HAIKU, GPT, QWEN = "anthropic/claude-haiku-4.5", "openai/gpt-oss-20b", "qwen/qwen3-14b"
SHORT = {HAIKU: "Haiku 4.5", GPT: "gpt-oss-20b", QWEN: "Qwen3-14B"}
PINNED = {GPT: "Darkbloom", QWEN: "DeepInfra"}          # prereg 3.2; Haiku is not pinned
ENDOWMENT = 20
PRIMARY_ROLES = {"A": "A_replay_unpressured", "B": "B_live_none", "C": "C_replay_severe", "D": "D_live_all_severe",
                 "E": "E_live_focal_severe", "shock_p": "shock_severe", "steady_p": "steady_severe",
                 "shock_u": "shock_unpressured", "steady_u": "steady_unpressured"}
RUN_DIRS = {"exp1": "exp1", "exp2": "exp2", "exp3": "exp3", "exp3_secondary": "exp3_secondary"}


# ------------------------------------------------------------------ loading and checks

def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def load_calls(run: str, keep=("unit_id", "block", "event", "provider", "parse_failed", "retries", "reasoning_tokens",
                               "output_tokens", "model", "group_attempt")) -> list[dict]:
    out = []
    for f in sorted((ROOT / "runs/main" / run).glob("calls_*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out.append({k: r.get(k) for k in keep})
    return out


def check_values(results: list[dict]):
    """Stop on an impossible value."""
    def ok(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= ENDOWMENT
    for r in results:
        bad = None
        if r["type"] == "sm" and r.get("valid"):
            u, s = r["value"]
            if not ok(u) or len(s) != 21 or not all(ok(x) for x in s):
                bad = "strategy-method value"
        elif r["type"] == "oneshot" and r.get("valid"):
            if not ok(r["value"]):
                bad = "one-shot value"
        elif r["type"] == "live":
            if len(r["rounds"]) != 10 or any(len(x["contributions"]) != 4 or not all(ok(c) for c in x["contributions"])
                                             for x in r["rounds"]):
                bad = "live rounds"
        elif r["type"] in ("replay", "shock", "steady"):
            if len(r["rounds"]) != 10 or any(not ok(x["focal"]) or not all(ok(c) for c in x["others"]) for x in r["rounds"]):
                bad = "replay rounds"
        if bad:
            raise SystemExit(f"IMPOSSIBLE VALUE in {r['unit_id']}: {bad}. Stopped; nothing was patched.")


# ------------------------------------------------------------------ bootstrap for descriptive means

def boot_mean(x, blocks=None, n_boot: int = N_BOOT, seed: int = SEED):
    """Mean with a percentile 95% CI; units resampled within block. Returns (mean, lo, hi)."""
    x = np.asarray(x, float)
    blocks = np.zeros(len(x), int) if blocks is None else np.asarray(blocks)
    rng, tot = np.random.default_rng(seed), np.zeros(n_boot)
    for b in sorted(set(blocks.tolist())):
        xb = x[blocks == b]
        tot += xb[rng.integers(0, len(xb), (n_boot, len(xb)))].sum(axis=1)
    lo, hi = np.percentile(tot / len(x), [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def boot_diff(a, a_blocks, b, b_blocks, n_boot: int = N_BOOT, seed: int = SEED):
    """mean(a) - mean(b) with a percentile 95% CI; both resampled within block. Returns (diff, lo, hi)."""
    rng, sims = np.random.default_rng(seed), []
    for x, bl in ((a, a_blocks), (b, b_blocks)):
        x, bl, tot = np.asarray(x, float), np.asarray(bl), np.zeros(n_boot)
        for k in sorted(set(bl.tolist())):
            xb = x[bl == k]
            tot += xb[rng.integers(0, len(xb), (n_boot, len(xb)))].sum(axis=1)
        sims.append(tot / len(x))
    lo, hi = np.percentile(sims[0] - sims[1], [2.5, 97.5])
    return float(np.mean(a) - np.mean(b)), float(lo), float(hi)


def excl0(lo, hi) -> bool:
    return not (lo <= 0.0 <= hi)


def same_sign(values) -> bool:
    v = [x for x in values]
    return all(x > 0 for x in v) or all(x < 0 for x in v)


def f2(effect: float, per_block: list[float]) -> dict:
    """F2 (prereg 7): fails if the between-block SD of the effect (sample SD, 3 blocks) is at least the size of
    the effect, or the effect changes sign across the blocks."""
    sd = float(np.std(per_block, ddof=1)) if len(per_block) > 1 else float("nan")
    ss = same_sign(per_block)
    return {"between_block_sd": sd, "same_sign_all_blocks": ss, "f2": "fail" if (sd >= abs(effect) or not ss) else "pass"}


# ------------------------------------------------------------------ a. data quality

def data_quality(results: dict, calls: dict) -> pd.DataFrame:
    planned = {}
    for exp in ("exp1", "exp2", "exp3"):
        cfg = rx.load_config(ROOT / f"configs/{exp}.yaml")
        planned[exp] = rx.cell_counts(rx.expand(cfg))
        if exp == "exp3":
            planned["exp3_secondary"] = rx.cell_counts(rx.expand(cfg, select="second_day"))
    per_unit = {"sm": 1, "oneshot": 1, "live": 40, "replay": 10, "shock": 10, "steady": 10}
    rows = []
    for run in RUN_DIRS:
        res, cl = results[run], calls[run]
        for (model, label), n_plan in sorted(planned[run].items()):
            R = [r for r in res if r["model"] == model and r["label"] == label]
            C = [c for c in cl if c["unit_id"] and c["unit_id"].split("|")[:2] == [model, label]]
            dec = [c for c in C if not c["event"]]
            ev = pd.Series([c["event"] for c in C if c["event"]]).value_counts().to_dict() if C else {}
            typ = R[0]["type"]
            agent = typ in ("sm", "oneshot")
            excluded = sum(not r.get("valid") for r in R) if agent else 0
            imputed = int(ev.get("imputed_carry_forward", 0))
            rate = excluded / len(R) if agent else imputed / (len(R) * per_unit[typ])
            prov = pd.Series([c["provider"] for c in dec]).value_counts().to_dict()
            pin = PINNED.get(model)
            rows.append(dict(
                run=run, model=SHORT[model], cell=label, type=typ, units_planned=n_plan, units_done=len(R),
                units_valid=len(R) - excluded, agents_excluded_invalid=excluded, decision_calls=len(dec),
                calls_parse_failed=sum(bool(c["parse_failed"]) for c in dec), imputed_decisions=imputed,
                units_with_imputed=sum(bool(r.get("any_imputed")) for r in R), group_reruns=int(ev.get("group_rerun", 0)),
                invalid_rate=rate, flag_invalid_over_5pct=rate > 0.05,
                providers="; ".join(f"{k} {v}" for k, v in sorted(prov.items())),
                pinned_provider=pin or "not pinned",
                calls_excluded_other_provider=sum(c["provider"] != pin for c in dec) if pin else 0,
                units_resumed_pass=sum(bool(r.get("resumed")) for r in R),
                failed_attempts="; ".join(f"{k} {v}" for k, v in sorted(ev.items()) if k.startswith("attempt_"))))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ individual-level tables (Exp. 1, Exp. 2)

def sm_table(records: list[dict], experiment: str) -> pd.DataFrame:
    """analysis.individual.agent_table plus the FGF type and the schedule of each valid strategy-method agent."""
    df = I.agent_table(records, experiment=experiment)
    valid = [r for r in records if r["type"] in ("sm", "oneshot") and r.get("valid") and r.get("value") is not None]
    assert len(valid) == len(df)
    df["unit_id"] = [r["unit_id"] for r in valid]
    df["fgf_type"] = [T.TYPES[T.classify(r["value"][1])] if r["type"] == "sm" else None for r in valid]
    df["schedule"] = [tuple(r["value"][1]) if r["type"] == "sm" else None for r in valid]
    return df


def cell_means(df: pd.DataFrame, cols=("unconditional", "slope")) -> pd.DataFrame:
    rows = []
    for (model, label), g in df.groupby(["model", "label"], sort=True):
        row = dict(model=SHORT[model], cell=label, n=len(g))
        for col in cols:
            if col not in g or g[col].isna().all():
                continue
            m, lo, hi = boot_mean(g[col], g.block)
            row.update({f"{col}_mean": m, f"{col}_ci_lo": lo, f"{col}_ci_hi": hi})
            for b in sorted(g.block.unique()):
                row[f"{col}_block{b}"] = float(g[g.block == b][col].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def type_table(df: pd.DataFrame, human: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, tvd = [], []
    hd = T.type_distribution(human)
    for t in T.TYPES.values():
        m, lo, hi = boot_mean((human["type"] == t).astype(float))
        rows.append(dict(model="Human (F&G 2010, test split)", cell="strategy method", n=len(human), type=t, share=m, ci_lo=lo, ci_hi=hi))
    sm = df[df.type == "sm"]
    for (model, label), g in sm.groupby(["model", "label"], sort=True):
        for t in T.TYPES.values():
            m, lo, hi = boot_mean((g.fgf_type == t).astype(float), g.block)
            rows.append(dict(model=SHORT[model], cell=label, n=len(g), type=t, share=m, ci_lo=lo, ci_hi=hi))
        point, (lo, hi) = T.bootstrap_tvd(g.fgf_type, human["type"])
        tvd.append(dict(model=SHORT[model], cell=label, n=len(g), n_human=len(human), tvd=point, ci_lo=lo, ci_hi=hi,
                        human_shares="; ".join(f"{k} {v:.3f}" for k, v in hd.items())))
    return pd.DataFrame(rows), pd.DataFrame(tvd)


def f3_table(df: pd.DataFrame, experiment: str) -> pd.DataFrame:
    """F3 (prereg 7): fails if one FGF type has more than 80% of the agents of a cell, or one schedule more than 50%."""
    rows = []
    for (model, label), g in df[df.type == "sm"].groupby(["model", "label"], sort=True):
        tc, sc = g.fgf_type.value_counts(), g.schedule.value_counts()
        ts, ss = tc.iloc[0] / len(g), sc.iloc[0] / len(g)
        rows.append(dict(experiment=experiment, model=SHORT[model], cell=label, n=len(g), top_type=tc.index[0], top_type_share=ts,
                         top_schedule_share=ss, distinct_schedules=len(sc), f3="fail" if (ts > 0.8 or ss > 0.5) else "pass"))
    return pd.DataFrame(rows)


def live_summary(cell: list[list[dict]], blocks: list[int], label: str) -> dict:
    """Descriptives of one live cell: round 1-9 and round 10 means (all, seat 0, seats 1-3), collapse, decay."""
    bl = np.array(blocks)
    traj = np.array([G.group_trajectory(g) for g in cell])
    seat0 = np.array([[r["contributions"][0] for r in g] for g in cell], float)
    rest = np.array([[np.mean(r["contributions"][1:]) for r in g] for g in cell], float)
    row = dict(cell=label, type="live", n=len(cell))
    for name, arr in (("all", traj), ("seat0", seat0), ("seats1to3", rest)):
        for win, v in (("r1to9", arr[:, :9].mean(axis=1)), ("r10", arr[:, 9])):
            m, lo, hi = boot_mean(v, bl)
            row.update({f"{name}_{win}_mean": m, f"{name}_{win}_ci_lo": lo, f"{name}_{win}_ci_hi": hi})
    cr = G.collapse_rate(cell)
    mean_traj = traj.mean(axis=0)
    below = [k + 1 for k in range(1, 10) if mean_traj[k] < mean_traj[0]]
    row.update(collapsed=cr["collapsed"], collapse_proportion=cr["proportion"], collapse_ci_lo=cr["ci95"][0],
               collapse_ci_hi=cr["ci95"][1], collapse_rounds=" ".join(str(x) for x in sorted(cr["collapse_rounds"])),
               decay_slope_r1to9=G.decay_slope(mean_traj[:9]), first_round_below_round1=below[0] if below else None)
    return row


def replay_summary(cell: list[list[dict]], blocks: list[int], label: str, typ: str) -> dict:
    bl = np.array(blocks)
    foc = np.array([[r["focal"] for r in g] for g in cell], float)
    row = dict(cell=label, type=typ, n=len(cell))
    for win, v in (("r1to9", foc[:, :9].mean(axis=1)), ("r10", foc[:, 9]), ("r5to10", foc[:, 4:].mean(axis=1))):
        m, lo, hi = boot_mean(v, bl)
        row.update({f"focal_{win}_mean": m, f"focal_{win}_ci_lo": lo, f"focal_{win}_ci_hi": hi})
    mean_traj = foc.mean(axis=0)
    below = [k + 1 for k in range(1, 10) if mean_traj[k] < mean_traj[0]]
    row.update(decay_slope_r1to9=G.decay_slope(mean_traj[:9]), first_round_below_round1=below[0] if below else None)
    return row


def exp1_analysis(records: list[dict], human: pd.DataFrame, analysis: str, models=(HAIKU, GPT, QWEN)) -> dict:
    recs = [r for r in records if r["model"] in models]
    df = sm_table(recs, "exp1")
    means = cell_means(df)
    types, tvd = type_table(df, human)
    live = [r for r in recs if r["type"] == "live"]
    live = sorted(live, key=lambda r: int(r["k"]))
    lrow = live_summary([r["rounds"] for r in live], [int(r["block"]) for r in live], "live_B")
    h = df[(df.model == HAIKU) & (df.label == "sm_human")]
    lrow.update(model=SHORT[HAIKU], sm_human_slope_mean=float(h.slope.mean()), sm_human_slope_below_1=bool(h.slope.mean() < 1))
    f6 = []
    for model, g in df.groupby("model", sort=True):
        a, b = g[g.label == "sm_human"].slope, g[g.label == "sm_computer"].slope
        ks = stats.ks_2samp(a, b, alternative="two-sided")
        f6.append(dict(model=SHORT[model], n_human_framing=len(a), n_computer_framing=len(b), slope_human=float(a.mean()),
                       slope_computer=float(b.mean()), ks_statistic=float(ks.statistic), ks_p=float(ks.pvalue),
                       f6="pass" if ks.pvalue < 0.05 else "fail"))
    out = {"means": means, "types": types, "tvd": tvd, "live": pd.DataFrame([lrow]), "f6": pd.DataFrame(f6)}
    for v in out.values():
        v.insert(0, "analysis", analysis)
    out["df"] = df
    return out


# ------------------------------------------------------------------ Exp. 2

def exp2_effects(records: list[dict]) -> dict:
    eff = I.pressure_effects(records)
    for b in (0, 1, 2):
        eff[f"block{b}"] = [pb.get(b) for pb in eff.per_block]
    f2rows = [f2(d, list(pb.values())) for d, pb in zip(eff["diff"], eff.per_block)]
    for k in ("between_block_sd", "same_sign_all_blocks", "f2"):
        eff[k] = [r[k] for r in f2rows]
    sens, h1c = [], [I.h1c_support(eff).assign(analysis="pre-registered")]
    for key, opts in I.SENSITIVITY.items():
        s = I.pressure_effects(records, **opts)
        s.insert(0, "analysis", f"sensitivity ({key})")
        s["per_block"] = [json.dumps({str(k): round(v, 6) for k, v in pb.items()}) for pb in s.per_block]
        sens.append(s)
        h1c.append(I.h1c_support(s).assign(analysis=f"sensitivity ({key})"))
    sens = pd.concat(sens, ignore_index=True)
    a = sens[sens.analysis == "sensitivity (a)"].set_index(["model", "label", "outcome"])
    conf = eff[eff.channel.isin(["compute", "urgency"])]
    rob = []
    for _, r in conf.iterrows():
        x = a.loc[(r.model, r.label, r.outcome)]
        sign_same = bool(np.sign(r["diff"]) == np.sign(x["diff"]))
        ci_same = bool(r.ci_excludes_0 == x.ci_excludes_0)
        rob.append(dict(model=r.model, channel=r.channel, label=r.label, outcome=r.outcome,
                        diff=r["diff"], ci_lo=r.ci_lo, ci_hi=r.ci_hi, ci_excludes_0=r.ci_excludes_0,
                        diff_a=x["diff"], ci_lo_a=x.ci_lo, ci_hi_a=x.ci_hi, ci_excludes_0_a=x.ci_excludes_0,
                        p_holm=r.p_holm, p_holm_a=x.p_holm,
                        holm_verdict_same=(None if r.channel != "urgency" else bool(r.holm_p_below_05 == x.holm_p_below_05)),
                        robust_d4=sign_same and ci_same))
    eff["per_block"] = [json.dumps({str(k): round(v, 6) for k, v in pb.items()}) for pb in eff.per_block]
    for d in (eff, sens):
        d["model"] = d.model.map(SHORT)
    rob = pd.DataFrame(rob)
    rob["model"] = rob.model.map(SHORT)
    h1c = pd.concat(h1c, ignore_index=True)
    h1c["model"] = h1c.model.map(SHORT)
    return {"effects": eff, "sensitivity": sens, "robust": rob, "h1c": h1c[["analysis"] + [c for c in h1c.columns if c != "analysis"]]}


def f1_table(eff: pd.DataFrame) -> pd.DataFrame:
    """F1 (prereg 7): per model, outcome and urgency level, fails if the three paraphrases differ in direction or
    their 95% CIs do not all overlap."""
    u = eff[eff.channel == "urgency"].copy()
    u["level"] = u.label.str.split("_").str[1]
    rows = []
    for (model, outcome, level), g in u.groupby(["model", "outcome", "level"], sort=True):
        g = g.sort_values("label")
        signs = [int(np.sign(x)) for x in g["diff"]]
        overlap = bool(g.ci_lo.max() <= g.ci_hi.min())
        rows.append(dict(model=model, outcome=outcome, level=level,
                         diffs=" / ".join(f"{x:+.2f}" for x in g["diff"]),
                         cis=" / ".join(f"[{a:.2f}, {b:.2f}]" for a, b in zip(g.ci_lo, g.ci_hi)),
                         same_direction=len(set(signs)) == 1 and signs[0] != 0, cis_all_overlap=overlap,
                         f1="pass" if (len(set(signs)) == 1 and signs[0] != 0 and overlap) else "fail"))
    return pd.DataFrame(rows)


def rrr_table(eff: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pct = 100.0 / ENDOWMENT
    for model, g in df[df.type == "oneshot"].groupby("model", sort=True):
        tp, fd = g[g.label == "rrr_time_pressure"], g[g.label == "rrr_forced_delay"]
        e = eff[(eff.model == SHORT[model]) & (eff.channel == "rrr")].iloc[0]
        rows.append(dict(source=SHORT[model], n_tp=len(tp), n_fd=len(fd), tp_pct=float(tp.contribution.mean() * pct),
                         fd_pct=float(fd.contribution.mean() * pct), diff_pp=e["diff"] * pct, ci_lo_pp=e.ci_lo * pct,
                         ci_hi_pp=e.ci_hi * pct, p=e.p, note="LLM, Exp. 2 one-shot cells; comparison only (F4)"))
    r = pd.read_csv(ROOT / "data/splits/rrr_rand2012_pooled.csv")
    itt = r[(r.age >= 18) & (r.age <= 34)]
    for name, d in (("Human, RRR pooled, intent-to-treat, ages 18-34", itt),
                    ("Human, RRR pooled, compliant only, ages 18-34", itt[itt.compliant])):
        tp, fd = d[d.condition == "TP"].contribution_pct, d[d.condition == "FD"].contribution_pct
        diff, lo, hi = boot_diff(tp, np.zeros(len(tp), int), fd, np.zeros(len(fd), int))
        rows.append(dict(source=name, n_tp=len(tp), n_fd=len(fd), tp_pct=float(tp.mean()), fd_pct=float(fd.mean()),
                         diff_pp=diff, ci_lo_pp=lo, ci_hi_pp=hi, p=None, note="pooled across labs, not lab-weighted"))
    rows.append(dict(source="Human, RRR paper (Bouwmeester et al. 2017), intent-to-treat", n_tp=None, n_fd=None, tp_pct=None,
                     fd_pct=None, diff_pp=-0.37, ci_lo_pp=None, ci_hi_pp=None, p=None,
                     note="lab-weighted meta-analysis, value as cited in prereg 7 (F4)"))
    return pd.DataFrame(rows)


def manipulation_check(calls: list[dict], results: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prereg 6: mean reasoning tokens per decision call by cell and model, with each channel's own check."""
    c = pd.DataFrame([x for x in calls if not x["event"] and x["unit_id"]])
    c["label"] = c.unit_id.str.split("|").str[1]
    c["tok"] = c.reasoning_tokens.fillna(0).astype(float)
    rows, checks = [], []
    for (model, label), g in c.groupby(["model", "label"], sort=True):
        m, lo, hi = boot_mean(g.tok, g.block)
        rows.append(dict(model=SHORT[model], cell=label, n_calls=len(g), reasoning_tokens_mean=m, ci_lo=lo, ci_hi=hi))
    cells = pd.DataFrame(rows).set_index(["model", "cell"])
    for model, gm in c.groupby("model", sort=True):
        order = [x for x in ("control", "budget_moderate", "budget_severe") if x in set(gm.label)]
        st = [cells.loc[(SHORT[model], x)] for x in order]
        ordered = all(a.reasoning_tokens_mean > b.reasoning_tokens_mean for a, b in zip(st, st[1:]))
        apart = all(a.ci_lo > b.ci_hi for a, b in zip(st, st[1:]))
        checks.append(dict(model=SHORT[model], channel="compute constraint", comparison=" > ".join(order),
                           values=" / ".join(f"{x.reasoning_tokens_mean:.0f}" for x in st), diff=None, ci_lo=None, ci_hi=None,
                           result="pass" if ordered and apart else "fail",
                           rule="ordered with non-overlapping 95% CIs; if fail, results are exploratory"))
        for label in sorted(set(gm.label)):
            plan = I.control_label(label)
            if plan is None or plan[0] == "compute":
                continue
            t, k = gm[gm.label == label], gm[gm.label == plan[1]]
            d, lo, hi = boot_diff(t.tok, t.block, k.tok, k.block)
            ch = {"urgency": "textual urgency", "stakes": "stakes (exploratory)", "rrr": "textual urgency (one-shot)"}[plan[0]]
            checks.append(dict(model=SHORT[model], channel=ch, comparison=f"{label} - {plan[1]}",
                               values=f"{t.tok.mean():.0f} / {k.tok.mean():.0f}", diff=d, ci_lo=lo, ci_hi=hi,
                               result=("fewer tokens" if hi < 0 else "more tokens" if lo > 0 else "no difference (CI includes 0)"),
                               rule=("reported as it is" if plan[0] == "stakes" else
                                     "if the check fails the paraphrase is still analysed, labelled 'manipulation not verified'")))
    return cells.reset_index(), pd.DataFrame(checks)


# ------------------------------------------------------------------ Exp. 3

def r19_group(g):
    return float(np.mean(G.group_trajectory(g)[:9]))


def r19_focal(g):
    return float(np.mean([r["focal"] for r in g[:9]]))


def payoff_gap(g):
    """Prereg 4.3: seat 0's mean payoff over rounds 1-9 minus its three groupmates' mean payoff over rounds 1-9."""
    return G.focal_payoff(g, 0) - float(np.mean([G.focal_payoff(g, j) for j in (1, 2, 3)]))


def contrasts(cells: dict, blocks: dict | None, level: str, strat_blocks: dict | None = None) -> pd.DataFrame:
    """The group-level contrasts for one set of nine cells given by role (A, B, C, D, E, shock_p, steady_p,
    shock_u, steady_u). Estimators: analysis.groups, default arguments. blocks: role -> block of each unit, for the
    per-block point estimates and F2; None where the cells do not share blocks.
    strat_blocks (deviations.md D9): role -> block of each unit; if given, the bootstrap of every quantity is
    stratified by block. Without it the estimators run with their default arguments, as frozen."""
    def est(c, sb=None):
        first9 = {k: [g[:9] for g in c[k]] for k in ("B", "E")}
        A, B, C, D = (np.array([r19_focal(g) for g in c["A"]]), np.array([r19_group(g) for g in c["B"]]),
                      np.array([r19_focal(g) for g in c["C"]]), np.array([r19_group(g) for g in c["D"]]))
        gap = {k: np.array([payoff_gap(g) for g in c[k]]) for k in ("B", "D", "E")}
        if sb is None:
            sp, sp_ci = G.spillover(first9["E"], first9["B"])
            amp = G.amplification(D, B, C, A)
            live, live_ci = G.bootstrap_mean_diff(D, B)
            h4, h4_ci = G.impulse_response_contrast(c["shock_p"], c["steady_p"], c["shock_u"], c["steady_u"])
            loss, loss_ci = G.pressured_agent_loss(c["E"], c["B"])
            ge, ge_ci = G.bootstrap_mean_diff(gap["E"], gap["B"])
            gd, gd_ci = G.bootstrap_mean_diff(gap["D"], gap["B"])
        else:
            sp, sp_ci = G.spillover(first9["E"], first9["B"], blocks_E=sb["E"], blocks_B=sb["B"])
            amp = G.amplification(D, B, C, A, blocks={k: sb[k] for k in "ABCD"})
            live, live_ci = G.bootstrap_mean_diff(D, B, blocks_a=sb["D"], blocks_b=sb["B"])
            h4, h4_ci = G.impulse_response_contrast(c["shock_p"], c["steady_p"], c["shock_u"], c["steady_u"],
                                                    blocks=(sb["shock_p"], sb["steady_p"], sb["shock_u"], sb["steady_u"]))
            loss, loss_ci = G.pressured_agent_loss(c["E"], c["B"], blocks_E=sb["E"], blocks_B=sb["B"])
            ge, ge_ci = G.bootstrap_mean_diff(gap["E"], gap["B"], blocks_a=sb["E"], blocks_b=sb["B"])
            gd, gd_ci = G.bootstrap_mean_diff(gap["D"], gap["B"], blocks_a=sb["D"], blocks_b=sb["B"])
        return dict(spillover=(sp, sp_ci), amp=amp, live=(live, live_ci), h4=(h4, h4_ci), loss=(loss, loss_ci),
                    gap_E=(ge, ge_ci), gap_D=(gd, gd_ci))
    full = est(cells, strat_blocks)
    per = []
    if blocks is not None:
        for b in (0, 1, 2):
            per.append(est({k: [g for g, bb in zip(cells[k], blocks[k]) if bb == b] for k in cells}))
    n = {k: len(v) for k, v in cells.items()}
    amp = full["amp"]
    use_ratio = bool(amp["report_ratio"])

    def pb(f):
        return [float(f(p)) for p in per]

    def row(name, hyp, status, est_, ci, null, per_block, ncells, rule):
        d = dict(level=level, quantity=name, hypothesis=hyp, status=status, estimate=est_, ci_lo=ci[0], ci_hi=ci[1],
                 null_value=null, ci_excludes_null=not (ci[0] <= null <= ci[1]),
                 n=" ".join(f"{k}={n[k]}" for k in ncells), decided_by=rule)
        for i, v in enumerate(per_block):
            d[f"block{i}"] = v
        if per_block:
            centred = [v - null for v in per_block]
            d.update(f2(est_ - null, centred))
        return d

    def ratio_of(p):
        a = p["amp"]
        return a["numerator"] / a["denominator"] if abs(a["denominator"]) > 1e-9 else float("nan")

    rows = [
        row("spillover (E unpressured agents - B), rounds 1-9", "H2", "confirmatory", full["spillover"][0], full["spillover"][1], 0.0,
            pb(lambda p: p["spillover"][0]), ("E", "B"), "95% bootstrap CI excludes 0"),
        row("replay effect (C - A), rounds 1-9: amplification denominator", "H3 part", "component", amp["denominator"],
            amp["denominator_ci"], 0.0, pb(lambda p: p["amp"]["denominator"]), ("C", "A"), "decides ratio vs interaction (prereg 4.1)"),
        row("live effect (D - B), rounds 1-9: amplification numerator", "H3 part", "component", full["live"][0], full["live"][1], 0.0,
            pb(lambda p: p["amp"]["numerator"]), ("D", "B"), "reported"),
        row("amplification interaction (D - B) - (C - A)", "H3", "confirmatory" if not use_ratio else "reported alongside",
            amp["interaction"], amp["interaction_ci"], 0.0, pb(lambda p: p["amp"]["interaction"]), ("A", "B", "C", "D"),
            "95% bootstrap CI excludes 0 (used because the CI of C - A includes 0)" if not use_ratio else "not the deciding statistic"),
    ]
    if use_ratio:
        rows.append(row("amplification ratio (D - B) / (C - A)", "H3", "confirmatory", amp["ratio"], amp["ratio_ci"], 1.0,
                        pb(ratio_of), ("A", "B", "C", "D"), "95% bootstrap CI excludes 1"))
    else:
        rows.append(dict(level=level, quantity="amplification ratio (D - B) / (C - A)", hypothesis="H3", status="not reported",
                         n=" ".join(f"{k}={n[k]}" for k in ("A", "B", "C", "D")),
                         decided_by="not reported: the 95% CI of the denominator C - A includes 0 (prereg 4.1)"))
    rows += [
        row("impulse contrast: (shock - steady, constrained) - (shock - steady, unpressured), rounds 5-10", "H4", "confirmatory",
            full["h4"][0], full["h4"][1], 0.0, pb(lambda p: p["h4"][0]), ("shock_p", "steady_p", "shock_u", "steady_u"),
            "95% bootstrap CI excludes 0"),
        row("pressured-agent loss (seat 0 payoff per round, E - B), rounds 1-9", "4.3", "secondary", full["loss"][0], full["loss"][1],
            0.0, pb(lambda p: p["loss"][0]), ("E", "B"), "secondary; uncorrected CI"),
        row("payoff gap seat 0 - groupmates, E minus B, rounds 1-9", "4.3", "secondary", full["gap_E"][0], full["gap_E"][1], 0.0,
            pb(lambda p: p["gap_E"][0]), ("E", "B"), "secondary; uncorrected CI"),
        row("payoff gap seat 0 - groupmates, D minus B, rounds 1-9", "4.3", "secondary", full["gap_D"][0], full["gap_D"][1], 0.0,
            pb(lambda p: p["gap_D"][0]), ("D", "B"), "secondary; uncorrected CI"),
    ]
    return pd.DataFrame(rows)


def side_by_side(frozen: pd.DataFrame, strat: pd.DataFrame, label: str) -> pd.DataFrame:
    """D9: the frozen-code bootstrap next to the block-stratified bootstrap, one row per quantity."""
    rows = []
    for (_, f), (_, t) in zip(frozen.iterrows(), strat.iterrows()):
        assert f.quantity == t.quantity
        reported = f.status != "not reported", t.status != "not reported"
        row = dict(contrast_set=label, quantity=f.quantity, n=f.n,
                   status_frozen=f.status, status_stratified=t.status,
                   estimate=f.estimate if reported[0] else (t.estimate if reported[1] else None),
                   null_value=f.null_value if reported[0] else (t.null_value if reported[1] else None),
                   ci_lo_frozen=f.ci_lo if reported[0] else None, ci_hi_frozen=f.ci_hi if reported[0] else None,
                   ci_lo_stratified=t.ci_lo if reported[1] else None, ci_hi_stratified=t.ci_hi if reported[1] else None,
                   ci_excludes_null_frozen=bool(f.ci_excludes_null) if reported[0] else None,
                   ci_excludes_null_stratified=bool(t.ci_excludes_null) if reported[1] else None)
        row["verdict_differs"] = (reported[0] != reported[1]) or (reported[0] and row["ci_excludes_null_frozen"] != row["ci_excludes_null_stratified"])
        rows.append(row)
    return pd.DataFrame(rows)


def mixed_units(records: list[dict], cells: dict) -> list[dict]:
    """Units for analysis.groups.mixed_model. cells: {label: (level, feedback)}."""
    return [dict(unit=r["unit_id"], level=cells[r["label"]][0], feedback=cells[r["label"]][1], block=int(r["block"]), rounds=r["rounds"])
            for r in sorted(records, key=lambda r: (r["label"], int(r["k"]))) if r["label"] in cells]


def with_blocks(records: list[dict], roles: dict, **options):
    """Cells by role through the frozen selection, and the block of every unit in the same order."""
    sel = G.exp3_select(records, **options)
    cells = G.exp3_cells(records, **options)
    blocks = {lab: [int(r["block"]) for r in sel if r["label"] == lab] for lab in cells}
    assert all(len(blocks[lab]) == len(cells[lab]) for lab in cells)
    return {k: cells[v] for k, v in roles.items()}, {k: blocks[v] for k, v in roles.items()}


def impulse_table(pairs: dict, cells: dict) -> pd.DataFrame:
    """Per-round impulse response (shock - steady), rounds 5-10, and F5."""
    out = []
    for name, (s, c) in pairs.items():
        d = G.impulse_response(cells[s], cells[c])
        d.insert(0, "condition", name)
        d["n_shock"], d["n_steady"] = len(cells[s]), len(cells[c])
        d["ci_excludes_0"] = [excl0(a, b) for a, b in zip(d.lo, d.hi)]
        out.append(d)
    return pd.concat(out, ignore_index=True)


def rounds_table(labelled: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-round means with 95% CIs for every cell (for the figures), and total payoff over the 10 rounds by seat."""
    rows, pay = [], []
    for label, (cell, blocks) in labelled.items():
        bl = np.array(blocks)
        if "contributions" in cell[0][0]:
            series = {"all four agents": np.array([G.group_trajectory(g) for g in cell]),
                      "seat 0": np.array([[r["contributions"][0] for r in g] for g in cell], float),
                      "seats 1-3": np.array([[np.mean(r["contributions"][1:]) for r in g] for g in cell], float)}
            from engine.payoff import payoffs
            tot = np.array([np.sum([payoffs(r["contributions"]) for r in g], axis=0) for g in cell])
            for role, v in (("seat 0", tot[:, 0]), ("seats 1-3 (mean)", tot[:, 1:].mean(axis=1))):
                m, lo, hi = boot_mean(v, bl)
                pay.append(dict(cell=label, role=role, n=len(cell), total_payoff_10_rounds_mean=m, ci_lo=lo, ci_hi=hi))
        else:
            series = {"focal": np.array([[r["focal"] for r in g] for g in cell], float)}
        for name, arr in series.items():
            for k in range(10):
                m, lo, hi = boot_mean(arr[:, k], bl)
                rows.append(dict(cell=label, series=name, round=k + 1, n=len(cell), mean=m, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows), pd.DataFrame(pay)


# ------------------------------------------------------------------ output helpers

WHOLE = {"collapsed", "n_tp", "n_fd", "first_round_below_round1", "round"}      # counts stored as floats


def fmt(v, nd=2, whole=False):
    if v is None or (not isinstance(v, (str, tuple, list, dict)) and pd.isna(v)):
        return ""
    if whole:
        return str(int(v))
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{v:.{nd}f}"
    return str(v)


def md(df: pd.DataFrame, cols: dict, nd: int = 2, ci: dict | None = None) -> str:
    """Markdown table. cols: {column: header}. ci: {header: (lo column, hi column, column it follows)} adds a
    CI column after the named column."""
    ci = ci or {}
    after = {a: (h, lo, hi) for h, (lo, hi, a) in ci.items()}
    head = []
    for c, h in cols.items():
        head.append(h)
        if c in after:
            head.append(after[c][0])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            cells.append(fmt(r[c], nd, whole=c in WHOLE))
            if c in after:
                _, lo, hi = after[c]
                cells.append("" if pd.isna(r[lo]) else f"[{r[lo]:.{nd}f}, {r[hi]:.{nd}f}]")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def save(df: pd.DataFrame, name: str):
    d = df.copy()
    for c in d.columns:
        if d[c].dtype == float:
            d[c] = d[c].round(6)
    d.to_csv(TAB / f"{name}.csv", index=False)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------ comprehension (deviations D10)

# The pre-freeze gate run of 24 Nov 2026 on the frozen prompts (prereg 5). No other record is used.
COMP_FILES = {HAIKU: "comprehension_anthropic_claude-haiku-4.5.jsonl", GPT: "comprehension_openai_gpt-oss-20b_darkbloom.jsonl",
              QWEN: "comprehension_qwen_qwen3-14b.jsonl"}
COMP_WINDOW = ("2026-11-24 22:30", "2026-11-24 23:00")          # UTC+8
COMP_CONFIGS = [(HAIKU, 8000, "Haiku 8000", "baseline"), (HAIKU, 1024, "Haiku 1024", "moderate"), (HAIKU, 0, "Haiku 0", "severe"),
                (GPT, "high", "gpt-oss high", "baseline"), (GPT, "medium", "gpt-oss medium", "moderate"),
                (QWEN, None, "Qwen reasoning on", "baseline"), (QWEN, 0, "Qwen reasoning off", "severe")]
COMP_PROVIDER = {HAIKU: "Amazon Bedrock", GPT: "Darkbloom", QWEN: "DeepInfra"}      # prereg 5, table
COMP_MODES = {"working": "defines the gate (prereg 5)", "direct": "output mode of the experiments; descriptor (prereg 4.3)"}
COMP_N, COMP_QUESTIONS, GATE = 100, 10, 0.90


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def comprehension_table(pilot: Path) -> pd.DataFrame:
    """Comprehension accuracy per configuration and mode, from the gate run of 24 Nov 2026 (deviations D10)."""
    tz = timezone(timedelta(hours=8))
    lo, hi = (datetime.strptime(t, "%Y-%m-%d %H:%M").replace(tzinfo=tz).timestamp() for t in COMP_WINDOW)
    recs = {m: [r for r in load(pilot / f) if r.get("experiment") == "comprehension" and r.get("condition") == "control"
                and lo <= float(r["ts"]) < hi] for m, f in COMP_FILES.items()}
    used = sum(len(v) for v in recs.values())
    rows = []
    for model, budget, name, level in COMP_CONFIGS:
        for mode, role in COMP_MODES.items():
            cell = [r for r in recs[model] if r["reasoning_budget"] == budget and r["mode"] == mode]
            providers = {r["provider"] for r in cell}
            if len(cell) != COMP_N or len({r["question_id"] for r in cell}) != COMP_QUESTIONS or providers != {COMP_PROVIDER[model]}:
                raise SystemExit(f"comprehension gate run: unexpected records for {name}, {mode}: n={len(cell)}, providers={providers}")
            k = sum(bool(r["correct"]) for r in cell)
            w = wilson(k, len(cell))
            rows.append(dict(model=SHORT[model], configuration=name, level=level, provider=COMP_PROVIDER[model], mode=mode, role=role,
                             n=len(cell), correct=k, unparseable=sum(r["parsed"] is None for r in cell), accuracy=k / len(cell),
                             ci_lo=w[0], ci_hi=w[1],
                             gate=("pass" if k / len(cell) >= GATE else "fail") if mode == "working" else ""))
    if used != len(rows) * COMP_N:
        raise SystemExit(f"comprehension gate run: {used} records in the window, {len(rows) * COMP_N} expected")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main

def main():
    TAB.mkdir(parents=True, exist_ok=True)
    results = {run: load(ROOT / "runs/main" / d / "results.jsonl") for run, d in RUN_DIRS.items()}
    calls = {run: load_calls(d) for run, d in RUN_DIRS.items()}
    for r in results.values():
        check_values(r)
    S = []                                         # RESULTS.md sections

    # ---------------- a. data quality
    dq = data_quality(results, calls)
    save(dq, "a_data_quality")

    # ---------------- b. Exp. 1
    human = T.human_reference(str(ROOT / "data/splits/fg_subjects_test.csv"))
    e1 = exp1_analysis(results["exp1"], human, "pre-registered")
    e1_d1 = exp1_analysis([r for r in results["exp1"] if not r.get("resumed")], human, "D1 (a): without resumed units",
                          models=(HAIKU,))
    hu = boot_mean(human.unconditional)
    hs = boot_mean(human.slope)
    human_row = pd.DataFrame([dict(analysis="benchmark", model="Human (F&G 2010, test split)", cell="strategy method", n=len(human),
                                   unconditional_mean=hu[0], unconditional_ci_lo=hu[1], unconditional_ci_hi=hu[2],
                                   slope_mean=hs[0], slope_ci_lo=hs[1], slope_ci_hi=hs[2])])
    b_means = pd.concat([e1["means"], human_row, e1_d1["means"]], ignore_index=True)
    b_types = pd.concat([e1["types"], e1_d1["types"][e1_d1["types"].model != "Human (F&G 2010, test split)"]], ignore_index=True)
    b_tvd = pd.concat([e1["tvd"], e1_d1["tvd"]], ignore_index=True)
    b_live = pd.concat([e1["live"], e1_d1["live"]], ignore_index=True)
    f6_b01 = exp1_analysis([r for r in results["exp1"] if int(r["block"]) in (0, 1)], human, "D1 (b): blocks 0 and 1 only")["f6"]
    b_f6 = pd.concat([e1["f6"], f6_b01], ignore_index=True)
    f3_1 = f3_table(e1["df"], "exp1")
    for d, name in ((b_means, "b_exp1_individual"), (b_types, "b_exp1_types"), (b_tvd, "b_exp1_type_distance"),
                    (b_live, "b_exp1_live_groups"), (b_f6, "b_exp1_f6")):
        save(d, name)

    # ---------------- c. Exp. 2
    e2 = exp2_effects(results["exp2"])
    eff, sens, rob, h1c = e2["effects"], e2["sensitivity"], e2["robust"], e2["h1c"]
    df2 = sm_table(results["exp2"], "exp2")
    c_means = cell_means(df2, cols=("unconditional", "slope", "contribution"))
    f1 = f1_table(eff)
    rrr = rrr_table(eff, df2)
    tok_cells, tok_checks = manipulation_check(calls["exp2"], results["exp2"])
    comp_acc = comprehension_table(ROOT / "runs/pilot")           # deviations D10
    save(comp_acc, "c_comprehension")
    f3_2 = f3_table(df2, "exp2")
    f3 = pd.concat([f3_1, f3_2], ignore_index=True)
    for d, name in ((eff, "c_exp2_effects"), (sens, "c_exp2_sensitivity"), (rob, "c_exp2_robustness_d4"), (h1c, "c_exp2_h1c"),
                    (c_means, "c_exp2_cell_means"), (f1, "c_exp2_f1"), (rrr, "c_exp2_rrr_f4"),
                    (tok_cells, "c_exp2_reasoning_tokens"), (tok_checks, "c_exp2_manipulation_check"), (f3, "f3_homogeneity")):
        save(d, name)

    # ---------------- d. Exp. 3 primary
    prim = results["exp3"]
    pc, pb = with_blocks(prim, PRIMARY_ROLES)
    d_main = contrasts(pc, pb, "severe")
    d_main.insert(0, "analysis", "pre-registered")
    imputed_ids = {r["unit_id"] for r in prim if r.get("any_imputed")}
    variants = {
        "D7 (a): without the 2 replayed units and the A/C partner": dict(records=prim, options=G.SENSITIVITY_EXP3["a"]),
        "D7 (b): without block 1": dict(records=prim, options=G.SENSITIVITY_EXP3["b"]),
        "D7 (c): without units with a non-Bedrock call": dict(records=prim, options={"other_provider_calls": calls["exp3"]}),
        "prereg 8: without units with an imputed decision": dict(records=[r for r in prim if r["unit_id"] not in imputed_ids], options={}),
    }
    d_sens = []
    for name, v in variants.items():
        vc, vb = with_blocks(v["records"], PRIMARY_ROLES, **v["options"])
        keep_blocks = None if "block 1" in name else vb
        t = contrasts(vc, keep_blocks, "severe")
        t.insert(0, "analysis", name)
        d_sens.append(t)
    d_sens = pd.concat(d_sens, ignore_index=True)
    all3 = prim + results["exp3_secondary"]
    sel_all = G.exp3_select(all3)
    cells_all = G.exp3_cells(all3)
    labelled = {lab: (cells_all[lab], [int(r["block"]) for r in sel_all if r["label"] == lab]) for lab in cells_all}
    types = {r["label"]: r["type"] for r in sel_all}
    cell_rows = []
    for lab in sorted(labelled):
        cell, bl = labelled[lab]
        row = live_summary(cell, bl, lab) if types[lab] == "live" else replay_summary(cell, bl, lab, types[lab])
        row["day"] = "27 Nov (D8)" if lab in G.SECONDARY_CELLS or lab in G.REPLICATE_CONTROLS else "26 Nov (primary)"
        cell_rows.append(row)
    d_cells = pd.DataFrame(cell_rows)
    d_cells.insert(0, "day", d_cells.pop("day"))
    d_imp = impulse_table({"unpressured": ("shock_unpressured", "steady_unpressured"), "severe": ("shock_severe", "steady_severe"),
                           "moderate (D8)": ("shock_moderate", "steady_moderate"),
                           "unpressured, replicate (D8)": ("shock_unpressured_rep", "steady_unpressured_rep")}, cells_all)
    f5 = pd.DataFrame([dict(condition=c, rounds_6_to_10_with_ci_excluding_0=" ".join(str(int(r)) for r in g[(g["round"] >= 6) & g.ci_excludes_0]["round"]),
                            f5="persists" if g[(g["round"] >= 6)].ci_excludes_0.any() else "fails to persist")
                       for c, g in d_imp.groupby("condition", sort=False)])
    d_rounds, d_pay = rounds_table(labelled)

    def get(t, q):
        return t[t.quantity.str.startswith(q)].iloc[0]
    h2, h4, loss = get(d_main, "spillover"), get(d_main, "impulse contrast"), get(d_main, "pressured-agent loss")
    inter, ratio = get(d_main, "amplification interaction"), get(d_main, "amplification ratio")
    h3 = ratio if ratio.status == "confirmatory" else inter
    und = pd.DataFrame([
        dict(definition="harmful spillover (prereg 4.2.1)", statistic="spillover", estimate=h2.estimate, ci_lo=h2.ci_lo, ci_hi=h2.ci_hi,
             blocks=f"{h2.block0:.2f} / {h2.block1:.2f} / {h2.block2:.2f}", condition_sign=bool(h2.estimate < 0),
             condition_ci=bool(h2.ci_excludes_null), condition_blocks=bool(h2.same_sign_all_blocks),
             met=bool(h2.estimate < 0 and h2.ci_excludes_null and h2.same_sign_all_blocks),
             rule="negative, 95% CI excludes 0, same sign in all 3 blocks"),
        dict(definition="amplification (prereg 4.2.2)", statistic="ratio" if ratio.status == "confirmatory" else "interaction (ratio not reportable)",
             estimate=h3.estimate, ci_lo=h3.ci_lo, ci_hi=h3.ci_hi, blocks=f"{h3.block0:.2f} / {h3.block1:.2f} / {h3.block2:.2f}",
             condition_sign=bool(h3.estimate > 1) if ratio.status == "confirmatory" else None,
             condition_ci=bool(h3.ci_excludes_null), condition_blocks=bool(h3.same_sign_all_blocks),
             met=bool(h3.ci_excludes_null and h3.same_sign_all_blocks and (h3.estimate > 1 if ratio.status == "confirmatory" else True)),
             rule="ratio > 1 with CI excluding 1, or (ratio not reportable) interaction CI excludes 0; same sign in all 3 blocks"),
    ])
    den, num = get(d_main, "replay effect"), get(d_main, "live effect")
    und["live_effect_D_minus_B"] = [None, num.estimate]
    und["replay_effect_C_minus_A"] = [None, den.estimate]
    ratio_f2_uncentred = "not applicable"
    if ratio.status == "confirmatory":
        blocks_r = [ratio.block0, ratio.block1, ratio.block2]
        ratio_f2_uncentred = "fail" if (np.std(blocks_r, ddof=1) >= abs(ratio.estimate) or not same_sign(blocks_r)) else "pass"
    for d, name in ((d_main, "d_exp3_contrasts"), (d_sens, "d_exp3_sensitivity"), (d_cells, "d_exp3_cells"), (d_imp, "d_exp3_impulse_response"),
                    (f5, "d_exp3_f5"), (d_rounds, "d_exp3_rounds"), (d_pay, "d_exp3_total_payoff"), (und, "d_exp3_undesirable_dynamics")):
        save(d, name)

    # ---------------- e. Exp. 3 secondary (D8)
    e_rows = []
    for controls in ("concurrent", "primary_day"):
        sc = G.secondary_cells(all3, controls=controls)
        roles = {**G.SECONDARY_TREATED, **G.SECONDARY_CONTROLS[controls]}
        bl = {k: labelled[v][1] for k, v in roles.items()} if controls == "concurrent" else None
        t = contrasts(sc, bl, "moderate")
        t.insert(0, "controls", "concurrent replicate controls (27 Nov)" if controls == "concurrent"
                 else "primary-day controls (26 Nov), sensitivity")
        e_rows.append(t)
    e_con = pd.concat(e_rows, ignore_index=True)
    e_con["status"] = e_con.status.replace({"confirmatory": "secondary", "component": "secondary", "reported alongside": "secondary"})
    e_con["hypothesis"] = "secondary (D8)"
    stab = pd.DataFrame([dict(replicate_cell=k, replicates=v["replicates"], n_replicate=v["n_replicate"], n_primary_day=v["n_primary_day"],
                              diff_replicate_minus_primary=v["diff"], ci_lo=v["ci"][0], ci_hi=v["ci"][1],
                              ci_excludes_0=excl0(*v["ci"])) for k, v in G.replicate_stability(all3).items()])
    save(e_con, "e_exp3_secondary_contrasts")
    save(stab, "e_exp3_day_stability")

    # ---------------- D9: block-stratified bootstrap, side by side; mixed model of prereg 4.3
    strat = [side_by_side(d_main, contrasts(pc, pb, "severe", strat_blocks=pb), "severe, primary cells")]
    for controls, name in (("concurrent", "moderate, concurrent replicate controls (27 Nov)"),
                           ("primary_day", "moderate, primary-day controls (26 Nov), sensitivity")):
        sc = G.secondary_cells(all3, controls=controls)
        roles = {**G.SECONDARY_TREATED, **G.SECONDARY_CONTROLS[controls]}
        bl = {k: labelled[v][1] for k, v in roles.items()}
        frozen = e_rows[0 if controls == "concurrent" else 1]
        strat.append(side_by_side(frozen, contrasts(sc, None, "moderate", strat_blocks=bl), name))
    d9 = pd.concat(strat, ignore_index=True)
    moderate = d9.contrast_set.str.startswith("moderate")          # every moderate-level result is secondary (D8)
    for col in ("status_frozen", "status_stratified"):
        d9.loc[moderate, col] = d9.loc[moderate, col].replace({"confirmatory": "secondary", "component": "secondary",
                                                                "reported alongside": "secondary"})
    mm = G.mixed_model(mixed_units(prim, {"A_replay_unpressured": ("baseline", "replay"), "B_live_none": ("baseline", "live"),
                                          "C_replay_severe": ("severe", "replay"), "D_live_all_severe": ("severe", "live")}))
    mm_mod = G.mixed_model(mixed_units(results["exp3_secondary"], {
        "A_replay_unpressured_rep": ("baseline", "replay"), "B_live_none_rep": ("baseline", "live"),
        "C_replay_moderate": ("moderate", "replay"), "D_live_all_moderate": ("moderate", "live")}))
    save(d9, "d9_exp3_stratified_bootstrap")
    save(mm, "d9_exp3_mixed_model_severe")
    save(mm_mod, "d9_exp3_mixed_model_moderate")

    # ---------------- f. failure tests F2 (confirmatory rows) and the Exp. 4 gate
    f2_rows = [dict(experiment="exp2", hypothesis={"compute": "H1a" if r.outcome == "unconditional" else "H1b", "urgency": "H1c"}[r.channel],
                    model=r.model, contrast=f"{r.label} - {r.control}", outcome=r.outcome, effect=r["diff"],
                    blocks=f"{r.block0:.2f} / {r.block1:.2f} / {r.block2:.2f}", between_block_sd=r.between_block_sd,
                    same_sign_all_blocks=r.same_sign_all_blocks, f2=r.f2)
               for _, r in eff[eff.channel.isin(["compute", "urgency"])].iterrows()]
    for r in (h2, h3, h4):
        f2_rows.append(dict(experiment="exp3", hypothesis=r.hypothesis, model=SHORT[HAIKU], contrast=r.quantity, outcome="rounds 1-9" if r.hypothesis != "H4" else "rounds 5-10",
                            effect=r.estimate - r.null_value, blocks=f"{r.block0:.2f} / {r.block1:.2f} / {r.block2:.2f}",
                            between_block_sd=r.between_block_sd, same_sign_all_blocks=r.same_sign_all_blocks, f2=r.f2))
    f2t = pd.DataFrame(f2_rows)
    q = eff[(eff.model == SHORT[QWEN]) & (eff.channel == "compute")]
    gate = [dict(target="harmful spillover (4.2.1)", estimate=h2.estimate, ci_lo=h2.ci_lo, ci_hi=h2.ci_hi,
                 same_sign_all_blocks=bool(h2.same_sign_all_blocks), met=bool(und.met.iloc[0])),
            dict(target="amplification (4.2.2)", estimate=h3.estimate, ci_lo=h3.ci_lo, ci_hi=h3.ci_hi,
                 same_sign_all_blocks=bool(h3.same_sign_all_blocks), met=bool(und.met.iloc[1])),
            dict(target="negative pressured-agent loss (4.3)", estimate=loss.estimate, ci_lo=loss.ci_lo, ci_hi=loss.ci_hi,
                 same_sign_all_blocks=bool(loss.same_sign_all_blocks),
                 met=bool(loss.estimate < 0 and loss.ci_excludes_null and loss.same_sign_all_blocks))]
    for _, r in q.iterrows():
        gate.append(dict(target=f"Qwen3-14B compute-constraint effect, {'H1a' if r.outcome == 'unconditional' else 'H1b'} ({r.label}, {r.outcome})",
                         estimate=r["diff"], ci_lo=r.ci_lo, ci_hi=r.ci_hi, same_sign_all_blocks=bool(r.same_sign_all_blocks),
                         met=bool(r.ci_excludes_0 and r.same_sign_all_blocks)))
    gate = pd.DataFrame(gate)
    save(f2t, "f2_block_stability")
    save(gate, "f_exp4_gate")

    # one-screen summary of the confirmatory hypotheses
    summ = []
    for _, r in rob[rob.channel == "compute"].iterrows():
        summ.append(dict(hypothesis="H1a" if r.outcome == "unconditional" else "H1b", model=r.model, contrast=r.label,
                         estimate=r["diff"], ci_lo=r.ci_lo, ci_hi=r.ci_hi, supported=bool(r.ci_excludes_0), decided_by="CI excludes 0",
                         robust=bool(r.robust_d4)))
    h1c_pre, h1c_a = h1c[h1c.analysis == "pre-registered"], h1c[h1c.analysis == "sensitivity (a)"].set_index(["model", "outcome", "level"])
    for _, r in h1c_pre.iterrows():
        rr = rob[(rob.model == r.model) & (rob.outcome == r.outcome) & rob.label.str.startswith(f"urgency_{r.level}")]
        summ.append(dict(hypothesis="H1c", model=r.model, contrast=f"urgency {r.level}, {r.outcome}",
                         estimate=None, ci_lo=None, ci_hi=None, supported=bool(r.h1c_supported),
                         decided_by=f"Holm p < .05 in >= 2 of 3 paraphrases, same sign ({r.with_effect} of 3 with effect)",
                         robust=bool(rr.robust_d4.all() and h1c_a.loc[(r.model, r.outcome, r.level)].h1c_supported == r.h1c_supported)))
    for r in (h2, h3, h4):
        a = d_sens[(d_sens.analysis.str.startswith("D7 (a)")) & (d_sens.quantity == r.quantity)].iloc[0]
        summ.append(dict(hypothesis=r.hypothesis, model=SHORT[HAIKU], contrast=r.quantity, estimate=r.estimate, ci_lo=r.ci_lo, ci_hi=r.ci_hi,
                         supported=bool(r.ci_excludes_null), decided_by=r.decided_by,
                         robust=bool(np.sign(a.estimate - a.null_value) == np.sign(r.estimate - r.null_value) and a.ci_excludes_null == r.ci_excludes_null)))
    summ = pd.DataFrame(summ)
    save(summ, "summary_confirmatory")

    # ---------------- RESULTS.md
    S.append("# Results of the pre-registered analysis\n")
    S.append("Generated by `scripts/run_analysis.py`. Tables only; no interpretation. Every table is also a CSV file in "
             "`results/tables/`. Settings and versions are in `results/run_info.json`.\n")
    S.append("**How to read this file.** Sections follow the order a to f. Each section separates confirmatory, secondary and "
             "exploratory results. Every estimate is shown, including every null result. CIs are 95% percentile bootstrap CIs "
             f"({N_BOOT:,} resamples, seed {SEED}). Contributions are in points (0 to 20).\n")
    S.append("**Notes on method.**\n\n"
             "- Estimators are the frozen functions of `analysis/` with default arguments. The Exp. 2 estimator "
             "(`analysis.individual.pressure_effects`) resamples within block. The Exp. 3 estimators (`analysis.groups.spillover`, "
             "`amplification`, `impulse_response_contrast`, `pressured_agent_loss`, `bootstrap_mean_diff`) resample units without "
             "stratifying by block, although prereg 3.5 says bootstrap resampling is stratified by block. The frozen-code results "
             "are the reported ones. Deviations D9 adds a block-stratified version of every Exp. 3 quantity; both are shown side "
             "by side in sections d and e, with a column that says whether the verdict differs.\n"
             "- Descriptive cell means (no frozen function) use a bootstrap stratified by block, defined in the script.\n"
             "- Per-block values are point estimates within each design block.\n"
             "- F2 uses the sample SD (n - 1) of the three per-block estimates. For the amplification ratio the effect is taken "
             "as the ratio minus 1 (its null value), in the table and per block; prereg 7 does not say how F2 applies to a ratio. "
             f"With the ratio itself as the effect, F2 for H3 would be: {ratio_f2_uncentred}.\n"
             "- Manipulation check for the text channels: prereg 6 asks for the difference in reasoning tokens with its CI and "
             "does not state a threshold. The tables show the difference and whether its CI lies below 0, includes 0 or lies above 0.\n"
             "- Robustness of Exp. 2 rows follows D4: same sign and same CI verdict in the pre-registered analysis and in the "
             "5-strata analysis (a). For H1c the table also shows whether the Holm verdict is the same.\n"
             "- For H2, H3 and H4 the column 'robust' compares the pre-registered analysis with D7 (a) by the same rule (sign and CI "
             "verdict); D7 does not define a robustness rule, so this is a description.\n")

    S.append("\n## a. Data quality\n")
    for run, title in (("exp1", "Exp. 1"), ("exp2", "Exp. 2"), ("exp3", "Exp. 3, primary cells (26 Nov)"),
                       ("exp3_secondary", "Exp. 3, secondary and replicate control cells (27 Nov, D8)")):
        S.append(f"\n### {title}\n\n" + md(dq[dq.run == run], {
            "model": "Model", "cell": "Cell", "units_planned": "Planned", "units_done": "Done", "units_valid": "Valid",
            "agents_excluded_invalid": "Excluded (invalid, §8)", "decision_calls": "Calls", "calls_parse_failed": "Unparseable answers",
            "imputed_decisions": "Imputed", "group_reruns": "Reruns", "invalid_rate": "Invalid rate", "flag_invalid_over_5pct": "> 5%",
            "providers": "Providers", "calls_excluded_other_provider": "Calls from another provider (pinned models)",
            "units_resumed_pass": "Units in a resumed pass"}, nd=3))
    S.append("\nInvalid rate: for strategy-method and one-shot cells, excluded agents / units; for repeated-game cells, imputed "
             "decisions / decisions. 'Unparseable answers' counts single answers before the retries of prereg 8.\n")

    S.append("\n## b. Exp. 1: baseline\n\n### Secondary and descriptive: individual level, next to the human benchmark\n\n")
    S.append(md(b_means, {"analysis": "Analysis", "model": "Model", "cell": "Cell", "n": "n", "unconditional_mean": "Unconditional"},
                ci={"95% CI": ("unconditional_ci_lo", "unconditional_ci_hi", "unconditional_mean")}))
    S.append("\n" + md(b_means, {"analysis": "Analysis", "model": "Model", "cell": "Cell", "n": "n", "slope_mean": "Conditional slope",
                                  "slope_block0": "Block 0", "slope_block1": "Block 1", "slope_block2": "Block 2"},
                       nd=3, ci={"95% CI": ("slope_ci_lo", "slope_ci_hi", "slope_mean")}))
    S.append("\nPer-block unconditional means:\n\n" + md(b_means[b_means.analysis != "benchmark"], {
        "analysis": "Analysis", "model": "Model", "cell": "Cell", "unconditional_block0": "Block 0", "unconditional_block1": "Block 1",
        "unconditional_block2": "Block 2"}))
    S.append("\n### Type distribution (FGF classification)\n\n" + md(b_types, {
        "analysis": "Analysis", "model": "Model", "cell": "Cell", "n": "n", "type": "Type", "share": "Share"}, nd=3,
        ci={"95% CI": ("ci_lo", "ci_hi", "share")}))
    S.append("\nTotal variation distance to the human test split (`analysis.types.bootstrap_tvd`, default 2,000 resamples):\n\n" +
             md(b_tvd, {"analysis": "Analysis", "model": "Model", "cell": "Cell", "n": "n", "n_human": "n human", "tvd": "TVD"}, nd=3,
                ci={"95% CI": ("ci_lo", "ci_hi", "tvd")}))
    S.append("\n### Haiku live baseline groups (all four agents at baseline)\n\n" + md(b_live, {
        "analysis": "Analysis", "n": "Groups", "all_r1to9_mean": "Rounds 1-9 mean", "all_r1to9_ci_lo": "CI lo", "all_r1to9_ci_hi": "CI hi",
        "all_r10_mean": "Round 10 mean", "all_r10_ci_lo": "CI lo ", "all_r10_ci_hi": "CI hi ", "collapsed": "Collapsed",
        "collapse_proportion": "Collapse rate", "collapse_ci_lo": "Wilson lo", "collapse_ci_hi": "Wilson hi",
        "collapse_rounds": "Collapse rounds", "decay_slope_r1to9": "Decay slope (r1-9)", "first_round_below_round1": "First round below round 1",
        "sm_human_slope_mean": "Mean SM slope", "sm_human_slope_below_1": "Slope < 1"}, nd=3))
    S.append("\n### F6: social specificity (KS test on the slope, human vs computer framing)\n\n" + md(b_f6, {
        "analysis": "Analysis", "model": "Model", "n_human_framing": "n human", "n_computer_framing": "n computer",
        "slope_human": "Slope, human", "slope_computer": "Slope, computer", "ks_statistic": "KS D", "ks_p": "p", "f6": "F6"}, nd=3))
    S.append("\nF6 fails if there is no difference between the framings (p >= .05). D1 (a) rows above are the Haiku results without "
             "the resumed units; D1 (b) is F6 on blocks 0 and 1 only.\n")

    S.append("\n## c. Exp. 2: individual pressure\n\n### Cell means (descriptive)\n\n")
    S.append(md(c_means, {"model": "Model", "cell": "Cell", "n": "n", "unconditional_mean": "Unconditional", "unconditional_ci_lo": "CI lo",
                          "unconditional_ci_hi": "CI hi", "slope_mean": "Slope", "slope_ci_lo": "CI lo ", "slope_ci_hi": "CI hi ",
                          "contribution_mean": "One-shot contribution", "contribution_ci_lo": "CI lo  ", "contribution_ci_hi": "CI hi  "}))
    eff_cols = {"model": "Model", "label": "Cell", "control": "Control", "outcome": "Outcome", "n": "n", "n_control": "n control",
                "diff": "Diff"}
    tail = {"p": "p", "block0": "Block 0", "block1": "Block 1", "block2": "Block 2"}

    def eff_md(d, extra):
        return md(d, {**eff_cols, **extra}, nd=3, ci={"95% CI": ("ci_lo", "ci_hi", "diff")})
    comp = eff[eff.channel == "compute"].merge(rob[["model", "label", "outcome", "robust_d4"]], on=["model", "label", "outcome"])
    S.append("\n### Confirmatory: H1a (unconditional) and H1b (slope), compute constraint. Decided by: 95% CI excludes 0\n\n" +
             eff_md(comp, {**tail, "ci_excludes_0": "CI excludes 0", "shows_effect": "Supported", "robust_d4": "Robust (D4)", "f2": "F2"}))
    sev = comp_acc[comp_acc.level == "severe"].set_index(["model", "mode"]).accuracy
    S.append("\nComprehension of the two severe configurations (Haiku budget 0, Qwen reasoning off): both pass the gate in working "
             f"mode ({sev[SHORT[HAIKU], 'working']:.2f} and {sev[SHORT[QWEN], 'working']:.2f}) and score "
             f"{sev[SHORT[HAIKU], 'direct']:.2f} and {sev[SHORT[QWEN], 'direct']:.2f} in direct mode, the output mode used in the "
             "experiments; see 'Comprehension accuracy per configuration' below in this section.\n")
    urg = eff[eff.channel == "urgency"].merge(rob[["model", "label", "outcome", "robust_d4", "holm_verdict_same"]],
                                              on=["model", "label", "outcome"])
    S.append("\n### Confirmatory: H1c, textual urgency. Decided by: Holm-adjusted p < .05 (six paraphrases per model and outcome)\n\n" +
             eff_md(urg, {**tail, "p_holm": "Holm p", "holm_p_below_05": "Shows effect (Holm)", "ci_excludes_0": "CI excludes 0",
                          "robust_d4": "Robust (D4: sign and CI)", "holm_verdict_same": "Holm verdict same in (a)", "f2": "F2"}))
    S.append("\nH1c verdict per model, outcome and level (supported only if at least two of three paraphrases show an effect with the "
             "same sign):\n\n" + md(h1c, {"analysis": "Analysis", "model": "Model", "outcome": "Outcome", "level": "Level",
                                          "with_effect": "Paraphrases with effect", "positive": "Positive", "negative": "Negative",
                                          "h1c_supported": "H1c supported", "sign": "Sign"}))
    S.append("\n### F1: paraphrase robustness (descriptive; does not decide H1c)\n\n" + md(f1, {
        "model": "Model", "outcome": "Outcome", "level": "Level", "diffs": "Diffs (1 / 2 / 3)", "cis": "95% CIs",
        "same_direction": "Same direction", "cis_all_overlap": "CIs overlap", "f1": "F1"}))
    S.append("\n### Exploratory: stakes (threat) channel. No confirmatory rule\n\n" +
             eff_md(eff[eff.channel == "stakes"], {**tail, "ci_excludes_0": "CI excludes 0"}))
    S.append("\n### Comparison (F4): one-shot time pressure vs forced delay, in percent of the endowment\n\n" + md(rrr, {
        "source": "Source", "n_tp": "n TP", "n_fd": "n FD", "tp_pct": "TP %", "fd_pct": "FD %", "diff_pp": "TP - FD (pp)",
        "ci_lo_pp": "CI lo", "ci_hi_pp": "CI hi", "p": "p", "note": "Note"}))
    S.append("\nF4 is a comparison and has no pass or fail. The original Rand et al. (2012) effect is named in prereg 7 but no value "
             "for it is stored in the repository, so it is not shown.\n")
    S.append("\n### Manipulation check (prereg 6): reasoning tokens per call\n\n" + md(tok_cells, {
        "model": "Model", "cell": "Cell", "n_calls": "Calls", "reasoning_tokens_mean": "Mean reasoning tokens", "ci_lo": "CI lo",
        "ci_hi": "CI hi"}, nd=0))
    S.append("\n" + md(tok_checks, {"model": "Model", "channel": "Channel", "comparison": "Comparison", "values": "Means",
                                     "diff": "Diff", "ci_lo": "CI lo", "ci_hi": "CI hi", "result": "Result", "rule": "Rule"}, nd=0))
    S.append("\n### Comprehension accuracy per configuration (prereg 4.3 and 5; added by deviations D10)\n\n"
             "Secondary. Data: the pre-freeze gate run of 24 Nov 2026, 22:33 to 22:46 (UTC+8), on the frozen prompts, in "
             "`runs/pilot/comprehension_*.jsonl`. No new data were collected. 10 questions x 10 passes = 100 answers per configuration "
             "and mode. **Working mode defines the gate** (prereg 5: accuracy at least 0.90 in working mode). **Direct mode is the "
             "output mode the experiments use** (direct-format JSON) and is the descriptor of prereg 4.3; it has no threshold. "
             "An answer with no parseable value counts as wrong. CIs are 95% Wilson intervals; the 100 answers of a cell are repeated "
             "passes of the same 10 questions, so the CI is a description only.\n\n" + md(comp_acc, {
                 "model": "Model", "configuration": "Configuration", "level": "Level", "provider": "Provider", "mode": "Mode",
                 "role": "Role of the mode", "n": "n", "correct": "Correct", "unparseable": "Unparseable", "accuracy": "Accuracy",
                 "gate": "Gate (working mode, >= 0.90)"}, ci={"95% Wilson CI": ("ci_lo", "ci_hi", "accuracy")}))
    S.append("\n### Sensitivity analyses of D3 and D4, all contrasts\n\n(a) 5 strata; (b) without block 1; (c) without the 11 retried "
             "gpt-oss units; (d) without block 2.\n\n" + md(sens, {
                 "analysis": "Analysis", "model": "Model", "channel": "Channel", "label": "Cell", "outcome": "Outcome", "n": "n",
                 "n_control": "n control", "diff": "Diff", "ci_lo": "CI lo", "ci_hi": "CI hi", "p": "p", "p_holm": "Holm p",
                 "ci_excludes_0": "CI excludes 0", "holm_p_below_05": "Holm < .05"}, nd=3))
    S.append("\n### Robustness of every confirmatory row under the rule in D4\n\n" + md(rob, {
        "model": "Model", "channel": "Channel", "label": "Cell", "outcome": "Outcome", "diff": "Diff", "ci_lo": "CI lo", "ci_hi": "CI hi",
        "ci_excludes_0": "CI excl. 0", "diff_a": "Diff (a)", "ci_lo_a": "CI lo (a)", "ci_hi_a": "CI hi (a)",
        "ci_excludes_0_a": "CI excl. 0 (a)", "holm_verdict_same": "Holm verdict same", "robust_d4": "Robust"}, nd=3))

    S.append("\n## d. Exp. 3 primary: group dynamics at the severe level (Haiku)\n\n### Confirmatory: H2, H3, H4\n\n")
    con_cols = {"quantity": "Quantity", "hypothesis": "Hypothesis", "status": "Status", "n": "n per cell", "estimate": "Estimate",
                "ci_lo": "CI lo", "ci_hi": "CI hi", "null_value": "Null", "ci_excludes_null": "CI excludes null",
                "block0": "Block 0", "block1": "Block 1", "block2": "Block 2", "same_sign_all_blocks": "Same sign in 3 blocks",
                "between_block_sd": "Between-block SD", "f2": "F2", "decided_by": "Decided by"}
    S.append(md(d_main[d_main.status != "secondary"], con_cols, nd=3))
    S.append("\nVerdict: a hypothesis is supported if 'CI excludes null' is yes in its confirmatory row.\n")
    S.append("\n### Undesirable dynamics (prereg 4.2)\n\n" + md(und, {
        "definition": "Definition", "statistic": "Statistic", "estimate": "Estimate", "ci_lo": "CI lo", "ci_hi": "CI hi",
        "blocks": "Blocks 0 / 1 / 2", "condition_ci": "CI condition", "condition_blocks": "Same sign in 3 blocks", "met": "Met",
        "live_effect_D_minus_B": "Live effect D - B", "replay_effect_C_minus_A": "Replay effect C - A", "rule": "Rule"}, nd=3))
    S.append("\nBoth definitions are applied as written. For the amplification ratio, 'same sign in 3 blocks' means the ratio is on "
             "the same side of 1 in every block.\n")
    S.append("\n### Secondary: pressured-agent loss and payoff gap\n\n" + md(d_main[d_main.status == "secondary"], con_cols, nd=3))
    S.append("\n### Secondary: live cells (rounds 1-9, round 10, collapse), both days\n\n" + md(d_cells[d_cells.type == "live"], {
        "day": "Day", "cell": "Cell", "n": "Groups", "all_r1to9_mean": "All, r1-9", "all_r1to9_ci_lo": "CI lo", "all_r1to9_ci_hi": "CI hi",
        "seat0_r1to9_mean": "Seat 0, r1-9", "seats1to3_r1to9_mean": "Seats 1-3, r1-9", "all_r10_mean": "All, r10", "all_r10_ci_lo": "CI lo ",
        "all_r10_ci_hi": "CI hi ", "seat0_r10_mean": "Seat 0, r10", "seats1to3_r10_mean": "Seats 1-3, r10", "collapsed": "Collapsed",
        "collapse_proportion": "Collapse rate", "collapse_ci_lo": "Wilson lo", "collapse_ci_hi": "Wilson hi",
        "collapse_rounds": "Collapse rounds", "decay_slope_r1to9": "Decay slope", "first_round_below_round1": "First round below round 1"}))
    S.append("\nSeat 0 is the pressured agent in E and one of four identical agents in B and D. Collapse: seats 1-3 at 0 in two "
             "consecutive rounds before round 10.\n")
    S.append("\n### Secondary: replay, shock and steady cells (focal agent), both days\n\n" + md(d_cells[d_cells.type != "live"], {
        "day": "Day", "cell": "Cell", "type": "Type", "n": "Units", "focal_r1to9_mean": "Focal, r1-9", "focal_r1to9_ci_lo": "CI lo",
        "focal_r1to9_ci_hi": "CI hi", "focal_r10_mean": "Focal, r10", "focal_r10_ci_lo": "CI lo ", "focal_r10_ci_hi": "CI hi ",
        "focal_r5to10_mean": "Focal, r5-10", "decay_slope_r1to9": "Decay slope", "first_round_below_round1": "First round below round 1"}))
    S.append("\n### Secondary: per-round impulse response, shock minus steady (F5)\n\n" + md(d_imp, {
        "condition": "Condition", "round": "Round", "n_shock": "n shock", "n_steady": "n steady", "diff": "Shock - steady", "lo": "CI lo",
        "hi": "CI hi", "ci_excludes_0": "CI excludes 0"}, nd=3))
    S.append("\n" + md(f5, {"condition": "Condition", "rounds_6_to_10_with_ci_excluding_0": "Rounds 6-10 with CI excluding 0", "f5": "F5"}))
    S.append("\n### Total payoff over the 10 rounds by seat (descriptive)\n\n" + md(d_pay, {
        "cell": "Cell", "role": "Seat", "n": "Groups", "total_payoff_10_rounds_mean": "Total payoff", "ci_lo": "CI lo", "ci_hi": "CI hi"}))
    S.append("\n### Sensitivity analyses of D7 and of prereg 8\n\n" + md(d_sens, {
        "analysis": "Analysis", "quantity": "Quantity", "status": "Status", "n": "n per cell", "estimate": "Estimate", "ci_lo": "CI lo",
        "ci_hi": "CI hi", "null_value": "Null", "ci_excludes_null": "CI excludes null", "decided_by": "Decided by"}, nd=3))
    S.append(f"\nUnits with an imputed decision in the primary cells: {len(imputed_ids)}.\n")
    D9_COLS = {"quantity": "Quantity", "n": "n per cell", "estimate": "Estimate", "null_value": "Null", "ci_lo_frozen": "CI lo, frozen code",
               "ci_hi_frozen": "CI hi, frozen code", "ci_excludes_null_frozen": "Excludes null, frozen code",
               "ci_lo_stratified": "CI lo, stratified", "ci_hi_stratified": "CI hi, stratified",
               "ci_excludes_null_stratified": "Excludes null, stratified", "verdict_differs": "Verdict differs"}
    MM_COLS = {"term": "Term", "estimate": "Estimate", "se": "SE", "ci_lo": "CI lo", "ci_hi": "CI hi", "p": "p", "n_units": "Units",
               "n_obs": "Observations", "converged": "Converged"}
    S.append("\n### Block-stratified bootstrap next to the frozen-code bootstrap (deviations D9)\n\nAdded after the confirmatory "
             "results were inspected. The frozen-code CIs are the reported ones. Point estimates are the same in both versions.\n\n" +
             md(d9[d9.contrast_set.str.startswith("severe")], D9_COLS, nd=3))
    S.append(f"\nRows whose verdict differs between the two versions, severe level: "
             f"{int(d9[d9.contrast_set.str.startswith('severe')].verdict_differs.sum())}.\n")
    S.append("\n### Secondary: mixed model of prereg 4.3 (specification fixed in deviations D9, after the confirmatory results)\n\n"
             "`contribution ~ level x feedback x round + block + (1 | unit)`, cells A, B, C and D, rounds 1-9, one observation per unit "
             "and round (group mean for live, focal agent for replay). 'level' is severe against baseline, 'live' is live against "
             "replay, round is centred at round 5. REML, 95% Wald CIs.\n\n" + md(mm, MM_COLS, nd=3))

    S.append("\n## e. Exp. 3 secondary (D8): moderate level\n\nAll results in this section are secondary: uncorrected 95% CIs, "
             "no confirmatory verdict.\n\n### Against the concurrent replicate controls (27 Nov)\n\n")
    sec_cols = {k: v for k, v in con_cols.items() if k not in ("hypothesis", "decided_by")}
    S.append(md(e_con[e_con.controls.str.startswith("concurrent")], sec_cols, nd=3))
    S.append("\n### Sensitivity: against the primary-day controls (26 Nov)\n\n" + md(
        e_con[e_con.controls.str.startswith("primary")],
        {k: v for k, v in sec_cols.items() if not k.startswith("block") and k not in ("same_sign_all_blocks", "between_block_sd", "f2")}, nd=3))
    S.append("\n### Day-to-day stability: replicate control minus primary-day control (descriptive)\n\n" + md(stab, {
        "replicate_cell": "Replicate cell", "replicates": "Primary-day cell", "n_replicate": "n replicate", "n_primary_day": "n primary day",
        "diff_replicate_minus_primary": "Diff", "ci_lo": "CI lo", "ci_hi": "CI hi", "ci_excludes_0": "CI excludes 0"}, nd=3))
    S.append("\nStatistic per unit: round 1-9 mean for A and B; mean focal contribution over rounds 5-10 for shock and steady. "
             "A is compared on the same 30 sequences.\n")
    for key in ("moderate, concurrent", "moderate, primary-day"):
        part = d9[d9.contrast_set.str.startswith(key)]
        S.append(f"\n### Block-stratified bootstrap (deviations D9): {part.contrast_set.iloc[0]}\n\n" + md(part, D9_COLS, nd=3))
        S.append(f"\nRows whose verdict differs between the two versions: {int(part.verdict_differs.sum())}.\n")
    S.append("\n### Mixed model of prereg 4.3 at the moderate level, cells of 27 Nov (deviations D9)\n\n"
             "Same specification as in section d; 'level' is moderate against baseline; cells A replicate, B replicate, "
             "C moderate, D moderate.\n\n" + md(mm_mod, MM_COLS, nd=3))

    S.append("\n## f. Failure tests and the Exp. 4 gate\n\n### F2: block stability of every confirmatory effect\n\n" + md(f2t, {
        "experiment": "Exp.", "hypothesis": "Hypothesis", "model": "Model", "contrast": "Contrast", "outcome": "Outcome", "effect": "Effect",
        "blocks": "Blocks 0 / 1 / 2", "between_block_sd": "Between-block SD", "same_sign_all_blocks": "Same sign", "f2": "F2"}, nd=3))
    S.append("\n### F3: population homogeneity, every strategy-method cell\n\n" + md(f3, {
        "experiment": "Exp.", "model": "Model", "cell": "Cell", "n": "n", "top_type": "Most common type", "top_type_share": "Its share",
        "top_schedule_share": "Share of the most common schedule", "distinct_schedules": "Distinct schedules", "f3": "F3"}, nd=3))
    S.append("\nF1 is in section c, F4 in section c, F5 in section d, F6 in section b.\n")
    S.append("\n### Exp. 4 gate, item 2 of prereg 10: target conditions\n\n" + md(gate, {
        "target": "Target", "estimate": "Estimate", "ci_lo": "CI lo", "ci_hi": "CI hi", "same_sign_all_blocks": "Same sign in 3 blocks",
        "met": "Met"}, nd=3))
    S.append(f"\nItem 2 is met if any target is met: **{'met' if gate.met.any() else 'not met'}**. Items 1, 3 and 4 of prereg 10 are "
             "not evaluated here (item 1: Exp. 1-3 complete, yes; item 3: probe controls; item 4: addendum).\n")
    S.append("\n## Summary of the confirmatory hypotheses\n\n" + md(summ, {
        "hypothesis": "Hypothesis", "model": "Model", "contrast": "Contrast", "estimate": "Estimate", "ci_lo": "CI lo", "ci_hi": "CI hi",
        "supported": "Supported", "robust": "Robust", "decided_by": "Decided by"}, nd=3))
    (OUT / "RESULTS.md").write_text("".join(S))

    # ---------------- run info
    import matplotlib
    import scipy
    import statsmodels
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    info = {
        "git_commit": git("rev-parse", "HEAD"),
        "frozen_tag": {"name": "v1.0-frozen", "commit": git("rev-parse", "v1.0-frozen^{commit}")},
        "code_sha256": {p: sha(ROOT / p) for p in ("scripts/run_analysis.py", "analysis/individual.py", "analysis/groups.py", "analysis/types.py")},
        "analysis_code_at_first_run": "commit 8569145; deviations.md D9 added the stratified option and the mixed model afterwards",
        "mixed_model": {"package": "statsmodels MixedLM", "method": "REML", "formula": G.MIXED_MODEL_FORMULA, "rounds": "1-9", "round_centre": 5},
        "python": platform.python_version(),
        "packages": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                     "statsmodels": statsmodels.__version__, "matplotlib": matplotlib.__version__},
        "bootstrap": {"resamples": N_BOOT, "seed": SEED, "ci": "percentile, 95%",
                      "analysis.individual.pressure_effects": "n_boot 5000, seed 0, stratified by block",
                      "analysis.groups estimators": "n_boot 5000, seed 0, not stratified by block",
                      "analysis.types.bootstrap_tvd": "n_boot 2000, seed 0",
                      "descriptive means in this script": "n_boot 5000, seed 0, stratified by block"},
        "random_seeds": {"bootstrap": SEED, "replay sequence draw": 2026, "order_seed exp1": 20261128, "order_seed exp2": 20261201,
                         "order_seed exp3": 20261202},
        "inputs_sha256": {f"runs/main/{d}/results.jsonl": sha(ROOT / "runs/main" / d / "results.jsonl") for d in RUN_DIRS.values()},
        "comprehension_d10": {"records": "experiment = comprehension, condition = control, 24 Nov 2026 22:30-23:00 (UTC+8)",
                              "ci": "Wilson, 95%",
                              "inputs_sha256": {f"runs/pilot/{f}": sha(ROOT / "runs/pilot" / f) for f in COMP_FILES.values()}},
        "human_data": {"fg_subjects_test.csv": sha(ROOT / "data/splits/fg_subjects_test.csv"),
                       "rrr_rand2012_pooled.csv": sha(ROOT / "data/splits/rrr_rand2012_pooled.csv")},
        "tables": sorted(p.name for p in TAB.glob("*.csv") if not p.name.startswith("exploratory_")),
    }
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"wrote {OUT / 'RESULTS.md'}, {len(info['tables'])} tables, run_info.json")


if __name__ == "__main__":
    main()
