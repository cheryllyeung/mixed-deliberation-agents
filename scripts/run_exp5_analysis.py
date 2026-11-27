"""The Exp. 5 analysis (prereg_exp5.md; deviations.md D11), kept apart from the pre-registered analysis of Exp. 1-3.

    python scripts/run_exp5_analysis.py     # reads runs/main/exp5/results.jsonl and calls_*.jsonl, and the
                                            #       comprehension gate records in runs/pilot/comprehension_*.jsonl
                                            # writes results/exp5/EXP5.md, results/exp5/tables/exp5_*.csv,
                                            #        results/exp5/run_info.json

Nothing is written to results/RESULTS.md, results/tables/ or results/run_info.json, and no Exp. 1-3 result is
read. Estimates come from analysis/exp5.py with its default arguments (5,000 resamples within block, seed 0).
Tables and the verdicts defined in prereg_exp5.md; no interpretation.

Comprehension gate records (prereg_exp5.md 6):
  multiplier 1.6          the gate run of 24 Nov 2026 on the frozen prompts (prereg 5; the records of deviations D10)
  every other multiplier  the records written by `scripts/pilot.py comprehension --multiplier M`, control text.
                          A gate is one run of 100 answers (10 passes of the 10 questions); a cell with fewer is
                          'incomplete', and a cell with more, or with a pass and question twice, stops the script:
                          answers are never pooled across runs.
A record of a pinned model that came from another provider is left out and counted.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analysis import exp5 as E  # noqa: E402

RUN = ROOT / "runs/main/exp5"
DATA = RUN / "results.jsonl"
PILOT = ROOT / "runs/pilot"
CONFIG = ROOT / "configs/exp5.yaml"
OUT = ROOT / "results/exp5"
SHORT = {E.HAIKU: "Haiku 4.5", E.GPT: "gpt-oss-20b", E.QWEN: "Qwen3-14B"}
RESERVED = (ROOT / "results", ROOT / "results/tables")      # the output of the pre-registered analysis
FROZEN_GATE_WINDOW = ("2026-11-24 22:30", "2026-11-24 23:00")          # UTC+8; the gate run of prereg 5
WHOLE = {"n", "holm_family_size", "units_planned", "units_done", "units_valid", "agents_excluded_invalid", "decision_calls",
         "agents_excluded_other_provider", "units_analysed",
         "calls_parse_failed", "calls_from_other_provider", "units_resumed_pass", "n_calls", "correct", "unparseable"}


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def load_calls(run: Path, keep=("unit_id", "block", "event", "provider", "parse_failed", "retries", "reasoning_tokens",
                                "output_tokens", "model", "multiplier")) -> list[dict]:
    return [{k: r.get(k) for k in keep} for f in sorted(Path(run).glob("calls_*.jsonl")) for r in load(f)]


def gate_records(pilot: Path) -> tuple[list[dict], dict]:
    """The comprehension records of the Exp. 5 configurations, by the rule in the module docstring, each with its
    multiplier. Returns (records, counts of what was left out)."""
    tz = timezone(timedelta(hours=8))
    lo, hi = (datetime.strptime(t, "%Y-%m-%d %H:%M").replace(tzinfo=tz).timestamp() for t in FROZEN_GATE_WINDOW)
    out, left = [], {"other_provider": 0, "rerun_at_1.6_not_used": 0}
    for f in sorted(Path(pilot).glob("comprehension_*.jsonl")):
        for r in load(f):
            if r.get("experiment") != "comprehension" or r.get("condition") != "control":
                continue
            if (r.get("model"), r.get("reasoning_budget")) not in E.CONFIGURATIONS or r.get("mode") not in ("working", "direct"):
                continue
            if "multiplier" in r:               # written by the gate command with a multiplier (deviations D11)
                if abs(float(r["multiplier"]) - E.LOW) < 1e-9:
                    left["rerun_at_1.6_not_used"] += 1
                    continue
                rec = dict(r)
            elif lo <= float(r["ts"]) < hi:     # the frozen gate run, multiplier 1.6
                rec = dict(r, multiplier=E.LOW)
            else:
                continue
            pin = E.PINNED.get(rec["model"])
            if pin and rec.get("provider") != pin:
                left["other_provider"] += 1
                continue
            out.append(rec)
    return out, left


def _fmt(v, nd):
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return ""
    if isinstance(v, bool) or type(v).__name__ == "bool_":
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def md(df: pd.DataFrame, cols: dict, nd: int = 2, ci: dict | None = None) -> str:
    """Markdown table. cols: {column: header}. ci: {column: (header, lo column, hi column)} adds '[lo, hi]'."""
    ci = ci or {}
    head = []
    for c, h in cols.items():
        head.append(h)
        if c in ci:
            head.append(ci[c][0])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(str(int(v)) if c in WHOLE and v is not None and not pd.isna(v) else _fmt(v, nd))
            if c in ci:
                lo, hi = r[ci[c][1]], r[ci[c][2]]
                cells.append("" if lo is None or pd.isna(lo) else f"[{lo:.{nd}f}, {hi:.{nd}f}]")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _ci(col: str, header: str = "95% CI") -> dict:
    return {col: (header, f"{col}_ci_lo", f"{col}_ci_hi")}


def _save(df: pd.DataFrame, path: Path):
    d = df.copy()
    for c in d.columns:
        if d[c].dtype == float:
            d[c] = d[c].round(6)
    d.to_csv(path, index=False)


def _yes(v) -> str:
    return "not evaluated" if v is None or pd.isna(v) else ("yes" if v else "no")


def write_report(results: list[dict], out_dir: Path, n_boot: int = E.N_BOOT, seed: int = E.SEED, calls: list[dict] | None = None,
                 planned: dict | None = None, gate: list[dict] | None = None, gate_left: dict | None = None,
                 gate_answers: int = E.GATE_ANSWERS) -> dict:
    """Write EXP5.md and tables/exp5_*.csv under out_dir and return the tables.
    calls: excludes off-pin answers of the pinned models and adds the manipulation check; with planned also the
    data-quality table. gate (comprehension records, see gate_records) adds the comprehension table. The gate
    and the manipulation check set the status of the H5 tests. gate_answers: answers in one gate (100)."""
    out_dir = Path(out_dir)
    if out_dir.resolve() in {p.resolve() for p in RESERVED}:
        raise ValueError(f"{out_dir} holds the pre-registered results; Exp. 5 output goes to its own directory")
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    comp = E.comprehension_table(gate, gate_answers) if gate is not None else None
    t = E.estimate(results, n_boot, seed, comprehension=comp, calls=calls)
    if comp is not None:
        t["comprehension"] = comp
    if calls is not None and planned is not None:
        t["data_quality"] = E.data_quality(results, calls, planned)
    for name, d in t.items():
        _save(d, out_dir / "tables" / f"exp5_{name}.csv")
    show = {}
    for k, d in t.items():
        d = d.assign(model=d.model.map(lambda m: SHORT.get(m, m))) if len(d) else d
        show[k] = d.assign(multiplier=d.multiplier.map(str)) if len(d) and "multiplier" in d else d      # 0.8, not 0.80

    S = ["# Exp. 5: incentive sensitivity\n\n",
         "Generated by `scripts/run_exp5_analysis.py` from `analysis/exp5.py`. Design and analysis: `prereg_exp5.md`; "
         "`deviations.md` D11. **Exp. 5 was added after the results of Exp. 1 to 3 had been seen.** It is not part of the "
         "pre-registration frozen on 24 Nov 2026 and its results are kept apart from `results/RESULTS.md`. Tables and the "
         "verdicts defined in the addendum; no interpretation. Every table is also a CSV file in `results/exp5/tables/`.\n\n",
         "Outcome: the unconditional contribution (0 to 20 points) in the strategy method. Marginal return per point = pool "
         f"multiplier / {E.GROUP_SIZE}. CIs are 95% percentile bootstrap CIs ({n_boot:,} resamples within block, seed {seed}). "
         "Per-block values are point estimates within each design block.\n"]

    v = show["verdicts"]
    S.append(f"\n## Verdicts: H5a, H5b, H5c\n\nR = mean at multiplier {E.HIGH} minus mean at multiplier {E.LOW}.\n\n"
             "- H5a: R at the baseline level; supported if its CI excludes 0 and lies above 0.\n"
             "- H5b: R at the constrained level minus R at the baseline level; supported if its CI excludes 0 and lies below 0, "
             "and its Holm-adjusted p is below .05 "
             f"(Holm over {', '.join(SHORT[m] for m in E.CONFIRMATORY_MODELS)}; p from the level x multiplier interaction with block fixed effects).\n"
             f"- H5c: R at the constrained level; supported if its CI lies inside [-{E.H5C_BOUND:g}, +{E.H5C_BOUND:g}].\n"
             "- gpt-oss-20b is secondary: uncorrected CIs, no verdict.\n\n")
    if len(v):
        S.append(md(v, {"model": "Model", "role": "Role", "h5a_r_baseline": "H5a: R, baseline", "h5a_supported": "H5a",
                        "h5a_block_signs": "Block signs", "h5c_r_constrained": "H5c: R, constrained", "h5c_supported": "H5c",
                        "h5c_block_signs": "Block signs "},
                    ci={"h5a_r_baseline": ("95% CI", "h5a_ci_lo", "h5a_ci_hi"), "h5c_r_constrained": ("95% CI ", "h5c_ci_lo", "h5c_ci_hi")}))
        S.append("\n" + md(v, {"model": "Model", "h5b_d_r": "H5b: dR", "h5b_p": "p", "h5b_p_holm": "Holm p", "h5b_supported": "H5b",
                               "h5b_block_signs": "Block signs", "all_three_hold": "All three hold", "status": "Status of the tests"},
                           nd=3, ci={"h5b_d_r": ("95% CI", "h5b_ci_lo", "h5b_ci_hi")}))
        S.append("\n")
        for _, r in v.iterrows():
            if r.role != "confirmatory":
                S.append(f"- {r.model}: secondary; no verdict.\n")
            else:
                S.append(f"- {r.model}: H5a {_yes(r.h5a_supported)}, H5b {_yes(r.h5b_supported)}, H5c {_yes(r.h5c_supported)}. "
                         f"All three hold: **{_yes(r.all_three_hold)}**. R at the constrained level has a CI above 0: "
                         f"{_yes(r.constrained_r_ci_above_0)}. Status of the tests: {r.status}. Cells at {E.LOW} or {E.HIGH} flagged "
                         f"for an invalid rate above 5%: {r.flagged_cells_1_6_or_4_8 or 'none'}.\n")
        S.append(f"\nStatus (prereg_exp5.md 6): the H5 tests of a model are exploratory if, at multiplier {E.LOW} or {E.HIGH}, one "
                 "of its configurations is below the comprehension gate or the manipulation check fails; 'not established' if a gate "
                 "or the check has not been run; otherwise confirmatory. Agents of the pinned models (Qwen, gpt-oss) whose answer "
                 "came from another provider are excluded from every estimate (counted under Data quality).\n")

    S += ["\n## Cells: mean contribution and shares at exactly 0, 10 and 20\n\n",
          md(show["cells"], {"model": "Model", "level": "Level", "multiplier": "Multiplier", "marginal_return": "Marginal return",
                             "n": "n", "mean": "Mean", "share_0": "Share at 0", "share_10": "Share at 10", "share_20": "Share at 20",
                             "flag_invalid_over_5pct": "Invalid > 5%", "gate_working": "Gate (working mode)"},
             ci={**_ci("mean"), **_ci("share_0", "95% CI "), **_ci("share_10", "95% CI  "), **_ci("share_20", "95% CI   ")}),
          "\n'Invalid > 5%': the cell is flagged (prereg 8). 'Gate (working mode)': the comprehension gate of the cell's "
          "configuration at its multiplier; a cell marked 'fail' is exploratory at that multiplier.\n",
          f"\n## Response to the incentive, per model and level\n\nR = mean at multiplier {E.HIGH} minus mean at multiplier {E.LOW}. "
          "Slope = least-squares slope of the contribution on the marginal return over the agents of the six cells "
          "(points per unit of marginal return; secondary).\n\n",
          md(show["response"], {"model": "Model", "level": "Level", "r": "R", "r_block_signs": "R: block signs",
                                "r_same_sign_all_blocks": "R: same sign", "slope": "Slope", "slope_block_signs": "Slope: block signs",
                                "slope_same_sign_all_blocks": "Slope: same sign", "flagged_multipliers": "Flagged cells (multiplier)",
                                "slope_without_flagged": "Slope without flagged cells"},
             ci={**_ci("r"), **_ci("slope", "95% CI "), **_ci("slope_without_flagged", "95% CI  ")}),
          "\nThe slope without flagged cells leaves out the cells with an invalid rate above 5%; with no flagged cell it "
          "equals the slope.\n",
          "\n## Difference between levels (constrained minus baseline), per model\n\n"
          "dR = R at the constrained level minus R at the baseline level. p: the level x multiplier interaction in "
          f"`contribution ~ level * (multiplier is {E.HIGH}) + block` on the cells at {E.LOW} and {E.HIGH}.\n\n",
          md(show["level_difference"], {"model": "Model", "role": "Role", "d_r": "dR", "d_r_p": "p", "d_r_p_holm": "Holm p",
                                        "d_r_holm_p_below_05": "Holm p < .05", "d_r_ci_excludes_0": "CI excludes 0",
                                        "d_r_block_signs": "Block signs", "d_r_same_sign_all_blocks": "Same sign",
                                        "holm_family_size": "Tests in the Holm family"}, nd=3, ci=_ci("d_r")),
          "\n## Secondary outcomes\n\n"
          f"R on {E.LOWEST} against {E.LOW} (mean at multiplier {E.LOWEST} minus mean at multiplier {E.LOW}), per model and level:\n\n",
          md(show["response"], {"model": "Model", "level": "Level", "r_08": f"R ({E.LOWEST} - {E.LOW})", "r_08_block_signs": "Block signs",
                                "r_08_same_sign_all_blocks": "Same sign"}, ci=_ci("r_08")),
          "\nDifference of the slopes on the marginal return (constrained minus baseline):\n\n",
          md(show["level_difference"], {"model": "Model", "role": "Role", "d_slope": "dSlope", "d_slope_ci_excludes_0": "CI excludes 0",
                                        "d_slope_block_signs": "Block signs", "d_slope_same_sign_all_blocks": "Same sign"},
             nd=3, ci=_ci("d_slope")),
          "\nConditional slope (slope of an agent's 21-entry schedule on the others' average), cell means:\n\n",
          md(show["cells"], {"model": "Model", "level": "Level", "multiplier": "Multiplier", "n": "n", "cond_slope": "Conditional slope",
                             "flag_invalid_over_5pct": "Invalid > 5%", "gate_working": "Gate (working mode)"},
             nd=3, ci=_ci("cond_slope"))]

    if "data_quality" in t:
        dq = show["data_quality"]
        flagged = dq[dq.flag_invalid_over_5pct == True]  # noqa: E712
        S += ["\n## Data quality\n\n",
              md(dq, {"model": "Model", "cell": "Cell", "units_planned": "Planned", "units_done": "Done", "units_valid": "Valid",
                      "agents_excluded_invalid": "Excluded (invalid, prereg 8)",
                      "agents_excluded_other_provider": "Excluded (other provider, pinned models)", "units_analysed": "Analysed",
                      "decision_calls": "Calls",
                      "calls_parse_failed": "Unparseable answers", "invalid_rate": "Invalid rate", "flag_invalid_over_5pct": "> 5%",
                      "providers": "Providers", "calls_from_other_provider": "Calls from another provider (pinned models)",
                      "units_resumed_pass": "Units in a resumed pass", "failed_attempts": "Failed HTTP attempts"}, nd=3),
              "\nInvalid rate: agents excluded as invalid after the retries of prereg 8 / units done. 'Unparseable answers' counts "
              f"calls whose last answer could not be parsed. Cells flagged above 5%: {len(flagged)}"
              + (f" ({', '.join(flagged.model + ' ' + flagged.cell)})" if len(flagged) else "") + ".\n"]
    if "manipulation_check" in t:
        mc = show["manipulation_check"]
        S += ["\n## Manipulation check: reasoning tokens per decision call\n\n",
              md(show["reasoning_tokens"], {"model": "Model", "level": "Level", "multiplier": "Multiplier", "n_calls": "Calls",
                                            "reasoning_tokens_mean": "Mean reasoning tokens"}, nd=0,
                 ci={"reasoning_tokens_mean": ("95% CI", "ci_lo", "ci_hi")}),
              "\nCheck (prereg_exp5.md 6): at every multiplier the mean at the constrained level is below the mean at the baseline "
              "level, with non-overlapping 95% CIs.\n\n",
              md(mc, {"model": "Model", "multiplier": "Multiplier", "baseline_mean": "Baseline", "constrained_mean": "Constrained",
                      "constrained_below_baseline": "Constrained below baseline", "cis_do_not_overlap": "CIs do not overlap",
                      "result": "Result"}, nd=0,
                 ci={"baseline_mean": ("95% CI", "baseline_ci_lo", "baseline_ci_hi"),
                     "constrained_mean": ("95% CI ", "constrained_ci_lo", "constrained_ci_hi")}),
              f"\nMultipliers and models that fail the check: {int((mc.result == 'fail').sum()) if len(mc) else 0} of {len(mc)}.\n"]
    if comp is not None:
        c = show["comprehension"]
        have = {(r.model, r.level, r.multiplier) for r in comp.itertuples() if r.mode == "working"}
        missing = [f"{SHORT[m]} {lv} at {mult}" for (m, _b), (_n, lv) in E.CONFIGURATIONS.items() for mult in E.MULTIPLIERS
                   if (m, lv, mult) not in have]
        below = c[(c["mode"] == "working") & (c.gate == "fail")]
        left = gate_left or {}
        S += ["\n## Comprehension gate, per multiplier and configuration\n\n"
              f"Working mode defines the gate (accuracy at least {E.GATE:.2f}). Direct mode is the output mode the experiments use; "
              "it is reported and has no threshold. An answer with no parseable value counts as wrong. CIs are 95% Wilson "
              "intervals; the answers of a cell are repeated passes of the same ten questions, so the CI is a description only. "
              f"Multiplier {E.LOW}: the gate run of 24 Nov 2026 on the frozen prompts (no new data). Other multipliers: the gate "
              "command with that multiplier.\n\n",
              md(c, {"multiplier": "Multiplier", "model": "Model", "configuration": "Configuration", "level": "Level", "mode": "Mode",
                     "role": "Role of the mode", "n": "n", "complete": f"Complete ({gate_answers} answers)", "correct": "Correct",
                     "unparseable": "Unparseable", "accuracy": "Accuracy", "gate": f"Gate (working, >= {E.GATE:.2f})",
                     "providers": "Providers"},
                 ci={"accuracy": ("95% Wilson CI", "ci_lo", "ci_hi")}),
              f"\nConfigurations below the gate (exploratory at that multiplier): {len(below)}"
              + (f" ({'; '.join(below.configuration + ' at ' + below.multiplier)})" if len(below) else "") + ".\n",
              f"\nGate not run (no working-mode record): {len(missing)} of {len(E.CONFIGURATIONS) * len(E.MULTIPLIERS)}"
              + (f" ({'; '.join(missing)})" if missing else "") + ".\n",
              f"\nGate incomplete (fewer than {gate_answers} answers; no gate result): "
              f"{int((c[c['mode'] == 'working'].gate == 'incomplete').sum())}.\n",
              f"\nRecords left out: {left.get('other_provider', 0)} from a provider other than the pinned one; "
              f"{left.get('rerun_at_1.6_not_used', 0)} from a later run of the gate command at multiplier {E.LOW} "
              "(the frozen gate run is the one used there).\n"]
    (out_dir / "EXP5.md").write_text("".join(S), encoding="utf-8")
    return t


def main():
    if not DATA.exists():
        sys.exit(f"no Exp. 5 data: {DATA} does not exist")
    import run_experiment as rx
    results = load(DATA)
    planned = rx.cell_counts(rx.expand(rx.load_config(CONFIG)))
    gate, left = gate_records(PILOT)
    t = write_report(results, OUT, calls=load_calls(RUN), planned=planned, gate=gate, gate_left=left)

    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    def sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    starts = load(RUN / "run_info.jsonl") if (RUN / "run_info.jsonl").exists() else []
    info = {"git_commit": git("rev-parse", "HEAD"),
            # one entry per start of the driver: time, commit, and the key's limit, usage and remaining balance
            "run_starts": starts,
            "tag": {"name": rx.REQUIRED_TAGS["exp5"], "commit": git("rev-parse", "-q", "--verify", f"{rx.REQUIRED_TAGS['exp5']}^{{commit}}")},
            "records": len(results),
            "code_sha256": {p: sha(ROOT / p) for p in ("scripts/run_exp5_analysis.py", "analysis/exp5.py", "configs/exp5.yaml",
                                                       "prereg_exp5.md")},
            "inputs_sha256": {str(p.relative_to(ROOT)): sha(p) for p in [DATA, *sorted(RUN.glob("calls_*.jsonl")),
                                                                         *sorted(PILOT.glob("comprehension_*.jsonl"))]},
            "bootstrap": {"resamples": E.N_BOOT, "seed": E.SEED, "ci": "percentile, 95%", "resampling": "within block and cell"},
            "holm_family": list(E.CONFIRMATORY_MODELS), "h5c_bound": E.H5C_BOUND, "gate": E.GATE,
            "frozen_gate_window_utc8": list(FROZEN_GATE_WINDOW), "gate_records_left_out": left,
            "python": platform.python_version(), "pandas": pd.__version__, "tables": sorted(f"exp5_{k}.csv" for k in t)}
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"wrote {OUT / 'EXP5.md'} and {len(t)} tables")


if __name__ == "__main__":
    main()
