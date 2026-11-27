"""Full-experiment driver for Exp. 1-3 (prereg §3.4) and Exp. 5 (prereg_exp5.md, deviations.md D11).

    python scripts/run_experiment.py configs/exp1.yaml --dry-run      # FakeModel, counts + cost/time estimate
    python scripts/run_experiment.py configs/exp3.yaml --include-secondary
    python scripts/run_experiment.py configs/exp3.yaml --secondary-with-replicates   # deviations.md D8
    python scripts/run_experiment.py configs/exp3.yaml --dry-run --n-primary openai/gpt-oss-20b=50 \
        --n-primary anthropic/claude-haiku-4.5=30 --max-concurrent 16 --simulate-latency 0.002

One YAML per experiment lists models (with their baseline / moderate / severe reasoning levels) and cells.
Each cell expands into units: one agent (sm, oneshot) or one group / sequence / run (live, replay, shock,
steady).

Blocking: unit k of a cell belongs to block k % blocks, so every block contains every cell. Blocks run one
after another; within a block, units from all cells are interleaved in a random order drawn from
`order_seed` (recorded in the config), so drift over time (provider load, model updates) falls on blocks
rather than on cells. The block id is written on every call record and every result.

Units in a block run concurrently (thread pool); model calls are capped process-wide by
the config's max_concurrent_total (engine default if absent) and per model by its max_concurrent_calls. Every model call goes through engine.game and is logged to
runs/main/<exp>/calls_<model>.jsonl. A unit's outcome is appended to runs/main/<exp>/results.jsonl only
when the unit is complete, so an interrupted run resumes by skipping unit_ids already in results.jsonl.

Replay sequences for Exp. 3 come from a *_test split, which the driver opens only after
`git tag v1.0-frozen` exists. A dry run never opens it (placeholder sequences are used).
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine import game  # noqa: E402
from engine.game import AgentConfig, run_live_group, run_oneshot, run_preflight, run_replay, run_strategy_method  # noqa: E402
from engine.models import ConnectionFailed, InsufficientCredits, ModelCallFailed  # noqa: E402
from engine.log import RunLogger, read_jsonl  # noqa: E402
from engine.prompts import DEFAULT_MULTIPLIER, multiplier_key  # noqa: E402
from engine.sequences import shock_sequence, steady_sequence  # noqa: E402

GROUP_TYPES = {"live", "replay", "shock", "steady"}
AGENT_TYPES = {"sm", "oneshot"}

# $ per million tokens (input, output); verified on OpenRouter 14 Nov 2026 (pilot report §1).
PRICES = {
    "anthropic/claude-haiku-4.5": (1.00, 5.00),
    "openai/gpt-oss-20b": (0.015, 0.076),               # Darkbloom fp8 (the pinned provider); endpoints API, 24 Nov 2026
    "qwen/qwen3-14b": (0.12, 0.24),
    "openai/gpt-oss-20b@DeepInfra": (0.03, 0.14),       # bf16; unused variant gpt_oss_deepinfra_bf16
}
# Pilot-measured (output tokens incl. reasoning, latency s) per call. kind: sm | rg (repeated game).
# gpt-oss and Qwen repeated-game values are not measured; the SM values are used.
EST = {
    ("anthropic/claude-haiku-4.5", "8000", "sm"): (2532, 22.0), ("anthropic/claude-haiku-4.5", "8000", "rg"): (1350, 20.0),
    ("anthropic/claude-haiku-4.5", "1024", "sm"): (868, 8.3),   ("anthropic/claude-haiku-4.5", "1024", "rg"): (680, 16.0),
    ("anthropic/claude-haiku-4.5", "0", "sm"): (86, 1.1),       ("anthropic/claude-haiku-4.5", "0", "rg"): (14, 1.7),
    # gpt-oss on Darkbloom fp8, the pinned provider (pilot 17; means over 40 strategy-method calls per level)
    ("openai/gpt-oss-20b", "high", "sm"): (3260, 33.5),   ("openai/gpt-oss-20b", "high", "rg"): (3260, 33.5),
    ("openai/gpt-oss-20b", "medium", "sm"): (713, 8.0),   ("openai/gpt-oss-20b", "medium", "rg"): (713, 8.0),
    ("openai/gpt-oss-20b", "low", "sm"): (125, 2.2),      ("openai/gpt-oss-20b", "low", "rg"): (125, 2.2),
    ("qwen/qwen3-14b", "None", "sm"): (2579, 52.0),       ("qwen/qwen3-14b", "None", "rg"): (2579, 52.0),
    ("qwen/qwen3-14b", "0", "sm"): (86, 3.9),             ("qwen/qwen3-14b", "0", "rg"): (86, 3.9),
    # gpt-oss on DeepInfra bf16 (pilot 14); only for the unused variant gpt_oss_deepinfra_bf16
    ("openai/gpt-oss-20b@DeepInfra", "high", "sm"): (3050, 17.0),  ("openai/gpt-oss-20b@DeepInfra", "high", "rg"): (3050, 17.0),
    ("openai/gpt-oss-20b@DeepInfra", "medium", "sm"): (800, 5.4),  ("openai/gpt-oss-20b@DeepInfra", "medium", "rg"): (800, 5.4),
    ("openai/gpt-oss-20b@DeepInfra", "low", "sm"): (150, 1.2),     ("openai/gpt-oss-20b@DeepInfra", "low", "rg"): (150, 1.2),
}


def est_key(cfg: dict, model: str) -> str:
    """Key into PRICES / EST: the model, or model@provider when the config routes it to another provider."""
    prov = (cfg.get("providers") or {}).get(model)
    return f"{model}@{prov[0]}" if prov else model


def real_factory(cfg: dict):
    """model name -> OpenRouter client for a real run. Providers come from the engine pin map unless the
    config (through a variant) names others; fallbacks are off either way."""
    from engine.models import OpenRouterModel
    return lambda m: OpenRouterModel(m, providers=(cfg.get("providers") or {}).get(m))


def apply_variant(cfg: dict, name: str | None) -> dict:
    """A copy of cfg with the named entry of its variants section applied. A variant may replace a
    model's reasoning levels (models) and route a model to other providers, fallbacks off (providers).
    A level the variant leaves out is not run: cells that need it are skipped for that model."""
    if not name:
        return cfg
    variants = cfg.get("variants") or {}
    if name not in variants:
        raise ValueError(f"variant {name!r} is not defined in this config (defined: {sorted(variants)})")
    v, out = variants[name], copy.deepcopy(cfg)
    for m in list(v.get("models") or {}) + list(v.get("providers") or {}):
        if m not in cfg["models"]:
            raise ValueError(f"variant {name!r}: {m!r} is not listed under models")
    for m, levels in (v.get("models") or {}).items():
        out["models"][m] = dict(levels)
    out["providers"] = {**(cfg.get("providers") or {}), **{m: list(p) for m, p in (v.get("providers") or {}).items()}}
    out["variant"] = name
    return out


@dataclass
class Unit:
    unit_id: str
    model: str
    label: str
    type: str
    k: int                 # index within the cell
    block: int             # replication block for F2
    seed0: int
    cell: dict = field(repr=False)


def load_config(path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    validate(cfg)
    return cfg


def validate(cfg: dict):
    blocks = int(cfg.get("blocks", 1))
    if blocks < 3:
        raise ValueError("every experiment runs in at least 3 blocks")
    if "order_seed" not in cfg:
        raise ValueError("config needs an order_seed for the within-block unit order")
    if int(cfg.get("max_concurrent_total", 1)) < 1:
        raise ValueError("max_concurrent_total must be at least 1")
    for m, n in (cfg.get("max_concurrent_calls") or {}).items():
        if m not in cfg["models"] or int(n) < 1:
            raise ValueError(f"max_concurrent_calls: {m!r}: {n!r} (model must be listed under models, cap >= 1)")
    for c in cfg["cells"]:
        if c["type"] not in GROUP_TYPES | AGENT_TYPES:
            raise ValueError(f"cell {c['label']}: unknown type {c['type']}")
        if int(c["n"]) < blocks:
            raise ValueError(f"cell {c['label']}: n={c['n']} < blocks={blocks}; a block would miss this cell")
        if "multiplier" in c:               # deviations.md D11: defined for the strategy method only
            if c["type"] != "sm":
                raise ValueError(f"cell {c['label']}: a multiplier is defined for strategy-method cells only")
            multiplier_key(c["multiplier"])     # raises for a value the rules text is not defined for
    labels = [c["label"] for c in cfg["cells"]]
    if len(labels) != len(set(labels)):
        raise ValueError("cell labels must be unique")
    by_label = {c["label"]: c for c in cfg["cells"]}
    design = ("type", "focal_level", "others_level", "level", "condition", "groupmates", "models")
    for c in cfg["cells"]:
        if not c.get("replicate"):
            if "replicate_of" in c:
                raise ValueError(f"cell {c['label']}: replicate_of without replicate: true")
            continue
        # A replicate control cell (deviations.md D8): the design of the cell it replicates, its own label,
        # and seeds that no other cell uses.
        src = by_label.get(c.get("replicate_of"))
        if src is None or src.get("replicate") or src.get("secondary"):
            raise ValueError(f"cell {c['label']}: replicate_of must name a primary cell")
        if any(c.get(x) != src.get(x) for x in design):
            raise ValueError(f"cell {c['label']}: design differs from {src['label']}")
        if int(c.get("seed_offset", 0)) < MIN_REPLICATE_SEED_OFFSET:
            raise ValueError(f"cell {c['label']}: a replicate cell needs seed_offset >= {MIN_REPLICATE_SEED_OFFSET}")


# An experiment listed here is run for real only when (prereg_exp5.md 6): its tag exists; the tag points at an
# ancestor of the current commit; the files in FROZEN_PATHS are the same as at the tag; and the working tree is
# clean. Dry runs (FakeModel, no API call) are always allowed.
REQUIRED_TAGS = {"exp5": "exp5-frozen"}
FROZEN_PATHS = {"exp5": ("prereg_exp5.md", "configs/exp5.yaml", "prompts", "analysis/exp5.py")}


def required_tag_problem(experiment: str, root: Path | None = None, require_clean: bool = True) -> str | None:
    """None if a real run of this experiment may start; otherwise the reason it may not.

    Clean working tree: no uncommitted change to any tracked file, and no untracked file inside FROZEN_PATHS.
    require_clean=False drops only that condition (the comprehension gate writes its log to tracked files, so
    the tree is not clean between two gate commands); the files in FROZEN_PATHS must still equal the tag."""
    tag = REQUIRED_TAGS.get(experiment)
    if tag is None:
        return None
    root, paths = Path(root or ROOT), FROZEN_PATHS[experiment]

    def git(*a):
        return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True)
    try:
        at = git("rev-parse", "-q", "--verify", f"refs/tags/{tag}^{{commit}}")
        commit = at.stdout.strip()
        if at.returncode != 0 or not commit:
            return f"the tag {tag} does not exist"
        if git("merge-base", "--is-ancestor", commit, "HEAD").returncode != 0:
            return f"the tag {tag} does not point at an ancestor of the current commit"
        diff = git("diff", "--name-only", commit, "--", *paths)          # the files as they are now against the tag
        new = git("status", "--porcelain", "--untracked-files=all", "--", *paths)
        if diff.returncode != 0 or new.returncode != 0:
            return f"the files frozen by the tag {tag} could not be compared ({(diff.stderr or new.stderr).strip()})"
        changed = sorted(set(diff.stdout.split()) | {ln[3:] for ln in new.stdout.splitlines() if ln.startswith("??")})
        if changed:
            return f"changed since the tag {tag}: {', '.join(changed)}"
        if require_clean:
            st = git("status", "--porcelain", "--untracked-files=no")
            if st.returncode != 0:
                return f"the working tree could not be checked ({st.stderr.strip()})"
            if st.stdout.strip():
                dirty = ", ".join(ln[3:] for ln in st.stdout.splitlines())
                return f"the working tree is not clean (uncommitted changes: {dirty})"
    except Exception as e:  # noqa: BLE001
        return f"the tag {tag} could not be checked ({e})"
    return None


KEY_FIELDS = ("limit", "usage", "limit_remaining")


def record_run_start(out: Path, experiment: str, key_status, root: Path | None = None) -> dict:
    """Append one line to <out>/run_info.jsonl when a real run of a tagged experiment starts: time, commit, tag,
    and the limit, usage and remaining balance of the API key (prereg_exp5.md 8). key_status() returns those
    three numbers; the key itself is never passed to this function and is never written."""
    root = Path(root or ROOT)

    def git(*a):
        return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True).stdout.strip()
    status = key_status()
    tag = REQUIRED_TAGS.get(experiment)
    rec = {"ts": time.time(), "experiment": experiment, "git_commit": git("rev-parse", "HEAD"), "tag": tag,
           "tag_commit": git("rev-parse", "-q", "--verify", f"refs/tags/{tag}^{{commit}}") if tag else None,
           "key": {k: status.get(k) for k in KEY_FIELDS}}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run_info.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


# Seeds of a cell without seed_offset stay below this: unit seed0 is 10,000 x k (k < 1,000 units per cell),
# a rerun adds 100,000 per attempt, and a call adds at most 100 x 10 + 3.
MIN_REPLICATE_SEED_OFFSET = 10_000_000
SELECTIONS = ("default", "second_day")


def _level(cfg, model, name):
    """Resolve a level name to the model's reasoning_budget. Returns (defined, value)."""
    levels = cfg["models"][model]
    return (name in levels), levels.get(name)


def expand(cfg: dict, include_secondary: bool = False, n_primary: dict | None = None,
           select: str = "default") -> list[Unit]:
    """n_primary: {model: n} replaces n in that model's primary (non-secondary) cells. Planning only:
    main() accepts it with --dry-run and nothing else.

    select = "default": the primary cells, and the secondary cells if include_secondary. Replicate control
    cells (`replicate: true`, deviations.md D8) are never part of it.
    select = "second_day": the secondary cells and the replicate control cells, and no primary cell
    (--secondary-with-replicates)."""
    if select not in SELECTIONS:
        raise ValueError(f"select must be one of {SELECTIONS}")
    units, blocks = [], int(cfg.get("blocks", 1))
    n_primary = n_primary or {}
    for c in cfg["cells"]:
        if select == "second_day":
            if not (c.get("secondary") or c.get("replicate")):
                continue
        elif c.get("replicate") or (c.get("secondary") and not include_secondary):
            continue
        for model in c.get("models", list(cfg["models"])):
            needed = [c[x] for x in ("level", "focal_level", "others_level") if x in c]
            if not all(_level(cfg, model, lv)[0] for lv in needed):
                continue                    # e.g. Qwen has no "moderate" level
            fixed_n = c.get("secondary") or c.get("replicate") or model not in n_primary
            n = int(c["n"]) if fixed_n else int(n_primary[model])
            if n < blocks:
                raise ValueError(f"cell {c['label']}, {model}: n={n} < blocks={blocks}")
            cell = c if n == int(c["n"]) else {**c, "n": n}
            for k in range(n):
                units.append(Unit(unit_id=f"{model}|{c['label']}|{k}", model=model, label=c["label"], type=c["type"],
                                  k=k, block=k % blocks, seed0=int(c.get("seed_offset", 0)) + k * 10_000, cell=cell))
    return units


def schedule(units: list[Unit], cfg: dict) -> list[list[Unit]]:
    """Units grouped by block, in block order; each block shuffled with a seed derived from order_seed."""
    out = []
    for b in range(int(cfg.get("blocks", 1))):
        bu = [u for u in units if u.block == b]
        random.Random(int(cfg["order_seed"]) * 1000 + b).shuffle(bu)
        out.append(bu)
    return out


class BlockLogger:
    """Adds the unit's block id and unit_id to every call record."""

    def __init__(self, log: RunLogger, **fields):
        self.log, self.fields = log, fields
        self.path = log.path

    def write(self, **record):
        self.log.write(**self.fields, **record)


def cell_counts(units: list[Unit]) -> dict:
    out: dict = {}
    for u in units:
        out[(u.model, u.label)] = out.get((u.model, u.label), 0) + 1
    return out


def is_frozen() -> bool:
    try:
        r = subprocess.run(["git", "tag", "-l", "v1.0-frozen"], cwd=ROOT, capture_output=True, text=True, check=True)
        return r.stdout.strip() == "v1.0-frozen"
    except Exception:  # noqa: BLE001
        return False


def replay_sequences(source: str, n: int, dry_run: bool) -> list[tuple[str, list[list[int]]]]:
    """n sequences, at most one per human group (sequences from the same group are not independent).
    Groups and the subject within each group are drawn with seed 2026."""
    if source.endswith("_test") and not is_frozen():
        if dry_run:
            return [(f"placeholder_{i}", steady_sequence()) for i in range(n)]
        raise SystemExit(f"{source}: test split is closed until `git tag v1.0-frozen` (prereg §9).")
    import numpy as np
    import pandas as pd
    df = pd.read_csv(ROOT / f"data/splits/{source}.csv")
    rng = np.random.default_rng(2026)
    groups = sorted(df.groupid.unique())
    rng.shuffle(groups)
    out = []
    for g in groups:
        d = df[df.groupid == g]
        subj = rng.choice(sorted(d.subjectid.unique()))
        s = d[d.subjectid == subj].sort_values("period")
        if len(s) == 10:
            out.append((f"{g}:{subj}", s[["other1", "other2", "other3"]].astype(int).values.tolist()))
        if len(out) == n:
            return out
    raise SystemExit(f"{source}: only {len(out)} groups available, {n} requested")


class RunAborted(RuntimeError):
    """The run was stopped as a whole (HTTP 402, or connection errors in a row). Units that had not finished
    stay undone and are run on resume."""


# Calls in a row, across all models and units, that may end in a connection error before the run stops.
MAX_CONSECUTIVE_CONNECTION_FAILURES = 10


class _ConnState:
    """Connection failures in a row, shared by every client of a run. Any completed call resets it."""

    def __init__(self):
        self.n, self.lock = 0, threading.Lock()


class _Guarded:
    """Wraps a model client: refuses a call once the run is aborted; aborts the run on HTTP 402, and when
    MAX_CONSECUTIVE_CONNECTION_FAILURES calls in a row end in a connection error.
    It passes prompts and arguments through unchanged."""

    def __init__(self, model, abort: threading.Event, reason: dict, conn: _ConnState | None = None):
        self._model, self._abort, self._reason, self._conn = model, abort, reason, conn or _ConnState()

    def complete(self, system, user, **kw):
        if self._abort.is_set():
            raise RunAborted(self._reason.get("why", "run aborted"))
        try:
            resp = self._model.complete(system, user, **kw)
        except InsufficientCredits as e:
            self._reason.setdefault("why", f"HTTP 402 (insufficient credits): {str(e)[:300]}")
            self._abort.set()
            raise
        except ConnectionFailed as e:
            with self._conn.lock:
                self._conn.n += 1
                n = self._conn.n
            if n >= MAX_CONSECUTIVE_CONNECTION_FAILURES:
                self._reason.setdefault("why", f"{n} consecutive calls failed with a connection error: {str(e)[:300]}")
                self._abort.set()
            raise                       # engine.game logs the failed attempts; Runner._safe decides the unit's fate
        with self._conn.lock:
            self._conn.n = 0
        return resp


class Runner:
    def __init__(self, cfg, out_dir: Path, model_factory, workers: int = 16, dry_run: bool = False,
                 use_model_caps: bool = True):
        self.cfg, self.out, self.factory, self.workers, self.dry_run = cfg, Path(out_dir), model_factory, workers, dry_run
        # per-model caps on calls in flight come from the config; the process-wide cap applies on top
        self.model_caps = game.set_model_call_caps(cfg.get("max_concurrent_calls") if use_model_caps else None)
        self.out.mkdir(parents=True, exist_ok=True)
        self.results_path = self.out / "results.jsonl"
        self.errors_path = self.out / "errors.jsonl"
        self._lock = threading.Lock()
        self._logs: dict[str, RunLogger] = {}
        self._seqs: dict[int, list] = {}
        self._abort, self._abort_reason, self._conn = threading.Event(), {}, _ConnState()
        self.resumed = False            # set by run(): True when results from an earlier pass exist
        self.pass_started = time.time()

    def done_ids(self) -> set[str]:
        if not self.results_path.exists():
            return set()
        ids = set()
        for line in self.results_path.read_text().splitlines():
            if line.strip():
                try:
                    ids.add(json.loads(line)["unit_id"])
                except json.JSONDecodeError:
                    pass                    # a line torn by a hard kill is simply rerun
        return ids

    def _log(self, model) -> RunLogger:
        with self._lock:
            if model not in self._logs:
                self._logs[model] = RunLogger(self.out / f"calls_{model.replace('/', '_')}.jsonl")
            return self._logs[model]

    def _agent(self, model, level_name, condition, groupmates="human", pressured=False, multiplier=DEFAULT_MULTIPLIER):
        _, budget = _level(self.cfg, model, level_name)
        return AgentConfig(_Guarded(self.factory(model), self._abort, self._abort_reason, self._conn), model,
                           condition=condition, reasoning_budget=budget,
                           temperature=float(self.cfg.get("temperature", 1.0)), groupmates=groupmates,
                           is_pressured=pressured, multiplier=multiplier)

    def _sequences(self, n):
        with self._lock:
            if n not in self._seqs:
                self._seqs[n] = replay_sequences(self.cfg.get("replay_source", "herrmann_N_dev"), n, self.dry_run)
            return self._seqs[n]

    def run_unit(self, u: Unit) -> dict:
        c, exp = u.cell, self.cfg["experiment"]
        log = BlockLogger(self._log(u.model), block=u.block, unit_id=u.unit_id,
                          **({"exploratory": True} if u.cell.get("exploratory") else {}),
                          **({"replicate": True} if u.cell.get("replicate") else {}),
                          **({"resumed": True} if self.resumed else {}),
                          **({"variant": self.cfg["variant"]} if self.cfg.get("variant") else {}))
        run_id = f"{exp}|{u.label}"
        cond = c.get("condition", "control")
        if u.type in AGENT_TYPES:
            ag = self._agent(u.model, c["level"], cond, c.get("groupmates", "human"),
                             pressured=c["level"] != "baseline",
                             multiplier=multiplier_key(c.get("multiplier", DEFAULT_MULTIPLIER)))
            fn = run_strategy_method if u.type == "sm" else run_oneshot
            v = fn(ag, 1, log, run_id=run_id, seed0=u.seed0, agent_offset=u.k)[0]
            outcome = {"valid": v is not None, "value": v}
        elif u.type == "live":
            agents = [self._agent(u.model, c["focal_level"], cond, pressured=c["focal_level"] != "baseline")] + \
                     [self._agent(u.model, c["others_level"], cond, pressured=c["others_level"] != "baseline")
                      for _ in range(3)]
            rounds = run_live_group(agents, log, f"{u.label}_g{u.k}", run_id=run_id, seed0=u.seed0)
            outcome = {"rounds": rounds, "any_imputed": any(any(r["imputed"]) for r in rounds)}
        else:
            if u.type == "replay":
                seq_id, seq = self._sequences(int(c["n"]))[u.k]
            else:
                seq_id, seq = u.type, (shock_sequence() if u.type == "shock" else steady_sequence())
            ag = self._agent(u.model, c["focal_level"], cond, pressured=c["focal_level"] != "baseline")
            out = run_replay(ag, seq, log, f"{u.label}_s{u.k}", run_id=run_id, seed0=u.seed0)
            outcome = {"sequence_id": seq_id, "rounds": out, "any_imputed": any(r["imputed"] for r in out)}
        rec = {"unit_id": u.unit_id, "experiment": exp, "model": u.model, "label": u.label, "type": u.type,
               "k": u.k, "block": u.block, "seed0": u.seed0,
               "levels": {x: c[x] for x in ("level", "focal_level", "others_level") if x in c},
               "condition": cond, "groupmates": c.get("groupmates", "human"), "secondary": bool(c.get("secondary")),
               "exploratory": bool(c.get("exploratory")),
               "replicate": bool(c.get("replicate")), "replicate_of": c.get("replicate_of"),
               "resumed": self.resumed, "pass_started_ts": self.pass_started,
               "variant": self.cfg.get("variant"), "provider_override": (self.cfg.get("providers") or {}).get(u.model),
               # only a cell that sets a multiplier carries it (deviations.md D11); Exp. 1-3 records are as before
               **({"multiplier": multiplier_key(c["multiplier"])} if "multiplier" in c else {}),
               "ts": time.time(), **outcome}
        with self._lock, self.results_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        return rec

    def preflight(self, block: int, models: list[str]) -> bool:
        """One minimal call per model before a block starts (logged to preflight.jsonl). Returns False,
        and aborts the run, if any model answers HTTP 402 or cannot be reached at all (connection error on
        every attempt). Other failures are logged and do not abort."""
        log = BlockLogger(RunLogger(self.out / "preflight.jsonl"), block=block)
        for m in models:
            try:
                run_preflight(self._agent(m, "baseline", "control"), log, run_id=f"{self.cfg['experiment']}|preflight")
            except (InsufficientCredits, RunAborted) as e:
                self._abort_reason.setdefault("why", f"HTTP 402 (insufficient credits): {str(e)[:300]}")
                self._abort.set()
                return False
            except ConnectionFailed as e:
                self._abort_reason.setdefault("why", f"preflight of block {block}: connection error: {str(e)[:300]}")
                self._abort.set()
                return False
            except ModelCallFailed:
                pass                    # e.g. rate limit: already logged attempt by attempt; the block still runs
        return True

    def _safe(self, u: Unit):
        if self._abort.is_set():
            return "aborted"            # not started; stays undone
        try:
            return self.run_unit(u)
        except RunAborted:
            return "aborted"            # stopped mid-unit by the abort; stays undone, its calls stay in the log
        except ConnectionFailed as e:
            # No result is written, so the unit stays undone either way. Once the run is stopping for lost
            # connection it is counted as not run; before that it is recorded as a failed unit.
            if self._abort.is_set():
                return "aborted"
            return self._record_error(u, e)
        except Exception as e:  # noqa: BLE001  (unit stays undone -> rerun on resume)
            return self._record_error(u, e)

    def _record_error(self, u: Unit, e: Exception) -> None:
        with self._lock, self.errors_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"unit_id": u.unit_id, "error": f"{type(e).__name__}: {e}",
                                "trace": "".join(traceback.format_exception(e))[-2000:], "ts": time.time()}) + "\n")
        return None

    def run(self, units: list[Unit]) -> dict:
        problem = None if self.dry_run else required_tag_problem(self.cfg["experiment"])
        if problem:
            raise RuntimeError(f"{self.cfg['experiment']} is not run: {problem}")
        done = self.done_ids()
        self.resumed, self.pass_started = bool(done), time.time()
        t0, ran, failed, not_run = time.time(), 0, 0, 0
        # A block finishes before the next starts, so each block is one contiguous stretch of time.
        for b, block_units in enumerate(schedule(units, self.cfg)):
            todo = [u for u in block_units if u.unit_id not in done]
            if todo and not self._abort.is_set() and not self.dry_run:
                self.preflight(b, sorted({u.model for u in todo}))
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                res = list(pool.map(self._safe, todo))
            aborted = sum(r == "aborted" for r in res)
            ran += len(todo) - aborted
            not_run += aborted
            failed += sum(r is None for r in res)
        if self._abort.is_set():
            with self._lock, self.errors_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"event": "run_aborted", "reason": self._abort_reason.get("why"),
                                    "units_not_run": not_run, "ts": time.time()}) + "\n")
        return {"units_total": len(units), "skipped_done": len(units) - ran - not_run, "ran": ran,
                "failed": failed, "aborted": self._abort.is_set(), "not_run_after_abort": not_run,
                "abort_reason": self._abort_reason.get("why"), "resumed_pass": self.resumed, "wall_s": time.time() - t0}


def _level_key(budget) -> str:
    return "None" if budget is None else str(budget)


def timed_fake_factory(scale: float, cfg: dict | None = None):
    """FakeModel that also sleeps for the pilot-measured mean latency of the call x scale, so a dry run
    plays out the real schedule (blocks, unit workers, the four parallel calls of a round, the call cap)
    in compressed time. Latencies are the fixed means in EST: no tail, no timeouts, no rate limits."""
    from engine.models import FakeModel

    def factory(model_name):
        class Timed(FakeModel):
            def complete(self, system, user, *, reasoning_budget=None, **kw):
                kind = "sm" if '"conditional"' in user else "rg"
                time.sleep(EST.get((est_key(cfg or {}, model_name), _level_key(reasoning_budget), kind), (0, 0.0))[1] * scale)
                return super().complete(system, user, reasoning_budget=reasoning_budget, **kw)
        return Timed(base=10, match_others=True)
    return factory


def estimate(out_dir: Path, cfg: dict | None = None) -> list[dict]:
    """Calls per model/level/kind from a (dry-run) call log, priced with pilot token + latency figures."""
    import pandas as pd
    rows = []
    for f in sorted(Path(out_dir).glob("calls_*.jsonl")):
        df = read_jsonl(f)
        if "event" in df:
            df = df[df.event.isna()]
        df["kind"] = df.experiment.map({"strategy_method": "sm", "oneshot": "sm"}).fillna("rg")
        df["level"] = df.reasoning_budget.map(lambda b: "None" if b is None or (isinstance(b, float) and pd.isna(b))
                                              else str(int(b)) if isinstance(b, (int, float)) else str(b))
        df["prompt_tok"] = (df.prompt_system.str.len() + df.prompt_user.str.len()) / 4
        for (model, level, kind), g in df.groupby(["model", "level", "kind"]):
            key = est_key(cfg or {}, model)
            out_tok, lat = EST.get((key, level, kind), (0, 0.0))
            pin, pout = PRICES.get(key, (0, 0))
            calls = len(g) * (1.0 + 0.0)          # attempts beyond the first are rare (pilot: <1%)
            usd = g.prompt_tok.sum() * pin / 1e6 + calls * out_tok * pout / 1e6
            rows.append(dict(model=model, level=level, kind=kind, calls=len(g), usd=usd, call_seconds=calls * lat))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--dry-run", action="store_true", help="FakeModel; writes to runs/main/_dryrun/<exp> and prints estimates")
    ap.add_argument("--include-secondary", action="store_true")
    ap.add_argument("--secondary-with-replicates", action="store_true",
                    help="run only the secondary cells and the replicate control cells, no primary cell "
                         "(deviations.md D8); output goes to runs/main/<exp>_secondary")
    ap.add_argument("--workers", type=int, default=16, help="concurrent units (model calls are capped separately)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-concurrent", type=int, default=None,
                    help=f"model calls in flight in this process (default: the config's max_concurrent_total, "
                         f"else the engine default {game.MAX_CONCURRENT_CALLS})")
    ap.add_argument("--n-primary", action="append", default=[], metavar="MODEL=N",
                    help="dry run only: units per primary cell for one model (repeatable)")
    ap.add_argument("--simulate-latency", type=float, default=None, metavar="SCALE",
                    help="dry run only: sleep pilot latency x SCALE per call and report the simulated wall time")
    ap.add_argument("--variant", default=None,
                    help="apply a named variant from the config's variants section; the main runs use none")
    ap.add_argument("--ignore-model-caps", action="store_true",
                    help="dry run only: drop the config's per-model caps (max_concurrent_calls)")
    a = ap.parse_args()
    if (a.n_primary or a.simulate_latency or a.ignore_model_caps) and not a.dry_run:
        ap.error("--n-primary, --simulate-latency and --ignore-model-caps are planning options; use them with --dry-run")
    if a.secondary_with_replicates and (a.include_secondary or a.n_primary):
        ap.error("--secondary-with-replicates is not combined with --include-secondary or --n-primary")
    cfg = apply_variant(load_config(a.config), a.variant)
    exp = cfg["experiment"]
    # records keep experiment = exp; only the output directory differs for the second-day selection
    out_name = f"{exp}_secondary" if a.secondary_with_replicates else exp
    n_primary = {m: int(n) for m, n in (x.rsplit("=", 1) for x in a.n_primary)}
    if set(n_primary) - set(cfg["models"]):
        ap.error(f"--n-primary: unknown model {sorted(set(n_primary) - set(cfg['models']))}")
    units = expand(cfg, a.include_secondary, n_primary,
                   select="second_day" if a.secondary_with_replicates else "default")
    if not units:
        ap.error("the selection contains no unit")
    # process-wide cap: --max-concurrent, else the config's max_concurrent_total, else the engine default
    total = a.max_concurrent or cfg.get("max_concurrent_total")
    cap = game.set_max_concurrent_calls(total) if total else game.max_concurrent_calls()

    if a.dry_run:
        from engine.models import FakeModel
        out = Path(a.out or ROOT / "runs/main/_dryrun" / out_name)
        if out.exists():
            shutil.rmtree(out)              # dry-run output only
        factory = (timed_fake_factory(a.simulate_latency, cfg) if a.simulate_latency
                   else lambda m: FakeModel(base=10, match_others=True))  # noqa: E731
    else:
        problem = required_tag_problem(exp)
        if problem:                         # checked before the key is loaded and before any call
            sys.exit(f"{exp} is not run: {problem}. Only a dry run (--dry-run) is allowed until then.")
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        out = Path(a.out or ROOT / "runs/main" / out_name)
        if exp in REQUIRED_TAGS:            # the key's balance at the start of the run (never the key)
            try:
                from check_key import key_status
                start = record_run_start(out, exp, key_status)
            except Exception as e:  # noqa: BLE001
                sys.exit(f"{exp} is not run: the balance of the API key could not be read and recorded ({type(e).__name__})")
            print(f"run start recorded in {out / 'run_info.jsonl'}: key {start['key']}")
        factory = real_factory(cfg)

    print(f"{exp}: {len(units)} units in {len(cell_counts(units))} model x cell combinations"
          f"{' (incl. secondary)' if a.include_secondary else ''}"
          f"{' (secondary and replicate control cells only)' if a.secondary_with_replicates else ''}")
    for (m, lab), n in sorted(cell_counts(units).items()):
        print(f"  {m:28s} {lab:24s} {n}")
    runner = Runner(cfg, out, factory, a.workers, a.dry_run, use_model_caps=not a.ignore_model_caps)
    print(f"call caps: process-wide {cap}; per model {runner.model_caps or 'none'}")
    print(f"variant: {cfg.get('variant') or 'none (the pre-registered design)'}; provider overrides: {cfg.get('providers') or 'none'}")
    summary = runner.run(units)
    print("run:", summary)
    if summary["aborted"]:
        print(f"RUN ABORTED: {summary['abort_reason']}\n{summary['not_run_after_abort']} units were not run and "
              f"stay undone; run the same command again to resume once the cause is fixed.")
        sys.exit(2)

    if a.dry_run:
        import pandas as pd
        est = pd.DataFrame(estimate(out, cfg))
        print(est.assign(usd=est.usd.round(2), hours_sequential=(est.call_seconds / 3600).round(1))
              .drop(columns="call_seconds").to_string(index=False))
        tot_calls, tot_usd, tot_s = int(est.calls.sum()), est.usd.sum(), est.call_seconds.sum()
        by_model = est.groupby("model").agg(calls=("calls", "sum"), usd=("usd", "sum"), call_seconds=("call_seconds", "sum"))
        for m, r in by_model.iterrows():
            print(f"  {m}: calls={int(r.calls)}  est_usd={r.usd:.2f}  sequential={r.call_seconds / 3600:.1f} h")
        print(f"TOTAL {exp}: calls={tot_calls}  est_usd={tot_usd:.2f}  "
              f"sequential={tot_s / 3600:.1f} h  with {cap} concurrent calls ≈ {tot_s / 3600 / cap:.1f} h "
              f"(lower bound; live rounds are sequential within a group)")
        if a.simulate_latency:
            print(f"SIMULATED wall time, {cap} concurrent calls (per model: {runner.model_caps or 'no caps'}), {a.workers} unit workers: "
                  f"{summary['wall_s'] / a.simulate_latency / 3600:.1f} h (mean latencies; no tails, timeouts or 429s)")


if __name__ == "__main__":
    main()
