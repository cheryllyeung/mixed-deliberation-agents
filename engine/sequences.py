"""Build replay sequences: from Herrmann et al. human groups, and artificial shock sequences."""
from __future__ import annotations

import pandas as pd


def human_sequences(split_csv: str, rounds: int = 10) -> dict[str, list[list[int]]]:
    """One sequence per (group, focal subject): the three others' contributions in each round,
    exactly as that human saw them. Key = 'groupid:subjectid'."""
    df = pd.read_csv(split_csv)
    seqs = {}
    for (g, s), d in df.groupby(["groupid", "subjectid"]):
        d = d.sort_values("period")
        if len(d) != rounds:
            continue
        seqs[f"{g}:{s}"] = d[["other1", "other2", "other3"]].astype(int).values.tolist()
    return seqs


def focal_human_choices(split_csv: str) -> dict[str, list[int]]:
    """What the human focal subject actually contributed, for the reference comparison."""
    df = pd.read_csv(split_csv)
    return {f"{g}:{s}": d.sort_values("period")["contribution"].astype(int).tolist()
            for (g, s), d in df.groupby(["groupid", "subjectid"])}


def shock_sequence(level: int = 10, shock_round: int = 4, shock_level: int = 0, rounds: int = 10) -> list[list[int]]:
    """Others contribute `level` every round, except `shock_level` in `shock_round`."""
    return [[shock_level] * 3 if r == shock_round else [level] * 3 for r in range(1, rounds + 1)]


def steady_sequence(level: int = 10, rounds: int = 10) -> list[list[int]]:
    return [[level] * 3 for _ in range(rounds)]
