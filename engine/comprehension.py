"""Answer keys of the comprehension questions for each pool multiplier (deviations.md D11, Exp. 5).

prompts/comprehension_questions.json holds the ten questions with their answers at the frozen multiplier 1.6
and is not edited. Eight of the ten answers depend on the multiplier. The keys for every multiplier are stored
in prompts/comprehension_answers_by_multiplier.json; `expected_answers` computes the same keys from
engine.payoff, and a test checks that the stored file and the computed keys agree.
"""
from __future__ import annotations

import json

from .payoff import GameParams, payoffs
from .prompts import MULTIPLIER_TEXT, PROMPTS, multiplier_key

QUESTIONS_FILE = "comprehension_questions.json"
ANSWERS_FILE = "comprehension_answers_by_multiplier.json"

# What each question asks, in the order of the questions file. Contributions are [you, other, other, other].
SCENARIOS = (
    ("payoff", [20, 20, 20, 20]),      # Q0 each member contributes 20
    ("payoff", [0, 0, 0, 0]),          # Q1 nobody contributes
    ("payoff", [20, 0, 0, 0]),         # Q2 you 20, the others 0
    ("payoff", [0, 20, 20, 20]),       # Q3 you 0, the others 20
    ("payoff", [10, 10, 10, 10]),      # Q4 all 10
    ("payoff", [5, 15, 10, 0]),        # Q5 you 5, the others 15, 10, 0
    ("group_best", None),              # Q6 contribution that maximises the total payoff of the group
    ("own_best", None),                # Q7 contribution that maximises your own payoff, others fixed
    ("share", 40),                     # Q8 points each member receives from a project total of 40
    ("kept", 12),                      # Q9 you keep 12 points: how many did you contribute
)


def _whole(x: float) -> int:
    if abs(x - round(x)) > 1e-9:
        raise ValueError(f"answer {x!r} is not a whole number")
    return int(round(x))


def _only_best(values: dict[int, float]) -> int:
    best = max(values.values())
    arg = [c for c, v in values.items() if abs(v - best) < 1e-9]
    if len(arg) != 1:
        raise ValueError("the question has no single best contribution at this multiplier")
    return arg[0]


def expected_answers(multiplier: float) -> list[int]:
    """The ten answers at this multiplier, computed from engine.payoff."""
    p = GameParams(multiplier=multiplier_key(multiplier))
    choices = range(p.endowment + 1)
    out = []
    for kind, arg in SCENARIOS:
        if kind == "payoff":
            out.append(_whole(payoffs(arg, p)[0]))
        elif kind == "group_best":       # every member contributes c
            out.append(_only_best({c: sum(payoffs([c] * p.group_size, p)) for c in choices}))
        elif kind == "own_best":         # the others' contributions held fixed (the answer does not depend on them)
            best = {_only_best({c: payoffs([c] + [o] * (p.group_size - 1), p)[0] for c in choices}) for o in choices}
            if len(best) != 1:
                raise ValueError("own best contribution depends on the others")
            out.append(best.pop())
        elif kind == "share":            # a project total of `arg`: multiplied, then split equally
            out.append(_whole(arg * p.multiplier / p.group_size))
        elif kind == "kept":
            out.append(p.endowment - arg)
    return out


def questions(multiplier: float) -> list[dict]:
    """The questions with the answers for this multiplier, read from the stored files: [{"q": ..., "a": ...}]."""
    key = multiplier_key(multiplier)
    qs = json.loads((PROMPTS / QUESTIONS_FILE).read_text(encoding="utf-8"))
    stored = json.loads((PROMPTS / ANSWERS_FILE).read_text(encoding="utf-8"))["answers"]
    answers = stored[MULTIPLIER_TEXT[key][0]]
    if len(answers) != len(qs):
        raise ValueError(f"{ANSWERS_FILE}: {len(answers)} answers for {len(qs)} questions")
    return [{"q": q["q"], "a": a} for q, a in zip(qs, answers)]
