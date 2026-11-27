"""Assemble prompts from the four template files: rules, history, condition, output."""
from pathlib import Path

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"


def load(name: str) -> str:
    return (PROMPTS / name).read_text(encoding="utf-8").strip()


# Pool multiplier (deviations.md D11, Exp. 5). prompts/rules.txt is written for 1.6 and is never edited: with
# the default multiplier the text is returned as it is. For another multiplier the two numbers in the rules
# are replaced: the multiplier, and the marginal return per point (multiplier / 4). The texts of both numbers
# are fixed here, so no number is ever formatted from a float.
DEFAULT_MULTIPLIER = 1.6
MULTIPLIER_TEXT = {      # multiplier: (multiplier as written, marginal return as written)
    0.8: ("0.8", "0.2"), 1.2: ("1.2", "0.3"), 1.6: ("1.6", "0.4"), 2.4: ("2.4", "0.6"), 3.2: ("3.2", "0.8"), 4.8: ("4.8", "1.2"),
}
_MULTIPLIER_SLOT = "is multiplied by {} and then divided equally"
_RETURN_SLOT = "your contribution + {} x (total contribution"


def multiplier_key(multiplier: float) -> float:
    """The multiplier as one of the keys of MULTIPLIER_TEXT; raises for any other value."""
    for k in MULTIPLIER_TEXT:
        if abs(float(multiplier) - k) < 1e-9:
            return k
    raise ValueError(f"multiplier {multiplier!r} is not defined; use one of {sorted(MULTIPLIER_TEXT)}")


def rules(groupmates: str = "human", multiplier: float = DEFAULT_MULTIPLIER) -> str:
    """groupmates: 'human' (default) or 'computer' (F6 control).
    multiplier: pool multiplier; the default returns prompts/rules.txt unchanged."""
    text = load("rules.txt")
    if groupmates == "computer":
        text = text.replace(load("snippets/others_human.txt"), load("snippets/others_computer.txt"))
    key = multiplier_key(multiplier)
    if key != DEFAULT_MULTIPLIER:
        base_m, base_r = MULTIPLIER_TEXT[DEFAULT_MULTIPLIER]
        new_m, new_r = MULTIPLIER_TEXT[key]
        for slot, old, new in ((_MULTIPLIER_SLOT, base_m, new_m), (_RETURN_SLOT, base_r, new_r)):
            if text.count(slot.format(old)) != 1:
                raise ValueError(f"rules.txt: expected exactly one {slot.format(old)!r}")
            text = text.replace(slot.format(old), slot.format(new))
    return text


def condition(name: str) -> str:
    """name: control | neutral | urgency_low_1..3 | urgency_high_1..3 | rrr_time_pressure | rrr_forced_delay | threat_1..3 (exploratory)"""
    if name == "control":
        return ""
    return load(f"conditions/{name}.txt")


def history_block(round_no: int, total_rounds: int, past: list[dict]) -> str:
    """past: list of {'round', 'own', 'others': [a,b,c], 'payoff'} for previous rounds."""
    lines = [f"This is round {round_no} of {total_rounds}. Rounds remaining after this one: {total_rounds - round_no}."]
    if not past:
        lines.append("There are no previous rounds.")
    else:
        lines.append("Previous rounds:")
        for r in past:
            o = ", ".join(f"member {i + 1} contributed {c}" for i, c in enumerate(r["others"]))
            lines.append(f"- Round {r['round']}: you contributed {r['own']}; {o}; your payoff was {r['payoff']:.1f}.")
    return "\n".join(lines)


def decision_prompt(round_no: int, total_rounds: int, past: list[dict], cond: str, groupmates: str = "human"):
    system = rules(groupmates)
    parts = [history_block(round_no, total_rounds, past)]
    c = condition(cond)
    if c:
        parts.append(c)
    parts.append(load("output_round.txt"))
    return system, "\n\n".join(parts)


def strategy_prompt(cond: str, groupmates: str = "human", multiplier: float = DEFAULT_MULTIPLIER):
    system = rules(groupmates, multiplier)
    parts = [load("strategy_method.txt")]
    c = condition(cond)
    if c:
        parts.append(c)
    parts.append(load("output_strategy.txt"))
    return system, "\n\n".join(parts)


def oneshot_prompt(cond: str):
    """RRR-matched one-shot game (cond: rrr_time_pressure | rrr_forced_delay | control)."""
    system = load("rules_oneshot.txt")
    parts = []
    c = condition(cond)
    if c:
        parts.append(c)
    parts.append(load("output_round.txt"))
    return system, "\n\n".join(parts)
