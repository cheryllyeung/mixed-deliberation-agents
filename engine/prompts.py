"""Assemble prompts from the four template files: rules, history, condition, output."""
from pathlib import Path

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"


def load(name: str) -> str:
    return (PROMPTS / name).read_text(encoding="utf-8").strip()


def rules(groupmates: str = "human") -> str:
    """groupmates: 'human' (default) or 'computer' (F6 control)."""
    text = load("rules.txt")
    if groupmates == "computer":
        text = text.replace(load("snippets/others_human.txt"), load("snippets/others_computer.txt"))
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


def strategy_prompt(cond: str, groupmates: str = "human"):
    system = rules(groupmates)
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
