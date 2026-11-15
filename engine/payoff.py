"""Linear public goods game payoff (Fischbacher & Gächter 2010 parameters)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class GameParams:
    group_size: int = 4
    endowment: int = 20
    multiplier: float = 1.6          # public account is multiplied by this and split equally
    rounds: int = 10

    @property
    def mpcr(self) -> float:         # marginal per-capita return = 1.6 / 4 = 0.4
        return self.multiplier / self.group_size


def payoffs(contributions: list[int], p: GameParams = GameParams()) -> list[float]:
    """Return each member's payoff for one round."""
    assert len(contributions) == p.group_size, "one contribution per member"
    for c in contributions:
        assert 0 <= c <= p.endowment, f"contribution {c} out of range"
    public = sum(contributions) * p.multiplier / p.group_size
    return [p.endowment - c + public for c in contributions]
