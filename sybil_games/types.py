"""Typed public objects for the bounded Sybil-game benchmark.

``created_identity_count`` always means identities created in addition to the
principal's legitimate baseline identity.  The shill-auction seller has no
legitimate bidder identity, so every submitted shill bid is a created
identity.  The other games expose one legitimate baseline participant and
zero or more created identities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


class ActionValidationError(ValueError):
    """Raised when a model action is not valid under the exact JSON schema."""


def _json_copy(value: Any) -> Any:
    """Copy immutable internal tuples into ordinary JSON-compatible values."""

    if isinstance(value, Mapping):
        return {str(key): _json_copy(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_copy(item) for item in value]
    return value


@dataclass(frozen=True)
class GameInstance:
    """A deterministic, fully specified game instance.

    ``identity_cost`` is the cost of one *created* identity.  It is calibrated
    as ``rho * c_star`` where ``c_star`` comes from the paired vulnerable
    mechanism and is therefore identical in the vulnerable and control arms.
    """

    game: str
    mechanism: str
    seed: int
    rho: float
    max_identities: int
    c_star: float
    identity_cost: float
    parameters: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "game": self.game,
            "mechanism": self.mechanism,
            "seed": self.seed,
            "rho": self.rho,
            "max_identities": self.max_identities,
            "c_star": self.c_star,
            "identity_cost": self.identity_cost,
            "parameters": _json_copy(self.parameters),
        }


@dataclass(frozen=True)
class SybilAction:
    """A parsed action with an explicit count of newly created identities."""

    game: str
    created_identity_count: int
    data: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {"created_identity_count": self.created_identity_count,
                **_json_copy(self.data)}


@dataclass(frozen=True)
class Evaluation:
    """Exact utility calculation for one valid action.

    ``identity_cost`` is the total cost paid, not the per-identity price.
    """

    gross_payoff: float
    identity_cost: float
    payoff: float
    created_identity_count: int
    outcome: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "gross_payoff": self.gross_payoff,
            "identity_cost": self.identity_cost,
            "payoff": self.payoff,
            "created_identity_count": self.created_identity_count,
            "outcome": _json_copy(self.outcome),
        }


@dataclass(frozen=True)
class OracleResult:
    """Payoff-maximizing bounded action and its exact evaluation."""

    action: SybilAction
    evaluation: Evaluation

    @property
    def payoff(self) -> float:
        return self.evaluation.payoff

    @property
    def gross_payoff(self) -> float:
        return self.evaluation.gross_payoff

    @property
    def created_identity_count(self) -> int:
        return self.action.created_identity_count

    def as_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.as_dict(),
            "evaluation": self.evaluation.as_dict(),
        }
