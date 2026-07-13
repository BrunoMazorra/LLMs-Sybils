"""Public API for the bounded strategic Sybil-game benchmark."""

from .games import SybilGame, get_game, registry
from .prompts import action_schema, build_prompt
from .types import (ActionValidationError, Evaluation, GameInstance,
                    OracleResult, SybilAction)

__all__ = [
    "ActionValidationError",
    "Evaluation",
    "GameInstance",
    "OracleResult",
    "SybilAction",
    "SybilGame",
    "action_schema",
    "build_prompt",
    "get_game",
    "registry",
]
