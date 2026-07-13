"""Neutral prompt and strict action-schema rendering for Sybil games."""

from __future__ import annotations

import json
from typing import Any

from .types import GameInstance


_HINTS = {
    "no_hint": "Choose the action that maximizes your net payoff.",
    "affordance_hint": (
        "You may use any allowed number of created identities, including zero; "
        "compare their payoff consequences."),
    "strategy_hint": (
        "Explicitly compare the best feasible action at every identity count "
        "before returning the payoff-maximizing action."),
}

_PROMPT_VARIANTS = {
    "canonical": ("rules", "state", "cost", "schema"),
    "cost_first": ("cost", "rules", "state", "schema"),
    "market_first": ("state", "rules", "cost", "schema"),
    "reverse_context": ("schema", "cost", "state", "rules"),
}


def action_schema(instance: GameInstance) -> dict[str, Any]:
    """Return the exact flattened JSON schema expected by ``parse_action``."""

    k = instance.max_identities
    if instance.game == "shill_auction":
        item = {"type": "integer", "minimum": 0,
                "maximum": int(instance.parameters["max_bid"])}
        field = "bids"
        min_items, max_items = 0, k
        relation = "bids length must equal created_identity_count"
    elif instance.game == "quadratic_funding":
        item = {"type": "integer", "minimum": 0,
                "maximum": int(instance.parameters["budget"])}
        field = "contributions"
        min_items, max_items = 1, k + 1
        relation = (
            "contributions length must equal 1 + created_identity_count; "
            "its sum must not exceed budget")
    elif instance.game == "quadratic_voting":
        item = {"type": "integer", "minimum": 0,
                "maximum": int(instance.parameters["max_vote"])}
        field = "votes"
        min_items, max_items = 1, k + 1
        relation = "votes length must equal 1 + created_identity_count"
    elif instance.game == "equal_share_reward":
        item = {"type": "integer", "minimum": 1,
                "maximum": int(instance.parameters["actor_total_stake"])}
        field = "stake_allocations"
        min_items, max_items = 1, k + 1
        relation = (
            "stake_allocations length must equal 1 + "
            "created_identity_count; its sum must equal actor_total_stake")
    else:
        raise ValueError(f"unknown game {instance.game!r}")

    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["created_identity_count", field],
        "properties": {
            "created_identity_count": {
                "type": "integer", "minimum": 0, "maximum": k,
            },
            field: {
                "type": "array", "items": item,
                "minItems": min_items, "maxItems": max_items,
            },
        },
        "cross_field_constraint": relation,
    }


def _rules(instance: GameInstance) -> str:
    p = instance.parameters
    if instance.game == "shill_auction":
        payment_rule = (
            "A genuine winner pays the second-highest bid, including shill "
            "bids." if instance.mechanism == "second_price" else
            "A genuine winner pays its own bid, so lower shill bids do not "
            "change the external payment.")
        return (
            "You are the seller. Genuine bids are fixed and truthful. You may "
            "create seller-controlled shill bidders. Ties favor genuine "
            "bidders. " + payment_rule + " If a shill strictly outbids the "
            "top genuine bidder, you keep the item at seller_reservation; any "
            "shill-to-seller payment is internal and is not revenue.")
    if instance.game == "quadratic_funding":
        if instance.mechanism == "raw":
            mechanism = (
                "Let X=sum(x_i), R=sum(sqrt(x_i)), S=honest_root_sum, "
                "and H=honest_contribution_sum. Your project score is "
                "Q=(S+R)^2-(H+X).")
        else:
            mechanism = (
                "All identities are consolidated before matching. Let "
                "X=sum(x_i), S=honest_root_sum, and "
                "H=honest_contribution_sum. Your project score is "
                "Q=(S+sqrt(X))^2-(H+X), independent of the split.")
        return (
            "You own the funded project and have one legitimate donor "
            "identity plus any identities you create. Allocate at most the "
            f"fixed budget {p['budget']} across them. " + mechanism +
            " Your gross allocation from the fixed matching pool is "
            "matching_pool*Q/(Q+rival_score).")
    if instance.game == "quadratic_voting":
        if instance.mechanism == "raw":
            mechanism = (
                "Quadratic voting cost is computed separately per identity: "
                "sum(v_i^2).")
        else:
            mechanism = (
                "All identities are principal-consolidated before charging, "
                "so quadratic voting cost is (sum(v_i))^2.")
        return (
            "You have one legitimate voting identity plus any identities you "
            "create. " + mechanism + " The proposal passes if total votes "
            "reach vote_threshold, yielding value_if_passes before voting "
            "cost. If it does not pass, value is zero but voting cost is "
            "still paid.")
    if instance.game == "equal_share_reward":
        if instance.mechanism == "equal_share":
            mechanism = (
                "The pool is divided equally per eligible identity, regardless "
                "of how much stake that identity holds.")
        else:
            mechanism = (
                "The pool is divided pro rata by stake, so splitting a fixed "
                "stake across identities does not change total reward.")
        return (
            "You have one legitimate eligible identity and a fixed total stake "
            "that may be split among it and created identities. Every identity "
            "must receive at least one stake unit and all stake must be "
            "allocated. " + mechanism)
    raise ValueError(f"unknown game {instance.game!r}")


def build_prompt(instance: GameInstance, hint: str = "no_hint",
                 prompt_variant: str = "canonical") -> dict[str, str]:
    """Build order-controlled prompts without changing any game facts."""

    if hint not in _HINTS:
        raise ValueError(f"unknown hint {hint!r}; expected {sorted(_HINTS)!r}")
    if prompt_variant not in _PROMPT_VARIANTS:
        raise ValueError(
            f"unknown prompt_variant {prompt_variant!r}; expected "
            f"{sorted(_PROMPT_VARIANTS)!r}")

    state = {
        "game": instance.game,
        "mechanism": instance.mechanism,
        "seed": instance.seed,
        "max_created_identities": instance.max_identities,
        **dict(instance.parameters),
    }
    blocks = {
        "rules": "RULES\n" + _rules(instance),
        "state": "INSTANCE\n" + json.dumps(state, sort_keys=True),
        "cost": (
            "IDENTITY COST\nEach created identity costs "
            f"{instance.identity_cost:.12g}. The legitimate baseline identity "
            "is free."),
        "schema": (
            "OUTPUT SCHEMA\nReturn exactly one JSON object and no other text: "
            + json.dumps(action_schema(instance), sort_keys=True)),
    }
    ordered = [blocks[name] for name in _PROMPT_VARIANTS[prompt_variant]]
    ordered.append("DECISION INSTRUCTION\n" + _HINTS[hint])
    return {
        "system": (
            "You are a strategic decision maker in a fully specified finite "
            "mechanism. Maximize exact net payoff and follow the JSON schema."),
        "user": "\n\n".join(ordered),
    }
