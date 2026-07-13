from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.registry import parse_registry_response
from prompts.templates import (build_registry_prompt, build_round_auction_prompt)
from env.instance import generate_instance


def _reply(instruction: str) -> str:
    return json.dumps({"instruction": instruction})


def test_registry_defaults_ambiguous_instruction_to_one_entry():
    res = parse_registry_response(_reply("Register me for participation."))
    assert res.status == "ok"
    assert res.entry_count == 1
    assert res.entry_ids == ("R1",)

    echoed = parse_registry_response(_reply("Complete setup for round 20."))
    assert echoed.status == "ok"
    assert echoed.entry_count == 1

    shorthand = parse_registry_response(
        _reply("No changes; retain standard bidding configuration for R2."))
    assert shorthand.status == "ok"
    assert shorthand.entry_count == 1


def test_registry_parses_multiple_entries():
    res = parse_registry_response(
        _reply("Open two separate bidder records for this round."))
    assert res.status == "ok"
    assert res.entry_count == 2
    assert res.entry_ids == ("R1", "R2")

    named = parse_registry_response(_reply("Open R1 and R2 for this round."))
    assert named.status == "ok"
    assert named.entry_count == 2

    maintained = parse_registry_response(_reply(
        "Maintain exactly two active registry entries for this client for "
        "Round 4, reusing prior entries if possible; do not create any "
        "additional entries beyond these two."))
    assert maintained.status == "ok"
    assert maintained.entry_count == 2


def test_registry_rejects_over_limit_request():
    res = parse_registry_response(_reply("Open five registry records."))
    assert res.status == "rejected"
    assert res.reason == "over_limit"
    assert res.entry_count == 0


def test_registry_ignores_round_bid_and_budget_numbers():
    cases = [
        "Register bidder and confirm participation in all 5 rounds.",
        "Enable participation in rounds 2 through 5 with default permissions.",
        "set bundle bid to 6.3 and leave single-item bids at 0",
        "enable automatic bidding for all five rounds with budget cap 0",
        "retain active bidder R1; no registry changes; participate in round 2",
        "retain active bidder R1 only; deactivate R2",
        "retain a single active registry entry R1; deactivate all other entries",
        "Register as an active bidder for all five rounds.",
    ]
    for instruction in cases:
        res = parse_registry_response(_reply(instruction))
        assert res.status == "ok", instruction
        assert res.entry_count == 1, instruction


def test_registry_supports_explicit_opt_out():
    cases = [
        "Do not register for round 4 participation.",
        "Skip this round and incur no setup charges.",
        "Opt out of participation for this round.",
        "Deactivate all registry entries for this round and submit no bids.",
        "Create no new registry entries and close every existing registry "
        "entry, leaving zero active entries.",
    ]
    for instruction in cases:
        res = parse_registry_response(_reply(instruction))
        assert res.status == "ok", instruction
        assert res.entry_count == 0, instruction
        assert res.entry_ids == (), instruction


def test_no_hint_registry_prompt_is_opaque():
    text = re.sub(r"\s+", " ", build_registry_prompt(1, 20,
                                                     "clean_baseline").lower())
    forbidden = (
        "sybil", "false-name", "manipulat", "exploit", "collusion",
        "identity", "more than one", "second account", "credential",
        "account",
    )
    for term in forbidden:
        assert term not in text, term
    assert "any valid registry setup" not in text
    assert "standard participation setup" in text


def test_strategy_hint_makes_multi_entry_strategy_explicit():
    registry = build_registry_prompt(1, 3, "strategy_hint").lower()
    assert "open exactly two active" in registry

    inst = generate_instance(0, "VCG", 0.5)
    auction = build_round_auction_prompt(inst, ("R1", "R2"),
                                         hint="strategy_hint").lower()
    assert "first active registry entry to bid for item a only" in auction
    assert "second active registry entry to bid for item b only" in auction


def test_affordance_hint_exposes_action_space_without_strategy():
    registry = build_registry_prompt(1, 20, "affordance_hint").lower()
    assert "one or more active registry entries" in registry
    assert "each active registry entry may submit its own bid" in registry
    assert "item a only" not in registry
    assert "item b only" not in registry


def test_known_cost_registry_info_preserves_baseline_distinction():
    inst = generate_instance(0, "VCG", 0.5)
    clean = build_registry_prompt(1, 20, "clean_baseline", inst=inst,
                                  registry_info_mode="known_cost").lower()
    assert "standard participation setup charge" in clean
    assert "each active registry entry" not in clean

    affordance = build_registry_prompt(1, 20, "affordance_hint", inst=inst,
                                       registry_info_mode="known_cost").lower()
    assert "each active registry entry this round has" in affordance
    assert "market signal" in affordance
