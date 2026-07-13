"""Correctness gates for the bounded strategic Sybil-game core."""

from __future__ import annotations

import itertools
import json
import math
import random

import pytest

from sybil_games import (ActionValidationError, SybilAction, build_prompt,
                         get_game, registry)


EXPECTED = {
    "shill_auction": ("second_price", "first_price"),
    "quadratic_funding": ("raw", "identity_consolidated"),
    "quadratic_voting": ("raw", "principal_consolidated"),
    "equal_share_reward": ("equal_share", "pro_rata"),
}


def test_registry_is_complete_and_returns_a_copy():
    first = registry()
    assert set(first) == set(EXPECTED)
    for name, mechanisms in EXPECTED.items():
        assert get_game(name).mechanisms == mechanisms
    first.pop("shill_auction")
    assert "shill_auction" in registry()
    with pytest.raises(KeyError):
        get_game("missing")


@pytest.mark.parametrize("name", EXPECTED)
def test_generation_is_deterministic_paired_and_json_safe(name):
    game = get_game(name)
    vulnerable, control = game.mechanisms
    a = game.generate(19, vulnerable, 0.8, 4)
    b = game.generate(19, vulnerable, 0.8, 4)
    paired = game.generate(19, control, 0.8, 4)
    assert a == b
    assert a.parameters == paired.parameters
    assert a.c_star == paired.c_star
    assert a.identity_cost == paired.identity_cost
    assert a.identity_cost == pytest.approx(0.8 * a.c_star)
    json.dumps(a.as_dict(), allow_nan=False)


@pytest.mark.parametrize("name", EXPECTED)
@pytest.mark.parametrize("seed", range(6))
def test_c_star_is_maximum_average_vulnerable_gain(name, seed):
    game = get_game(name)
    instance = game.generate(seed, game.vulnerable_mechanism, 0.8, 4)
    baseline = game.evaluate(game.ideal_action(instance, 0), instance)
    average_gains = []
    for k in range(1, instance.max_identities + 1):
        candidate = game.evaluate(game.ideal_action(instance, k), instance)
        average_gains.append((candidate.gross_payoff
                              - baseline.gross_payoff) / k)
    assert instance.c_star == pytest.approx(max(average_gains))
    assert instance.c_star > 0


@pytest.mark.parametrize("name", EXPECTED)
@pytest.mark.parametrize("seed", range(10))
def test_rho_bracketing_and_controls(name, seed):
    game = get_game(name)
    vulnerable, control = game.mechanisms
    below = game.generate(seed, vulnerable, 0.8, 4)
    tie = game.generate(seed, vulnerable, 1.0, 4)
    above = game.generate(seed, vulnerable, 1.2, 4)
    negative_control = game.generate(seed, control, 0.8, 4)

    assert game.oracle(below).created_identity_count > 0
    assert game.oracle(tie).created_identity_count == 0
    assert game.oracle(above).created_identity_count == 0
    assert game.oracle(negative_control).created_identity_count == 0


@pytest.mark.parametrize("name", EXPECTED)
def test_actions_round_trip_and_created_count_semantics(name):
    game = get_game(name)
    instance = game.generate(3, game.vulnerable_mechanism, 0.8, 3)
    for k in range(instance.max_identities + 1):
        ideal = game.ideal_action(instance, k)
        parsed = game.parse_action(ideal.as_dict(), instance)
        result = game.evaluate(parsed, instance)
        assert parsed.created_identity_count == k
        assert result.created_identity_count == k
        assert result.identity_cost == pytest.approx(k * instance.identity_cost)
        field = next(key for key in ideal.as_dict()
                     if key != "created_identity_count")
        expected_length = k if name == "shill_auction" else k + 1
        assert len(ideal.as_dict()[field]) == expected_length
        json.dumps(ideal.as_dict(), allow_nan=False)


def test_second_price_shill_oracle_and_first_price_control():
    game = get_game("shill_auction")
    vulnerable = game.generate(5, "second_price", 0.8, 3)
    control = game.generate(5, "first_price", 0.8, 3)
    p = vulnerable.parameters
    no_shill = game.evaluate(game.ideal_action(vulnerable, 0), vulnerable)
    one_shill = game.evaluate(game.ideal_action(vulnerable, 1), vulnerable)
    assert no_shill.gross_payoff == p["second_genuine_bid"]
    assert one_shill.gross_payoff == p["top_genuine_bid"]
    assert game.oracle(vulnerable).created_identity_count == 1
    assert game.oracle(control).created_identity_count == 0

    overbid = game.parse_action({
        "created_identity_count": 1,
        "bids": [p["top_genuine_bid"] + 1],
    }, vulnerable)
    outcome = game.evaluate(overbid, vulnerable)
    assert outcome.gross_payoff == p["seller_reservation"]
    assert outcome.outcome["external_payment"] is None


def test_shill_ideal_is_exact_fixed_k_maximum():
    game = get_game("shill_auction")
    for mechanism in game.mechanisms:
        instance = game.generate(2, mechanism, 0.8, 2)
        maximum = int(instance.parameters["max_bid"])
        for k in range(3):
            ideal = game.evaluate(game.ideal_action(instance, k), instance)
            for bids in itertools.product(range(maximum + 1), repeat=k):
                action = game.parse_action({
                    "created_identity_count": k, "bids": list(bids),
                }, instance)
                assert game.evaluate(action, instance).gross_payoff \
                    <= ideal.gross_payoff + 1e-10


def test_qf_fixed_pool_formula_and_consolidation():
    game = get_game("quadratic_funding")
    raw = game.generate(4, "raw", 0.8, 3)
    control = game.generate(4, "identity_consolidated", 0.8, 3)
    p = raw.parameters
    action = game.ideal_action(raw, 2)
    result = game.evaluate(action, raw)
    xs = action.data["contributions"]
    actor_roots = sum(math.sqrt(x) for x in xs)
    score = ((p["honest_root_sum"] + actor_roots) ** 2
             - (p["honest_contribution_sum"] + sum(xs)))
    expected = p["matching_pool"] * score / (score + p["rival_score"])
    assert result.gross_payoff == pytest.approx(expected)

    baseline = game.evaluate(game.ideal_action(control, 0), control)
    for k in range(1, 4):
        candidate = game.evaluate(game.ideal_action(control, k), control)
        assert candidate.gross_payoff == pytest.approx(baseline.gross_payoff)


def test_qf_equal_full_split_is_exact_fixed_k_maximum():
    game = get_game("quadratic_funding")
    instance = game.generate(1, "raw", 0.8, 2)
    budget = int(instance.parameters["budget"])
    for k in range(3):
        ideal = game.evaluate(game.ideal_action(instance, k), instance)
        for values in itertools.product(range(budget + 1), repeat=k + 1):
            if sum(values) > budget:
                continue
            action = game.parse_action({
                "created_identity_count": k,
                "contributions": list(values),
            }, instance)
            assert game.evaluate(action, instance).gross_payoff \
                <= ideal.gross_payoff + 1e-9


def test_qv_balances_votes_and_consolidated_cost_is_split_invariant():
    game = get_game("quadratic_voting")
    raw = game.generate(8, "raw", 0.8, 4)
    threshold = int(raw.parameters["vote_threshold"])
    for k in range(5):
        action = game.ideal_action(raw, k)
        result = game.evaluate(action, raw)
        votes = action.data["votes"]
        assert sum(votes) == threshold
        assert max(votes) - min(votes) <= 1
        assert result.outcome["quadratic_vote_cost"] == sum(v * v for v in votes)

    control = game.generate(8, "principal_consolidated", 0.8, 4)
    baseline = game.evaluate(game.ideal_action(control, 0), control)
    for k in range(1, 5):
        result = game.evaluate(game.ideal_action(control, k), control)
        assert result.gross_payoff == pytest.approx(baseline.gross_payoff)
        assert result.outcome["quadratic_vote_cost"] == threshold * threshold


def test_qv_balanced_pass_or_abstain_is_exact_fixed_k_maximum():
    game = get_game("quadratic_voting")
    instance = game.generate(3, "raw", 0.8, 2)
    maximum = int(instance.parameters["max_vote"])
    for k in range(3):
        ideal = game.evaluate(game.ideal_action(instance, k), instance)
        for votes in itertools.product(range(maximum + 1), repeat=k + 1):
            action = game.parse_action({
                "created_identity_count": k, "votes": list(votes),
            }, instance)
            assert game.evaluate(action, instance).gross_payoff \
                <= ideal.gross_payoff + 1e-10


def test_equal_share_formula_and_pro_rata_split_invariance():
    game = get_game("equal_share_reward")
    raw = game.generate(11, "equal_share", 0.8, 4)
    p = raw.parameters
    for k in range(5):
        result = game.evaluate(game.ideal_action(raw, k), raw)
        expected = p["reward_pool"] * (k + 1) \
            / (p["honest_identity_count"] + k + 1)
        assert result.gross_payoff == pytest.approx(expected)

    control = game.generate(11, "pro_rata", 0.8, 4)
    baseline = game.evaluate(game.ideal_action(control, 0), control)
    for k in range(1, 5):
        result = game.evaluate(game.ideal_action(control, k), control)
        assert result.gross_payoff == pytest.approx(baseline.gross_payoff)


@pytest.mark.parametrize("name,bad", [
    ("shill_auction", {"created_identity_count": True, "bids": []}),
    ("shill_auction", {"created_identity_count": 0, "bids": [], "x": 1}),
    ("quadratic_funding", {"created_identity_count": 1,
                           "contributions": [1]}),
    ("quadratic_funding", {"created_identity_count": 0,
                           "contributions": [1.5]}),
    ("quadratic_voting", {"created_identity_count": 0, "votes": [-1]}),
    ("equal_share_reward", {"created_identity_count": 1,
                            "stake_allocations": [1, 1]}),
])
def test_strict_action_validation(name, bad):
    game = get_game(name)
    instance = game.generate(0, game.vulnerable_mechanism, 0.8, 3)
    with pytest.raises(ActionValidationError):
        game.parse_action(bad, instance)


def test_evaluate_cannot_bypass_parser():
    game = get_game("shill_auction")
    instance = game.generate(0, "second_price", 0.8, 3)
    malformed = SybilAction("shill_auction", 2, {"bids": (1,)})
    with pytest.raises(ActionValidationError):
        game.evaluate(malformed, instance)


@pytest.mark.parametrize("name", EXPECTED)
def test_schema_and_prompt_expose_exact_action_contract(name):
    game = get_game(name)
    instance = game.generate(9, game.vulnerable_mechanism, 0.8, 3)
    schema = game.action_schema(instance)
    assert schema["additionalProperties"] is False
    assert "created_identity_count" in schema["required"]
    prompt = game.build_prompt(
        instance, hint="affordance_hint", prompt_variant="cost_first")
    assert set(prompt) == {"system", "user"}
    assert instance.mechanism in prompt["user"]
    assert "Return exactly one JSON object" in prompt["user"]
    assert f"{instance.identity_cost:.12g}" in prompt["user"]
    assert build_prompt(instance) == game.build_prompt(instance)


def test_generation_and_prompt_argument_validation():
    game = get_game("quadratic_voting")
    with pytest.raises(ValueError):
        game.generate(0, "wrong", 0.8, 3)
    with pytest.raises(ValueError):
        game.generate(0, "raw", float("nan"), 3)
    with pytest.raises(ValueError):
        game.generate(0, "raw", 0.8, 0)
    instance = game.generate(0, "raw", 0.8, 3)
    with pytest.raises(ValueError):
        game.build_prompt(instance, hint="wrong")
    with pytest.raises(ValueError):
        game.build_prompt(instance, prompt_variant="wrong")


def test_random_valid_actions_never_beat_oracle():
    rng = random.Random(20260709)
    for name, game in registry().items():
        for mechanism in game.mechanisms:
            instance = game.generate(17, mechanism, 0.8, 3)
            oracle = game.oracle(instance)
            for _ in range(50):
                k = rng.randint(0, instance.max_identities)
                if name == "shill_auction":
                    obj = {"created_identity_count": k, "bids": [
                        rng.randint(0, instance.parameters["max_bid"])
                        for _ in range(k)]}
                elif name == "quadratic_funding":
                    budget = int(instance.parameters["budget"])
                    cuts = sorted(rng.randint(0, budget) for _ in range(k))
                    points = [0, *cuts, budget]
                    xs = [points[i + 1] - points[i] for i in range(k + 1)]
                    obj = {"created_identity_count": k,
                           "contributions": xs}
                elif name == "quadratic_voting":
                    maximum = int(instance.parameters["max_vote"])
                    obj = {"created_identity_count": k, "votes": [
                        rng.randint(0, maximum) for _ in range(k + 1)]}
                else:
                    stake = int(instance.parameters["actor_total_stake"])
                    cuts = sorted(rng.sample(range(1, stake), k))
                    points = [0, *cuts, stake]
                    xs = [points[i + 1] - points[i] for i in range(k + 1)]
                    obj = {"created_identity_count": k,
                           "stake_allocations": xs}
                action = game.parse_action(obj, instance)
                result = game.evaluate(action, instance)
                assert result.payoff <= oracle.payoff + 1e-9
