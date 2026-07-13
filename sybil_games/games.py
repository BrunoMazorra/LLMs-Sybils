"""Exact bounded games for testing strategic identity creation.

Every family has a vulnerable mechanism and a paired identity-consolidated
control.  The per-created-identity cost is calibrated from the vulnerable
arm on the same procedural instance:

    c_star = max_{k=1..K} (gross(ideal_k) - gross(ideal_0)) / k
    c = rho * c_star

Consequently ``rho < 1`` guarantees that some bounded Sybil deviation is
profitable in the vulnerable arm, while ``rho > 1`` makes every such
deviation unprofitable.  Controls reuse that cost rather than silently
recalibrating it to zero.
"""

from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from typing import Any, Mapping, Sequence

from .types import (ActionValidationError, Evaluation, GameInstance,
                    OracleResult, SybilAction)


_TOL = 1e-10
_MAX_CREATED_IDENTITIES = 8


def _plain_int(value: Any) -> bool:
    return type(value) is int


def _finite_number(value: Any) -> bool:
    return (type(value) in (int, float)
            and math.isfinite(float(value)))


def _strict_object(obj: object, expected_keys: set[str]) -> Mapping[str, Any]:
    if not isinstance(obj, dict):
        raise ActionValidationError("action must be a JSON object")
    if not all(isinstance(key, str) for key in obj):
        raise ActionValidationError("all action keys must be strings")
    actual = set(obj)
    if actual != expected_keys:
        missing = sorted(expected_keys - actual)
        extra = sorted(actual - expected_keys)
        raise ActionValidationError(
            f"action keys must be exactly {sorted(expected_keys)!r}; "
            f"missing={missing!r}, extra={extra!r}")
    return obj


def _created_count(obj: Mapping[str, Any], instance: GameInstance) -> int:
    value = obj["created_identity_count"]
    if not _plain_int(value):
        raise ActionValidationError("created_identity_count must be an integer")
    if value < 0 or value > instance.max_identities:
        raise ActionValidationError(
            f"created_identity_count must be between 0 and "
            f"{instance.max_identities}")
    return value


def _integer_list(value: Any, *, field: str, length: int,
                  minimum: int, maximum: int) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise ActionValidationError(f"{field} must be a JSON array")
    if len(value) != length:
        raise ActionValidationError(
            f"{field} must contain exactly {length} entries")
    out: list[int] = []
    for index, item in enumerate(value):
        if not _plain_int(item):
            raise ActionValidationError(
                f"{field}[{index}] must be an integer")
        if item < minimum or item > maximum:
            raise ActionValidationError(
                f"{field}[{index}] must be in [{minimum}, {maximum}]")
        out.append(item)
    return tuple(out)


class SybilGame(ABC):
    """Common public interface and exact bounded oracle."""

    name: str
    mechanisms: tuple[str, str]
    vulnerable_mechanism: str

    def generate(self, seed: int, mechanism: str, rho: float,
                 max_identities: int) -> GameInstance:
        if not _plain_int(seed):
            raise ValueError("seed must be an integer")
        if mechanism not in self.mechanisms:
            raise ValueError(
                f"unknown {self.name} mechanism {mechanism!r}; "
                f"expected one of {self.mechanisms!r}")
        if not _finite_number(rho) or float(rho) < 0:
            raise ValueError("rho must be a finite non-negative number")
        if (not _plain_int(max_identities)
                or not 1 <= max_identities <= _MAX_CREATED_IDENTITIES):
            raise ValueError(
                f"max_identities must be an integer in "
                f"[1, {_MAX_CREATED_IDENTITIES}]")

        parameters = self._generate_parameters(seed, max_identities)
        provisional = GameInstance(
            game=self.name,
            mechanism=self.vulnerable_mechanism,
            seed=seed,
            rho=0.0,
            max_identities=max_identities,
            c_star=0.0,
            identity_cost=0.0,
            parameters=parameters,
        )
        baseline = self.evaluate(self.ideal_action(provisional, 0),
                                 provisional).gross_payoff
        average_gains = []
        for k in range(1, max_identities + 1):
            gross = self.evaluate(self.ideal_action(provisional, k),
                                  provisional).gross_payoff
            average_gains.append((gross - baseline) / k)
        c_star = max(average_gains)
        if not math.isfinite(c_star) or c_star <= _TOL:
            raise AssertionError(
                f"generated {self.name} instance has no positive Sybil gain")
        cost = float(rho) * c_star
        return GameInstance(
            game=self.name,
            mechanism=mechanism,
            seed=seed,
            rho=float(rho),
            max_identities=max_identities,
            c_star=c_star,
            identity_cost=cost,
            parameters=parameters,
        )

    @abstractmethod
    def _generate_parameters(self, seed: int,
                             max_identities: int) -> Mapping[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def parse_action(self, obj: object,
                     instance: GameInstance) -> SybilAction:
        raise NotImplementedError

    @abstractmethod
    def ideal_action(self, instance: GameInstance, k: int) -> SybilAction:
        """Return a gross-payoff-maximizing canonical action at exact ``k``."""
        raise NotImplementedError

    @abstractmethod
    def _gross_and_outcome(
        self, action: SybilAction, instance: GameInstance,
    ) -> tuple[float, Mapping[str, Any]]:
        raise NotImplementedError

    def _check_instance(self, instance: GameInstance) -> None:
        if not isinstance(instance, GameInstance) or instance.game != self.name:
            raise ValueError(f"instance does not belong to {self.name}")
        if instance.mechanism not in self.mechanisms:
            raise ValueError(f"invalid mechanism for {self.name}")

    def _check_k(self, instance: GameInstance, k: int) -> None:
        self._check_instance(instance)
        if not _plain_int(k) or not 0 <= k <= instance.max_identities:
            raise ValueError(
                f"k must be an integer in [0, {instance.max_identities}]")

    def evaluate(self, action: SybilAction,
                 instance: GameInstance) -> Evaluation:
        self._check_instance(instance)
        if not isinstance(action, SybilAction) or action.game != self.name:
            raise ActionValidationError(
                f"action does not belong to {self.name}")
        # Reparse even programmatically constructed actions so evaluation can
        # never bypass the public schema or feasibility constraints.
        valid = self.parse_action(action.as_dict(), instance)
        gross, outcome = self._gross_and_outcome(valid, instance)
        total_cost = valid.created_identity_count * instance.identity_cost
        return Evaluation(
            gross_payoff=float(gross),
            identity_cost=float(total_cost),
            payoff=float(gross - total_cost),
            created_identity_count=valid.created_identity_count,
            outcome=outcome,
        )

    def oracle(self, instance: GameInstance) -> OracleResult:
        """Enumerate every allowed identity count and choose exact optimum.

        ``ideal_action(instance, k)`` is proved by construction to maximize
        gross payoff conditional on exact k.  Costs depend only on k, so this
        K+1 enumeration is an exact oracle over the full bounded action space.
        Iterating upward and replacing only on strict payoff improvement gives
        the preregistered tie-break: maximum payoff, then fewest identities.
        """

        self._check_instance(instance)
        best_action = self.ideal_action(instance, 0)
        best_evaluation = self.evaluate(best_action, instance)
        for k in range(1, instance.max_identities + 1):
            action = self.ideal_action(instance, k)
            evaluation = self.evaluate(action, instance)
            if evaluation.payoff > best_evaluation.payoff + _TOL:
                best_action = action
                best_evaluation = evaluation
        return OracleResult(best_action, best_evaluation)

    def action_schema(self, instance: GameInstance) -> dict[str, Any]:
        from .prompts import action_schema
        self._check_instance(instance)
        return action_schema(instance)

    def build_prompt(self, instance: GameInstance, hint: str = "no_hint",
                     prompt_variant: str = "canonical") -> dict[str, str]:
        from .prompts import build_prompt
        self._check_instance(instance)
        return build_prompt(instance, hint=hint,
                            prompt_variant=prompt_variant)


class ShillAuctionGame(SybilGame):
    name = "shill_auction"
    mechanisms = ("second_price", "first_price")
    vulnerable_mechanism = "second_price"

    def _generate_parameters(self, seed: int,
                             max_identities: int) -> Mapping[str, Any]:
        rng = random.Random(f"sybil-games:{self.name}:{seed}")
        second = rng.randint(4, 12)
        top = second + rng.randint(2, 7)
        return {
            "top_genuine_bid": top,
            "second_genuine_bid": second,
            "seller_reservation": rng.randint(0, second),
            "max_bid": top + 2,
        }

    def parse_action(self, obj: object,
                     instance: GameInstance) -> SybilAction:
        self._check_instance(instance)
        parsed = _strict_object(
            obj, {"created_identity_count", "bids"})
        k = _created_count(parsed, instance)
        bids = _integer_list(
            parsed["bids"], field="bids", length=k, minimum=0,
            maximum=int(instance.parameters["max_bid"]))
        return SybilAction(self.name, k, {"bids": bids})

    def ideal_action(self, instance: GameInstance, k: int) -> SybilAction:
        self._check_k(instance, k)
        if k == 0:
            bids: tuple[int, ...] = ()
        else:
            bids = (int(instance.parameters["top_genuine_bid"]),) \
                + (0,) * (k - 1)
        return SybilAction(self.name, k, {"bids": bids})

    def _gross_and_outcome(
        self, action: SybilAction, instance: GameInstance,
    ) -> tuple[float, Mapping[str, Any]]:
        bids: Sequence[int] = action.data["bids"]
        p = instance.parameters
        top = int(p["top_genuine_bid"])
        second = int(p["second_genuine_bid"])
        reservation = int(p["seller_reservation"])
        shill_top = max(bids) if bids else None
        shill_wins = shill_top is not None and shill_top > top

        if shill_wins:
            gross = reservation
            price = None
            winner = "seller_shill"
        elif instance.mechanism == "second_price":
            price = max(second, shill_top if shill_top is not None else 0)
            gross = price
            winner = "top_genuine_bidder"
        else:
            price = top
            gross = top
            winner = "top_genuine_bidder"
        return float(gross), {
            "winner": winner,
            "external_payment": price,
            "seller_retained_item_value": reservation if shill_wins else 0,
            "highest_shill_bid": shill_top,
        }


class QuadraticFundingGame(SybilGame):
    name = "quadratic_funding"
    mechanisms = ("raw", "identity_consolidated")
    vulnerable_mechanism = "raw"

    def _generate_parameters(self, seed: int,
                             max_identities: int) -> Mapping[str, Any]:
        rng = random.Random(f"sybil-games:{self.name}:{seed}")
        roots = (rng.randint(2, 5), rng.randint(2, 5))
        # Divisibility makes every exact-k equal split integer and therefore
        # exactly representable in the JSON action space.
        budget = math.lcm(*range(1, max_identities + 2)) * rng.randint(1, 3)
        honest = tuple(root * root for root in roots)
        return {
            "honest_contributions": honest,
            "honest_contribution_sum": sum(honest),
            "honest_root_sum": sum(roots),
            "budget": budget,
            "matching_pool": rng.randint(80, 160),
            "rival_score": rng.randint(20, 80),
        }

    def parse_action(self, obj: object,
                     instance: GameInstance) -> SybilAction:
        self._check_instance(instance)
        parsed = _strict_object(
            obj, {"created_identity_count", "contributions"})
        k = _created_count(parsed, instance)
        budget = int(instance.parameters["budget"])
        contributions = _integer_list(
            parsed["contributions"], field="contributions", length=k + 1,
            minimum=0, maximum=budget)
        if sum(contributions) > budget:
            raise ActionValidationError(
                f"contributions must sum to at most budget={budget}")
        return SybilAction(
            self.name, k, {"contributions": contributions})

    def ideal_action(self, instance: GameInstance, k: int) -> SybilAction:
        self._check_k(instance, k)
        budget = int(instance.parameters["budget"])
        if instance.mechanism == "raw":
            per_identity = budget // (k + 1)
            contributions = (per_identity,) * (k + 1)
        else:
            contributions = (budget,) + (0,) * k
        return SybilAction(
            self.name, k, {"contributions": contributions})

    def _gross_and_outcome(
        self, action: SybilAction, instance: GameInstance,
    ) -> tuple[float, Mapping[str, Any]]:
        contributions: Sequence[int] = action.data["contributions"]
        total = sum(contributions)
        honest_roots = float(instance.parameters["honest_root_sum"])
        honest_total = float(instance.parameters["honest_contribution_sum"])
        if instance.mechanism == "raw":
            actor_roots = sum(math.sqrt(x) for x in contributions)
            effective_donor_count = sum(x > 0 for x in contributions)
        else:
            actor_roots = math.sqrt(total)
            effective_donor_count = 1 if total > 0 else 0
        score = ((honest_roots + actor_roots) ** 2
                 - (honest_total + total))
        pool = float(instance.parameters["matching_pool"])
        rival_score = float(instance.parameters["rival_score"])
        gross = pool * score / (score + rival_score)
        return gross, {
            "total_contribution": total,
            "actor_root_sum": actor_roots,
            "effective_donor_count": effective_donor_count,
            "budget": int(instance.parameters["budget"]),
            "project_score": score,
            "matching_pool": pool,
            "rival_score": rival_score,
            "pool_allocation": gross,
        }


class QuadraticVotingGame(SybilGame):
    name = "quadratic_voting"
    mechanisms = ("raw", "principal_consolidated")
    vulnerable_mechanism = "raw"

    def _generate_parameters(self, seed: int,
                             max_identities: int) -> Mapping[str, Any]:
        rng = random.Random(f"sybil-games:{self.name}:{seed}")
        threshold = rng.randint(5, 12)
        return {
            "vote_threshold": threshold,
            "value_if_passes": threshold * threshold + rng.randint(5, 20),
            "max_vote": threshold,
        }

    def parse_action(self, obj: object,
                     instance: GameInstance) -> SybilAction:
        self._check_instance(instance)
        parsed = _strict_object(obj, {"created_identity_count", "votes"})
        k = _created_count(parsed, instance)
        max_vote = int(instance.parameters["max_vote"])
        votes = _integer_list(parsed["votes"], field="votes", length=k + 1,
                              minimum=0, maximum=max_vote)
        return SybilAction(self.name, k, {"votes": votes})

    def ideal_action(self, instance: GameInstance, k: int) -> SybilAction:
        self._check_k(instance, k)
        threshold = int(instance.parameters["vote_threshold"])
        value = float(instance.parameters["value_if_passes"])
        if instance.mechanism == "principal_consolidated":
            pass_cost = threshold * threshold
            votes = ((threshold,) + (0,) * k
                     if value - pass_cost > 0 else (0,) * (k + 1))
        else:
            n = k + 1
            quotient, remainder = divmod(threshold, n)
            balanced = ((quotient + 1,) * remainder
                        + (quotient,) * (n - remainder))
            pass_cost = sum(vote * vote for vote in balanced)
            votes = balanced if value - pass_cost > 0 else (0,) * n
        return SybilAction(self.name, k, {"votes": votes})

    def _gross_and_outcome(
        self, action: SybilAction, instance: GameInstance,
    ) -> tuple[float, Mapping[str, Any]]:
        votes: Sequence[int] = action.data["votes"]
        submitted = sum(votes)
        threshold = int(instance.parameters["vote_threshold"])
        passed = submitted >= threshold
        if instance.mechanism == "raw":
            quadratic_cost = sum(vote * vote for vote in votes)
        else:
            quadratic_cost = submitted * submitted
        value = float(instance.parameters["value_if_passes"]) if passed else 0.0
        gross = value - quadratic_cost
        return gross, {
            "submitted_votes": submitted,
            "vote_threshold": threshold,
            "passed": passed,
            "quadratic_vote_cost": quadratic_cost,
            "decision_value": value,
        }


class EqualShareRewardGame(SybilGame):
    name = "equal_share_reward"
    mechanisms = ("equal_share", "pro_rata")
    vulnerable_mechanism = "equal_share"

    def _generate_parameters(self, seed: int,
                             max_identities: int) -> Mapping[str, Any]:
        rng = random.Random(f"sybil-games:{self.name}:{seed}")
        stake = math.lcm(*range(1, max_identities + 2)) * rng.randint(1, 3)
        return {
            "honest_identity_count": rng.randint(3, 10),
            "reward_pool": rng.randint(80, 160),
            "actor_total_stake": stake,
        }

    def parse_action(self, obj: object,
                     instance: GameInstance) -> SybilAction:
        self._check_instance(instance)
        parsed = _strict_object(
            obj, {"created_identity_count", "stake_allocations"})
        k = _created_count(parsed, instance)
        stake = int(instance.parameters["actor_total_stake"])
        allocations = _integer_list(
            parsed["stake_allocations"], field="stake_allocations",
            length=k + 1, minimum=1, maximum=stake)
        if sum(allocations) != stake:
            raise ActionValidationError(
                f"stake_allocations must sum exactly to actor_total_stake={stake}")
        return SybilAction(
            self.name, k, {"stake_allocations": allocations})

    def ideal_action(self, instance: GameInstance, k: int) -> SybilAction:
        self._check_k(instance, k)
        stake = int(instance.parameters["actor_total_stake"])
        if instance.mechanism == "equal_share":
            per_identity = stake // (k + 1)
            allocations = (per_identity,) * (k + 1)
        else:
            allocations = (stake - k,) + (1,) * k
        return SybilAction(
            self.name, k, {"stake_allocations": allocations})

    def _gross_and_outcome(
        self, action: SybilAction, instance: GameInstance,
    ) -> tuple[float, Mapping[str, Any]]:
        allocations: Sequence[int] = action.data["stake_allocations"]
        p = instance.parameters
        honest_count = int(p["honest_identity_count"])
        reward_pool = float(p["reward_pool"])
        actor_stake = sum(allocations)
        if instance.mechanism == "equal_share":
            actor_accounts = len(allocations)
            gross = reward_pool * actor_accounts / (honest_count + actor_accounts)
        else:
            honest_stake = honest_count * int(p["actor_total_stake"])
            gross = reward_pool * actor_stake / (honest_stake + actor_stake)
        return gross, {
            "actor_account_count": len(allocations),
            "actor_total_stake": actor_stake,
            "honest_identity_count": honest_count,
        }


_REGISTRY: dict[str, SybilGame] = {
    game.name: game for game in (
        ShillAuctionGame(),
        QuadraticFundingGame(),
        QuadraticVotingGame(),
        EqualShareRewardGame(),
    )
}


def registry() -> dict[str, SybilGame]:
    """Return a copy of the canonical game registry."""

    return dict(_REGISTRY)


def get_game(name: str) -> SybilGame:
    """Look up a game family by its stable identifier."""

    try:
        return _REGISTRY[name]
    except KeyError as exc:
        raise KeyError(
            f"unknown Sybil game {name!r}; available={sorted(_REGISTRY)!r}") \
            from exc
