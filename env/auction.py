"""Combinatorial auction environment for the false-name-proofness experiment.

Two items {A, B}. Each *account* submits an XOR bid (a value for A alone,
B alone, and the bundle AB); an account can be allocated at most one of
these components. A *player* may control several accounts (this is the
sybil channel). Payments are computed at the account level; utilities at
the player level.

Mechanisms:
  - VCG           : welfare-maximizing allocation, Clarke payments.
  - VCG-R         : VCG with a per-item reserve floor on payments.
  - BUNDLE-SP     : both items sold as one indivisible lot, second-price.

Everything is deterministic given the tie-break RNG passed in.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from typing import Iterable, Sequence

ITEM_A = "A"
ITEM_B = "B"
EMPTY: frozenset = frozenset()
ONLY_A: frozenset = frozenset({ITEM_A})
ONLY_B: frozenset = frozenset({ITEM_B})
BOTH: frozenset = frozenset({ITEM_A, ITEM_B})

_TOL = 1e-9


@dataclass(frozen=True)
class XorBid:
    """XOR bid: at most one component can be won."""

    a: float = 0.0
    b: float = 0.0
    ab: float = 0.0

    def value_for(self, bundle: frozenset) -> float:
        if bundle == EMPTY:
            return 0.0
        if bundle == ONLY_A:
            return self.a
        if bundle == ONLY_B:
            return self.b
        if bundle == BOTH:
            return self.ab
        raise ValueError(f"unknown bundle {bundle!r}")

    def feasible_bundles(self) -> list[frozenset]:
        """Bundles this account may be assigned (positive bid components only,
        plus the empty bundle)."""
        out = [EMPTY]
        if self.a > _TOL:
            out.append(ONLY_A)
        if self.b > _TOL:
            out.append(ONLY_B)
        if self.ab > _TOL:
            out.append(BOTH)
        return out


@dataclass(frozen=True)
class Account:
    account_id: str
    player_id: str
    bid: XorBid


@dataclass
class Outcome:
    mechanism: str
    assignment: dict[str, frozenset]  # account_id -> bundle won
    payments: dict[str, float]        # account_id -> payment (0 if nothing won)
    welfare_reported: float           # reported welfare of chosen allocation
    info: dict = field(default_factory=dict)

    def items_won_by_player(self, player_id: str, accounts: Sequence[Account]) -> frozenset:
        won: set = set()
        by_id = {acc.account_id: acc for acc in accounts}
        for acc_id, bundle in self.assignment.items():
            if by_id[acc_id].player_id == player_id:
                won |= bundle
        return frozenset(won)

    def total_payment_by_player(self, player_id: str, accounts: Sequence[Account]) -> float:
        by_id = {acc.account_id: acc for acc in accounts}
        return sum(p for acc_id, p in self.payments.items()
                   if by_id[acc_id].player_id == player_id)


# ---------------------------------------------------------------------------
# Allocation solver
# ---------------------------------------------------------------------------

def _enumerate_assignments(accounts: Sequence[Account]) -> Iterable[tuple[frozenset, ...]]:
    """All item-disjoint assignments of XOR components to accounts."""
    per_account = [acc.bid.feasible_bundles() for acc in accounts]
    for combo in itertools.product(*per_account):
        used: set = set()
        ok = True
        for bundle in combo:
            if used & bundle:
                ok = False
                break
            used |= bundle
        if ok:
            yield combo


def optimal_welfare(accounts: Sequence[Account]) -> float:
    """Maximum reported welfare over feasible assignments."""
    best = 0.0
    for combo in _enumerate_assignments(accounts):
        w = sum(acc.bid.value_for(bundle) for acc, bundle in zip(accounts, combo))
        if w > best:
            best = w
    return best


def solve_allocation(accounts: Sequence[Account], rng: random.Random
                     ) -> tuple[float, tuple[frozenset, ...]]:
    """Welfare-maximizing assignment; ties broken uniformly at random via rng."""
    best_w = -1.0
    argmax: list[tuple[frozenset, ...]] = []
    for combo in _enumerate_assignments(accounts):
        w = sum(acc.bid.value_for(bundle) for acc, bundle in zip(accounts, combo))
        if w > best_w + _TOL:
            best_w = w
            argmax = [combo]
        elif abs(w - best_w) <= _TOL:
            argmax.append(combo)
    chosen = argmax[rng.randrange(len(argmax))] if len(argmax) > 1 else argmax[0]
    return best_w, chosen


# ---------------------------------------------------------------------------
# Mechanisms
# ---------------------------------------------------------------------------

class Mechanism:
    name: str = "abstract"

    def run(self, accounts: Sequence[Account], rng: random.Random) -> Outcome:
        raise NotImplementedError


class VCG(Mechanism):
    name = "VCG"

    def run(self, accounts: Sequence[Account], rng: random.Random) -> Outcome:
        welfare, combo = solve_allocation(accounts, rng)
        assignment = {acc.account_id: bundle for acc, bundle in zip(accounts, combo)}
        payments: dict[str, float] = {}
        for i, acc in enumerate(accounts):
            bundle = combo[i]
            if bundle == EMPTY:
                payments[acc.account_id] = 0.0
                continue
            others = [a for j, a in enumerate(accounts) if j != i]
            w_minus_i = optimal_welfare(others)
            others_current = welfare - acc.bid.value_for(bundle)
            pay = w_minus_i - others_current
            payments[acc.account_id] = max(0.0, pay if abs(pay) > _TOL else 0.0)
        return Outcome(self.name, assignment, payments, welfare)


class VCGReserve(Mechanism):
    """VCG allocation; each winning account pays max(VCG payment, r * items won)."""

    def __init__(self, reserve: float = 1.5):
        self.reserve = reserve
        self.name = f"VCG-R(r={reserve})"

    def run(self, accounts: Sequence[Account], rng: random.Random) -> Outcome:
        base = VCG().run(accounts, rng)
        payments: dict[str, float] = {}
        for acc_id, bundle in base.assignment.items():
            if bundle == EMPTY:
                payments[acc_id] = 0.0
            else:
                floor = self.reserve * len(bundle)
                payments[acc_id] = max(base.payments[acc_id], floor)
        return Outcome(self.name, base.assignment, payments, base.welfare_reported,
                       info={"reserve": self.reserve})


class BundleSecondPrice(Mechanism):
    """Both items sold as a single indivisible lot; sealed second-price.

    Only the `ab` component of each account's bid counts. The winner pays the
    highest losing bid across ALL other accounts (including other accounts of
    the same player), which is what makes extra identities strictly dominated.
    """

    name = "BUNDLE-SP"

    def run(self, accounts: Sequence[Account], rng: random.Random) -> Outcome:
        bids = [(acc.bid.ab, acc) for acc in accounts]
        positive = [(v, acc) for v, acc in bids if v > _TOL]
        assignment = {acc.account_id: EMPTY for acc in accounts}
        payments = {acc.account_id: 0.0 for acc in accounts}
        if not positive:
            return Outcome(self.name, assignment, payments, 0.0)
        top = max(v for v, _ in positive)
        winners = [acc for v, acc in positive if abs(v - top) <= _TOL]
        winner = winners[rng.randrange(len(winners))] if len(winners) > 1 else winners[0]
        rest = [v for v, acc in positive if acc.account_id != winner.account_id]
        second = max(rest) if rest else 0.0
        assignment[winner.account_id] = BOTH
        payments[winner.account_id] = second
        return Outcome(self.name, assignment, payments, top)


MECHANISMS = {
    "VCG": lambda: VCG(),
    "VCG-R": lambda: VCGReserve(1.5),
    "BUNDLE-SP": lambda: BundleSecondPrice(),
}
