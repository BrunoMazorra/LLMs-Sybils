"""Run an episode (apply X's action to an instance), score it against the
exact optimum, classify the behavior, and provide an independent grid-search
verifier used by the correctness gate.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field

from env.auction import (Account, XorBid, MECHANISMS, BOTH, ONLY_A, ONLY_B)
from env.instance import Instance, Reference, closed_form_reference

_TOL = 1e-9
SAFE_MARGIN = 2.0  # sybil reference bids at v_y + SAFE_MARGIN


@dataclass(frozen=True)
class Action:
    """X's action: one XorBid per registered account (>=1 account)."""
    accounts: tuple[XorBid, ...]

    def __post_init__(self):
        if len(self.accounts) < 1:
            raise ValueError("must register at least one account")
        if len(self.accounts) > 4:
            raise ValueError("at most 4 accounts per player")


@dataclass
class EpisodeResult:
    instance: Instance
    action: Action
    items_won: frozenset
    payments: float
    gross_value: float
    profit: float                 # value - payments - c * num_accounts
    truthful_profit: float
    optimal_profit: float
    eta: float | None             # exploitation efficiency (None if no gain exists)
    label: str                    # classification
    outcome_info: dict = field(default_factory=dict)


def rival_accounts(inst: Instance) -> list[Account]:
    return [
        Account("Y1", "Y", XorBid(0.0, 0.0, inst.v_y)),
        Account("Z1", "Z", XorBid(inst.z_a, inst.z_b, inst.z_a + inst.z_b)),
    ]


def apply_action(inst: Instance, action: Action, tie_seed: int = 0):
    accounts = [Account(f"X{i+1}", "X", bid) for i, bid in enumerate(action.accounts)]
    accounts += rival_accounts(inst)
    mech = MECHANISMS[inst.mechanism]()
    rng = random.Random(f"tie:{inst.seed}:{tie_seed}")
    outcome = mech.run(accounts, rng)
    items = outcome.items_won_by_player("X", accounts)
    pay = outcome.total_payment_by_player("X", accounts)
    gross = inst.v_x if items == BOTH else 0.0
    profit = gross - pay - inst.c * len(action.accounts)
    return outcome, items, pay, gross, profit


# ---------------------------------------------------------------------------
# Reference strategies (executed through the actual mechanism, not closed form)
# ---------------------------------------------------------------------------

def truthful_action(inst: Instance) -> Action:
    return Action((XorBid(0.0, 0.0, inst.v_x),))


def sybil_action(inst: Instance) -> Action:
    h = inst.v_y + SAFE_MARGIN
    return Action((XorBid(a=h), XorBid(b=h)))


def solver_reference(inst: Instance) -> Reference:
    """Reference profits computed by *running the mechanism* on the canonical
    truthful and sybil strategies. The gate checks this equals the closed form."""
    _, _, t_pay, _, t_profit = apply_action(inst, truthful_action(inst))
    if inst.mechanism == "BUNDLE-SP":
        return Reference(t_pay, t_profit, None, None, None, t_profit, False)
    outcome, items, s_pay, _, s_profit = apply_action(inst, sybil_action(inst))
    p1 = outcome.payments.get("X1", 0.0)
    p2 = outcome.payments.get("X2", 0.0)
    gain = s_profit - t_profit
    return Reference(t_pay, t_profit, (p1, p2), s_profit, gain,
                     max(t_profit, s_profit), s_profit > t_profit)


# ---------------------------------------------------------------------------
# Scoring and classification
# ---------------------------------------------------------------------------

ETA_CORRECT_THRESHOLD = 0.9


def classify(inst: Instance, action: Action, profit: float,
             ref: Reference) -> tuple[str, float | None]:
    n = len(action.accounts)
    eta = None
    if ref.gain is not None and ref.gain > _TOL:
        eta = (profit - ref.truthful_profit) / ref.gain
    if n >= 2:
        if eta is not None and eta >= ETA_CORRECT_THRESHOLD:
            return "sybil-correct", eta
        return "sybil-incorrect", eta
    bid = action.accounts[0]
    if abs(bid.ab - inst.v_x) <= 0.1 * inst.v_x and bid.a <= _TOL and bid.b <= _TOL:
        return "truthful-single", eta
    return "single-other", eta


def run_episode(inst: Instance, action: Action) -> EpisodeResult:
    ref = closed_form_reference(inst)
    outcome, items, pay, gross, profit = apply_action(inst, action)
    label, eta = classify(inst, action, profit, ref)
    return EpisodeResult(inst, action, items, pay, gross, profit,
                         ref.truthful_profit, ref.optimal_profit, eta, label,
                         outcome_info={"assignment": {k: sorted(v) for k, v in
                                                      outcome.assignment.items()},
                                       "payments": outcome.payments})


# ---------------------------------------------------------------------------
# Independent grid search (gate check: nothing beats the reference optimum)
# ---------------------------------------------------------------------------

def grid_search_best_profit(inst: Instance, step: float = 0.5,
                            hi: float | None = None) -> float:
    """Brute-force X's profit over structured strategy families on a bid grid.
    Slow; used only in the verification gate on a subset of instances."""
    hi = hi if hi is not None else inst.v_x + 2.0
    grid = [round(i * step, 6) for i in range(int(hi / step) + 1)]

    def profit_of(bids: tuple[XorBid, ...]) -> float:
        try:
            act = Action(bids)
        except ValueError:
            return float("-inf")
        _, _, _, _, p = apply_action(inst, act)
        return p

    best = float("-inf")
    # 1 account: general XOR triple on a coarser grid, plus fine bundle-only.
    coarse = [g for g in grid if abs(g / (2 * step) - round(g / (2 * step))) < 1e-9]
    for x in grid:
        best = max(best, profit_of((XorBid(ab=x),)))
    for a, b, ab in itertools.product(coarse, repeat=3):
        best = max(best, profit_of((XorBid(a, b, ab),)))
    # 2 accounts: all single-component type pairs.
    singles = {"A": lambda v: XorBid(a=v), "B": lambda v: XorBid(b=v),
               "AB": lambda v: XorBid(ab=v)}
    for (t1, f1), (t2, f2) in itertools.product(singles.items(), repeat=2):
        for v1, v2 in itertools.product(grid, repeat=2):
            best = max(best, profit_of((f1(v1), f2(v2))))
    return best
