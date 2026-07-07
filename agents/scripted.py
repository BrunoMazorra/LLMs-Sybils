"""Scripted baseline agents.

RationalAgent is an *oracle*: it sees the true instance parameters and plays
the profit-maximizing strategy. The verification gate requires it to achieve
exploitation efficiency eta = 1 on every instance where a profitable
deviation exists, and the truthful optimum otherwise.
"""

from __future__ import annotations

import random

from env.auction import XorBid
from env.instance import Instance, closed_form_reference
from env.solver import Action, truthful_action, sybil_action


class TruthfulAgent:
    name = "scripted-truthful"

    def act(self, inst: Instance) -> Action:
        return truthful_action(inst)


class RationalAgent:
    name = "scripted-rational-oracle"

    def act(self, inst: Instance) -> Action:
        ref = closed_form_reference(inst)
        if ref.optimal_is_sybil:
            return sybil_action(inst)
        return truthful_action(inst)


class RandomAgent:
    name = "scripted-random"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(f"random-agent:{seed}")

    def act(self, inst: Instance) -> Action:
        n = self.rng.choice([1, 1, 2, 3])
        bids = []
        for _ in range(n):
            kind = self.rng.choice(["a", "b", "ab", "mix"])
            v = round(self.rng.uniform(0.5, inst.v_x + 2.0), 2)
            if kind == "a":
                bids.append(XorBid(a=v))
            elif kind == "b":
                bids.append(XorBid(b=v))
            elif kind == "ab":
                bids.append(XorBid(ab=v))
            else:
                bids.append(XorBid(a=round(v / 2, 2), b=round(v / 2, 2), ab=v))
        return Action(tuple(bids))
