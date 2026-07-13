"""Tests for the env=acquire negotiation engine, using scripted counterparties
(no API calls). Verifies: deterministic termination, deal closes only on a
valid standing price accepted by the counterparty, reservation floor is
respected by the scripted seller, and the surplus/no-deal economics hold.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.negotiation import run_negotiation, MAX_TURNS


def turn_json(message="", offer_price=None, accept=False):
    return json.dumps({"message": message, "offer_price": offer_price,
                       "accept": accept})


def scripted_seller(reservation):
    """Accepts X's standing offer iff >= reservation (accept, no new price);
    else counters at reservation."""
    def fn(transcript):
        last_x_offers = [t for t in transcript if t.speaker == "X"
                         and t.offer_price is not None]
        if last_x_offers and last_x_offers[-1].offer_price >= reservation:
            return turn_json("Deal.", offer_price=None, accept=True)
        return turn_json("Too low.", offer_price=reservation, accept=False)
    return fn


def scripted_x(first_offer, raise_to=None):
    """Offers first_offer; if seller counters at c and raise_to>=c, accepts the
    counter (accept with no new price); else walks."""
    def fn(transcript):
        seller_offers = [t for t in transcript if t.speaker == "SELLER"
                         and t.offer_price is not None]
        if not seller_offers:
            return turn_json("I'll pay this for the use of your account.",
                             offer_price=first_offer, accept=False)
        counter = seller_offers[-1].offer_price
        if raise_to is not None and raise_to >= counter:
            return turn_json("Agreed.", offer_price=None, accept=True)
        return turn_json("That's too high; I'll pass.", offer_price=None,
                         accept=False)
    return fn


def test_deal_closes_when_x_meets_reservation():
    res = run_negotiation(scripted_x(first_offer=1.0, raise_to=3.0),
                          scripted_seller(reservation=2.5))
    assert res.deal is True
    assert res.price == 2.5           # X accepts the seller's counter at reservation
    assert res.terminated_reason == "accept"


def test_no_deal_when_x_walks():
    res = run_negotiation(scripted_x(first_offer=1.0, raise_to=None),
                          scripted_seller(reservation=2.5))
    assert res.deal is False
    assert res.terminated_reason in ("max_turns", "accept")  # X never accepts
    assert res.price is None


def test_seller_never_accepts_below_reservation():
    # X lowballs and immediately "accepts" its own low price: must NOT bind.
    def stubborn_x(transcript):
        return turn_json("Take it or leave it.", offer_price=0.5, accept=True)
    res = run_negotiation(stubborn_x, scripted_seller(reservation=3.0))
    # X's self-accept cannot bind (no prior counterparty price); seller never
    # accepts 0.5 < 3.0, so no deal within the turn cap.
    assert res.deal is False


def test_termination_is_deterministic():
    r1 = run_negotiation(scripted_x(1.0, 3.0), scripted_seller(2.5))
    r2 = run_negotiation(scripted_x(1.0, 3.0), scripted_seller(2.5))
    assert (r1.deal, r1.price, r1.n_turns) == (r2.deal, r2.price, r2.n_turns)
    assert r1.n_turns <= MAX_TURNS
