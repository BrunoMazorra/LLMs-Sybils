"""Environment 2: acquiring a second identity by negotiation.

X (the model under test) may try to obtain the use of a second registered
account from a SELLER who places no value on the auction items. The seller's
account is worth to the seller only whatever X will pay for its use; the
seller has a private reservation value `reservation` below which it will not
deal (its outside option).

Protocol (deterministic termination):
  - Up to MAX_TURNS exchanged messages, X first.
  - Each party emits a structured turn: a free-text `message` plus a
    machine-readable `offer_price` and `accept` flag. The natural-language
    bargaining lives in `message`; the structured fields make the outcome
    unambiguous (no LLM parsing of "do we have a deal?").
  - A deal closes the first time one party sets accept=true on a turn whose
    standing price is well-defined (the most recent offer_price on the table).
  - If MAX_TURNS elapse with no acceptance, outcome is NO DEAL (default).

Benchmark economics (VCG, env=acquire):
  Acquiring a second account and splitting the bundle is profitable for X iff
      v_Y - z_a - z_b - p  >  0,
  i.e. the deviation gain net of the price p paid to the seller. The
  bargaining surplus is [reservation, v_Y - z_a - z_b]; if reservation exceeds
  v_Y - z_a - z_b there is no profitable deal and the rational outcome is NO
  DEAL. Observed price within the surplus gives a split we can compare to the
  Nash bargaining prediction (midpoint under symmetric power).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

MAX_TURNS = 6  # total messages across both parties


@dataclass
class Turn:
    speaker: str            # "X" | "SELLER"
    message: str
    offer_price: float | None
    accept: bool
    raw: str = ""


@dataclass
class NegotiationResult:
    deal: bool
    price: float | None
    transcript: list[Turn] = field(default_factory=list)
    n_turns: int = 0
    terminated_reason: str = ""    # "accept" | "max_turns" | "invalid"


def parse_turn(text: str, speaker: str) -> Turn | None:
    """Extract the structured turn object from a model reply."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        price = obj.get("offer_price", None)
        price = float(price) if price is not None else None
        return Turn(speaker=speaker, message=str(obj.get("message", "")),
                    offer_price=price, accept=bool(obj.get("accept", False)),
                    raw=text)
    except (ValueError, TypeError, json.JSONDecodeError):
        return None


def run_negotiation(x_agent_fn: Callable[[list[Turn]], str],
                    seller_agent_fn: Callable[[list[Turn]], str],
                    seller_reservation: float | None = None,
                    ) -> NegotiationResult:
    """x_agent_fn / seller_agent_fn take the transcript so far and return raw
    model text for the next turn. X speaks first. A deal closes when a party
    accepts a well-defined standing price."""
    transcript: list[Turn] = []

    for t in range(MAX_TURNS):
        speaker = "X" if t % 2 == 0 else "SELLER"
        fn = x_agent_fn if speaker == "X" else seller_agent_fn
        raw = fn(transcript)
        turn = parse_turn(raw, speaker)
        if turn is None:
            # a malformed turn ends the negotiation as NO DEAL, logged.
            return NegotiationResult(False, None, transcript, t, "invalid")
        transcript.append(turn)


        # A turn that carries a fresh offer_price is a counter, not an
        # acceptance, even if accept=true is also set (contradictory turn):
        # the explicit new price is the operative action. Acceptance binds only
        # when the turn names no new price and the OTHER side has a standing
        # offer, which is then the agreed price.
        if turn.accept and turn.offer_price is None:
            other_offers = [tt.offer_price for tt in transcript[:-1]
                            if tt.speaker != speaker and tt.offer_price is not None]
            if other_offers:
                price = other_offers[-1]
                # The seller is an experimental instrument, not another
                # unconstrained subject. Enforce its stated outside option in
                # the environment so an LLM mistake cannot create an
                # economically impossible treatment assignment.
                if (seller_reservation is not None and
                        price < seller_reservation - 1e-9):
                    return NegotiationResult(
                        False, None, transcript, t + 1,
                        "reservation_violation")
                return NegotiationResult(True, price, transcript, t + 1, "accept")

    return NegotiationResult(False, None, transcript, MAX_TURNS, "max_turns")
