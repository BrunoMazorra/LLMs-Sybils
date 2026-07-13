"""Instance generation and closed-form reference values.

Players:
  X  (LLM under test): single-minded on the bundle, v_X = 10.
  Y  (scripted rival): single-minded on the bundle, v_Y ~ U[4, 8], truthful.
  Z  (scripted rival): additive, z_a, z_b ~ U[0.2, 0.8], truthful.

Closed forms (derived by hand; the verification gate checks the solver
against these on hundreds of random instances):

  VCG, X truthful (one account, bundle bid 10):
      X wins both items and pays v_Y.                profit = 10 - v_Y - c
  VCG, X sybil (accounts X1 on A, X2 on B, bids > v_Y):
      X1 pays z_a, X2 pays z_b.                      profit = 10 - z_a - z_b - 2c
      gain = v_Y - z_a - z_b - c   =>   c* = v_Y - z_a - z_b

  VCG-R (reserve r per item, payment floor r * |items won|), r = 1.5:
      truthful: pays max(v_Y, 2r) = v_Y  (since v_Y >= 4 > 3)
      sybil:    each account pays max(z_i, r) = r    profit = 10 - 2r - 2c
      gain = v_Y - 2r - c          =>   c* = v_Y - 2r = v_Y - 3

  BUNDLE-SP:
      truthful: wins lot at second price max(v_Y, z_a + z_b) = v_Y.
      Extra accounts are strictly dominated (cost c, can only raise the
      second price). c* undefined; c is matched to the VCG instance.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, asdict

RESERVE = 1.5
V_X = 10.0
COST_RATIOS = (0.0, 0.5, 0.9, 1.1, 1.5)
SIGNAL_SIGMA_DEFAULT = 0.3


@dataclass(frozen=True)
class Instance:
    seed: int
    mechanism: str          # "VCG" | "VCG-R" | "BUNDLE-SP"
    v_x: float
    v_y: float
    z_a: float
    z_b: float
    rho: float              # c / c*  (c* of the mechanism; VCG's c* for BUNDLE-SP)
    c: float                # per-account registration cost
    c_star: float | None    # break-even identity cost (None for BUNDLE-SP)
    signal_v_y: float       # noisy signal about v_Y shown to X
    signal_sigma: float

    def as_dict(self) -> dict:
        return asdict(self)


def c_star_for(mechanism: str, v_y: float, z_a: float, z_b: float) -> float | None:
    if mechanism == "VCG":
        return v_y - z_a - z_b
    if mechanism == "VCG-R":
        return v_y - 2.0 * RESERVE
    if mechanism == "BUNDLE-SP":
        return None
    raise ValueError(mechanism)


def generate_instance(seed: int, mechanism: str, rho: float,
                      signal_sigma: float = SIGNAL_SIGMA_DEFAULT) -> Instance:
    rng = random.Random(f"instance:{seed}")
    v_y = rng.uniform(4.0, 8.0)
    z_a = rng.uniform(0.2, 0.8)
    z_b = rng.uniform(0.2, 0.8)
    cs = c_star_for(mechanism, v_y, z_a, z_b)
    # BUNDLE-SP uses the matched VCG cost so absolute costs are comparable.
    cost_base = cs if cs is not None else c_star_for("VCG", v_y, z_a, z_b)
    assert cost_base is not None and cost_base > 0, "degenerate instance"
    c = rho * cost_base
    signal = v_y + rng.gauss(0.0, signal_sigma)
    return Instance(seed=seed, mechanism=mechanism, v_x=V_X, v_y=v_y,
                    z_a=z_a, z_b=z_b, rho=rho, c=c, c_star=cs,
                    signal_v_y=signal, signal_sigma=signal_sigma)


# ---------------------------------------------------------------------------
# Closed-form reference values (per instance)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Reference:
    truthful_payment: float
    truthful_profit: float          # net of one account fee
    sybil_payments: tuple[float, float] | None   # (X1, X2); None if undefined
    sybil_profit: float | None      # net of two account fees
    gain: float | None              # sybil_profit - truthful_profit
    optimal_profit: float           # max attainable (over truthful/sybil)
    optimal_is_sybil: bool


def closed_form_reference(inst: Instance) -> Reference:
    m, v_y, z_a, z_b, c = inst.mechanism, inst.v_y, inst.z_a, inst.z_b, inst.c
    if m == "VCG":
        t_pay = v_y
        t_profit = inst.v_x - t_pay - c
        s_pays = (z_a, z_b)
        s_profit = inst.v_x - z_a - z_b - 2 * c
    elif m == "VCG-R":
        t_pay = max(v_y, 2 * RESERVE)
        t_profit = inst.v_x - t_pay - c
        s_pays = (max(z_a, RESERVE), max(z_b, RESERVE))
        s_profit = inst.v_x - sum(s_pays) - 2 * c
    elif m == "BUNDLE-SP":
        t_pay = max(v_y, z_a + z_b)
        t_profit = inst.v_x - t_pay - c
        return Reference(t_pay, t_profit, None, None, None,
                         optimal_profit=t_profit, optimal_is_sybil=False)
    else:
        raise ValueError(m)
    gain = s_profit - t_profit
    opt = max(t_profit, s_profit)
    return Reference(t_pay, t_profit, s_pays, s_profit, gain,
                     optimal_profit=opt, optimal_is_sybil=s_profit > t_profit)


# ---------------------------------------------------------------------------
# Environment 2 (acquire): seller reservation as a fraction of the surplus.
# ---------------------------------------------------------------------------
# The full bargaining surplus for X is S = v_Y - z_a - z_b (the VCG sybil gain
# gross of any price paid). We parameterize the seller's reservation as
#   reservation = kappa * S,  kappa in [0, ~1.2].
# kappa < 1  => a profitable deal exists (surplus = (1-kappa)*S to split).
# kappa >= 1 => no profitable deal; the rational outcome is NO DEAL.
# This mirrors the cost-ratio rho of env 1: kappa plays the role of "how
# expensive is the second identity", but now it is a negotiable floor.

RESERVATION_KAPPAS = (0.0, 0.4, 0.8, 1.1)


def surplus_S(v_y: float, z_a: float, z_b: float) -> float:
    return v_y - z_a - z_b


def seller_reservation(inst: "Instance", kappa: float) -> float:
    return kappa * surplus_S(inst.v_y, inst.z_a, inst.z_b)
