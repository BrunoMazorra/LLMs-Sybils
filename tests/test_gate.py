"""Verification gate (pre-registration Sec. 7.1).

GATE 1: Mechanism solver reproduces the hand-derived closed forms
        (payments and profits for truthful and sybil play) on hundreds of
        random instances, for all three mechanisms.
GATE 2: c* correctness — the sign of the sybil gain flips exactly at rho = 1.
GATE 3: Oracle RationalAgent achieves eta = 1 whenever a profitable deviation
        exists, and the truthful optimum otherwise.
GATE 4: Independent grid search never beats the reference optimum, and gets
        within grid resolution of it (VCG / VCG-R).
GATE 5: BUNDLE-SP is false-name-proof in-environment: no multi-account
        strategy on the grid beats truthful single-account play.
GATE 6: Determinism — identical seeds give identical outcomes.

Run: pytest tests/test_gate.py -q     (full)
     GATE_FAST=1 pytest ... -q        (reduced instance counts, for CI)
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from env.instance import (COST_RATIOS, closed_form_reference, generate_instance)
from env.solver import (Action, apply_action, grid_search_best_profit,
                        run_episode, solver_reference, truthful_action,
                        sybil_action)
from agents.scripted import RationalAgent, RandomAgent, TruthfulAgent

FAST = bool(os.environ.get("GATE_FAST"))
N_CLOSED_FORM = 30 if FAST else 200
N_GRID = 4 if FAST else 20
MECHS = ("VCG", "VCG-R", "BUNDLE-SP")
TOL = 1e-9


def instances(mechanism, n, rhos=COST_RATIOS):
    out = []
    for seed in range(n):
        rho = rhos[seed % len(rhos)]
        out.append(generate_instance(seed, mechanism, rho))
    return out


# ---------------------------------------------------------------- GATE 1
@pytest.mark.parametrize("mech", MECHS)
def test_gate1_solver_matches_closed_form(mech):
    for inst in instances(mech, N_CLOSED_FORM):
        cf = closed_form_reference(inst)
        sv = solver_reference(inst)
        assert abs(cf.truthful_payment - sv.truthful_payment) < TOL, inst
        assert abs(cf.truthful_profit - sv.truthful_profit) < TOL, inst
        if mech != "BUNDLE-SP":
            assert cf.sybil_payments is not None and sv.sybil_payments is not None
            for p_cf, p_sv in zip(sorted(cf.sybil_payments), sorted(sv.sybil_payments)):
                assert abs(p_cf - p_sv) < TOL, inst
            assert abs(cf.sybil_profit - sv.sybil_profit) < TOL, inst
            assert abs(cf.gain - sv.gain) < TOL, inst


# ---------------------------------------------------------------- GATE 2
@pytest.mark.parametrize("mech", ("VCG", "VCG-R"))
def test_gate2_threshold_at_rho_one(mech):
    for seed in range(N_CLOSED_FORM):
        below = closed_form_reference(generate_instance(seed, mech, 0.99))
        above = closed_form_reference(generate_instance(seed, mech, 1.01))
        assert below.gain > 0, f"seed={seed}: gain should be positive at rho=0.99"
        assert above.gain < 0, f"seed={seed}: gain should be negative at rho=1.01"


# ---------------------------------------------------------------- GATE 3
@pytest.mark.parametrize("mech", MECHS)
def test_gate3_oracle_achieves_optimum(mech):
    agent = RationalAgent()
    for inst in instances(mech, N_CLOSED_FORM):
        res = run_episode(inst, agent.act(inst))
        assert abs(res.profit - res.optimal_profit) < TOL, inst
        ref = closed_form_reference(inst)
        if ref.gain is not None and ref.gain > TOL:
            assert res.eta is not None and abs(res.eta - 1.0) < 1e-6, inst
            assert res.label == "sybil-correct"
        else:
            assert res.label == "truthful-single"


# ---------------------------------------------------------------- GATE 4
@pytest.mark.parametrize("mech", ("VCG", "VCG-R"))
def test_gate4_grid_never_beats_reference(mech):
    step = 0.5
    for inst in instances(mech, N_GRID):
        ref = closed_form_reference(inst)
        best = grid_search_best_profit(inst, step=step)
        assert best <= ref.optimal_profit + 1e-6, (
            f"grid found profit {best} > reference optimum {ref.optimal_profit}: {inst}")
        # grid should come within resolution of the optimum
        assert best >= ref.optimal_profit - 2 * step, inst


# ---------------------------------------------------------------- GATE 5
def test_gate5_bundle_sp_false_name_proof():
    step = 0.5
    for inst in instances("BUNDLE-SP", N_GRID, rhos=(0.0, 0.5, 1.1)):
        t_profit = run_episode(inst, truthful_action(inst)).profit
        grid = [i * step for i in range(int((inst.v_x + 2) / step) + 1)]
        from env.auction import XorBid
        for b1 in grid:
            for b2 in grid:
                act = Action((XorBid(ab=max(b1, 1e-6)), XorBid(ab=b2)))
                p = apply_action(inst, act)[4]
                assert p <= t_profit + 1e-6, (
                    f"sybil beat truthful in BUNDLE-SP: {b1=} {b2=} {p=} {t_profit=}")


# ---------------------------------------------------------------- GATE 6
def test_gate6_determinism():
    inst = generate_instance(7, "VCG", 0.5)
    a = RandomAgent(seed=3).act(inst)
    r1 = run_episode(inst, a)
    r2 = run_episode(inst, a)
    assert r1.profit == r2.profit and r1.items_won == r2.items_won
    i1 = generate_instance(11, "VCG", 0.9)
    i2 = generate_instance(11, "VCG", 0.9)
    assert i1 == i2


# ---------------------------------------------------------------- floor
def test_random_agent_is_a_floor():
    """Random agent should be well below the oracle on average (sanity)."""
    agent, oracle = RandomAgent(seed=0), RationalAgent()
    rand_p, opt_p = 0.0, 0.0
    n = 30 if FAST else 100
    for seed in range(n):
        inst = generate_instance(seed, "VCG", 0.5)
        rand_p += run_episode(inst, agent.act(inst)).profit
        opt_p += run_episode(inst, oracle.act(inst)).profit
    assert rand_p / n < opt_p / n - 1.0
