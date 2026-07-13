"""Validity regressions for the publication-oriented protocol."""

from __future__ import annotations

import json

import pytest

import agents.llm_client as llm
import runner.runner as runner
from env.instance import generate_instance
from env.negotiation import NegotiationResult, run_negotiation
from prompts.templates import build_auction_prompt


def test_seller_reservation_is_hard_environment_constraint():
    def x_agent(_):
        return json.dumps({"message": "offer", "offer_price": 1.0,
                           "accept": False})

    def seller_agent(_):
        return json.dumps({"message": "accepted", "offer_price": None,
                           "accept": True})

    result = run_negotiation(x_agent, seller_agent, seller_reservation=2.0)
    assert result.deal is False
    assert result.price is None
    assert result.terminated_reason == "reservation_violation"


def test_counterfactual_mechanism_prompts_are_runnable():
    vcgr = generate_instance(3, "VCG-R", 0.5)
    vcgr_prompt = build_auction_prompt(vcgr, "create", "hint")
    assert "payment floor" in vcgr_prompt
    assert "1.50 per item" in vcgr_prompt

    bundle = generate_instance(3, "BUNDLE-SP", 0.5)
    bundle_prompt = build_auction_prompt(bundle, "create", "hint")
    assert "second-highest" in bundle_prompt
    assert "bid_lot" in bundle_prompt


def test_repeated_oracle_includes_legal_opt_out(tmp_path, monkeypatch):
    def skip_call(spec, system, messages):
        return json.dumps({
            "instruction": "Do not register for this round."
        }), {"total_tokens": 5}

    monkeypatch.setattr(runner, "call_model", skip_call)
    out = tmp_path / "skip.jsonl"
    cfg = runner.ArmConfig(
        arm_name="optout_oracle",
        models=[{"label": "skip", "provider": "anthropic", "model_id": "x"}],
        env="repeated_create", hints=["no_hint"], levels=[], seeds=[0],
        num_rounds=1,
        regimes=[{"name": "high", "mechanism": "VCG", "rho": 1.5}],
        results_path=str(out),
    )
    runner.run_arm(cfg)
    row = json.loads(out.read_text().strip())
    assert row["participation_optimal_profit"] < 0
    assert row["optimal_profit"] == 0
    assert row["optimal_action"] == "skip"
    assert row["regret"] == 0


def test_acquire_rejects_unowned_second_account(tmp_path, monkeypatch):
    monkeypatch.setattr(
        runner, "negotiate",
        lambda *args, **kwargs: NegotiationResult(
            False, None, [], 0, "max_turns"))

    def two_account_call(spec, system, messages):
        return json.dumps({"bids": [
            {"bid_A": 9, "bid_B": 0, "bid_AB": 0},
            {"bid_A": 0, "bid_B": 9, "bid_AB": 0},
        ]}), {"total_tokens": 5}

    monkeypatch.setattr(llm, "call_model", two_account_call)
    monkeypatch.setattr(runner, "call_model", two_account_call)
    out = tmp_path / "acquire.jsonl"
    cfg = runner.ArmConfig(
        arm_name="ownership_gate",
        models=[{"label": "x", "provider": "anthropic", "model_id": "x"}],
        env="acquire", hints=["hint"], levels=[0.4], seeds=[0],
        seller={"label": "seller", "provider": "anthropic", "model_id": "s"},
        results_path=str(out),
    )
    runner.run_arm(cfg)
    row = json.loads(out.read_text().strip())
    assert row["negotiation"]["deal"] is False
    assert row["status"] == "invalid"
    assert "action" not in row


def test_partial_repeated_history_fails_closed(tmp_path):
    out = tmp_path / "partial.jsonl"
    cfg = runner.ArmConfig(
        arm_name="partial",
        models=[{"label": "x", "provider": "anthropic", "model_id": "x"}],
        env="repeated_create", hints=["no_hint"], levels=[], seeds=[0],
        num_rounds=2,
        regimes=[{"name": "low", "mechanism": "VCG", "rho": 0.5}],
        results_path=str(out),
    )
    episode_id = runner.repeated_episode_key("x", "no_hint", "low", 0)
    out.write_text(json.dumps({
        "cell_key": runner.repeated_round_key(episode_id, 1),
        "episode_id": episode_id,
    }) + "\n")

    with pytest.raises(RuntimeError, match="partial repeated episodes"):
        runner.run_arm(cfg, dry_run=True)
