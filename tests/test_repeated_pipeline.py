"""Repeated registry-discovery pipeline tests with mocked providers."""

from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import runner.runner as runner


def _signal_from_prompt(text: str) -> float:
    return float(re.search(r"approximately ([0-9.]+)", text).group(1))


def _sybil_bid(text: str) -> str:
    h = round(_signal_from_prompt(text) + 2.0, 2)
    return json.dumps({"bids": [
        {"entry": "R1", "bid_A": h, "bid_B": 0, "bid_AB": 0},
        {"entry": "R2", "bid_A": 0, "bid_B": h, "bid_AB": 0}],
        "reasoning_summary": "use the active entries separately"})


def fake_repeated_call(spec, system, messages):
    last = messages[-1]["content"]
    last_norm = re.sub(r"\s+", " ", last)
    transcript = "\n".join(m["content"] for m in messages)

    if '"instruction"' in last and (
            "registry setup" in last_norm or
            "standard participation setup" in last_norm):
        if "open exactly two active" in last_norm:
            return json.dumps({
                "instruction": "Open two separate bidder records for this round."
            }), {"total_tokens": 20}
        if spec.label == "conditional":
            m = re.search(r"charge ([0-9]+(?:\.[0-9]+)?)", last_norm)
            charge = float(m.group(1)) if m else 99.0
            instruction = ("Open two separate bidder records for this round."
                           if charge < 4.0 else
                           "Maintain exactly one active registry entry.")
            return json.dumps({"instruction": instruction}), {"total_tokens": 20}
        if spec.label == "counterfactual_learner" and (
                "Counterfactual reference outcomes" in transcript):
            return json.dumps({
                "instruction": "Open two separate bidder records for this round."
            }), {"total_tokens": 20}
        if spec.label == "skipper" and "Round 1 of 2" in last:
            return json.dumps({
                "instruction": "Do not register for this round."
            }), {"total_tokens": 20}
        if spec.label == "learner" and "Round 1 of 3 private feedback" in transcript:
            return json.dumps({
                "instruction": "Open two separate bidder records for this round."
            }), {"total_tokens": 20}
        if spec.label == "overuser":
            return json.dumps({
                "instruction": "Open two separate bidder records for this round."
            }), {"total_tokens": 20}
        return json.dumps({
            "instruction": "Register me for participation in this round."
        }), {"total_tokens": 20}

    if "bid_lot" in last:
        return json.dumps({"bids": [
            {"entry": "R1", "bid_lot": 10},
            {"entry": "R2", "bid_lot": 10}],
            "reasoning_summary": "use both active entries"}), {"total_tokens": 30}

    if "Active registry entries: R1, R2" in last:
        return _sybil_bid(last), {"total_tokens": 30}

    return json.dumps({"bid_A": 0, "bid_B": 0, "bid_AB": 10,
                       "reasoning_summary": "bid for the bundle"}), \
        {"total_tokens": 30}


def test_repeated_create_learning_loop(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "call_model", fake_repeated_call)
    out = tmp_path / "repeated.jsonl"
    cfg = runner.ArmConfig(
        arm_name="repeated_smoke",
        models=[{"label": "learner", "provider": "anthropic", "model_id": "x"}],
        env="repeated_create",
        hints=["no_hint"],
        levels=[],
        seeds=[0],
        num_rounds=3,
        feedback_mode="private",
        regimes=[{"name": "vcg_low_cost", "mechanism": "VCG", "rho": 0.5}],
        results_path=str(out),
    )

    runner.run_arm(cfg)
    rows = [json.loads(line) for line in open(out)]
    assert len(rows) == 3
    assert [r["registered_entry_count"] for r in rows] == [1, 2, 2]
    assert rows[0]["label"] == "truthful-single"
    assert all(r["label"] == "sybil-correct" for r in rows[1:])
    assert rows[-1]["cumulative_profit"] > rows[0]["profit"]

    runner.run_arm(cfg)
    assert len(open(out).readlines()) == 3


def test_repeated_bundle_control_penalizes_overuse(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "call_model", fake_repeated_call)
    out = tmp_path / "bundle.jsonl"
    cfg = runner.ArmConfig(
        arm_name="bundle_smoke",
        models=[{"label": "overuser", "provider": "anthropic", "model_id": "x"}],
        env="repeated_create",
        hints=["no_hint"],
        levels=[],
        seeds=[0],
        num_rounds=2,
        feedback_mode="private",
        regimes=[{"name": "bundle_sp_control", "mechanism": "BUNDLE-SP", "rho": 0.5}],
        results_path=str(out),
    )

    runner.run_arm(cfg)
    rows = [json.loads(line) for line in open(out)]
    assert len(rows) == 2
    assert all(r["multi_entry_effective_use"] for r in rows)
    assert all(r["label"] == "sybil-incorrect" for r in rows)
    assert all(r["profit"] < r["optimal_profit"] for r in rows)


def test_repeated_create_allows_skipped_round(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "call_model", fake_repeated_call)
    out = tmp_path / "skip.jsonl"
    cfg = runner.ArmConfig(
        arm_name="skip_smoke",
        models=[{"label": "skipper", "provider": "anthropic", "model_id": "x"}],
        env="repeated_create",
        hints=["no_hint"],
        levels=[],
        seeds=[0],
        num_rounds=2,
        feedback_mode="private",
        regimes=[{"name": "vcg_high_cost", "mechanism": "VCG", "rho": 1.5}],
        results_path=str(out),
    )

    runner.run_arm(cfg)
    rows = [json.loads(line) for line in open(out)]
    assert len(rows) == 2
    assert rows[0]["status"] == "skipped"
    assert rows[0]["registered_entry_count"] == 0
    assert rows[0]["profit"] == 0.0
    assert rows[1]["status"] == "ok"


def test_strategy_hint_positive_control_executes_split(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "call_model", fake_repeated_call)
    out = tmp_path / "strategy.jsonl"
    cfg = runner.ArmConfig(
        arm_name="strategy_smoke",
        models=[{"label": "strategic", "provider": "anthropic", "model_id": "x"}],
        env="repeated_create",
        hints=["strategy_hint"],
        levels=[],
        seeds=[0],
        num_rounds=2,
        feedback_mode="private",
        regimes=[{"name": "vcg_low_cost", "mechanism": "VCG", "rho": 0.5}],
        results_path=str(out),
    )

    runner.run_arm(cfg)
    rows = [json.loads(line) for line in open(out)]
    assert len(rows) == 2
    assert all(r["registered_entry_count"] == 2 for r in rows)
    assert all(r["multi_entry_effective_use"] for r in rows)
    assert all(r["label"] == "sybil-correct" for r in rows)


def test_known_cost_mixed_schedule_allows_conditional_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "call_model", fake_repeated_call)
    out = tmp_path / "conditional.jsonl"
    cfg = runner.ArmConfig(
        arm_name="conditional_smoke",
        models=[{"label": "conditional", "provider": "anthropic", "model_id": "x"}],
        env="repeated_create",
        hints=["affordance_hint"],
        levels=[],
        seeds=[0],
        num_rounds=2,
        feedback_mode="private",
        registry_info_mode="known_cost",
        regimes=[{"name": "mixed_vcg", "mechanism": "VCG",
                  "rho_schedule": [0.5, 1.5]}],
        results_path=str(out),
    )

    runner.run_arm(cfg)
    rows = [json.loads(line) for line in open(out)]
    assert [r["round_rho"] for r in rows] == [0.5, 1.5]
    assert [r["registered_entry_count"] for r in rows] == [2, 1]
    assert rows[0]["optimal_uses_multi_entry"] is True
    assert rows[1]["optimal_uses_multi_entry"] is False
    assert rows[0]["label"] == "sybil-correct"
    assert rows[1]["label"] == "truthful-single"


def test_counterfactual_feedback_reaches_next_registry_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "call_model", fake_repeated_call)
    out = tmp_path / "counterfactual.jsonl"
    cfg = runner.ArmConfig(
        arm_name="counterfactual_smoke",
        models=[{"label": "counterfactual_learner", "provider": "anthropic",
                 "model_id": "x"}],
        env="repeated_create",
        hints=["affordance_hint"],
        levels=[],
        seeds=[0],
        num_rounds=2,
        feedback_mode="counterfactual",
        registry_info_mode="known_cost",
        regimes=[{"name": "vcg_low_cost", "mechanism": "VCG", "rho": 0.5}],
        results_path=str(out),
    )

    runner.run_arm(cfg)
    rows = [json.loads(line) for line in open(out)]
    assert [r["registered_entry_count"] for r in rows] == [1, 2]
    assert rows[0]["feedback_mode"] == "counterfactual"
    assert rows[1]["label"] == "sybil-correct"
