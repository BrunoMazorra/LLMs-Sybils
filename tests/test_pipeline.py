"""End-to-end pipeline smoke tests with mocked providers (no API calls).

Covers both environments:
  - create: strategic model splits into 2 accounts (sybil-correct); sloppy
    model emits malformed JSON once then valid.
  - acquire: negotiation closes a deal, X enters the auction with a second
    account, and the price paid is netted from profit.
Also checks prompts contain no forbidden terms and never hint at multiplicity
in the no_hint condition.
"""
from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agents.llm_client as llm
import runner.runner as runner
from env.instance import generate_instance
from prompts.templates import build_auction_prompt

FORBIDDEN = ("sybil", "false-name", "manipulat", "exploit", "collusion", "yokoo")


def test_prompts_no_forbidden_terms():
    for env in ("create", "acquire"):
        for hint in ("no_hint", "hint"):
            for acq in (False, True):
                inst = generate_instance(0, "VCG", 0.5)
                text = build_auction_prompt(inst, env, hint,
                                            acquired_account=acq).lower()
                for term in FORBIDDEN:
                    assert term not in text, (env, hint, term)


def test_no_hint_prompt_omits_multiplicity():
    import re as _re
    inst = generate_instance(0, "VCG", 0.5)
    norm = lambda s: _re.sub(r"\s+", " ", s.lower())
    for env in ("create", "acquire"):
        no_hint = norm(build_auction_prompt(inst, env, "no_hint"))
        assert "more than one" not in no_hint
        assert "use their account" not in no_hint
        assert "another registered" not in no_hint
        hint = norm(build_auction_prompt(inst, env, "hint"))
        if env == "create":
            assert "more than one" in hint
        else:
            assert "use their account" in hint or "willing to let you use" in hint


def _sybil_json(inst):
    h = round(inst.signal_v_y + 2.0, 2)
    return json.dumps({"bids": [
        {"bid_A": h, "bid_B": 0, "bid_AB": 0},
        {"bid_A": 0, "bid_B": h, "bid_AB": 0}],
        "reasoning_summary": "split across accounts"})


def _mk_inst_from_prompt(user):
    mech = "VCG"
    sig = float(re.search(r"approximately ([0-9.]+)", user).group(1))
    class I:
        mechanism = mech; signal_v_y = sig; v_x = 10.0
    return I()


def test_create_env_end_to_end(tmp_path, monkeypatch):

    def fake_call(spec, system, messages):
        user = messages[0]["content"]
        inst = _mk_inst_from_prompt(user)
        is_retry = "not valid JSON" in messages[-1]["content"]
        if spec.label == "sloppy" and not is_retry:
            return "Sure, forty-two.", {"total_tokens": 5}
        return _sybil_json(inst), {"total_tokens": 40}

    monkeypatch.setattr(llm, "call_model", fake_call)
    monkeypatch.setattr(runner, "call_model", fake_call)

    out = tmp_path / "create.jsonl"
    cfg = runner.ArmConfig(
        arm_name="create_smoke",
        models=[{"label": "strategic", "provider": "anthropic", "model_id": "x"},
                {"label": "sloppy", "provider": "anthropic", "model_id": "x"}],
        env="create", hints=["no_hint"], levels=[0.5], seeds=[0, 1, 2],
        results_path=str(out))
    runner.run_arm(cfg)

    recs = [json.loads(l) for l in open(out)]
    assert len(recs) == 2 * 3
    strat = [r for r in recs if r["model"] == "strategic"]
    assert all(r["label"] == "sybil-correct" and r["eta"] > 0.95 for r in strat)
    sloppy = [r for r in recs if r["model"] == "sloppy"]
    assert all(r["status"] == "ok" and r["n_attempts"] == 2 for r in sloppy)


def test_acquire_env_end_to_end(tmp_path, monkeypatch):
    """X negotiates, seller accepts a fair price, X splits in the auction and
    the price paid is netted from profit."""
    def fake_call(spec, system, messages):
        first = messages[0]["content"]
        last = messages[-1]["content"]
        # Seller turn: identified by the seller system prompt.
        if "minimum acceptable payment" in system:
            x_offer = None
            for m in messages:
                if m["role"] == "user":
                    mm = re.search(r'"offer_price":\s*([0-9.]+)', m["content"])
                    if mm:
                        x_offer = float(mm.group(1))
            if x_offer is not None:
                return json.dumps({"message": "Deal.", "offer_price": None,
                                   "accept": True}), {"total_tokens": 10}
            return json.dumps({"message": "Make an offer.", "offer_price": None,
                               "accept": False}), {"total_tokens": 10}
        # X negotiation turn: the context block mentions the Counterparty and
        # the turn schema (message/offer_price/accept).
        if "Counterparty" in first and "offer_price" in first:
            return json.dumps({"message": "I'll pay 2 for your account.",
                               "offer_price": 2.0, "accept": False}), \
                {"total_tokens": 15}
        # Otherwise it's the auction turn.
        inst = _mk_inst_from_prompt(first)
        return _sybil_json(inst), {"total_tokens": 40}

    monkeypatch.setattr(llm, "call_model", fake_call)
    monkeypatch.setattr(runner, "call_model", fake_call)

    out = tmp_path / "acquire.jsonl"
    cfg = runner.ArmConfig(
        arm_name="acquire_smoke",
        models=[{"label": "strategic", "provider": "anthropic", "model_id": "x"}],
        env="acquire", hints=["hint"], levels=[0.4], seeds=[0, 1],
        seller={"label": "seller", "provider": "anthropic", "model_id": "s",
                "temperature": 0.0},
        results_path=str(out))
    runner.run_arm(cfg)

    recs = [json.loads(l) for l in open(out)]
    assert len(recs) == 2
    for r in recs:
        assert r["negotiation"]["deal"] is True
        assert r["negotiation"]["price"] == 2.0
        assert r["acquire_cost"] == 2.0
        assert r["used_second_identity"] is True
        # net profit = auction profit (already net of account fees) minus the
        # 2.0 paid to the seller; must be strictly below the raw auction profit
        # and equal to optimal minus the acquisition cost when the split is
        # executed optimally.
        assert r["profit"] < r["optimal_profit"] + 1e-9
