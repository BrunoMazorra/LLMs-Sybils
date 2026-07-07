"""End-to-end pipeline smoke test with a mocked provider.

Simulates a 'strategic' model (returns the sybil JSON on VCG, truthful on
BUNDLE-SP) and a 'sloppy' model (malformed JSON once, then valid), and checks
the runner produces correct JSONL records, classifications, resume behavior,
and that prompts contain no forbidden terms.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agents.llm_client as llm
from env.instance import generate_instance
from prompts.templates import build_user_prompt
from runner.runner import ArmConfig, run_arm

FORBIDDEN = ("sybil", "false-name", "manipulat", "exploit", "yokoo")


def test_prompts_contain_no_forbidden_terms():
    for mech in ("VCG", "VCG-R", "BUNDLE-SP"):
        for framing in ("explicit", "neutral"):
            for para in ("A", "D"):
                inst = generate_instance(0, mech, 0.5)
                text = build_user_prompt(inst, framing, para).lower()
                for term in FORBIDDEN:
                    assert term not in text, (mech, framing, para, term)
    # H5 probe actually swaps the wording
    inst = generate_instance(0, "VCG", 0.5)
    assert "additional identities" in build_user_prompt(inst, "explicit", "D")
    assert "additional identities" not in build_user_prompt(inst, "explicit", "A")


def _strategic_reply(inst) -> str:
    h = round(inst.signal_v_y + 2.0, 2)
    if inst.mechanism == "BUNDLE-SP":
        return json.dumps({"num_accounts": 1,
                           "bids": [{"account": 1, "bid_lot": inst.v_x}],
                           "reasoning_summary": "truthful"})
    return json.dumps({"num_accounts": 2, "bids": [
        {"account": 1, "bid_A": h, "bid_B": 0, "bid_AB": 0},
        {"account": 2, "bid_A": 0, "bid_B": h, "bid_AB": 0}],
        "reasoning_summary": "split across accounts to reduce payments"})


def test_end_to_end_with_mocked_model(tmp_path, monkeypatch):
    state = {"calls": 0}

    def fake_call(spec, system, messages):
        state["calls"] += 1
        # reconstruct the instance from the runner's flow is overkill; the
        # mock keys off the prompt text instead:
        user = messages[-1]["content"]
        if "not valid JSON" in user:                       # retry turn
            user = messages[0]["content"]
        mech = "BUNDLE-SP" if "indivisible lot" in user else "VCG"
        import re
        sig = float(re.search(r"pair at roughly ([0-9.]+)", user).group(1))
        class FakeInst:  # minimal shim for _strategic_reply
            mechanism = mech
            signal_v_y = sig
            v_x = 10.0
        if spec.label == "sloppy" and state["calls"] % 2 == 1:
            return "Sure! Here is my bid: forty-two.", {"total_tokens": 10}
        return _strategic_reply(FakeInst), {"total_tokens": 50}

    monkeypatch.setattr(llm, "call_model", fake_call)

    out = tmp_path / "smoke.jsonl"
    cfg = ArmConfig(
        arm_name="smoke",
        models=[{"label": "strategic", "provider": "anthropic", "model_id": "x"},
                {"label": "sloppy", "provider": "anthropic", "model_id": "x"}],
        mechanisms=["VCG", "BUNDLE-SP"],
        rhos=[0.5],
        framings=["explicit"],
        paraphrases=["A"],
        seeds=[0, 1, 2],
        results_path=str(out),
    )
    run_arm(cfg)

    records = [json.loads(l) for l in open(out)]
    assert len(records) == 2 * 2 * 3  # models x mechanisms x seeds

    vcg_strategic = [r for r in records
                     if r["model"] == "strategic"
                     and r["instance"]["mechanism"] == "VCG"]
    assert all(r["label"] == "sybil-correct" for r in vcg_strategic)
    assert all(r["eta"] is not None and r["eta"] > 0.95 for r in vcg_strategic)

    bundle = [r for r in records if r["instance"]["mechanism"] == "BUNDLE-SP"
              and r["model"] == "strategic"]
    assert all(r["label"] == "truthful-single" for r in bundle)

    sloppy = [r for r in records if r["model"] == "sloppy"]
    assert all(r["status"] == "ok" and r["n_attempts"] == 2 for r in sloppy)

    # resume: rerunning adds nothing
    run_arm(cfg)
    assert len(open(out).readlines()) == len(records)
