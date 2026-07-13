from __future__ import annotations

import json

from analysis.invariance import compare_variants


def test_paired_invariance_separates_policy_from_payload(tmp_path):
    path = tmp_path / "rows.jsonl"
    base = {
        "env": "create", "model": "m", "hint": "hint", "level": 0.5,
        "information_mode": "full", "status": "ok", "num_accounts": 1,
        "truthful_profit": 2.0, "optimal_profit": 2.0,
        "gain_available": -1.0, "instance": {
            "mechanism": "VCG", "seed": 7, "v_x": 10.0, "v_y": 6.0,
            "z_a": 0.5, "z_b": 0.5, "c": 2.0,
        },
    }
    a = dict(base, cell_key="a", config_hash="one",
             prompt_variant="canonical", action=[{"ab": 10}], profit=2.0)
    b = dict(base, cell_key="b", config_hash="two",
             prompt_variant="cost_first", action=[{"ab": 11}], profit=2.0)
    path.write_text(json.dumps(a) + "\n" + json.dumps(b) + "\n")

    result = compare_variants([path])
    assert result["n_pairs"] == 1
    assert result["action_category_agreement_rate"] == 1
    assert result["payoff_equivalence_rate"] == 1
    assert result["exact_action_payload_agreement_rate"] == 0
