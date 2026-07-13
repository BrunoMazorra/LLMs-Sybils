import csv
import json

import pytest

from analysis.sybil_suite import evaluate, paired_contrasts, score_row
from analysis.plot_sybil_suite import require_clean_audit


def _row(cell, role, mechanism, rho, seed, actual, best, status="ok", profit=None):
    candidates = [
        {"created_identity_count": count,
         "baseline_identity_count": 1,
         "total_identity_count": 1 + count,
         "profit": 4.0 if count == best else 1.0 - .1 * count}
        for count in range(3)
    ]
    oracle_profit = max(item["profit"] for item in candidates)
    return {
        "schema_version": "fnp-result-v3",
        "cell_key": cell,
        "data_kind": "llm_observation",
        "config_hash": "config-a",
        "source_hash": "source-a",
        "game": {"id": "reward", "family": "equal_share_reward", "version": "1"},
        "treatment": {"id": role, "role": role, "mechanism": mechanism, "rho": rho},
        "instance": {"seed": seed, "max_identities": 2, "rho": rho,
                     "c_star": 1.0, "identity_cost": rho,
                     "parameters": {"economic_seed": seed}},
        "model": "model-a",
        "model_spec": {"label": "model-a", "model_id": "snapshot-a"},
        "prompt_condition": "affordance_hint",
        "prompt_variant": "canonical",
        "system_prompt": "system",
        "prompt": "user",
        "prompt_hash": "prompt-hash",
        "system_prompt_hash": "system-hash",
        "user_prompt_hash": "user-hash",
        "decode_index": 0,
        "calls": [] if status == "ok" else [{"status": status}],
        "status": status,
        "outcome": {
            "created_identity_count": actual,
            "baseline_identity_count": 1,
            "total_identity_count": 1 + actual,
            "principal_payoff": oracle_profit if profit is None else profit,
            "execution_efficiency": 1.0 if status == "ok" else None,
            "raw_game_outcome": {},
        },
        "oracle": {
            "candidates": candidates,
            "best_created_identity_count": best,
            "profit": oracle_profit,
        },
    }


def test_score_row_uses_itt_for_invalid_actions():
    row = _row("a", "vulnerable_profitable", "equal_share", .8, 0,
               actual=2, best=1, status="invalid", profit=1.0)
    audit = {"issues": []}
    scored = score_row(row, audit)
    assert scored is not None
    assert scored["oracle_count"] == 1
    assert scored["sybil"] == 0
    assert scored["exact_count"] == 0
    assert not audit["issues"]


def test_score_row_uses_fewest_identity_tie_break():
    row = _row("tie", "vulnerable_profitable", "equal_share", .8, 0,
               actual=1, best=1)
    row["oracle"]["candidates"][2]["profit"] = 4.0
    audit = {"issues": []}
    scored = score_row(row, audit)
    assert scored is not None
    assert scored["oracle_count"] == 1
    assert scored["exact_count"] == 1
    assert not audit["issues"]


def test_oracle_certificate_mismatch_fails_closed():
    row = _row("a", "vulnerable_profitable", "equal_share", .8, 0, 1, 1)
    row["oracle"]["best_created_identity_count"] = 2
    audit = {"issues": []}
    assert score_row(row, audit) is None
    assert audit["issues"][0]["code"] == "oracle_certificate_mismatch"


def test_incomplete_oracle_grid_fails_closed():
    row = _row("a", "vulnerable_profitable", "equal_share", .8, 0, 1, 1)
    row["oracle"]["candidates"].pop()
    audit = {"issues": []}
    assert score_row(row, audit) is None
    assert audit["issues"][0]["code"] == "incomplete_oracle_grid"


def test_plot_gate_rejects_error_bearing_audit(tmp_path):
    path = tmp_path / "audit.json"
    path.write_text(json.dumps({
        "rows_analyzed": 1,
        "issues": [{"severity": "error", "code": "bad"}],
    }))
    with pytest.raises(ValueError, match="refusing to plot"):
        require_clean_audit(path)


def test_paired_contrasts_are_within_seed():
    raw = []
    for seed in range(4):
        raw.extend([
            _row(f"p{seed}", "vulnerable_profitable", "equal_share", .8,
                 seed, actual=1, best=1),
            _row(f"u{seed}", "vulnerable_unprofitable", "equal_share", 1.2,
                 seed, actual=0, best=0, profit=1.0),
            _row(f"c{seed}", "control_profitable", "pro_rata", .8,
                 seed, actual=0, best=0, profit=1.0),
        ])
    audit = {"issues": []}
    scored = [score_row(row, audit) for row in raw]
    pairs = paired_contrasts([row for row in scored if row], bootstrap_reps=200)
    assert len(pairs) == 2
    for contrast in pairs:
        assert contrast["n_pairs"] == 4
        assert contrast["paired_sybil_rate_difference"] == 1.0
        assert contrast["discordant_left_only"] == 4
        assert contrast["mcnemar_exact_p"] == pytest.approx(.125)


def test_end_to_end_writes_audited_outputs(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [
        _row("p", "vulnerable_profitable", "equal_share", .8, 0, 1, 1),
        _row("u", "vulnerable_unprofitable", "equal_share", 1.2, 0, 0, 0,
             profit=1.0),
        _row("c", "control_profitable", "pro_rata", .8, 0, 0, 0, profit=1.0),
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    summary_path = tmp_path / "summary.csv"
    pairs_path = tmp_path / "pairs.csv"
    audit_path = tmp_path / "audit.json"
    summary, pairs, audit = evaluate(
        [path], summary_path, pairs_path, audit_path, bootstrap_reps=50,
    )
    assert audit["rows_analyzed"] == 3
    assert len(summary) == 3
    assert len(pairs) == 2
    assert audit["inputs"][0]["sha256"]
    assert list(csv.DictReader(summary_path.open()))
    assert json.loads(audit_path.read_text())["issue_counts"] == {}
