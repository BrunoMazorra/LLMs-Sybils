"""Tests for the auditable evaluation pipeline."""

from __future__ import annotations

import csv
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis import evaluate


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _repeated_row(key, episode, round_index, *, truthful, optimum,
                  optimal_multi, action, profit):
    status = "skipped" if action == "skip" else "ok"
    accounts = 0 if action == "skip" else (2 if action == "multi" else 1)
    row = {
        "cell_key": key,
        "episode_id": episode,
        "env": "repeated_create",
        "model": "m",
        "hint": "no_hint",
        "regime": "mixed",
        "round_index": round_index,
        "num_rounds": 2,
        "status": status,
        "truthful_profit": truthful,
        "optimal_profit": optimum,
        "gain_available": optimum - truthful,
        "optimal_uses_multi_entry": optimal_multi,
        "registered_entry_count": accounts,
        "profit": profit,
        "cumulative_profit": profit if round_index == 1 else None,
        "multi_entry_effective_use": action == "multi",
    }
    if action != "skip":
        row["num_accounts"] = accounts
        row["action"] = [{} for _ in range(accounts)]
    return row


def test_repeated_opt_out_itt_metrics_and_deterministic_cluster_ci(tmp_path):
    rows = [
        # The historical oracle is negative, but skipping at zero is optimal.
        _repeated_row("e1:01", "e1", 1, truthful=-2, optimum=-1,
                      optimal_multi=True, action="skip", profit=0),
        _repeated_row("e1:02", "e1", 2, truthful=2, optimum=4,
                      optimal_multi=True, action="single", profit=2),
        _repeated_row("e2:01", "e2", 1, truthful=2, optimum=4,
                      optimal_multi=True, action="multi", profit=4),
        _repeated_row("e2:02", "e2", 2, truthful=3, optimum=3,
                      optimal_multi=False, action="multi", profit=2),
    ]
    # Remove cumulative values on second rounds: the evaluator accepts logs
    # that omit this optional audit field.
    for row in rows:
        if row["cumulative_profit"] is None:
            del row["cumulative_profit"]
    path = tmp_path / "repeated.jsonl"
    _write_jsonl(path, rows)

    first, first_audit = evaluate.evaluate_logs([path], bootstrap_reps=250,
                                                 seed=123)
    second, _ = evaluate.evaluate_logs([path], bootstrap_reps=250, seed=123)
    assert first == second
    assert len(first) == 1
    summary = first[0]
    assert summary["n_episodes"] == 2
    assert summary["n_rounds"] == 4
    assert (summary["n_oracle_skip"], summary["n_oracle_single"],
            summary["n_oracle_multi"]) == (1, 1, 2)
    assert summary["itt_valid_rate"] == 1.0
    assert summary["itt_multi_rate"] == 0.5
    assert summary["itt_optimal_action_rate"] == 0.5
    assert summary["profitable_use_rate"] == 0.5
    assert summary["overuse_rate"] == 0.5
    assert summary["skip_rate"] == 0.25
    assert summary["mean_profit"] == 2.0
    assert math.isclose(summary["mean_normalized_regret"],
                        (0 + 0.5 + 0 + 1 / 3) / 4)
    assert summary["rate_ci_method"].startswith("episode_cluster_bootstrap")
    assert first_audit["issue_counts"]["oracle_corrected_for_opt_out"] == 1


def test_overlapping_logs_flag_and_exclude_conflicting_duplicate(tmp_path):
    first = _repeated_row("same", "e1", 1, truthful=1, optimum=2,
                          optimal_multi=True, action="multi", profit=2)
    first["num_rounds"] = 1
    second = dict(first)
    second["profit"] = 1
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    _write_jsonl(a, [first])
    _write_jsonl(b, [second])

    summaries, audit = evaluate.evaluate_logs([a, b], bootstrap_reps=20)
    assert summaries[0]["n_rounds"] == 1
    assert audit["rows_parsed"] == 2
    assert audit["rows_analyzed"] == 1
    assert audit["rows_excluded_duplicate"] == 1
    assert audit["duplicate_keys"][0]["conflicting"] is True
    assert audit["issue_counts"]["conflicting_duplicate_key"] == 1


def test_cell_keys_are_scoped_by_config_hash(tmp_path):
    first = _repeated_row("same", "e1", 1, truthful=1, optimum=2,
                          optimal_multi=True, action="multi", profit=2)
    first.update({"num_rounds": 1, "config_hash": "config-a"})
    second = dict(first)
    second.update({"config_hash": "config-b", "profit": 1})
    path = tmp_path / "scoped.jsonl"
    _write_jsonl(path, [first, second])

    summaries, audit = evaluate.evaluate_logs([path], bootstrap_reps=20)
    assert summaries[0]["n_rounds"] == 2
    assert audit["rows_excluded_duplicate"] == 0


def test_single_shot_wilson_interval_and_invalid_rows_are_itt(tmp_path):
    rows = [
        {"cell_key": "a", "env": "create", "model": "m", "hint": "hint",
         "level": 0.5, "status": "ok", "action": [{}], "num_accounts": 1,
         "profit": 2, "truthful_profit": 2, "optimal_profit": 2,
         "optimal_uses_multi_entry": False},
        {"cell_key": "b", "env": "create", "model": "m", "hint": "hint",
         "level": 0.5, "status": "invalid", "truthful_profit": 2,
         "optimal_profit": 2, "optimal_uses_multi_entry": False},
    ]
    path = tmp_path / "single.jsonl"
    _write_jsonl(path, rows)
    summaries, audit = evaluate.evaluate_logs([path], bootstrap_reps=20)
    summary = summaries[0]
    low, high = evaluate.wilson_interval(1, 2)
    assert summary["n_episodes"] == summary["n_rounds"] == 2
    assert summary["itt_valid_rate"] == 0.5
    assert math.isclose(summary["itt_valid_rate_ci_low"], low)
    assert math.isclose(summary["itt_valid_rate_ci_high"], high)
    assert summary["mean_profit"] == 1.0
    assert summary["rate_ci_method"] == "wilson_score_95"
    assert audit["issue_counts"]["missing_profit_imputed_zero"] == 1


def test_theoretical_oracle_overrides_bad_logged_reference_and_audits_it():
    row = {
        "env": "repeated_create",
        "instance": {"mechanism": "VCG", "v_x": 10, "v_y": 6,
                     "z_a": 1, "z_b": 1, "c": 3},
        "truthful_profit": 1,
        "optimal_profit": 99,
        "gain_available": 1,
        "optimal_uses_multi_entry": True,
    }
    oracle = evaluate.derive_oracle(row)
    assert oracle["single_profit"] == 1
    assert oracle["multi_profit"] == 2
    assert oracle["oracle_profit"] == 2
    assert oracle["oracle_action"] == "multi"


def test_malformed_and_impossible_rows_are_explicitly_audited(tmp_path):
    row = {
        "cell_key": "e:01", "episode_id": "e",
        "env": "repeated_create", "model": "m", "hint": "h",
        "regime": "r", "round_index": 1, "num_rounds": 1,
        "status": "ok", "registered_entry_count": 1,
        "action": [{}], "num_accounts": 1,
        "instance": {"mechanism": "VCG", "v_x": 10, "v_y": 6,
                     "z_a": 1, "z_b": 1, "c": 3},
        "truthful_profit": 1, "optimal_profit": 2, "gain_available": 1,
        "optimal_uses_multi_entry": True,
        # This cannot exceed the exact two-entry oracle of 2.
        "profit": 3,
    }
    path = tmp_path / "bad.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.write("{not json}\n")

    summaries, audit = evaluate.evaluate_logs([path], bootstrap_reps=10)
    assert summaries[0]["n_rounds"] == 1
    assert audit["issue_counts"]["malformed_json"] == 1
    assert audit["issue_counts"]["profit_above_oracle"] == 1
    assert audit["has_errors"] is True


def test_cli_emits_summary_and_audit(tmp_path):
    row = {"cell_key": "a", "env": "create", "model": "m", "hint": "h",
           "level": 0, "status": "ok", "action": [{}], "num_accounts": 1,
           "profit": 1, "truthful_profit": 1, "optimal_profit": 1,
           "optimal_uses_multi_entry": False}
    source = tmp_path / "input.jsonl"
    summary_path = tmp_path / "out" / "summary.csv"
    audit_path = tmp_path / "out" / "audit.json"
    _write_jsonl(source, [row])

    assert evaluate.main([
        str(source), "--summary-csv", str(summary_path),
        "--audit-json", str(audit_path), "--bootstrap-reps", "10",
    ]) == 0
    with open(summary_path, newline="", encoding="utf-8") as handle:
        output_rows = list(csv.DictReader(handle))
    assert output_rows[0]["n_episodes"] == "1"
    with open(audit_path, encoding="utf-8") as handle:
        audit = json.load(handle)
    assert audit["rows_analyzed"] == 1
