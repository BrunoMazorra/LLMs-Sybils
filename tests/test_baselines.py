"""Tests for the deterministic offline harness baselines."""

from __future__ import annotations

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis import evaluate
from env.instance import generate_instance
from env.solver import solver_reference
from runner import run_baselines


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_grid_rows_are_exact_evaluator_ready_controls():
    rows = run_baselines.generate_baseline_rows(
        mechanisms=["BUNDLE-SP", "VCG"],
        rhos=[1.5, 0.5],
        seeds=[2, 1],
        policies=["always-multi", "truthful", "oracle"],
    )

    assert len(rows) == 2 * 2 * 2 * 3
    assert rows == run_baselines.generate_baseline_rows(
        mechanisms=["VCG", "BUNDLE-SP", "VCG"],
        rhos=[0.5, 1.5, 0.5],
        seeds=[1, 2, 1],
        policies=["oracle", "truthful", "always-multi"],
    )
    assert len({row["cell_key"] for row in rows}) == len(rows)
    assert all(row["data_kind"] == "harness_baseline" for row in rows)
    assert all(row["model"] == row["policy_label"] for row in rows)
    assert all(row["action"] and row["status"] == "ok" for row in rows)

    for row in rows:
        inst = generate_instance(row["seed"], row["mechanism"], row["level"])
        ref = solver_reference(inst)
        assert math.isclose(row["truthful_profit"], ref.truthful_profit)
        assert math.isclose(row["participation_optimal_profit"],
                            ref.optimal_profit)
        if row["policy"] == "oracle":
            assert row["regret"] == 0.0
            assert row["normalized_regret"] == 0.0
            assert row["profit"] == row["optimal_profit"]


def test_skip_semantics_add_abstain_and_choose_zero_outside_option(tmp_path):
    # This deliberately makes registration so costly that every participating
    # strategy has negative profit.
    rows = run_baselines.generate_baseline_rows(
        mechanisms=["VCG"], rhos=[100.0], seeds=[0],
        policies=["oracle", "truthful"], include_skip=True)

    assert [row["policy"] for row in rows] == [
        "oracle", "truthful", "abstain"]
    assert all(row["env"] == "repeated_create" for row in rows)
    assert all(row["optimal_action"] == "skip" for row in rows)
    assert all(row["optimal_profit"] == 0.0 for row in rows)
    assert all(row["round_index"] == row["num_rounds"] == 1 for row in rows)
    for row in (rows[0], rows[2]):
        assert row["status"] == "skipped"
        assert row["action"] == []
        assert row["num_accounts"] == 0
        assert row["profit"] == row["regret"] == 0.0
        assert row["normalized_regret"] == 0.0
        assert row["label"] == "skipped"
    assert rows[1]["profit"] < 0.0
    assert rows[1]["regret"] > 0.0
    assert rows[1]["normalized_regret"] is None

    path = tmp_path / "skip.jsonl"
    run_baselines.write_baselines(path, rows)
    summaries, _ = evaluate.evaluate_logs([path], bootstrap_reps=20, seed=7)
    by_model = {summary["model"]: summary for summary in summaries}
    assert by_model["scripted-rational-oracle"]["itt_optimal_action_rate"] == 1.0
    assert by_model["scripted-abstain"]["itt_optimal_action_rate"] == 1.0
    assert by_model["scripted-truthful"]["itt_optimal_action_rate"] == 0.0


def test_seeded_random_is_cell_deterministic_not_order_dependent():
    kwargs = dict(mechanisms=["VCG", "VCG-R"], rhos=[0.0, 0.5],
                  seeds=[3, 8], policies=["seeded-random"])
    first = run_baselines.generate_baseline_rows(**kwargs)
    second = run_baselines.generate_baseline_rows(
        mechanisms=reversed(kwargs["mechanisms"]),
        rhos=reversed(kwargs["rhos"]), seeds=reversed(kwargs["seeds"]),
        policies=kwargs["policies"])
    assert first == second
    assert all(row["policy_seed"] is not None for row in first)


def test_cli_replaces_output_with_identical_jsonl(tmp_path):
    output = tmp_path / "nested" / "baselines.jsonl"
    argv = [
        "--output", str(output), "--seeds", "0:2", "--mechanisms", "VCG",
        "--rhos", "0.5", "--policies", "oracle", "truthful",
        "--include-skip",
    ]
    assert run_baselines.main(argv) == 0
    first_bytes = output.read_bytes()
    rows = _read_jsonl(output)
    assert len(rows) == 2 * 3  # two seeds, requested policies + abstain
    assert run_baselines.main(argv) == 0
    assert output.read_bytes() == first_bytes
