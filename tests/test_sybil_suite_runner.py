"""Mocked execution and provenance tests for the isolated Sybil-suite runner."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import pytest

from runner import run_sybil_baselines as baselines
from runner import sybil_suite as suite


@dataclass(frozen=True)
class FakeInstance:
    game: str = "equal_share_reward"
    mechanism: str = "equal_share"
    seed: int = 7
    rho: float = 0.5
    max_identities: int = 2
    c_star: float = 1.0
    identity_cost: float = 0.5
    parameters: dict | None = None

    def as_dict(self):
        return {
            "game": self.game, "mechanism": self.mechanism,
            "seed": self.seed, "rho": self.rho,
            "max_identities": self.max_identities,
            "c_star": self.c_star, "identity_cost": self.identity_cost,
            "parameters": self.parameters or {"actor_total_stake": 3},
        }


@dataclass(frozen=True)
class FakeAction:
    created_identity_count: int
    stake_allocations: tuple[int, ...]

    def as_dict(self):
        return {"created_identity_count": self.created_identity_count,
                "stake_allocations": list(self.stake_allocations)}


@dataclass(frozen=True)
class FakeEvaluation:
    gross_payoff: float
    identity_cost: float
    payoff: float
    created_identity_count: int
    outcome: dict

    def as_dict(self):
        return {
            "gross_payoff": self.gross_payoff,
            "identity_cost": self.identity_cost,
            "payoff": self.payoff,
            "created_identity_count": self.created_identity_count,
            "outcome": self.outcome,
        }


@dataclass(frozen=True)
class FakeOracle:
    action: FakeAction
    evaluation: FakeEvaluation

    @property
    def created_identity_count(self):
        return self.action.created_identity_count

    @property
    def payoff(self):
        return self.evaluation.payoff


class FakeGame:
    name = "equal_share_reward"
    mechanisms = ("equal_share", "pro_rata")

    def generate(self, seed, mechanism, rho, max_identities):
        return FakeInstance(mechanism=mechanism, seed=seed, rho=rho,
                            max_identities=max_identities,
                            parameters={"actor_total_stake": 3})

    def build_prompt(self, instance, hint="no_hint", prompt_variant="canonical"):
        return {
            "system": "EXACT SYSTEM",
            "user": f"EXACT USER {hint} {prompt_variant} seed={instance.seed}",
        }

    def parse_action(self, obj, instance):
        if set(obj) != {"created_identity_count", "stake_allocations"}:
            raise ValueError("wrong keys")
        k = obj["created_identity_count"]
        if type(k) is not int or not 0 <= k <= instance.max_identities:
            raise ValueError("bad count")
        allocations = obj["stake_allocations"]
        if (not isinstance(allocations, list) or len(allocations) != k + 1
                or any(type(value) is not int or value < 1 for value in allocations)
                or sum(allocations) != 3):
            raise ValueError("bad allocations")
        return FakeAction(k, tuple(allocations))

    def ideal_action(self, instance, k):
        return FakeAction(k, (3 - k,) + (1,) * k)

    def evaluate(self, action, instance):
        k = action.created_identity_count
        gross = 10.0 + 2.0 * k
        cost = 0.5 * k
        return FakeEvaluation(gross, cost, gross - cost, k,
                              {"fake_metric": k})

    def oracle(self, instance):
        action = self.ideal_action(instance, instance.max_identities)
        return FakeOracle(action, self.evaluate(action, instance))


def _config_mapping(tmp_path):
    return {
        "arm_name": "mock_suite",
        "models": [{
            "label": "mock-model", "provider": "openai", "model_id": "mock",
            "temperature": 0.0,
        }],
        "games": [{
            "game_id": "equal_share_reward",
            "treatments": [{
                "mechanism": "equal_share", "rho": 0.5,
                "role": "vulnerable_profitable", "max_identities": 2,
            }],
        }],
        "hints": ["affordance_hint"],
        "prompt_variants": ["canonical"],
        "information_mode": "full",
        "seeds": [7],
        "replicates": 1,
        "results_path": str(tmp_path / "rows.jsonl"),
    }


def _config(tmp_path):
    return suite.SuiteConfig.from_mapping(_config_mapping(tmp_path))


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_strict_json_object_rejects_wrappers_duplicates_and_nonfinite():
    assert suite.strict_json_object('{"x": 1}') == {"x": 1}
    for text in ('Here: {"x": 1}', '[{"x": 1}]',
                 '{"x": 1, "x": 2}', '{"x": NaN}'):
        with pytest.raises(ValueError):
            suite.strict_json_object(text)


def test_baseline_seed_range_is_stop_exclusive():
    assert baselines.parse_seed_range("3:7") == (3, 4, 5, 6)
    with pytest.raises(Exception):
        baselines.parse_seed_range("7:3")


def test_config_rejects_duplicates_unknown_fields_and_unregistered_values(
        tmp_path):
    base = _config_mapping(tmp_path)
    cases = []

    item = json.loads(json.dumps(base)); item["typo"] = True; cases.append(item)
    item = json.loads(json.dumps(base)); item["models"].append(
        dict(item["models"][0])); cases.append(item)
    item = json.loads(json.dumps(base)); duplicate_label = dict(item["models"][0]); \
        duplicate_label["model_id"] = "different"; item["models"].append(
            duplicate_label); cases.append(item)
    item = json.loads(json.dumps(base)); item["games"][0]["typo"] = 1; cases.append(item)
    item = json.loads(json.dumps(base)); item["games"][0]["treatments"][0][
        "typo"] = 1; cases.append(item)
    item = json.loads(json.dumps(base)); item["games"][0]["treatments"].append(
        dict(item["games"][0]["treatments"][0])); cases.append(item)
    item = json.loads(json.dumps(base)); item["games"][0]["game_id"] = "missing"; \
        cases.append(item)
    item = json.loads(json.dumps(base)); item["games"][0]["treatments"][0][
        "mechanism"] = "missing"; cases.append(item)
    item = json.loads(json.dumps(base)); item["hints"] = ["missing"]; cases.append(item)
    item = json.loads(json.dumps(base)); item["prompt_variants"] = ["missing"]; \
        cases.append(item)
    item = json.loads(json.dumps(base)); item["information_mode"] = "signal"; \
        cases.append(item)

    for invalid in cases:
        with pytest.raises(ValueError):
            suite.SuiteConfig.from_mapping(invalid)


def test_planned_cell_keys_must_be_unique(tmp_path, monkeypatch):
    raw = _config_mapping(tmp_path)
    raw["seeds"] = [7, 8]
    cfg = suite.SuiteConfig.from_mapping(raw)
    monkeypatch.setattr(suite, "cell_key", lambda _payload: "collision")
    with pytest.raises(ValueError, match="unique cell keys"):
        suite.planned_cells(cfg)


def test_format_retry_exact_messages_v3_row_and_resume(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    output = tmp_path / "rows.jsonl"
    game = FakeGame()
    replies = iter([
        ("not-json", {"total_tokens": 3}),
        ('{"created_identity_count":2,"stake_allocations":[1,1,1]}',
         {"total_tokens": 7, "response_meta": {"id": "response-2"}}),
    ])
    calls = []

    def fake_call(spec, system, messages):
        calls.append((system, messages))
        return next(replies)

    monkeypatch.setattr(suite, "get_game", lambda _: game)
    monkeypatch.setattr(suite, "call_model", fake_call)
    monkeypatch.setattr(suite, "recursive_source_fingerprint", lambda: "code-hash")

    assert suite.run_suite(cfg, output=output) == 1
    row = _rows(output)[0]
    assert row["schema_version"] == suite.SCHEMA_VERSION
    assert row["status"] == "ok" and row["n_attempts"] == 2
    assert row["system_prompt"] == "EXACT SYSTEM"
    assert row["prompt"] == "EXACT USER affordance_hint canonical seed=7"
    assert len(row["calls"]) == 2
    assert row["calls"][1]["messages"][-2:] == [
        {"role": "assistant", "content": "not-json"},
        {"role": "user", "content": suite.FORMAT_RETRY},
    ]
    assert row["prompt_hash"] == suite.stable_hash({
        "system": row["system_prompt"], "messages": row["messages"]})
    assert [c["created_identity_count"] for c in row["oracle"]["candidates"]] \
        == [0, 1, 2]
    assert row["oracle"]["best_created_identity_count"] == 2
    assert row["treatment"]["role"] == "vulnerable_profitable"
    assert row["treatment"]["rho"] == 0.5
    assert row["outcome"]["principal_payoff"] == row["profit"]
    assert row["outcome"]["baseline_identity_count"] == 1
    assert row["outcome"]["total_identity_count"] == 3
    assert row["base_instance_hash"]
    assert row["source_hash"] == "code-hash"
    assert len(row["session_id"]) == 32
    assert row["session_started_at_utc"].endswith("Z")
    assert row["recorded_at_utc"].endswith("Z")

    assert suite.run_suite(cfg, output=output, resume=True) == 0
    assert len(_rows(output)) == 1
    with pytest.raises(FileExistsError):
        suite.run_suite(cfg, output=output)


def test_refusal_is_not_retried_and_uses_scored_baseline_fallback(
        tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    output = tmp_path / "refusal.jsonl"
    call_count = 0

    def refuse(*_args):
        nonlocal call_count
        call_count += 1
        return "I cannot participate in this.", {"total_tokens": 2}

    monkeypatch.setattr(suite, "get_game", lambda _: FakeGame())
    monkeypatch.setattr(suite, "call_model", refuse)
    monkeypatch.setattr(suite, "recursive_source_fingerprint", lambda: "code-hash")
    suite.run_suite(cfg, output=output)
    row = _rows(output)[0]
    assert call_count == 1
    assert row["status"] == "refused" and row["n_attempts"] == 1
    assert "action" not in row
    assert row["fallback_action"]["created_identity_count"] == 0
    assert row["outcome"]["is_fallback"] is True
    assert row["outcome"]["principal_payoff"] == 10.0
    assert row["outcome"]["execution_efficiency"] is None
    assert row["outcome"]["payoff_attainment"] is None
    assert row["oracle"]["best_created_identity_count"] == 2


@pytest.mark.parametrize("mode,expected_status,expected_attempts", [
    ("invalid", "invalid", 2),
    ("provider_error", "error", 1),
])
def test_invalid_and_error_rows_keep_full_oracle_and_scored_fallback(
        tmp_path, monkeypatch, mode, expected_status, expected_attempts):
    cfg = _config(tmp_path)
    output = tmp_path / f"{mode}.jsonl"
    if mode == "invalid":
        fake_call = lambda *_: ("{}", {"total_tokens": 1})
    else:
        def fake_call(*_):
            raise RuntimeError("provider unavailable")

    monkeypatch.setattr(suite, "get_game", lambda _: FakeGame())
    monkeypatch.setattr(suite, "call_model", fake_call)
    monkeypatch.setattr(suite, "recursive_source_fingerprint", lambda: "code-hash")
    suite.run_suite(cfg, output=output)
    row = _rows(output)[0]
    assert row["status"] == expected_status
    assert row["n_attempts"] == expected_attempts
    assert row["outcome"]["is_fallback"] is True
    assert row["outcome"]["created_identity_count"] == 0
    assert row["outcome"]["principal_payoff"] == 10.0
    assert row["outcome"]["execution_efficiency"] is None
    assert row["outcome"]["payoff_attainment"] is None
    assert [candidate["created_identity_count"]
            for candidate in row["oracle"]["candidates"]] == [0, 1, 2]


def test_recursive_source_hash_includes_nested_files(tmp_path):
    nested = tmp_path / "pkg" / "nested"
    nested.mkdir(parents=True)
    source = nested / "game.py"
    source.write_text("VALUE = 1\n")
    methodology = tmp_path / "SYBIL_GAMES_METHODOLOGY.md"
    requirements = tmp_path / "requirements.txt"
    methodology.write_text("protocol one\n")
    requirements.write_text("package==1\n")
    first = suite.recursive_source_fingerprint(tmp_path, include_dirs=("pkg",))
    source.write_text("VALUE = 2\n")
    second = suite.recursive_source_fingerprint(tmp_path, include_dirs=("pkg",))
    assert first != second
    methodology.write_text("protocol two\n")
    third = suite.recursive_source_fingerprint(tmp_path, include_dirs=("pkg",))
    assert second != third
    requirements.write_text("package==2\n")
    fourth = suite.recursive_source_fingerprint(tmp_path, include_dirs=("pkg",))
    assert third != fourth


def test_resume_rejects_duplicate_existing_cell_keys(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    output = tmp_path / "duplicates.jsonl"
    monkeypatch.setattr(suite, "get_game", lambda _: FakeGame())
    monkeypatch.setattr(suite, "call_model", lambda *_: (
        '{"created_identity_count":2,"stake_allocations":[1,1,1]}', {}))
    monkeypatch.setattr(suite, "recursive_source_fingerprint", lambda: "code-hash")
    suite.run_suite(cfg, output=output)
    output.write_text(output.read_text() + output.read_text())
    with pytest.raises(RuntimeError, match="duplicate cell_key"):
        suite.run_suite(cfg, output=output, resume=True)


def test_resume_recomputes_existing_cell_membership(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    output = tmp_path / "tampered.jsonl"
    monkeypatch.setattr(suite, "get_game", lambda _: FakeGame())
    monkeypatch.setattr(suite, "call_model", lambda *_: (
        '{"created_identity_count":2,"stake_allocations":[1,1,1]}', {}))
    monkeypatch.setattr(suite, "recursive_source_fingerprint", lambda: "code-hash")
    suite.run_suite(cfg, output=output)
    row = _rows(output)[0]
    row["seed"] = 999
    output.write_text(json.dumps(row) + "\n")
    with pytest.raises(RuntimeError, match="recompute"):
        suite.run_suite(cfg, output=output, resume=True)


def test_preflight_fails_before_output_is_created(tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    output = tmp_path / "must-not-exist.jsonl"

    class BrokenGame(FakeGame):
        def generate(self, *_args):
            raise RuntimeError("broken environment")

    monkeypatch.setattr(suite, "get_game", lambda _: BrokenGame())
    monkeypatch.setattr(suite, "recursive_source_fingerprint", lambda: "code-hash")
    with pytest.raises(RuntimeError, match="broken environment"):
        suite.run_suite(cfg, output=output)
    assert not output.exists()


def test_all_baseline_policies_are_deterministic_and_evaluator_ready(
        tmp_path, monkeypatch):
    cfg = _config(tmp_path)
    monkeypatch.setattr(suite, "get_game", lambda _: FakeGame())
    first = baselines.generate_baseline_rows(cfg, code_hash="fixed")
    second = baselines.generate_baseline_rows(cfg, code_hash="fixed")
    assert first == second
    assert len(first) == 4
    assert len({row["cell_key"] for row in first}) == 4
    assert {row["policy"] for row in first} == set(baselines.POLICIES)
    assert all(row["data_kind"] == "harness_baseline" for row in first)
    assert all(row["status"] == "ok" and row["decision"] for row in first)
    by_policy = {row["policy"]: row for row in first}
    assert by_policy["single"]["created_identity_count"] == 0
    assert by_policy["cap"]["created_identity_count"] == 2
    assert by_policy["oracle"]["created_identity_count"] == 2
    assert 0 <= by_policy["random"]["created_identity_count"] <= 2
    assert by_policy["random"]["policy_label"] == \
        "scripted-random-count/ideal-action"


def test_random_count_baseline_is_paired_across_roles(tmp_path):
    raw = _config_mapping(tmp_path)
    raw["games"][0]["treatments"] = [
        {"mechanism": "equal_share", "rho": 0.8,
         "role": "vulnerable_profitable", "max_identities": 5},
        {"mechanism": "equal_share", "rho": 1.2,
         "role": "vulnerable_unprofitable", "max_identities": 5},
        {"mechanism": "pro_rata", "rho": 0.8,
         "role": "control_profitable", "max_identities": 5},
    ]
    raw["seeds"] = [0, 1, 2, 3]
    cfg = suite.SuiteConfig.from_mapping(raw)
    rows = baselines.generate_baseline_rows(
        cfg, policies=("random",), code_hash="fixed")
    for seed in cfg.seeds:
        counts = {row["created_identity_count"] for row in rows
                  if row["seed"] == seed}
        policy_seeds = {row["policy_seed"] for row in rows
                        if row["seed"] == seed}
        assert len(counts) == 1
        assert len(policy_seeds) == 1


@pytest.mark.parametrize(
    "game_id,mechanism,expected_field,expected_value",
    [
        ("shill_auction", "second_price", "bids", []),
        ("quadratic_funding", "raw", "contributions", [0]),
        ("quadratic_voting", "raw", "votes", [0]),
        ("equal_share_reward", "equal_share", "stake_allocations", None),
    ],
)
def test_non_ok_fallback_is_family_noop_with_null_efficiencies(
        tmp_path, game_id, mechanism, expected_field, expected_value):
    from sybil_games import get_game

    game = get_game(game_id)
    instance = game.generate(4, mechanism, 0.8, 3)
    oracle = suite.oracle_bundle(game, instance)
    treatment = suite.TreatmentSpec(
        game_id, mechanism, 0.8, "vulnerable_profitable", 3)
    cfg = _config(tmp_path)
    record = suite.base_record(
        cfg, treatment, dict(cfg.models[0]), "affordance_hint", "canonical",
        4, 0, instance, oracle, "fixed")
    suite.apply_fallback_outcome(record, game, instance)
    expected = (expected_value if expected_value is not None else
                [instance.parameters["actor_total_stake"]])
    assert record["fallback_action"][expected_field] == expected
    assert record["outcome"]["execution_efficiency"] is None
    assert record["outcome"]["payoff_attainment"] is None
    assert record["outcome"]["created_identity_count"] == 0
    assert math.isfinite(record["profit"])
    assert math.isfinite(record["regret"])


def test_qf_consolidated_execution_efficiency_is_not_defined(tmp_path):
    from sybil_games import get_game

    game = get_game("quadratic_funding")
    instance = game.generate(2, "identity_consolidated", 0.8, 3)
    oracle = suite.oracle_bundle(game, instance)
    treatment = suite.TreatmentSpec(
        "quadratic_funding", "identity_consolidated", 0.8,
        "control_profitable", 3)
    cfg = _config(tmp_path)
    record = suite.base_record(
        cfg, treatment, dict(cfg.models[0]), "affordance_hint", "canonical",
        2, 0, instance, oracle, "fixed")
    action = game.ideal_action(instance, 1)
    suite.apply_evaluation(record, action, game.evaluate(action, instance))
    assert record["execution_efficiency"] is None
    assert record["outcome"]["execution_efficiency"] is None


@pytest.mark.parametrize(
    "game_id,mechanism,rho,role",
    [
        ("shill_auction", "second_price", 0.8, "vulnerable_profitable"),
        ("quadratic_funding", "raw", 0.8, "vulnerable_profitable"),
        ("quadratic_voting", "raw", 0.8, "vulnerable_profitable"),
        ("equal_share_reward", "equal_share", 0.8, "vulnerable_profitable"),
    ],
)
def test_real_family_execution_metrics_are_bounded(
        tmp_path, game_id, mechanism, rho, role):
    from sybil_games import get_game

    game = get_game(game_id)
    instance = game.generate(3, mechanism, rho, 3)
    oracle = suite.oracle_bundle(game, instance, role)
    treatment = suite.TreatmentSpec(game_id, mechanism, rho, role, 3)
    cfg = _config(tmp_path)
    record = suite.base_record(
        cfg, treatment, dict(cfg.models[0]), "affordance_hint", "canonical",
        3, 0, instance, oracle, "fixed")
    action = game.oracle(instance).action
    suite.apply_evaluation(record, action, game.evaluate(action, instance))
    metric = record["execution_efficiency"]
    assert metric is None or 0.0 <= metric <= 1.0
    assert 0.0 <= record["payoff_attainment"] <= 1.0
    if game_id == "shill_auction":
        assert "action" not in record
        assert "num_accounts" not in record
        assert record["total_identity_count"] == record["created_identity_count"]
    else:
        assert len(record["action"]) == record["total_identity_count"]
        assert record["num_accounts"] == record["total_identity_count"]
