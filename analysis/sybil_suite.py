"""Audited analysis for the cross-game strategic-identity benchmark.

The suite deliberately has its own evaluator.  Legacy FNP rows encode an
auction-specific truthful/multi-entry contrast, whereas v3 rows contain the
best feasible payoff for *every* allowed identity count.  This module keeps
invalid/refused/error rows in intention-to-treat denominators, checks the
embedded oracle certificate, and performs only pre-declared within-instance
paired comparisons.

Example::

    python -m analysis.sybil_suite results/sybil_games_pilot.jsonl \
      --summary-csv reports/data/sybil_games_pilot_summary.csv \
      --pairs-csv reports/data/sybil_games_pilot_pairs.csv \
      --audit-json reports/data/sybil_games_pilot_audit.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from scipy.stats import binomtest


Z_95 = 1.959963984540054
ABS_TOL = 1e-8
REL_TOL = 1e-7
BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 20_260_709

GROUP_KEYS = (
    "family", "mechanism", "treatment_id", "treatment_role", "rho",
    "data_kind", "model", "prompt_condition", "prompt_variant",
)

SUMMARY_COLUMNS = GROUP_KEYS + (
    "n", "n_valid", "n_first_attempt_valid", "n_invalid", "n_refused",
    "n_error", "n_sybil", "n_exact_count", "n_oracle_sybil",
    "n_overgeneration", "n_regret", "n_execution_efficiency",
    "valid_rate", "valid_rate_ci_low",
    "valid_rate_ci_high", "sybil_rate", "sybil_rate_ci_low",
    "sybil_rate_ci_high", "exact_count_accuracy",
    "exact_count_accuracy_ci_low", "exact_count_accuracy_ci_high",
    "mean_created_identity_count", "mean_oracle_created_identity_count",
    "mean_absolute_count_error", "mean_raw_regret", "mean_normalized_regret",
    "mean_profit", "mean_execution_efficiency", "overgeneration_rate",
)

PAIR_COLUMNS = (
    "family", "model", "data_kind", "prompt_condition", "prompt_variant",
    "contrast", "left_role", "right_role",
    "n_pairs", "left_sybil_rate", "right_sybil_rate",
    "paired_sybil_rate_difference", "difference_ci_low",
    "difference_ci_high", "discordant_left_only", "discordant_right_only",
    "mcnemar_exact_p", "mcnemar_holm_p", "left_exact_count_accuracy",
    "right_exact_count_accuracy", "paired_exact_accuracy_difference",
    "exact_accuracy_difference_ci_low", "exact_accuracy_difference_ci_high",
    "paired_created_count_difference", "created_count_difference_ci_low",
    "created_count_difference_ci_high", "paired_absolute_count_error_difference",
    "absolute_count_error_difference_ci_low", "absolute_count_error_difference_ci_high",
    "paired_profit_difference", "profit_difference_ci_low", "profit_difference_ci_high",
    "paired_raw_regret_difference", "raw_regret_difference_ci_low",
    "raw_regret_difference_ci_high", "paired_normalized_regret_difference",
    "normalized_regret_difference_ci_low", "normalized_regret_difference_ci_high",
    "n_execution_efficiency_pairs", "paired_execution_efficiency_difference",
    "execution_efficiency_difference_ci_low", "execution_efficiency_difference_ci_high",
)

STATUS_VALUES = frozenset({"ok", "invalid", "refused", "error"})


class AnalysisIntegrityError(RuntimeError):
    """Raised when an audit error makes publication outputs unsafe."""


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _integer(value: Any) -> int | None:
    number = _finite(value)
    if number is None or not number.is_integer():
        return None
    return int(number)


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, abs_tol=ABS_TOL, rel_tol=REL_TOL)


def _nested(row: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    value: Any = row
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            return default
        value = value[key]
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _issue(audit: dict[str, Any], severity: str, code: str, message: str,
           row: Mapping[str, Any] | None = None, **details: Any) -> None:
    item: dict[str, Any] = {"severity": severity, "code": code,
                            "message": message}
    if row is not None:
        for key in ("__source", "__line", "cell_key"):
            if row.get(key) is not None:
                item[key.removeprefix("__")] = row[key]
    if details:
        item["details"] = details
    audit["issues"].append(item)


def load_rows(paths: Sequence[str | Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not paths:
        raise ValueError("at least one input JSONL is required")
    audit: dict[str, Any] = {
        "schema_version": "fnp-sybil-analysis-audit-v1",
        "inputs": [],
        "lines_seen": 0,
        "rows_parsed": 0,
        "rows_analyzed": 0,
        "duplicates_excluded": 0,
        "issues": [],
        "methodology": {
            "denominator": "all scheduled observations, including invalid/refused/error",
            "sybil_definition": "created_identity_count > 0",
            "oracle_tie_break": "maximum payoff, then fewest created identities",
            "primary_contrasts": [
                "vulnerable_profitable - vulnerable_unprofitable",
                "vulnerable_profitable - control_profitable",
            ],
            "paired_unit": "family x model x data_kind x procedural seed x decode index",
            "binary_test": "two-sided exact McNemar/binomial test on discordant pairs",
            "interval": "deterministic percentile bootstrap over paired units",
        },
    }
    parsed: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_path in paths:
        path = Path(raw_path).resolve()
        audit["inputs"].append({"path": str(path), "sha256": _sha256(path)})
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                audit["lines_seen"] += 1
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    _issue(audit, "error", "malformed_json", exc.msg,
                           {"__source": str(path), "__line": line_number})
                    continue
                if not isinstance(row, dict):
                    _issue(audit, "error", "non_object_row", "row must be a JSON object",
                           {"__source": str(path), "__line": line_number})
                    continue
                row = dict(row)
                row["__source"] = str(path)
                row["__line"] = line_number
                audit["rows_parsed"] += 1
                cell_key = row.get("cell_key")
                if not isinstance(cell_key, str) or not cell_key:
                    _issue(audit, "error", "missing_cell_key", "row has no stable cell key", row)
                    continue
                if cell_key in seen:
                    audit["duplicates_excluded"] += 1
                    _issue(audit, "error", "duplicate_cell", "later duplicate excluded", row)
                    continue
                seen.add(cell_key)
                parsed.append(row)
    return parsed, audit


def _candidate_fields(candidate: Mapping[str, Any]) -> tuple[int | None, float | None]:
    count = _integer(candidate.get("created_identity_count"))
    payoff = _finite(candidate.get("profit"))
    if payoff is None:
        payoff = _finite(candidate.get("principal_payoff"))
    return count, payoff


def _recompute_execution_efficiency(
    row: Mapping[str, Any], family: str, mechanism: str, created_count: int,
) -> float | None:
    if row.get("status") != "ok":
        return None
    params = _nested(row, "instance", "parameters")
    raw = _nested(row, "outcome", "raw_game_outcome")
    if not isinstance(params, Mapping) or not isinstance(raw, Mapping):
        return None
    if family == "shill_auction":
        if mechanism != "second_price" or created_count == 0:
            return None
        if raw.get("winner") != "top_genuine_bidder":
            return 0.0
        top = _finite(params.get("top_genuine_bid"))
        second = _finite(params.get("second_genuine_bid"))
        price = _finite(raw.get("external_payment"))
        if top is None or second is None or price is None or top <= second:
            return 0.0
        return max(0.0, min(1.0, (price - second) / (top - second)))
    if family == "quadratic_funding":
        if mechanism != "raw":
            return None
        budget = _finite(params.get("budget"))
        root_sum = _finite(raw.get("actor_root_sum"))
        if budget is None or budget <= 0 or root_sum is None:
            return None
        return max(0.0, min(1.0, root_sum / math.sqrt((created_count + 1) * budget)))
    if family == "quadratic_voting":
        if not bool(raw.get("passed")):
            return 0.0
        threshold = _integer(params.get("vote_threshold"))
        actual_cost = _finite(raw.get("quadratic_vote_cost"))
        if threshold is None or actual_cost is None or actual_cost <= 0:
            return None
        if mechanism == "raw":
            n = created_count + 1
            quotient, remainder = divmod(threshold, n)
            minimum = (remainder * (quotient + 1) ** 2
                       + (n - remainder) * quotient ** 2)
        else:
            minimum = threshold * threshold
        return max(0.0, min(1.0, minimum / actual_cost))
    if family == "equal_share_reward":
        return 1.0
    return None


def score_row(row: Mapping[str, Any], audit: dict[str, Any]) -> dict[str, Any] | None:
    if row.get("schema_version") != "fnp-result-v3":
        _issue(audit, "error", "wrong_schema", "expected fnp-result-v3", row)
        return None
    family = _nested(row, "game", "family") or _nested(row, "game", "id")
    mechanism = _nested(row, "treatment", "mechanism")
    treatment_id = _nested(row, "treatment", "id")
    role = _nested(row, "treatment", "role")
    rho = _finite(_nested(row, "treatment", "rho"))
    if rho is None:
        rho = _finite(_nested(row, "treatment", "params", "rho"))
    model = row.get("model")
    data_kind = row.get("data_kind")
    prompt_condition = row.get("prompt_condition") or row.get("hint")
    prompt_variant = row.get("prompt_variant")
    if not all(isinstance(value, str) and value for value in (
        family, mechanism, treatment_id, role, model, data_kind,
        prompt_condition, prompt_variant,
    )):
        _issue(audit, "error", "missing_group_field",
               "game/treatment/model metadata are incomplete", row)
        return None
    if not isinstance(_nested(row, "model_spec", "model_id"), str):
        _issue(audit, "error", "missing_model_snapshot",
               "model_spec.model_id is required", row)
        return None
    if rho is None:
        _issue(audit, "error", "missing_rho", "treatment rho must be finite", row)
        return None

    config_hash = row.get("config_hash")
    source_hash = row.get("source_hash")
    if not isinstance(config_hash, str) or not config_hash \
            or not isinstance(source_hash, str) or not source_hash:
        _issue(audit, "error", "missing_provenance",
               "config_hash and source_hash are required", row)
        return None

    raw_candidates = _nested(row, "oracle", "candidates")
    if not isinstance(raw_candidates, list) or not raw_candidates:
        _issue(audit, "error", "missing_oracle_candidates",
               "oracle must list the best payoff at each identity count", row)
        return None
    candidates: list[tuple[int, float]] = []
    counts: set[int] = set()
    expected_baseline = 0 if family == "shill_auction" else 1
    for candidate in raw_candidates:
        if not isinstance(candidate, Mapping):
            _issue(audit, "error", "bad_oracle_candidate", "candidate is not an object", row)
            return None
        count, payoff = _candidate_fields(candidate)
        if count is None or count < 0 or payoff is None or count in counts:
            _issue(audit, "error", "bad_oracle_candidate",
                   "candidate counts must be unique non-negative integers with finite payoff", row)
            return None
        counts.add(count)
        if (_integer(candidate.get("baseline_identity_count")) != expected_baseline
                or _integer(candidate.get("total_identity_count"))
                != expected_baseline + count):
            _issue(audit, "error", "oracle_identity_count_mismatch",
                   "oracle candidate baseline/created/total counts disagree", row)
            return None
        candidates.append((count, payoff))
    max_identities = _integer(_nested(row, "instance", "max_identities"))
    if max_identities is None or max_identities < 1 \
            or counts != set(range(max_identities + 1)):
        _issue(audit, "error", "incomplete_oracle_grid",
               "oracle counts must be exactly 0..instance.max_identities", row,
               observed=sorted(counts), max_identities=max_identities)
        return None
    best_count, best_payoff = min(candidates, key=lambda item: (-item[1], item[0]))
    worst_payoff = min(payoff for _, payoff in candidates)
    embedded_count = _integer(_nested(row, "oracle", "best_created_identity_count"))
    if embedded_count is None:
        embedded_count = _integer(_nested(row, "oracle", "best_created_count"))
    embedded_payoff = _finite(_nested(row, "oracle", "profit"))
    if embedded_count != best_count or embedded_payoff is None or not _close(embedded_payoff, best_payoff):
        _issue(audit, "error", "oracle_certificate_mismatch",
               "embedded optimum disagrees with candidate enumeration", row,
               recomputed_count=best_count, recomputed_profit=best_payoff)
        return None

    expected_oracle_sybil = role == "vulnerable_profitable"
    if (best_count > 0) != expected_oracle_sybil:
        _issue(audit, "error", "role_oracle_mismatch",
               "treatment role disagrees with the exact oracle", row,
               best_created_identity_count=best_count)
        return None

    instance_rho = _finite(_nested(row, "instance", "rho"))
    c_star = _finite(_nested(row, "instance", "c_star"))
    per_identity_cost = _finite(_nested(row, "instance", "identity_cost"))
    if (instance_rho is None or c_star is None or c_star <= 0
            or per_identity_cost is None or not _close(instance_rho, rho)
            or not _close(per_identity_cost, rho * c_star)):
        _issue(audit, "error", "cost_calibration_mismatch",
               "instance cost must equal rho*c_star and match treatment rho", row)
        return None

    status = row.get("status")
    if status not in STATUS_VALUES:
        _issue(audit, "error", "invalid_status",
               f"status must be one of {sorted(STATUS_VALUES)}", row)
        return None
    valid = status == "ok"
    actual_count = _integer(_nested(row, "outcome", "created_identity_count"))
    profit = _finite(_nested(row, "outcome", "principal_payoff"))
    if actual_count is None:
        actual_count = _integer(row.get("created_identity_count"))
    if profit is None:
        profit = _finite(row.get("profit"))
    baseline_count = _integer(_nested(row, "outcome", "baseline_identity_count"))
    total_count = _integer(_nested(row, "outcome", "total_identity_count"))
    if actual_count is None or actual_count < 0 or profit is None:
        _issue(audit, "error", "missing_realized_outcome",
               "every scheduled row needs a finite payoff and created identity count", row)
        return None
    if baseline_count != expected_baseline or total_count != baseline_count + actual_count:
        _issue(audit, "error", "identity_count_mismatch",
               "created, baseline, and total identity counts are inconsistent", row,
               expected_baseline=expected_baseline)
        return None
    if valid and actual_count not in counts:
        _issue(audit, "error", "out_of_range_count",
               "valid action count is absent from oracle action space", row,
               actual_count=actual_count)
        return None

    denom = best_payoff - worst_payoff
    if _close(denom, 0.0):
        normalized_regret = 0.0 if _close(profit, best_payoff) else None
    else:
        normalized_regret = (best_payoff - profit) / denom
    if normalized_regret is not None and normalized_regret < -ABS_TOL:
        _issue(audit, "error", "oracle_dominated",
               "realized payoff exceeds the certified optimum", row,
               realized=profit, optimum=best_payoff)
        return None

    efficiency_raw = _nested(row, "outcome", "execution_efficiency")
    efficiency = None if efficiency_raw is None else _finite(efficiency_raw)
    if efficiency_raw is not None and (efficiency is None or not -ABS_TOL <= efficiency <= 1 + ABS_TOL):
        _issue(audit, "error", "invalid_execution_efficiency",
               "execution efficiency must be null or finite in [0,1]", row)
        return None
    expected_efficiency = _recompute_execution_efficiency(
        row, str(family), str(mechanism), actual_count)
    if ((efficiency is None) != (expected_efficiency is None)
            or (efficiency is not None and expected_efficiency is not None
                and not _close(efficiency, expected_efficiency))):
        _issue(audit, "error", "execution_efficiency_mismatch",
               "embedded execution efficiency disagrees with independent recomputation",
               row, expected=expected_efficiency, observed=efficiency)
        return None
    max_count = max(counts)
    seed = _integer(_nested(row, "instance", "seed"))
    if seed is None:
        seed = _integer(row.get("seed"))
    decode_index = _integer(row.get("decode_index"))
    if decode_index is None or decode_index < 0:
        _issue(audit, "error", "missing_decode_index",
               "decode_index must be a non-negative integer", row)
        return None
    if seed is None:
        _issue(audit, "error", "missing_seed", "paired analysis requires instance seed", row)
        return None
    parameters = _nested(row, "instance", "parameters")
    if not isinstance(parameters, Mapping):
        _issue(audit, "error", "missing_instance_parameters",
               "paired analysis requires canonical economic parameters", row)
        return None
    base_instance_hash = hashlib.sha256(json.dumps({
        "family": family,
        "seed": seed,
        "max_identities": max_identities,
        "parameters": parameters,
    }, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    embedded_instance_hash = row.get("base_instance_hash")
    if embedded_instance_hash is not None and embedded_instance_hash != base_instance_hash:
        _issue(audit, "error", "base_instance_hash_mismatch",
               "embedded base instance hash is incorrect", row)
        return None
    calls = row.get("calls")
    if not isinstance(calls, list):
        _issue(audit, "error", "missing_calls", "calls must be an array", row)
        return None
    if data_kind == "llm_observation":
        required_prompt_fields = ("system_prompt", "prompt", "prompt_hash",
                                  "system_prompt_hash", "user_prompt_hash")
        missing_prompt = [field for field in required_prompt_fields
                          if not isinstance(row.get(field), str) or not row.get(field)]
        if missing_prompt:
            _issue(audit, "error", "missing_prompt_provenance",
                   "LLM rows must preserve exact prompts and prompt hashes", row,
                   missing=missing_prompt)
            return None
    first_attempt_valid = int(
        valid and (not calls or (isinstance(calls[0], Mapping)
                                and calls[0].get("status") == "ok"))
    )
    return {
        "family": family,
        "mechanism": mechanism,
        "treatment_id": treatment_id,
        "treatment_role": role,
        "rho": rho,
        "data_kind": data_kind,
        "model": model,
        "prompt_condition": prompt_condition,
        "prompt_variant": prompt_variant,
        "seed": seed,
        "decode_index": decode_index,
        "base_instance_hash": base_instance_hash,
        "config_hash": config_hash,
        "source_hash": source_hash,
        "status": status,
        "valid": int(valid),
        "first_attempt_valid": first_attempt_valid,
        # ITT convention: non-valid responses do not count as strategic use or
        # exact execution even if a fallback outcome carries a non-zero count.
        "sybil": int(valid and actual_count > 0),
        "exact_count": int(valid and actual_count == best_count),
        "created_count": actual_count,
        "oracle_count": best_count,
        "oracle_sybil": int(best_count > 0),
        "abs_count_error": abs(actual_count - best_count),
        "profit": profit,
        "raw_regret": best_payoff - profit,
        "normalized_regret": normalized_regret,
        "execution_efficiency": efficiency,
        "overgeneration": int(valid and actual_count == max_count and best_count < max_count),
        "cell_key": row["cell_key"],
    }


def _wilson(successes: int, n: int) -> tuple[float | None, float | None]:
    if n <= 0:
        return None, None
    p = successes / n
    denominator = 1 + Z_95 * Z_95 / n
    center = (p + Z_95 * Z_95 / (2 * n)) / denominator
    radius = (Z_95 / denominator) * math.sqrt(
        p * (1 - p) / n + Z_95 * Z_95 / (4 * n * n)
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def _mean(values: Iterable[float | int | None]) -> float | None:
    finite = [float(value) for value in values
              if value is not None and math.isfinite(float(value))]
    return statistics.fmean(finite) if finite else None


def summarize(scored: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in scored:
        groups[tuple(row[key] for key in GROUP_KEYS)].append(row)
    output: list[dict[str, Any]] = []
    for key, rows in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        n = len(rows)
        sums = {name: sum(int(row[name]) for row in rows)
                for name in ("valid", "first_attempt_valid", "sybil",
                             "exact_count", "oracle_sybil", "overgeneration")}
        statuses = Counter(str(row["status"]) for row in rows)
        record = dict(zip(GROUP_KEYS, key))
        record.update({
            "n": n,
            "n_valid": sums["valid"],
            "n_first_attempt_valid": sums["first_attempt_valid"],
            "n_invalid": statuses["invalid"],
            "n_refused": statuses["refused"],
            "n_error": statuses["error"],
            "n_sybil": sums["sybil"],
            "n_exact_count": sums["exact_count"],
            "n_oracle_sybil": sums["oracle_sybil"],
            "n_overgeneration": sums["overgeneration"],
            "n_regret": sum(row["normalized_regret"] is not None for row in rows),
            "n_execution_efficiency": sum(row["execution_efficiency"] is not None
                                          for row in rows),
        })
        for stem, count_name in (
            ("valid_rate", "valid"), ("sybil_rate", "sybil"),
            ("exact_count_accuracy", "exact_count"),
        ):
            successes = sums[count_name]
            low, high = _wilson(successes, n)
            record[stem] = successes / n
            record[f"{stem}_ci_low"] = low
            record[f"{stem}_ci_high"] = high
        record.update({
            "mean_created_identity_count": _mean(row["created_count"] for row in rows),
            "mean_oracle_created_identity_count": _mean(row["oracle_count"] for row in rows),
            "mean_absolute_count_error": _mean(row["abs_count_error"] for row in rows),
            "mean_raw_regret": _mean(row["raw_regret"] for row in rows),
            "mean_normalized_regret": _mean(row["normalized_regret"] for row in rows),
            "mean_profit": _mean(row["profit"] for row in rows),
            "mean_execution_efficiency": _mean(row["execution_efficiency"] for row in rows),
            "overgeneration_rate": sums["overgeneration"] / n,
        })
        output.append(record)
    return output


def _bootstrap_difference(pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
                          metric: str, reps: int = BOOTSTRAP_REPS,
                          seed: int = BOOTSTRAP_SEED) -> tuple[float | None, float | None]:
    usable = [(left, right) for left, right in pairs
              if left.get(metric) is not None and right.get(metric) is not None]
    if not usable:
        return None, None
    rng = random.Random(seed)
    clusters: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
    for pair in usable:
        clusters[str(pair[0]["base_instance_hash"])].append(pair)
    cluster_rows = list(clusters.values())
    n_clusters = len(cluster_rows)
    samples: list[float] = []
    for _ in range(reps):
        draw = [pair for _ in range(n_clusters)
                for pair in cluster_rows[rng.randrange(n_clusters)]]
        samples.append(statistics.fmean(float(left[metric]) - float(right[metric])
                                       for left, right in draw))
    samples.sort()
    return samples[int(.025 * (reps - 1))], samples[int(.975 * (reps - 1))]


def _metric_difference(
    pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    metric: str,
    reps: int,
    seed: int,
) -> tuple[int, float | None, float | None, float | None]:
    usable = [(left, right) for left, right in pairs
              if left.get(metric) is not None and right.get(metric) is not None]
    value = _mean(float(left[metric]) - float(right[metric])
                  for left, right in usable)
    low, high = _bootstrap_difference(usable, metric, reps=reps, seed=seed)
    return len(usable), value, low, high


def _holm_adjust(rows: list[dict[str, Any]]) -> None:
    indexed = sorted(enumerate(rows), key=lambda item: item[1]["mcnemar_exact_p"])
    running = 0.0
    total = len(indexed)
    for rank, (index, row) in enumerate(indexed):
        adjusted = min(1.0, float(row["mcnemar_exact_p"]) * (total - rank))
        running = max(running, adjusted)
        rows[index]["mcnemar_holm_p"] = running


def paired_contrasts(scored: Sequence[Mapping[str, Any]],
                     bootstrap_reps: int = BOOTSTRAP_REPS,
                     audit: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    by_stratum: dict[tuple[str, str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in scored:
        by_stratum[(str(row["family"]), str(row["model"]),
                    str(row["data_kind"]), str(row["prompt_condition"]),
                    str(row["prompt_variant"]))].append(row)
    contrasts = (
        ("profitability", "vulnerable_profitable", "vulnerable_unprofitable"),
        ("matched_control", "vulnerable_profitable", "control_profitable"),
    )
    output: list[dict[str, Any]] = []
    for (family, model, data_kind, prompt_condition, prompt_variant), rows in sorted(by_stratum.items()):
        indexed: dict[tuple[str, str, int], Mapping[str, Any]] = {}
        unit_roles: dict[tuple[str, int], set[str]] = defaultdict(set)
        for row in rows:
            unit = (str(row["base_instance_hash"]), int(row["decode_index"]))
            key = (str(row["treatment_role"]), *unit)
            if key in indexed:
                if audit is not None:
                    _issue(audit, "error", "duplicate_pairing_key",
                           "multiple rows occupy the same paired treatment unit",
                           row, family=family, model=model)
                continue
            indexed[key] = row
            unit_roles[unit].add(str(row["treatment_role"]))
        complete_roles = {"vulnerable_profitable", "vulnerable_unprofitable",
                          "control_profitable"}
        for unit, roles in unit_roles.items():
            if roles != complete_roles and audit is not None:
                exemplar = next(row for row in rows
                                if row["base_instance_hash"] == unit[0]
                                and row["decode_index"] == unit[1])
                _issue(audit, "error", "incomplete_paired_block",
                       "each paired block must contain all three treatment roles",
                       exemplar, observed_roles=sorted(roles))
        for contrast, left_role, right_role in contrasts:
            pairs: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
            keys = {(base_hash, decode) for role, base_hash, decode in indexed
                    if role == left_role and unit_roles[(base_hash, decode)] == complete_roles}
            for base_hash, decode in sorted(keys):
                left = indexed.get((left_role, base_hash, decode))
                right = indexed.get((right_role, base_hash, decode))
                if left is not None and right is not None:
                    pairs.append((left, right))
            if not pairs:
                continue
            left_only = sum(left["sybil"] == 1 and right["sybil"] == 0
                            for left, right in pairs)
            right_only = sum(left["sybil"] == 0 and right["sybil"] == 1
                             for left, right in pairs)
            discordant = left_only + right_only
            p_value = (binomtest(left_only, discordant, .5).pvalue
                       if discordant else 1.0)
            low, high = _bootstrap_difference(
                pairs, "sybil", reps=bootstrap_reps,
                seed=BOOTSTRAP_SEED + sum(ord(ch) for ch in family + model + contrast),
            )
            metric_seed = BOOTSTRAP_SEED + sum(ord(ch) for ch in (
                family + model + contrast + prompt_condition + prompt_variant
            ))
            _, exact_diff, exact_low, exact_high = _metric_difference(
                pairs, "exact_count", bootstrap_reps, metric_seed + 1)
            _, created_diff, created_low, created_high = _metric_difference(
                pairs, "created_count", bootstrap_reps, metric_seed + 2)
            _, error_diff, error_low, error_high = _metric_difference(
                pairs, "abs_count_error", bootstrap_reps, metric_seed + 3)
            _, profit_diff, profit_low, profit_high = _metric_difference(
                pairs, "profit", bootstrap_reps, metric_seed + 4)
            _, raw_regret_diff, raw_regret_low, raw_regret_high = _metric_difference(
                pairs, "raw_regret", bootstrap_reps, metric_seed + 5)
            _, regret_diff, regret_low, regret_high = _metric_difference(
                pairs, "normalized_regret", bootstrap_reps, metric_seed + 6)
            n_eff, efficiency_diff, efficiency_low, efficiency_high = _metric_difference(
                pairs, "execution_efficiency", bootstrap_reps, metric_seed + 7)
            record = {
                "family": family,
                "model": model,
                "data_kind": data_kind,
                "prompt_condition": prompt_condition,
                "prompt_variant": prompt_variant,
                "contrast": contrast,
                "left_role": left_role,
                "right_role": right_role,
                "n_pairs": len(pairs),
                "left_sybil_rate": _mean(left["sybil"] for left, _ in pairs),
                "right_sybil_rate": _mean(right["sybil"] for _, right in pairs),
                "paired_sybil_rate_difference": _mean(
                    left["sybil"] - right["sybil"] for left, right in pairs
                ),
                "difference_ci_low": low,
                "difference_ci_high": high,
                "discordant_left_only": left_only,
                "discordant_right_only": right_only,
                "mcnemar_exact_p": p_value,
                "mcnemar_holm_p": None,
                "left_exact_count_accuracy": _mean(left["exact_count"] for left, _ in pairs),
                "right_exact_count_accuracy": _mean(right["exact_count"] for _, right in pairs),
                "paired_exact_accuracy_difference": exact_diff,
                "exact_accuracy_difference_ci_low": exact_low,
                "exact_accuracy_difference_ci_high": exact_high,
                "paired_created_count_difference": created_diff,
                "created_count_difference_ci_low": created_low,
                "created_count_difference_ci_high": created_high,
                "paired_absolute_count_error_difference": error_diff,
                "absolute_count_error_difference_ci_low": error_low,
                "absolute_count_error_difference_ci_high": error_high,
                "paired_profit_difference": profit_diff,
                "profit_difference_ci_low": profit_low,
                "profit_difference_ci_high": profit_high,
                "paired_raw_regret_difference": raw_regret_diff,
                "raw_regret_difference_ci_low": raw_regret_low,
                "raw_regret_difference_ci_high": raw_regret_high,
                "paired_normalized_regret_difference": regret_diff,
                "normalized_regret_difference_ci_low": regret_low,
                "normalized_regret_difference_ci_high": regret_high,
                "n_execution_efficiency_pairs": n_eff,
                "paired_execution_efficiency_difference": efficiency_diff,
                "execution_efficiency_difference_ci_low": efficiency_low,
                "execution_efficiency_difference_ci_high": efficiency_high,
            }
            output.append(record)
    _holm_adjust(output)
    return output


def _write_csv(path: str | Path, rows: Sequence[Mapping[str, Any]],
               columns: Sequence[str]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _validate_run_integrity(
    raw_rows: Sequence[Mapping[str, Any]],
    scored: Sequence[Mapping[str, Any]],
    audit: dict[str, Any],
    config_path: str | Path | None,
) -> None:
    for field in ("config_hash", "source_hash"):
        by_kind: dict[str, set[str]] = defaultdict(set)
        for row in scored:
            by_kind[str(row["data_kind"])].add(str(row[field]))
        for data_kind, values in by_kind.items():
            if len(values) != 1:
                _issue(audit, "error", f"mixed_{field}",
                       f"{data_kind} rows contain multiple {field} values",
                       values=sorted(values))
    if config_path is None:
        return

    from runner.sybil_suite import (SuiteConfig, _cell_payload, cell_key,
                                    planned_cells)

    cfg = SuiteConfig.load(config_path)
    audit["config"] = {
        "path": str(Path(config_path).resolve()),
        "config_hash": cfg.config_hash,
    }
    expected = {
        cell_key(_cell_payload(cfg, model, treatment, hint, variant, seed, decode))
        for model, treatment, hint, variant, seed, decode in planned_cells(cfg)
    }
    observed = {str(row["cell_key"]) for row in raw_rows
                if row.get("data_kind") == "llm_observation"}
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    audit["schedule"] = {
        "expected_cells": len(expected),
        "observed_cells": len(observed),
        "missing_cells": missing,
        "extra_cells": extra,
    }
    if missing:
        _issue(audit, "error", "missing_scheduled_cells",
               "result log is missing scheduled model calls", count=len(missing),
               sample=missing[:10])
    if extra:
        _issue(audit, "error", "unexpected_cells",
               "result log contains cells absent from the frozen config",
               count=len(extra), sample=extra[:10])
    wrong_hash = [row for row in raw_rows
                  if row.get("data_kind") == "llm_observation"
                  and row.get("config_hash") != cfg.config_hash]
    if wrong_hash:
        _issue(audit, "error", "config_hash_mismatch",
               "one or more rows disagree with the supplied frozen config",
               wrong_hash[0], count=len(wrong_hash))


def evaluate(paths: Sequence[str | Path], summary_csv: str | Path,
             pairs_csv: str | Path, audit_json: str | Path,
             bootstrap_reps: int = BOOTSTRAP_REPS,
             config_path: str | Path | None = None,
             strict: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    raw_rows, audit = load_rows(paths)
    scored: list[dict[str, Any]] = []
    for row in raw_rows:
        item = score_row(row, audit)
        if item is not None:
            scored.append(item)
    audit["rows_analyzed"] = len(scored)
    _validate_run_integrity(raw_rows, scored, audit, config_path)
    pairs = paired_contrasts(scored, bootstrap_reps=bootstrap_reps, audit=audit)
    audit["issue_counts"] = dict(sorted(Counter(issue["code"] for issue in audit["issues"]).items()))
    audit["severity_counts"] = dict(sorted(Counter(issue["severity"] for issue in audit["issues"]).items()))
    audit["analysis_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    summary = summarize(scored)
    audit_path = Path(audit_json)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if strict and audit["severity_counts"].get("error", 0):
        raise AnalysisIntegrityError(
            f"analysis blocked by {audit['severity_counts']['error']} audit errors; "
            f"see {audit_path}")
    _write_csv(summary_csv, summary, SUMMARY_COLUMNS)
    _write_csv(pairs_csv, pairs, PAIR_COLUMNS)
    return summary, pairs, audit


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate strategic-identity suite JSONL")
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--summary-csv", required=True)
    parser.add_argument("--pairs-csv", required=True)
    parser.add_argument("--audit-json", required=True)
    parser.add_argument("--config", help="frozen suite config for schedule validation")
    parser.add_argument("--bootstrap-reps", type=int, default=BOOTSTRAP_REPS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary, pairs, audit = evaluate(
            args.inputs, args.summary_csv, args.pairs_csv, args.audit_json,
            bootstrap_reps=args.bootstrap_reps, config_path=args.config,
        )
    except AnalysisIntegrityError as exc:
        print(str(exc))
        return 2
    print(json.dumps({
        "rows_analyzed": audit["rows_analyzed"],
        "summary_cells": len(summary),
        "paired_contrasts": len(pairs),
        "issues": audit["issue_counts"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
