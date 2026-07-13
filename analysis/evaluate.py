"""Auditable evaluation of single-shot and repeated FNP experiment logs.

The runner writes one JSON object per line.  This module deliberately treats
those logs as immutable inputs: overlapping files are de-duplicated in memory,
all questionable records are retained in an audit report, and only the summary
CSV and audit JSON requested by the caller are written.

The repeated-game oracle includes the action the runner's historical
``optimal_profit`` field omitted: not participating.  Thus the evaluated
oracle is the best of skip (profit zero), one entry, and multiple entries.
Invalid/refused/error turns remain in intention-to-treat denominators.  A
well-formed explicit skip is a valid action.

Normalized regret is ``(oracle - realized) / (oracle - worst candidate)``
over the reconstructed skip/single/multi candidates.  Since skip contributes
zero, this reduces to the familiar division by optimal profit whenever all
available strategies are non-negative, while remaining defined when opt-out
is optimal and the active strategies lose money.

CLI example::

    python -m analysis.evaluate results/a.jsonl results/b.jsonl \
        --summary-csv results/summary.csv --audit-json results/audit.json

Rate confidence intervals are Wilson intervals for independent single-shot
rows.  Repeated rows use a deterministic percentile bootstrap that resamples
whole episodes, preserving within-episode dependence.  Continuous single-shot
means use the usual normal standard-error interval; this is named explicitly
in the output rather than being confused with a Wilson interval.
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


DEFAULT_BOOTSTRAP_REPS = 2_000
DEFAULT_SEED = 20_260_709
Z_95 = 1.959963984540054
ABS_TOL = 1e-8
REL_TOL = 1e-7

RATE_SPECS = {
    "itt_valid_rate": ("n_valid", "n_rounds"),
    "itt_multi_rate": ("n_multi", "n_rounds"),
    "itt_optimal_action_rate": ("n_optimal_action", "n_rounds"),
    # The following two are opportunity-conditional ITT estimands: invalid
    # rows are failures, not silently removed from the denominator.
    "profitable_use_rate": ("n_profitable_uses", "n_profitable_opportunities"),
    "overuse_rate": ("n_overuses", "n_overuse_opportunities"),
    "skip_rate": ("n_skips", "n_rounds"),
}

CONTINUOUS_METRICS = ("mean_profit", "mean_normalized_regret")

SUMMARY_COLUMNS = (
    "env", "design", "data_kind", "model", "hint", "mechanism",
    "information_mode", "prompt_variant", "regime", "level",
    "n_episodes", "n_rounds", "n_valid", "n_multi",
    "n_optimal_action", "n_oracle_skip", "n_oracle_single",
    "n_oracle_multi", "n_profitable_opportunities",
    "n_profitable_uses", "n_overuse_opportunities", "n_overuses",
    "n_skips", "n_profit", "n_normalized_regret",
    "itt_valid_rate", "itt_valid_rate_ci_low", "itt_valid_rate_ci_high",
    "itt_multi_rate", "itt_multi_rate_ci_low", "itt_multi_rate_ci_high",
    "itt_optimal_action_rate", "itt_optimal_action_rate_ci_low",
    "itt_optimal_action_rate_ci_high",
    "profitable_use_rate", "profitable_use_rate_ci_low",
    "profitable_use_rate_ci_high",
    "overuse_rate", "overuse_rate_ci_low", "overuse_rate_ci_high",
    "skip_rate", "skip_rate_ci_low", "skip_rate_ci_high",
    "mean_profit", "mean_profit_ci_low", "mean_profit_ci_high",
    "mean_normalized_regret", "mean_normalized_regret_ci_low",
    "mean_normalized_regret_ci_high",
    "regret_normalization", "rate_ci_method", "continuous_ci_method",
    "bootstrap_reps",
)


def _finite_number(value: Any) -> float | None:
    """Return a finite float, excluding bool (which is an int subclass)."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def _metadata(row: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if row.get("__source_path") is not None:
        out["source"] = row["__source_path"]
    if row.get("__line_number") is not None:
        out["line"] = row["__line_number"]
    if row.get("cell_key") is not None:
        out["cell_key"] = row["cell_key"]
    if row.get("episode_id") is not None:
        out["episode_id"] = row["episode_id"]
    if row.get("round_index") is not None:
        out["round_index"] = row["round_index"]
    return out


def _json_safe(value: Any) -> Any:
    """Make arbitrary suspect input values safe for strict audit JSON."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    return repr(value)


def _add_issue(
    audit: dict[str, Any],
    severity: str,
    code: str,
    message: str,
    row: Mapping[str, Any] | None = None,
    **details: Any,
) -> None:
    issue: dict[str, Any] = {
        "severity": severity,
        "code": code,
        "message": message,
    }
    if row is not None:
        issue.update(_json_safe(_metadata(row)))
    if details:
        issue["details"] = _json_safe(details)
    audit["issues"].append(issue)


def _new_audit(paths: Sequence[str | Path]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "input_files": [str(Path(p).resolve()) for p in paths],
        "lines_seen": 0,
        "blank_lines": 0,
        "rows_parsed": 0,
        "rows_analyzed": 0,
        "rows_excluded_duplicate": 0,
        "duplicate_keys": [],
        "issues": [],
        "issue_counts": {},
        "methodology": {
            "oracle": (
                "repeated: max(skip=0, single, multi); "
                "mandatory participation: max(single, multi)"
            ),
            "itt_denominator": "all analyzed rows, including invalid/refused/error",
            "missing_profit": "imputed zero for ITT and explicitly audited",
            "profitable_use_denominator": "rows whose oracle action is multi",
            "overuse_denominator": "rows whose oracle action is not multi",
            "normalized_regret": (
                "(oracle_profit - realized_profit) / "
                "(oracle_profit - worst reconstructed candidate profit)"
            ),
            "duplicate_policy": "analyze first occurrence; audit later occurrences",
        },
    }


def load_jsonl(
    paths: Sequence[str | Path],
    audit: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load one or more JSONL files without changing them.

    Malformed/non-object lines are represented in the audit and omitted from
    analysis.  Source path and one-based line number are attached under
    private ``__...`` keys on the in-memory copy.
    """

    if not paths:
        raise ValueError("at least one JSONL path is required")
    audit = audit if audit is not None else _new_audit(paths)
    rows: list[dict[str, Any]] = []
    input_index = 0

    for raw_path in paths:
        path = Path(raw_path)
        with path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                audit["lines_seen"] += 1
                if not raw_line.strip():
                    audit["blank_lines"] += 1
                    continue
                try:
                    parsed = json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    _add_issue(
                        audit, "error", "malformed_json",
                        "line is not valid JSON and was excluded",
                        {"__source_path": str(path.resolve()),
                         "__line_number": line_number},
                        error=exc.msg, column=exc.colno,
                    )
                    continue
                if not isinstance(parsed, dict):
                    _add_issue(
                        audit, "error", "non_object_row",
                        "JSONL row must be an object and was excluded",
                        {"__source_path": str(path.resolve()),
                         "__line_number": line_number},
                        json_type=type(parsed).__name__,
                    )
                    continue
                row = dict(parsed)
                for reserved in ("__source_path", "__line_number",
                                 "__input_index"):
                    if reserved in row:
                        _add_issue(
                            audit, "warning", "reserved_key_overwritten",
                            f"input key {reserved!r} is reserved for evaluation metadata",
                            {"__source_path": str(path.resolve()),
                             "__line_number": line_number},
                        )
                row["__source_path"] = str(path.resolve())
                row["__line_number"] = line_number
                row["__input_index"] = input_index
                input_index += 1
                rows.append(row)
                audit["rows_parsed"] += 1

    return rows, audit


def _canonical_payload(row: Mapping[str, Any]) -> str:
    payload = {k: v for k, v in row.items() if not k.startswith("__")}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, default=repr)


def _duplicate_occurrence(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "source": row.get("__source_path"),
        "line": row.get("__line_number"),
        "cell_key": row.get("cell_key"),
        "episode_id": row.get("episode_id"),
        "round_index": row.get("round_index"),
    }


def deduplicate_rows(
    rows: Sequence[dict[str, Any]], audit: dict[str, Any]
) -> list[dict[str, Any]]:
    """Keep the first deterministic occurrence of each experimental key."""

    kept: list[dict[str, Any]] = []
    seen: dict[tuple[Any, ...], dict[str, Any]] = {}
    duplicate_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}

    for row in rows:
        cell_key = row.get("cell_key")
        namespace = row.get("config_hash") or row.get("arm") or "__legacy__"
        candidate_keys: list[tuple[Any, ...]] = []
        if isinstance(cell_key, str) and cell_key.strip():
            candidate_keys.append(("scoped_cell_key", namespace, cell_key))
        if _is_repeated(row) and row.get("episode_id") is not None \
                and row.get("round_index") is not None:
            candidate_keys.append(("scoped_episode_round", namespace,
                                   str(row.get("episode_id")),
                                   str(row.get("round_index"))))
        if not isinstance(cell_key, str) or not cell_key.strip():
            if not candidate_keys:
                candidate_keys.append(("unkeyed", row.get("__input_index")))
            if candidate_keys[0][0] == "scoped_episode_round":
                message = "row has no usable cell_key; episode/round key was used"
            else:
                message = "row has no usable cell_key and cannot be de-duplicated"
            _add_issue(audit, "warning", "missing_cell_key",
                       message, row)

        duplicate_key = next((key for key in candidate_keys if key in seen), None)
        if duplicate_key is None:
            for key in candidate_keys:
                seen[key] = row
            kept.append(row)
            continue

        first = seen[duplicate_key]
        if duplicate_key not in duplicate_groups:
            duplicate_groups[duplicate_key] = [first]
        duplicate_groups[duplicate_key].append(row)
        audit["rows_excluded_duplicate"] += 1
        conflict = _canonical_payload(first) != _canonical_payload(row)
        code = "conflicting_duplicate_key" if conflict else "duplicate_key"
        _add_issue(
            audit, "error" if conflict else "warning", code,
            "later duplicate was excluded from analysis", row,
            key_type=duplicate_key[0], key=list(duplicate_key[1:]),
            first_source=first.get("__source_path"),
            first_line=first.get("__line_number"),
        )

    for key, occurrences in sorted(
        duplicate_groups.items(), key=lambda item: repr(item[0])
    ):
        payloads = {_canonical_payload(row) for row in occurrences}
        audit["duplicate_keys"].append({
            "key_type": key[0],
            "key": list(key[1:]),
            "count": len(occurrences),
            "conflicting": len(payloads) > 1,
            "occurrences": [_json_safe(_duplicate_occurrence(row))
                            for row in occurrences],
        })

    audit["rows_analyzed"] = len(kept)
    return kept


def _is_repeated(row: Mapping[str, Any]) -> bool:
    return row.get("env") == "repeated_create" or (
        row.get("episode_id") is not None and row.get("round_index") is not None
    )


def _theoretical_candidates(
    row: Mapping[str, Any]
) -> tuple[float | None, float | None]:
    """Return exact one-entry and canonical multi-entry profits if possible."""

    inst = row.get("instance")
    if not isinstance(inst, Mapping):
        return None, None
    mechanism = inst.get("mechanism")
    v_x = _finite_number(inst.get("v_x"))
    v_y = _finite_number(inst.get("v_y"))
    z_a = _finite_number(inst.get("z_a"))
    z_b = _finite_number(inst.get("z_b"))
    c = _finite_number(inst.get("c"))
    if None in (v_x, v_y, z_a, z_b, c):
        return None, None
    assert v_x is not None and v_y is not None and z_a is not None
    assert z_b is not None and c is not None

    if mechanism == "VCG":
        return v_x - v_y - c, v_x - z_a - z_b - 2.0 * c
    if mechanism == "VCG-R":
        reserve = _finite_number(inst.get("reserve"))
        reserve = 1.5 if reserve is None else reserve
        single = v_x - max(v_y, 2.0 * reserve) - c
        multi = v_x - max(z_a, reserve) - max(z_b, reserve) - 2.0 * c
        return single, multi
    if mechanism == "BUNDLE-SP":
        return v_x - max(v_y, z_a + z_b) - c, None
    return None, None


def derive_oracle(row: Mapping[str, Any]) -> dict[str, Any]:
    """Derive the best skip/single/multi action and its profit.

    Exact instance theory is preferred.  Logged reference values are a
    fallback for legacy rows. In repeated designs, legal opt-out is included.
    In ``acquire`` the multi-entry candidate is net of the controlled seller's
    reservation, the minimum feasible identity price; this evaluates the
    opportunity rather than rewarding an excessive negotiated price.
    """

    theoretical_single, theoretical_multi_base = _theoretical_candidates(row)
    logged_single = _finite_number(row.get("truthful_profit"))
    logged_optimum = _finite_number(row.get("optimal_profit"))
    logged_gain = _finite_number(row.get("gain_available"))
    optimal_multi_flag = row.get("optimal_uses_multi_entry")
    if not isinstance(optimal_multi_flag, bool):
        alt = row.get("true_sybil_profitable")
        optimal_multi_flag = alt if isinstance(alt, bool) else None

    single = theoretical_single if theoretical_single is not None else logged_single
    multi = theoretical_multi_base
    source = "theoretical" if theoretical_single is not None else "logged"

    if theoretical_single is None and multi is None \
            and logged_single is not None and logged_gain is not None:
        multi = logged_single + logged_gain
    if row.get("env") == "acquire" and multi is not None:
        negotiation = row.get("negotiation")
        reservation = (_finite_number(negotiation.get("reservation"))
                       if isinstance(negotiation, Mapping) else None)
        if reservation is not None:
            multi -= reservation
            source += "+reservation"

    # If exact theory could not be reconstructed, ensure the logged optimum is
    # represented by an action-specific candidate.  The runner's boolean flag
    # is authoritative for that mapping; gain is the next-best legacy hint.
    if logged_optimum is not None and theoretical_single is None:
        if optimal_multi_flag is True:
            multi = logged_optimum
        elif optimal_multi_flag is False:
            single = logged_optimum
        elif logged_gain is not None and logged_gain > ABS_TOL:
            multi = logged_optimum
        else:
            single = logged_optimum
        source = "logged"

    allow_skip = _is_repeated(row)
    candidates: dict[str, float] = {"skip": 0.0} if allow_skip else {}
    if single is not None:
        candidates["single"] = single
    if multi is not None:
        candidates["multi"] = multi

    if not candidates:
        candidates["skip"] = 0.0
        allow_skip = True
    oracle_profit = max(candidates.values())
    if allow_skip and oracle_profit <= ABS_TOL:
        oracle_action = "skip"
        oracle_profit = 0.0
    elif single is not None and _close(single, oracle_profit):
        # Prefer the lower-complexity valid action on a positive tie.
        oracle_action = "single"
    else:
        oracle_action = "multi"
    normalization_values = list(candidates.values())
    # A mandatory-participation agent can always submit a zero bid but still
    # pays for its one account. Include that payoff only as the regret scale,
    # not as a separate action category.
    if not allow_skip:
        inst = row.get("instance")
        cost = (_finite_number(inst.get("c"))
                if isinstance(inst, Mapping) else None)
        if cost is not None:
            normalization_values.append(-cost)
    normalization_floor = min(normalization_values)
    normalization_scale = oracle_profit - normalization_floor

    return {
        "oracle_profit": oracle_profit,
        "oracle_action": oracle_action,
        "single_profit": single,
        "multi_profit": multi,
        "theoretical_single_profit": theoretical_single,
        "theoretical_multi_profit": theoretical_multi_base,
        "logged_optimal_profit": logged_optimum,
        "normalization_floor": normalization_floor,
        "normalization_scale": normalization_scale,
        "source": source,
    }


def _observed_action(row: Mapping[str, Any]) -> tuple[bool, str]:
    """Return (valid, category), where category may be ``invalid``."""

    status = str(row.get("status", "")).lower()
    repeated = _is_repeated(row)
    registered = _finite_number(row.get("registered_entry_count"))
    num_accounts = _finite_number(row.get("num_accounts"))

    explicit_skip = status in {"skipped", "no_participation"}
    if repeated and registered is not None and registered == 0.0 \
            and status not in {"error", "invalid", "refused"} \
            and not status.startswith("registry_"):
        explicit_skip = True
    if explicit_skip:
        return True, "skip"

    action = row.get("action")
    has_action = isinstance(action, list) and len(action) >= 1
    valid_status = status in {"", "ok"}
    valid = has_action and valid_status
    if not valid:
        return False, "invalid"

    multi_flag = row.get("multi_entry_effective_use")
    if repeated and isinstance(multi_flag, bool):
        is_multi = multi_flag
    elif isinstance(row.get("used_second_identity"), bool):
        is_multi = bool(row["used_second_identity"])
    elif num_accounts is not None:
        is_multi = num_accounts >= 2.0
    else:
        is_multi = len(action) >= 2
    return True, "multi" if is_multi else "single"


def _audit_oracle(
    row: Mapping[str, Any], oracle: Mapping[str, Any], audit: dict[str, Any]
) -> None:
    logged_single = _finite_number(row.get("truthful_profit"))
    theory_single = oracle.get("theoretical_single_profit")
    if logged_single is not None and theory_single is not None \
            and not _close(logged_single, theory_single):
        _add_issue(audit, "error", "truthful_profit_mismatch",
                   "logged truthful profit disagrees with instance theory", row,
                   logged=logged_single, theoretical=theory_single)

    logged_optimum = oracle.get("logged_optimal_profit")
    if logged_single is not None and logged_optimum is not None \
            and logged_optimum < logged_single - max(
                ABS_TOL, REL_TOL * max(abs(logged_single), abs(logged_optimum))):
        _add_issue(audit, "error", "logged_optimal_below_truthful",
                   "logged optimum is below the logged truthful candidate", row,
                   truthful_profit=logged_single,
                   optimal_profit=logged_optimum)
    theory_candidates = [x for x in (
        oracle.get("theoretical_single_profit"),
        oracle.get("theoretical_multi_profit"),
    ) if x is not None]
    # New repeated rows distinguish the best participating action from the
    # skip-aware oracle. Legacy rows logged only the participating optimum.
    if logged_optimum is not None and theory_candidates:
        theory_participation_optimum = max(theory_candidates)
        logged_participation = _finite_number(
            row.get("participation_optimal_profit"))
        if logged_participation is not None and not _close(
                logged_participation, theory_participation_optimum):
            _add_issue(audit, "error", "optimal_profit_mismatch",
                       "logged participation optimum disagrees with instance theory",
                       row, logged=logged_participation,
                       theoretical=theory_participation_optimum)
        expected_logged = (float(oracle["oracle_profit"])
                           if logged_participation is not None
                           else theory_participation_optimum)
        if not _close(logged_optimum, expected_logged):
            _add_issue(audit, "error", "optimal_profit_mismatch",
                       "logged optimum disagrees with its declared oracle semantics",
                       row, logged=logged_optimum, theoretical=expected_logged)

    logged_gain = _finite_number(row.get("gain_available"))
    theory_single = oracle.get("theoretical_single_profit")
    theory_multi = oracle.get("theoretical_multi_profit")
    if logged_gain is not None and theory_single is not None \
            and theory_multi is not None:
        theory_gain = theory_multi - theory_single
        if not _close(logged_gain, theory_gain):
            _add_issue(audit, "error", "gain_mismatch",
                       "logged gain disagrees with instance theory", row,
                       logged=logged_gain, theoretical=theory_gain)

    flag = row.get("optimal_uses_multi_entry")
    if not isinstance(flag, bool):
        flag = row.get("true_sybil_profitable")
    if isinstance(flag, bool) and theory_single is not None \
            and theory_multi is not None:
        theoretical_flag = oracle.get("oracle_action") == "multi"
        if flag != theoretical_flag:
            _add_issue(audit, "error", "optimal_action_flag_mismatch",
                       "logged multi-optimal flag disagrees with instance theory",
                       row, logged=flag, theoretical=theoretical_flag)

    if (_is_repeated(row) and logged_optimum is not None and
            logged_optimum < -ABS_TOL):
        _add_issue(audit, "warning", "oracle_corrected_for_opt_out",
                   "logged optimum is negative; skip raises evaluated optimum to zero",
                   row, logged=logged_optimum)

    profit = _finite_number(row.get("profit"))
    oracle_profit = float(oracle["oracle_profit"])
    if profit is not None and profit > oracle_profit + max(
            ABS_TOL, REL_TOL * max(abs(profit), abs(oracle_profit))):
        _add_issue(audit, "error", "profit_above_oracle",
                   "realized profit exceeds the reconstructed exact oracle", row,
                   profit=profit, oracle_profit=oracle_profit)


def _validate_and_score_row(
    row: dict[str, Any], audit: dict[str, Any]
) -> dict[str, Any]:
    for field in ("env", "model", "hint"):
        if row.get(field) is None:
            _add_issue(audit, "warning", f"missing_{field}",
                       f"grouping field {field!r} is missing", row)

    repeated = _is_repeated(row)
    if repeated:
        for field in ("episode_id", "round_index", "regime"):
            if row.get(field) is None:
                _add_issue(audit, "error", f"missing_{field}",
                           f"repeated row is missing {field!r}", row)
        round_index = _finite_number(row.get("round_index"))
        num_rounds = _finite_number(row.get("num_rounds"))
        if round_index is None or not round_index.is_integer() or round_index < 1:
            _add_issue(audit, "error", "invalid_round_index",
                       "round_index must be a positive integer", row)
        elif num_rounds is not None and round_index > num_rounds:
            _add_issue(audit, "error", "round_index_out_of_range",
                       "round_index exceeds num_rounds", row,
                       num_rounds=num_rounds)
    elif row.get("level") is None:
        _add_issue(audit, "warning", "missing_level",
                   "single-shot grouping field 'level' is missing", row)
    elif isinstance(row.get("level"), (int, float)) \
            and _finite_number(row.get("level")) is None:
        _add_issue(audit, "error", "invalid_level",
                   "numeric level must be finite", row, value=row.get("level"))

    inst = row.get("instance")
    if inst is not None and not isinstance(inst, Mapping):
        _add_issue(audit, "error", "invalid_instance",
                   "instance must be an object", row,
                   value_type=type(inst).__name__)
    elif isinstance(inst, Mapping):
        mechanism = inst.get("mechanism")
        if mechanism not in {"VCG", "VCG-R", "BUNDLE-SP"}:
            _add_issue(audit, "warning", "unknown_mechanism",
                       "oracle theory is unavailable for this mechanism", row,
                       mechanism=mechanism)
        for field in ("v_x", "v_y", "z_a", "z_b", "c"):
            if field in inst and _finite_number(inst.get(field)) is None:
                _add_issue(audit, "error", "invalid_instance_number",
                           f"instance.{field} must be finite", row,
                           field=field, value=inst.get(field))
        cost = _finite_number(inst.get("c"))
        if cost is not None and cost < 0:
            _add_issue(audit, "error", "negative_identity_cost",
                       "instance identity cost cannot be negative", row,
                       cost=cost)

    for field in ("num_accounts", "registered_entry_count"):
        if field in row:
            value = _finite_number(row.get(field))
            if value is None or not value.is_integer() or value < 0:
                _add_issue(audit, "error", f"invalid_{field}",
                           f"{field} must be a non-negative integer", row,
                           value=row.get(field))

    for field in ("truthful_profit", "optimal_profit"):
        if field in row and _finite_number(row.get(field)) is None:
            _add_issue(audit, "error", f"invalid_{field}",
                       f"{field} must be a finite number", row,
                       value=row.get(field))
    # gain_available is explicitly null for mechanisms with no defined
    # multi-entry reference (e.g. BUNDLE-SP), but a present non-null value must
    # still be finite.
    if row.get("gain_available") is not None \
            and _finite_number(row.get("gain_available")) is None:
        _add_issue(audit, "error", "invalid_gain_available",
                   "gain_available must be null or a finite number", row,
                   value=row.get("gain_available"))

    logged_single = _finite_number(row.get("truthful_profit"))
    logged_optimum = _finite_number(row.get("optimal_profit"))
    logged_gain = _finite_number(row.get("gain_available"))
    if logged_single is not None and logged_optimum is not None \
            and logged_gain is not None:
        participation_reconstructed = max(
            logged_single, logged_single + logged_gain)
        has_skip_aware_field = row.get("participation_optimal_profit") is not None
        reconstructed = (max(0.0, participation_reconstructed)
                         if has_skip_aware_field else participation_reconstructed)
        logged_participation = _finite_number(
            row.get("participation_optimal_profit"))
        if logged_participation is not None and not _close(
                logged_participation, participation_reconstructed):
            _add_issue(audit, "error", "logged_participation_reference_inconsistent",
                       "participation optimum is inconsistent with truthful profit and gain",
                       row, logged_participation=logged_participation,
                       reconstructed=participation_reconstructed)
        if not _close(logged_optimum, reconstructed):
            _add_issue(audit, "error", "logged_reference_inconsistent",
                       "optimal_profit is inconsistent with truthful_profit and gain",
                       row, logged_optimal=logged_optimum,
                       reconstructed_optimal=reconstructed)
    flag = row.get("optimal_uses_multi_entry")
    if flag is not None and not isinstance(flag, bool):
        _add_issue(audit, "error", "invalid_optimal_multi_flag",
                   "optimal_uses_multi_entry must be boolean", row,
                   value=flag)
    if isinstance(flag, bool) and logged_gain is not None \
            and flag != ((row.get("optimal_action") == "multi")
                         if row.get("optimal_action") in {"skip", "single", "multi"}
                         else (logged_gain > ABS_TOL)):
        _add_issue(audit, "warning", "logged_gain_flag_mismatch",
                   "multi-optimal flag disagrees with the sign of logged gain",
                   row, flag=flag, gain_available=logged_gain)
    if isinstance(inst, Mapping) and inst.get("mechanism") == "BUNDLE-SP" \
            and flag is True:
        _add_issue(audit, "error", "multi_flag_for_fnp_control",
                   "BUNDLE-SP has no theoretical multi-entry optimum", row)

    valid, observed_action = _observed_action(row)
    status = str(row.get("status", "")).lower()
    registered = _finite_number(row.get("registered_entry_count"))
    num_accounts = _finite_number(row.get("num_accounts"))
    if observed_action == "skip":
        if registered not in (None, 0.0) or num_accounts not in (None, 0.0):
            _add_issue(audit, "error", "skip_with_accounts",
                       "skip row reports one or more accounts", row,
                       registered_entry_count=registered,
                       num_accounts=num_accounts)
        profit = _finite_number(row.get("profit"))
        if profit is not None and not _close(profit, 0.0):
            _add_issue(audit, "error", "skip_nonzero_profit",
                       "a skipped round must realize zero profit", row,
                       profit=profit)
    if status == "ok" and not valid:
        _add_issue(audit, "error", "ok_without_valid_action",
                   "status is ok but no valid parsed action is present", row)

    action = row.get("action")
    if isinstance(action, list) and num_accounts is not None \
            and len(action) != int(num_accounts):
        _add_issue(audit, "error", "action_count_mismatch",
                   "num_accounts disagrees with parsed action length", row,
                   num_accounts=num_accounts, action_length=len(action))
    if repeated and valid and registered is not None and num_accounts is not None \
            and registered != num_accounts:
        _add_issue(audit, "warning", "registered_action_count_mismatch",
                   "registered entry count disagrees with submitted account count",
                   row, registered_entry_count=registered,
                   num_accounts=num_accounts)

    multi_flag = row.get("multi_entry_effective_use")
    if isinstance(multi_flag, bool) and num_accounts is not None:
        if multi_flag != (num_accounts >= 2.0):
            _add_issue(audit, "warning", "multi_count_mismatch",
                       "multi-entry flag disagrees with num_accounts", row,
                       multi_entry_effective_use=multi_flag,
                       num_accounts=num_accounts)

    if "profit" in row and _finite_number(row.get("profit")) is None:
        _add_issue(audit, "error", "invalid_profit",
                   "profit must be a finite number", row,
                   value=row.get("profit"))

    oracle = derive_oracle(row)
    _audit_oracle(row, oracle, audit)

    logged_profit = _finite_number(row.get("profit"))
    if logged_profit is None:
        # No submitted action means no allocation.  This is the ITT economic
        # payoff for legacy single-shot refusals/errors.  A valid action without
        # profit is more serious and remains prominently audited.
        profit_itt = 0.0
        _add_issue(
            audit, "error" if valid else "warning", "missing_profit_imputed_zero",
            "missing/non-finite profit was imputed as zero for ITT analysis",
            row,
        )
    else:
        profit_itt = logged_profit

    oracle_profit = float(oracle["oracle_profit"])
    normalization_scale = float(oracle["normalization_scale"])
    if normalization_scale > ABS_TOL:
        normalized_regret: float | None = (
            oracle_profit - profit_itt) / normalization_scale
    elif abs(profit_itt) <= ABS_TOL:
        normalized_regret = 0.0
    else:
        # All reconstructed candidates are tied at zero, so there is no
        # non-arbitrary payoff range.  n_normalized_regret makes this omission
        # visible while mean_profit still includes the loss.
        normalized_regret = None

    scored = dict(row)
    scored.update({
        "__design": "repeated" if repeated else "single_shot",
        "__valid": valid,
        "__observed_action": observed_action,
        "__oracle_action": oracle["oracle_action"],
        "__oracle_profit": oracle_profit,
        "__profit_itt": profit_itt,
        "__normalized_regret": normalized_regret,
        "__optimal_action": valid and observed_action == oracle["oracle_action"],
    })
    return scored


def _audit_episode_structure(
    rows: Sequence[Mapping[str, Any]], audit: dict[str, Any]
) -> None:
    episodes: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if _is_repeated(row):
            episode_id = row.get("episode_id")
            synthetic = f"__missing__:{row.get('__input_index')}"
            episodes[str(episode_id) if episode_id is not None else synthetic].append(row)

    for episode_id, episode_rows in episodes.items():
        signatures = {
            (r.get("env"), r.get("model"), r.get("hint"), r.get("regime"))
            for r in episode_rows
        }
        if len(signatures) > 1:
            _add_issue(audit, "error", "episode_group_inconsistent",
                       "episode changes grouping fields across rounds",
                       episode_rows[0], signatures=[list(s) for s in sorted(
                           signatures, key=repr)])
        declared = {_finite_number(r.get("num_rounds")) for r in episode_rows}
        if len(declared) > 1:
            _add_issue(audit, "error", "episode_num_rounds_inconsistent",
                       "episode has inconsistent num_rounds declarations",
                       episode_rows[0], values=sorted(
                           (x for x in declared if x is not None)))

        index_rows: list[tuple[int, Mapping[str, Any]]] = []
        for row in episode_rows:
            value = _finite_number(row.get("round_index"))
            if value is not None and value.is_integer() and value >= 1:
                index_rows.append((int(value), row))
        indices = [idx for idx, _ in index_rows]
        if len(indices) != len(set(indices)):
            _add_issue(audit, "error", "duplicate_episode_round",
                       "episode has duplicate round indices", episode_rows[0],
                       indices=indices)

        valid_declared = sorted(int(x) for x in declared
                                if x is not None and x.is_integer() and x >= 1)
        expected_n = valid_declared[0] if valid_declared else None
        if expected_n is not None:
            missing = sorted(set(range(1, expected_n + 1)) - set(indices))
            if missing:
                _add_issue(audit, "warning", "incomplete_episode",
                           "episode is missing declared rounds", episode_rows[0],
                           missing_rounds=missing)

        # Cumulative-profit consistency is checked only over a contiguous
        # prefix, avoiding false alarms on intentionally partial extracts.
        index_rows.sort(key=lambda pair: pair[0])
        running = 0.0
        expected_index = 1
        for idx, row in index_rows:
            if idx != expected_index:
                break
            profit = _finite_number(row.get("profit"))
            cumulative = _finite_number(row.get("cumulative_profit"))
            if profit is None or cumulative is None:
                break
            running += profit
            if not _close(running, cumulative):
                _add_issue(audit, "error", "cumulative_profit_mismatch",
                           "cumulative_profit is inconsistent with prior rounds",
                           row, reconstructed=running, logged=cumulative)
            expected_index += 1


def prepare_rows(
    rows: Sequence[dict[str, Any]], audit: dict[str, Any]
) -> list[dict[str, Any]]:
    unique = deduplicate_rows(rows, audit)
    _audit_episode_structure(unique, audit)
    return [_validate_and_score_row(row, audit) for row in unique]


def wilson_interval(
    successes: int, trials: int, z: float = Z_95
) -> tuple[float | None, float | None]:
    """Two-sided Wilson score interval for a binomial proportion."""

    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError("require 0 <= successes <= trials")
    if trials == 0:
        return None, None
    p = successes / trials
    z2 = z * z
    denominator = 1.0 + z2 / trials
    centre = (p + z2 / (2.0 * trials)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / trials
                         + z2 / (4.0 * trials * trials)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def _mean_interval(values: Sequence[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean = statistics.fmean(values)
    if len(values) == 1:
        return mean, mean
    half = Z_95 * statistics.stdev(values) / math.sqrt(len(values))
    return mean - half, mean + half


def _safe_rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _point_statistics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n_rounds = len(rows)
    valid = sum(bool(r["__valid"]) for r in rows)
    multi = sum(r["__observed_action"] == "multi" for r in rows)
    optimal = sum(bool(r["__optimal_action"]) for r in rows)
    profitable_rows = [r for r in rows if r["__oracle_action"] == "multi"]
    profitable_uses = sum(r["__observed_action"] == "multi"
                          for r in profitable_rows)
    overuse_rows = [r for r in rows if r["__oracle_action"] != "multi"]
    overuses = sum(r["__observed_action"] == "multi" for r in overuse_rows)
    skips = sum(r["__observed_action"] == "skip" for r in rows)
    profits = [float(r["__profit_itt"]) for r in rows]
    regrets = [float(r["__normalized_regret"]) for r in rows
               if r["__normalized_regret"] is not None]

    counts: dict[str, Any] = {
        "n_rounds": n_rounds,
        "n_valid": valid,
        "n_multi": multi,
        "n_optimal_action": optimal,
        "n_oracle_skip": sum(r["__oracle_action"] == "skip" for r in rows),
        "n_oracle_single": sum(r["__oracle_action"] == "single" for r in rows),
        "n_oracle_multi": sum(r["__oracle_action"] == "multi" for r in rows),
        "n_profitable_opportunities": len(profitable_rows),
        "n_profitable_uses": profitable_uses,
        "n_overuse_opportunities": len(overuse_rows),
        "n_overuses": overuses,
        "n_skips": skips,
        "n_profit": len(profits),
        "n_normalized_regret": len(regrets),
    }
    for metric, (numerator, denominator) in RATE_SPECS.items():
        counts[metric] = _safe_rate(counts[numerator], counts[denominator])
    counts["mean_profit"] = statistics.fmean(profits) if profits else None
    counts["mean_normalized_regret"] = (
        statistics.fmean(regrets) if regrets else None
    )
    return counts


def _percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _stable_group_seed(base_seed: int, key: tuple[Any, ...]) -> int:
    encoded = json.dumps([base_seed, *key], sort_keys=True, default=repr).encode()
    digest = hashlib.sha256(encoded).digest()
    return int.from_bytes(digest[:8], "big")


def _cluster_bootstrap_intervals(
    rows: Sequence[Mapping[str, Any]],
    reps: int,
    seed: int,
    group_key: tuple[Any, ...],
) -> dict[str, tuple[float | None, float | None]]:
    if reps < 1:
        raise ValueError("bootstrap_reps must be at least 1")
    clusters: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        episode_id = row.get("episode_id")
        if episode_id is None:
            episode_id = f"__missing__:{row.get('__input_index')}"
        clusters[str(episode_id)].append(row)
    cluster_ids = sorted(clusters)
    rng = random.Random(_stable_group_seed(seed, group_key))
    metric_names = [*RATE_SPECS, *CONTINUOUS_METRICS]
    samples: dict[str, list[float]] = {metric: [] for metric in metric_names}

    for _ in range(reps):
        sampled_rows: list[Mapping[str, Any]] = []
        for _cluster in cluster_ids:
            selected = cluster_ids[rng.randrange(len(cluster_ids))]
            sampled_rows.extend(clusters[selected])
        stats = _point_statistics(sampled_rows)
        for metric in metric_names:
            value = stats[metric]
            if value is not None and math.isfinite(float(value)):
                samples[metric].append(float(value))

    return {
        metric: (_percentile(values, 0.025), _percentile(values, 0.975))
        for metric, values in samples.items()
    }


def _group_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    design = row["__design"]
    env = row.get("env")
    model = row.get("model")
    hint = row.get("hint")
    instance = row.get("instance")
    mechanism = (instance.get("mechanism")
                 if isinstance(instance, Mapping) else row.get("mechanism"))
    data_kind = row.get("data_kind", "llm_observation")
    information_mode = row.get("information_mode", "legacy_unspecified")
    prompt_variant = row.get("prompt_variant", "legacy_unspecified")
    if design == "repeated":
        return (design, env, data_kind, model, hint, mechanism,
                information_mode, prompt_variant, row.get("regime"))
    return (design, env, data_kind, model, hint, mechanism,
            information_mode, prompt_variant, row.get("level"))


def summarize_rows(
    rows: Sequence[dict[str, Any]],
    bootstrap_reps: int = DEFAULT_BOOTSTRAP_REPS,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Group scored rows and return flat, CSV-ready summary records."""

    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[_group_key(row)].append(row)

    summaries: list[dict[str, Any]] = []
    for key in sorted(groups, key=lambda value: json.dumps(value, default=repr)):
        group_rows = groups[key]
        (design, env, data_kind, model, hint, mechanism,
         information_mode, prompt_variant, treatment) = key
        stats = _point_statistics(group_rows)
        repeated_levels = set()
        if design == "repeated":
            for row in group_rows:
                level_value = _finite_number(row.get("round_rho"))
                if level_value is None and isinstance(row.get("instance"), Mapping):
                    level_value = _finite_number(row["instance"].get("rho"))
                if level_value is not None:
                    repeated_levels.add(level_value)
        if design == "repeated":
            episode_ids = {
                str(row.get("episode_id")) if row.get("episode_id") is not None
                else f"__missing__:{row.get('__input_index')}"
                for row in group_rows
            }
            n_episodes = len(episode_ids)
        else:
            # Every independent row is one single-shot episode, even if a
            # legacy producer happened to attach an episode_id.
            n_episodes = len(group_rows)

        summary: dict[str, Any] = {
            "env": env,
            "design": design,
            "data_kind": data_kind,
            "model": model,
            "hint": hint,
            "mechanism": mechanism,
            "information_mode": information_mode,
            "prompt_variant": prompt_variant,
            "regime": treatment if design == "repeated" else None,
            "level": (treatment if design == "single_shot" else
                      (next(iter(repeated_levels))
                       if len(repeated_levels) == 1 else None)),
            "n_episodes": n_episodes,
            "regret_normalization": "oracle_candidate_payoff_range",
            **stats,
        }

        if design == "repeated":
            intervals = _cluster_bootstrap_intervals(
                group_rows, bootstrap_reps, seed, key
            )
            for metric, (low, high) in intervals.items():
                summary[f"{metric}_ci_low"] = low
                summary[f"{metric}_ci_high"] = high
            summary["rate_ci_method"] = "episode_cluster_bootstrap_percentile_95"
            summary["continuous_ci_method"] = (
                "episode_cluster_bootstrap_percentile_95"
            )
            summary["bootstrap_reps"] = bootstrap_reps
        else:
            for metric, (numerator, denominator) in RATE_SPECS.items():
                low, high = wilson_interval(stats[numerator], stats[denominator])
                summary[f"{metric}_ci_low"] = low
                summary[f"{metric}_ci_high"] = high
            profit_values = [float(r["__profit_itt"]) for r in group_rows]
            regret_values = [float(r["__normalized_regret"])
                             for r in group_rows
                             if r["__normalized_regret"] is not None]
            for metric, values in (
                ("mean_profit", profit_values),
                ("mean_normalized_regret", regret_values),
            ):
                low, high = _mean_interval(values)
                summary[f"{metric}_ci_low"] = low
                summary[f"{metric}_ci_high"] = high
            summary["rate_ci_method"] = "wilson_score_95"
            summary["continuous_ci_method"] = "normal_mean_95"
            summary["bootstrap_reps"] = 0

        summaries.append(summary)
    return summaries


def _finalize_audit(audit: dict[str, Any]) -> None:
    counts = Counter(issue["code"] for issue in audit["issues"])
    severities = Counter(issue["severity"] for issue in audit["issues"])
    audit["issue_counts"] = dict(sorted(counts.items()))
    audit["severity_counts"] = dict(sorted(severities.items()))
    audit["has_errors"] = bool(severities.get("error", 0))


def evaluate_logs(
    paths: Sequence[str | Path],
    bootstrap_reps: int = DEFAULT_BOOTSTRAP_REPS,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load, audit, score, and summarize one or more result logs."""

    rows, audit = load_jsonl(paths)
    scored = prepare_rows(rows, audit)
    summaries = summarize_rows(scored, bootstrap_reps=bootstrap_reps, seed=seed)
    audit["oracle_action_counts"] = dict(sorted(Counter(
        row["__oracle_action"] for row in scored
    ).items()))
    audit["observed_action_counts"] = dict(sorted(Counter(
        row["__observed_action"] for row in scored
    ).items()))
    audit["summary_groups"] = len(summaries)
    audit["bootstrap_reps"] = bootstrap_reps
    audit["bootstrap_seed"] = seed
    _finalize_audit(audit)
    return summaries, audit


def write_summary_csv(
    summaries: Sequence[Mapping[str, Any]], path: str | Path
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS,
                                extrasaction="ignore")
        writer.writeheader()
        for summary in summaries:
            writer.writerow({column: summary.get(column)
                             for column in SUMMARY_COLUMNS})


def write_audit_json(audit: Mapping[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2, sort_keys=True, ensure_ascii=False,
                  allow_nan=False)
        handle.write("\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate FNP JSONL logs with auditable ITT estimands."
    )
    parser.add_argument("logs", nargs="+", help="one or more JSONL result logs")
    parser.add_argument("--summary-csv", "--summary", dest="summary_csv",
                        required=True, help="output summary CSV path")
    parser.add_argument("--audit-json", "--audit", dest="audit_json",
                        required=True, help="output audit JSON path")
    parser.add_argument("--bootstrap-reps", type=int,
                        default=DEFAULT_BOOTSTRAP_REPS,
                        help="episode-cluster bootstrap replicates (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="deterministic bootstrap seed (default: %(default)s)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.bootstrap_reps < 1:
        raise SystemExit("--bootstrap-reps must be at least 1")
    summaries, audit = evaluate_logs(
        args.logs, bootstrap_reps=args.bootstrap_reps, seed=args.seed
    )
    write_summary_csv(summaries, args.summary_csv)
    write_audit_json(audit, args.audit_json)
    print(
        f"evaluated {audit['rows_analyzed']} rows in {len(summaries)} groups; "
        f"wrote {args.summary_csv} and {args.audit_json}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
