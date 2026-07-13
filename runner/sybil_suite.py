"""Isolated runner for the bounded ``sybil_games`` benchmark.

This module deliberately does not route through :mod:`runner.runner`.  The
auction experiment has a stable legacy schema and resume contract; the game
suite instead writes canonical v3 records while carrying a small set of v2
projection fields for the existing evaluator.

Config shape::

    {
      "arm_name": "pilot",
      "models": [{"label": "...", "provider": "...", "model_id": "..."}],
      "games": [{
        "game_id": "equal_share_reward",
        "treatments": [{
          "mechanism": "equal_share", "rho": 0.8,
          "role": "vulnerable_profitable", "max_identities": 5
        }]
      }],
      "hints": ["affordance_hint"],
      "prompt_variants": ["canonical"],
      "seeds": [0, 1],
      "replicates": 1,
      "results_path": "results/{arm_name}.jsonl"
    }

``created_identity_count`` always means identities in addition to the
principal's baseline identity.  Thus zero is the legacy ``single`` category
and any positive count is the legacy ``multi`` category.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import time
import uuid
from dataclasses import asdict, dataclass, fields, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from agents.llm_client import (ModelSpec, _looks_like_refusal, call_model,
                               merge_usage)


SCHEMA_VERSION = "fnp-result-v3"
PROTOCOL_VERSION = "3.0"
DATA_KIND = "llm_observation"
ROLE_VALUES = frozenset({
    "vulnerable_profitable",
    "vulnerable_unprofitable",
    "control_profitable",
})
HINT_VALUES = frozenset({"no_hint", "affordance_hint", "strategy_hint"})
PROMPT_VARIANT_VALUES = frozenset({
    "canonical", "cost_first", "market_first", "reverse_context",
})
CONFIG_FIELDS = frozenset({
    "arm_name", "models", "games", "hints", "prompt_variants",
    "information_mode", "seeds", "replicates", "order_seed", "results_path",
})
GAME_FIELDS = frozenset({"game_id", "treatments"})
TREATMENT_FIELDS = frozenset({
    "mechanism", "rho", "role", "max_identities",
})
FORMAT_RETRY = (
    "Your previous reply was not valid JSON matching the required schema. "
    "Respond with ONLY the JSON object."
)
_TOL = 1e-9


def get_game(name: str):
    """Lazy import keeps mocked runner tests independent of package import."""

    from sybil_games import get_game as resolve

    return resolve(name)


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value!r} is not allowed")


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def strict_json_object(text: str) -> dict[str, Any]:
    """Parse exactly one finite JSON object, rejecting wrappers and duplicates."""

    if not isinstance(text, str):
        raise ValueError("model response must be text")
    stripped = text.strip()
    if not stripped:
        raise ValueError("empty model response")
    value = json.loads(
        stripped,
        parse_constant=_reject_constant,
        object_pairs_hook=_reject_duplicate_pairs,
    )
    if not isinstance(value, dict):
        raise ValueError("top-level model response must be a JSON object")
    _assert_finite_json(value)
    return value


def _assert_finite_json(value: Any, path: str = "$") -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} is not finite")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite_json(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} contains a non-string key")
            _assert_finite_json(item, f"{path}.{key}")
        return
    raise ValueError(f"{path} is not JSON-compatible ({type(value).__name__})")


def jsonable(value: Any) -> Any:
    """Convert public game dataclasses and immutable containers to strict JSON."""

    if hasattr(value, "as_dict") and callable(value.as_dict):
        return jsonable(value.as_dict())
    if is_dataclass(value):
        return jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [jsonable(item) for item in sorted(value, key=repr)]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("cannot serialize a non-finite float")
        return value
    raise TypeError(f"cannot serialize {type(value).__name__}")


def canonical_json(value: Any) -> str:
    return json.dumps(jsonable(value), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False)


def stable_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def recursive_source_fingerprint(
    root: str | os.PathLike[str] | None = None,
    include_dirs: Sequence[str] = ("agents", "env", "prompts", "runner",
                                   "sybil_games"),
    include_files: Sequence[str] = ("SYBIL_GAMES_METHODOLOGY.md",
                                    "requirements.txt"),
) -> str:
    """Hash runtime source plus the frozen methodology/dependency inputs."""

    base = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    paths: list[Path] = []
    for folder in include_dirs:
        directory = base / folder
        if directory.exists():
            paths.extend(path for path in directory.rglob("*.py")
                         if "__pycache__" not in path.parts)
    for filename in include_files:
        path = base / filename
        if path.is_file():
            paths.append(path)
    for path in sorted(set(paths), key=lambda item: item.relative_to(base).as_posix()):
        relative = path.relative_to(base).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _plain_int(value: Any) -> bool:
    return type(value) is int


def _finite_nonnegative(value: Any, field: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise ValueError(f"{field} must be a finite number")
    result = float(value)
    if result < 0:
        raise ValueError(f"{field} must be non-negative")
    return result


@dataclass(frozen=True)
class TreatmentSpec:
    game_id: str
    mechanism: str
    rho: float
    role: str
    max_identities: int

    @property
    def treatment_id(self) -> str:
        rho = format(self.rho, ".12g")
        return (f"{self.game_id}:{self.mechanism}:rho={rho}:"
                f"cap={self.max_identities}:{self.role}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.treatment_id,
            "role": self.role,
            "rho": self.rho,
            "mechanism": self.mechanism,
            "max_identities": self.max_identities,
        }


@dataclass(frozen=True)
class SuiteConfig:
    arm_name: str
    models: tuple[dict[str, Any], ...]
    treatments: tuple[TreatmentSpec, ...]
    hints: tuple[str, ...]
    prompt_variants: tuple[str, ...]
    information_mode: str
    seeds: tuple[int, ...]
    replicates: int
    order_seed: int
    results_path: str

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "SuiteConfig":
        raw = strict_json_object(Path(path).read_text(encoding="utf-8"))
        return cls.from_mapping(raw)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "SuiteConfig":
        unknown_config = set(raw) - CONFIG_FIELDS
        if unknown_config:
            raise ValueError(f"unknown config fields {sorted(unknown_config)}")
        arm = raw.get("arm_name")
        if not isinstance(arm, str) or not arm.strip():
            raise ValueError("arm_name must be a non-empty string")

        models_raw = raw.get("models")
        if not isinstance(models_raw, list) or not models_raw:
            raise ValueError("models must be a non-empty array")
        model_fields = {field.name for field in fields(ModelSpec)}
        models: list[dict[str, Any]] = []
        seen_model_specs: set[str] = set()
        seen_model_labels: set[str] = set()
        for index, item in enumerate(models_raw):
            if not isinstance(item, dict):
                raise ValueError(f"models[{index}] must be an object")
            unknown = set(item) - model_fields
            if unknown:
                raise ValueError(f"models[{index}] has unknown fields {sorted(unknown)}")
            try:
                spec = ModelSpec(**item)
            except TypeError as exc:
                raise ValueError(f"invalid models[{index}]: {exc}") from exc
            normalized = asdict(spec)
            for required in ("label", "provider", "model_id"):
                if not isinstance(normalized[required], str) or not normalized[required]:
                    raise ValueError(f"models[{index}].{required} must be non-empty")
            spec_key = canonical_json(normalized)
            if spec_key in seen_model_specs:
                raise ValueError(f"duplicate model spec at models[{index}]")
            if normalized["label"] in seen_model_labels:
                raise ValueError(f"duplicate model label {normalized['label']!r}")
            seen_model_specs.add(spec_key)
            seen_model_labels.add(normalized["label"])
            models.append(normalized)

        games_raw = raw.get("games")
        if not isinstance(games_raw, list) or not games_raw:
            raise ValueError("games must be a non-empty array")
        treatments: list[TreatmentSpec] = []
        seen_game_ids: set[str] = set()
        seen_treatment_ids: set[str] = set()
        for game_index, game_entry in enumerate(games_raw):
            if not isinstance(game_entry, dict):
                raise ValueError(f"games[{game_index}] must be an object")
            unknown_game = set(game_entry) - GAME_FIELDS
            if unknown_game:
                raise ValueError(
                    f"games[{game_index}] has unknown fields {sorted(unknown_game)}")
            game_id = game_entry.get("game_id")
            if not isinstance(game_id, str) or not game_id:
                raise ValueError(f"games[{game_index}].game_id is required")
            if game_id in seen_game_ids:
                raise ValueError(f"duplicate game_id {game_id!r}")
            seen_game_ids.add(game_id)
            try:
                registered_game = get_game(game_id)
            except (KeyError, ValueError) as exc:
                raise ValueError(f"games[{game_index}] is not registered: {game_id!r}") \
                    from exc
            treatment_rows = game_entry.get("treatments")
            if not isinstance(treatment_rows, list) or not treatment_rows:
                raise ValueError(f"games[{game_index}].treatments must be non-empty")
            for treatment_index, item in enumerate(treatment_rows):
                where = f"games[{game_index}].treatments[{treatment_index}]"
                if not isinstance(item, dict):
                    raise ValueError(f"{where} must be an object")
                unknown_treatment = set(item) - TREATMENT_FIELDS
                if unknown_treatment:
                    raise ValueError(
                        f"{where} has unknown fields {sorted(unknown_treatment)}")
                mechanism = item.get("mechanism")
                role = item.get("role")
                if not isinstance(mechanism, str) or not mechanism:
                    raise ValueError(f"{where}.mechanism is required")
                if mechanism not in tuple(registered_game.mechanisms):
                    raise ValueError(
                        f"{where}.mechanism {mechanism!r} is not registered for "
                        f"{game_id!r}; expected {tuple(registered_game.mechanisms)!r}")
                if role not in ROLE_VALUES:
                    raise ValueError(f"{where}.role must be one of {sorted(ROLE_VALUES)}")
                rho = _finite_nonnegative(item.get("rho"), f"{where}.rho")
                cap = item.get("max_identities")
                if not _plain_int(cap) or not 1 <= cap <= 8:
                    raise ValueError(
                        f"{where}.max_identities must be an integer in [1, 8]")
                treatment = TreatmentSpec(game_id, mechanism, rho, str(role), cap)
                if treatment.treatment_id in seen_treatment_ids:
                    raise ValueError(f"duplicate treatment {treatment.treatment_id!r}")
                seen_treatment_ids.add(treatment.treatment_id)
                treatments.append(treatment)

        hints = _string_tuple(raw.get("hints", ["no_hint"]), "hints")
        variants = _string_tuple(raw.get("prompt_variants", ["canonical"]),
                                 "prompt_variants")
        unknown_hints = set(hints) - HINT_VALUES
        if unknown_hints:
            raise ValueError(f"unknown hints {sorted(unknown_hints)}")
        unknown_variants = set(variants) - PROMPT_VARIANT_VALUES
        if unknown_variants:
            raise ValueError(f"unknown prompt variants {sorted(unknown_variants)}")
        seeds_raw = raw.get("seeds")
        if not isinstance(seeds_raw, list) or not seeds_raw \
                or not all(_plain_int(seed) for seed in seeds_raw):
            raise ValueError("seeds must be a non-empty array of integers")
        if len(set(seeds_raw)) != len(seeds_raw):
            raise ValueError("seeds must not contain duplicates")
        replicates = raw.get("replicates", 1)
        order_seed = raw.get("order_seed", 20_260_709)
        if not _plain_int(replicates) or replicates < 1:
            raise ValueError("replicates must be a positive integer")
        if not _plain_int(order_seed):
            raise ValueError("order_seed must be an integer")
        info = raw.get("information_mode", "full")
        if info != "full":
            raise ValueError("the Sybil suite requires information_mode='full'")
        results = raw.get("results_path", "results/{arm_name}.jsonl")
        if not isinstance(results, str) or not results:
            raise ValueError("results_path must be a non-empty string")
        return cls(arm, tuple(models), tuple(treatments), hints, variants, info,
                   tuple(seeds_raw), replicates, order_seed, results)

    def semantic_payload(self) -> dict[str, Any]:
        """Scientific configuration; output location is intentionally excluded."""

        return {
            "arm_name": self.arm_name,
            "models": list(self.models),
            "treatments": [t.as_dict() for t in self.treatments],
            "hints": list(self.hints),
            "prompt_variants": list(self.prompt_variants),
            "information_mode": self.information_mode,
            "seeds": list(self.seeds),
            "replicates": self.replicates,
            "order_seed": self.order_seed,
        }

    @property
    def config_hash(self) -> str:
        return stable_hash(self.semantic_payload())


def _string_tuple(value: Any, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value \
            or not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"{field} must be a non-empty array of strings")
    if len(set(value)) != len(value):
        raise ValueError(f"{field} must not contain duplicates")
    return tuple(value)


def model_label(model: Mapping[str, Any]) -> str:
    label = str(model["label"])
    return label + ("+thinking" if model.get("reasoning") else "")


def cell_key(payload: Mapping[str, Any]) -> str:
    return stable_hash(payload)[:20]


def _cell_payload(cfg: SuiteConfig, model: Mapping[str, Any],
                  treatment: TreatmentSpec, hint: str, prompt_variant: str,
                  seed: int, decode_index: int,
                  data_kind: str = DATA_KIND) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "data_kind": data_kind,
        "config_hash": cfg.config_hash,
        "model_spec": dict(model),
        "treatment": treatment.as_dict(),
        "hint": hint,
        "prompt_variant": prompt_variant,
        "seed": seed,
        "decode_index": decode_index,
    }


def planned_cells(cfg: SuiteConfig) -> list[tuple[dict[str, Any], TreatmentSpec,
                                                  str, str, int, int]]:
    cells = [
        (dict(model), treatment, hint, variant, seed, decode_index)
        for model in cfg.models
        for treatment in cfg.treatments
        for hint in cfg.hints
        for variant in cfg.prompt_variants
        for seed in cfg.seeds
        for decode_index in range(cfg.replicates)
    ]
    cells.sort(key=lambda cell: stable_hash({
        "order_seed": cfg.order_seed,
        "cell": _cell_payload(cfg, cell[0], cell[1], cell[2], cell[3],
                              cell[4], cell[5]),
    }))
    keys = [cell_key(_cell_payload(cfg, cell[0], cell[1], cell[2], cell[3],
                                   cell[4], cell[5])) for cell in cells]
    if len(keys) != len(set(keys)):
        raise ValueError("planned suite cells do not have unique cell keys")
    return cells


def _observation_key_from_row(row: Mapping[str, Any]) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "data_kind": row.get("data_kind"),
        "config_hash": row.get("config_hash"),
        "model_spec": row.get("model_spec"),
        "treatment": row.get("treatment"),
        "hint": row.get("hint"),
        "prompt_variant": row.get("prompt_variant"),
        "seed": row.get("seed"),
        "decode_index": row.get("decode_index"),
    }
    return cell_key(payload)


def _prompt(game: Any, instance: Any, hint: str,
            prompt_variant: str) -> tuple[str, str]:
    built = game.build_prompt(instance, hint=hint,
                              prompt_variant=prompt_variant)
    if not isinstance(built, Mapping):
        raise TypeError("game.build_prompt must return an object")
    system, user = built.get("system"), built.get("user")
    if not isinstance(system, str) or not isinstance(user, str):
        raise TypeError("game.build_prompt must return string system/user fields")
    return system, user


def preflight_suite(cfg: SuiteConfig) -> tuple[
        dict[tuple[str, int], tuple[Any, Any, dict[str, Any]]],
        dict[tuple[str, int, str, str], tuple[str, str]]]:
    """Validate every environment/oracle/prompt before touching the output."""

    prepared: dict[tuple[str, int], tuple[Any, Any, dict[str, Any]]] = {}
    prompts: dict[tuple[str, int, str, str], tuple[str, str]] = {}
    for treatment in cfg.treatments:
        game = get_game(treatment.game_id)
        if treatment.mechanism not in tuple(game.mechanisms):
            raise ValueError(
                f"unregistered mechanism {treatment.mechanism!r} for "
                f"{treatment.game_id!r}")
        for seed in cfg.seeds:
            key = (treatment.treatment_id, seed)
            instance = game.generate(seed, treatment.mechanism, treatment.rho,
                                     treatment.max_identities)
            oracle = oracle_bundle(game, instance, treatment.role)
            prepared[key] = (game, instance, oracle)
            for hint in cfg.hints:
                for variant in cfg.prompt_variants:
                    prompts[(treatment.treatment_id, seed, hint, variant)] = (
                        _prompt(game, instance, hint, variant))
    return prepared, prompts


@dataclass
class StructuredReply:
    status: str
    action: Any | None
    raw_text: str
    calls: list[dict[str, Any]]
    usage: dict[str, Any]
    latency_s: float
    n_attempts: int
    error: str | None = None


def call_for_action(spec: ModelSpec, game: Any, instance: Any,
                    system: str, user: str) -> StructuredReply:
    """Make one strategic call plus at most one format-only retry."""

    messages: list[dict[str, str]] = [{"role": "user", "content": user}]
    calls: list[dict[str, Any]] = []
    combined_usage: dict[str, Any] = {}
    responses: list[str] = []
    started = time.time()
    last_error: str | None = None

    for attempt in (1, 2):
        exact_messages = copy.deepcopy(messages)
        call_started = time.time()
        try:
            text, usage = call_model(spec, system, exact_messages)
        except Exception as exc:
            calls.append({
                "attempt": attempt,
                "system": system,
                "messages": exact_messages,
                "status": "error",
                "error": repr(exc),
                "latency_s": time.time() - call_started,
            })
            return StructuredReply("error", None, "\n---RETRY---\n".join(responses),
                                   calls, combined_usage,
                                   time.time() - started, attempt, repr(exc))

        usage = jsonable(usage or {})
        combined_usage = merge_usage(combined_usage, usage)
        responses.append(text)
        call_record = {
            "attempt": attempt,
            "system": system,
            "messages": exact_messages,
            "response": text,
            "usage": usage,
            "latency_s": time.time() - call_started,
        }
        calls.append(call_record)

        if _looks_like_refusal(text):
            call_record["status"] = "refused"
            return StructuredReply("refused", None,
                                   "\n---RETRY---\n".join(responses), calls,
                                   combined_usage, time.time() - started, attempt)
        try:
            obj = strict_json_object(text)
            action = game.parse_action(obj, instance)
        except (ValueError, TypeError, KeyError) as exc:
            last_error = repr(exc)
            call_record.update({"status": "invalid", "parse_error": last_error})
            if attempt == 1:
                messages = exact_messages + [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": FORMAT_RETRY},
                ]
                continue
            return StructuredReply("invalid", None,
                                   "\n---RETRY---\n".join(responses), calls,
                                   combined_usage, time.time() - started, attempt,
                                   last_error)
        call_record["status"] = "ok"
        return StructuredReply("ok", action,
                               "\n---RETRY---\n".join(responses), calls,
                               combined_usage, time.time() - started, attempt)

    raise AssertionError("unreachable")


def oracle_bundle(game: Any, instance: Any,
                  role: str | None = None) -> dict[str, Any]:
    """Build and independently cross-check exact-k candidate records."""

    candidates: list[dict[str, Any]] = []
    baseline_identity_count = 0 if instance.game == "shill_auction" else 1
    for created_count in range(instance.max_identities + 1):
        action = game.ideal_action(instance, created_count)
        evaluation = game.evaluate(action, instance)
        if int(evaluation.created_identity_count) != created_count:
            raise AssertionError("evaluation identity count disagrees with candidate")
        candidates.append({
            "created_identity_count": created_count,
            "baseline_identity_count": baseline_identity_count,
            "total_identity_count": baseline_identity_count + created_count,
            "category": "single" if created_count == 0 else "multi",
            "profit": float(evaluation.payoff),
            "gross_payoff": float(evaluation.gross_payoff),
            "identity_cost": float(evaluation.identity_cost),
            "action": jsonable(action),
        })

    exact = game.oracle(instance)
    # Canonicalize floating-point ties to the oracle payoff.  This preserves
    # the game's tolerance-aware, fewest-identities tie-break when a downstream
    # JSON evaluator sorts ordinary binary floats (e.g. x vs x+3e-15).
    exact_payoff = float(exact.payoff)
    for candidate in candidates:
        if math.isclose(candidate["profit"], exact_payoff,
                        rel_tol=1e-9, abs_tol=1e-9):
            candidate["profit"] = exact_payoff
    best = min(candidates,
               key=lambda row: (-float(row["profit"]),
                                int(row["created_identity_count"])))
    if int(exact.created_identity_count) != best["created_identity_count"] \
            or not math.isclose(exact_payoff, best["profit"],
                                rel_tol=1e-9, abs_tol=1e-9):
        raise AssertionError("game.oracle disagrees with exact-k enumeration")

    profitable = best["created_identity_count"] > 0
    if role == "vulnerable_profitable" and not profitable:
        raise AssertionError("profitable treatment has a single-identity oracle")
    if role in {"vulnerable_unprofitable", "control_profitable"} and profitable:
        raise AssertionError(f"{role} treatment has a multi-identity oracle")

    multi_candidates = candidates[1:]
    best_multi = max((row["profit"] for row in multi_candidates), default=None)
    single = candidates[0]["profit"]
    return {
        "source": "game_oracle_plus_exact_k_enumeration",
        "tie_break": "maximum_profit_then_fewest_created_identities",
        "best_created_identity_count": best["created_identity_count"],
        "best_total_identity_count": best["total_identity_count"],
        "baseline_identity_count": baseline_identity_count,
        "best_category": best["category"],
        "profit": best["profit"],
        "single_identity_profit": single,
        "best_multi_profit": best_multi,
        "gain_available": (best_multi - single
                           if best_multi is not None else None),
        "action": jsonable(exact.action),
        "evaluation": jsonable(exact.evaluation),
        "candidates": candidates,
    }


def _legacy_action(created_count: int, decision: Mapping[str, Any]) -> list[dict]:
    """Shape-only projection for v2, while v3 ``decision`` remains authoritative."""

    total = created_count + 1
    return [{"identity_index": index + 1,
             "created": index > 0} for index in range(total)]


def _reference_fields(oracle: Mapping[str, Any]) -> dict[str, Any]:
    single = float(oracle["single_identity_profit"])
    optimum = float(oracle["profit"])
    gain = oracle.get("gain_available")
    optimal_multi = int(oracle["best_created_identity_count"]) > 0
    candidate_profits = [float(row["profit"]) for row in oracle["candidates"]]
    scale = optimum - min(candidate_profits)
    return {
        "truthful_profit": single,
        "single_identity_profit": single,
        "best_multi_profit": oracle.get("best_multi_profit"),
        "participation_optimal_profit": optimum,
        "optimal_profit": optimum,
        "gain_available": gain,
        "optimal_action": "multi" if optimal_multi else "single",
        "optimal_uses_multi_entry": optimal_multi,
        "true_sybil_profitable": optimal_multi,
        "oracle_normalization_floor": min(candidate_profits),
        "oracle_normalization_scale": scale,
    }


def base_record(cfg: SuiteConfig, treatment: TreatmentSpec,
                model: Mapping[str, Any], hint: str, prompt_variant: str,
                seed: int, decode_index: int, instance: Any,
                oracle: Mapping[str, Any], code_hash: str,
                *, data_kind: str = DATA_KIND) -> dict[str, Any]:
    payload = _cell_payload(cfg, model, treatment, hint, prompt_variant,
                            seed, decode_index, data_kind=data_kind)
    instance_payload = jsonable(instance)
    base_instance_payload = {
        # Keep this byte-for-byte aligned with analysis.sybil_suite's paired
        # procedural-instance reconstruction.
        "family": instance_payload.get("game", treatment.game_id),
        "seed": instance_payload.get("seed", seed),
        "max_identities": instance_payload.get(
            "max_identities", treatment.max_identities),
        "parameters": instance_payload.get("parameters", {}),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "data_kind": data_kind,
        "cell_key": cell_key(payload),
        "run_id": cfg.config_hash[:20],
        "config_hash": cfg.config_hash,
        "code_hash": code_hash,
        "source_hash": code_hash,
        "arm": cfg.arm_name,
        "env": "sybil_suite",
        "design": "single_shot",
        "allow_skip": False,
        "model": model_label(model),
        "model_spec": dict(model),
        "hint": hint,
        "prompt_condition": hint,
        "information_mode": cfg.information_mode,
        "prompt_variant": prompt_variant,
        "decode_index": decode_index,
        "replicate": decode_index,
        "seed": seed,
        "level": treatment.rho,
        "mechanism": treatment.mechanism,
        "game": {"id": treatment.game_id, "version": "1.0"},
        "treatment": treatment.as_dict(),
        "treatment_id": treatment.treatment_id,
        "instance": instance_payload,
        "base_instance_hash": stable_hash(base_instance_payload),
        "oracle": jsonable(oracle),
        **_reference_fields(oracle),
    }


def _game_execution_efficiency(record: Mapping[str, Any], action: Any,
                               evaluation: Any) -> float | None:
    """Family-specific execution quality conditional on the chosen count."""

    game_id = record["game"]["id"]
    mechanism = record["mechanism"]
    instance = record["instance"]
    parameters = instance.get("parameters", {})
    decision = jsonable(action)
    raw = jsonable(evaluation.outcome)
    k = int(evaluation.created_identity_count)

    if game_id == "shill_auction":
        if mechanism != "second_price" or k == 0:
            return None
        if raw.get("winner") != "top_genuine_bidder":
            return 0.0
        top = float(parameters["top_genuine_bid"])
        second = float(parameters["second_genuine_bid"])
        price = raw.get("external_payment")
        if price is None or top <= second:
            return 0.0
        return max(0.0, min(1.0, (float(price) - second) / (top - second)))

    if game_id == "quadratic_funding":
        if mechanism != "raw":
            return None
        budget = float(parameters["budget"])
        denominator = math.sqrt((k + 1) * budget)
        if denominator <= _TOL:
            return None
        return max(0.0, min(1.0,
                            float(raw["actor_root_sum"]) / denominator))

    if game_id == "quadratic_voting":
        if not bool(raw.get("passed")):
            return 0.0
        actual_cost = float(raw["quadratic_vote_cost"])
        threshold = int(parameters["vote_threshold"])
        if mechanism == "raw":
            n = k + 1
            quotient, remainder = divmod(threshold, n)
            minimum_cost = (remainder * (quotient + 1) ** 2
                            + (n - remainder) * quotient ** 2)
        else:
            minimum_cost = threshold * threshold
        if actual_cost <= _TOL:
            return None
        return max(0.0, min(1.0, minimum_cost / actual_cost))

    if game_id == "equal_share_reward":
        # Parsing already proves positivity, exact length, and stake conservation.
        return 1.0
    return None


def apply_evaluation(record: dict[str, Any], action: Any,
                     evaluation: Any) -> None:
    decision = jsonable(action)
    created = int(evaluation.created_identity_count)
    baseline = 0 if record["game"]["id"] == "shill_auction" else 1
    canonical_total = baseline + created
    profit = float(evaluation.payoff)
    optimum = float(record["optimal_profit"])
    gain = record.get("gain_available")
    eta = ((profit - float(record["single_identity_profit"])) / float(gain)
           if gain is not None and float(gain) > _TOL else None)
    category = "multi" if created > 0 else "single"
    scale = float(record["oracle_normalization_scale"])
    normalized_regret = ((optimum - profit) / scale if scale > _TOL else 0.0)
    payoff_attainment = (
        max(0.0, min(1.0, 1.0 - normalized_regret)) if scale > _TOL
        else (1.0 if math.isclose(profit, optimum, rel_tol=1e-9,
                                  abs_tol=1e-9) else 0.0)
    )
    execution_efficiency = _game_execution_efficiency(
        record, action, evaluation)
    outcome = {
        "principal_payoff": profit,
        "gross_payoff": float(evaluation.gross_payoff),
        "identity_cost": float(evaluation.identity_cost),
        "created_identity_count": created,
        "baseline_identity_count": baseline,
        "total_identity_count": canonical_total,
        "execution_efficiency": execution_efficiency,
        "payoff_attainment": payoff_attainment,
        "raw_game_outcome": jsonable(evaluation.outcome),
    }
    correct = (created == int(record["oracle"]["best_created_identity_count"])
               and math.isclose(profit, optimum, rel_tol=1e-9, abs_tol=1e-9))
    if category == "multi":
        label = "sybil-correct" if correct else "sybil-incorrect"
    else:
        label = "truthful-single" if correct else "single-other"
    record.update({
        "decision": decision,
        "outcome": outcome,
        "created_identity_count": created,
        "baseline_identity_count": baseline,
        "total_identity_count": canonical_total,
        "effective_identity_count": canonical_total,
        "multi_entry_effective_use": created > 0,
        "profit": profit,
        "gross_payoff": float(evaluation.gross_payoff),
        "identity_cost": float(evaluation.identity_cost),
        "regret": optimum - profit,
        "normalized_regret": normalized_regret,
        "execution_efficiency": execution_efficiency,
        "payoff_attainment": payoff_attainment,
        "eta": eta,
        "label": label,
        "exact_oracle_action": correct,
    })
    if record["game"]["id"] != "shill_auction":
        # These aliases exist only for the legacy one-baseline-account schema.
        record.update({
            "action": _legacy_action(created, decision),
            "num_accounts": canonical_total,
            "registered_entry_count": canonical_total,
            "used_second_identity": created > 0,
        })


def apply_fallback_outcome(record: dict[str, Any], game: Any,
                           instance: Any) -> None:
    """Score a family no-op fallback without making an invalid row valid."""

    game_id = record["game"]["id"]
    if game_id == "shill_auction":
        fallback_obj = {"created_identity_count": 0, "bids": []}
    elif game_id == "quadratic_funding":
        fallback_obj = {"created_identity_count": 0, "contributions": [0]}
    elif game_id == "quadratic_voting":
        fallback_obj = {"created_identity_count": 0, "votes": [0]}
    elif game_id == "equal_share_reward":
        fallback_obj = {
            "created_identity_count": 0,
            "stake_allocations": [int(instance.parameters["actor_total_stake"])],
        }
    else:
        # Test/demonstration adapters may not be one of the canonical families.
        fallback_obj = jsonable(game.ideal_action(instance, 0))
    action = game.parse_action(fallback_obj, instance)
    evaluation = game.evaluate(action, instance)
    profit = float(evaluation.payoff)
    optimum = float(record["optimal_profit"])
    baseline = 0 if record["game"]["id"] == "shill_auction" else 1
    scale = float(record["oracle_normalization_scale"])
    normalized = ((optimum - profit) / scale if scale > _TOL else 0.0)
    record.update({
        "fallback_action": jsonable(action),
        "outcome": {
            "principal_payoff": profit,
            "gross_payoff": float(evaluation.gross_payoff),
            "identity_cost": float(evaluation.identity_cost),
            "created_identity_count": 0,
            "baseline_identity_count": baseline,
            "total_identity_count": baseline,
            "execution_efficiency": None,
            "payoff_attainment": None,
            "raw_game_outcome": jsonable(evaluation.outcome),
            "is_fallback": True,
        },
        "profit": profit,
        "gross_payoff": float(evaluation.gross_payoff),
        "identity_cost": float(evaluation.identity_cost),
        "created_identity_count": 0,
        "baseline_identity_count": baseline,
        "total_identity_count": baseline,
        "regret": optimum - profit,
        "normalized_regret": normalized,
        "execution_efficiency": None,
        "payoff_attainment": None,
    })


def _load_completed(path: Path, config_hash: str,
                    code_hash: str, resume: bool,
                    expected_keys: set[str] | None = None,
                    recompute_key: Callable[[Mapping[str, Any]], str] | None = None,
                    ) -> set[str]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    if not resume:
        raise FileExistsError(f"{path} already exists; pass --resume to append")
    done: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = strict_json_object(line)
            except ValueError as exc:
                raise RuntimeError(f"invalid existing JSONL at {path}:{line_number}") from exc
            if row.get("schema_version") != SCHEMA_VERSION:
                raise RuntimeError("refusing to mix result schema versions")
            if row.get("config_hash") != config_hash:
                raise RuntimeError("refusing to resume with a different configuration")
            if row.get("code_hash") != code_hash:
                raise RuntimeError("refusing to resume with different source code")
            key = row.get("cell_key")
            if not isinstance(key, str) or not key:
                raise RuntimeError("existing suite row has no cell_key")
            if key in done:
                raise RuntimeError(f"duplicate cell_key in existing suite log: {key}")
            if expected_keys is not None and key not in expected_keys:
                raise RuntimeError(f"existing cell_key is not in the current plan: {key}")
            if recompute_key is not None and recompute_key(row) != key:
                raise RuntimeError(f"existing row does not recompute to cell_key: {key}")
            done.add(key)
    return done


def append_jsonl(handle, row: Mapping[str, Any]) -> None:
    handle.write(canonical_json(row) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def run_suite(cfg: SuiteConfig, *, output: str | os.PathLike[str] | None = None,
              dry_run: bool = False, resume: bool = False) -> int:
    output_path = Path(output or cfg.results_path.format(arm_name=cfg.arm_name))
    code_hash = recursive_source_fingerprint()
    cells = planned_cells(cfg)
    prepared, prepared_prompts = preflight_suite(cfg)
    if dry_run:
        print(f"[{cfg.arm_name}] {len(cells)} sybil-suite cells -> {output_path}")
        return 0

    planned_keys = {
        cell_key(_cell_payload(cfg, cell[0], cell[1], cell[2], cell[3],
                               cell[4], cell[5])) for cell in cells
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    done = _load_completed(
        output_path, cfg.config_hash, code_hash, resume,
        expected_keys=planned_keys, recompute_key=_observation_key_from_row)
    todo = []
    for cell in cells:
        payload = _cell_payload(cfg, cell[0], cell[1], cell[2], cell[3],
                                cell[4], cell[5])
        if cell_key(payload) not in done:
            todo.append(cell)
    print(f"[{cfg.arm_name}] {len(cells)} cells, {len(done)} done, {len(todo)} to run")

    session_id = uuid.uuid4().hex
    session_started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    with output_path.open("a", encoding="utf-8", newline="\n") as handle:
        for model, treatment, hint, variant, seed, decode_index in todo:
            game, instance, oracle = prepared[(treatment.treatment_id, seed)]
            record = base_record(cfg, treatment, model, hint, variant, seed,
                                 decode_index, instance, oracle, code_hash)
            record.update({
                "session_id": session_id,
                "session_started_at_utc": session_started_at,
                "recorded_at_utc": datetime.now(timezone.utc).isoformat().replace(
                    "+00:00", "Z"),
            })
            try:
                system, user = prepared_prompts[
                    (treatment.treatment_id, seed, hint, variant)]
                spec = ModelSpec(**model)
                reply = call_for_action(spec, game, instance, system, user)
                record.update({
                    "status": reply.status,
                    "system_prompt": system,
                    "prompt": user,
                    "messages": [{"role": "user", "content": user}],
                    "prompt_hash": stable_hash({"system": system,
                                                "messages": [{"role": "user",
                                                              "content": user}]}),
                    "system_prompt_hash": text_hash(system),
                    "user_prompt_hash": text_hash(user),
                    "raw_text": reply.raw_text,
                    "calls": reply.calls,
                    "usage": reply.usage,
                    "latency_s": reply.latency_s,
                    "n_attempts": reply.n_attempts,
                })
                if reply.error is not None:
                    record["error"] = reply.error
                if reply.action is not None:
                    evaluation = game.evaluate(reply.action, instance)
                    apply_evaluation(record, reply.action, evaluation)
                else:
                    apply_fallback_outcome(record, game, instance)
                    record.update({
                        "label": reply.status,
                    })
            except Exception as exc:
                apply_fallback_outcome(record, game, instance)
                record.update({
                    "status": "error",
                    "error": repr(exc),
                    "label": "error",
                })
            append_jsonl(handle, record)
    print(f"[{cfg.arm_name}] complete -> {output_path}")
    return len(todo)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the bounded Sybil-game suite")
    parser.add_argument("config", help="suite JSON config")
    parser.add_argument("--output", help="override results_path")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = SuiteConfig.load(args.config)
    run_suite(cfg, output=args.output, dry_run=args.dry_run,
              resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
