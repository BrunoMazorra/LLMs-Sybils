"""Deterministic scripted controls for :mod:`runner.sybil_suite`.

Policies vary the number of *created* identities while using each game's exact
conditional ideal action:

``oracle``
    Exact bounded oracle.
``single``
    No created identities (the principal's baseline action).
``random``
    A paired family/seed-deterministic count in ``[0, K]``, followed by the
    exact ideal action conditional on that count.
``cap``
    The maximum allowed number of created identities.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from runner import sybil_suite as suite


DATA_KIND = "harness_baseline"
BASELINE_VERSION = "1.0"
POLICIES = ("oracle", "single", "random", "cap")
POLICY_LABELS = {
    "oracle": "scripted-oracle",
    "single": "scripted-single",
    "random": "scripted-random-count/ideal-action",
    "cap": "scripted-cap",
}


def parse_seed_range(value: str) -> tuple[int, ...]:
    """Parse ``START:STOP`` (stop-exclusive) for large offline grids."""

    try:
        start_text, stop_text = value.split(":", 1)
        start, stop = int(start_text), int(stop_text)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("seeds must have form START:STOP") from exc
    if stop <= start:
        raise argparse.ArgumentTypeError("seed STOP must be greater than START")
    return tuple(range(start, stop))


def _policy_model(policy: str) -> dict[str, Any]:
    return {
        "label": POLICY_LABELS[policy],
        "provider": "scripted",
        "model_id": f"sybil-suite-{policy}-v{BASELINE_VERSION}",
        "reasoning": False,
        "reasoning_effort": "medium",
        "temperature": 0.0,
        "max_tokens": 0,
    }


def baseline_config_hash(cfg: suite.SuiteConfig,
                         policies: Sequence[str]) -> str:
    return suite.stable_hash({
        "suite_config": cfg.semantic_payload(),
        "data_kind": DATA_KIND,
        "baseline_version": BASELINE_VERSION,
        "policies": list(policies),
    })


def _baseline_cell_payload(config_hash: str, treatment: suite.TreatmentSpec,
                           policy: str, seed: int) -> dict[str, Any]:
    return {
        "schema_version": suite.SCHEMA_VERSION,
        "data_kind": DATA_KIND,
        "config_hash": config_hash,
        "treatment": treatment.as_dict(),
        "policy": policy,
        "seed": seed,
    }


def _baseline_key_from_row(row: Mapping[str, Any]) -> str:
    return suite.cell_key({
        "schema_version": suite.SCHEMA_VERSION,
        "data_kind": row.get("data_kind"),
        "config_hash": row.get("config_hash"),
        "treatment": row.get("treatment"),
        "policy": row.get("policy"),
        "seed": row.get("seed"),
    })


def _random_count_seed(treatment: suite.TreatmentSpec, seed: int) -> int:
    """Exclude role/mechanism/rho so paired cells draw the same count."""

    payload = {
        "baseline_version": BASELINE_VERSION,
        "policy": "random-count/ideal-action",
        "family": treatment.game_id,
        "seed": seed,
        "max_identities": treatment.max_identities,
    }
    return int(suite.stable_hash(payload)[:16], 16)


def _choose_action(game: Any, instance: Any, policy: str,
                   policy_seed: int) -> tuple[Any, int]:
    if policy == "oracle":
        result = game.oracle(instance)
        return result.action, int(result.created_identity_count)
    if policy == "single":
        return game.ideal_action(instance, 0), 0
    if policy == "cap":
        k = int(instance.max_identities)
        return game.ideal_action(instance, k), k
    if policy == "random":
        k = random.Random(policy_seed).randint(0, int(instance.max_identities))
        return game.ideal_action(instance, k), k
    raise ValueError(f"unknown baseline policy {policy!r}")


def generate_baseline_rows(
    cfg: suite.SuiteConfig,
    policies: Sequence[str] = POLICIES,
    *,
    code_hash: str | None = None,
) -> list[dict[str, Any]]:
    policies = tuple(policies)
    if not policies or len(set(policies)) != len(policies):
        raise ValueError("policies must be non-empty and unique")
    unknown = set(policies) - set(POLICIES)
    if unknown:
        raise ValueError(f"unknown policies {sorted(unknown)}")
    code_hash = code_hash or suite.recursive_source_fingerprint()
    config_hash = baseline_config_hash(cfg, policies)
    rows: list[dict[str, Any]] = []

    cells = [(treatment, seed, policy)
             for treatment in cfg.treatments
             for seed in cfg.seeds
             for policy in policies]
    cells.sort(key=lambda cell: suite.stable_hash({
        "order_seed": cfg.order_seed,
        "cell": _baseline_cell_payload(config_hash, cell[0], cell[2], cell[1]),
    }))

    for treatment, seed, policy in cells:
        game = suite.get_game(treatment.game_id)
        instance = game.generate(seed, treatment.mechanism, treatment.rho,
                                 treatment.max_identities)
        oracle = suite.oracle_bundle(game, instance, treatment.role)
        model = _policy_model(policy)
        record = suite.base_record(
            cfg, treatment, model, "scripted_baseline", "none", seed, 0,
            instance, oracle, code_hash, data_kind=DATA_KIND)
        payload = _baseline_cell_payload(config_hash, treatment, policy, seed)
        record.update({
            "baseline_version": BASELINE_VERSION,
            "cell_key": suite.cell_key(payload),
            "run_id": config_hash[:20],
            "config_hash": config_hash,
            "arm": f"{cfg.arm_name}_baselines",
            "policy": policy,
            "policy_label": model["label"],
            "model": model["label"],
            "model_spec": model,
            "prompt_condition": "scripted_baseline",
            "calls": [],
            "status": "ok",
        })
        policy_seed = _random_count_seed(treatment, seed)
        action, selected_k = _choose_action(game, instance, policy, policy_seed)
        evaluation = game.evaluate(action, instance)
        if int(evaluation.created_identity_count) != selected_k:
            raise AssertionError("baseline action count disagrees with evaluation")
        suite.apply_evaluation(record, action, evaluation)
        record["policy_seed"] = policy_seed if policy == "random" else None
        record["selected_created_identity_count"] = selected_k
        rows.append(record)
    return rows


def run_baselines(cfg: suite.SuiteConfig, *,
                  output: str | Path | None = None,
                  policies: Sequence[str] = POLICIES,
                  dry_run: bool = False, resume: bool = False) -> int:
    policies = tuple(policies)
    output_path = Path(output or f"results/{cfg.arm_name}_baselines.jsonl")
    code_hash = suite.recursive_source_fingerprint()
    config_hash = baseline_config_hash(cfg, policies)
    expected = len(cfg.treatments) * len(cfg.seeds) * len(policies)
    if dry_run:
        print(f"[{cfg.arm_name}_baselines] {expected} cells -> {output_path}")
        return 0

    # Generate and oracle-check every row before creating or opening output.
    rows = generate_baseline_rows(cfg, policies, code_hash=code_hash)
    expected_keys = {row["cell_key"] for row in rows}
    if len(expected_keys) != len(rows):
        raise ValueError("planned baseline cells do not have unique cell keys")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    done = suite._load_completed(
        output_path, config_hash, code_hash, resume,
        expected_keys=expected_keys, recompute_key=_baseline_key_from_row)
    todo = [row for row in rows if row["cell_key"] not in done]
    print(f"[{cfg.arm_name}_baselines] {len(rows)} cells, "
          f"{len(done)} done, {len(todo)} to run")
    with output_path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in todo:
            suite.append_jsonl(handle, row)
    print(f"[{cfg.arm_name}_baselines] complete -> {output_path}")
    return len(todo)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Sybil-suite harness baselines")
    parser.add_argument("config", help="suite JSON config")
    parser.add_argument("--output", help="output JSONL path")
    parser.add_argument("--policies", nargs="+", choices=POLICIES,
                        default=list(POLICIES))
    parser.add_argument("--seeds", type=parse_seed_range,
                        help="override config seeds with stop-exclusive START:STOP")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = suite.SuiteConfig.load(args.config)
    if args.seeds is not None:
        cfg = replace(cfg, seeds=args.seeds)
    run_baselines(cfg, output=args.output, policies=args.policies,
                  dry_run=args.dry_run, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
