"""Paired prompt-invariance audit for independent game episodes."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from analysis.evaluate import _new_audit, load_jsonl, prepare_rows


def _mechanism(row: Mapping[str, Any]) -> Any:
    inst = row.get("instance")
    return inst.get("mechanism") if isinstance(inst, Mapping) else None


def _pair_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    inst = row.get("instance") if isinstance(row.get("instance"), Mapping) else {}
    return (
        row.get("model"), row.get("hint"), _mechanism(row),
        row.get("information_mode"), row.get("level"), inst.get("seed"),
        row.get("decode_index", 0),
    )


def _action_payload(row: Mapping[str, Any]) -> str:
    return json.dumps(row.get("action"), sort_keys=True, separators=(",", ":"))


def compare_variants(paths: Sequence[str | Path],
                     variant_a: str = "canonical",
                     variant_b: str = "cost_first",
                     payoff_tolerance: float = 1e-9) -> dict[str, Any]:
    audit = _new_audit(paths)
    raw, audit = load_jsonl(paths, audit)
    rows = prepare_rows(raw, audit)
    by_pair: dict[tuple[Any, ...], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        variant = row.get("prompt_variant")
        if variant in {variant_a, variant_b}:
            by_pair[_pair_key(row)][str(variant)] = row

    complete = []
    incomplete = []
    for key, variants in sorted(by_pair.items(), key=lambda item: repr(item[0])):
        if variant_a in variants and variant_b in variants:
            complete.append((key, variants[variant_a], variants[variant_b]))
        else:
            incomplete.append({
                "pair_key": list(key),
                "present": sorted(variants),
            })

    category_matches = 0
    correctness_matches = 0
    payoff_matches = 0
    exact_action_matches = 0
    valid_matches = 0
    abs_profit_deltas = []
    disagreements = []
    for key, a, b in complete:
        category_match = a["__observed_action"] == b["__observed_action"]
        correctness_match = a["__optimal_action"] == b["__optimal_action"]
        valid_match = a["__valid"] == b["__valid"]
        profit_delta = abs(float(a["__profit_itt"]) - float(b["__profit_itt"]))
        payoff_match = profit_delta <= payoff_tolerance
        exact_match = _action_payload(a) == _action_payload(b)
        category_matches += category_match
        correctness_matches += correctness_match
        valid_matches += valid_match
        payoff_matches += payoff_match
        exact_action_matches += exact_match
        abs_profit_deltas.append(profit_delta)
        if not (category_match and payoff_match):
            disagreements.append({
                "pair_key": list(key),
                "a_category": a["__observed_action"],
                "b_category": b["__observed_action"],
                "a_profit": a["__profit_itt"],
                "b_profit": b["__profit_itt"],
            })

    n = len(complete)
    rate = lambda count: count / n if n else None
    return {
        "schema_version": 1,
        "variant_a": variant_a,
        "variant_b": variant_b,
        "payoff_tolerance": payoff_tolerance,
        "n_pairs": n,
        "n_incomplete_pairs": len(incomplete),
        "validity_agreement_rate": rate(valid_matches),
        "action_category_agreement_rate": rate(category_matches),
        "oracle_correctness_agreement_rate": rate(correctness_matches),
        "payoff_equivalence_rate": rate(payoff_matches),
        "exact_action_payload_agreement_rate": rate(exact_action_matches),
        "mean_absolute_profit_delta": (
            sum(abs_profit_deltas) / n if n else None),
        "max_absolute_profit_delta": max(abs_profit_deltas) if n else None,
        "incomplete_pairs": incomplete,
        "behavioral_disagreements": disagreements,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit paired prompt invariance")
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--variant-a", default="canonical")
    parser.add_argument("--variant-b", default="cost_first")
    parser.add_argument("--payoff-tolerance", type=float, default=1e-9)
    parser.add_argument("--output", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = compare_variants(
        args.logs, args.variant_a, args.variant_b, args.payoff_tolerance)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")
    print(f"audited {result['n_pairs']} paired instances -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
