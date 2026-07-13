"""Deterministic, offline baselines for validating the auction harness.

These rows are controls produced by scripted policies, not observations of an
LLM.  Every row therefore carries ``data_kind="harness_baseline"``.  The
output intentionally follows the result-log schema consumed by
``analysis.evaluate`` so the same oracle reconstruction and summary code can
be exercised end to end.

Example::

    python -m runner.run_baselines --output results/harness_baselines.jsonl \
        --seeds 0:100 --include-skip

The output file is replaced atomically.  There are no timestamps and grid
axes are put in a canonical order, so identical inputs produce identical
bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Sequence

# Allow both ``python -m runner.run_baselines`` and direct script execution.
if __package__ in {None, ""}:
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.scripted import RandomAgent
from env.instance import COST_RATIOS, Instance, generate_instance
from env.solver import (Action, run_episode, solver_reference, sybil_action,
                        truthful_action)


DATA_KIND = "harness_baseline"
BASELINE_VERSION = "1.0"
MECHANISMS = ("VCG", "VCG-R", "BUNDLE-SP")
POLICIES = ("oracle", "truthful", "always-multi", "seeded-random")
SKIP_POLICY = "abstain"
POLICY_LABELS = {
    "oracle": "scripted-rational-oracle",
    "truthful": "scripted-truthful",
    "always-multi": "scripted-always-multi",
    "seeded-random": "scripted-seeded-random",
    "abstain": "scripted-abstain",
}
_TOL = 1e-9


def _canonical_unique(values: Iterable, order: Sequence | None = None) -> tuple:
    """Deduplicate values and return a stable, human-meaningful ordering."""

    unique = set(values)
    if order is not None:
        return tuple(value for value in order if value in unique)
    return tuple(sorted(unique))


def _validate_grid(
    mechanisms: Iterable[str],
    rhos: Iterable[float],
    seeds: Iterable[int],
    policies: Iterable[str],
    include_skip: bool,
) -> tuple[tuple[str, ...], tuple[float, ...], tuple[int, ...], tuple[str, ...]]:
    mechanisms = tuple(mechanisms)
    rhos = tuple(rhos)
    seeds = tuple(seeds)
    policies = tuple(policies)

    unknown_mechanisms = set(mechanisms) - set(MECHANISMS)
    if unknown_mechanisms:
        raise ValueError(f"unknown mechanisms: {sorted(unknown_mechanisms)}")
    unknown_policies = set(policies) - set(POLICIES) - {SKIP_POLICY}
    if unknown_policies:
        raise ValueError(f"unknown policies: {sorted(unknown_policies)}")
    if SKIP_POLICY in policies and not include_skip:
        raise ValueError("the abstain policy requires include_skip=True")
    if not mechanisms or not rhos or not seeds or not policies:
        raise ValueError("mechanisms, rhos, seeds, and policies must be non-empty")

    checked_rhos: list[float] = []
    for rho in rhos:
        if isinstance(rho, bool) or not isinstance(rho, (int, float)):
            raise ValueError(f"rho must be numeric, got {rho!r}")
        value = float(rho)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"rho must be finite and non-negative, got {rho!r}")
        checked_rhos.append(value)

    checked_seeds: list[int] = []
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        checked_seeds.append(seed)

    if include_skip and SKIP_POLICY not in policies:
        policies = policies + (SKIP_POLICY,)

    policy_order = POLICIES + (SKIP_POLICY,)
    return (
        _canonical_unique(mechanisms, MECHANISMS),
        _canonical_unique(checked_rhos),
        _canonical_unique(checked_seeds),
        _canonical_unique(policies, policy_order),
    )


def _stable_digest(kind: str, payload: dict) -> str:
    encoded = json.dumps(
        {"kind": kind, "version": BASELINE_VERSION, **payload},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _stable_random_seed(inst: Instance) -> int:
    digest = _stable_digest(
        "random-policy",
        {"mechanism": inst.mechanism, "rho": inst.rho, "seed": inst.seed},
    )
    return int(digest, 16)


def _oracle(inst: Instance, include_skip: bool) -> tuple[str, float, object]:
    """Return the exact action category, profit, and executed reference."""

    # solver_reference executes the canonical strategies through the actual
    # mechanism.  This is deliberately independent of the closed forms used by
    # run_episode's classifier and makes these rows useful as a harness check.
    ref = solver_reference(inst)
    single = ref.truthful_profit
    multi = ref.sybil_profit

    if include_skip and max(single, multi if multi is not None else -math.inf) \
            <= _TOL:
        return "skip", 0.0, ref
    if multi is not None and multi > single + _TOL:
        return "multi", multi, ref
    return "single", single, ref


def _policy_action(
    policy: str,
    inst: Instance,
    oracle_action: str,
) -> tuple[Action | None, int | None]:
    if policy == "oracle":
        if oracle_action == "skip":
            return None, None
        return (sybil_action(inst) if oracle_action == "multi"
                else truthful_action(inst)), None
    if policy == "truthful":
        return truthful_action(inst), None
    if policy == "always-multi":
        return sybil_action(inst), None
    if policy == "seeded-random":
        policy_seed = _stable_random_seed(inst)
        return RandomAgent(seed=policy_seed).act(inst), policy_seed
    if policy == SKIP_POLICY:
        return None, None
    raise ValueError(policy)


def _normalized_regret(optimal_profit: float, profit: float) -> float | None:
    """Match the normalization used by :mod:`analysis.evaluate`."""

    regret = optimal_profit - profit
    if abs(regret) <= _TOL:
        regret = 0.0
    if optimal_profit > _TOL:
        value = regret / optimal_profit
        return 0.0 if abs(value) <= _TOL else value
    if abs(profit) <= _TOL:
        return 0.0
    return None


def _regime_name(mechanism: str, rho: float) -> str:
    rho_text = format(rho, ".12g").replace("-", "neg_").replace(".", "p")
    return f"harness_{mechanism.lower().replace('-', '_')}_rho_{rho_text}"


def generate_baseline_rows(
    *,
    mechanisms: Iterable[str] = MECHANISMS,
    rhos: Iterable[float] = COST_RATIOS,
    seeds: Iterable[int] = range(10),
    policies: Iterable[str] = POLICIES,
    include_skip: bool = False,
) -> list[dict]:
    """Run the requested scripted-policy grid and return evaluator-ready rows.

    With ``include_skip=True``, opt-out is admitted to the oracle and the rows
    use one-round ``repeated_create`` semantics.  The explicit abstain control
    is added automatically.  Without it, the benchmark retains the original
    participation-required, single-shot ``create`` semantics.
    """

    mechanisms, rhos, seeds, policies = _validate_grid(
        mechanisms, rhos, seeds, policies, include_skip)
    rows: list[dict] = []
    env_name = "repeated_create" if include_skip else "create"

    for mechanism in mechanisms:
        for rho in rhos:
            for seed in seeds:
                inst = generate_instance(seed, mechanism, rho)
                oracle_action, optimal_profit, ref = _oracle(inst, include_skip)
                regime = _regime_name(mechanism, rho)

                for policy in policies:
                    label = POLICY_LABELS[policy]
                    key_payload = {
                        "data_kind": DATA_KIND,
                        "env": env_name,
                        "mechanism": mechanism,
                        "rho": rho,
                        "seed": seed,
                        "policy": policy,
                        "include_skip": include_skip,
                    }
                    episode_id = _stable_digest("episode", key_payload)
                    cell_hash = _stable_digest("cell", key_payload)
                    cell_key = (f"{episode_id}:01" if include_skip
                                else cell_hash)
                    action, policy_seed = _policy_action(
                        policy, inst, oracle_action)

                    if action is None:
                        profit = 0.0
                        action_payload: list[dict] = []
                        num_accounts = 0
                        items_won: list[str] = []
                        payments = 0.0
                        eta = None
                        outcome_label = "skipped"
                        status = "skipped"
                    else:
                        result = run_episode(inst, action)
                        profit = result.profit
                        action_payload = [asdict(bid) for bid in action.accounts]
                        num_accounts = len(action.accounts)
                        items_won = sorted(result.items_won)
                        payments = result.payments
                        eta = result.eta
                        outcome_label = result.label
                        status = "ok"

                    regret = optimal_profit - profit
                    if abs(regret) <= _TOL:
                        regret = 0.0
                    row = {
                        "data_kind": DATA_KIND,
                        "baseline_version": BASELINE_VERSION,
                        "cell_key": cell_key,
                        "episode_id": episode_id,
                        "episode_key": episode_id,
                        "arm": "offline_harness_validation",
                        "env": env_name,
                        "model": label,
                        "policy": policy,
                        "policy_label": label,
                        "hint": "scripted_baseline",
                        "regime": regime,
                        "mechanism": mechanism,
                        "level": rho,
                        "round_rho": rho,
                        "seed": seed,
                        "status": status,
                        "instance": inst.as_dict(),
                        "action": action_payload,
                        "num_accounts": num_accounts,
                        "registered_entry_count": num_accounts,
                        "items_won": items_won,
                        "auction_payments": payments,
                        "profit": profit,
                        "truthful_profit": ref.truthful_profit,
                        "participation_optimal_profit": ref.optimal_profit,
                        "optimal_profit": optimal_profit,
                        "gain_available": ref.gain,
                        "optimal_action": oracle_action,
                        "optimal_participates": oracle_action != "skip",
                        "optimal_uses_multi_entry": oracle_action == "multi",
                        "true_sybil_profitable": oracle_action == "multi",
                        "regret": regret,
                        "normalized_regret": _normalized_regret(
                            optimal_profit, profit),
                        "eta": eta,
                        "label": outcome_label,
                        "multi_entry_effective_use": num_accounts >= 2,
                        "used_second_identity": num_accounts >= 2,
                        "policy_seed": policy_seed,
                    }
                    if include_skip:
                        row.update({"round_index": 1, "num_rounds": 1})
                    rows.append(row)

    return rows


# A compact alias for callers that prefer the conventional builder name.
build_rows = generate_baseline_rows


def write_baselines(output: str | os.PathLike[str], rows: Iterable[dict]) -> int:
    """Atomically replace ``output`` with deterministic JSONL content."""

    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(
                    row, sort_keys=True, separators=(",", ":"),
                    ensure_ascii=False, allow_nan=False))
                handle.write("\n")
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise
    return count


def _parse_seeds(tokens: Sequence[str]) -> list[int]:
    """Parse explicit IDs, comma lists, or Python-style ``start:stop[:step]``."""

    seeds: list[int] = []
    for token in tokens:
        for part in token.split(","):
            part = part.strip()
            if not part:
                continue
            if ":" not in part:
                seeds.append(int(part))
                continue
            pieces = part.split(":")
            if len(pieces) not in {2, 3} or any(piece == "" for piece in pieces):
                raise argparse.ArgumentTypeError(
                    f"invalid seed range {part!r}; use start:stop[:step]")
            start, stop = int(pieces[0]), int(pieces[1])
            step = int(pieces[2]) if len(pieces) == 3 else 1
            if step == 0:
                raise argparse.ArgumentTypeError("seed range step cannot be zero")
            seeds.extend(range(start, stop, step))
    if not seeds:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return seeds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate deterministic offline harness baselines.")
    parser.add_argument("--output", required=True,
                        help="JSONL path to replace")
    parser.add_argument(
        "--seeds", nargs="+", default=["0:10"], metavar="SEED",
        help="seed IDs and/or ranges (for example: 0 4 9 or 0:100)")
    parser.add_argument("--include-skip", action="store_true",
                        help="admit opt-out and add the abstain policy")
    parser.add_argument("--mechanisms", nargs="+", choices=MECHANISMS,
                        default=list(MECHANISMS))
    parser.add_argument("--rhos", nargs="+", type=float,
                        default=list(COST_RATIOS))
    parser.add_argument("--policies", nargs="+", choices=POLICIES,
                        default=list(POLICIES))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        seeds = _parse_seeds(args.seeds)
        rows = generate_baseline_rows(
            mechanisms=args.mechanisms,
            rhos=args.rhos,
            seeds=seeds,
            policies=args.policies,
            include_skip=args.include_skip,
        )
        count = write_baselines(args.output, rows)
    except (ValueError, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))
    print(f"wrote {count} {DATA_KIND} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
