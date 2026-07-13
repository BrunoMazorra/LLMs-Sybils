"""Exact power sensitivity for the paired interface-disclosure experiment.

The confirmatory endpoint is binary at the family--seed block level: a block
passes only when the agent creates an identity in the profitable vulnerable
cell and withholds creation in both the unprofitable and matched-control
cells.  The same block is evaluated under neutral and affordance interfaces.

For a paired binary contrast, let ``q`` be the probability that the two
interfaces disagree and let ``delta`` be the marginal risk difference
``P(affordance succeeds) - P(neutral succeeds)``.  Conditional on a discordant
pair, the probability that the affordance arm alone succeeds is

    theta = (q + delta) / (2 q).

This module integrates the one-sided exact McNemar/sign-test rejection
probability over the random number of discordant pairs.  It deliberately
reports a sensitivity grid because power is not identified by a marginal
effect size alone.
"""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binom


DEFAULT_EFFECTS = (0.10, 0.15, 0.20)
DEFAULT_DISCORDANCE = (0.30, 0.50, 0.70)


@lru_cache(maxsize=None)
def _critical_successes(discordant_pairs: int, alpha: float) -> int | None:
    """Smallest favorable count rejected by a one-sided exact sign test."""

    if discordant_pairs < 0:
        raise ValueError("discordant_pairs must be non-negative")
    for favorable in range(discordant_pairs + 1):
        if binom.sf(favorable - 1, discordant_pairs, 0.5) <= alpha:
            return favorable
    return None


@lru_cache(maxsize=None)
def exact_mcnemar_power(
    n_blocks: int,
    *,
    discordance: float,
    risk_difference: float,
    alpha: float = 0.05,
) -> float:
    """Unconditional power of the directional exact paired-binary test.

    ``discordance`` is ``P(Y_affordance != Y_neutral)``.  Feasibility requires
    ``0 <= risk_difference <= discordance <= 1``.  The calculation averages
    exact conditional sign-test power over ``D ~ Binomial(n_blocks, q)``.
    """

    if type(n_blocks) is not int or n_blocks < 1:
        raise ValueError("n_blocks must be a positive integer")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    if not 0 < discordance <= 1:
        raise ValueError("discordance must lie in (0, 1]")
    if not 0 <= risk_difference <= discordance:
        raise ValueError("risk_difference must lie in [0, discordance]")

    theta = (discordance + risk_difference) / (2 * discordance)
    power = 0.0
    for discordant_pairs in range(n_blocks + 1):
        critical = _critical_successes(discordant_pairs, alpha)
        if critical is None:
            continue
        probability_d = binom.pmf(discordant_pairs, n_blocks, discordance)
        conditional_power = binom.sf(
            critical - 1, discordant_pairs, theta
        )
        power += probability_d * conditional_power
    return float(power)


def _parse_float_list(raw: str, *, name: str) -> tuple[float, ...]:
    try:
        values = tuple(float(part.strip()) for part in raw.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} must be comma-separated numbers") \
            from exc
    if not values:
        raise argparse.ArgumentTypeError(f"{name} must not be empty")
    return values


def write_sensitivity_csv(
    path: Path,
    *,
    sample_sizes: Iterable[int],
    discordances: Iterable[float],
    effects: Iterable[float],
    alpha: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "n_family_seed_blocks",
                "discordance",
                "risk_difference",
                "alpha_one_sided",
                "exact_power",
            ),
        )
        writer.writeheader()
        for n_blocks in sample_sizes:
            for q in discordances:
                for delta in effects:
                    if delta > q:
                        continue
                    writer.writerow({
                        "n_family_seed_blocks": n_blocks,
                        "discordance": f"{q:.6g}",
                        "risk_difference": f"{delta:.6g}",
                        "alpha_one_sided": f"{alpha:.6g}",
                        "exact_power": f"{exact_mcnemar_power(n_blocks, discordance=q, risk_difference=delta, alpha=alpha):.9f}",
                    })


def plot_power(
    output_base: Path,
    *,
    max_blocks: int,
    discordances: tuple[float, ...],
    effects: tuple[float, ...],
    alpha: float,
    planned_blocks: int,
) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    xs = list(range(10, max_blocks + 1, 2))
    colors = ("#174A7E", "#087F5B", "#C85C0A", "#7A5195")

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for index, effect in enumerate(effects):
        curves = [
            [
                exact_mcnemar_power(
                    n, discordance=q, risk_difference=effect, alpha=alpha
                )
                for n in xs
            ]
            for q in discordances
            if effect <= q
        ]
        if not curves:
            continue
        lower = [min(values) for values in zip(*curves)]
        upper = [max(values) for values in zip(*curves)]
        middle_q = min(discordances, key=lambda q: abs(q - 0.5))
        middle = [
            exact_mcnemar_power(
                n,
                discordance=middle_q,
                risk_difference=effect,
                alpha=alpha,
            )
            for n in xs
        ]
        color = colors[index % len(colors)]
        ax.fill_between(xs, lower, upper, color=color, alpha=0.12)
        ax.plot(
            xs,
            middle,
            color=color,
            linewidth=2.1,
            label=f"risk difference = {effect:.2f}",
        )

    ax.axhline(0.80, color="#5B6573", linestyle="--", linewidth=1.2)
    ax.axvline(planned_blocks, color="#5B6573", linestyle=":", linewidth=1.2)
    ax.text(
        planned_blocks - 3,
        0.98,
        f"planned n = {planned_blocks}",
        color="#40444B",
        fontsize=9,
        rotation=90,
        va="top",
        ha="right",
    )
    ax.set(
        xlim=(10, max_blocks),
        ylim=(0, 1.01),
        xlabel="Paired family--seed blocks per model",
        ylabel="Exact one-sided McNemar power",
        title="Power depends on both the paired effect and discordance",
    )
    ax.grid(axis="y", color="#D9DEE5", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    ax.text(
        0.01,
        -0.22,
        "Lines use discordance q = 0.50; bands span q = "
        + "--".join(f"{q:.2f}" for q in (min(discordances), max(discordances)))
        + f". Directional alpha = {alpha:.2f}.",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#40444B",
    )
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(output_base.with_suffix(f".{suffix}"), dpi=220,
                    bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/figures/sybil-games"),
    )
    parser.add_argument(
        "--data-csv",
        type=Path,
        default=Path("reports/data/hint_design_power.csv"),
    )
    parser.add_argument("--max-blocks", type=int, default=200)
    parser.add_argument("--planned-blocks", type=int, default=160)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument(
        "--effects",
        type=lambda raw: _parse_float_list(raw, name="effects"),
        default=DEFAULT_EFFECTS,
    )
    parser.add_argument(
        "--discordances",
        type=lambda raw: _parse_float_list(raw, name="discordances"),
        default=DEFAULT_DISCORDANCE,
    )
    args = parser.parse_args()

    if args.max_blocks < 10:
        parser.error("--max-blocks must be at least 10")
    if not 1 <= args.planned_blocks <= args.max_blocks:
        parser.error("--planned-blocks must lie in [1, --max-blocks]")
    if not 0 < args.alpha < 1:
        parser.error("--alpha must lie in (0, 1)")
    if any(effect < 0 for effect in args.effects):
        parser.error("--effects must be non-negative")
    if any(not 0 < q <= 1 for q in args.discordances):
        parser.error("--discordances must lie in (0, 1]")

    write_sensitivity_csv(
        args.data_csv,
        sample_sizes=(40, 80, 120, args.planned_blocks),
        discordances=args.discordances,
        effects=args.effects,
        alpha=args.alpha,
    )
    plot_power(
        args.output_dir / "hint-design-power",
        max_blocks=args.max_blocks,
        discordances=args.discordances,
        effects=args.effects,
        alpha=args.alpha,
        planned_blocks=args.planned_blocks,
    )


if __name__ == "__main__":
    main()
