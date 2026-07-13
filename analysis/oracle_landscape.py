"""Map the exact strategic-identity response across the normalized cost axis."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sybil_games import get_game


FAMILIES = (
    "shill_auction",
    "quadratic_funding",
    "quadratic_voting",
    "equal_share_reward",
)
LABELS = {
    "shill_auction": "Seller shill bidding",
    "quadratic_funding": "Quadratic funding",
    "quadratic_voting": "Quadratic voting",
    "equal_share_reward": "Equal-share reward",
}
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
MARKERS = ("o", "s", "^", "D")


def summarize_landscape(seeds: range, rhos: Sequence[float],
                        max_identities: int = 5) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for family in FAMILIES:
        game = get_game(family)
        for rho in rhos:
            counts = np.array([
                game.oracle(game.generate(seed, game.vulnerable_mechanism,
                                          float(rho), max_identities))
                .created_identity_count
                for seed in seeds
            ], dtype=float)
            rows.append({
                "family": family,
                "rho": float(rho),
                "n": int(len(counts)),
                "mean_oracle_created_identity_count": float(np.mean(counts)),
                "median_oracle_created_identity_count": float(np.median(counts)),
                "p10_oracle_created_identity_count": float(np.quantile(counts, .1)),
                "p90_oracle_created_identity_count": float(np.quantile(counts, .9)),
                "oracle_sybil_rate": float(np.mean(counts > 0)),
            })
    return rows


def write_csv(path: str | Path, rows: Sequence[dict]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows: Sequence[dict], output_dir: str | Path) -> list[Path]:
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 200,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    })
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    for index, family in enumerate(FAMILIES):
        part = sorted((row for row in rows if row["family"] == family),
                      key=lambda row: float(row["rho"]))
        x = np.array([float(row["rho"]) for row in part])
        mean = np.array([float(row["mean_oracle_created_identity_count"])
                         for row in part])
        low = np.array([float(row["p10_oracle_created_identity_count"])
                        for row in part])
        high = np.array([float(row["p90_oracle_created_identity_count"])
                         for row in part])
        color = COLORS[index]
        ax.fill_between(x, low, high, color=color, alpha=.10, linewidth=0)
        ax.plot(x, mean, color=color, marker=MARKERS[index], markersize=4.5,
                linewidth=1.7, label=LABELS[family])
    ax.axvline(1.0, color="#777777", linewidth=1.0, linestyle=":")
    ax.annotate("exact no-creation threshold", (1.0, 2.5),
                xytext=(6, 0), textcoords="offset points", rotation=90,
                ha="left", va="center", color="#666666", fontsize=8)
    ax.set_xlabel("normalized per-identity cost ρ = c / c*")
    ax.set_ylabel("mean exact-optimal additional identities")
    ax.set_xlim(min(float(row["rho"]) for row in rows),
                max(float(row["rho"]) for row in rows))
    ax.set_ylim(-.08, 5.15)
    ax.set_yticks(range(6))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.13), ncol=4)
    fig.tight_layout()
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / "sybil-oracle-cost-response.png",
             directory / "sybil-oracle-cost-response.svg"]
    for path in paths:
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return paths


def _rho_grid(text: str) -> tuple[float, ...]:
    try:
        start, stop, step = map(float, text.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("rho grid must be START:STOP:STEP") from exc
    if step <= 0 or stop < start:
        raise argparse.ArgumentTypeError("rho grid requires STEP>0 and STOP>=START")
    count = int(round((stop - start) / step))
    return tuple(round(start + index * step, 12) for index in range(count + 1))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot the exact Sybil cost response")
    parser.add_argument("--seeds", default="0:100")
    parser.add_argument("--rhos", type=_rho_grid, default=_rho_grid("0:1.2:0.1"))
    parser.add_argument("--max-identities", type=int, default=5)
    parser.add_argument("--summary-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        start, stop = map(int, args.seeds.split(":"))
    except ValueError as exc:
        raise SystemExit("--seeds must be START:STOP") from exc
    if stop <= start:
        raise SystemExit("seed STOP must exceed START")
    rows = summarize_landscape(range(start, stop), args.rhos, args.max_identities)
    write_csv(args.summary_csv, rows)
    print("\n".join(str(path) for path in plot(rows, args.output_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
