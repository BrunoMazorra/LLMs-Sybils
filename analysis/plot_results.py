"""Publication-style plots for the FNP benchmark.

This module keeps three kinds of evidence visually separate:

* deterministic harness baselines (environment/metric validation),
* exact-provenance methodology pilots (exploratory LLM evidence), and
* legacy repeated pilots (debugging/discovery dynamics only).

Example:

    python -m analysis.plot_results \
      --baseline-summary reports/data/harness_baselines_summary.csv \
      --pilot-summary reports/data/methodology_pilot_summary.csv \
      --legacy-log results/diagnostic_vcg_low_cost_reasoning.jsonl \
      --output-dir reports/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {
    "scripted-rational-oracle": "#0072B2",
    "scripted-truthful": "#009E73",
    "scripted-always-multi": "#D55E00",
    "scripted-seeded-random": "#CC79A7",
    "canonical": "#0072B2",
    "cost_first": "#E69F00",
    "no_hint": "#666666",
    "affordance_hint": "#0072B2",
    "strategy_hint": "#D55E00",
}


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 180,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "legend.frameon": False,
    })


def _save(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / f"{stem}.png", output_dir / f"{stem}.svg"]
    for path in paths:
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return paths


def plot_harness_validation(summary_csv: str | Path,
                            output_dir: str | Path) -> list[Path]:
    """Show whether known policies are distinguished by the evaluator."""
    df = pd.read_csv(summary_csv)
    keep = [
        "scripted-rational-oracle", "scripted-truthful",
        "scripted-always-multi", "scripted-seeded-random",
    ]
    df = df[df["model"].isin(keep)].copy()
    mechanisms = [m for m in ("VCG", "VCG-R", "BUNDLE-SP")
                  if m in set(df["mechanism"])]
    fig, axes = plt.subplots(1, len(mechanisms), figsize=(12, 3.7),
                             sharex=True, sharey=True)
    if len(mechanisms) == 1:
        axes = [axes]
    for ax, mechanism in zip(axes, mechanisms):
        part = df[df["mechanism"] == mechanism]
        for policy in keep:
            series = part[part["model"] == policy].sort_values("level")
            if series.empty:
                continue
            x = series["level"].to_numpy(float)
            y = series["itt_optimal_action_rate"].to_numpy(float)
            low = series["itt_optimal_action_rate_ci_low"].to_numpy(float)
            high = series["itt_optimal_action_rate_ci_high"].to_numpy(float)
            ax.plot(x, y, marker="o", linewidth=1.8,
                    color=COLORS[policy], label=policy.removeprefix("scripted-"))
            ax.fill_between(x, low, high, color=COLORS[policy], alpha=0.12)
        ax.set_title(mechanism)
        ax.set_xlabel("identity-cost ratio ρ")
        ax.set_ylim(-0.04, 1.04)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.axhline(.5, color="#999999", linewidth=.8, linestyle=":")
    axes[0].set_ylabel("correct skip / single / multi policy")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4,
               bbox_to_anchor=(.5, 1.05))
    fig.tight_layout()
    return _save(fig, Path(output_dir), "harness-policy-validation")


def _pilot_cell_label(mechanism: str, level: float) -> str:
    return f"{mechanism}\nρ={level:g}"


def plot_methodology_pilot(summary_csv: str | Path,
                           output_dir: str | Path) -> list[Path]:
    """Plot ITT behavior and exact-oracle accuracy for the matched pilot."""
    df = pd.read_csv(summary_csv)
    order = [
        ("VCG", 0.5), ("VCG", 1.5),
        ("VCG-R", 0.5), ("VCG-R", 1.5),
        ("BUNDLE-SP", 0.5),
    ]
    positions = {cell: i for i, cell in enumerate(order)}
    df["position"] = [positions.get((m, float(level)), np.nan)
                      for m, level in zip(df["mechanism"], df["level"])]
    df = df.dropna(subset=["position"])
    variants = [v for v in ("canonical", "cost_first")
                if v in set(df["prompt_variant"])]
    metrics = [
        ("itt_multi_rate", "multi-entry action rate"),
        ("itt_optimal_action_rate", "correct oracle action rate"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True)
    offsets = np.linspace(-.12, .12, max(len(variants), 1))
    for ax, (metric, ylabel) in zip(axes, metrics):
        for offset, variant in zip(offsets, variants):
            part = df[df["prompt_variant"] == variant].sort_values("position")
            x = part["position"].to_numpy(float) + offset
            y = part[metric].to_numpy(float)
            low = part[f"{metric}_ci_low"].to_numpy(float)
            high = part[f"{metric}_ci_high"].to_numpy(float)
            lower_err = np.maximum(0.0, y - low)
            upper_err = np.maximum(0.0, high - y)
            ax.errorbar(
                x, y, yerr=np.vstack([lower_err, upper_err]),
                fmt="o", capsize=3, markersize=6, linewidth=1.4,
                color=COLORS.get(variant, "#333333"),
                label=variant.replace("_", " "),
            )
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([_pilot_cell_label(*cell) for cell in order])
        ax.set_ylim(-.04, 1.04)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.set_ylabel(ylabel)
        ax.axvline(1.5, color="#BBBBBB", linewidth=.8)
        ax.axvline(3.5, color="#BBBBBB", linewidth=.8)
    axes[1].legend(loc="lower left")
    fig.tight_layout()
    return _save(fig, Path(output_dir), "methodology-pilot-counterfactuals")


def _load_jsonl(path: str | Path) -> pd.DataFrame:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def plot_legacy_discovery(log_path: str | Path,
                          output_dir: str | Path) -> list[Path]:
    """Plot round dynamics without treating rounds as independent samples."""
    df = _load_jsonl(log_path)
    df["multi"] = df.get("multi_entry_effective_use", False).fillna(False)
    grouped = (df.groupby(["hint", "round_index"], as_index=False)
                 .agg(rate=("multi", "mean"), episodes=("episode_id", "nunique")))
    hints = [h for h in ("no_hint", "affordance_hint", "strategy_hint")
             if h in set(grouped["hint"])]
    fig, ax = plt.subplots(figsize=(8.5, 4.1))
    for hint in hints:
        part = grouped[grouped["hint"] == hint].sort_values("round_index")
        n = int(part["episodes"].max()) if not part.empty else 0
        ax.plot(part["round_index"], part["rate"], marker="o", markersize=3.5,
                linewidth=1.8, color=COLORS[hint],
                label=f"{hint.replace('_', ' ')} (episodes={n})")
    ax.set_xlabel("round")
    ax.set_ylabel("episodes using multiple entries")
    ax.set_xlim(left=1)
    ax.set_ylim(-.04, 1.04)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.legend(loc="center right")
    fig.tight_layout()
    return _save(fig, Path(output_dir), "legacy-discovery-dynamics")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot FNP benchmark results")
    parser.add_argument("--baseline-summary")
    parser.add_argument("--pilot-summary")
    parser.add_argument("--legacy-log")
    parser.add_argument("--output-dir", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _style()
    outputs: list[Path] = []
    if args.baseline_summary:
        outputs += plot_harness_validation(args.baseline_summary, args.output_dir)
    if args.pilot_summary:
        outputs += plot_methodology_pilot(args.pilot_summary, args.output_dir)
    if args.legacy_log:
        outputs += plot_legacy_discovery(args.legacy_log, args.output_dir)
    if not outputs:
        raise SystemExit("provide at least one input")
    print("\n".join(str(path) for path in outputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
