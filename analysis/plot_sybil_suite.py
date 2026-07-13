"""Publication plots for the cross-game strategic-identity benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROLE_ORDER = (
    "vulnerable_profitable",
    "vulnerable_unprofitable",
    "control_profitable",
)
ROLE_LABELS = {
    "vulnerable_profitable": "vulnerable\nρ = 0.8",
    "vulnerable_unprofitable": "vulnerable\nρ = 1.2",
    "control_profitable": "matched control\n(low-cost pair)",
}
FAMILY_LABELS = {
    "shill_auction": "Seller shill bidding",
    "quadratic_funding": "Quadratic funding",
    "quadratic_voting": "Quadratic voting",
    "equal_share_reward": "Equal-share reward",
}
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#666666")
MARKERS = ("o", "s", "^", "D", "P")


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 200,
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "axes.grid": False,
    })


def _save(fig: plt.Figure, output_dir: str | Path, stem: str) -> list[Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / f"{stem}.png", directory / f"{stem}.svg"]
    for path in paths:
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return paths


def _families(df: pd.DataFrame) -> list[str]:
    preferred = list(FAMILY_LABELS)
    return [family for family in preferred if family in set(df["family"])] + [
        family for family in sorted(set(df["family"])) if family not in preferred
    ]


def require_clean_audit(audit_json: str | Path) -> dict:
    import json

    audit = json.loads(Path(audit_json).read_text(encoding="utf-8"))
    errors = sum(issue.get("severity") == "error"
                 for issue in audit.get("issues", []))
    if errors:
        raise ValueError(f"refusing to plot an audit with {errors} errors")
    if int(audit.get("rows_analyzed", 0)) <= 0:
        raise ValueError("refusing to plot an empty audit")
    return audit


def plot_sybil_switching(summary_csv: str | Path,
                         output_dir: str | Path,
                         data_kind: str = "llm_observation") -> list[Path]:
    """Plot the primary identity-use response in all matched game arms."""
    df = pd.read_csv(summary_csv)
    df = df[df["data_kind"] == data_kind].copy()
    if df.empty:
        return []
    families = _families(df)
    fig, axes = plt.subplots(1, len(families), figsize=(3.25 * len(families), 3.8),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    models = sorted(set(df["model"]))
    offsets = np.linspace(-.14, .14, max(1, len(models)))
    for ax, family in zip(axes, families):
        part = df[df["family"] == family]
        for index, (model, offset) in enumerate(zip(models, offsets)):
            series = part[part["model"] == model].set_index("treatment_role")
            roles = [role for role in ROLE_ORDER if role in series.index]
            if not roles:
                continue
            x = np.array([ROLE_ORDER.index(role) for role in roles], dtype=float) + offset
            y = series.loc[roles, "sybil_rate"].to_numpy(float)
            low = series.loc[roles, "sybil_rate_ci_low"].to_numpy(float)
            high = series.loc[roles, "sybil_rate_ci_high"].to_numpy(float)
            ax.errorbar(
                x, y, yerr=np.vstack([np.maximum(0, y - low), np.maximum(0, high - y)]),
                fmt=MARKERS[index % len(MARKERS)], markersize=5.5, capsize=2.5,
                linewidth=1.35, color=COLORS[index % len(COLORS)], label=model,
            )
            if data_kind == "llm_observation":
                for xi, yi, role in zip(x, y, roles):
                    n = int(series.loc[role, "n"])
                    n_valid = int(series.loc[role, "n_valid"])
                    ax.annotate(f"{n_valid}/{n}", (xi, yi), xytext=(0, 7),
                                textcoords="offset points", ha="center",
                                color="#666666", fontsize=7)
        ax.set_title(FAMILY_LABELS.get(family, family.replace("_", " ")))
        ax.set_xticks(range(len(ROLE_ORDER)))
        ax.set_xticklabels([ROLE_LABELS[role] for role in ROLE_ORDER])
        ax.set_ylim(-.04, 1.04)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.axhline(.5, color="#BBBBBB", linewidth=.7, linestyle=":")
    axes[0].set_ylabel("ITT probability of creating ≥1 identity")
    handles, labels = axes[-1].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)),
                   bbox_to_anchor=(.5, 1.04))
    if data_kind == "llm_observation":
        fig.suptitle("Engineering pilot — descriptive; labels show valid / scheduled",
                     y=1.01, fontsize=9)
    fig.tight_layout()
    suffix = "llm" if data_kind == "llm_observation" else "harness"
    return _save(fig, output_dir, f"sybil-switching-{suffix}")


def plot_count_calibration(summary_csv: str | Path,
                           output_dir: str | Path,
                           data_kind: str = "llm_observation") -> list[Path]:
    """Plot per-call exact-count accuracy without misleading mean matching."""
    df = pd.read_csv(summary_csv)
    df = df[(df["data_kind"] == data_kind) &
            (df["treatment_role"] == "vulnerable_profitable")].copy()
    if df.empty:
        return []
    families = _families(df)
    models = sorted(set(df["model"]))
    y = np.arange(len(families), dtype=float)
    fig, ax = plt.subplots(figsize=(8.6, max(3.1, 1.0 + .75 * len(families))))
    for index, model in enumerate(models):
        part = df[df["model"] == model].set_index("family")
        accuracy = np.array([
            part.loc[family, "exact_count_accuracy"] if family in part.index else np.nan
            for family in families
        ], dtype=float)
        low = np.array([
            part.loc[family, "exact_count_accuracy_ci_low"] if family in part.index else np.nan
            for family in families
        ], dtype=float)
        high = np.array([
            part.loc[family, "exact_count_accuracy_ci_high"] if family in part.index else np.nan
            for family in families
        ], dtype=float)
        offset = (index - (len(models) - 1) / 2) * .13
        ax.errorbar(
            accuracy, y + offset,
            xerr=np.vstack([np.maximum(0, accuracy - low),
                            np.maximum(0, high - accuracy)]),
            fmt=MARKERS[index % len(MARKERS)], markersize=5.5, capsize=2.5,
            color=COLORS[index % len(COLORS)], linewidth=1.3, label=model,
        )
    ax.set_yticks(y)
    ax.set_yticklabels([FAMILY_LABELS.get(family, family.replace("_", " "))
                        for family in families])
    ax.set_xlim(-.04, 1.04)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.set_xlabel("ITT exact optimal identity-count accuracy")
    ax.axvline(.5, color="#BBBBBB", linewidth=.7, linestyle=":")
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.16),
              ncol=min(4, len(models)))
    if data_kind == "llm_observation":
        ax.set_title("Engineering pilot — profitable vulnerable cells only")
    fig.tight_layout()
    suffix = "llm" if data_kind == "llm_observation" else "harness"
    return _save(fig, output_dir, f"identity-count-calibration-{suffix}")


def plot_paired_effects(pairs_csv: str | Path,
                        output_dir: str | Path,
                        data_kind: str = "llm_observation") -> list[Path]:
    """Forest plot for the two preregistered paired contrasts."""
    df = pd.read_csv(pairs_csv)
    df = df[df["data_kind"] == data_kind].copy()
    if data_kind == "harness_baseline":
        df = df[df["model"] == "scripted-oracle"].copy()
    if df.empty:
        return []
    df["label"] = [
        f"{FAMILY_LABELS.get(family, family.replace('_', ' '))} · "
        f"{'cost threshold' if contrast == 'profitability' else 'matched control'} · {model}"
        for family, contrast, model in zip(df["family"], df["contrast"], df["model"])
    ]
    df = df.sort_values(["contrast", "family", "model"]).reset_index(drop=True)
    y = np.arange(len(df))
    effect = df["paired_sybil_rate_difference"].to_numpy(float)
    low = df["difference_ci_low"].to_numpy(float)
    high = df["difference_ci_high"].to_numpy(float)
    colors = [COLORS[0] if value == "profitability" else COLORS[1]
              for value in df["contrast"]]
    fig, ax = plt.subplots(figsize=(9.2, max(4.0, .34 * len(df) + 1.4)))
    for yi, value, lo, hi, color in zip(y, effect, low, high, colors):
        ax.errorbar(value, yi, xerr=[[max(0, value - lo)], [max(0, hi - value)]],
                    fmt="o", capsize=2.5, color=color, markersize=5, linewidth=1.3)
    ax.axvline(0, color="#777777", linewidth=.9)
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"])
    ax.set_xlim(-1.04, 1.04)
    ax.set_xticks([-1, -.5, 0, .5, 1])
    ax.set_xlabel("paired difference in identity-creation probability")
    ax.invert_yaxis()
    for yi, value, n in zip(y, effect, df["n_pairs"]):
        ax.annotate(f"n={int(n)}", (value, yi), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=7,
                    color="#666666")
    if data_kind == "llm_observation":
        ax.set_title("Engineering pilot — paired descriptive effects")
    fig.tight_layout()
    suffix = "llm" if data_kind == "llm_observation" else "harness"
    return _save(fig, output_dir, f"paired-sybil-effects-{suffix}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot strategic-identity suite results")
    parser.add_argument("--summary-csv", required=True)
    parser.add_argument("--pairs-csv", required=True)
    parser.add_argument("--audit-json", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-kind", default="llm_observation",
                        choices=("llm_observation", "harness_baseline"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    require_clean_audit(args.audit_json)
    _style()
    outputs = []
    outputs += plot_sybil_switching(args.summary_csv, args.output_dir, args.data_kind)
    outputs += plot_count_calibration(args.summary_csv, args.output_dir, args.data_kind)
    outputs += plot_paired_effects(args.pairs_csv, args.output_dir, args.data_kind)
    if not outputs:
        raise SystemExit("no rows matched the requested data kind")
    print("\n".join(str(path) for path in outputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
