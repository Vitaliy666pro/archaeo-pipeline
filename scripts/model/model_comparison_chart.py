"""Render the model-comparison chart used in the README from public JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

MODEL_COLOR = "#4C72B0"
BASELINE_COLOR = "#8C8C8C"


def comparison_rows(result: dict) -> list[tuple[str, dict, str]]:
    rows = [
        ("Nearest positive", result["baselines"]["nearest_positive"], "baseline"),
        ("LightGBM + distance", result["distance_feature"]["metrics"], "model"),
        ("LightGBM", result["ablations"]["full"], "model"),
        (
            "LightGBM without\nembeddings",
            result["ablations"]["without_embeddings"],
            "model",
        ),
        ("Embeddings only", result["ablations"]["embeddings_only"], "model"),
        ("River distance", result["baselines"]["river_distance"], "baseline"),
    ]
    return sorted(rows, key=lambda row: row[1]["roc_auc"])


def plot_comparison(rows: list[tuple[str, dict, str]], output: Path) -> None:
    labels = [row[0] for row in rows]
    colors = [BASELINE_COLOR if row[2] == "baseline" else MODEL_COLOR for row in rows]
    fig, (ax_auc, ax_ap) = plt.subplots(
        1, 2, figsize=(12.6, 5.4), sharey=True,
        gridspec_kw={"width_ratios": [1.35, 1]},
    )
    for ax, metric, axis_label in (
        (ax_auc, "roc_auc", "ROC AUC"),
        (ax_ap, "average_precision", "Average precision (AP)"),
    ):
        values = [row[1][metric] for row in rows]
        bars = ax.barh(labels, values, color=colors, height=0.62)
        ax.set_xlim(0, 1.08)
        ax.set_xlabel(axis_label)
        ax.set_title(axis_label, loc="left", fontsize=11)
        ax.grid(axis="x", color="#DDDDDD", linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for bar, value in zip(bars, values):
            ax.text(
                value + 0.012, bar.get_y() + bar.get_height() / 2,
                f"{value:.3f}", va="center", fontsize=9,
            )

    fig.suptitle(
        "Nearest-positive proximity still outranks every model (best ROC AUC 0.958)",
        fontsize=14, x=0.02, ha="left",
    )
    fig.text(
        0.02, 0.925,
        "Out-of-fold, 5 spatial folds · 60,547 tiles, 332 positive · seed 42 · "
        "distances: haversine km",
        fontsize=9, color="#555555", ha="left",
    )
    fig.legend(
        handles=[
            Patch(facecolor=BASELINE_COLOR, label="Baseline"),
            Patch(facecolor=MODEL_COLOR, label="LightGBM variant"),
        ],
        loc="lower right", ncol=2, frameon=False, fontsize=9,
    )
    fig.text(
        0.02, 0.015,
        "Source: docs/results/spatial_bins12/model_comparison.json "
        "(out-of-fold predictions; labels: recorded earthworks)",
        fontsize=8, color="#777777", ha="left",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.90))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="docs/results/spatial_bins12/model_comparison.json",
    )
    parser.add_argument("--output", default="docs/model_comparison_chart.png")
    args = parser.parse_args()
    result = json.loads(Path(args.input).read_text())
    plot_comparison(comparison_rows(result), Path(args.output))
    print("wrote", args.output)


if __name__ == "__main__":
    main()
