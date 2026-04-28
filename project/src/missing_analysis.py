"""Missing data profiling, pattern detection, and visualizations."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import DEFAULT_TARGET_COLUMN
from .missingness_mechanism import classify_missing_data

sns.set_theme(style="whitegrid", context="talk")


def calculate_missing_summary(df: pd.DataFrame, target_column: str = DEFAULT_TARGET_COLUMN) -> pd.DataFrame:
    """Return missing counts and rates for each column."""

    total_rows = len(df)
    summary = pd.DataFrame({
        "missing_count": df.isna().sum(),
    })
    summary["missing_percentage"] = (summary["missing_count"] / total_rows * 100).round(2)
    summary["present_count"] = total_rows - summary["missing_count"]
    summary["is_target"] = summary.index == target_column
    return summary.sort_values(["missing_percentage", "missing_count"], ascending=False)


def detect_missingness_pattern(df: pd.DataFrame, target_column: str = DEFAULT_TARGET_COLUMN) -> dict[str, Any]:
    """Heuristically assess whether missingness looks random or structured."""

    feature_frame = df.drop(columns=[target_column], errors="ignore")
    missing_mask = feature_frame.isna().astype(int)

    if missing_mask.empty or missing_mask.values.sum() == 0:
        return {
            "pattern": "none",
            "average_missing_correlation": 0.0,
            "max_missing_correlation": 0.0,
            "interpretation": "No missing values detected in the feature matrix.",
        }

    corr_matrix = missing_mask.corr().fillna(0.0)
    upper_triangle = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    correlations = upper_triangle.stack().to_numpy()
    correlations = correlations[np.isfinite(correlations)]

    if correlations.size == 0:
        average_corr = 0.0
        max_corr = 0.0
    else:
        average_corr = float(np.mean(np.abs(correlations)))
        max_corr = float(np.max(np.abs(correlations)))

    max_row_missing = int(missing_mask.sum(axis=1).max())
    concentration = float(missing_mask.sum(axis=1).gt(0).mean())

    if max_corr >= 0.35 or concentration < 0.8 and max_row_missing > 1:
        pattern = "structured"
        interpretation = (
            "Missingness appears structured or correlated across columns. "
            "This often indicates a non-random mechanism such as block missingness or dependency on latent factors."
        )
    elif average_corr >= 0.15:
        pattern = "weakly-structured"
        interpretation = (
            "Missingness shows mild correlation across variables. "
            "The pattern is not purely random and may benefit from advanced imputation."
        )
    else:
        pattern = "random-like"
        interpretation = (
            "Missingness is largely diffuse across columns and rows, consistent with approximately random missingness."
        )

    return {
        "pattern": pattern,
        "average_missing_correlation": round(average_corr, 4),
        "max_missing_correlation": round(max_corr, 4),
        "max_missing_per_row": max_row_missing,
        "rows_with_missing_fraction": round(concentration, 4),
        "interpretation": interpretation,
    }


def analyze_missing_data(df: pd.DataFrame, target_column: str = DEFAULT_TARGET_COLUMN) -> dict[str, Any]:
    """Build a comprehensive analysis payload with statistical mechanism classification."""

    summary = calculate_missing_summary(df, target_column=target_column)
    pattern_summary = detect_missingness_pattern(df, target_column=target_column)
    mechanism = classify_missing_data(df, target_column=target_column)
    missing_cells = int(df.isna().sum().sum())
    total_cells = int(df.size)
    missing_rate = round((missing_cells / total_cells) * 100, 2) if total_cells else 0.0

    return {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "missing_cells": missing_cells,
        "missing_rate": missing_rate,
        "column_summary": summary.reset_index(names="column").to_dict(orient="records"),
        "pattern_summary": pattern_summary,
        "mechanism": mechanism["mechanism"],
        "mechanism_description": mechanism["mechanism_description"],
    }


def create_missingness_plots(df: pd.DataFrame, output_dir: str | Path, target_column: str = DEFAULT_TARGET_COLUMN) -> dict[str, str]:
    """Persist high-quality missingness plots and return their file paths."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    feature_frame = df.drop(columns=[target_column], errors="ignore")
    summary = calculate_missing_summary(df, target_column=target_column).reset_index(names="column")

    heatmap_file = output_path / "missingness_heatmap.png"
    bar_file = output_path / "missingness_bar.png"

    sample_frame = feature_frame.head(min(len(feature_frame), 300))
    missing_mask = sample_frame.isna()
    has_missing = bool(missing_mask.to_numpy().any())

    plt.figure(figsize=(14, 7))
    if has_missing:
        sns.heatmap(
            missing_mask.astype(int),
            cmap=sns.color_palette(["#f4f8ef", "#1f8f5f"], as_cmap=True),
            cbar=True,
            vmin=0,
            vmax=1,
            linewidths=0.2,
            linecolor="#dfe8d7",
        )
        plt.title("Missingness Heatmap (0 = observed, 1 = missing)", fontweight="bold")
        plt.xlabel("Columns")
        plt.ylabel("Rows")
    else:
        plt.axis("off")
        plt.text(
            0.5,
            0.5,
            "No missing values detected in current feature set.",
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
            color="#31553b",
        )
        plt.title("Missingness Heatmap", fontweight="bold")
    plt.tight_layout()
    plt.savefig(heatmap_file, dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(14, 7))
    plot_data = summary[summary["column"] != target_column].sort_values("missing_percentage", ascending=False)
    if plot_data.empty or float(plot_data["missing_percentage"].max()) <= 0:
        plt.axis("off")
        plt.text(
            0.5,
            0.5,
            "No missing values to visualize.",
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
            color="#31553b",
        )
        plt.title("Missing Percentage by Feature", fontweight="bold")
    else:
        sns.barplot(data=plot_data, x="missing_percentage", y="column", color="#1f8f5f")
        plt.title("Missing Percentage by Feature", fontweight="bold")
        plt.xlabel("Missing Percentage")
        plt.ylabel("Feature")
        plt.xlim(0, max(1.0, float(plot_data["missing_percentage"].max() * 1.15)))
    plt.tight_layout()
    plt.savefig(bar_file, dpi=200, bbox_inches="tight")
    plt.close()

    return {
        "heatmap": str(heatmap_file),
        "bar_plot": str(bar_file),
    }
