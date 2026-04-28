"""Evaluation, serialization, and publication-quality plotting."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats as sp_stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sns.set_theme(style="whitegrid", context="talk")


def to_json_safe(value: Any) -> Any:
    """Recursively convert NumPy and pandas values to JSON-safe objects."""

    if isinstance(value, dict):
        return {str(key): to_json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [to_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return to_json_safe(value.item())
    if isinstance(value, np.ndarray):
        return to_json_safe(value.tolist())
    if isinstance(value, pd.DataFrame):
        return to_json_safe(value.to_dict(orient="records"))
    if isinstance(value, pd.Series):
        return to_json_safe(value.tolist())
    if value is pd.NA:
        return None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def compute_regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Return standard regression metrics."""

    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    return {
        "mse": float(mse),
        "rmse": rmse,
        "r2": float(r2),
        "mae": float(mae),
    }


def build_results_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert a list of experiment records into a sorted dataframe."""

    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        return frame
    sort_columns = [column for column in ["mse", "rmse", "r2", "optimized"] if column in frame.columns]
    ascending = []
    for column in sort_columns:
        if column == "r2":
            ascending.append(False)
        elif column == "optimized":
            ascending.append(False)
        else:
            ascending.append(True)
    return frame.sort_values(sort_columns, ascending=ascending).reset_index(drop=True)


def save_results(results_frame: pd.DataFrame, output_dir: str | Path, filename_prefix: str = "latest") -> dict[str, str]:
    """Persist tabular results to disk for the dashboard and API."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    csv_file = output_path / f"{filename_prefix}_results.csv"
    json_file = output_path / f"{filename_prefix}_results.json"

    results_frame.to_csv(csv_file, index=False)
    with json_file.open("w", encoding="utf-8") as handle:
        json.dump(to_json_safe(results_frame.to_dict(orient="records")), handle, indent=2)

    return {
        "csv": str(csv_file),
        "json": str(json_file),
    }


def _style_axes(title: str, xlabel: str, ylabel: str) -> None:
    plt.title(title, fontweight="bold")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.25)


def plot_actual_vs_predicted(y_true, y_pred, output_file: str | Path, title: str = "Actual vs Predicted") -> str:
    """Save a high-quality parity plot."""

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 8))
    sns.scatterplot(x=y_true, y=y_pred, s=55, color="#5B8FF9", edgecolor="white", linewidth=0.6)
    min_value = float(min(np.min(y_true), np.min(y_pred)))
    max_value = float(max(np.max(y_true), np.max(y_pred)))
    plt.plot([min_value, max_value], [min_value, max_value], linestyle="--", color="#E45756", linewidth=2)
    _style_axes(title, "Actual", "Predicted")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()
    return str(output_path)


def plot_metric_comparison(results_frame: pd.DataFrame, output_file: str | Path) -> str:
    """Visualize model quality across strategies using MSE and R2."""

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_frame = results_frame.copy()
    plot_frame["label"] = plot_frame.apply(
        lambda row: f"{row['imputation_method']} | {row['model_name']} | {'opt' if row['optimized'] else 'base'}",
        axis=1,
    )

    metric_frame = plot_frame[["label", "mse", "r2"]].melt(id_vars="label", var_name="metric", value_name="value")

    plt.figure(figsize=(16, 8))
    sns.barplot(data=metric_frame, x="label", y="value", hue="metric", palette=["#5B8FF9", "#E45756"])
    plt.xticks(rotation=35, ha="right")
    _style_axes("Model and Imputation Comparison", "Experiment Configuration", "Metric Value")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()
    return str(output_path)


def plot_residual_distribution(y_true, y_pred, output_file: str | Path, title: str = "Residual Distribution") -> str:
    """Save a residual plot for diagnostics."""

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    residuals = np.asarray(y_true) - np.asarray(y_pred)

    plt.figure(figsize=(10, 6))
    sns.histplot(residuals, bins=30, kde=True, color="#7D8CC4")
    _style_axes(title, "Residual", "Frequency")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()
    return str(output_path)


def plot_residuals_vs_predicted(y_true, y_pred, output_file: str | Path, title: str = "Residuals vs Predicted") -> str:
    """Save a residual scatter plot against predictions for heteroscedasticity detection."""

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    residuals = np.asarray(y_true) - np.asarray(y_pred)

    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=y_pred, y=residuals, color="#5B8FF9", s=40, edgecolor="white", linewidth=0.6)
    plt.axhline(y=0, linestyle="--", color="#E45756", linewidth=2)
    _style_axes(title, "Predicted Values", "Residuals")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()
    return str(output_path)


def plot_qq_normal(y_true, y_pred, output_file: str | Path, title: str = "Q-Q Plot (Normality)") -> str:
    """Save a Q-Q plot to assess residual normality."""

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    residuals = np.asarray(y_true) - np.asarray(y_pred)

    plt.figure(figsize=(8, 8))
    sp_stats.probplot(residuals, dist="norm", plot=plt)
    plt.title(title, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()
    return str(output_path)
