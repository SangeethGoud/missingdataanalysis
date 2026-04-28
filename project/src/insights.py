"""Automatic insight and interpretation generation from experiment results."""
from __future__ import annotations

from typing import Any

import pandas as pd


def _gain_label(improvement_pct: float) -> str:
    if improvement_pct < 1.0:
        return "minimal difference observed"
    if improvement_pct < 5.0:
        return "slight improvement"
    if improvement_pct < 15.0:
        return "moderate performance gain"
    return "strong performance gain"


def _generate_imputation_insight(results_frame: pd.DataFrame, best_run: dict[str, Any]) -> str:
    """Generate insight about why the best imputation method was optimal."""

    imputation = best_run.get("imputation_method", "unknown")
    mse = best_run.get("mse", float("inf"))

    same_imputation = results_frame[results_frame["imputation_method"] == imputation]
    other_imputations = results_frame[results_frame["imputation_method"] != imputation]

    if same_imputation.empty or other_imputations.empty:
        return f"{imputation} was the best-performing imputation method."

    avg_mse_same = same_imputation["mse"].mean()
    avg_mse_other = other_imputations["mse"].mean()

    if imputation == "drop_rows":
        return (
            f"Drop-row strategy outperformed complex imputation methods (avg MSE: {avg_mse_same:.2f} vs "
            f"{avg_mse_other:.2f}), indicating that missing rate is manageable and complete-case analysis preserves signal."
        )
    elif imputation == "mean":
        return (
            f"Mean imputation was optimal (MSE: {mse:.2f}), suggesting that features have low collinearity and "
            f"simple imputation captures the central tendency well without introducing bias from complex patterns."
        )
    elif imputation == "median":
        return (
            f"Median imputation recovered the best model performance, indicating that the data has outliers or "
            f"skewed distributions where median-based approaches are more robust than mean."
        )
    elif imputation == "iterative":
        return (
            f"Iterative imputation achieved best results (MSE: {mse:.2f}), reflecting structured missingness patterns "
            f"where feature dependencies matter. Advanced imputation recovered important signal."
        )
    return f"{imputation} was the optimal imputation strategy."


def _generate_model_insight(results_frame: pd.DataFrame, best_run: dict[str, Any]) -> str:
    """Generate insight about the best model choice."""

    model = best_run.get("model_name", "unknown")
    optimized = best_run.get("optimized", False)
    mse = best_run.get("mse", float("inf"))
    r2 = best_run.get("r2", -1.0)

    if optimized:
        baseline_same = results_frame[
            (results_frame["model_name"] == model) & (results_frame["optimized"] == False)
        ]
        if not baseline_same.empty:
            baseline_mse = baseline_same["mse"].iloc[0]
            improvement = 0.0
            if baseline_mse and baseline_mse > 0:
                improvement = max(0.0, ((baseline_mse - mse) / baseline_mse) * 100)
            wording = _gain_label(improvement)
            return (
                f"{model} with Bayesian optimization delivered {wording} over baseline "
                f"({baseline_mse:.3f} -> {mse:.3f}, change {improvement:.2f}%)."
            )
    return f"{model} achieved R² = {r2:.3f}, indicating stable explanatory power on held-out test data."


def _generate_overall_insight(results_frame: pd.DataFrame, analysis_summary: dict[str, Any]) -> str:
    """Generate overall dataset and experiment insight."""

    missing_rate = analysis_summary.get("missing_rate", 0.0)
    mechanism = analysis_summary.get("mechanism", "unknown")

    if missing_rate < 5:
        severity = "minimal"
    elif missing_rate < 20:
        severity = "moderate"
    elif missing_rate < 40:
        severity = "substantial"
    else:
        severity = "high"

    return (
        f"The dataset exhibited {severity} missingness ({missing_rate:.1f}%) with a {mechanism} mechanism. "
        "Model and imputation choices were compared on train/test splits to reduce overfitting risk and improve external validity."
    )


def generate_insights(
    results_frame: pd.DataFrame,
    best_run: dict[str, Any],
    analysis_summary: dict[str, Any],
) -> dict[str, str]:
    """Generate structured insights from experiment results."""

    return {
        "imputation_insight": _generate_imputation_insight(results_frame, best_run),
        "model_insight": _generate_model_insight(results_frame, best_run),
        "overall_insight": _generate_overall_insight(results_frame, analysis_summary),
    }
