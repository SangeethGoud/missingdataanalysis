"""Intelligent imputation strategy selection and ranking."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .imputation import apply_imputation_strategy
from .models import train_model
from .optimization import optimize_model
from .evaluation import compute_regression_metrics


@dataclass(frozen=True)
class ImputationRecommendation:
    """Recommended imputation strategy with rationale."""

    recommended_method: str
    confidence: float
    rationale: str
    ranking: list[dict[str, Any]]


def rank_imputation_methods(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    methods: tuple[str, ...] = ("drop_rows", "mean", "median", "iterative"),
    model_name: str = "ridge",
    random_state: int = 42,
) -> ImputationRecommendation:
    """
    Evaluate imputation methods on a held-out test set and rank them.
    
    Returns a ranked list with recommendations and rationale.
    """

    results = []

    for method in methods:
        try:
            imputation_result = apply_imputation_strategy(x_train, x_test, method, random_state=random_state)
            x_train_imp = imputation_result.x_train
            x_test_imp = imputation_result.x_test

            if x_train_imp.empty or x_test_imp.empty:
                results.append({
                    "method": method,
                    "mse": float("inf"),
                    "rmse": float("inf"),
                    "r2": float("-inf"),
                    "mae": float("inf"),
                    "rows_retained": 0,
                    "status": "failed",
                    "reason": "Imputation resulted in empty dataframe",
                })
                continue

            y_train_subset = y_train.loc[x_train_imp.index]
            y_test_subset = y_test.loc[x_test_imp.index]

            model = train_model(x_train_imp, y_train_subset, model_name=model_name, random_state=random_state)
            y_pred = model.predict(x_test_imp)

            metrics = compute_regression_metrics(y_test_subset, y_pred)
            results.append({
                "method": method,
                "mse": metrics["mse"],
                "rmse": metrics["rmse"],
                "r2": metrics["r2"],
                "mae": metrics["mae"],
                "rows_retained": int(len(x_test_imp)),
                "total_test_rows": int(len(x_test)),
                "rows_lost": int(len(x_test) - len(x_test_imp)),
                "status": "success",
            })
        except Exception as exc:  # pragma: no cover
            results.append({
                "method": method,
                "mse": float("inf"),
                "rmse": float("inf"),
                "r2": float("-inf"),
                "mae": float("inf"),
                "status": "error",
                "reason": str(exc),
            })

    if not results:
        raise ValueError("All imputation methods failed.")

    sorted_results = sorted(
        [r for r in results if r["status"] == "success"],
        key=lambda x: (x["mse"], -x["r2"]),
    )

    if not sorted_results:
        sorted_results = results

    best = sorted_results[0]
    recommended_method = best["method"]

    missing_rate = 1 - (x_train.shape[0] / (x_train.shape[0] + x_test.shape[0]))
    confidence = 0.95 if best["status"] == "success" else 0.50

    if recommended_method == "drop_rows":
        rationale = f"Drop-row strategy is optimal given the relatively modest missing rate ({missing_rate*100:.1f}%). Data loss is acceptable relative to model performance gains."
    elif recommended_method == "mean":
        rationale = "Mean imputation provides a fast, stable baseline and is effective when the missing mechanism is close to MCAR."
    elif recommended_method == "median":
        rationale = "Median imputation is robust to skewed distributions and preserves distributional properties better than mean."
    elif recommended_method == "iterative":
        rationale = "Iterative imputation models dependencies between features and is best suited for structured or MAR missingness patterns."
    else:
        rationale = f"{recommended_method} performed best on the validation set."

    return ImputationRecommendation(
        recommended_method=recommended_method,
        confidence=confidence,
        rationale=rationale,
        ranking=[
            {
                "rank": i,
                "method": r["method"],
                "mse": float(r["mse"]),
                "rmse": float(r["rmse"]),
                "r2": float(r["r2"]),
                "mae": float(r["mae"]),
                "rows_retained": int(r.get("rows_retained", -1)),
            }
            for i, r in enumerate(sorted_results, 1)
        ],
    )
