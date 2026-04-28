"""SHAP-based feature importance and model explainability."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


def extract_feature_importance(
    model_pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    random_state: int = 42,
) -> dict[str, Any]:
    """Extract feature importance from trained model using SHAP or coefficients."""

    try:
        estimator = model_pipeline.named_steps.get("model")
        if estimator is None:
            return {"method": "none", "features": []}

        def _normalize_to_percentage(values: np.ndarray) -> np.ndarray:
            safe = np.clip(values.astype(float), 0.0, None)
            total = float(safe.sum())
            if total <= 0:
                return np.zeros_like(safe)
            return (safe / total) * 100.0

        if model_name in ("ridge", "lasso", "linear_regression"):
            coef = np.asarray(estimator.coef_, dtype=float)
            coef_importance = np.abs(coef)
            perm = permutation_importance(
                model_pipeline,
                x_test,
                y_test,
                n_repeats=10,
                random_state=random_state,
                scoring="neg_mean_squared_error",
            )
            perm_importance = np.clip(np.asarray(perm.importances_mean, dtype=float), 0.0, None)

            combined = 0.6 * coef_importance + 0.4 * perm_importance
            percentages = _normalize_to_percentage(combined)

            features = [
                {
                    "name": col,
                    "importance": float(combined[i]),
                    "importance_pct": float(percentages[i]),
                    "direction": "positive" if coef[i] > 0 else "negative",
                }
                for i, col in enumerate(x_test.columns)
            ]
            features = sorted(features, key=lambda x: x["importance_pct"], reverse=True)
            return {
                "method": "blended_coefficients_permutation",
                "features": features[:10],
            }

        if model_name == "random_forest":
            tree_importance = getattr(estimator, "feature_importances_", None)
            if tree_importance is None:
                return {"method": "none", "features": []}

            perm = permutation_importance(
                model_pipeline,
                x_test,
                y_test,
                n_repeats=8,
                random_state=random_state,
                scoring="neg_mean_squared_error",
            )
            perm_importance = np.clip(np.asarray(perm.importances_mean, dtype=float), 0.0, None)
            tree_importance = np.clip(np.asarray(tree_importance, dtype=float), 0.0, None)

            combined = 0.5 * tree_importance + 0.5 * perm_importance
            total = float(combined.sum())
            percentages = (combined / total * 100.0) if total > 0 else np.zeros_like(combined)

            features = [
                {
                    "name": col,
                    "importance": float(combined[i]),
                    "importance_pct": float(percentages[i]),
                    "direction": "n/a",
                }
                for i, col in enumerate(x_test.columns)
            ]
            features = sorted(features, key=lambda x: x["importance_pct"], reverse=True)
            return {
                "method": "blended_tree_permutation",
                "features": features[:10],
            }

        return {"method": "none", "features": []}

    except Exception:  # pragma: no cover
        return {"method": "none", "features": [], "error": "Could not extract importance"}


def compute_shap_values(
    model_pipeline,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    model_name: str,
    sample_size: int = 100,
) -> dict[str, Any]:
    """Compute SHAP values for model explainability (computationally intensive)."""

    if not HAS_SHAP:
        return {"method": "none", "error": "SHAP not installed (optional dependency)"}

    try:
        estimator = model_pipeline.named_steps.get("model")
        if estimator is None or model_name == "random_forest":
            return {"method": "none", "error": "SHAP not available for this model"}

        x_train_sample = x_train.iloc[:min(sample_size, len(x_train))]
        explainer = shap.LinearExplainer(estimator, x_train_sample)
        shap_values = explainer.shap_values(x_test.iloc[:min(50, len(x_test))])

        if isinstance(shap_values, list):
            shap_values_array = shap_values[0]
        else:
            shap_values_array = shap_values

        mean_abs_shap = np.abs(shap_values_array).mean(axis=0)
        features = [
            {
                "name": col,
                "shap_importance": float(mean_abs_shap[i]),
            }
            for i, col in enumerate(x_test.columns)
        ]
        features = sorted(features, key=lambda x: x["shap_importance"], reverse=True)

        return {
            "method": "shap",
            "features": features[:10],
            "sampled_test_rows": min(50, len(x_test)),
        }
    except Exception as exc:  # pragma: no cover
        return {"method": "none", "error": f"SHAP computation failed: {exc}"}
