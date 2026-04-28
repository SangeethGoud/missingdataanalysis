"""Model factory and training utilities for regression experiments."""
from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import DEFAULT_RANDOM_STATE

SUPPORTED_MODELS = ("linear_regression", "ridge", "lasso", "random_forest")


def build_model(model_name: str, params: dict[str, Any] | None = None, random_state: int = DEFAULT_RANDOM_STATE) -> Pipeline:
    """Build a fit-ready regression pipeline for the requested model."""

    params = params or {}
    normalized_name = model_name.lower().strip()

    if normalized_name == "linear_regression":
        estimator = LinearRegression(
            fit_intercept=params.get("fit_intercept", True),
            positive=params.get("positive", False),
        )
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", estimator),
        ])

    if normalized_name == "ridge":
        estimator = Ridge(
            alpha=float(params.get("alpha", 1.0)),
            fit_intercept=params.get("fit_intercept", True),
            solver=params.get("solver", "auto"),
            random_state=random_state,
        )
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", estimator),
        ])

    if normalized_name == "lasso":
        estimator = Lasso(
            alpha=float(params.get("alpha", 1.0)),
            fit_intercept=params.get("fit_intercept", True),
            max_iter=int(params.get("max_iter", 5000)),
            selection=params.get("selection", "cyclic"),
            random_state=random_state,
        )
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", estimator),
        ])

    if normalized_name == "random_forest":
        estimator = RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 200)),
            max_depth=params.get("max_depth", None),
            min_samples_split=int(params.get("min_samples_split", 2)),
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            random_state=random_state,
            n_jobs=-1,
        )
        return Pipeline([
            ("model", estimator),
        ])

    raise ValueError(f"Unsupported model: {model_name}. Supported models are: {', '.join(SUPPORTED_MODELS)}")


def train_model(
    x_train,
    y_train,
    model_name: str,
    params: dict[str, Any] | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Pipeline:
    """Fit the requested model and return the trained pipeline."""

    pipeline = build_model(model_name=model_name, params=params, random_state=random_state)
    pipeline.fit(x_train, y_train)
    return pipeline
