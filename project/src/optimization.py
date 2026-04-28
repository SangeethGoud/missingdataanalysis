"""Bayesian hyperparameter search for regression models."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import optuna
import pandas as pd
from sklearn.model_selection import KFold, cross_validate

from .config import DEFAULT_CV_SPLITS, DEFAULT_RANDOM_STATE
from .models import build_model


@dataclass(frozen=True)
class OptimizationResult:
    """Best-found Bayesian optimization result."""

    model_name: str
    best_params: dict[str, Any]
    best_cv_mse: float
    best_cv_r2: float
    trial_count: int


def _cross_validated_scores(x_train: pd.DataFrame, y_train: pd.Series, model_name: str, params: dict[str, Any], random_state: int, cv_splits: int) -> tuple[float, float]:
    pipeline = build_model(model_name=model_name, params=params, random_state=random_state)
    cross_validator = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    scores = cross_validate(
        pipeline,
        x_train,
        y_train,
        cv=cross_validator,
        scoring={"mse": "neg_mean_squared_error", "r2": "r2"},
        n_jobs=-1,
        error_score="raise",
    )
    mean_mse = float(-scores["test_mse"].mean())
    mean_r2 = float(scores["test_r2"].mean())
    return mean_mse, mean_r2


def optimize_model(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str,
    n_trials: int = 25,
    cv_splits: int = DEFAULT_CV_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> OptimizationResult:
    """Run Bayesian optimization for the selected regression model."""

    normalized_name = model_name.lower().strip()
    effective_cv_splits = min(cv_splits, int(len(x_train)))
    if effective_cv_splits < 2:
        raise ValueError("Not enough training samples for cross-validation. At least 2 rows are required.")

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="minimize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        if normalized_name == "linear_regression":
            params = {
                "fit_intercept": trial.suggest_categorical("fit_intercept", [True, False]),
                "positive": trial.suggest_categorical("positive", [False, True]),
            }
        elif normalized_name == "ridge":
            params = {
                "alpha": trial.suggest_float("alpha", 1e-4, 1e2, log=True),
                "fit_intercept": trial.suggest_categorical("fit_intercept", [True, False]),
                "solver": trial.suggest_categorical("solver", ["auto", "svd", "cholesky", "lsqr", "sag", "saga"]),
            }
        elif normalized_name == "lasso":
            params = {
                "alpha": trial.suggest_float("alpha", 1e-4, 1e1, log=True),
                "fit_intercept": trial.suggest_categorical("fit_intercept", [True, False]),
                "max_iter": trial.suggest_int("max_iter", 3000, 12000, step=1000),
                "selection": trial.suggest_categorical("selection", ["cyclic", "random"]),
            }
        elif normalized_name == "random_forest":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
                "max_depth": trial.suggest_categorical("max_depth", [None, 6, 10, 14, 20]),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 4),
            }
        else:
            raise ValueError(f"Unsupported model for optimization: {model_name}")

        mean_mse, _ = _cross_validated_scores(
            x_train=x_train,
            y_train=y_train,
            model_name=normalized_name,
            params=params,
            random_state=random_state,
            cv_splits=effective_cv_splits,
        )
        trial.set_user_attr("cv_mse", mean_mse)
        return mean_mse

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_params = dict(study.best_trial.params)
    best_mse, best_r2 = _cross_validated_scores(
        x_train=x_train,
        y_train=y_train,
        model_name=normalized_name,
        params=best_params,
        random_state=random_state,
        cv_splits=effective_cv_splits,
    )

    return OptimizationResult(
        model_name=normalized_name,
        best_params=best_params,
        best_cv_mse=best_mse,
        best_cv_r2=best_r2,
        trial_count=len(study.trials),
    )
