"""Reusable missing-data imputation strategies."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

from .config import DEFAULT_RANDOM_STATE


@dataclass(frozen=True)
class ImputationResult:
    """Container for transformed matrices and metadata."""

    x_train: pd.DataFrame
    x_test: pd.DataFrame
    metadata: dict[str, Any]


def apply_imputation_strategy(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    strategy: str,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> ImputationResult:
    """Apply one of the supported imputation strategies to train and test data."""

    normalized_strategy = strategy.lower().strip()

    if normalized_strategy == "drop_rows":
        x_train_clean = x_train.dropna().copy()
        x_test_clean = x_test.dropna().copy()
        metadata = {
            "strategy": normalized_strategy,
            "train_rows_before": int(len(x_train)),
            "train_rows_after": int(len(x_train_clean)),
            "test_rows_before": int(len(x_test)),
            "test_rows_after": int(len(x_test_clean)),
        }
        return ImputationResult(x_train_clean, x_test_clean, metadata)

    if normalized_strategy == "mean":
        imputer = SimpleImputer(strategy="mean")
    elif normalized_strategy == "median":
        imputer = SimpleImputer(strategy="median")
    elif normalized_strategy == "iterative":
        imputer = IterativeImputer(
            random_state=random_state,
            max_iter=20,
            sample_posterior=False,
            initial_strategy="median",
        )
    else:
        raise ValueError(f"Unsupported imputation strategy: {strategy}")

    x_train_imputed = pd.DataFrame(
        imputer.fit_transform(x_train),
        columns=x_train.columns,
        index=x_train.index,
    )
    x_test_imputed = pd.DataFrame(
        imputer.transform(x_test),
        columns=x_test.columns,
        index=x_test.index,
    )

    metadata = {
        "strategy": normalized_strategy,
        "imputer": imputer.__class__.__name__,
        "train_rows_before": int(len(x_train)),
        "train_rows_after": int(len(x_train_imputed)),
        "test_rows_before": int(len(x_test)),
        "test_rows_after": int(len(x_test_imputed)),
    }
    return ImputationResult(x_train_imputed, x_test_imputed, metadata)
