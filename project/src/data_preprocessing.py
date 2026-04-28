"""Dataset loading, synthesis, and controlled missingness injection."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from .config import DEFAULT_FEATURE_COUNT, DEFAULT_MISSING_RATE, DEFAULT_RANDOM_STATE, DEFAULT_SAMPLE_SIZE, DEFAULT_TARGET_COLUMN


@dataclass(frozen=True)
class DatasetSpec:
    """Specification for a synthetic regression dataset."""

    n_samples: int = DEFAULT_SAMPLE_SIZE
    n_features: int = DEFAULT_FEATURE_COUNT
    noise: float = 12.0
    random_state: int = DEFAULT_RANDOM_STATE
    missing_rate: float = DEFAULT_MISSING_RATE
    structured_missingness: bool = False


def create_synthetic_dataset(spec: DatasetSpec | None = None) -> pd.DataFrame:
    """Create a reproducible regression dataset with controllable missingness."""

    spec = spec or DatasetSpec()
    rng = np.random.default_rng(spec.random_state)

    # Build correlated numeric features with mild non-linearity so the target is
    # predictable but not perfectly recoverable.
    base = rng.normal(loc=0.0, scale=1.0, size=(spec.n_samples, spec.n_features))
    mixing = np.eye(spec.n_features) + rng.normal(0.0, 0.08, size=(spec.n_features, spec.n_features))
    features = base @ mixing

    coef_linear = rng.uniform(2.5, 5.0, size=spec.n_features) * rng.choice([-1.0, 1.0], size=spec.n_features)
    linear_part = features @ coef_linear

    pair_count = max(1, min(3, spec.n_features // 2))
    interaction_part = np.zeros(spec.n_samples)
    for _ in range(pair_count):
        i, j = rng.choice(spec.n_features, size=2, replace=False)
        interaction_part += 0.12 * features[:, i] * features[:, j]

    nonlinear_part = 0.08 * np.sin(features[:, 0])
    if spec.n_features > 2:
        nonlinear_part += 0.06 * np.square(features[:, 2])

    # Heteroscedastic Gaussian noise keeps metrics realistic and non-perfect.
    noise_scale = spec.noise * (0.12 + 0.03 * np.abs(features[:, 1 % spec.n_features]))
    stochastic_noise = rng.normal(0.0, noise_scale, size=spec.n_samples)
    target = linear_part + interaction_part + nonlinear_part + stochastic_noise

    columns = [f"feature_{index + 1}" for index in range(spec.n_features)]
    frame = pd.DataFrame(features, columns=columns)
    frame[DEFAULT_TARGET_COLUMN] = target
    return introduce_missing_values(
        frame,
        missing_rate=spec.missing_rate,
        random_state=spec.random_state,
        structured=spec.structured_missingness,
        target_column=DEFAULT_TARGET_COLUMN,
    )


def load_dataframe(file_path: str | Path | BytesIO | None) -> pd.DataFrame:
    """Load a CSV dataset from disk or from an in-memory buffer."""

    if file_path is None:
        raise ValueError("file_path cannot be None")

    if isinstance(file_path, BytesIO):
        file_path.seek(0)
        return pd.read_csv(file_path)

    return pd.read_csv(Path(file_path))


def introduce_missing_values(
    df: pd.DataFrame,
    missing_rate: float = DEFAULT_MISSING_RATE,
    random_state: int = DEFAULT_RANDOM_STATE,
    structured: bool = False,
    target_column: str = DEFAULT_TARGET_COLUMN,
) -> pd.DataFrame:
    """Inject missing values into feature columns while preserving the target."""

    if missing_rate <= 0:
        return df.copy()

    rng = np.random.default_rng(random_state)
    result = df.copy()
    feature_columns = [column for column in result.columns if column != target_column]

    if not feature_columns:
        return result

    feature_frame = result[feature_columns].copy()
    total_cells = feature_frame.size
    missing_cells = max(1, int(total_cells * missing_rate))

    if structured:
        block_rows = max(1, int(len(result) * min(0.35, missing_rate * 2)))
        block_columns = max(1, len(feature_columns) // 2)
        row_indices = rng.choice(result.index.to_numpy(), size=block_rows, replace=False)
        selected_columns = feature_columns[:block_columns]
        for column in selected_columns:
            column_mask = rng.random(block_rows) < 0.8
            result.loc[row_indices[column_mask], column] = np.nan

        remaining_cells = max(0, missing_cells - int(block_rows * block_columns * 0.8))
        if remaining_cells:
            row_indices = rng.choice(result.index.to_numpy(), size=min(len(result), remaining_cells), replace=True)
            column_indices = rng.choice(feature_columns, size=remaining_cells, replace=True)
            for row_index, column in zip(row_indices, column_indices):
                result.at[row_index, column] = np.nan
    else:
        mask = rng.random(feature_frame.shape) < missing_rate
        result.loc[:, feature_columns] = feature_frame.mask(mask)

    return result


def split_features_target(df: pd.DataFrame, target_column: str = DEFAULT_TARGET_COLUMN) -> tuple[pd.DataFrame, pd.Series]:
    """Split a dataframe into feature matrix and target series."""

    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' was not found in the dataframe.")

    cleaned = df.dropna(subset=[target_column]).copy()
    features = cleaned.drop(columns=[target_column])

    # Guard against accidental leakage columns that directly proxy the target.
    leakage_name_tokens = {target_column.lower(), "label", "y", "target"}
    leak_columns = [
        column
        for column in features.columns
        if str(column).strip().lower() in leakage_name_tokens
        or str(column).strip().lower().startswith(f"{target_column.lower()}_")
    ]
    if leak_columns:
        features = features.drop(columns=leak_columns, errors="ignore")

    # Real datasets often include categorical columns; one-hot encoding keeps
    # imputation and model training numeric without requiring manual preprocessing.
    features = pd.get_dummies(features, dummy_na=True)

    raw_target = cleaned[target_column]
    target = pd.to_numeric(raw_target, errors="coerce")
    if target.notna().all():
        target = target.astype(float)
    else:
        target_labels = raw_target.astype("string").fillna("__missing__")
        encoded_target, categories = pd.factorize(target_labels, sort=True)
        target = pd.Series(encoded_target.astype(float), index=raw_target.index, name=raw_target.name)
        if len(categories) == 0:
            raise ValueError(f"Target column '{target_column}' does not contain any usable values.")

    valid_index = target.dropna().index
    features = features.loc[valid_index]
    target = target.loc[valid_index]

    # Remove near-perfect proxies discovered after encoding.
    numeric_cols = features.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        corr = features[numeric_cols].corrwith(target).abs()
        proxy_columns = corr[corr > 0.9995].index.tolist()
        if proxy_columns:
            pruned_features = features.drop(columns=proxy_columns, errors="ignore")
            if not pruned_features.empty:
                features = pruned_features

    if features.empty or target.empty:
        numeric_columns = [str(column) for column in df.select_dtypes(include=[np.number]).columns if str(column) != str(target_column)]
        numeric_hint = ", ".join(numeric_columns) if numeric_columns else "none"
        raise ValueError(
            f"Target column '{target_column}' could not be prepared for modeling. "
            f"Available numeric columns: {numeric_hint}."
        )

    return features, target


def infer_target_column(df: pd.DataFrame, preferred_target: str = DEFAULT_TARGET_COLUMN) -> str:
    """Return the preferred target column or fall back to the final column."""

    if preferred_target in df.columns:
        return preferred_target

    numeric_columns = [column for column in df.columns if is_numeric_dtype(df[column])]
    if numeric_columns:
        return numeric_columns[-1]

    if preferred_target in df.columns:
        return preferred_target

    return df.columns[-1]
