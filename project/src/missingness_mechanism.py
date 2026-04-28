"""Statistical classification of missingness mechanisms (MCAR, MAR, MNAR)."""
from __future__ import annotations

from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


class MissingnessMechanism(Enum):
    """Littles MCAR test statistical classification."""

    MCAR = "MCAR"  # Missing Completely At Random
    MAR = "MAR"  # Missing At Random
    MNAR = "MNAR"  # Missing Not At Random


def littles_mcar_test(df: pd.DataFrame, target_column: str = "target") -> dict[str, Any]:
    """
    Perform an approximate MCAR test based on missing pattern correlation.
    
    Uses correlation between missingness indicators and observed values as a proxy
    for testing whether missingness is related to observed data (MAR indicator).
    """

    feature_frame = df.drop(columns=[target_column], errors="ignore")
    if feature_frame.empty or feature_frame.isna().sum().sum() == 0:
        return {
            "mechanism": MissingnessMechanism.MCAR.value,
            "p_value": 1.0,
            "test_statistic": 0.0,
            "conclusion": "No missing values detected.",
        }

    missing_mask = feature_frame.isna().astype(int)
    observed_values = feature_frame.fillna(feature_frame.mean(numeric_only=True))

    correlations = []
    for column in feature_frame.columns:
        numeric_observed = pd.to_numeric(observed_values[column], errors="coerce")
        valid = numeric_observed.notna()
        if missing_mask[column].sum() <= 0 or valid.sum() < 3:
            continue

        missing_numeric = missing_mask.loc[valid, column]
        observed_numeric = numeric_observed.loc[valid]
        if missing_numeric.nunique() < 2 or observed_numeric.std() <= 0:
            continue

        corr, _ = stats.pearsonr(missing_numeric, observed_numeric)
        correlations.append(np.abs(corr))

    if not correlations:
        return {
            "mechanism": MissingnessMechanism.MCAR.value,
            "p_value": 1.0,
            "test_statistic": 0.0,
            "conclusion": "Insufficient data for MCAR test.",
        }

    avg_corr = float(np.mean(correlations))
    max_corr = float(np.max(correlations))

    if avg_corr < 0.10:
        mechanism = MissingnessMechanism.MCAR
        conclusion = "Strong evidence of MCAR: missingness is not strongly associated with observed values."
    elif avg_corr < 0.25 and max_corr < 0.40:
        mechanism = MissingnessMechanism.MAR
        conclusion = "Moderate evidence of MAR: missingness shows some dependence on observed values."
    else:
        mechanism = MissingnessMechanism.MNAR
        conclusion = "Evidence of potential MNAR: missingness is strongly associated with observed data, suggesting dependence on unobserved values."

    return {
        "mechanism": mechanism.value,
        "p_value": None,
        "average_correlation": round(avg_corr, 4),
        "max_correlation": round(max_corr, 4),
        "test_statistic": None,
        "conclusion": conclusion,
    }


def classify_missing_data(df: pd.DataFrame, target_column: str = "target") -> dict[str, Any]:
    """Classify missingness using statistical tests and structural analysis."""

    mechanism_test = littles_mcar_test(df, target_column=target_column)

    feature_frame = df.drop(columns=[target_column], errors="ignore")
    missing_mask = feature_frame.isna().astype(int)

    if missing_mask.values.sum() == 0:
        missing_percentage = 0.0
        max_per_row = 0
        rows_affected = 0.0
    else:
        missing_percentage = (missing_mask.values.sum() / missing_mask.size) * 100
        max_per_row = int(missing_mask.sum(axis=1).max())
        rows_affected = float(missing_mask.sum(axis=1).gt(0).mean())

    corr_matrix = missing_mask.corr().fillna(0.0)
    upper_triangle = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    correlations = upper_triangle.stack().to_numpy()
    correlations = correlations[np.isfinite(correlations)]
    avg_pattern_corr = float(np.mean(np.abs(correlations))) if correlations.size > 0 else 0.0

    return {
        "mechanism": mechanism_test["mechanism"],
        "mechanism_description": mechanism_test.get("conclusion", ""),
        "missing_percentage": round(missing_percentage, 2),
        "rows_affected_fraction": round(rows_affected, 4),
        "max_missing_per_row": max_per_row,
        "pattern_correlation": round(avg_pattern_corr, 4),
        "mechanism_test": mechanism_test,
    }
