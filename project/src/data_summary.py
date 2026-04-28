"""Compact dataset summary helpers for uploaded CSV files."""
from __future__ import annotations

from typing import Any

import pandas as pd
from pandas.api.types import is_numeric_dtype


def generate_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Build a concise dataset summary payload for UI consumption."""

    if df.empty:
        raise ValueError("Uploaded dataset is empty.")

    rows = int(df.shape[0])
    columns = int(df.shape[1])
    column_names = [str(column) for column in df.columns.tolist()]
    target = column_names[-1]
    numeric_columns = [str(column) for column in df.columns if is_numeric_dtype(df[column])]
    if target not in numeric_columns and numeric_columns:
        target = numeric_columns[-1]
    target_dtype = str(df[target].dtype)

    missing_total = int(df.isna().sum().sum())
    total_cells = rows * columns
    missing_percent = round((missing_total / total_cells) * 100, 2) if total_cells else 0.0

    missing_by_column = df.isna().sum()
    if int(missing_by_column.max()) > 0:
        most_missing_column = str(missing_by_column.idxmax())
    else:
        most_missing_column = "None"

    numeric_columns = int(df.select_dtypes(include=["number"]).shape[1])
    categorical_columns = int(columns - numeric_columns)
    column_descriptions = {
        str(column): (
            "Numerical feature"
            if str(df[column].dtype) in {"int64", "float64", "int32", "float32"}
            else "Categorical/text feature"
        )
        for column in column_names[:-1]
    }

    if missing_total == 0:
        summary_text = (
            f"This dataset contains {rows} rows and {columns} columns. "
            f"The target variable is '{target}'. No missing values were detected."
        )
    else:
        summary_text = (
            f"This dataset contains {rows} rows and {columns} columns. "
            f"The target variable is '{target}'. There are {missing_total} missing values ({missing_percent}%). "
            f"The column '{most_missing_column}' has the highest missing data."
        )

    dataset_description = (
        f"This dataset has {rows} rows and {columns} columns ({numeric_columns} numeric, {categorical_columns} non-numeric). "
        f"The target '{target}' ({target_dtype}) is predicted from feature columns. "
        f"Overall missingness is {missing_percent}% and is handled using the selected imputation strategy before model training."
    )

    return {
        "rows": rows,
        "columns": columns,
        "column_names": column_names,
        "column_descriptions": column_descriptions,
        "target": target,
        "target_dtype": target_dtype,
        "missing_total": missing_total,
        "missing_percent": missing_percent,
        "most_missing_column": most_missing_column,
        "summary_text": summary_text,
        "dataset_description": dataset_description,
    }