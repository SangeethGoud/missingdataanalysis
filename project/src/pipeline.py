"""End-to-end orchestration for missing-data analysis and model comparison."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    DEFAULT_CV_SPLITS,
    DEFAULT_MISSING_RATE,
    DEFAULT_N_TRIALS,
    DEFAULT_RANDOM_STATE,
    DEFAULT_TARGET_COLUMN,
    DEFAULT_TEST_SIZE,
    RESULTS_DIR,
    ensure_project_directories,
)
from .data_preprocessing import DatasetSpec, create_synthetic_dataset, infer_target_column, load_dataframe, split_features_target
from .evaluation import build_results_dataframe, compute_regression_metrics, plot_actual_vs_predicted, plot_metric_comparison, plot_residual_distribution, plot_qq_normal, plot_residuals_vs_predicted, save_results, to_json_safe
from .imputation import apply_imputation_strategy
from .missing_analysis import analyze_missing_data, create_missingness_plots
from .models import SUPPORTED_MODELS, train_model
from .optimization import optimize_model
from .explainability import extract_feature_importance, compute_shap_values
from .insights import generate_insights
from .imputation_selection import rank_imputation_methods


DEFAULT_IMPUTATION_METHODS = ("drop_rows", "mean", "median", "iterative")
DEFAULT_MODEL_SET = ("linear_regression", "ridge", "lasso")


@dataclass(frozen=True)
class ExperimentArtifactBundle:
    """File paths for generated artifacts."""

    results_csv: str
    results_json: str
    missingness_heatmap: str
    missingness_bar: str
    actual_vs_predicted: str
    residual_distribution: str
    residuals_vs_predicted: str
    qq_plot: str
    performance_chart: str


@dataclass(frozen=True)
class ExperimentBundle:
    """Structured return value for the pipeline."""

    analysis: dict[str, Any]
    results_table: list[dict[str, Any]]
    best_run: dict[str, Any]
    predictions: list[dict[str, Any]]
    artifacts: dict[str, str]
    insights: dict[str, str]
    feature_importance: dict[str, Any]
    imputation_ranking: list[dict[str, Any]]


def _prepare_dataframe(
    dataframe: pd.DataFrame | None,
    target_column: str,
    missing_rate: float,
    random_state: int,
    sample_size: int,
    feature_count: int,
    structured_missingness: bool,
) -> pd.DataFrame:
    if dataframe is not None:
        return dataframe.copy()

    return create_synthetic_dataset(
        DatasetSpec(
            n_samples=sample_size,
            n_features=feature_count,
            random_state=random_state,
            missing_rate=missing_rate,
            structured_missingness=structured_missingness,
        )
    )


def _align_target(y: pd.Series, aligned_index: pd.Index) -> pd.Series:
    return y.loc[aligned_index]


def _selection_score(row: dict[str, Any]) -> float:
    val_mse = row.get("val_mse")
    if isinstance(val_mse, (int, float)):
        return float(val_mse)
    return float(row.get("mse", float("inf")))


def run_experiment(
    dataframe: pd.DataFrame | None = None,
    *,
    target_column: str = DEFAULT_TARGET_COLUMN,
    missing_rate: float = DEFAULT_MISSING_RATE,
    random_state: int = DEFAULT_RANDOM_STATE,
    sample_size: int = 600,
    feature_count: int = 8,
    structured_missingness: bool = False,
    imputation_methods: tuple[str, ...] = DEFAULT_IMPUTATION_METHODS,
    model_names: tuple[str, ...] = DEFAULT_MODEL_SET,
    optimize: bool = True,
    n_trials: int = DEFAULT_N_TRIALS,
    test_size: float = DEFAULT_TEST_SIZE,
    cv_splits: int = DEFAULT_CV_SPLITS,
    output_dir: str | Path = RESULTS_DIR,
) -> ExperimentBundle:
    """Execute the full analysis, training, optimization, and artifact generation workflow."""

    ensure_project_directories()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    frame = _prepare_dataframe(
        dataframe=dataframe,
        target_column=target_column,
        missing_rate=missing_rate,
        random_state=random_state,
        sample_size=sample_size,
        feature_count=feature_count,
        structured_missingness=structured_missingness,
    )

    detected_target = infer_target_column(frame, preferred_target=target_column)
    analysis = analyze_missing_data(frame, target_column=detected_target)
    artifact_paths = create_missingness_plots(frame, output_path, target_column=detected_target)

    features, target = split_features_target(frame, target_column=detected_target)
    x_train_full, x_test, y_train_full, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
    )

    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=0.2,
        random_state=random_state,
    )

    experiment_rows: list[dict[str, Any]] = []
    best_run: dict[str, Any] | None = None
    best_predictions = None
    best_truth = None
    best_x_train_imp = None
    best_y_train_imp = None
    best_x_test_imp = None
    best_y_test_imp = None

    for imputation_method in imputation_methods:
        imputation_result_val = apply_imputation_strategy(x_train, x_val, imputation_method, random_state=random_state)
        x_train_imp = imputation_result_val.x_train
        x_val_imp = imputation_result_val.x_test
        imputation_result_test = apply_imputation_strategy(x_train, x_test, imputation_method, random_state=random_state)
        x_test_imp = imputation_result_test.x_test

        if x_train_imp.empty or x_val_imp.empty or x_test_imp.empty:
            continue

        y_train_imp = _align_target(y_train, x_train_imp.index)
        y_val_imp = _align_target(y_val, x_val_imp.index)
        y_test_imp = _align_target(y_test, x_test_imp.index)

        for model_name in model_names:
            baseline_model = train_model(x_train_imp, y_train_imp, model_name=model_name, params=None, random_state=random_state)
            baseline_val_predictions = baseline_model.predict(x_val_imp)
            baseline_val_metrics = compute_regression_metrics(y_val_imp, baseline_val_predictions)
            baseline_predictions = baseline_model.predict(x_test_imp)
            baseline_metrics = compute_regression_metrics(y_test_imp, baseline_predictions)
            baseline_row = {
                "imputation_method": imputation_method,
                "model_name": model_name,
                "optimized": False,
                "train_rows": int(len(x_train_imp)),
                "val_rows": int(len(x_val_imp)),
                "test_rows": int(len(x_test_imp)),
                "params": {},
                "val_mse": baseline_val_metrics["mse"],
                "val_rmse": baseline_val_metrics["rmse"],
                "val_r2": baseline_val_metrics["r2"],
                "val_mae": baseline_val_metrics["mae"],
                **baseline_metrics,
            }
            experiment_rows.append(baseline_row)

            if best_run is None or _selection_score(baseline_row) < _selection_score(best_run):
                best_run = dict(baseline_row)
                best_predictions = baseline_predictions
                best_truth = y_test_imp
                best_x_train_imp = x_train_imp
                best_y_train_imp = y_train_imp
                best_x_test_imp = x_test_imp
                best_y_test_imp = y_test_imp

            if optimize:
                try:
                    optimization_result = optimize_model(
                        x_train=x_train_imp,
                        y_train=y_train_imp,
                        model_name=model_name,
                        n_trials=n_trials,
                        cv_splits=cv_splits,
                        random_state=random_state,
                    )
                    optimized_model = train_model(
                        x_train_imp,
                        y_train_imp,
                        model_name=model_name,
                        params=optimization_result.best_params,
                        random_state=random_state,
                    )
                    optimized_val_predictions = optimized_model.predict(x_val_imp)
                    optimized_val_metrics = compute_regression_metrics(y_val_imp, optimized_val_predictions)
                    optimized_predictions = optimized_model.predict(x_test_imp)
                    optimized_metrics = compute_regression_metrics(y_test_imp, optimized_predictions)
                    optimized_row = {
                        "imputation_method": imputation_method,
                        "model_name": model_name,
                        "optimized": True,
                        "train_rows": int(len(x_train_imp)),
                        "val_rows": int(len(x_val_imp)),
                        "test_rows": int(len(x_test_imp)),
                        "params": optimization_result.best_params,
                        "cv_mse": optimization_result.best_cv_mse,
                        "cv_r2": optimization_result.best_cv_r2,
                        "trials": optimization_result.trial_count,
                        "val_mse": optimized_val_metrics["mse"],
                        "val_rmse": optimized_val_metrics["rmse"],
                        "val_r2": optimized_val_metrics["r2"],
                        "val_mae": optimized_val_metrics["mae"],
                        **optimized_metrics,
                    }
                    experiment_rows.append(optimized_row)

                    if best_run is None or _selection_score(optimized_row) < _selection_score(best_run):
                        best_run = dict(optimized_row)
                        best_predictions = optimized_predictions
                        best_truth = y_test_imp
                        best_x_train_imp = x_train_imp
                        best_y_train_imp = y_train_imp
                        best_x_test_imp = x_test_imp
                        best_y_test_imp = y_test_imp
                except ValueError:
                    # Skip optimized run when CV cannot be computed for very small training subsets.
                    pass

    if not experiment_rows:
        raise RuntimeError("No valid experiment rows were generated. Check the dataset and imputation strategy.")

    results_frame = build_results_dataframe(experiment_rows)
    persisted = save_results(results_frame, output_path)
    performance_chart = plot_metric_comparison(results_frame, output_path / "performance_comparison.png")

    if best_run is None or best_predictions is None or best_truth is None:
        raise RuntimeError("Unable to identify a best run for diagnostic plots.")

    prediction_frame = pd.DataFrame(
        {
            "Actual": pd.Series(best_truth).reset_index(drop=True).astype(float).round(4),
            "Predicted": pd.Series(best_predictions).reset_index(drop=True).astype(float).round(4),
        }
    )
    prediction_frame["Error"] = (prediction_frame["Actual"] - prediction_frame["Predicted"]).round(4)
    prediction_frame["AbsError"] = prediction_frame["Error"].abs().round(4)
    prediction_rows = to_json_safe(prediction_frame.to_dict(orient="records"))
    prediction_csv = output_path / "predictions_output.csv"
    prediction_frame.to_csv(prediction_csv, index=False)

    actual_vs_predicted = plot_actual_vs_predicted(
        best_truth,
        best_predictions,
        output_path / "actual_vs_predicted.png",
        title=f"Actual vs Predicted ({best_run['imputation_method']} | {best_run['model_name']})",
    )
    residual_distribution = plot_residual_distribution(
        best_truth,
        best_predictions,
        output_path / "residual_distribution.png",
        title=f"Residual Distribution ({best_run['imputation_method']} | {best_run['model_name']})",
    )
    residuals_vs_predicted = plot_residuals_vs_predicted(
        best_truth,
        best_predictions,
        output_path / "residuals_vs_predicted.png",
        title=f"Residuals vs Predicted ({best_run['imputation_method']} | {best_run['model_name']})",
    )
    qq_plot = plot_qq_normal(
        best_truth,
        best_predictions,
        output_path / "qq_plot.png",
        title=f"Q-Q Plot ({best_run['imputation_method']} | {best_run['model_name']})",
    )

    artifacts = {
        "results_csv": persisted["csv"],
        "results_json": persisted["json"],
        "missingness_heatmap": artifact_paths["heatmap"],
        "missingness_bar": artifact_paths["bar_plot"],
        "actual_vs_predicted": actual_vs_predicted,
        "residual_distribution": residual_distribution,
        "residuals_vs_predicted": residuals_vs_predicted,
        "qq_plot": qq_plot,
        "performance_chart": performance_chart,
        "predictions_csv": str(prediction_csv),
    }

    insights = generate_insights(results_frame, best_run, analysis)

    # Train the best model using the imputed data from the best run
    if best_x_train_imp is None or best_y_train_imp is None or best_x_test_imp is None:
        raise RuntimeError("Unable to identify best imputed data for model training.")
    
    best_model_pipeline = train_model(
        best_x_train_imp,
        best_y_train_imp,
        model_name=best_run["model_name"],
        params=best_run.get("params", {}),
        random_state=random_state,
    )
    feature_importance = extract_feature_importance(
        best_model_pipeline,
        best_x_test_imp,
        best_y_test_imp,
        best_run["model_name"],
        random_state=random_state,
    )
    try:
        recommendation = rank_imputation_methods(
            x_train=x_train_full,
            x_test=x_test,
            y_train=y_train_full,
            y_test=y_test,
            methods=imputation_methods,
            model_name=best_run["model_name"],
            random_state=random_state,
        )
        imputation_ranking = recommendation.ranking
    except Exception:
        imputation_ranking = []

    return ExperimentBundle(
        analysis=analysis,
        results_table=to_json_safe(results_frame),
        best_run=to_json_safe(best_run),
        predictions=prediction_rows,
        artifacts=artifacts,
        insights=insights,
        feature_importance=feature_importance,
        imputation_ranking=imputation_ranking,
    )


def run_missing_analysis_only(
    dataframe: pd.DataFrame | None = None,
    *,
    target_column: str = DEFAULT_TARGET_COLUMN,
    missing_rate: float = DEFAULT_MISSING_RATE,
    random_state: int = DEFAULT_RANDOM_STATE,
    sample_size: int = 600,
    feature_count: int = 8,
    structured_missingness: bool = False,
    output_dir: str | Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Generate a missing-data report without training models."""

    ensure_project_directories()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    frame = _prepare_dataframe(
        dataframe=dataframe,
        target_column=target_column,
        missing_rate=missing_rate,
        random_state=random_state,
        sample_size=sample_size,
        feature_count=feature_count,
        structured_missingness=structured_missingness,
    )
    detected_target = infer_target_column(frame, preferred_target=target_column)
    analysis = analyze_missing_data(frame, target_column=detected_target)
    artifact_paths = create_missingness_plots(frame, output_path, target_column=detected_target)
    return {
        "analysis": analysis,
        "artifacts": artifact_paths,
        "shape": [int(frame.shape[0]), int(frame.shape[1])],
    }


def train_single_model(
    dataframe: pd.DataFrame | None = None,
    *,
    target_column: str = DEFAULT_TARGET_COLUMN,
    missing_rate: float = DEFAULT_MISSING_RATE,
    random_state: int = DEFAULT_RANDOM_STATE,
    sample_size: int = 600,
    feature_count: int = 8,
    structured_missingness: bool = False,
    imputation_method: str = "mean",
    model_name: str = "ridge",
    optimize: bool = True,
    n_trials: int = DEFAULT_N_TRIALS,
    test_size: float = DEFAULT_TEST_SIZE,
    cv_splits: int = DEFAULT_CV_SPLITS,
    output_dir: str | Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Run one model/imputation combination and return a structured result."""

    bundle = run_experiment(
        dataframe=dataframe,
        target_column=target_column,
        missing_rate=missing_rate,
        random_state=random_state,
        sample_size=sample_size,
        feature_count=feature_count,
        structured_missingness=structured_missingness,
        imputation_methods=(imputation_method,),
        model_names=(model_name,),
        optimize=optimize,
        n_trials=n_trials,
        test_size=test_size,
        cv_splits=cv_splits,
        output_dir=output_dir,
    )
    return {
        "analysis": bundle.analysis,
        "best_run": bundle.best_run,
        "results_table": bundle.results_table,
        "predictions": bundle.predictions,
        "artifacts": bundle.artifacts,
        "insights": bundle.insights,
        "feature_importance": bundle.feature_importance,
        "imputation_ranking": bundle.imputation_ranking,
    }
