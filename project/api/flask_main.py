"""Flask backend for missing-data analysis and Bayesian regression benchmarking."""
from __future__ import annotations

import html
import math
import os
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_file
from werkzeug.utils import safe_join, secure_filename

from api.auth_routes import auth_bp, login_required
from src.config import FRONTEND_DIR, PROJECT_ROOT, RESULTS_DIR, ensure_project_directories
from src.data_preprocessing import introduce_missing_values
from src.data_summary import generate_dataset_summary
from src.mongo_store import MongoStore


APP_TITLE = "Missing Data Analysis using Bayesian Search and Linear Regression"
SUPPORTED_MODELS = ("linear_regression", "ridge", "lasso", "random_forest")

load_dotenv(PROJECT_ROOT / ".env")

app = Flask(__name__, template_folder=str(PROJECT_ROOT / "templates"))
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "change-this-secret-in-production")
ensure_project_directories()
app.register_blueprint(auth_bp)


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response

_mongo_store = MongoStore(uri="")
_dataset_cache: dict[str, pd.DataFrame] = {}
_latest_dataset_id: str | None = None
_latest_result: dict[str, Any] | None = None


def to_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [to_json_safe(item) for item in value]
    if isinstance(value, pd.DataFrame):
        return to_json_safe(value.to_dict(orient="records"))
    if isinstance(value, pd.Series):
        return to_json_safe(value.tolist())
    if value is pd.NA:
        return None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        try:
            return to_json_safe(value.item())
        except Exception:
            return str(value)
    return value


def _load_pipeline_functions():
    from src.pipeline import run_experiment, run_missing_analysis_only

    return run_experiment, run_missing_analysis_only


def _ml_stack_available() -> tuple[bool, str | None]:
    try:
        _load_pipeline_functions()
        return True, None
    except Exception as exc:
        return False, str(exc)


def _saved_results_fallback() -> dict[str, Any] | None:
    results_json = RESULTS_DIR / "latest_results.json"
    if not results_json.exists():
        return None

    try:
        rows = pd.read_json(results_json)
    except Exception:
        return None

    table = to_json_safe(rows.to_dict(orient="records"))
    if not table:
        return None

    best_row = min(
        table,
        key=lambda row: (
            float(row.get("val_mse")) if row.get("val_mse") is not None else float(row.get("mse", float("inf")))
        ),
    )

    predictions_csv = RESULTS_DIR / "predictions_output.csv"
    predictions: list[dict[str, Any]] = []
    if predictions_csv.exists():
        try:
            predictions = to_json_safe(pd.read_csv(predictions_csv).to_dict(orient="records"))
        except Exception:
            predictions = []

    artifacts = {
        "results_csv": _artifact_url(str(RESULTS_DIR / "latest_results.csv")),
        "results_json": _artifact_url(str(results_json)),
        "missingness_heatmap": _artifact_url(str(RESULTS_DIR / "missingness_heatmap.png")),
        "missingness_bar": _artifact_url(str(RESULTS_DIR / "missingness_bar.png")),
        "actual_vs_predicted": _artifact_url(str(RESULTS_DIR / "actual_vs_predicted.png")),
        "residual_distribution": _artifact_url(str(RESULTS_DIR / "residual_distribution.png")),
        "residuals_vs_predicted": _artifact_url(str(RESULTS_DIR / "residuals_vs_predicted.png")),
        "qq_plot": _artifact_url(str(RESULTS_DIR / "qq_plot.png")),
        "performance_chart": _artifact_url(str(RESULTS_DIR / "performance_comparison.png")),
        "predictions_csv": _artifact_url(str(predictions_csv)),
    }

    payload = {
        "analysis": {},
        "results_table": table,
        "best_run": best_row,
        "predictions": predictions,
        "artifacts": artifacts,
        "insights": {},
        "feature_importance": {},
        "imputation_ranking": [],
    }
    payload["metrics"] = _extract_metrics(payload)
    payload["auto_explanations"] = _build_auto_explanations(payload)
    return payload


def _bool_form(name: str, default: bool = False) -> bool:
    value = request.form.get(name)
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _float_form(name: str, default: float) -> float:
    value = request.form.get(name)
    if value is None or value == "":
        return default
    return float(value)


def _int_form(name: str, default: int) -> int:
    value = request.form.get(name)
    if value is None or value == "":
        return default
    return int(value)


def _int_arg(name: str, default: int) -> int:
    value = request.args.get(name)
    if value is None or value == "":
        return default
    return int(value)


def _selected_model_name() -> str | None:
    value = request.form.get("model_name")
    if not value:
        return None

    normalized = value.lower().strip()
    if normalized in SUPPORTED_MODELS:
        return normalized

    return None


def _selected_imputation_method() -> tuple[str, ...] | None:
    value = request.form.get("imputation_method")
    if not value:
        return None

    normalized = value.strip().lower()
    allowed = {"drop_rows", "mean", "median", "iterative"}
    if normalized in allowed:
        return (normalized,)

    return None


ALLOWED_EXTENSIONS = {"csv"}


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _read_uploaded_csv() -> tuple[pd.DataFrame, str]:
    """Parse and validate uploaded CSV. Returns (dataframe, filename)."""
    # 1. VALIDATE FILE UPLOAD
    upload = request.files.get("file")
    if upload is None:
        raise ValueError("File upload missing: request.files['file'] not found")
    
    filename = secure_filename(upload.filename or "")
    if not filename or not _allowed_file(filename):
        raise ValueError(f"Invalid filename: {upload.filename}. Only .csv allowed.")
    
    print(f"UPLOAD RECEIVED: {filename}")
    
    # 2. READ FILE CONTENT
    content = upload.read()
    if not content:
        raise ValueError("Uploaded file is empty")
    
    # 3. PARSE CSV
    try:
        df = pd.read_csv(BytesIO(content))
        print(f"CSV PARSED: {len(df)} rows, {len(df.columns)} columns")
    except Exception as exc:
        raise ValueError(f"CSV parsing failed: {exc}") from exc
    
    # 4. CLEAN COLUMN NAMES
    df.columns = df.columns.str.strip()
    
    # 5. VALIDATE TARGET COLUMN
    if 'target' not in df.columns:
        raise ValueError(f"Target column 'target' not found. Columns: {list(df.columns)}")
    
    # 6. CONVERT TARGET TO NUMERIC (required for ML)
    target_before = len(df)
    df['target'] = pd.to_numeric(df['target'], errors='coerce')
    df = df.dropna(subset=['target'])
    target_after = len(df)
    print(f"TARGET CLEANED: {target_before} → {target_after} rows (dropped {target_before - target_after})")
    
    # 7. CHECK DATA NOT EMPTY
    if df.empty:
        raise ValueError(f"Dataset is empty after target column validation")
    
    # 8. FILL MISSING NUMERIC VALUES
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        missing_before = df[numeric_cols].isna().sum().sum()
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        missing_after = df[numeric_cols].isna().sum().sum()
        print(f"MISSING VALUES FILLED: {missing_before} → {missing_after}")
    
    print(f"FINAL DATAFRAME: {len(df)} rows, {len(df.columns)} columns")
    return df, filename

def _resolve_dataframe() -> tuple[pd.DataFrame | None, str | None]:
    """Resolve dataframe from cache or MongoDB. Used by /train, /optimize, /analyze."""
    global _latest_dataset_id

    # Get dataset_id from request or use latest
    dataset_id = request.form.get("dataset_id") or request.args.get("dataset_id") or _latest_dataset_id
    
    if not dataset_id:
        print("RESOLVE: No dataset_id available")
        return None, None
    
    # Check in-memory cache first
    if dataset_id in _dataset_cache:
        print(f"RESOLVE: Found in cache: {dataset_id}")
        return _dataset_cache[dataset_id].copy(), dataset_id
    
    print(f"RESOLVE: dataset_id={dataset_id}, not in cache")
    return None, None


def _artifact_url(path: str) -> str:
    return f"/artifacts/{Path(path).name}"


def _no_cache(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


def _normalize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = to_json_safe(payload)
    artifacts = normalized.get("artifacts", {})
    if isinstance(artifacts, dict):
        normalized["artifacts"] = {key: _artifact_url(value) for key, value in artifacts.items()}
    return normalized


def _build_auto_explanations(payload: dict[str, Any]) -> list[str]:
    explanations: list[str] = []

    analysis = payload.get("analysis", {})
    if analysis:
        explanations.append(
            f"Dataset contains {analysis.get('row_count', '-') } rows and {analysis.get('column_count', '-') } columns "
            f"with overall missingness of {analysis.get('missing_rate', '-') }%."
        )

    best_run = payload.get("best_run", {})
    if best_run:
        best_mse = best_run.get("mse")
        if isinstance(best_mse, (int, float)):
            mse_text = f"{best_mse:.4f}"
        else:
            mse_text = "N/A"
        explanations.append(
            f"Best configuration uses {best_run.get('imputation_method', '-')} imputation with "
            f"{best_run.get('model_name', '-')} (MSE {mse_text})."
        )

        rows = payload.get("results_table", [])
        baseline = next(
            (
                row
                for row in rows
                if row.get("imputation_method") == best_run.get("imputation_method")
                and row.get("model_name") == best_run.get("model_name")
                and not row.get("optimized", False)
            ),
            None,
        )
        if baseline and best_run.get("optimized") and baseline.get("mse"):
            base_mse = float(baseline["mse"])
            tuned_mse = float(best_run.get("mse", base_mse))
            if base_mse > 0:
                gain = ((base_mse - tuned_mse) / base_mse) * 100
                if gain < 1:
                    wording = "minimal difference observed"
                elif gain < 5:
                    wording = "slight improvement"
                elif gain < 15:
                    wording = "moderate performance gain"
                else:
                    wording = "strong performance gain"
                explanations.append(
                    f"Bayesian optimization showed {wording} versus baseline (MSE change: {gain:.2f}%)."
                )

    return explanations


def _extract_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    best_run = payload.get("best_run", {})
    metrics = {
        "mse": best_run.get("mse"),
        "rmse": best_run.get("rmse"),
        "r2": best_run.get("r2"),
        "mae": best_run.get("mae"),
        "model_name": best_run.get("model_name"),
        "imputation_method": best_run.get("imputation_method"),
        "optimized": best_run.get("optimized", False),
    }
    return to_json_safe(metrics)


def _run_bundle(optimize: bool, n_trials: int) -> dict[str, Any]:
    global _latest_result
    run_experiment, _ = _load_pipeline_functions()

    dataframe, dataset_id = _resolve_dataframe()
    target_column = request.form.get("target_column", "target")
    selected_model = _selected_model_name()
    selected_imputation = _selected_imputation_method()
    missing_rate = _float_form("missing_rate", 0.15)
    random_state = _int_form("random_state", 42)
    sample_size = _int_form("sample_size", 600)
    feature_count = _int_form("feature_count", 8)
    structured_missingness = _bool_form("structured_missingness", True)
    introduce_missing = _bool_form("introduce_missing", False)

    if dataframe is not None and introduce_missing:
        dataframe = introduce_missing_values(
            dataframe,
            missing_rate=missing_rate,
            random_state=random_state,
            structured=structured_missingness,
            target_column=target_column,
        )

    bundle = run_experiment(
        dataframe=dataframe,
        target_column=target_column,
        missing_rate=missing_rate,
        random_state=random_state,
        sample_size=sample_size,
        feature_count=feature_count,
        structured_missingness=structured_missingness,
        imputation_methods=selected_imputation or ("drop_rows", "mean", "median", "iterative"),
        model_names=(selected_model,) if selected_model else ("linear_regression", "ridge", "lasso"),
        optimize=optimize,
        n_trials=n_trials,
    )

    payload = _normalize_payload(bundle.__dict__)
    payload["dataset_id"] = dataset_id
    payload["metrics"] = _extract_metrics(payload)
    payload["auto_explanations"] = _build_auto_explanations(payload)

    if dataset_id and dataset_id in _dataset_cache:
        summary = generate_dataset_summary(_dataset_cache[dataset_id])
        payload["dataset_summary"] = summary
        _mongo_store.save_dataset_metadata({"dataset_id": dataset_id, **summary})

    _mongo_store.save_experiment_result(payload)
    _latest_result = payload
    return payload


@app.get("/")
def root() -> Any:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        return jsonify({"detail": "Frontend has not been generated yet."}), 404
    response = send_file(index_file)
    return _no_cache(response)


@app.get("/frontend/<path:filename>")
def frontend_static(filename: str) -> Any:
    safe_name = secure_filename(filename)
    if not safe_name:
        return jsonify({"detail": html.escape("Invalid filename.")}), 400
    safe_path = safe_join(str(FRONTEND_DIR), safe_name)
    if safe_path is None or not Path(safe_path).exists():
        return jsonify({"detail": "File not found."}), 404
    response = send_file(safe_path)
    return _no_cache(response)


@app.get("/artifacts/<path:filename>")
def artifact_static(filename: str) -> Any:
    safe_name = secure_filename(filename)
    if not safe_name:
        return jsonify({"detail": "Invalid filename."}), 400
    safe_path = safe_join(str(RESULTS_DIR), safe_name)
    if safe_path is None or not Path(safe_path).exists():
        return jsonify({"detail": "Artifact not found."}), 404
    return send_file(safe_path)


@app.get("/health")
def health() -> Any:
    return jsonify({"status": "ok", "service": APP_TITLE, "mongo_enabled": _mongo_store.enabled})


@app.post("/upload")
@login_required
def upload() -> Any:
    global _latest_dataset_id
    try:
        # 1. PARSE AND VALIDATE CSV
        df, filename = _read_uploaded_csv()
        
        # 2. GENERATE UNIQUE DATASET ID
        dataset_id = str(uuid.uuid4())
        print(f"DATASET ID GENERATED: {dataset_id}")
        
        # 3. GENERATE DATASET SUMMARY
        summary = generate_dataset_summary(df)
        print(f"DATASET SUMMARY: {summary.get('rows')} rows, {summary.get('columns')} columns")
        
        # 4. BUILD MONGODB PAYLOAD
        payload = {
            "dataset_id": dataset_id,
            "filename": filename,
            "rows": summary.get('rows'),
            "columns": summary.get('columns'),
            "column_names": list(df.columns),
            "target": "target",
            "target_dtype": str(df['target'].dtype),
            "missing_total": summary.get('missing_total'),
            "missing_percent": summary.get('missing_percent'),
            "most_missing_column": summary.get('most_missing_column'),
        }
        
        # 5. SAVE TO MONGODB (NEW RECORD, ALWAYS)
        print(f"MONGO INSERT: collection=dataset_metadata, payload keys={list(payload.keys())}")
        inserted_id = _mongo_store.save_dataset_metadata(payload)
        
        if not inserted_id:
            raise ValueError("MongoDB save failed: no inserted_id returned")
        
        # 6. UPDATE GLOBAL DATASET ID
        _latest_dataset_id = inserted_id
        print(f"SAVED DATASET ID: {inserted_id}")
        
        # 7. CACHE DATAFRAME IN MEMORY
        _dataset_cache[inserted_id] = df
        print(f"DATASET CACHED: {inserted_id}")
        
        # 8. RETURN SUCCESS
        response = {
            "success": True,
            "dataset_id": inserted_id,
            "filename": filename,
            "rows": summary.get('rows'),
            "columns": summary.get('columns'),
        }
        print(f"UPLOAD SUCCESS: {response}")
        return jsonify(response), 200
        
    except ValueError as exc:
        error_msg = str(exc)
        print(f"UPLOAD ERROR: {error_msg}")
        return jsonify({"success": False, "error": error_msg}), 400
    except Exception as exc:
        error_msg = f"Unexpected error: {exc}"
        print(f"UPLOAD FATAL: {error_msg}")
        return jsonify({"success": False, "error": error_msg}), 500


@app.post("/data-summary")
@login_required
def data_summary() -> Any:
    try:
        dataframe, dataset_id = _resolve_dataframe()
        if dataframe is None:
            raise ValueError("Dataset is not available. Upload a CSV first or include file in the request.")
        summary = generate_dataset_summary(dataframe)
        return jsonify({"dataset_id": dataset_id, **summary})
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 400


@app.post("/analyze")
@login_required
def analyze() -> Any:
    try:
        _, run_missing_analysis_only = _load_pipeline_functions()
        dataframe, dataset_id = _resolve_dataframe()
        target_column = request.form.get("target_column", "target")
        missing_rate = _float_form("missing_rate", 0.15)
        random_state = _int_form("random_state", 42)
        sample_size = _int_form("sample_size", 600)
        feature_count = _int_form("feature_count", 8)
        structured_missingness = _bool_form("structured_missingness", True)
        introduce_missing = _bool_form("introduce_missing", False)

        if dataframe is not None and introduce_missing:
            dataframe = introduce_missing_values(
                dataframe,
                missing_rate=missing_rate,
                random_state=random_state,
                structured=structured_missingness,
                target_column=target_column,
            )

        payload = run_missing_analysis_only(
            dataframe=dataframe,
            target_column=target_column,
            missing_rate=missing_rate,
            random_state=random_state,
            sample_size=sample_size,
            feature_count=feature_count,
            structured_missingness=structured_missingness,
        )
        payload = _normalize_payload(payload)
        payload["dataset_id"] = dataset_id
        payload["auto_explanations"] = _build_auto_explanations(payload)
        return jsonify(payload)
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 400
    except Exception as exc:
        available, reason = _ml_stack_available()
        if not available:
            return jsonify({"detail": f"Analysis features are unavailable in the current Python runtime: {reason}"}), 503
        return jsonify({"detail": str(exc)}), 500


@app.post("/train")
@login_required
def train() -> Any:
    try:
        payload = _run_bundle(optimize=False, n_trials=1)
        return jsonify(payload)
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 400
    except Exception as exc:
        available, reason = _ml_stack_available()
        if not available:
            fallback = _saved_results_fallback()
            if fallback is not None:
                fallback["detail"] = f"Live training is unavailable in the current Python runtime: {reason}"
                return jsonify(fallback)
            return jsonify({"detail": f"Live training is unavailable in the current Python runtime: {reason}"}), 503
        return jsonify({"detail": str(exc)}), 500


@app.post("/optimize")
@login_required
def optimize() -> Any:
    try:
        n_trials = _int_form("n_trials", 30)
        payload = _run_bundle(optimize=True, n_trials=n_trials)
        return jsonify(payload)
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 400
    except Exception as exc:
        available, reason = _ml_stack_available()
        if not available:
            fallback = _saved_results_fallback()
            if fallback is not None:
                fallback["detail"] = f"Optimization is unavailable in the current Python runtime: {reason}"
                return jsonify(fallback)
            return jsonify({"detail": f"Optimization is unavailable in the current Python runtime: {reason}"}), 503
        return jsonify({"detail": str(exc)}), 500


@app.get("/results")
def results() -> Any:
    if _latest_result is not None:
        return jsonify(_latest_result)

    doc = _mongo_store.latest_experiment_result()
    if doc is not None:
        return jsonify(doc)

    fallback = _saved_results_fallback()
    if fallback is not None:
        return jsonify(fallback)

    available, reason = _ml_stack_available()
    if not available:
        return jsonify({"detail": f"No saved results are available and the ML runtime is unavailable: {reason}"}), 503

    try:
        run_experiment, _ = _load_pipeline_functions()
        bundle = run_experiment(structured_missingness=True, n_trials=8)
        payload = _normalize_payload(bundle.__dict__)
        payload["metrics"] = _extract_metrics(payload)
        payload["auto_explanations"] = _build_auto_explanations(payload)
        return jsonify(payload)
    except Exception as exc:
        return jsonify({"detail": str(exc)}), 500


@app.get("/leaderboard")
def leaderboard() -> Any:
    try:
        limit = _int_arg("limit", 10)
        rows = _mongo_store.experiment_leaderboard(limit=limit)

        if rows:
            return jsonify({"source": "mongodb", "count": len(rows), "rows": rows})

        if _latest_result is not None:
            return jsonify({"source": "memory", "count": 1, "rows": [_latest_result]})

        return jsonify({"source": "none", "count": 0, "rows": []})
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 400


@app.get("/performance-trend")
def performance_trend() -> Any:
    try:
        limit = _int_arg("limit", 50)
        points = _mongo_store.performance_trend(limit=limit)

        if points:
            return jsonify({"source": "mongodb", "count": len(points), "points": points})

        if _latest_result is not None:
            metric = _extract_metrics(_latest_result)
            return jsonify(
                {
                    "source": "memory",
                    "count": 1,
                    "points": [
                        {
                            "dataset_id": _latest_result.get("dataset_id"),
                            **metric,
                        }
                    ],
                }
            )

        return jsonify({"source": "none", "count": 0, "points": []})
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 400


@app.get("/dataset-history")
def dataset_history() -> Any:
    try:
        limit = _int_arg("limit", 20)
        rows = _mongo_store.dataset_history(limit=limit)

        if rows:
            return jsonify({"source": "mongodb", "count": len(rows), "rows": rows})

        if _latest_dataset_id and _latest_dataset_id in _dataset_cache:
            summary = generate_dataset_summary(_dataset_cache[_latest_dataset_id])
            return jsonify(
                {
                    "source": "memory",
                    "count": 1,
                    "rows": [{"dataset_id": _latest_dataset_id, **summary}],
                }
            )

        return jsonify({"source": "none", "count": 0, "rows": []})
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 400
