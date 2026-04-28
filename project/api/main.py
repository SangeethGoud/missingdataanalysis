"""FastAPI application for missing-data analysis and regression benchmarking."""
from __future__ import annotations

from io import BytesIO
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.config import FRONTEND_DIR, RESULTS_DIR, ensure_project_directories
from src.data_preprocessing import introduce_missing_values
from src.data_summary import generate_dataset_summary
from src.evaluation import to_json_safe
from src.pipeline import run_experiment, run_missing_analysis_only, train_single_model

APP_TITLE = "Missing Data Analysis using Bayesian Search and Linear Regression"

app = FastAPI(title=APP_TITLE, version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ensure_project_directories()
app.mount("/frontend", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend")
app.mount("/artifacts", StaticFiles(directory=str(RESULTS_DIR)), name="artifacts")

_DEFAULT_BUNDLE: dict[str, Any] | None = None


def _read_upload_file(upload_file: UploadFile) -> pd.DataFrame:
    content = upload_file.file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        return pd.read_csv(BytesIO(content))
    except Exception as exc:  # pragma: no cover - user facing validation path
        raise HTTPException(status_code=400, detail=f"Unable to parse CSV file: {exc}") from exc


@app.post("/data-summary")
async def data_summary(file: UploadFile = File(...)) -> dict[str, Any]:
    dataframe = _read_upload_file(file)
    return {"dataset_id": str(uuid.uuid4()), **generate_dataset_summary(dataframe)}


@app.post("/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    dataframe = _read_upload_file(file)
    return {"dataset_id": str(uuid.uuid4()), **generate_dataset_summary(dataframe)}


def _artifact_url(path: str) -> str:
    return f"/artifacts/{Path(path).name}"


def _normalize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = to_json_safe(payload)
    artifacts = normalized.get("artifacts", {})
    if isinstance(artifacts, dict):
        normalized["artifacts"] = {key: _artifact_url(value) for key, value in artifacts.items()}
    return normalized


def _load_default_bundle() -> dict[str, Any]:
    global _DEFAULT_BUNDLE
    if _DEFAULT_BUNDLE is None:
        bundle = run_experiment(structured_missingness=True, n_trials=8)
        _DEFAULT_BUNDLE = _normalize_payload(bundle.__dict__)
    return _DEFAULT_BUNDLE


@app.get("/", response_class=FileResponse)
def root() -> FileResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend has not been generated yet.")
    return FileResponse(index_file)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": APP_TITLE}


@app.get("/results")
def results() -> dict[str, Any]:
    return _load_default_bundle()


@app.post("/analyze-missing")
async def analyze_missing(
    file: UploadFile | None = File(default=None),
    target_column: str = Form(default="target"),
    missing_rate: float = Form(default=0.15),
    random_state: int = Form(default=42),
    sample_size: int = Form(default=600),
    feature_count: int = Form(default=8),
    structured_missingness: bool = Form(default=True),
    introduce_missing: bool = Form(default=False),
) -> dict[str, Any]:
    dataframe = _read_upload_file(file) if file is not None else None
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
    payload["artifacts"] = {key: _artifact_url(value) for key, value in payload["artifacts"].items()}
    return payload


@app.post("/analyze")
async def analyze_alias(
    file: UploadFile | None = File(default=None),
    target_column: str = Form(default="target"),
    missing_rate: float = Form(default=0.15),
    random_state: int = Form(default=42),
    sample_size: int = Form(default=600),
    feature_count: int = Form(default=8),
    structured_missingness: bool = Form(default=True),
    introduce_missing: bool = Form(default=False),
) -> dict[str, Any]:
    return await analyze_missing(
        file=file,
        target_column=target_column,
        missing_rate=missing_rate,
        random_state=random_state,
        sample_size=sample_size,
        feature_count=feature_count,
        structured_missingness=structured_missingness,
        introduce_missing=introduce_missing,
    )


@app.post("/train-model")
async def train_model_endpoint(
    file: UploadFile | None = File(default=None),
    target_column: str = Form(default="target"),
    missing_rate: float = Form(default=0.15),
    random_state: int = Form(default=42),
    sample_size: int = Form(default=600),
    feature_count: int = Form(default=8),
    structured_missingness: bool = Form(default=True),
    imputation_method: str = Form(default="mean"),
    model_name: str = Form(default="ridge"),
    optimize: bool = Form(default=True),
    n_trials: int = Form(default=25),
) -> dict[str, Any]:
    dataframe = _read_upload_file(file) if file is not None else None
    payload = train_single_model(
        dataframe=dataframe,
        target_column=target_column,
        missing_rate=missing_rate,
        random_state=random_state,
        sample_size=sample_size,
        feature_count=feature_count,
        structured_missingness=structured_missingness,
        imputation_method=imputation_method,
        model_name=model_name,
        optimize=optimize,
        n_trials=n_trials,
    )
    payload["artifacts"] = {key: _artifact_url(value) for key, value in payload["artifacts"].items()}
    return payload


@app.post("/train")
async def train_alias(
    file: UploadFile | None = File(default=None),
    target_column: str = Form(default="target"),
    missing_rate: float = Form(default=0.15),
    random_state: int = Form(default=42),
    sample_size: int = Form(default=600),
    feature_count: int = Form(default=8),
    structured_missingness: bool = Form(default=True),
    imputation_method: str = Form(default="mean"),
    model_name: str = Form(default="ridge"),
    optimize: bool = Form(default=True),
    n_trials: int = Form(default=25),
) -> dict[str, Any]:
    return await train_model_endpoint(
        file=file,
        target_column=target_column,
        missing_rate=missing_rate,
        random_state=random_state,
        sample_size=sample_size,
        feature_count=feature_count,
        structured_missingness=structured_missingness,
        imputation_method=imputation_method,
        model_name=model_name,
        optimize=optimize,
        n_trials=n_trials,
    )


@app.post("/optimize")
async def optimize_endpoint(
    file: UploadFile | None = File(default=None),
    target_column: str = Form(default="target"),
    missing_rate: float = Form(default=0.15),
    random_state: int = Form(default=42),
    sample_size: int = Form(default=600),
    feature_count: int = Form(default=8),
    structured_missingness: bool = Form(default=True),
    imputation_method: str = Form(default="iterative"),
    model_name: str = Form(default="ridge"),
    n_trials: int = Form(default=35),
) -> dict[str, Any]:
    dataframe = _read_upload_file(file) if file is not None else None
    payload = train_single_model(
        dataframe=dataframe,
        target_column=target_column,
        missing_rate=missing_rate,
        random_state=random_state,
        sample_size=sample_size,
        feature_count=feature_count,
        structured_missingness=structured_missingness,
        imputation_method=imputation_method,
        model_name=model_name,
        optimize=True,
        n_trials=n_trials,
    )
    payload["artifacts"] = {key: _artifact_url(value) for key, value in payload["artifacts"].items()}
    return payload


@app.exception_handler(ValueError)
async def value_error_handler(_, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})
