"""MongoDB persistence helpers for dataset and experiment records."""
from __future__ import annotations

import math
import os
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from pymongo import ASCENDING
from pymongo import DESCENDING

from pymongo import MongoClient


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


class MongoStore:
    """Small repository wrapper with graceful fallback when MongoDB is unavailable."""

    def __init__(self, uri: str | None = None, db_name: str = "missing_data_analysis") -> None:
        self.uri = uri or os.getenv("MONGODB_URI")
        self.db_name = db_name
        self._client: MongoClient | None = None
        self._db = None

        if not self.uri:
            return

        self._ensure_connection()

    def _ensure_connection(self) -> None:
        """Establish a MongoDB connection when possible, with graceful fallback."""

        if self._db is not None or not self.uri:
            return

        try:
            self._client = MongoClient(self.uri, serverSelectionTimeoutMS=2000)
            self._client.admin.command("ping")
            self._db = self._client[self.db_name]
        except Exception:
            self._client = None
            self._db = None

    @property
    def enabled(self) -> bool:
        self._ensure_connection()
        return self._db is not None

    def save_dataset_metadata(self, payload: dict[str, Any]) -> str | None:
        if not self.enabled:
            return None

        doc = to_json_safe(dict(payload))
        doc["created_at"] = datetime.now(timezone.utc)
        result = self._db.dataset_metadata.insert_one(doc)
        inserted_id = str(result.inserted_id)
        return inserted_id

    def save_experiment_result(self, payload: dict[str, Any]) -> None:
        if not self.enabled:
            return

        doc = to_json_safe(dict(payload))
        doc["created_at"] = datetime.now(timezone.utc)
        self._db.experiment_results.insert_one(doc)

    def latest_experiment_result(self) -> dict[str, Any] | None:
        if not self.enabled:
            return None

        doc = self._db.experiment_results.find_one(sort=[("created_at", -1)])
        if not doc:
            return None

        doc.pop("_id", None)
        doc.pop("created_at", None)
        return to_json_safe(doc)

    def experiment_leaderboard(self, limit: int = 10) -> list[dict[str, Any]]:
        if not self.enabled:
            return []

        cursor = self._db.experiment_results.find({}, {"_id": 0}).sort(
            [("metrics.mse", ASCENDING), ("created_at", DESCENDING)]
        ).limit(max(limit, 1))
        return [to_json_safe(doc) for doc in cursor]

    def performance_trend(self, limit: int = 50) -> list[dict[str, Any]]:
        if not self.enabled:
            return []

        cursor = self._db.experiment_results.find(
            {},
            {
                "_id": 0,
                "created_at": 1,
                "dataset_id": 1,
                "metrics": 1,
                "best_run": 1,
            },
        ).sort("created_at", ASCENDING).limit(max(limit, 1))

        trend: list[dict[str, Any]] = []
        for doc in cursor:
            metrics = doc.get("metrics", {}) if isinstance(doc.get("metrics"), dict) else {}
            best_run = doc.get("best_run", {}) if isinstance(doc.get("best_run"), dict) else {}
            trend.append(
                to_json_safe(
                    {
                        "created_at": doc.get("created_at"),
                        "dataset_id": doc.get("dataset_id"),
                        "mse": metrics.get("mse", best_run.get("mse")),
                        "rmse": metrics.get("rmse", best_run.get("rmse")),
                        "r2": metrics.get("r2", best_run.get("r2")),
                        "mae": metrics.get("mae", best_run.get("mae")),
                        "model_name": metrics.get("model_name", best_run.get("model_name")),
                        "imputation_method": metrics.get("imputation_method", best_run.get("imputation_method")),
                        "optimized": metrics.get("optimized", best_run.get("optimized", False)),
                    }
                )
            )

        return trend

    def dataset_history(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.enabled:
            return []

        cursor = self._db.dataset_metadata.find({}, {"_id": 0}).sort("created_at", DESCENDING).limit(max(limit, 1))
        return [to_json_safe(doc) for doc in cursor]

    def get_dataset_by_id(self, dataset_id: str) -> dict[str, Any] | None:
        """Fetch a specific dataset record from MongoDB by ID."""
        if not self.enabled:
            return None

        try:
            from bson import ObjectId
            doc = self._db.dataset_metadata.find_one({"_id": ObjectId(dataset_id)})
            if not doc:
                return None
            doc.pop("_id", None)
            return to_json_safe(doc)
        except Exception:
            return None

    def get_latest_dataset(self) -> dict[str, Any] | None:
        """Fetch the most recently created dataset from MongoDB."""
        if not self.enabled:
            return None

        doc = self._db.dataset_metadata.find_one(sort=[("created_at", -1)])
        if not doc:
            return None
        doc.pop("_id", None)
        return to_json_safe(doc)
