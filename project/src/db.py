"""MongoDB helpers for authentication and user management."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pymongo import ASCENDING
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database

from .config import PROJECT_ROOT


DEFAULT_DB_NAME = "missing_data_analysis"


class MongoConfigError(RuntimeError):
    """Raised when required MongoDB configuration is missing or invalid."""


@lru_cache(maxsize=1)
def get_mongo_database() -> Database:
    """Return an initialized MongoDB database for app-level features."""

    uri = os.getenv("MONGODB_URI")
    if not uri:
        raise MongoConfigError("MONGODB_URI is not configured.")

    client = MongoClient(uri, serverSelectionTimeoutMS=3000)
    client.admin.command("ping")
    return client[DEFAULT_DB_NAME]


def get_users_collection() -> Collection:
    """Return users collection and ensure unique index for email."""

    db = get_mongo_database()
    collection = db["users"]
    collection.create_index([("email", ASCENDING)], unique=True)
    return collection


def configure_mongo_uri(uri: str, persist: bool = True) -> None:
    """Set Mongo URI for current process and optionally persist it to .env."""

    clean_uri = str(uri or "").strip()
    if not clean_uri:
        raise MongoConfigError("MongoDB URI cannot be empty.")

    os.environ["MONGODB_URI"] = clean_uri
    get_mongo_database.cache_clear()

    if not persist:
        return

    env_path = Path(PROJECT_ROOT) / ".env"
    existing_lines: list[str] = []
    if env_path.exists():
        existing_lines = env_path.read_text(encoding="utf-8").splitlines()

    key = "MONGODB_URI="
    replaced = False
    new_lines: list[str] = []
    for line in existing_lines:
        if line.startswith(key):
            new_lines.append(f"{key}{clean_uri}")
            replaced = True
        else:
            new_lines.append(line)

    if not replaced:
        if new_lines and new_lines[-1].strip() != "":
            new_lines.append("")
        new_lines.append(f"{key}{clean_uri}")

    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
