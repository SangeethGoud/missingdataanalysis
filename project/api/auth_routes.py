"""Authentication routes and session utilities."""
from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from functools import wraps
from typing import Any

import bcrypt
from flask import Blueprint, jsonify, redirect, render_template, request, session, url_for
from pymongo.errors import DuplicateKeyError

from src.db import MongoConfigError, configure_mongo_uri, get_users_collection


auth_bp = Blueprint("auth", __name__)


def _wants_json_response() -> bool:
    if request.is_json:
        return True
    accept = request.headers.get("Accept", "")
    return "application/json" in accept.lower()


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def _clean_email(value: Any) -> str:
    return _clean_text(value).lower()


class ParsedPayload:
    __slots__ = ("name", "email", "password", "confirm_password")

    def __init__(self, name: str, email: str, password: str, confirm_password: str) -> None:
        self.name = name
        self.email = email
        self.password = password
        self.confirm_password = confirm_password


def _parse_payload() -> ParsedPayload:
    payload = request.get_json(silent=True) if request.is_json else request.form
    if payload is None:
        payload = {}
    return ParsedPayload(
        name=_clean_text(payload.get("name", "")),
        email=_clean_email(payload.get("email", "")),
        password=str(payload.get("password", "") or ""),
        confirm_password=str(payload.get("confirm_password", "") or ""),
    )


def _valid_email(email: str) -> bool:
    return re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email) is not None


def _json_error(message: str, code: int = 400):
    return jsonify({"success": False, "detail": message}), code


def login_required(fn):
    """Protect routes that require an authenticated session."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        if session.get("user"):
            return fn(*args, **kwargs)

        if _wants_json_response() or request.path.startswith("/api"):
            return _json_error("Authentication required.", 401)

        return redirect(url_for("auth.login_page"))

    return wrapper


@auth_bp.get("/login")
def login_page():
    if session.get("user"):
        return redirect(url_for("root"))
    return render_template("login.html")


@auth_bp.get("/signup")
def signup_page():
    if session.get("user"):
        return redirect(url_for("root"))
    return render_template("signup.html")


@auth_bp.get("/setup/mongo")
def setup_mongo_page():
    return render_template("setup_mongo.html")


@auth_bp.post("/setup/mongo")
def setup_mongo():
    uri = _clean_text(request.form.get("mongo_uri", ""))
    if not uri:
        return render_template("setup_mongo.html", error="MongoDB URI is required.", mongo_uri=""), 400

    if not (uri.startswith("mongodb://") or uri.startswith("mongodb+srv://")):
        return render_template(
            "setup_mongo.html",
            error="URI should start with mongodb:// or mongodb+srv://",
            mongo_uri=uri,
        ), 400

    try:
        configure_mongo_uri(uri, persist=True)
        _ = get_users_collection()
    except Exception as exc:
        return render_template("setup_mongo.html", error=f"Unable to connect: {exc}", mongo_uri=uri), 400

    return redirect(url_for("auth.signup_page"))


def _signup_error(template: str, error: str, name: str, email: str, code: int):
    if _wants_json_response():
        return _json_error(error, code)
    return render_template(template, error=error, name=name, email=email), code


def _validate_signup(p: ParsedPayload):
    """Return an error string or None if valid."""
    if not p.name or not p.email or not p.password or not p.confirm_password:
        return "All fields are required."
    if not _valid_email(p.email):
        return "Please provide a valid email address."
    if p.password != p.confirm_password:
        return "Passwords do not match."
    if len(p.password) < 8:
        return "Password must be at least 8 characters long."
    return None


def _insert_user(name: str, email: str, password: str) -> None:
    users = get_users_collection()
    password_hash = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    users.insert_one({"name": name, "email": email, "password": password_hash, "created_at": datetime.now(timezone.utc)})


@auth_bp.post("/signup")
def signup_user():
    p = _parse_payload()
    validation_error = _validate_signup(p)
    if validation_error:
        return _signup_error("signup.html", validation_error, p.name, p.email, 400)

    try:
        _insert_user(p.name, p.email, p.password)
    except DuplicateKeyError:
        return _signup_error("signup.html", "An account with this email already exists.", p.name, p.email, 409)
    except MongoConfigError as exc:
        return _signup_error("signup.html", f"{exc} Configure it at /setup/mongo", p.name, p.email, 500)
    except Exception:
        return _signup_error("signup.html", "Unable to create account right now.", p.name, p.email, 500)

    session["user"] = {"name": p.name, "email": p.email}
    if _wants_json_response():
        return jsonify({"success": True, "message": "Signup successful.", "user": session["user"]}), 201
    return redirect(url_for("root"))


@auth_bp.post("/login")
def login_user():
    p = _parse_payload()
    email, password = p.email, p.password

    if not email or not password:
        if _wants_json_response():
            return _json_error("Email and password are required.")
        return render_template("login.html", error="Email and password are required.", email=email), 400

    try:
        users = get_users_collection()
        user = users.find_one({"email": email})
    except MongoConfigError as exc:
        if _wants_json_response():
            return _json_error(str(exc), 500)
        return render_template("login.html", error=f"{exc} Configure it at /setup/mongo", email=email), 500
    except Exception:
        if _wants_json_response():
            return _json_error("Unable to login right now.", 500)
        return render_template("login.html", error="Unable to login right now.", email=email), 500

    if not user:
        if _wants_json_response():
            return _json_error("Invalid email or password.", 401)
        return render_template("login.html", error="Invalid email or password.", email=email), 401

    stored_password = str(user.get("password", ""))
    is_valid = bcrypt.checkpw(password.encode("utf-8"), stored_password.encode("utf-8"))

    if not is_valid:
        if _wants_json_response():
            return _json_error("Invalid email or password.", 401)
        return render_template("login.html", error="Invalid email or password.", email=email), 401

    session["user"] = {
        "name": str(user.get("name", "")).strip() or "User",
        "email": str(user.get("email", "")).strip().lower(),
    }

    if _wants_json_response():
        return jsonify({"success": True, "message": "Login successful.", "user": session["user"]})
    return redirect(url_for("root"))


@auth_bp.get("/logout")
def logout_user():
    session.clear()
    if _wants_json_response():
        return jsonify({"success": True, "message": "Logged out successfully."})
    return redirect(url_for("auth.login_page"))


@auth_bp.get("/auth/me")
def auth_me():
    user = session.get("user")
    if not user:
        return _json_error("Not authenticated.", 401)
    return jsonify({"success": True, "user": user})
