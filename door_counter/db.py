"""Local PostgreSQL for the door console.

The console login is admin / admin. The database role uses the same pair
on 127.0.0.1. Override the URL with DOOR_DATABASE_URL or secrets
``database_url`` when the server is not the local one.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import hmac
import os
import secrets
import threading

import psycopg
from psycopg.rows import dict_row

_LOCK = threading.Lock()
_CONN: psycopg.Connection | None = None
_READY = False

DEFAULT_URL = "postgresql://admin:admin@127.0.0.1:5433/door_counter"


def database_url() -> str:
    env = os.environ.get("DOOR_DATABASE_URL", "").strip()
    if env:
        return env
    try:
        import streamlit as st

        saved = str(st.secrets.get("database_url", "")).strip()
    except Exception:
        saved = ""
    return saved or DEFAULT_URL


def hash_password(password: str, *, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"pbkdf2_sha256$200000${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, rounds, salt_hex, digest_hex = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        salt = bytes.fromhex(salt_hex)
        check = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            int(rounds),
        )
        return hmac.compare_digest(check.hex(), digest_hex)
    except Exception:
        return False


@contextmanager
def db_cursor():
    """One connection, guarded so the camera thread and the page can share it."""
    global _CONN
    with _LOCK:
        if _CONN is None or _CONN.closed:
            _CONN = psycopg.connect(
                database_url(),
                autocommit=True,
                row_factory=dict_row,
                connect_timeout=3,
            )
        else:
            try:
                _CONN.execute("SELECT 1")
            except Exception:
                _CONN = psycopg.connect(
                    database_url(),
                    autocommit=True,
                    row_factory=dict_row,
                    connect_timeout=3,
                )
        yield _CONN


def ensure_schema() -> None:
    """Create tables and keep the console user admin / admin."""
    global _READY
    if _READY:
        return
    with db_cursor() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS app_user (
                username text PRIMARY KEY,
                password_hash text NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS app_state (
                key text PRIMARY KEY,
                value text NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS camera (
                id integer PRIMARY KEY,
                kind text NOT NULL,
                address text NOT NULL,
                name text NOT NULL DEFAULT 'Door camera'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS batch_sheet (
                id text PRIMARY KEY,
                name text NOT NULL,
                status text NOT NULL,
                entered integer NOT NULL DEFAULT 0,
                exited integer NOT NULL DEFAULT 0,
                created_at text NOT NULL DEFAULT '',
                closed_at text,
                events jsonb NOT NULL DEFAULT '[]'::jsonb
            )
            """
        )
        row = conn.execute(
            "SELECT password_hash FROM app_user WHERE username = %s",
            ("admin",),
        ).fetchone()
        if row is None or not verify_password("admin", str(row["password_hash"])):
            conn.execute(
                """
                INSERT INTO app_user (username, password_hash)
                VALUES (%s, %s)
                ON CONFLICT (username) DO UPDATE SET password_hash = EXCLUDED.password_hash
                """,
                ("admin", hash_password("admin")),
            )
    _READY = True


def check_login(username: str, password: str) -> bool:
    name = (username or "").strip()
    if not name or password is None:
        return False
    with db_cursor() as conn:
        row = conn.execute(
            "SELECT password_hash FROM app_user WHERE username = %s",
            (name,),
        ).fetchone()
    if row is None:
        return False
    return verify_password(password, str(row["password_hash"]))


def save_active_camera(kind: str, address: str, name: str = "Door camera") -> None:
    cleaned = (address or "").strip()
    if not cleaned:
        return
    stored_kind = "local" if kind == "local" else "network"
    with db_cursor() as conn:
        conn.execute(
            """
            INSERT INTO camera (id, kind, address, name)
            VALUES (1, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE
            SET kind = EXCLUDED.kind, address = EXCLUDED.address, name = EXCLUDED.name
            """,
            (stored_kind, cleaned, name or "Door camera"),
        )


def load_active_camera() -> tuple[str, str] | None:
    with db_cursor() as conn:
        row = conn.execute("SELECT kind, address FROM camera WHERE id = 1").fetchone()
    if row is None:
        return None
    address = str(row["address"] or "").strip()
    if not address:
        return None
    return str(row["kind"] or "network"), address


def set_camera_stopped(stopped: bool) -> None:
    """Remember Stop, so a refresh or a second tab does not switch the camera on."""
    with db_cursor() as conn:
        conn.execute(
            "INSERT INTO app_state (key, value) VALUES ('camera_stopped', %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
            ("1" if stopped else "0",),
        )


def camera_stopped() -> bool:
    with db_cursor() as conn:
        row = conn.execute("SELECT value FROM app_state WHERE key = 'camera_stopped'").fetchone()
    return row is not None and row["value"] == "1"
