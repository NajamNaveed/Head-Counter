"""Count sheets (batches) for doorway In/Out sessions.

Sheets live in PostgreSQL. Existing JSON sheets are copied in once so the
historical In/Out numbers stay as they were.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json
import secrets
import time

from psycopg.types.json import Json

from door_counter.db import db_cursor

ROOT = Path(__file__).resolve().parent.parent
BATCH_DIR = ROOT / "data" / "batches"
INDEX_PATH = BATCH_DIR / "index.json"


@dataclass
class BatchSheet:
    id: str
    name: str
    status: str  # open | closed
    entered: int = 0
    exited: int = 0
    created_at: str = ""
    closed_at: str | None = None
    events: list[dict] = field(default_factory=list)

    @property
    def inside(self) -> int:
        return max(0, self.entered - self.exited)


def _stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _new_id() -> str:
    day = time.strftime("%Y%m%d")
    clock = time.strftime("%H%M")
    tag = secrets.token_hex(2).upper()
    return f"DS-B-{day}-{clock}-{tag}"


def _path_for(batch_id: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in batch_id)
    return BATCH_DIR / f"{safe}.json"


def _load_index() -> dict:
    if not INDEX_PATH.is_file():
        return {"active_id": None, "ids": []}
    try:
        data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"active_id": None, "ids": []}
    if not isinstance(data, dict):
        return {"active_id": None, "ids": []}
    data.setdefault("active_id", None)
    data.setdefault("ids", [])
    return data


def _sheet_from_row(row: dict) -> BatchSheet:
    events = row.get("events") or []
    if isinstance(events, str):
        try:
            events = json.loads(events)
        except Exception:
            events = []
    return BatchSheet(
        id=str(row.get("id") or ""),
        name=str(row.get("name") or "Untitled"),
        status=str(row.get("status") or "closed"),
        entered=int(row.get("entered") or 0),
        exited=int(row.get("exited") or 0),
        created_at=str(row.get("created_at") or ""),
        closed_at=row.get("closed_at"),
        events=list(events)[-200:],
    )


def _load_legacy_file(batch_id: str) -> BatchSheet | None:
    path = _path_for(batch_id)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return BatchSheet(
        id=str(raw.get("id") or batch_id),
        name=str(raw.get("name") or "Untitled"),
        status=str(raw.get("status") or "closed"),
        entered=int(raw.get("entered") or 0),
        exited=int(raw.get("exited") or 0),
        created_at=str(raw.get("created_at") or ""),
        closed_at=raw.get("closed_at"),
        events=list(raw.get("events") or [])[-200:],
    )


def _upsert(conn, batch: BatchSheet) -> None:
    conn.execute(
        """
        INSERT INTO batch_sheet (
            id, name, status, entered, exited, created_at, closed_at, events
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (id) DO UPDATE SET
            name = EXCLUDED.name,
            status = EXCLUDED.status,
            entered = EXCLUDED.entered,
            exited = EXCLUDED.exited,
            created_at = EXCLUDED.created_at,
            closed_at = EXCLUDED.closed_at,
            events = EXCLUDED.events
        """,
        (
            batch.id,
            batch.name,
            batch.status,
            int(batch.entered),
            int(batch.exited),
            batch.created_at,
            batch.closed_at,
            Json(list(batch.events)[-200:]),
        ),
    )


def _set_active(conn, batch_id: str | None) -> None:
    conn.execute(
        """
        INSERT INTO app_state (key, value) VALUES ('active_batch_id', %s)
        ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
        """,
        (batch_id or "",),
    )


def ensure_loaded() -> None:
    """Copy the old JSON sheets once. Later saves stay in PostgreSQL."""
    with db_cursor() as conn:
        flag = conn.execute(
            "SELECT value FROM app_state WHERE key = 'legacy_imported'"
        ).fetchone()
        if flag is not None:
            return
        existing = conn.execute("SELECT count(*) AS n FROM batch_sheet").fetchone()
        if existing is not None and int(existing["n"]) > 0:
            conn.execute(
                """
                INSERT INTO app_state (key, value) VALUES ('legacy_imported', '1')
                ON CONFLICT (key) DO NOTHING
                """
            )
            return
        index = _load_index()
        for batch_id in index.get("ids") or []:
            batch = _load_legacy_file(str(batch_id))
            if batch is not None:
                _upsert(conn, batch)
        active = index.get("active_id")
        if active:
            _set_active(conn, str(active))
        conn.execute(
            """
            INSERT INTO app_state (key, value) VALUES ('legacy_imported', '1')
            ON CONFLICT (key) DO NOTHING
            """
        )


def save_batch(batch: BatchSheet) -> None:
    with db_cursor() as conn:
        _upsert(conn, batch)
        if batch.status == "open":
            _set_active(conn, batch.id)
        else:
            current = conn.execute(
                "SELECT value FROM app_state WHERE key = 'active_batch_id'"
            ).fetchone()
            if current is not None and str(current["value"]) == batch.id:
                _set_active(conn, None)


def load_batch(batch_id: str) -> BatchSheet | None:
    with db_cursor() as conn:
        row = conn.execute(
            "SELECT * FROM batch_sheet WHERE id = %s",
            (batch_id,),
        ).fetchone()
    if row is None:
        return None
    return _sheet_from_row(row)


def list_batches(limit: int = 30) -> list[BatchSheet]:
    with db_cursor() as conn:
        rows = conn.execute(
            """
            SELECT * FROM batch_sheet
            ORDER BY created_at DESC, id DESC
            LIMIT %s
            """,
            (max(1, int(limit)),),
        ).fetchall()
    return [_sheet_from_row(row) for row in rows]


def active_batch() -> BatchSheet | None:
    with db_cursor() as conn:
        state = conn.execute(
            "SELECT value FROM app_state WHERE key = 'active_batch_id'"
        ).fetchone()
        if state is None or not str(state["value"] or "").strip():
            return None
        row = conn.execute(
            "SELECT * FROM batch_sheet WHERE id = %s",
            (str(state["value"]),),
        ).fetchone()
    if row is None:
        return None
    batch = _sheet_from_row(row)
    if batch.status != "open":
        return None
    return batch


def create_batch(name: str) -> BatchSheet:
    cleaned = (name or "").strip() or f"Door shift {time.strftime('%H:%M')}"
    current = active_batch()
    if current is not None:
        close_batch(current.id)
    batch = BatchSheet(
        id=_new_id(),
        name=cleaned,
        status="open",
        created_at=_stamp(),
    )
    save_batch(batch)
    return batch


def close_batch(batch_id: str) -> BatchSheet | None:
    batch = load_batch(batch_id)
    if batch is None:
        return None
    batch.status = "closed"
    batch.closed_at = _stamp()
    save_batch(batch)
    return batch


def open_batch(batch_id: str) -> BatchSheet | None:
    batch = load_batch(batch_id)
    if batch is None:
        return None
    current = active_batch()
    if current is not None and current.id != batch.id:
        close_batch(current.id)
    batch.status = "open"
    batch.closed_at = None
    save_batch(batch)
    return batch


def record_crossing(batch_id: str, direction: str, track_id: int = 0) -> BatchSheet | None:
    batch = load_batch(batch_id)
    if batch is None or batch.status != "open":
        return None
    if direction == "in":
        batch.entered += 1
    elif direction == "out":
        batch.exited += 1
    else:
        return batch
    batch.events.append(
        {
            "at": _stamp(),
            "direction": direction,
            "track_id": int(track_id),
        }
    )
    batch.events = batch.events[-200:]
    save_batch(batch)
    return batch


def sync_totals(batch_id: str, entered: int, exited: int) -> BatchSheet | None:
    batch = load_batch(batch_id)
    if batch is None or batch.status != "open":
        return None
    batch.entered = max(0, int(entered))
    batch.exited = max(0, int(exited))
    save_batch(batch)
    return batch
