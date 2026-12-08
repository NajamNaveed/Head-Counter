"""The one place that decides what time the console stores and shows.

Times are stored as 24 hour text ("2026-12-01 16:21:56") so they sort and parse
the same everywhere, and shown to people in 12 hour form ("4:21:56 PM").

Which clock? By default the machine's own. A Docker container has no time zone
of its own and runs on UTC, which is why the list once read 11:21 while the
camera said 04:23 PM. Set DOOR_UTC_OFFSET (hours, for example 5 for Pakistan)
and every time follows it. No extra package is needed.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os

_FORMATS = ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%H:%M:%S")


def _zone() -> timezone | None:
    raw = os.environ.get("DOOR_UTC_OFFSET", "").strip()
    if not raw:
        return None
    try:
        hours = float(raw)
    except ValueError:
        return None
    if not -14.0 <= hours <= 14.0:
        return None
    return timezone(timedelta(hours=hours))


def now() -> datetime:
    zone = _zone()
    return datetime.now(zone) if zone is not None else datetime.now()


def stamp() -> str:
    """Date and time to store, 24 hour."""
    return now().strftime("%Y-%m-%d %H:%M:%S")


def clock() -> str:
    """Time of day to store, 24 hour."""
    return now().strftime("%H:%M:%S")


def _parse(value: object) -> tuple[datetime | None, bool]:
    text = str(value or "").strip()
    for pattern in _FORMATS:
        try:
            return datetime.strptime(text, pattern), pattern.startswith("%Y")
        except ValueError:
            continue
    return None, False


def _twelve(moment: datetime, seconds: bool) -> str:
    text = f"{moment.hour % 12 or 12}:{moment.minute:02d}"
    if seconds:
        text += f":{moment.second:02d}"
    return f"{text} {'AM' if moment.hour < 12 else 'PM'}"


def clock_12(value: object, seconds: bool = True) -> str:
    """'16:21:56' or a full stamp -> '4:21:56 PM'. Unreadable text comes back unchanged."""
    moment, _has_date = _parse(value)
    if moment is None:
        return str(value or "—")
    return _twelve(moment, seconds)


def date_time_12(value: object, seconds: bool = False) -> str:
    """'2026-12-01 16:21:56' -> '1 Dec 2026, 4:21 PM'. Without a date it is just the time."""
    moment, has_date = _parse(value)
    if moment is None:
        return str(value or "—")
    if not has_date:
        return _twelve(moment, seconds)
    return f"{moment.day} {moment:%b %Y}, {_twelve(moment, seconds)}"


def shift_name() -> str:
    return f"Door shift {clock_12(clock(), seconds=False)}"
