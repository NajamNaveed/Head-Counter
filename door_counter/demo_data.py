"""Add a clearly labelled SAMPLE batch for demos: python -m door_counter.demo_data"""

from datetime import timedelta

from door_counter import clock
from door_counter.batches import BatchSheet, _new_id, ensure_loaded, save_batch
from door_counter.db import ensure_schema

PEOPLE = 12
STILL_INSIDE = 4


def main() -> None:
    ensure_schema()
    ensure_loaded()
    start = clock.now() - timedelta(hours=2)
    moves = [(i * 6, "in", i) for i in range(1, PEOPLE + 1)]
    moves += [(80 + i * 4, "out", i) for i in range(1, PEOPLE - STILL_INSIDE + 1)]
    events = [
        {"at": (start + timedelta(minutes=m)).strftime("%Y-%m-%d %H:%M:%S"), "direction": d, "track_id": p}
        for m, d, p in sorted(moves)
    ]
    # Saved closed, so the live count and any open batch are left alone.
    save_batch(BatchSheet(
        _new_id(), "SAMPLE - Reception demo", "closed", PEOPLE, PEOPLE - STILL_INSIDE,
        start.strftime("%Y-%m-%d %H:%M:%S"), clock.stamp(), events,
    ))
    print(f"Added sample batch with {PEOPLE} people.")


if __name__ == "__main__":
    main()
