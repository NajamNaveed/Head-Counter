"""A text record of what the counter saw, frame by frame, with no pictures in it.

When a person is counted wrong, the picture alone cannot say why. The trace
keeps every person box the detector returned (with its score), which of them the
counter used, and every crossing it made. Replaying it (door_counter.replay)
runs the counting code on exactly that input, so a fault seen once on the live
camera can be reproduced, fixed and kept as a test.

Switch it on for the live app with the environment variable DOOR_TRACE=1. Files
go to data/trace/. Each walk-through is a few hundred kilobytes.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

MAX_BYTES = 40_000_000


def _r(value: float) -> float:
    return round(float(value), 1)


class TraceLog:
    def __init__(self, path: Path, max_bytes: int = MAX_BYTES) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", encoding="utf-8")
        self._max = max_bytes
        self._written = 0
        self._started = time.time()
        self._index = 0
        self._header_done = False
        self.full = False

    def header(self, **fields) -> None:
        if self._header_done:
            return
        self._header_done = True
        self._put({"kind": "header", "version": 1, **fields})

    def frame(self, raw: list, people: list, events: list, visible: int = 0, dt: float | None = None) -> None:
        """raw: (id, x1, y1, x2, y2, score, used) for every person box. people: what the counter was given."""
        index = self._index
        self._index += 1
        if not raw and not people and not events:
            return  # empty hall: nothing to learn, and it keeps files small
        self._put(
            {
                "kind": "frame",
                "i": index,
                "t": _r(time.time() - self._started),
                "raw": [[int(b[0]), _r(b[1]), _r(b[2]), _r(b[3]), _r(b[4]), round(float(b[5]), 3), int(b[6])] for b in raw],
                "people": [[int(p[0])] + [_r(v) for v in p[1:]] for p in people],
                "events": [[e[0], int(e[1])] for e in events],
                "dt": None if dt is None else round(float(dt), 4),
            }
        )

    def _put(self, row: dict) -> None:
        if self.full:
            return
        text = json.dumps(row, separators=(",", ":"))
        if self._written + len(text) > self._max:
            self.full = True
            self._file.write(json.dumps({"kind": "note", "text": "trace file reached its size limit"}) + "\n")
            return
        self._file.write(text + "\n")
        self._written += len(text) + 1
        self._file.flush()

    def close(self) -> None:
        try:
            self._file.close()
        except OSError:
            pass


def read_trace(path: Path) -> tuple[dict, list[dict]]:
    header: dict = {}
    frames: list[dict] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("kind") == "header":
                header = row
            elif row.get("kind") == "frame":
                frames.append(row)
    return header, frames
