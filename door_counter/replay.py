"""Run the counting code again on a saved trace, without a camera or a detector.

    python -m door_counter.replay data/trace/trace-20261222-161400.jsonl

Prints every crossing the counter makes on that input, next to the ones the live
run made. If the two lists match, the trace is a faithful copy of what happened,
and any fix can be tried on it in seconds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from door_counter.geometry import PeopleCounter, door_line, inside_sign
from door_counter.trace import read_trace


def replay(path: Path, *, position: float | None = None, inside: str | None = None) -> tuple[list[tuple[int, float, str, int]], list[tuple[int, float, str, int]]]:
    """Returns (live events, replayed events) as (frame, seconds, direction, id)."""
    header, frames = read_trace(path)
    if not header:
        raise SystemExit(f"{path} has no header line; it is not a trace file.")
    width, height = int(header["width"]), int(header["height"])
    orientation = str(header["orientation"])
    where = float(header["position"] if position is None else position)
    side = str(header["inside"] if inside is None else inside)
    line = door_line(width, height, orientation, where)
    sign = inside_sign(orientation, side)
    counter = PeopleCounter(
        deadband=int(header.get("deadband", 5)),
        confirm_hits=int(header.get("confirm_hits", 1)),
        cool_frames=int(header.get("cool_frames", 8)),
    )
    live: list[tuple[int, float, str, int]] = []
    again: list[tuple[int, float, str, int]] = []
    for row in frames:
        index, seen_at = int(row["i"]), float(row["t"])
        live += [(index, seen_at, e[0], int(e[1])) for e in row["events"]]
        people = [tuple(p) for p in row["people"]]
        again += [(index, seen_at, e.direction, int(e.track_id)) for e in counter.update(people, line, sign, dt=row.get("dt"))]
    return live, again


def _names(events: list[tuple[int, float, str, int]]) -> str:
    return ", ".join(f"{d}@{t:.1f}s(id{i})" for _f, t, d, i in events) or "none"


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a trace through the counting code.")
    parser.add_argument("trace", type=Path)
    parser.add_argument("--position", type=float, default=None, help="Override the line position.")
    parser.add_argument("--inside", default=None, help="Override which side is inside.")
    args = parser.parse_args()
    live, again = replay(args.trace, position=args.position, inside=args.inside)
    print(f"live run   {len(live):3d} crossings: {_names(live)}")
    print(f"replayed   {len(again):3d} crossings: {_names(again)}")
    same = [(d, i) for _f, _t, d, i in live] == [(d, i) for _f, _t, d, i in again]
    print("match      " + ("yes, the replay reproduces the live run" if same else "NO, the replay differs from the live run"))


if __name__ == "__main__":
    main()
