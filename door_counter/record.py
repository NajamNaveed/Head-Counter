"""Save a raw clip from the camera, for scoring and for later training.

The live view has the line, rings and labels painted on it. A clip made from a
screen recording of that view would score the detector on its own drawing, so
record from the camera itself, with the same address the console uses.

Example (a minute of the hallway, run from the project folder):
    python -m door_counter.record --source "rtsp://user:pass@192.168.2.253:554/cam/realmonitor" --seconds 60 --out clips/walk-01.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2

from door_counter.sources import open_capture, preview_source, public_address

PROBE_SECONDS = 3.0


def _source(raw: str) -> int | str:
    return int(raw) if raw.strip().isdigit() else preview_source(raw)


def record(source: int | str, seconds: float, out: Path) -> tuple[int, float]:
    """Write `seconds` of video to `out`. Returns (frames, measured fps)."""
    capture = open_capture(source)
    if not capture.isOpened():
        raise SystemExit(f"Could not open {public_address(source)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Cameras often report the wrong frame rate. Count what really arrives for
    # a few seconds first, so a clip's seconds match the wall clock and the
    # truth file you write while watching it.
    held: list = []
    started = time.perf_counter()
    while time.perf_counter() - started < min(PROBE_SECONDS, seconds):
        ok, frame = capture.read()
        if not ok:
            break
        held.append(frame)
    if not held:
        capture.release()
        raise SystemExit("The camera opened but sent no pictures.")
    fps = max(1.0, len(held) / (time.perf_counter() - started))
    height, width = held[0].shape[:2]
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise SystemExit(f"Could not write {out}")
    frames = 0
    try:
        for frame in held:
            writer.write(frame)
            frames += 1
        held.clear()
        while time.perf_counter() - started < seconds:
            ok, frame = capture.read()
            if not ok:
                break
            writer.write(frame)
            frames += 1
    finally:
        capture.release()
        writer.release()
    return frames, fps


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a raw clip from the door camera.")
    parser.add_argument("--source", required=True, help="Camera address, or a camera number like 0.")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--out", type=Path, required=True, help="Output .mp4, for example clips/walk-01.mp4")
    args = parser.parse_args()
    frames, fps = record(_source(args.source), args.seconds, args.out)
    print(f"saved {args.out}  {frames} frames at {fps:.1f} fps  ({frames / fps:.1f} s)")


if __name__ == "__main__":
    main()
