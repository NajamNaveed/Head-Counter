"""Keep the frames this counter is not trusted on, for a later fine-tune.

Capture stays off unless DOOR_CAPTURE=1. A busy door writes a picture every
couple of seconds and this machine has 8 GB free, so the loop is bounded by
count and by free space. Labels are the detector's own full-body boxes: saved
as <name>.auto.txt every pass, and copied to <name>.txt once so a person can
correct it without the correction being overwritten.
"""

from __future__ import annotations

from pathlib import Path
import json
import os
import shutil
import time

import cv2
import numpy as np
from door_counter import clock

ROOT = Path(__file__).resolve().parent.parent
MATURE_DIR = ROOT / "data" / "mature"
IMAGE_DIR = MATURE_DIR / "images"
LABEL_DIR = MATURE_DIR / "labels"
META_DIR = MATURE_DIR / "meta"
SPLIT_DIR = MATURE_DIR / "splits"
DATASET_YAML = MATURE_DIR / "dataset.yaml"

MIN_FREE_BYTES = int(1.5 * 1024**3)
DEFAULT_LIMIT = 1500
VAL_EVERY = 10

_last_save = 0.0
_saved = -1


def capture_enabled() -> bool:
    return os.environ.get("DOOR_CAPTURE", "").strip().lower() in {"1", "true", "on", "yes"}


def _limit() -> int:
    raw = os.environ.get("DOOR_CAPTURE_LIMIT", "").strip()
    try:
        return max(0, int(raw)) if raw else DEFAULT_LIMIT
    except ValueError:
        return DEFAULT_LIMIT


def _saved_count() -> int:
    """Counted once, then kept in memory — globbing 1500 files per frame is waste."""
    global _saved
    if _saved < 0:
        _saved = len(list(IMAGE_DIR.glob("door-*.jpg"))) if IMAGE_DIR.is_dir() else 0
    return _saved


def _room_to_write() -> bool:
    probe = MATURE_DIR if MATURE_DIR.is_dir() else ROOT
    try:
        return shutil.disk_usage(probe).free >= MIN_FREE_BYTES
    except OSError:
        return False


def _yolo_rows(bodies: list[tuple], width: int, height: int) -> list[tuple]:
    rows = []
    for body in bodies:
        track_id = int(body[0])
        x1, y1, x2, y2 = (float(value) for value in body[1:5])
        confidence = float(body[5]) if len(body) > 5 else 0.0
        box_width = max(1.0, x2 - x1)
        box_height = max(1.0, y2 - y1)
        # YOLO label: class cx cy w h, all normalized. Person = class 0.
        label = (
            f"0 {(x1 + x2) / 2.0 / width:.6f} {(y1 + y2) / 2.0 / height:.6f} "
            f"{box_width / width:.6f} {box_height / height:.6f}"
        )
        rows.append((track_id, confidence, label))
    return rows


def _append_split(name: str) -> None:
    # A stable hash split, so re-capturing never moves a frame between sets.
    val = sum(name.encode("utf-8")) % VAL_EVERY == 0
    target = SPLIT_DIR / ("val.txt" if val else "train.txt")
    # Relative to this folder, so the whole data/mature tree can be zipped and
    # trained on another machine without rewriting a single path.
    with target.open("a", encoding="utf-8") as handle:
        handle.write(f"images/{name}.jpg\n")
    DATASET_YAML.write_text(
        "path: .\n"
        "train: splits/train.txt\n"
        "val: splits/val.txt\n"
        "nc: 1\n"
        "names: ['person']\n",
        encoding="utf-8",
    )


def maybe_save_sample(
    frame: np.ndarray,
    bodies: list[tuple],
    counted_ids: set[int],
    *,
    crowded: bool,
    crossing: bool,
    counts: tuple[int, int, int, int],
    min_gap: float = 2.0,
) -> Path | None:
    """Store one frame when a group arrived or someone was counted.

    `bodies` is every person box the detector saw, `counted_ids` those that
    reached the counter. The difference is written as never_counted — the
    people this build skipped, which is the part worth training on.
    """
    global _last_save, _saved
    if not bodies or not (crowded or crossing):
        return None
    now = time.time()
    if now - _last_save < min_gap:
        return None
    if _saved_count() >= _limit() or not _room_to_write():
        return None
    for folder in (IMAGE_DIR, LABEL_DIR, META_DIR, SPLIT_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    name = f"door-{clock.now():%Y%m%d-%H%M%S}-{int((now * 1000) % 1000):03d}"
    image_path = IMAGE_DIR / f"{name}.jpg"
    if not cv2.imwrite(str(image_path), frame):
        return None
    height, width = frame.shape[:2]
    rows = _yolo_rows(bodies, width, height)
    auto_path = LABEL_DIR / f"{name}.auto.txt"
    truth_path = LABEL_DIR / f"{name}.txt"
    auto_path.write_text("\n".join(row[2] for row in rows) + "\n", encoding="utf-8")
    if not truth_path.is_file():
        shutil.copyfile(auto_path, truth_path)
    seen_ids = {row[0] for row in rows}
    entered, exited, inside, visible = counts
    (META_DIR / f"{name}.json").write_text(
        json.dumps(
            {
                "image": image_path.name,
                "at": clock.stamp(),
                "people": len(rows),
                "counted": sorted(int(value) for value in counted_ids),
                "never_counted": sorted(seen_ids - set(counted_ids)),
                "counts": {
                    "entered": entered,
                    "exited": exited,
                    "inside": inside,
                    "visible": visible,
                },
                "crowded": crowded,
                "crossing": crossing,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    _append_split(name)
    _saved += 1
    _last_save = now
    return truth_path
