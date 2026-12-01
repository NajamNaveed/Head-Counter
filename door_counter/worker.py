"""YOLO detection process entry.

Runs in a separate process so torch cannot freeze the live camera picture.
Kept in its own module so Streamlit reloads cannot leave a stale function
object that multiprocessing fails to pickle.
"""

from __future__ import annotations

import os
from queue import Empty, Full

# Four cores, and the camera is a different process. More threads just wait.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

from door_counter import mature_store
from door_counter.engine import DoorCounter, DoorSettings


def run(jobs, results, stop) -> None:
    """Count people on a background thread so the live picture stays responsive."""
    counter = DoorCounter()
    model_ready = False
    while not stop.is_set():
        try:
            item = jobs.get(timeout=0.3)
        except Empty:
            continue
        except (EOFError, OSError):
            return
        if item is None:
            return
        token = item[3] if len(item) > 3 else None
        frame, raw, reset = item[0], item[1], item[2]
        settings = DoorSettings(
            orientation=raw[0],
            position=float(raw[1]),
            inside=raw[2],
            confidence=float(raw[3]),
            model_name=raw[4],
            counting=bool(raw[5]),
        )
        if not model_ready:
            try:
                counter._ensure_model(settings.model_name or "yolo26s.pt")
                model_ready = True
            except Exception as exc:
                try:
                    results.put({"error": f"Detector failed to load: {exc}", "token": token}, timeout=0.2)
                except Full:
                    pass
                continue
        if reset:
            counter.reset()
        try:
            result = counter.process(frame, settings, annotate=False)
        except Exception as exc:
            try:
                results.put({"error": str(exc), "token": token}, timeout=0.2)
            except Full:
                pass
            continue
        if mature_store.capture_enabled():
            # Writing a picture must never cost a count.
            try:
                mature_store.maybe_save_sample(
                    frame,
                    counter._seen_bodies,
                    counter._counted_ids,
                    crowded=result.visible >= 3,
                    crossing=bool(result.events),
                    counts=(result.entered, result.exited, result.inside, result.visible),
                )
            except Exception:
                pass
        payload = {
            "entered": result.entered,
            "exited": result.exited,
            "inside": result.inside,
            "visible": result.visible,
            "boxes": [
                (
                    int(item[0]),
                    float(item[1]),
                    float(item[2]),
                    float(item[3]),
                    float(item[4]),
                    float(item[5]),
                    float(item[6]),
                    float(item[7]),
                    str(item[8]) if len(item) > 8 else "",
                    float(item[9]) if len(item) > 10 else float(item[6]),
                    float(item[10]) if len(item) > 10 else float(item[7]),
                )
                for item in counter._overlay_boxes
            ],
            "size": (int(counter._overlay_size[0]), int(counter._overlay_size[1])),
            "events": [(int(event.track_id), event.direction) for event in result.events],
            "token": token,
        }
        try:
            results.put(payload, timeout=0.5)
        except Full:
            # Never drop a result that carries a crossing — drain one old item.
            try:
                results.get_nowait()
            except Empty:
                pass
            try:
                results.put_nowait(payload)
            except Full:
                pass
