"""Live camera session.

Capture and JPEG display run in this process. YOLO runs in a separate process
so Streamlit never freezes when the model is busy.
"""

from __future__ import annotations

from base64 import b64decode
from collections import deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing import get_context
from pathlib import Path
from queue import Empty, Full, Queue
import os
import signal
import threading
import time
import weakref

import cv2

# One OpenCV thread in the camera process. A pool here fights the detector
# and the live picture drops to a slideshow.
cv2.setNumThreads(1)

from door_counter.geometry import HeadMotion, PeopleCounter, crossing_point, door_line, inside_sign

# Last picture that actually decoded. A reconnect must keep painting this
# instead of swapping the live view for the "Opening the camera…" banner.
_HELD_JPEG: bytes | None = None

# 1x1 black JPEG — used only so /live.jpg never 404s on an empty buffer.
_EMPTY_JPEG = b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8U"
    "HRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgN"
    "DRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy"
    "MjIyMjL/wAARCAABAAEDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAn/xAAU"
    "EAEAAAAAAAAAAAAAAAAAAAAA/8QAFQEBAQAAAAAAAAAAAAAAAAAAAAX/xAAUEQEAAAAA"
    "AAAAAAAAAAAAAAAA/9oADAMBAAIQAxAAAAGcD//EABQQAQAAAAAAAAAAAAAAAAAAAAD/"
    "2gAIAQEAAQUCf//EABQRAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQMBAT8Bf//EABQRAQAA"
    "AAAAAAAAAAAAAAAAAAD/2gAIAQIBAT8Bf//EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAI"
    "AQEABj8Cf//EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAT8hf//Z"
)

from door_counter.engine import DoorCounter, DoorSettings, fit_frame
from door_counter.sources import open_capture, preview_source, public_address
from door_counter import clock

_LIVE_SESSIONS: list[weakref.ref] = []
_LIVE_LOCK = threading.Lock()


@dataclass
class Snapshot:
    jpeg: bytes | None
    frame_url: str | None
    entered: int
    exited: int
    inside: int
    visible: int
    fps: float
    status: str
    source_label: str
    events: list[tuple[str, int, str]]
    history: list[dict[str, int]]


_VIEWER_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
html, body { margin: 0; height: 100%; background: #111; color: #bbb; font: 14px/1.4 sans-serif; position: relative; }
img { width: 100%; height: 100%; object-fit: contain; display: block; background: #111; }
#wait {
  position: absolute; inset: 0; display: none; place-items: center;
  padding: 1rem; text-align: center; background: rgba(17,17,17,0.72); pointer-events: none;
}
#wait.show { display: grid; }
</style>
</head>
<body>
<div id="wait" class="show">Opening live camera…</div>
<img id="cam" alt="Live camera" hidden>
<script>
const shown = document.getElementById("cam");
const wait = document.getElementById("wait");
let busy = false;
function tick() {
  if (busy) { setTimeout(tick, 50); return; }
  busy = true;
  const next = new Image();
  next.onload = function () {
    // A tiny placeholder is not a frame. Keep the last real picture.
    if (next.naturalWidth < 32 || next.naturalHeight < 32) {
      busy = false;
      setTimeout(tick, 200);
      return;
    }
    shown.src = next.src;
    shown.hidden = false;
    wait.classList.remove("show");
    busy = false;
    setTimeout(tick, 16);
  };
  next.onerror = function () {
    // Keep the last good frame on screen.
    busy = false;
    setTimeout(tick, 200);
  };
  next.src = "/live.jpg?t=" + Date.now();
}
tick();
</script>
</body>
</html>
"""


class _FrameServer:
    def __init__(self) -> None:
        self._jpeg = b""
        self._lock = threading.Lock()
        self._url: str | None = None
        self._server = None

    @property
    def url(self) -> str | None:
        return self._url

    def ensure(self) -> str | None:
        """Start the viewer early so Connect can mount a stable iframe URL."""
        if self._url is None:
            self._start()
        return self._url

    def update(self, jpeg: bytes) -> None:
        with self._lock:
            self._jpeg = jpeg
        if self._url is None:
            self._start()

    def clear(self) -> None:
        with self._lock:
            self._jpeg = b""

    def shutdown(self) -> None:
        server = self._server
        self._server = None
        self._url = None
        with self._lock:
            self._jpeg = b""
        if server is not None:
            def _close() -> None:
                try:
                    server.shutdown()
                except Exception:
                    pass
                try:
                    server.server_close()
                except Exception:
                    pass

            # Never block Connect on a stuck viewer socket.
            threading.Thread(target=_close, name="door-frame-stop", daemon=True).start()

    def _start(self) -> None:
        owner = self
        page = _VIEWER_PAGE.encode("utf-8")

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in {"/", "/view"}:
                    body = page
                    content_type = "text/html; charset=utf-8"
                elif path == "/live.jpg":
                    with owner._lock:
                        body = owner._jpeg or b""
                    # 404 until a real frame exists so the viewer keeps the
                    # last picture instead of swapping in an empty JPEG.
                    content_type = "image/jpeg"
                else:
                    body = b""
                    content_type = "text/plain"
                self.send_response(200 if body else 404)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

        # 0.0.0.0 only when a container publishes the port; a published port
        # cannot reach a loopback listener inside the container.
        bind = os.environ.get("DOOR_VIEWER_BIND", "127.0.0.1")
        for port in range(8765, 8785):
            try:
                server = ThreadingHTTPServer((bind, port), Handler)
                server.allow_reuse_address = True
            except OSError:
                continue
            self._server = server
            self._url = f"http://127.0.0.1:{port}/"
            threading.Thread(target=server.serve_forever, name="door-frame", daemon=True).start()
            return


def _ignore_token(stale: set[int], order: deque[int], token: int) -> None:
    """A late result for this token must not be painted on a newer frame."""
    if order.maxlen and len(order) == order.maxlen:
        stale.discard(order[0])
    order.append(int(token))
    stale.add(int(token))


def _matched_job(token: object, inflight: deque, stale: set[int]) -> tuple | None:
    """The frame this result belongs to, or nothing if the result is late.

    A slow detection used to come back after the next frame was already in
    flight. Pairing them painted the old head on empty carpet and on the shoes.
    """
    if not isinstance(token, int):
        return None
    if token in stale:
        stale.discard(token)
        return None
    if not inflight:
        return None
    queued = inflight[0]
    queued_token = queued[2] if len(queued) > 2 else None
    if queued_token != token:
        return None
    inflight.popleft()
    return queued


def running_session() -> "CounterSession | None":
    """The camera that is already open. A second tab must reuse it."""
    with _LIVE_LOCK:
        found = [item() for item in _LIVE_SESSIONS]
    for session in found:
        if session is None:
            continue
        if getattr(session, "_status", "") in {
            "running",
            "opening camera",
            "Reconnecting to the camera.",
        }:
            return session
    return None


def stop_all_sessions() -> None:
    """Stop every camera in this process, right now."""
    global _HELD_JPEG
    with _LIVE_LOCK:
        found = [item() for item in _LIVE_SESSIONS]
    for session in found:
        if session is not None:
            session.stop()
    _HELD_JPEG = None


def _register_session(session: "CounterSession") -> None:
    with _LIVE_LOCK:
        _LIVE_SESSIONS[:] = [item for item in _LIVE_SESSIONS if item() is not None]
        _LIVE_SESSIONS.append(weakref.ref(session))


# Detector processes that outlived their session. A second one on this CPU
# leaves the live camera with no head, so a person can leave uncounted.
_WORKER_PIDS: set[int] = set()
_WORKER_PID_LOCK = threading.Lock()


def _detector_pid_path():
    return Path(__file__).resolve().parent.parent / "data" / "detector.pid"


def _reap_old_detector(keep: int | None = None) -> None:
    """One detector. A reloaded page used to leave the previous model running."""
    path = _detector_pid_path()
    old = 0
    try:
        old = int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        old = 0
    if old and old != keep:
        try:
            os.kill(old, signal.SIGTERM)
        except OSError:
            pass
    if keep:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(int(keep)), encoding="utf-8")
        except OSError:
            pass


def _track_worker(pid: int) -> None:
    with _WORKER_PID_LOCK:
        _WORKER_PIDS.add(int(pid))


def _kill_tracked_workers(keep: int | None = None) -> None:
    with _WORKER_PID_LOCK:
        pids = list(_WORKER_PIDS)
    for pid in pids:
        if keep is not None and pid == keep:
            continue
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
        with _WORKER_PID_LOCK:
            _WORKER_PIDS.discard(pid)
    if keep is not None:
        _track_worker(keep)


def _stop_other_sessions(owner: "CounterSession") -> None:
    with _LIVE_LOCK:
        others = [item() for item in _LIVE_SESSIONS]
    for item in others:
        if item is None or item is owner:
            continue
        try:
            item._stop_worker()
        except Exception:
            pass
        try:
            if getattr(item, "_status", "") != "idle":
                item.stop()
        except Exception:
            continue
    keep = None
    worker = getattr(owner, "_worker", None)
    if worker is not None:
        try:
            keep = int(worker.pid)
        except Exception:
            keep = None
    _kill_tracked_workers(keep)


def thin_pending(items: deque, limit: int) -> None:
    """Keep the newest frames.

    Holding the oldest frame made the box appear seconds after the person had
    already crossed, on the empty floor. The next detection stays on the
    picture that is on screen now.
    """
    if limit < 1:
        items.clear()
        return
    while len(items) > limit:
        items.popleft()


class _ReleasableCapture:
    """RTSP-safe capture with a single latest-frame slot (no queue lag).

    OpenCV ``read()`` can hang, and a blocking queue lets RTSP backlog grow so
    the live view runs seconds behind. A side thread always overwrites the
    newest frame; the camera loop never waits on old pictures. Every decoded
    frame is also handed to ``on_frame`` so detection does not skip the ones
    the display loop is too busy to read.
    """

    def __init__(self, capture, on_frame=None) -> None:
        self._capture = capture
        self._lock = threading.Lock()
        self._slot_lock = threading.Lock()
        self._released = False
        self._latest = None
        self._seq = 0
        self._fail_streak = 0
        self._on_frame = on_frame
        self._new_frame = threading.Event()
        self._stop = threading.Event()
        self._reader = threading.Thread(
            target=self._pull,
            name="door-rtsp-read",
            daemon=True,
        )
        self._reader.start()

    def _pull(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                capture = self._capture
                released = self._released
            if released or capture is None:
                break
            try:
                ok, frame = capture.read()
            except cv2.error:
                ok, frame = False, None
            except Exception:
                ok, frame = False, None
            if self._stop.is_set():
                break
            if not ok or frame is None:
                self._fail_streak += 1
                # Two timed-out reads means the camera stopped sending.
                # Leave the thread so this socket is closed before another
                # connection is opened. A second connection is what freezes
                # the picture on the last frame.
                if self._fail_streak >= 2:
                    break
                time.sleep(0.05)
                continue
            self._fail_streak = 0
            # Own the pixels. OpenCV reuses its buffer, and holding that
            # buffer is what froze the hallway on one picture.
            frame = frame.copy()
            if self._on_frame is not None:
                try:
                    shown = self._on_frame(frame)
                    if shown is not None:
                        frame = shown
                except Exception:
                    pass
            with self._slot_lock:
                self._latest = frame
                self._seq += 1
            self._new_frame.set()
        self._close_capture()

    def _close_capture(self) -> None:
        """Release the camera on the thread that owns the read."""
        with self._lock:
            capture = self._capture
            self._capture = None
            self._released = True
        if capture is not None:
            try:
                capture.release()
            except cv2.error:
                pass
            except Exception:
                pass
        with self._slot_lock:
            self._latest = None

    def read(self, timeout: float = 0.35, last_seq: int = -1):
        """Return (ok, frame, seq). Skips duplicate frames when last_seq matches."""
        if self._released:
            return False, None, last_seq
        deadline = time.perf_counter() + max(0.05, timeout)
        while not self._released:
            with self._slot_lock:
                seq = self._seq
                frame = self._latest
            if frame is not None and seq != last_seq:
                return True, frame, seq
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return False, None, last_seq
            self._new_frame.clear()
            self._new_frame.wait(timeout=min(0.05, remaining))
        return False, None, last_seq

    def release(self) -> None:
        self._stop.set()
        self._new_frame.set()
        # The reader closes the camera itself once read() returns. Closing it
        # from this thread while read() is inside ffmpeg deadlocks the view.
        reader = self._reader
        if reader is not None and reader.is_alive() and reader is not threading.current_thread():
            reader.join(timeout=8.0)
        if reader is None or not reader.is_alive() or reader is threading.current_thread():
            self._close_capture()

    def isOpened(self) -> bool:
        with self._lock:
            capture = self._capture
            released = self._released
        return not released and capture is not None and capture.isOpened()


class CounterSession:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._settings = DoorSettings(counting=True)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._counter = DoorCounter()
        self._jpeg: bytes | None = None
        self._frames = _FrameServer()
        self._status = "idle"
        self._events: deque[tuple[str, int, str]] = deque(maxlen=12)
        self._history: deque[dict[str, int]] = deque(maxlen=180)
        self._stats = {"entered": 0, "exited": 0, "inside": 0, "visible": 0, "fps": 0.0}
        self._reset_requested = False
        self._boxes: list = []
        self._box_size = (0, 0)
        self._capture = None
        self._generation = 0
        self._source_label = ""
        self._latest_frame = None
        self._latest_seq = 0
        self._frame_lock = threading.Lock()
        self._mp = get_context("spawn")
        self._jobs = None
        self._results = None
        self._worker = None
        self._worker_stop = None
        self._feeder_stop = threading.Event()
        self._feeder: threading.Thread | None = None
        self._offer_lock = threading.Lock()
        self._pending_jobs: deque = deque()
        self._inflight: deque = deque()
        self._job_seq = 0
        self._stale_tokens: set[int] = set()
        self._stale_order: deque[int] = deque(maxlen=40)
        self._awaiting_result = False
        self._matched_frame = None
        self._matched_at = 0.0
        self._painted = None
        self._motion = HeadMotion()
        # Updated once per detection, not once per camera frame. A 15 fps
        # update made the crossing lock expire before the person had passed.
        self._walk = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=6, max_missing=18)
        self._walk_line: tuple | None = None
        self._reset_walk = False
        self._pending_heads: list[list[tuple]] = []
        self._batch_id: str | None = None
        self._worker_boot_lock = threading.Lock()
        self._worker_booting = False
        _register_session(self)

    def set_batch(self, batch_id: str | None) -> None:
        with self._lock:
            self._batch_id = batch_id

    def batch_id(self) -> str | None:
        with self._lock:
            return self._batch_id

    def update_settings(self, settings: DoorSettings) -> None:
        with self._lock:
            self._settings = settings

    def snapshot(self) -> Snapshot:
        with self._lock:
            jpeg = self._jpeg
            # Idle (Stop) stays blank. Any other state keeps the last picture.
            if jpeg is None and self._status != "idle":
                jpeg = _HELD_JPEG
            return Snapshot(
                jpeg=jpeg,
                frame_url=self._frames.url,
                entered=self._stats["entered"],
                exited=self._stats["exited"],
                inside=self._stats["inside"],
                visible=self._stats["visible"],
                fps=self._stats["fps"],
                status=self._status,
                source_label=self._source_label,
                events=list(self._events),
                history=list(self._history),
            )

    def _note_crossings(self, events) -> None:
        if not events:
            return
        stamp = clock.clock()
        with self._lock:
            batch_id = self._batch_id
            for event in events:
                direction = str(getattr(event, "direction", ""))
                if direction not in {"in", "out"}:
                    continue
                if direction == "in":
                    self._stats["entered"] += 1
                else:
                    self._stats["exited"] += 1
                self._events.appendleft((stamp, int(event.track_id), direction))
                if batch_id:
                    try:
                        from door_counter.batches import record_crossing

                        record_crossing(batch_id, direction, int(event.track_id))
                    except Exception:
                        pass
            entered = int(self._stats["entered"])
            exited = int(self._stats["exited"])
            self._stats["inside"] = max(0, entered - exited)
            self._history.append({"In": entered, "Out": exited})

    def reset_counts(self) -> None:
        with self._lock:
            self._reset_requested = True
            self._events.clear()
            self._history.clear()
            self._stats["entered"] = 0
            self._stats["exited"] = 0
            self._stats["inside"] = 0
            self._reset_walk = True

    def stop(self) -> bool:
        with self._lock:
            self._generation += 1
            self._stop.set()
            self._jpeg = None
            self._source_label = ""
            self._boxes = []
            self._status = "idle"
        self._release_capture()
        self._frames.shutdown()
        # A leftover YOLO process kept running after Stop and starved detection.
        try:
            self._stop_worker()
        except Exception:
            pass
        with self._frame_lock:
            self._latest_frame = None
            self._latest_seq = 0
        return True

    def forget_picture(self) -> None:
        """Drop the cached frame. Stop uses this so the view actually clears."""
        global _HELD_JPEG
        _HELD_JPEG = None
        with self._lock:
            self._jpeg = None

    def start(self, source: int | str) -> None:
        global _HELD_JPEG
        """Open this camera. Safe to call again — replaces the previous stream."""
        _stop_other_sessions(self)
        # A new address must never show the previous camera's last picture.
        _HELD_JPEG = None
        self._retire_reader()
        opened = preview_source(source)
        self._frames.shutdown()
        self._frames = _FrameServer()
        self._frames.ensure()
        with self._lock:
            kept = None
            self._counter.reset()
            self._reset_requested = False
            self._boxes = []
            self._box_size = (0, 0)
            self._events.clear()
            self._history.clear()
            self._stats = {"entered": 0, "exited": 0, "inside": 0, "visible": 0, "fps": 0.0}
            self._jpeg = kept
            self._source_label = public_address(opened)
            # A picture we already showed stays up. Only a first open says "opening".
            self._status = "opening camera" if kept is None else "running"
            self._settings = DoorSettings(
                orientation=self._settings.orientation,
                position=self._settings.position,
                inside=self._settings.inside,
                confidence=self._settings.confidence,
                model_name=self._settings.model_name or "yolo26s.pt",
                counting=True,
            )
            generation = self._generation
        stop_event = threading.Event()
        self._stop = stop_event
        with self._frame_lock:
            self._latest_frame = None
            self._latest_seq = 0
        # Camera first so Connect is never blocked by YOLO load.
        self._thread = threading.Thread(
            target=self._loop,
            args=(opened, generation, stop_event),
            name="door-camera",
            daemon=True,
        )
        self._thread.start()
        # Detector starts after the first picture so Connect is not fighting YOLO.

    def _retire_reader(self) -> None:
        self._generation += 1
        self._stop.set()
        self._release_capture()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.2)
        self._thread = None

    def _release_capture(self) -> None:
        with self._lock:
            capture = self._capture
            self._capture = None
        if capture is not None:
            threading.Thread(target=capture.release, name="door-release", daemon=True).start()

    def _ensure_worker(self) -> None:
        """Start YOLO in another process from a plain thread (not Streamlit's)."""
        if self._stop.is_set() or self._status == "idle":
            return
        if self._worker is not None and self._worker.is_alive():
            return
        with self._worker_boot_lock:
            if self._worker is not None and self._worker.is_alive():
                return
            if self._worker_booting:
                return
            self._worker_booting = True
        try:
            if self._stop.is_set() or self._status == "idle":
                return
            import importlib

            worker = importlib.import_module("door_counter.worker")
            jobs = self._mp.Queue(1)
            results = self._mp.Queue(8)
            stop = self._mp.Event()
            process = self._mp.Process(
                target=worker.run,
                args=(jobs, results, stop),
                name="door-detector",
                daemon=True,
            )
            self._jobs = jobs
            self._results = results
            self._worker_stop = stop
            self._worker = process
            try:
                _reap_old_detector()
                process.start()
                _reap_old_detector(process.pid)
                _track_worker(process.pid)
                _kill_tracked_workers(process.pid)
            except Exception as exc:
                self._worker = None
                self._worker_stop = None
                self._jobs = None
                self._results = None
                with self._lock:
                    if self._status == "running":
                        self._status = f"Detector failed to start: {exc}"
                return
            self._feeder_stop = threading.Event()
            self._feeder = threading.Thread(target=self._feed_jobs, name="door-feed", daemon=True)
            self._feeder.start()
        finally:
            with self._worker_boot_lock:
                self._worker_booting = False

    def _request_worker(self) -> None:
        """Never block the live camera loop on Process.start()."""
        worker = self._worker
        if worker is not None and worker.is_alive():
            return
        with self._worker_boot_lock:
            if self._worker_booting:
                return
        threading.Thread(
            target=self._ensure_worker,
            name="door-detector-boot",
            daemon=True,
        ).start()

    def _stop_worker(self) -> None:
        self._feeder_stop.set()
        feeder = self._feeder
        if feeder is not None and feeder.is_alive():
            feeder.join(timeout=1.0)
        self._feeder = None
        with self._offer_lock:
            self._pending_jobs.clear()
        with self._lock:
            self._inflight.clear()
            self._awaiting_result = False
            self._matched_frame = None
            self._matched_at = 0.0
            self._painted = None
        if self._worker_stop is not None:
            self._worker_stop.set()
        if self._jobs is not None:
            try:
                self._jobs.put_nowait(None)
            except Full:
                pass
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=0.8)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=0.5)
                if worker.is_alive():
                    try:
                        worker.kill()
                    except Exception:
                        pass
        for queue in (self._jobs, self._results):
            if queue is not None:
                try:
                    queue.close()
                except Exception:
                    pass
        self._worker = None
        self._worker_stop = None
        self._jobs = None
        self._results = None

    def _keep_detect_frame(self, frame):
        """Shrink once. The picture and the detector share that smaller frame."""
        if frame is None:
            return None
        fitted = fit_frame(frame)
        if self._feeder_stop.is_set():
            return fitted
        with self._offer_lock:
            # A separate copy so painting the live view cannot change the
            # picture the detector is still reading.
            self._pending_jobs.append(fitted.copy())
            # One fresh frame. A backlog paints the box after the person is gone.
            thin_pending(self._pending_jobs, 1)
        return fitted

    def _feed_jobs(self) -> None:
        while not self._feeder_stop.is_set():
            worker = self._worker
            if worker is None or not worker.is_alive():
                with self._lock:
                    self._awaiting_result = False
                    self._inflight.clear()
            with self._lock:
                waiting = self._awaiting_result
                # A lost result used to freeze detection for the rest of the visit.
                if waiting and self._inflight:
                    started = float(self._inflight[0][1])
                    # This CPU often takes a second and a half. Retiring the
                    # frame sooner dropped the person who was still in it.
                    if time.perf_counter() - started > 2.5:
                        self._awaiting_result = False
                        for queued in self._inflight:
                            if len(queued) > 2:
                                _ignore_token(self._stale_tokens, self._stale_order, int(queued[2]))
                        self._inflight.clear()
                        waiting = False
            with self._offer_lock:
                if waiting or not self._pending_jobs:
                    frame = None
                else:
                    frame = self._pending_jobs.pop()
                    self._pending_jobs.clear()
            jobs = self._jobs
            if frame is None or jobs is None:
                if frame is not None:
                    with self._offer_lock:
                        self._pending_jobs.append(frame)
                        thin_pending(self._pending_jobs, 1)
                time.sleep(0.01)
                continue
            with self._lock:
                settings = self._settings
                reset = self._reset_requested
                if reset:
                    self._reset_requested = False
            with self._lock:
                self._job_seq += 1
                token = self._job_seq
            packed = (
                frame,
                (
                    settings.orientation,
                    float(settings.position),
                    settings.inside,
                    float(settings.confidence),
                    settings.model_name or "yolo26s.pt",
                    True,
                ),
                reset,
                token,
            )
            seen_at = time.perf_counter()
            with self._lock:
                self._awaiting_result = True
                self._inflight.append((frame, seen_at, token))
            try:
                jobs.put(packed, timeout=0.2)
            except Full:
                with self._lock:
                    if self._inflight and self._inflight[-1][0] is frame:
                        self._inflight.pop()
                    if not self._inflight:
                        self._awaiting_result = False
                    if reset:
                        self._reset_requested = True
                with self._offer_lock:
                    self._pending_jobs.append(frame)
                    thin_pending(self._pending_jobs, 1)
                time.sleep(0.01)

    def _take_results(self) -> None:
        results = self._results
        if results is None:
            return
        batch = []
        while True:
            try:
                batch.append(results.get_nowait())
            except Empty:
                break
        if not batch:
            return
        with self._lock:
            for found in batch:
                if not isinstance(found, dict):
                    continue
                token = found.get("token")
                late = isinstance(token, int) and token in self._stale_tokens
                if late:
                    self._stale_tokens.discard(token)
                    queued = None
                else:
                    queued = _matched_job(token, self._inflight, self._stale_tokens)
                    if queued is None and isinstance(token, int):
                        # The frame was already retired. Keep the head for the
                        # count and do not draw it on the new picture.
                        late = True
                    elif queued is None:
                        continue
                if not self._inflight:
                    self._awaiting_result = False
                if found.get("error"):
                    # Keep the live picture; surface detector trouble once.
                    self._status = f"Detector: {found['error']}"
                    continue
                source = queued[0] if queued is not None else None
                seen_at = queued[1] if queued is not None else None
                self._boxes = found.get("boxes") or []
                self._box_size = found.get("size") or (0, 0)
                # The count is taken from the head as it moves, not from this
                # process's own total. A detector restart used to reset that
                # total and wipe the sheet.
                heads: list[tuple] = []
                arrived = time.perf_counter()
                age = 0.0 if seen_at is None else arrived - float(seen_at)
                # The detector on this CPU is slower than a camera frame.
                # A head that took a couple of seconds is still this person.
                show = late or (queued is not None and age <= 2.0 and source is not None)
                count = late or age <= 2.5
                for item in self._boxes:
                    if not isinstance(item, (tuple, list)) or len(item) < 8:
                        continue
                    hx = float(item[6])
                    hy = float(item[7])
                    fx = float(item[9]) if len(item) > 10 else hx
                    fy = float(item[10]) if len(item) > 10 else hy
                    if show:
                        self._motion.observe(
                            int(item[0]),
                            hx,
                            hy,
                            arrived,
                            (
                                float(item[1]),
                                float(item[2]),
                                float(item[3]),
                                float(item[4]),
                                float(item[5]),
                            ),
                        )
                    if count:
                        cx, cy = crossing_point(hx, hy, fx, fy)
                        heads.append((int(item[0]), fx, fy, hx, hy, cx, cy))
                self._pending_heads.append(heads)
                if len(self._pending_heads) > 8:
                    self._pending_heads = self._pending_heads[-8:]
                if source is not None and self._boxes:
                    # Remember when the head was seen. The live frame keeps
                    # moving; the ring is drawn on it only while this is fresh.
                    self._matched_at = time.perf_counter()
                elif source is not None:
                    self._boxes = []
                    self._matched_frame = None
                    self._matched_at = 0.0
                    self._painted = None

    def _loop(self, source: int | str, generation: int, stop_event: threading.Event) -> None:
        live = isinstance(source, int) or (
            isinstance(source, str)
            and source.lower().startswith(("rtsp://", "rtsps://", "http://", "https://"))
        )
        try:
            while not stop_event.is_set() and self._generation == generation:
                again = self._stream(source, live, generation, stop_event)
                if not again or stop_event.is_set() or self._generation != generation:
                    break
                time.sleep(0.5)
        except Exception as exc:
            if self._generation == generation:
                with self._lock:
                    self._status = str(exc)

    def _stream(
        self,
        source: int | str,
        live: bool,
        generation: int,
        stop_event: threading.Event,
    ) -> bool:
        global _HELD_JPEG
        if stop_event.is_set() or self._generation != generation:
            return False
        with self._lock:
            if self._generation != generation:
                return False
            # Keep "running" once a frame exists so the page does not swap
            # the picture for the opening banner.
            if self._jpeg is None and _HELD_JPEG is None:
                self._status = "opening camera"
        raw = open_capture(source)
        with self._offer_lock:
            self._pending_jobs.clear()
        with self._lock:
            self._inflight.clear()
            self._awaiting_result = False
            self._matched_frame = None
            self._matched_at = 0.0
            self._painted = None
        capture = _ReleasableCapture(raw, on_frame=self._keep_detect_frame)
        if stop_event.is_set() or self._generation != generation:
            capture.release()
            return False
        if not capture.isOpened():
            capture.release()
            with self._lock:
                if self._generation != generation:
                    return False
                if self._jpeg is not None or _HELD_JPEG is not None:
                    self._status = "Reconnecting to the camera."
                    return True
                shown = public_address(source) if isinstance(source, str) else "this camera"
                self._status = f"Could not open {shown}. Check the address, then press Connect again."
            return False

        with self._lock:
            if self._generation != generation:
                capture.release()
                return False
            self._capture = capture
            if self._jpeg is None and _HELD_JPEG is None:
                self._status = "opening camera"

        shown_at = time.perf_counter()
        opened_at = shown_at
        frames = 0
        miss_started = 0.0
        got_frame = False
        frame_seq = -1
        while not stop_event.is_set() and self._generation == generation:
            try:
                ok, frame, frame_seq = capture.read(timeout=0.25, last_seq=frame_seq)
            except cv2.error:
                ok, frame = False, None
            if self._generation != generation or stop_event.is_set():
                break
            if not ok or frame is None:
                if not live:
                    with self._lock:
                        if self._generation == generation:
                            self._status = "finished"
                    break
                if miss_started <= 0:
                    miss_started = time.perf_counter()
                waited = time.perf_counter() - miss_started
                if not got_frame and (time.perf_counter() - opened_at) > 8.0:
                    with self._lock:
                        keep = self._generation == generation and (
                            self._jpeg is not None or _HELD_JPEG is not None
                        )
                        if self._generation == generation and not keep:
                            shown = public_address(source) if isinstance(source, str) else "this camera"
                            self._status = (
                                f"Connected to {shown} but no picture arrived. "
                                "Check channel/subtype, then press Connect again."
                            )
                    capture.release()
                    with self._lock:
                        if self._capture is capture:
                            self._capture = None
                    return keep
                # Reopen once the camera has been quiet for a few seconds.
                # A short hiccup used to tear the RTSP session down and the
                # view flipped to "Opening…". Leaving a dead socket open is
                # what froze the picture on the last frame.
                if not capture.isOpened() or (got_frame and waited >= 4.0):
                    break
                continue

            miss_started = 0.0
            got_frame = True
            fitted = fit_frame(frame)
            with self._frame_lock:
                self._latest_frame = fitted
                self._latest_seq += 1

            # Detector process can die under load; reboot off-thread so RTSP stays live.
            # Frames for YOLO are queued in the reader. This loop only paints.
            self._request_worker()
            self._take_results()

            now = time.perf_counter()
            with self._lock:
                settings = self._settings
                if self._reset_walk:
                    self._reset_walk = False
                    self._motion = HeadMotion()
                    self._walk.reset()
                    self._walk_line = None
                    self._pending_heads = []
                batches = self._pending_heads
                self._pending_heads = []
            followed = self._motion.where(now, keep=1.0)
            height, width = fitted.shape[:2]
            line = door_line(width, height, settings.orientation, settings.position)
            sign = inside_sign(settings.orientation, settings.inside)
            line_key = (
                settings.orientation,
                round(float(settings.position), 3),
                settings.inside,
                width,
                height,
            )
            if line_key != self._walk_line:
                self._walk.retarget()
                self._walk_line = line_key
            # One count step per detection. Repeating the same head on every
            # camera frame walked the point off the skull and across the line.
            if settings.counting:
                for heads in batches:
                    crossings = self._walk.update(heads, line, sign)
                    self._note_crossings(crossings)
            styled = []
            for item in followed:
                direction = self._walk.direction_for(int(item[0]), line, sign)
                styled.append((*item, direction))
            with self._lock:
                entered = self._stats["entered"]
                exited = self._stats["exited"]
                self._stats["visible"] = len(followed)
            # The bracket leads the skull by this head's own speed. The count
            # above used the detected point, not this short slide.
            image = self._counter.overlay(
                fitted,
                settings,
                styled,
                (width, height),
                entered,
                exited,
            )
            # Encode every new camera frame. Skipping a repeated array object
            # left the browser on the first picture while counts kept moving.
            # Slightly lighter JPEG keeps the live view ahead of RTSP backlog.
            ok_jpg, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 40])
            if not ok_jpg:
                continue
            payload = encoded.tobytes()
            self._frames.update(payload)
            frames += 1
            now = time.perf_counter()
            display_fps = None
            if now - shown_at >= 1.0:
                display_fps = frames / (now - shown_at)
                frames = 0
                shown_at = now
            with self._lock:
                if self._generation != generation:
                    break
                _HELD_JPEG = payload
                self._jpeg = payload
                self._painted = image
                self._status = "running"
                if display_fps is not None:
                    self._stats["fps"] = display_fps

        with self._lock:
            if self._capture is capture:
                self._capture = None
        capture.release()
        if live and got_frame and not stop_event.is_set():
            with self._lock:
                if self._generation == generation:
                    self._status = "Reconnecting to the camera."
        return (
            live
            and not stop_event.is_set()
            and self._generation == generation
            and self._status != "finished"
        )
