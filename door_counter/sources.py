"""Video sources: a camera, a webcam, or a recorded clip played as a demo."""

from __future__ import annotations

import os
from pathlib import Path
import ssl
import threading
import time
import urllib.request
from urllib.parse import urlsplit, urlunsplit

import certifi

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
SAMPLE_PATH = ASSETS / "people-crossing.mp4"
SAMPLE_URL = (
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/solutions_ci_demo.mp4"
)

_certificates_ready = False


def use_os_certificates() -> None:
    """Use the Windows certificate store. This machine rejects the default bundle."""
    global _certificates_ready
    if _certificates_ready:
        return
    try:
        import truststore

        truststore.inject_into_ssl()
        _certificates_ready = True
    except Exception:
        return


CLIP_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
DEMO_LABEL = "Demo clip"


def clip_path(source: object) -> Path | None:
    """The recorded clip a source points to, or None for a camera.

    A demo is a clip typed where the camera address goes: data/demo/walk.mp4, a full
    path, or file:///... It must be a video file that exists. Camera addresses
    (rtsp://, http://) and webcam numbers are never mistaken for one.
    """
    if not isinstance(source, str):
        return None
    text = source.strip().strip('"').strip("'")
    lowered = text.lower()
    if lowered.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return None
    if lowered.startswith("file:///"):
        text = text[8:] if os.name == "nt" else text[7:]
    if Path(text).suffix.lower() not in CLIP_SUFFIXES:
        return None
    candidate = Path(text)
    for path in (candidate, ROOT / candidate):
        if path.is_file():
            return path.resolve()
    return None


class ClipCapture:
    """A recorded clip that behaves like a camera: it plays at its own speed, round and round.

    A plain file would be read as fast as the computer can decode it. This waits between
    pictures so the console sees the clip at the clip's own frame rate, like a live view.
    Set DOOR_DEMO_LOOP=0 to play it once.
    """

    def __init__(self, path: Path, loop: bool | None = None) -> None:
        import cv2

        self._cv2 = cv2
        self.path = path
        self._capture = cv2.VideoCapture(str(path))
        fps = self._capture.get(cv2.CAP_PROP_FPS) or 25.0
        self._period = 1.0 / min(60.0, max(5.0, fps))
        self._loop = (os.environ.get("DOOR_DEMO_LOOP", "1").strip().lower() not in {"0", "false", "no", "off"}) if loop is None else loop
        self._due: float | None = None
        self._lock = threading.Lock()

    def isOpened(self) -> bool:  # noqa: N802 - the name OpenCV uses
        return self._capture.isOpened()

    def read(self):
        now = time.perf_counter()
        if self._due is None or now - self._due > 0.5:
            self._due = now
        wait = self._due - now
        if wait > 0:
            time.sleep(wait)
        self._due += self._period
        with self._lock:
            ok, frame = self._capture.read()
            if not ok and self._loop:
                self._capture.set(self._cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._capture.read()
        return ok, frame

    def get(self, prop: int) -> float:
        return self._capture.get(prop)

    def set(self, prop: int, value: float) -> bool:
        return False  # a clip has no buffer to shrink

    def release(self) -> None:
        with self._lock:
            self._capture.release()


def public_address(source: int | str) -> str:
    """Camera address safe to show. The password is left out."""
    if isinstance(source, int):
        return f"Camera {source + 1}"
    clip = clip_path(source)
    if clip is not None:
        return f"{DEMO_LABEL}: {clip.name}"
    parts = urlsplit(source)
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path, parts.query, ""))


def preview_source(source: int | str) -> int | str:
    """Normalize a typed camera address without changing a complete one.

    A common paste mistake is ``/cam/realmon`` without ``itor`` or without
    ``channel`` / ``subtype``. That returns RTSP 404 and a black live view.
    Complete Dahua links are left unchanged, including the channel number.
    """
    if not isinstance(source, str):
        return source
    cleaned = source.strip()
    if "/cam/realmon" in cleaned and "/cam/realmonitor" not in cleaned:
        cleaned = cleaned.replace("/cam/realmon", "/cam/realmonitor")
    if "/cam/realmonitor" in cleaned and "channel=" not in cleaned.lower():
        joiner = "&" if "?" in cleaned else "?"
        # Door camera on this site is channel 2; channel 1 often opens empty.
        cleaned = f"{cleaned}{joiner}channel=2&subtype=0"
    elif "/cam/realmonitor" in cleaned and "subtype=" not in cleaned.lower():
        cleaned = f"{cleaned}&subtype=0"
    return cleaned


def open_capture(source: int | str):
    """Open a local camera or a network stream.

    Dahua recorders answer on RTSP over TCP. The default UDP path often
    dies on Windows, and a missing channel comes back as a fast refusal.
    """
    import os

    import cv2

    if isinstance(source, int):
        capture = cv2.VideoCapture(source, _local_backend())
        if capture.isOpened():
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return capture

    clip = clip_path(source)
    if clip is not None:
        return ClipCapture(clip)

    # Keep the live view near real time — no ffmpeg reordering buffer.
    # Timeouts are microseconds. This OpenCV build uses FFmpeg 7, which
    # honors "timeout" on RTSP. "stimeout" is the older name. Without a
    # socket timeout a dropped camera blocks inside read() and the picture
    # stays on the last frame.
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
        "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|"
        "max_delay;0|reorder_queue_size;0|probesize;32768|analyzeduration;0|"
        "timeout;3000000|stimeout;3000000|rw_timeout;3000000"
    )
    capture = cv2.VideoCapture()
    capture.open(
        source,
        cv2.CAP_FFMPEG,
        [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
            5000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC,
            3000,
        ],
    )
    if capture.isOpened():
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def _local_backend() -> int:
    """DirectShow exists only on Windows."""
    import os

    import cv2

    return cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY


def list_cameras(limit: int = 5) -> list[int]:
    """Return indexes of cameras this computer can open."""
    import cv2

    found: list[int] = []
    for index in range(limit):
        capture = cv2.VideoCapture(index, _local_backend())
        opened = capture.isOpened()
        capture.release()
        if opened:
            found.append(index)
    return found


def ensure_sample(path: Path = SAMPLE_PATH, url: str = SAMPLE_URL) -> Path:
    use_os_certificates()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size > 10_000:
        return path
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, context=context) as response, path.open("wb") as handle:
        handle.write(response.read())
    return path
