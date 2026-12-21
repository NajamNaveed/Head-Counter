"""Video sources: a bundled walking clip, a file, or a webcam."""

from __future__ import annotations

from pathlib import Path
import ssl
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


def public_address(source: int | str) -> str:
    """Camera address safe to show. The password is left out."""
    if isinstance(source, int):
        return f"Camera {source + 1}"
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
