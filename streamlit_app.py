"""Live doorway people counter."""

from __future__ import annotations

from html import escape
import base64
from functools import lru_cache
from pathlib import Path
from multiprocessing import current_process
import threading
import time

import streamlit as st

from door_counter import clock
from door_counter.batches import (
    active_batch,
    close_batch,
    create_batch,
    ensure_loaded,
    list_batches,
    load_batch,
    open_batch,
)
from door_counter.db import (
    check_login,
    ensure_schema,
    load_active_camera,
    save_active_camera,
)
from door_counter.engine import DoorSettings, resolve_model_path
from door_counter.session import CounterSession, running_session
from door_counter.slip import render_slip, write_slip
from door_counter.sources import list_cameras, preview_source, public_address

OPENVINO_MODEL = "yolo26s_openvino_model"
OPENVINO_LABEL = "YOLO26 Small (OpenVINO, faster)"


def openvino_ready() -> bool:
    """True once the exported folder is in models/, so the choice never falls back unseen."""
    return resolve_model_path(OPENVINO_MODEL).name == OPENVINO_MODEL

_SESSION_BUILD = 43


def _saved_camera_url() -> str:
    """Local door address lives in gitignored secrets. Source keeps a placeholder."""
    fallback = "rtsp://user:password@CAMERA-IP:554/cam/realmonitor?channel=2&subtype=0"
    try:
        saved = str(st.secrets["camera_url"]).strip()
    except Exception:
        return fallback
    return saved or fallback


def _retire_session(previous: CounterSession | None) -> None:
    """Stop an old session off the Streamlit request thread so Connect cannot freeze."""
    if previous is None:
        return

    def _run() -> None:
        try:
            previous.stop()
        except Exception:
            pass
        try:
            previous._stop_worker()
        except Exception:
            pass

    threading.Thread(target=_run, name="door-retire", daemon=True).start()


def _choice(value: str | None, fallback: str) -> str:
    return value if value else fallback


@st.dialog("Count slip", width="large")
def _show_slip(batch_id: str) -> None:
    """Show the slip in the browser the person is using.

    The old button asked the *server* to open a browser window. On Docker, or
    on any machine other than the one being looked at, that opens nothing, and
    the page still said "opened". Here the slip is drawn on the page itself,
    with a download as the way to keep or print a copy.
    """
    chosen = load_batch(batch_id)
    if chosen is None:
        st.error("That sheet could not be opened.")
        return
    page = render_slip(chosen)
    try:
        write_slip(chosen)  # keeps a copy in data/slips, as before
    except OSError:
        pass
    st.download_button(
        "Download slip",
        data=page,
        file_name=f"{chosen.id}.html",
        mime="text/html",
        icon=":material/download:",
        on_click="ignore",
        key="slip_download",
    )
    st.iframe(page, height=720)


@st.dialog("Clear the live count?")
def _confirm_reset() -> None:
    st.write(
        "This sets In, Out and Inside back to 0 on this screen and clears the recent "
        "crossings list. Saved batches and slips are not deleted."
    )
    keep, go = st.columns(2)
    if keep.button("Cancel", width="stretch", key="reset_cancel"):
        st.rerun()
    if go.button("Clear count", type="primary", width="stretch", key="reset_go"):
        _session().reset_counts()
        st.rerun(scope="app")


@st.dialog("Close this batch?")
def _confirm_close() -> None:
    current = active_batch()
    if current is None:
        st.info("There is no open batch.")
        return
    st.write(
        f"**{current.name}** will be marked closed with {current.entered} in and {current.exited} out. "
        "You can still print its slip, and you can open it again later."
    )
    keep, go = st.columns(2)
    if keep.button("Cancel", width="stretch", key="close_cancel"):
        st.rerun()
    if go.button("Close batch", type="primary", width="stretch", key="close_go"):
        close_batch(current.id)
        _session().set_batch(None)
        st.rerun(scope="app")


_CAMERA_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
html, body { margin: 0; height: 100%; background: #0F172A; }
img { width: 100%; height: 100%; object-fit: contain; display: block; background: #0F172A; }
</style>
</head>
<body>
<img id="cam" alt="Live camera">
<script>
const shown = document.getElementById("cam");
let busy = false;
function tick() {
  if (busy) { setTimeout(tick, 80); return; }
  busy = true;
  const next = new Image();
  next.onload = function () {
    if (next.naturalWidth < 32 || next.naturalHeight < 32) {
      busy = false;
      setTimeout(tick, 200);
      return;
    }
    shown.src = next.src;
    busy = false;
    setTimeout(tick, 16);
  };
  next.onerror = function () {
    busy = false;
    setTimeout(tick, 250);
  };
  next.src = "__ROOT__live.jpg?t=" + Date.now();
}
tick();
</script>
</body>
</html>
"""


def _camera_html(base: str) -> str:
    root = base if base.endswith("/") else base + "/"
    return _CAMERA_HTML.replace("__ROOT__", root)


def _session() -> CounterSession:
    shared = running_session()
    live = st.session_state.get("session")
    if shared is not None and shared is not live:
        # A second browser tab used to open a second model and a second
        # camera. That stalled both, so a person walked through unseen.
        st.session_state.session = shared
        return shared
    if isinstance(live, CounterSession) and type(live) is CounterSession:
        return live
    # A script reload builds a new class. Keep a camera that is already open
    # so the picture is not torn down just because the file was saved.
    if (
        live is not None
        and type(live).__name__ == "CounterSession"
        and getattr(live, "_status", "") not in {"", "idle"}
    ):
        return live
    if live is not None:
        try:
            live.stop()
        except Exception:
            pass
    fresh = CounterSession()
    st.session_state.session = fresh
    return fresh


_LOGO_FILE = Path(__file__).resolve().parent / "branding" / "digitalsofts-logo.png"


@lru_cache(maxsize=1)
def _logo_data() -> str:
    try:
        return base64.b64encode(_LOGO_FILE.read_bytes()).decode("ascii")
    except OSError:
        return ""


def _logo_html(width: int) -> str:
    data = _logo_data()
    if not data:
        return '<p class="ds-wordmark">DigitalSofts</p>'
    return f'<img class="ds-logo" alt="DigitalSofts (Private Limited)" width="{width}" src="data:image/png;base64,{data}">'


_THEME_CSS = """
<style>
:root {
    --ink: #423F40;
    --ink-soft: #6B6869;
    --line: #DCDFE3;
    --page: #F3F4F6;
    --orange: #F79633;
    --orange-deep: #D9730D;
    --orange-dark: #B85F08;
    --in: #1E7B45;
    --out: #BE3A2C;
}
html, body, .stApp, [data-testid="stSidebar"], button, input, textarea, select {
    font-family: "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
}
.stApp { background: var(--page); color: var(--ink); }
.stApp::before {
    content: "";
    position: fixed;
    top: 0; left: 0; right: 0;
    height: 4px;
    background: var(--orange);
    z-index: 1000001;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1560px; }
[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarContent"] { padding-top: 0; }
[data-testid="stSidebarHeader"] { height: 2.4rem; min-height: 0; padding-top: 0.4rem; padding-bottom: 0; }

.ds-logo { display: block; height: auto; max-width: 100%; }
.ds-wordmark { margin: 0; font-size: 22px; font-weight: 700; color: var(--ink); }
.ds-rule { height: 1px; background: var(--line); margin: 0.9rem 0 1rem; border: 0; }

.dhc-title h1 { margin: 0; font-size: 24px; font-weight: 600; color: var(--ink); letter-spacing: 0; }
.dhc-title p { margin: 4px 0 14px; color: var(--ink-soft); font-size: 14px; }

.st-key-login_card, .st-key-camera_card, .st-key-live_card {
    background: #FFFFFF !important;
    border-color: var(--line) !important;
    border-radius: 4px !important;
    box-shadow: none !important;
}

.dhc-board { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 0 0 12px; }
.dhc-count {
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-left: 4px solid #9A9798;
    border-radius: 3px;
    padding: 11px 14px 10px;
}
.dhc-count.in { border-left-color: var(--in); }
.dhc-count.out { border-left-color: var(--out); }
.dhc-count.here { border-left-color: var(--orange); }
.dhc-count span { display: block; font-size: 12px; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: var(--ink-soft); }
.dhc-count strong { display: block; margin: 2px 0 1px; font-size: 34px; line-height: 1.1; font-weight: 600; color: var(--ink); font-variant-numeric: tabular-nums; }
.dhc-count.in strong { color: var(--in); }
.dhc-count.out strong { color: var(--out); }
.dhc-count em { font-style: normal; font-size: 12.5px; color: var(--ink-soft); }

.dhc-statusrow { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin: 0 0 4px; }
.dhc-state { display: inline-flex; align-items: center; gap: 8px; font-weight: 600; color: var(--ink); }
.dhc-dot { width: 10px; height: 10px; border-radius: 50%; background: #9A9798; display: inline-block; }
.dhc-dot.on { background: var(--in); }
.dhc-dot.warn { background: #E0A106; }
.dhc-dot.bad { background: var(--out); }
.dhc-now { color: var(--ink-soft); font-size: 13px; font-variant-numeric: tabular-nums; }
.dhc-now b { color: var(--ink); font-weight: 600; }
.dhc-sub { margin: 0.8rem 0 0.25rem; color: var(--ink-soft); font-size: 12px; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; }
.dhc-table { width: 100%; border-collapse: collapse; font-size: 14px; font-variant-numeric: tabular-nums; }
.dhc-table th { text-align: left; font-size: 12px; font-weight: 600; color: var(--ink-soft); padding: 4px 0; border-bottom: 1px solid var(--line); }
.dhc-table td { padding: 6px 0; border-bottom: 1px solid #EEF0F2; color: var(--ink); }
.dhc-table td.in { color: var(--in); font-weight: 600; }
.dhc-table td.out { color: var(--out); font-weight: 600; }
.dhc-table th:last-child, .dhc-table td:last-child { text-align: right; }
.dhc-meta { margin: 0.8rem 0 0; color: var(--ink-soft); font-size: 12.5px; line-height: 1.6; }
.dhc-meta b { color: var(--ink); font-weight: 600; }

[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
    background: var(--orange-deep);
    border: 1px solid var(--orange-deep);
    color: #FFFFFF;
    border-radius: 3px;
    box-shadow: none;
    font-weight: 600;
    font-size: 13px;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {
    background: var(--orange-dark);
    border-color: var(--orange-dark);
    color: #FFFFFF;
}
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-secondaryFormSubmit"] {
    background: #FFFFFF;
    border: 1px solid #B9BEC5;
    color: var(--ink);
    border-radius: 3px;
    box-shadow: none;
    font-weight: 600;
    font-size: 13px;
    letter-spacing: 0.03em;
}
[data-testid="stBaseButton-secondary"]:hover { border-color: var(--orange-deep); color: var(--orange-dark); }
[data-testid="stSidebar"] [data-testid="stExpander"] { margin-bottom: 0.45rem; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary { font-weight: 600; font-size: 14px; }

/* The wrapper must follow the iframe, or the picture spills out of its card. */
iframe[data-testid="stIFrame"],
div[data-testid="stElementContainer"]:has(> iframe[data-testid="stIFrame"]) {
    height: clamp(340px, calc(100vh - 12.5rem), 880px) !important;
}
iframe[data-testid="stIFrame"] { border-radius: 3px; }

@media (max-width: 900px) {
    iframe[data-testid="stIFrame"],
    div[data-testid="stElementContainer"]:has(> iframe[data-testid="stIFrame"]) {
        height: clamp(260px, 50vh, 520px) !important;
    }
    .dhc-count strong { font-size: 28px; }
}
</style>
"""
_CONSOLE_CSS = _THEME_CSS
_APP_CSS = _THEME_CSS


def _usable_network(url: str) -> bool:
    lowered = (url or "").strip().lower()
    if not lowered.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return False
    if "camera-ip" in lowered or "user:password@" in lowered:
        return False
    return True


def _bind_saved_camera() -> None:
    """Use the camera last connected, then the saved door address."""
    if st.session_state.get("camera_bound"):
        return
    st.session_state.setdefault("camera_kind", "Network")
    saved = load_active_camera()
    if saved is None:
        try:
            url = str(st.secrets["camera_url"]).strip()
        except Exception:
            url = ""
        if _usable_network(url):
            save_active_camera("network", url)
            saved = ("network", url)
    if saved is None:
        st.session_state.setdefault("camera_url", _saved_camera_url())
        st.session_state.camera_bound = True
        return
    kind, address = saved
    if kind == "local":
        st.session_state.camera_kind = "This computer"
        try:
            st.session_state.camera_index = int(address)
        except ValueError:
            st.session_state.camera_index = 0
    else:
        st.session_state.camera_kind = "Network"
        st.session_state.camera_url = address
    st.session_state.camera_bound = True


def _remember_camera(source: int | str) -> None:
    try:
        if isinstance(source, int):
            save_active_camera("local", str(source), "This computer")
        else:
            save_active_camera("network", str(source), "Door camera")
    except Exception:
        return


def _login_screen() -> None:
    st.html(_THEME_CSS + '<div style="height:7vh"></div>')
    _left, mid, _right = st.columns([1, 0.8, 1], vertical_alignment="top")
    with mid:
        with st.container(border=True, key="login_card"):
            st.html(_logo_html(210) + '<hr class="ds-rule">')
            st.html('<div class="dhc-title"><h1>Door counter</h1><p>Sign in to continue.</p></div>')
            with st.form("sign_in", border=False):
                st.text_input("Username", key="login_user", autocomplete="username")
                st.text_input("Password", type="password", key="login_pass", autocomplete="current-password")
                submitted = st.form_submit_button(
                    "Sign in",
                    type="primary",
                    width="stretch",
                )
            if submitted:
                try:
                    ok = check_login(
                        str(st.session_state.get("login_user") or "").strip(),
                        str(st.session_state.get("login_pass") or ""),
                    )
                except Exception:
                    st.error("The console database is not open yet.", title="Database")
                    return
                if ok:
                    st.session_state.signed_in = True
                    st.rerun()
                st.error("That username or password is not valid.", title="Sign in")


def _run_app() -> None:
    st.set_page_config(
        page_title="Digital Head Counter",
        page_icon=":material/sensor_door:",
        layout="wide",
        initial_sidebar_state="auto",
    )
    try:
        ensure_schema()
        ensure_loaded()
    except Exception:
        _login_screen()
        st.error("The console database is not open yet. Refresh in a moment.", title="Database")
        return
    if not st.session_state.get("signed_in"):
        _login_screen()
        return

    st.session_state.setdefault("counting", False)
    st.session_state.setdefault("camera_indexes", [0])
    st.session_state.setdefault("start_error", "")
    st.session_state.setdefault("batch_name_input", "")
    st.session_state.setdefault("batch_pick", "")
    st.session_state.setdefault("awaiting_camera", False)
    st.session_state.setdefault("connect_started_at", 0.0)
    st.session_state.setdefault("viewer_url", "")

    if st.session_state.get("session_build") != _SESSION_BUILD:
        previous = st.session_state.get("session")
        running = (
            isinstance(previous, CounterSession)
            and type(previous) is CounterSession
            and getattr(previous, "_status", "") == "running"
        )
        if running:
            st.session_state.session = previous
            st.session_state.counting = True
        else:
            if previous is not None:
                try:
                    previous.stop()
                except Exception:
                    pass
            st.session_state.session = CounterSession()
            st.session_state.start_error = ""
            st.session_state.counting = False
        st.session_state.session_build = _SESSION_BUILD

    session = _session()
    if getattr(session, "_status", "") == "running":
        st.session_state.counting = True
    live_sheet = active_batch()
    if live_sheet is not None:
        session.set_batch(live_sheet.id)
    elif session.batch_id():
        # Closed elsewhere — stop attributing counts to a dead sheet.
        session.set_batch(None)

    def current_settings() -> DoorSettings:
        line_dir = _choice(st.session_state.get("line_dir"), "Across")
        inside_choice = _choice(
            st.session_state.get("inside_horizontal" if line_dir == "Across" else "inside_vertical"),
            "Above" if line_dir == "Across" else "Right",
        )
        orientation = "vertical" if line_dir == "Down" else "horizontal"
        inside = inside_choice.lower()
        if orientation == "horizontal" and inside not in {"below", "above"}:
            inside = "above"
        if orientation == "vertical" and inside not in {"left", "right"}:
            inside = "right"
        model_label = st.session_state.get("model_label") or "YOLO26 Small"
        confidence = float(st.session_state.get("confidence") or 0.30)
        position = float(st.session_state.get("line_position") or 0.47)
        return DoorSettings(
            orientation=orientation,
            position=min(0.85, max(0.15, position)),
            inside=inside,
            confidence=min(0.9, max(0.1, confidence)),
            model_name=(
                "yolo26m.pt"
                if model_label == "YOLO26 Medium"
                else "yolo26n.pt"
                if model_label == "YOLO26 Nano"
                else OPENVINO_MODEL
                if model_label == OPENVINO_LABEL
                else "yolo26s.pt"
            ),
            counting=True,
        )

    def connect_camera() -> bool:
        st.session_state.start_error = ""
        kind = _choice(st.session_state.get("camera_kind"), "Network")
        url = str(st.session_state.get("camera_url") or "").strip()
        network = url.lower().startswith(("rtsp://", "rtsps://", "http://", "https://"))
        source: int | str
        if kind == "Network" or network:
            if not network:
                st.session_state.start_error = "Paste a camera address, then press Connect."
                st.session_state.counting = False
                st.session_state.awaiting_camera = False
                return False
            source = preview_source(url)
            # Queue the fixed URL for the next run — writing camera_url after the
            # text_input widget exists raises StreamlitWidgetAlreadyInstantiatedError.
            if isinstance(source, str) and source != url:
                st.session_state.pending_camera_url = source
        else:
            source = int(st.session_state.get("camera_index") or 0)
        wanted = public_address(source)
        previous = st.session_state.get("session")
        # Connecting again to the camera that is already up cleared the JPEG
        # and the view flipped to "Opening the camera…" for a few seconds.
        if isinstance(previous, CounterSession) and type(previous) is CounterSession:
            snap = previous.snapshot()
            if (
                snap.jpeg
                and snap.source_label == wanted
                and snap.status in {"running", "Reconnecting to the camera.", "opening camera"}
            ):
                st.session_state.awaiting_camera = False
                st.session_state.counting = True
                st.session_state.start_error = ""
                st.session_state.mount_viewer = False
                _remember_camera(source)
                return True
        st.session_state.awaiting_camera = False
        st.session_state.mount_viewer = True
        # Retire the old session in the background — joining YOLO here froze Connect.
        if isinstance(previous, CounterSession):
            _retire_session(previous)
        live = CounterSession()
        st.session_state.session = live
        live.update_settings(current_settings())
        sheet = active_batch()
        if sheet is None:
            sheet = create_batch(
                str(st.session_state.get("batch_name_input") or "").strip()
                or clock.shift_name()
            )
        live.set_batch(sheet.id)
        with live._lock:
            live._stats["entered"] = sheet.entered
            live._stats["exited"] = sheet.exited
            live._stats["inside"] = max(0, sheet.entered - sheet.exited)
        try:
            live.start(source)
        except Exception as exc:
            st.session_state.start_error = str(exc)
            st.session_state.counting = False
            return False
        # Do not block Streamlit waiting for RTSP — fragments finish the handshake.
        # A frame we already have stays on screen; no opening banner.
        st.session_state.awaiting_camera = not bool(live.snapshot().jpeg)
        st.session_state.connect_started_at = time.time()
        st.session_state.counting = True
        st.session_state.viewer_url = ""
        _remember_camera(source)
        return True

    def stop_camera() -> None:
        live = _session()
        forget = getattr(live, "forget_picture", None)
        if forget is not None:
            forget()
        _retire_session(live)
        st.session_state.session = CounterSession()
        st.session_state.counting = False
        st.session_state.awaiting_camera = False
        st.session_state.start_error = ""
        st.session_state.viewer_url = ""

    def reset_tally() -> None:
        _session().reset_counts()

    # Connect the saved camera as soon as the console opens. A new address
    # from Camera settings is stored and opened the same way.
    _bind_saved_camera()
    kind_now = _choice(st.session_state.get("camera_kind"), "Network")
    saved_url = str(st.session_state.get("camera_url") or "")
    if (
        not st.session_state.get("auto_connected")
        and not st.session_state.get("counting")
        and (kind_now != "Network" or _usable_network(saved_url))
    ):
        st.session_state.auto_connected = True
        connect_camera()

    st.html(
        _APP_CSS
        + """
        <div class="dhc-title">
            <h1>Door counter</h1>
            <p>Counts every person who crosses the line at the door. Green is In, red is Out.</p>
        </div>
        """
    )

    @st.fragment(run_every="1s")
    def page_alerts() -> None:
        live = _session()
        snap = live.snapshot()
        if snap.status == "running" or snap.jpeg:
            st.session_state.counting = True
            st.session_state.awaiting_camera = False
            st.session_state.start_error = ""
            if snap.status == "running":
                live.update_settings(current_settings())
        elif st.session_state.get("awaiting_camera"):
            waited = time.time() - float(st.session_state.get("connect_started_at") or 0)
            if snap.status not in {
                "opening camera",
                "idle",
                "running",
                "Reconnecting to the camera.",
            }:
                st.session_state.awaiting_camera = False
                st.session_state.counting = False
                st.session_state.start_error = snap.status
            elif waited > 30:
                st.session_state.awaiting_camera = False
                st.session_state.counting = False
                st.session_state.start_error = (
                    "Camera did not open in time. Check the RTSP link "
                    "(…/cam/realmonitor?channel=2&subtype=0) then Connect again."
                )
                _retire_session(live)
                st.session_state.session = CounterSession()
        if st.session_state.get("start_error"):
            st.error(st.session_state.start_error, title="Camera")
        if snap.status not in {
            "running",
            "opening camera",
            "idle",
            "finished",
            "Reconnecting to the camera.",
        }:
            st.error(snap.status, title="Camera")
        elif snap.status == "Reconnecting to the camera." and not snap.jpeg:
            st.warning("Reconnecting to the camera.")
        elif st.session_state.get("awaiting_camera") and not snap.jpeg:
            st.info("Opening the camera…", icon=":material/hourglass_top:")

    page_alerts()

    @st.fragment(key="door_controls")
    def controls() -> None:
        pending_url = st.session_state.pop("pending_camera_url", None)
        if isinstance(pending_url, str) and pending_url.strip():
            st.session_state.camera_url = pending_url.strip()
        with st.sidebar:
            st.html(_logo_html(190) + '<hr class="ds-rule">')
            with st.expander("Camera", icon=":material/videocam:", expanded=not st.session_state.get("counting")):
                # camera_kind is set before this widget so the saved camera
                # can connect before the menu is opened.
                kind = st.segmented_control(
                    "Source",
                    options=["Network", "This computer"],
                    format_func=lambda value: "Local" if value == "This computer" else value,
                    key="camera_kind",
                )
                if kind == "Network":
                    st.text_input(
                        "Camera address",
                        type="password",
                        autocomplete="off",
                        placeholder="rtsp://user:pass@192.168.1.20:554/cam/realmonitor?channel=2&subtype=0",
                        help="Hidden because it contains the camera password. Use the eye to check it.",
                        key="camera_url",
                    )
                else:
                    indexes = st.session_state.get("camera_indexes") or [0]
                    st.selectbox(
                        "Local camera",
                        options=indexes,
                        format_func=lambda value: f"Camera {int(value) + 1}",
                        key="camera_index",
                    )
                    if st.button("Find cameras", key="find_cameras"):
                        st.session_state.camera_indexes = list_cameras() or [0]
                        st.rerun(scope="fragment")
                connect_row = st.container(horizontal=True, gap="small")
                with connect_row:
                    if st.button("Connect", type="primary", width="stretch", key="connect_camera"):
                        connect_camera()
                        # Mount the viewer once. Repeat Connect on a live camera
                        # does not restart it and does not reload the page.
                        if st.session_state.pop("mount_viewer", False):
                            st.rerun(scope="app")
                    if st.button("Stop", width="stretch", key="stop_camera"):
                        stop_camera()
                        st.rerun(scope="app")
            with st.expander("Counting line", icon=":material/horizontal_rule:", expanded=True):
                line_dir = st.segmented_control(
                    "Door line",
                    options=["Across", "Down"],
                    default=_choice(st.session_state.get("line_dir"), "Across"),
                    key="line_dir",
                    help="Across: a horizontal line, people walk up or down the picture. "
                    "Down: a vertical line, people walk left or right.",
                )
                st.slider(
                    "Position",
                    min_value=0.15,
                    max_value=0.85,
                    value=float(st.session_state.get("line_position") or 0.47),
                    step=0.01,
                    key="line_position",
                    help="Place the orange line on the doorway threshold.",
                )
                if line_dir == "Across":
                    st.segmented_control(
                        "Inside is",
                        options=["Above", "Below"],
                        default=_choice(st.session_state.get("inside_horizontal"), "Above"),
                        key="inside_horizontal",
                    )
                else:
                    st.segmented_control(
                        "Inside is",
                        options=["Right", "Left"],
                        default=_choice(st.session_state.get("inside_vertical"), "Right"),
                        key="inside_vertical",
                    )
                st.caption(
                    "A head crossing toward the green IN arrow adds 1 to In. "
                    "Crossing back adds 1 to Out."
                )
            with st.expander("Detector", icon=":material/tune:"):
                st.selectbox(
                    "Model",
                    options=["YOLO26 Small", "YOLO26 Medium", "YOLO26 Nano"]
                    + ([OPENVINO_LABEL] if openvino_ready() else []),
                    key="model_label",
                    help="The OpenVINO choice appears once models/yolo26s_openvino_model exists. "
                    "Same detector, about twice as fast on this CPU.",
                )
                st.slider(
                    "Confidence",
                    min_value=0.20,
                    max_value=0.80,
                    value=0.30,
                    step=0.05,
                    key="confidence",
                    help="How sure the detector must be before a box counts as a person. "
                    "Lower finds more people and more false boxes.",
                )
            with st.expander("Batches and slips", icon=":material/description:"):
                sheet = active_batch()
                if sheet is not None:
                    st.caption(f"Open batch: **{sheet.name}** · `{sheet.id}`")
                else:
                    st.caption("No open batch. Start one so In and Out are saved to a slip.")
                st.text_input(
                    "New batch name",
                    placeholder="e.g. Reception evening",
                    key="batch_name_input",
                )
                batch_row = st.container(horizontal=True, gap="small")
                with batch_row:
                    if st.button("New batch", key="batch_new", width="stretch", type="primary"):
                        name = str(st.session_state.get("batch_name_input") or "").strip()
                        created = create_batch(name)
                        live = _session()
                        live.set_batch(created.id)
                        live.reset_counts()
                        st.rerun(scope="app")
                    if st.button("Close batch", key="batch_close", width="stretch"):
                        _confirm_close()
                recent = list_batches(12)
                if recent:
                    st.html('<p class="dhc-sub">Saved batches</p>')
                    labels = {
                        item.id: f"{'●' if item.status == 'open' else '○'} {item.name}"
                        for item in recent
                    }
                    picked = st.selectbox(
                        "Saved batches",
                        options=list(labels.keys()),
                        format_func=lambda key: labels.get(key, key),
                        key="batch_pick",
                        label_visibility="collapsed",
                    )
                    slip_row = st.container(horizontal=True, gap="small")
                    with slip_row:
                        if st.button("View slip", key="batch_slip", width="stretch"):
                            _show_slip(str(picked))
                        if st.button("Reopen", key="batch_open", width="stretch"):
                            opened = open_batch(str(picked))
                            if opened is not None:
                                live = _session()
                                live.set_batch(opened.id)
                                live.reset_counts()
                                with live._lock:
                                    live._stats["entered"] = opened.entered
                                    live._stats["exited"] = opened.exited
                                    live._stats["inside"] = max(0, opened.entered - opened.exited)
                            st.rerun(scope="app")
                if st.button("Clear live count…", key="reset_tally", width="stretch"):
                    _confirm_reset()
            if st.button("Sign out", key="sign_out", width="stretch", icon=":material/logout:"):
                st.session_state.signed_in = False
                st.rerun(scope="app")
        _session().update_settings(current_settings())

    controls()

    with st.container():
        @st.fragment(run_every="0.25s", key="live_metrics")
        def live_metrics() -> None:
            live = _session()
            snap = live.snapshot()
            sheet = active_batch()
            # Prefer live session tallies so a crossing always shows even if
            # the sheet file lags one refresh behind.
            shown_in = max(snap.entered, sheet.entered if sheet is not None else 0)
            shown_out = max(snap.exited, sheet.exited if sheet is not None else 0)
            shown_inside = max(0, shown_in - shown_out)
            st.html(
                f"""
                <div class="dhc-board">
                    <div class="dhc-count in"><span>In</span><strong>{shown_in}</strong><em>People who entered</em></div>
                    <div class="dhc-count out"><span>Out</span><strong>{shown_out}</strong><em>People who left</em></div>
                    <div class="dhc-count here"><span>Inside now</span><strong>{shown_inside}</strong><em>In minus Out, never below 0</em></div>
                    <div class="dhc-count"><span>On camera</span><strong>{int(snap.visible)}</strong><em>Heads seen right now</em></div>
                </div>
                """
            )

        def camera_view() -> None:
            """One stable viewer. Pushing a new st.image every 0.4s made Streamlit
            delete the file before the browser loaded it, so the picture 404'd
            and the camera looked like it turned off."""
            live = _session()
            snap = live.snapshot()
            _camera_stage(snap)

        def _camera_stage(snap) -> None:
            with st.container(border=True, key="camera_card"):
                st.markdown("**Door camera**")
                if snap.frame_url and snap.status != "idle":
                    st.iframe(
                        _camera_html(snap.frame_url),
                        height=640,
                        alt="Door camera",
                    )
                elif snap.status in {"opening camera", "Reconnecting to the camera."}:
                    st.info(
                        "Opening the camera…"
                        if snap.status == "opening camera"
                        else "Reconnecting to the camera…",
                        icon=":material/hourglass_top:",
                    )
                elif snap.status not in {"idle", "finished", "running", "opening camera"}:
                    st.warning(snap.status)
                else:
                    st.info(
                        "The camera is off. Open Camera in the sidebar and press Connect.",
                        icon=":material/videocam:",
                    )

        picture, record = st.columns([1.6, 1], gap="medium", vertical_alignment="top")
        with picture:
            camera_view()

        @st.fragment(run_every="1s")
        def live_detail() -> None:
            live = _session()
            snap = live.snapshot()
            # A reconnect used to flip this badge to "opening" while the
            # picture was replaced. Keep counting while a frame is on screen.
            quiet = bool(snap.jpeg) and snap.status in {
                "opening camera",
                "Reconnecting to the camera.",
            }
            counting = snap.status == "running" or quiet
            if counting:
                state_dot, state_text = "on", "Live"
            elif snap.status == "opening camera":
                state_dot, state_text = "warn", "Opening the camera"
            elif snap.status == "Reconnecting to the camera.":
                state_dot, state_text = "warn", "Reconnecting"
            elif snap.status == "idle":
                state_dot, state_text = "", "Camera off"
            else:
                state_dot, state_text = "bad", "Camera error"
            with st.container(border=True, key="live_card"):
                st.html(
                    '<div class="dhc-statusrow">'
                    f'<span class="dhc-state"><i class="dhc-dot {state_dot}"></i>{state_text}</span>'
                    f'<span class="dhc-now">Local time <b>{clock.clock_12(clock.clock())}</b></span>'
                    "</div>"
                )
                sheet = active_batch()
                if sheet is not None:
                    st.caption(f"Batch: {sheet.name}")
                else:
                    st.caption("No open batch. Counts are not being saved to a slip.")
                shown = list(snap.events)[:8]
                if not shown and sheet is not None:
                    shown = [
                        (str(item.get("at") or ""), 0, str(item.get("direction") or ""))
                        for item in reversed(sheet.events)
                        if item.get("direction") in {"in", "out"}
                    ][:8]
                if shown:
                    rows = []
                    for when, _who, way in shown:
                        kind = "in" if way == "in" else "out"
                        rows.append(
                            f'<tr><td>{escape(clock.clock_12(when))}</td>'
                            f'<td class="{kind}">{"In" if kind == "in" else "Out"}</td></tr>'
                        )
                    st.html(
                        '<p class="dhc-sub">Recent crossings</p>'
                        '<table class="dhc-table"><thead><tr><th>Time</th><th>Direction</th></tr></thead>'
                        f'<tbody>{"".join(rows)}</tbody></table>'
                    )
                elif counting:
                    st.caption("Waiting for a head to cross the line.")
                else:
                    st.caption("Connect the door camera to start counting.")
                if counting:
                    chosen = current_settings()
                    pace = f"{snap.fps:.0f} frames per second" if snap.fps else "starting"
                    st.html(
                        '<p class="dhc-meta">'
                        f"<b>Speed</b> {pace}<br>"
                        f"<b>Line</b> {chosen.position:.0%} of the picture, inside is {chosen.inside}<br>"
                        f"<b>Model</b> {escape(str(st.session_state.get('model_label') or 'YOLO26 Small'))}, "
                        f"confidence {chosen.confidence:.2f}"
                        "</p>"
                    )

        with record:
            live_metrics()
            live_detail()


if current_process().name == "MainProcess":
    _run_app()
