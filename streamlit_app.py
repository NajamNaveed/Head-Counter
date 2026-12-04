"""Live doorway people counter."""

from __future__ import annotations

from html import escape
from urllib.parse import quote
from multiprocessing import current_process
import threading
import time

import streamlit as st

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


_CONSOLE_CSS = """
<style>
.stApp {
    background:
        radial-gradient(900px 420px at 50% -8%, rgba(255, 122, 26, 0.18), transparent 60%),
        #F6F7FB;
}
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stMainMenu"],
[data-testid="stAppDeployButton"],
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"] {
    display: none !important;
    height: 0 !important;
}
button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(90deg, #FF8A1A 0%, #FF5A00 100%) !important;
    border: none !important;
    color: #FFFFFF !important;
}
.ds-login {
    text-align: center;
    margin: 0.4rem 0 1rem;
}
.ds-mark {
    width: 64px;
    height: 64px;
    margin: 0 auto 0.8rem;
    border-radius: 18px;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 10px 24px rgba(255, 106, 0, 0.28);
    background: #FF6A00;
}
.ds-word {
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 10px;
    margin: 0;
    color: #1B2430;
    font-size: 34px;
    line-height: 1;
    letter-spacing: -0.04em;
}
.ds-pill {
    display: inline-block;
    padding: 0.15rem 0.45rem;
    border-radius: 999px;
    background: #FFF1E6;
    color: #E85D04;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
}
.ds-sub {
    margin: 0.45rem 0 0;
    color: #64748B;
    font-size: 14px;
}
</style>
"""

_APP_CSS = """
<style>
.stApp {
    background:
        radial-gradient(1000px 420px at 100% -10%, rgba(255, 122, 26, 0.14), transparent 55%),
        #F5F6F8;
}
[data-testid="stMainMenu"],
[data-testid="stAppDeployButton"] {
    display: none !important;
    height: 0 !important;
}
/* Streamlit renders the collapsed-sidebar "expand" arrow inside stHeader, so
   the header is flattened rather than hidden: display:none on it leaves no way
   back once the sidebar is collapsed. */
[data-testid="stHeader"] {
    background: transparent !important;
    box-shadow: none !important;
    height: 0 !important;
    min-height: 0 !important;
    padding: 0 !important;
    overflow: visible !important;
}
[data-testid="stToolbar"] {
    height: auto !important;
    overflow: visible !important;
}
[data-testid="stExpandSidebarButton"] {
    position: fixed;
    top: 12px;
    left: 12px;
    z-index: 1000;
    width: 34px;
    height: 34px;
    min-width: 34px;
    padding: 0;
    border: 1px solid #E7EAF0;
    border-radius: 10px;
    background: #FFFFFF;
    box-shadow: 0 2px 10px rgba(27, 36, 48, 0.12);
    color: #1B2430;
    display: flex;
    align-items: center;
    justify-content: center;
}
[data-testid="stExpandSidebarButton"]:hover {
    border-color: #FF6A00;
    color: #FF6A00;
}
/* The pinned arrow sits where the page heading starts, so give it a lane. */
section[data-testid="stSidebar"][data-collapsed="true"] ~ * [data-testid="stMainBlockContainer"] {
    padding-top: 3.4rem;
}
.block-container { padding-top: 1.1rem; padding-bottom: 1.6rem; max-width: 1560px; }
[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E7EAF0; }
.ds-side {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 0 0 1.1rem;
}
.ds-side .ds-mark {
    width: 42px;
    height: 42px;
    margin: 0;
    border-radius: 12px;
    flex: 0 0 auto;
    box-shadow: none;
    display: flex;
    align-items: center;
    justify-content: center;
}
.ds-side strong {
    display: block;
    color: #1B2430;
    font-size: 16px;
    letter-spacing: -0.03em;
}
.ds-side em {
    display: block;
    color: #64748B;
    font-style: normal;
    font-size: 12px;
}
.ds-section {
    margin: 0.2rem 0 0.45rem;
    color: #64748B;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
}
.dhc-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 24px;
    margin: 0 0 0.6rem;
}
.dhc-kicker {
    margin: 0 0 0.15rem;
    color: #64748B;
    font-size: 13px;
}
.dhc-head h1 {
    margin: 0;
    color: #1B2430;
    font-size: 28px;
    line-height: 1.1;
    letter-spacing: -0.03em;
}
.dhc-note {
    margin: 0;
    max-width: 280px;
    color: #64748B;
    font-size: 14px;
    line-height: 1.45;
    text-align: right;
}
.dhc-board {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin: 0 0 0.9rem;
}
.dhc-board.side { grid-template-columns: 1fr 1fr; }
.dhc-board.side .dhc-card { min-height: 104px; }
.dhc-card {
    position: relative;
    background: #FFFFFF;
    border: 1px solid #E7EAF0;
    border-radius: 16px;
    padding: 0.95rem 1rem 0.85rem;
    min-height: 118px;
    box-shadow: 0 8px 24px rgba(20, 24, 40, 0.04);
}
.dhc-card span {
    display: block;
    color: #64748B;
    font-size: 13px;
    font-weight: 600;
}
.dhc-card strong {
    display: block;
    margin-top: 0.35rem;
    color: #1B2430;
    font-size: 34px;
    line-height: 1;
    letter-spacing: -0.04em;
    font-variant-numeric: tabular-nums;
}
.dhc-card em {
    display: block;
    margin-top: 0.4rem;
    color: #64748B;
    font-style: normal;
    font-size: 12px;
}
.dhc-ico {
    position: absolute;
    top: 14px;
    right: 14px;
    width: 32px;
    height: 32px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
}
.dhc-card.in .dhc-ico { background: #E9F8EF; color: #178A4A; }
.dhc-card.out .dhc-ico { background: #FDECEC; color: #E11D2E; }
.dhc-card.here .dhc-ico { background: #FFF1E6; color: #FF6A00; }
.dhc-card.seen .dhc-ico { background: #F1F5F9; color: #475569; }
.dhc-ico::after {
    content: "";
    width: 8px;
    height: 8px;
    border-radius: 99px;
    background: currentColor;
}
.dhc-last {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
    margin: 0.2rem 0 0.4rem;
}
.dhc-last span {
    color: #64748B;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}
.dhc-last strong { font-size: 22px; letter-spacing: -0.03em; }
.dhc-last em {
    color: #64748B;
    font-style: normal;
    font-variant-numeric: tabular-nums;
}
.dhc-log { list-style: none; margin: 0.2rem 0 0; padding: 0; }
.dhc-log li {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    padding: 0.38rem 0;
    border-top: 1px solid #F1F4F8;
    font-variant-numeric: tabular-nums;
}
.dhc-log b { font-weight: 650; }
.dhc-log .in { color: #178A4A; }
.dhc-log .out { color: #E11D2E; }
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border-radius: 16px;
    border-color: #E7EAF0 !important;
}
/* Fit the camera to the window. The wrapper must follow the iframe, or the picture spills out of its card. */
iframe[data-testid="stIFrame"],
div[data-testid="stElementContainer"]:has(> iframe[data-testid="stIFrame"]) {
    height: clamp(360px, calc(100vh - 10.5rem), 880px) !important;
}
iframe[data-testid="stIFrame"] { border-radius: 10px; }
[data-testid="stSidebar"] [data-testid="stExpander"] { margin-bottom: 0.45rem; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary { font-weight: 600; }
.dhc-state { display: flex; align-items: center; gap: 8px; margin: 0 0 0.5rem; font-weight: 600; color: #1B2430; }
.dhc-dot { width: 10px; height: 10px; border-radius: 99px; background: #94A3B8; }
.dhc-dot.on { background: #178A4A; box-shadow: 0 0 0 4px rgba(23, 138, 74, 0.16); }
.dhc-dot.warn { background: #E0A106; }
.dhc-dot.bad { background: #E11D2E; }
.dhc-meta { margin: 0.6rem 0 0; color: #64748B; font-size: 12.5px; line-height: 1.5; }
.dhc-meta b { color: #1B2430; font-weight: 600; }
.dhc-sub { margin: 0.6rem 0 0.1rem; color: #64748B; font-size: 12px; font-weight: 600; }
button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(90deg, #FF8A1A 0%, #FF5A00 100%) !important;
    border: none !important;
    color: #FFFFFF !important;
}
@media (max-width: 900px) {
    iframe[data-testid="stIFrame"],
    div[data-testid="stElementContainer"]:has(> iframe[data-testid="stIFrame"]) {
        height: clamp(260px, 50vh, 520px) !important;
    }
    .dhc-head { display: block; }
    .dhc-note { text-align: left; margin-top: 0.4rem; }
    .dhc-board { grid-template-columns: 1fr 1fr; }
}
</style>
"""

_MARK_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 24 24" fill="none">'
    '<path d="M12 3.5c2.2 2.4 2.2 5.2 0 8.2-2.2-3-2.2-5.8 0-8.2Z" stroke="white" stroke-width="1.6"/>'
    '<path d="M8.2 7.2c2.4 1.6 3.2 3.8 2.2 6.6" stroke="white" stroke-width="1.6" stroke-linecap="round"/>'
    '<path d="M15.8 7.2c-2.4 1.6-3.2 3.8-2.2 6.6" stroke="white" stroke-width="1.6" stroke-linecap="round"/>'
    '<path d="M12 11.2c.2 2.2-.2 4-.8 5.6" stroke="white" stroke-width="1.6" stroke-linecap="round"/>'
    "</svg>"
)
_MARK = '<span class="ds-mark" aria-hidden="true"></span>'
_MARK_CSS = (
    "<style>.ds-mark, .ds-side .ds-mark {"
    ' background-image: url("data:image/svg+xml,' + quote(_MARK_SVG) + '"), linear-gradient(180deg, #FF8A1A, #FF5A00);'
    " background-repeat: no-repeat; background-position: center; background-size: 58%, cover; }</style>"
)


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
    st.html(
        _CONSOLE_CSS
        + _MARK_CSS
        + """
        <div class="ds-login">
            """
        + _MARK
        + """
            <h1 class="ds-word">DigitalSofts <span class="ds-pill">ENTERPRISE</span></h1>
            <p class="ds-sub">Doorway people counter</p>
        </div>
        """
    )
    _left, mid, _right = st.columns([1, 0.85, 1], vertical_alignment="top")
    with mid:
        with st.container(border=True):
            st.markdown("### Sign in")
            st.caption("Use your console account to continue.")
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
                or f"Door shift {time.strftime('%H:%M')}"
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
        + _MARK_CSS
        + """
        <header class="dhc-head">
            <div>
                <h1>Digital Head Counter</h1>
            </div>
            <p class="dhc-note">One head across the line is one person. Green is In, red is Out.</p>
        </header>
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
            st.html(
                '<div class="ds-side">'
                + _MARK
                + "<div><strong>DigitalSofts</strong><em>Door counter</em></div></div>"
            )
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
                <div class="dhc-board side">
                    <article class="dhc-card in"><span>In</span><strong>{shown_in}</strong><em>People who entered</em><i class="dhc-ico"></i></article>
                    <article class="dhc-card out"><span>Out</span><strong>{shown_out}</strong><em>People who left</em><i class="dhc-ico"></i></article>
                    <article class="dhc-card here"><span>Inside now</span><strong>{shown_inside}</strong><em>In minus Out, never below 0</em><i class="dhc-ico"></i></article>
                    <article class="dhc-card seen"><span>On camera</span><strong>{int(snap.visible)}</strong><em>Heads seen right now</em><i class="dhc-ico"></i></article>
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
            with st.container(border=True):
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
            with st.container(border=True):
                head, badge = st.columns([1, 1], vertical_alignment="center")
                head.markdown("**Live activity**")
                with badge:
                    if counting:
                        st.badge("Live", color="green", icon=":material/sensors:")
                    elif snap.status == "opening camera":
                        st.badge("Opening", color="orange")
                    elif snap.status == "Reconnecting to the camera.":
                        st.badge("Reconnecting", color="orange")
                    elif snap.status == "idle":
                        st.badge("Camera off", color="gray")
                    else:
                        st.badge("Camera error", color="red")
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
                    stamp, _person, direction = shown[0]
                    color = "#178A4A" if direction == "in" else "#E11D2E"
                    word = "In" if direction == "in" else "Out"
                    st.html(
                        f"""
                        <div class="dhc-last">
                            <span>Last crossing</span>
                            <strong style="color:{color}">{word}</strong>
                            <em>{escape(stamp)}</em>
                        </div>
                        """
                    )
                    earlier = shown[1:6]
                    if earlier:
                        rows = []
                        for when, _who, way in earlier:
                            kind = "in" if way == "in" else "out"
                            label = "In" if kind == "in" else "Out"
                            rows.append(
                                f'<li><b class="{kind}">{label}</b><span>{escape(when)}</span></li>'
                            )
                        st.html('<p class="dhc-sub">Earlier</p>' + f'<ul class="dhc-log">{"".join(rows)}</ul>')
                elif counting:
                    st.caption("Waiting for a head to cross the line.")
                else:
                    st.caption("Connect the door camera to start counting.")
                if counting:
                    chosen = current_settings()
                    pace = f"{snap.fps:.0f} frames/s" if snap.fps else "starting"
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
