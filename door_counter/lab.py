"""Temporary test lab: upload clips, run them through the live app's detector and counter.

It is off. Nothing about it appears in the console until you switch it on:

    switch on   set DOOR_TEST_LAB=1 and restart the app
    switch off  unset it (or set it to 0) and restart; the console is as it was
    remove      python -m door_counter.lab --remove   (or just delete this file)

One-time setup, which adds a few marked lines to streamlit_app.py:

    python -m door_counter.lab --install

The lab runs the same detector and counter code as the camera does, on a clip you
upload, and shows what was counted next to what you say should have been counted.
It can count only a few pictures a second, as the live app does, from each of the
possible starting points, because the live app can land on any of them.
"""

from __future__ import annotations

import csv
import io
import os
from pathlib import Path
import sys
import tempfile
import zipfile

import cv2
import numpy as np

from door_counter.scoring import DEFAULT_TOLERANCE, Event, parse_truth, score_events

ENV = "DOOR_TEST_LAB"
HOOK_BEGIN = "    # >>> test lab (temporary). Remove with: python -m door_counter.lab --remove"
HOOK_END = "    # <<< test lab"
HOOK = f"""{HOOK_BEGIN}
    try:
        from door_counter import lab as _lab
    except ImportError:
        _lab = None
    if _lab is not None and _lab.show():
        return
{HOOK_END}
"""
_ANCHOR = '''    if not st.session_state.get("signed_in"):
        _login_screen()
        return
'''

SPEEDS: dict[str, float | None] = {
    "Like the live app: 5 pictures a second": 5.0,
    "A faster counter: 10 a second": 10.0,
    "Every picture (slowest)": None,
}
MODELS = ["YOLO26 Small", "YOLO26 Medium", "YOLO26 Nano", "YOLO26 Small (OpenVINO, faster)"]
MODEL_FILES = {
    "YOLO26 Small": "yolo26s.pt",
    "YOLO26 Medium": "yolo26m.pt",
    "YOLO26 Nano": "yolo26n.pt",
    "YOLO26 Small (OpenVINO, faster)": "yolo26s_openvino_model",
}
MAX_SHOWN_FRAMES = 240
SHOWN_WIDTH = 380


def enabled() -> bool:
    return os.environ.get(ENV, "").strip().lower() in {"1", "true", "yes", "on"}


# ------------------------------------------------------------------ small helpers (tested)


def find_bars(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """The picture inside black bars as (x0, y0, x1, y1), or None if there is nothing worth cutting.

    Clips cut in a phone or an editor often come out padded with black above and below.
    The detector would see a smaller picture than the camera gives it, so they are trimmed.
    """
    gray = frame.mean(axis=2) if frame.ndim == 3 else frame.astype(float)
    rows = np.where(gray.mean(axis=1) > 8)[0]
    cols = np.where(gray.mean(axis=0) > 8)[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    height, width = gray.shape
    if (y1 - y0) > 0.94 * height and (x1 - x0) > 0.94 * width:
        return None
    if (y1 - y0) < 0.3 * height or (x1 - x0) < 0.3 * width:
        return None
    return x0, y0, x1, y1


def build_settings(orientation_label: str, inside_label: str, position: float, confidence: float, model_label: str):
    from door_counter.engine import DoorSettings

    orientation = "vertical" if orientation_label == "Down" else "horizontal"
    inside = inside_label.lower()
    if orientation == "horizontal" and inside not in {"above", "below"}:
        inside = "above"
    if orientation == "vertical" and inside not in {"left", "right"}:
        inside = "right"
    return DoorSettings(
        orientation=orientation,
        position=min(0.85, max(0.15, float(position))),
        inside=inside,
        confidence=min(0.9, max(0.1, float(confidence))),
        model_name=MODEL_FILES.get(model_label, "yolo26s.pt"),
        counting=True,
    )


def match_truth(clip_name: str, truth_texts: dict[str, str]) -> str | None:
    """The truth text for a clip: 'walk.mp4' matches 'walk.truth.txt' or 'walk.txt'."""
    stem = Path(clip_name).stem.lower()
    for name, text in truth_texts.items():
        low = Path(name).name.lower()
        if low in {f"{stem}.truth.txt", f"{stem}.txt"}:
            return text
    return None


def summarize(runs: list[dict]) -> dict:
    """Totals over runs that have a truth: how many had exactly the right In and Out, and the error counts."""
    scored = [run for run in runs if run.get("score") is not None]
    exact = sum(1 for run in scored if run["exact"])
    return {
        "runs": len(runs),
        "scored": len(scored),
        "exact": exact,
        "missed": sum(len(run["score"].missed) for run in scored),
        "false": sum(len(run["score"].false_counts) for run in scored),
        "wrong": sum(len(run["score"].flipped) for run in scored),
    }


def _exact_totals(truth: list[Event], events: list[Event]) -> bool:
    truth_in = sum(1 for e in truth if e.direction == "in")
    counted_in = sum(1 for e in events if e.direction == "in")
    return truth_in == counted_in and len(truth) - truth_in == len(events) - counted_in


def events_csv(runs: list[dict]) -> str:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["clip", "start_point", "seconds", "direction"])
    for run in runs:
        for event in run["events"]:
            writer.writerow([run["clip"], run["phase"], f"{event.at:.2f}", event.direction])
    return out.getvalue()


def traces_zip(runs: list[dict]) -> bytes:
    """Every run's trace, named like the test fixtures, ready to drop into tests/fixtures/traces."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for run in runs:
            if run.get("trace"):
                label = "30fps" if run["step"] == 1 else f"p{run['phase']}"
                archive.writestr(f"{Path(run['clip']).stem}_{label}.jsonl", run["trace"])
    return buffer.getvalue()


# ------------------------------------------------------------------ running a clip


def run_clip(
    data: bytes,
    clip_name: str,
    settings,
    *,
    process_fps: float | None,
    phase: int,
    trim: bool,
    truth_text: str | None,
    progress=None,
) -> dict:
    """Count one clip at one starting point. Returns what was counted, the score and pictures to look at."""
    from door_counter import baseline

    suffix = Path(clip_name).suffix or ".mp4"
    handle, clip_path = tempfile.mkstemp(suffix=suffix)
    trace_handle, trace_path = tempfile.mkstemp(suffix=".jsonl")
    os.close(trace_handle)
    try:
        with os.fdopen(handle, "wb") as clip_file:
            clip_file.write(data)
        capture = cv2.VideoCapture(clip_path)
        clip_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        box = None
        if trim and total_frames > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(total_frames * 0.3))
            ok, sample = capture.read()
            if ok:
                box = find_bars(sample)
        capture.release()

        def prep(frame):
            if box is None:
                return frame
            x0, y0, x1, y1 = box
            return frame[y0:y1, x0:x1]

        shown: list[tuple[float, bytes, int, int]] = []
        every = 1
        step = max(1, round(clip_fps / process_fps)) if process_fps else 1
        expected = max(1, -(-total_frames // step))
        if expected > MAX_SHOWN_FRAMES:
            every = -(-expected // MAX_SHOWN_FRAMES)

        def on_frame(done: int, total: int, seconds: float, picture, result) -> None:
            if progress is not None:
                progress(done, total)
            if picture is not None and (done - 1) % every == 0:
                height, width = picture.shape[:2]
                small = cv2.resize(picture, (SHOWN_WIDTH, max(1, round(height * SHOWN_WIDTH / width))))
                ok_jpg, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 72])
                if ok_jpg:
                    shown.append((seconds, jpg.tobytes(), int(result.entered), int(result.exited)))

        rows = baseline.run(
            Path(clip_path),
            settings,
            limit=0,
            trace=Path(trace_path),
            process_fps=process_fps,
            phase=phase,
            prep=prep,
            on_frame=on_frame,
            quiet=True,
        )
        events = baseline.counted_events(rows)
        trace_text = Path(trace_path).read_text(encoding="utf-8") if Path(trace_path).exists() else ""
        times = sorted(row.ms for row in rows)
        score = None
        exact = False
        truth_error = ""
        if truth_text is not None:
            try:
                truth = parse_truth(truth_text)
                score = score_events(truth, events, DEFAULT_TOLERANCE)
                exact = _exact_totals(truth, events)
            except ValueError as problem:
                truth_error = str(problem)
        return {
            "clip": clip_name,
            "phase": phase,
            "step": step,
            "events": events,
            "score": score,
            "exact": exact,
            "truth_error": truth_error,
            "shown": shown,
            "trace": trace_text,
            "processed": len(rows),
            "ms": times[len(times) // 2] if times else 0.0,
            "trimmed": box is not None,
            "fps": clip_fps,
        }
    finally:
        for path in (clip_path, trace_path):
            try:
                os.unlink(path)
            except OSError:
                pass


# ------------------------------------------------------------------ the page


def _prefill(state, key: str, default):
    value = state.get(key)
    return default if value in (None, "") else value


def show() -> bool:
    """Draws the lab's switch in the sidebar and, when it is on, the lab instead of the console.

    Returns True when the lab page was drawn (the console should stop), False otherwise.
    Does nothing at all unless DOOR_TEST_LAB is switched on.
    """
    if not enabled():
        return False
    import streamlit as st

    with st.sidebar:
        opened = st.toggle("Test lab (temporary)", key="lab_open", help="Upload clips and test the counter on them.")
    if not opened:
        return False
    _page(st)
    return True


def _page(st) -> None:
    from door_counter.engine import resolve_model_path

    st.title("Test lab")
    st.caption(
        "Temporary. Upload clips, and they run through the same detector and counter as the camera, "
        "at the speed the live app really manages. Turn it off in the sidebar to go back to the console. "
        "Press Stop on the camera first for a faster, fairer test."
    )
    state = st.session_state
    line_dir = _prefill(state, "line_dir", "Across")
    horizontal = line_dir != "Down"
    inside_default = _prefill(state, "inside_horizontal" if horizontal else "inside_vertical", "Above" if horizontal else "Right")

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Clips")
        clips = st.file_uploader("Clips to test", type=["mp4", "mov", "avi", "mkv", "m4v"], accept_multiple_files=True, key="lab_clips")
        truths = st.file_uploader(
            "Truth files (optional)",
            type=["txt"],
            accept_multiple_files=True,
            key="lab_truths",
            help="One line per person per crossing, like '12.5 in' or '13.0 out'. Name each after its clip: "
            "group1.mp4 pairs with group1.truth.txt.",
        )
    with right:
        st.subheader("How to count")
        orientation_label = st.radio("Door line", ["Across", "Down"], index=0 if horizontal else 1, horizontal=True, key="lab_dir")
        options = ["Above", "Below"] if orientation_label == "Across" else ["Right", "Left"]
        inside_label = st.radio(
            "Inside is", options, index=options.index(inside_default) if inside_default in options else 0, horizontal=True, key="lab_inside"
        )
        position = st.slider("Line position", 0.15, 0.85, float(_prefill(state, "line_position", 0.47)), 0.01, key="lab_position")
        confidence = st.slider("Confidence", 0.2, 0.8, float(_prefill(state, "confidence", 0.30)), 0.05, key="lab_conf")
        models = [m for m in MODELS if m != MODELS[3] or resolve_model_path("yolo26s_openvino_model").name == "yolo26s_openvino_model"]
        current_model = _prefill(state, "model_label", "YOLO26 Small")
        model_label = st.selectbox("Model", models, index=models.index(current_model) if current_model in models else 0, key="lab_model")
        speed_label = st.selectbox("Speed", list(SPEEDS), key="lab_speed")
        fps = SPEEDS[speed_label]
        sweep = st.checkbox(
            "Try every starting point",
            value=False,
            disabled=fps is None,
            help="The live app lands on a different picture each time it starts. This runs the clip once for each "
            "possible starting point and shows how steady the result is. Slower.",
            key="lab_sweep",
        )
        trim = st.checkbox("Cut black bars off the picture", value=True, key="lab_trim")

    run_clicked = st.button("Run test", type="primary", disabled=not clips, key="lab_run")
    if run_clicked and clips:
        _run_all(st, clips, truths or [], build_settings(orientation_label, inside_label, position, confidence, model_label), fps, sweep, trim)

    results = st.session_state.get("lab_results")
    if results:
        _show_results(st, results)


def _run_all(st, clips, truths, settings, fps: float | None, sweep: bool, trim: bool) -> None:
    truth_texts = {file.name: file.getvalue().decode("utf-8", errors="replace") for file in truths}
    jobs: list[tuple] = []
    for clip in clips:
        data = clip.getvalue()
        capture_fps = 30.0
        step = max(1, round(capture_fps / fps)) if fps else 1
        phases = list(range(step)) if (sweep and fps) else [0]
        for phase in phases:
            jobs.append((clip.name, data, phase))
    bar = st.progress(0.0, text="Starting")
    runs: list[dict] = []
    for number, (name, data, phase) in enumerate(jobs):
        label = f"{name}" + (f", starting point {phase + 1}" if sweep and fps else "")

        def progress(done: int, total: int, number=number, label=label) -> None:
            bar.progress(min(1.0, (number + done / max(1, total)) / len(jobs)), text=f"{label}: picture {done} of {total}")

        try:
            run = run_clip(
                data, name, settings, process_fps=fps, phase=phase, trim=trim, truth_text=match_truth(name, truth_texts), progress=progress
            )
        except SystemExit as problem:
            st.error(f"{name}: {problem}")
            continue
        runs.append(run)
    bar.empty()
    st.session_state["lab_results"] = runs


def _show_results(st, runs: list[dict]) -> None:
    st.divider()
    st.subheader("Results")
    totals = summarize(runs)
    if totals["scored"]:
        st.markdown(
            f"**{totals['exact']} of {totals['scored']} runs** have exactly the right number of In and Out. "
            f"Missed: **{totals['missed']}**. Counted but did not happen: **{totals['false']}**. Wrong way: **{totals['wrong']}**."
        )
    else:
        st.caption("No truth files were matched, so these are counts only. Add a truth file to score a clip.")
    rows = []
    for run in runs:
        counted_in = sum(1 for e in run["events"] if e.direction == "in")
        counted_out = len(run["events"]) - counted_in
        row = {
            "Clip": run["clip"],
            "Start": run["phase"] + 1 if run["step"] > 1 else "-",
            "In": counted_in,
            "Out": counted_out,
            "Pictures": run["processed"],
            "ms each": round(run["ms"]),
        }
        if run["score"] is not None:
            row["Right"] = len(run["score"].matched)
            row["Missed"] = len(run["score"].missed)
            row["Extra"] = len(run["score"].false_counts)
            row["Wrong way"] = len(run["score"].flipped)
            row["Totals right"] = "yes" if run["exact"] else "no"
        rows.append(row)
    st.dataframe(rows, hide_index=True, width="stretch")
    for run in runs:
        if run["truth_error"]:
            st.warning(f"{run['clip']}: truth file problem. {run['truth_error']}")
        if run["trimmed"]:
            st.caption(f"{run['clip']}: black bars were cut off the picture.")

    labels = [f"{run['clip']}" + (f", start {run['phase'] + 1}" if run["step"] > 1 else "") for run in runs]
    st.markdown("**Look at a run**")
    picked = st.selectbox("Run", range(len(runs)), format_func=lambda i: labels[i], key="lab_pick")
    run = runs[picked]
    if run["events"]:
        st.write("Counted: " + ", ".join(f"{e.direction.upper()} at {e.at:.1f}s" for e in run["events"]))
    else:
        st.write("Counted: nobody.")
    score = run["score"]
    if score is not None:
        if score.missed:
            st.write("Missed: " + ", ".join(f"{e.direction} at {e.at:.1f}s" for e in score.missed))
        if score.false_counts:
            st.write("Counted but not in the truth file: " + ", ".join(f"{e.direction} at {e.at:.1f}s" for e in score.false_counts))
        if score.flipped:
            st.write("Right time, wrong way: " + ", ".join(f"truth {t.direction} at {t.at:.1f}s" for t, _c in score.flipped))
    pictures = run["shown"]
    if pictures:
        index = st.slider("Picture", 0, len(pictures) - 1, 0, key=f"lab_scrub_{picked}", help="Scrub through the clip as the counter saw it.")
        seconds, jpg, count_in, count_out = pictures[index]
        st.image(jpg, caption=f"{seconds:.1f}s   In {count_in}   Out {count_out}", width=SHOWN_WIDTH + 80)

    left, middle, right = st.columns(3)
    left.download_button("Download events (csv)", events_csv(runs), "lab-events.csv", "text/csv", key="lab_dl_csv")
    middle.download_button(
        "Download traces (zip)",
        traces_zip(runs),
        "lab-traces.zip",
        "application/zip",
        key="lab_dl_zip",
        help="Drop these into tests/fixtures/traces, with a truth file in clips/, to keep this clip as a regression test.",
    )
    if right.button("Clear results", key="lab_clear"):
        st.session_state.pop("lab_results", None)
        st.rerun()


# ------------------------------------------------------------------ install / remove the hook


def _app_path() -> Path:
    return Path(__file__).resolve().parent.parent / "streamlit_app.py"


def install_hook(path: Path | None = None) -> str:
    target = path or _app_path()
    text = target.read_text(encoding="utf-8")
    if HOOK_BEGIN in text:
        return "The test lab hook is already in streamlit_app.py."
    if text.count(_ANCHOR) != 1:
        return (
            "Could not find the sign-in check in streamlit_app.py. Paste these lines right after it by hand:\n\n"
            + HOOK
        )
    target.write_text(text.replace(_ANCHOR, _ANCHOR + HOOK, 1), encoding="utf-8")
    return "Hook added to streamlit_app.py. Set DOOR_TEST_LAB=1 and restart the app to see the lab."


def remove_hook(path: Path | None = None) -> str:
    target = path or _app_path()
    text = target.read_text(encoding="utf-8")
    start = text.find(HOOK_BEGIN)
    if start < 0:
        return "There is no test lab hook in streamlit_app.py."
    end_marker = text.find(HOOK_END, start)
    if end_marker < 0:
        return "The hook's end marker is missing. Remove the block by hand."
    end = text.find("\n", end_marker) + 1
    target.write_text(text[:start] + text[end:], encoding="utf-8")
    return "Hook removed from streamlit_app.py. You can delete door_counter/lab.py too."


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if args == ["--install"]:
        print(install_hook())
    elif args == ["--remove"]:
        print(remove_hook())
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
