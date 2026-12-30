"""Measure one clip through the real counter: what it cost, and who it lost.

Every tuning change is judged here before it is trusted. The numbers that matter
are the ones the counter used to hide: boxes the detector returned and never
reached the count.

Example:
    python -m door_counter.baseline --truth 12
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2

from door_counter import engine
from door_counter.engine import DoorCounter, DoorSettings, fit_frame
from door_counter.scoring import DEFAULT_TOLERANCE, Event, format_score, load_truth, score_events
from door_counter.sources import ensure_sample


@dataclass
class Row:
    ms: float
    seen: list[tuple]
    counted: set[int]
    events: list[tuple[int, str]]
    visible: int
    at: float = 0.0  # seconds into the clip


def summarise(rows: list[Row], *, warmup: int = 5, truth: int | None = None, budget: int = 0) -> dict:
    timed = sorted(row.ms for row in rows[warmup:]) or sorted(row.ms for row in rows)
    ids: set[int] = set()
    unconfirmed = 0
    boxes = 0
    crowded = 0
    cap_bound = 0
    widest = 0
    visible_peak = 0
    counted_ids: set[int] = set()
    for row in rows:
        boxes += len(row.seen)
        widest = max(widest, len(row.seen))
        visible_peak = max(visible_peak, row.visible)
        if len(row.seen) >= 3:
            crowded += 1
        if budget and len(row.seen) >= budget:
            cap_bound += 1
        for entry in row.seen:
            if entry[0] < 0:
                unconfirmed += 1
            else:
                ids.add(int(entry[0]))
        counted_ids |= set(row.counted)
    missed = sorted(ids - counted_ids)
    entered = sum(1 for row in rows for event in row.events if event[1] == "in")
    exited = sum(1 for row in rows for event in row.events if event[1] == "out")
    crossings = entered + exited
    summary = {
        "frames": len(rows),
        "p50": _pct(timed, 0.50),
        "p95": _pct(timed, 0.95),
        "fps": 1000.0 / _pct(timed, 0.50) if timed else 0.0,
        "boxes": boxes,
        "unconfirmed": unconfirmed,
        "ids": len(ids),
        "churn": len(ids) / max(1, widest),
        "counted_ids": len(counted_ids),
        "missed": missed,
        "crowded": crowded,
        "cap_bound": cap_bound,
        "widest": widest,
        "visible_peak": visible_peak,
        "entered": entered,
        "exited": exited,
        "crossings": crossings,
        "error": None if truth is None else crossings - truth,
        "truth": truth,
    }
    return summary


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    index = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
    return float(values[index])


def stamp(image, at: float, entered: int, exited: int, banner: str = "") -> None:
    """Write the clip time and running counts on a preview frame, in place.

    The time is there so a truth file can be written to the second by watching
    the preview. A banner shows for a moment after each counted crossing.
    """
    cv2.rectangle(image, (0, 0), (250, 34), (0, 0, 0), -1)
    cv2.putText(
        image,
        f"{at:5.1f}s   in {entered}   out {exited}",
        (8, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if banner:
        height = image.shape[0]
        cv2.rectangle(image, (0, height - 44), (image.shape[1], height), (0, 0, 0), -1)
        cv2.putText(image, banner, (10, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 255, 120), 2, cv2.LINE_AA)


def run(
    clip: Path,
    settings: DoorSettings,
    *,
    limit: int,
    preview: Path | None = None,
    trace: Path | None = None,
    process_fps: float | None = None,
    phase: int = 0,
    prep=None,
    on_frame=None,
    quiet: bool = False,
) -> list[Row]:
    """Run a clip through the counter.

    prep(frame) may crop or fix each picture first. on_frame(done, total, seconds,
    annotated_picture, result) is called after every counted picture, which is how
    the test lab shows progress and keeps pictures to look at.
    """
    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {clip}")
    counter = DoorCounter()
    if trace is not None:
        from door_counter.trace import TraceLog

        counter.trace = TraceLog(trace)
    counter.frame_dt = None  # set below, once the clip's own speed is known
    rows: list[Row] = []
    clip_fps = capture.get(cv2.CAP_PROP_FPS)
    if not clip_fps or clip_fps != clip_fps or clip_fps < 1:
        clip_fps = 25.0
    writer = None
    banner, banner_until = "", -1
    # The live app cannot keep up with the camera: it counts the newest picture
    # whenever it is free, a few times a second. process_fps reproduces that, so
    # a clip is scored the way the live app would see it, not at full frame rate.
    step = max(1, round(clip_fps / process_fps)) if process_fps else 1
    counter.frame_dt = step / clip_fps
    total = max(1, -(-int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0) // step))
    annotate = preview is not None or on_frame is not None
    frame_index = -1
    try:
        while limit <= 0 or len(rows) < limit:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            if frame_index % step != phase % step:
                continue
            started = cv2.getTickCount()
            fitted = fit_frame(prep(frame) if prep is not None else frame)
            result = counter.process(fitted, settings, annotate=annotate)
            ms = (cv2.getTickCount() - started) / cv2.getTickFrequency() * 1000.0
            rows.append(
                Row(
                    ms=ms,
                    seen=list(counter._seen_bodies),
                    counted=set(counter._counted_ids),
                    events=[(event.track_id, event.direction) for event in result.events],
                    visible=result.visible,
                    at=frame_index / clip_fps,
                )
            )
            shown = None
            if annotate:
                index = len(rows) - 1
                if result.events:
                    names = ", ".join(event.direction.upper() for event in result.events)
                    banner, banner_until = f"COUNTED {names}", index + max(1, int(clip_fps * 1.2 / step))
                shown = result.image
                stamp(shown, rows[-1].at, result.entered, result.exited, banner if index <= banner_until else "")
            if on_frame is not None:
                on_frame(len(rows), total, rows[-1].at, shown, result)
            if preview is not None:
                if writer is None:
                    preview.parent.mkdir(parents=True, exist_ok=True)
                    height, width = shown.shape[:2]
                    writer = cv2.VideoWriter(str(preview), cv2.VideoWriter_fourcc(*"mp4v"), clip_fps / step, (width, height))
                writer.write(shown)
            if len(rows) % 25 == 0 and not quiet:
                print(f"  frame {len(rows)}  visible={result.visible}", flush=True)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        counter.close()
    if not quiet:
        print(f"config imgsz={engine.IMGSZ} fit={engine.FIT_WIDTH} max_det={engine.MAX_DET} "
              f"conf={engine.DET_CONF} iou={engine.DET_IOU} threads={engine.THREADS}")
    return rows


def bench(clip: Path, settings: DoorSettings, passes: int, frames: int, thread_options: list[int]) -> None:
    """Cost per frame on a warm model, over the same pictures again and again.

    One pass over this clip moved the p50 by 2x between runs on this laptop, so
    a single pass cannot tell one config from another. Thread counts are swept
    inside one process because loading the model costs more than a pass.
    """
    import torch

    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {clip}")
    raw: list = []
    while len(raw) < frames:
        ok, frame = capture.read()
        if not ok:
            break
        raw.append(frame)
    capture.release()
    if not raw:
        raise SystemExit(f"{clip} produced no frames")
    counter = DoorCounter()
    try:
        for threads in thread_options:
            torch.set_num_threads(threads)
            times: list[float] = []
            for attempt in range(passes + 1):
                for frame in raw:
                    started = cv2.getTickCount()
                    counter.process(fit_frame(frame), settings, annotate=False)
                    times.append((cv2.getTickCount() - started) / cv2.getTickFrequency() * 1000.0)
                if attempt == 0:
                    times.clear()
            times.sort()
            median = _pct(times, 0.50)
            print(
                f"bench threads={threads:<3} median {median:.1f} ms/frame  "
                f"p95 {_pct(times, 0.95):.1f} ms  ->  {1000.0 / median:.1f} fps  "
                f"({len(times)} frames timed)"
            )
    finally:
        counter.close()


def counted_events(rows: list[Row]) -> list[Event]:
    """Every crossing the counter made, stamped with its time in the clip."""
    return [Event(row.at, direction) for row in rows for _track, direction in row.events]


def report(summary: dict, clip: Path) -> None:
    error = summary["error"]
    line = (
        f"clip            {clip}\n"
        f"frames          {summary['frames']}\n"
        f"speed           p50 {summary['p50']:.1f} ms  p95 {summary['p95']:.1f} ms  ->  "
        f"{summary['fps']:.1f} fps\n"
        f"person boxes    {summary['boxes']} seen, {summary['unconfirmed']} of them with no "
        f"tracker id yet\n"
        f"busiest frame   {summary['widest']} boxes at once, {summary['crowded']} frames with 3+ "
        f"({summary['cap_bound']} at the max_det cap); the console peaked at "
        f"{summary['visible_peak']} heads in view\n"
        f"people          {summary['ids']} tracked ids, {summary['counted_ids']} reached the count; "
        f"ids are {summary['churn']:.1f}x the busiest frame, so the tracker is re-naming people\n"
        f"lost            {len(summary['missed'])} seen and never counted"
        + (f"  ids={','.join(str(i) for i in summary['missed'])}" if summary["missed"] else "")
        + "\n"
        f"counted         in={summary['entered']}  out={summary['exited']}  "
        f"crossings={summary['crossings']}"
    )
    if error is not None:
        pct = 0.0 if not summary["truth"] else abs(error) / summary["truth"] * 100.0
        line += f"\ntruth           {summary['truth']} crossings -> error {error:+d} ({pct:.1f}%)"
    else:
        line += "\ntruth           not given, pass --truth to score the clip"
    print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline the doorway counter on one clip.")
    parser.add_argument("--source", default="sample", help="Video path, or 'sample' for the bundled clip.")
    parser.add_argument("--model", default="yolo26s.pt")
    parser.add_argument("--truth", type=int, default=None, help="Crossings a person counted by hand.")
    parser.add_argument(
        "--truth-file",
        type=Path,
        default=None,
        help="Text file, one '<seconds> <in|out>' per line. Scores every crossing, not just the total.",
    )
    parser.add_argument(
        "--preview",
        type=Path,
        default=None,
        help="Also save a copy of the clip with boxes, the line, the clock and each counted crossing drawn on. "
        "Drawing makes the run a little slower, so read speed from a run without it.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Count only this many pictures per second, like the live app does (about 5). Default: every picture.",
    )
    parser.add_argument(
        "--phase",
        type=int,
        default=0,
        help="With --fps: which of the pictures in each group to count (0 to 5 at 5 fps). The live app lands on any of them.",
    )
    parser.add_argument(
        "--trace",
        type=Path,
        default=None,
        help="Save a text record of every box and crossing (no pictures) for door_counter.replay.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE,
        help="Seconds a counted crossing may differ from the true one.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Stop after this many frames.")
    parser.add_argument("--warmup", type=int, default=5, help="Frames dropped before timing.")
    parser.add_argument("--bench", type=int, default=0, help="Extra passes for a stable ms/frame.")
    parser.add_argument("--bench-frames", type=int, default=20, help="Frames held in memory for --bench.")
    parser.add_argument(
        "--bench-threads",
        default="",
        help="Comma list like 1,2,4 to sweep torch threads. Empty = DOOR_THREADS.",
    )
    parser.add_argument("--position", type=float, default=0.55)
    parser.add_argument("--orientation", choices=("horizontal", "vertical"), default="horizontal")
    parser.add_argument("--inside", choices=("below", "above", "left", "right"), default="below")
    parser.add_argument("--confidence", type=float, default=0.40)
    args = parser.parse_args()

    clip = ensure_sample() if args.source == "sample" else Path(args.source)
    settings = DoorSettings(
        orientation=args.orientation,
        position=args.position,
        inside=args.inside,
        confidence=args.confidence,
        model_name=args.model,
        counting=True,
    )
    rows = run(clip, settings, limit=args.limit, preview=args.preview, trace=args.trace, process_fps=args.fps, phase=args.phase)
    if not rows:
        raise SystemExit(f"{clip} produced no frames")
    report(
        summarise(rows, warmup=args.warmup, truth=args.truth, budget=engine.MAX_DET),
        clip,
    )
    if args.preview is not None:
        print(f"preview         saved to {args.preview}")
    counted = counted_events(rows)
    print("counted events  " + (", ".join(f"{e.direction}@{e.at:.1f}s" for e in counted) or "none"))
    if args.truth_file is not None:
        print(format_score(score_events(load_truth(args.truth_file), counted, args.tolerance)))
    if args.bench > 0:
        options = [int(value) for value in args.bench_threads.split(",") if value.strip()]
        bench(clip, settings, args.bench, args.bench_frames, options or [engine.THREADS])


if __name__ == "__main__":
    main()
