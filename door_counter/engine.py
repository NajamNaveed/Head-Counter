"""Person detection, tracking, and doorway counting."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import re
import time

import cv2
import numpy as np

from door_counter.geometry import (
    Crossing,
    Line,
    PeopleCounter,
    door_line,
    inside_normal,
    inside_sign,
)
from door_counter.humans import (
    ANIMAL_CLASSES,
    PERSON_CLASS,
    Detection,
    ExtraTracks,
    head_box,
    human_detections,
    split_carried_people,
)
from door_counter import clock
from door_counter.sources import use_os_certificates
from door_counter.trace import TraceLog

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
FACE_DIR = MODEL_DIR / "face"
TRACKER_CFG = Path(__file__).resolve().parent / "trackers" / "door_bytetrack.yaml"

# Detection budget, set from the environment so a sweep needs no code edit.
# The defaults are the values measured on the bundled clip: 62 frames, 9 people
# seen by the detector and never counted, one frame of ~25 people capped at 12
# boxes because max_det was 12.
IMGSZ = int(os.environ.get("DOOR_IMGSZ", "512"))
MAX_DET = int(os.environ.get("DOOR_MAX_DET", "12"))
DET_CONF = float(os.environ.get("DOOR_DET_CONF", "0.08"))
DET_IOU = float(os.environ.get("DOOR_IOU", "0.70"))
FIT_WIDTH = int(os.environ.get("DOOR_FIT_WIDTH", "640"))
# Two threads leave the camera process room to decode and paint. This laptop
# has 2 physical cores, so 4 threads only starved the camera. Measurable now
# with python -m door_counter.baseline --bench.
THREADS = int(os.environ.get("DOOR_THREADS", "2"))

PALETTE = (
    (120, 200, 120),
    (210, 160, 90),
    (180, 140, 230),
    (120, 190, 220),
    (140, 170, 255),
    (160, 210, 170),
)

# BGR — In toward INSIDE arrow = green, Out = red, unknown = soft blue.
COLOR_IN = (70, 200, 90)
COLOR_OUT = (55, 55, 235)
COLOR_WAIT = (200, 170, 90)


@dataclass
class DoorSettings:
    orientation: str = "horizontal"
    position: float = 0.55
    inside: str = "below"
    confidence: float = 0.40
    model_name: str = "yolo26s.pt"
    counting: bool = False


@dataclass
class FrameResult:
    image: np.ndarray
    entered: int
    exited: int
    inside: int
    visible: int
    fps: float
    events: list[Crossing]


class DoorCounter:
    """YOLO26 person detector plus ByteTrack, counted on a doorway line."""

    def __init__(self, settings: DoorSettings | None = None) -> None:
        self.settings = settings or DoorSettings()
        # Count on the frame the line is crossed. Same direction still cannot repeat.
        # A real cross counts on that frame. The short lock stops one head
        # from adding Out on the very next jitter, while a full walk back still counts.
        self.counter = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=8)
        self._model = None
        self._model_name = ""
        self._line_key: tuple | None = None
        self._trails: dict[int, deque[tuple[int, int]]] = {}
        self._fps = 0.0
        self._extra_tracks = ExtraTracks()
        self._face_detector = None
        self._face_size: tuple[int, int] | None = None
        self._overlay_boxes: list[tuple] = []
        self._overlay_size: tuple[int, int] = (0, 0)
        # Every person box the detector returned, before any filter, so a
        # skipped person can be seen in the captured frames.
        self._seen_bodies: list[tuple] = []
        self._counted_ids: set[int] = set()
        self.frame_dt: float | None = None
        self._last_started: float | None = None
        # Ids for people the tracker has not confirmed yet. See _provisional_ids.
        self._prov_memory: list[tuple[int, float, float]] = []
        self._prov_next = 400_000
        # DOOR_TRACE=1 records what the counter saw, as text, in data/trace/.
        self.trace: TraceLog | None = None
        if os.environ.get("DOOR_TRACE", "").strip().lower() in {"1", "true", "yes", "on"}:
            self.trace = TraceLog(ROOT / "data" / "trace" / f"trace-{clock.now():%Y%m%d-%H%M%S}.jsonl")
            print(f"[trace] recording to {self.trace.path}", flush=True)

    def close(self) -> None:
        self._model = None
        if self.trace is not None:
            self.trace.close()

    def reset(self) -> None:
        self.counter.reset()
        self._trails.clear()
        self._line_key = None
        self._extra_tracks = ExtraTracks()
        self._reset_motion_tracker()

    def _reset_motion_tracker(self) -> None:
        predictor = getattr(self._model, "predictor", None)
        if predictor is None:
            return
        for tracker in getattr(predictor, "trackers", []):
            if hasattr(tracker, "reset"):
                tracker.reset()

    def _ensure_model(self, model_name: str):
        if self._model is not None and self._model_name == model_name:
            return self._model
        use_os_certificates()
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(THREADS)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        cv2.setNumThreads(1)

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        # The doorway fine-tune was trained on bad auto-labels: it boxed empty
        # carpet and missed the person. The base YOLO26s box covers the body.
        requested = resolve_model_path(model_name)
        self._model = YOLO(str(requested))
        try:
            self._model.fuse()
        except Exception:
            pass
        self._model_name = requested.name
        self.counter.retarget()
        self._trails.clear()
        self._extra_tracks = ExtraTracks()
        return self._model

    def process(
        self,
        frame: np.ndarray,
        settings: DoorSettings,
        *,
        annotate: bool = True,
    ) -> FrameResult:
        started = time.perf_counter()
        # Seconds since the last picture. The counter measures "a moment ago" in
        # seconds, so it behaves the same at 5 pictures a second as at 30.
        # frame_dt is set when the pictures come from a file and wall time means nothing.
        gap = self.frame_dt if self.frame_dt else (started - self._last_started if self._last_started else None)
        self._last_started = started
        self.settings = settings
        model = self._ensure_model(settings.model_name)
        height, width = frame.shape[:2]
        line = door_line(width, height, settings.orientation, settings.position)
        sign = inside_sign(settings.orientation, settings.inside)
        line_key = (
            settings.orientation,
            round(settings.position, 3),
            settings.inside,
            width,
            height,
        )
        if self._line_key != line_key:
            self.counter.retarget()
            self._trails.clear()
            self._line_key = line_key

        tracker = _tracker_path(os.environ.get("DOOR_TRACK_HIGH", "").strip())
        # IMGSZ and FIT_WIDTH move together — a 640-wide picture letterboxed to
        # 512 loses detail twice. imgsz 640 measured a third slower on this CPU.
        predicted = model.track(
            frame,
            persist=True,
            tracker=tracker,
            conf=DET_CONF,
            iou=DET_IOU,
            classes=[PERSON_CLASS, *sorted(ANIMAL_CLASSES)],
            imgsz=IMGSZ,
            max_det=MAX_DET,
            device="cpu",
            verbose=False,
        )[0]
        people, boxes = self._humans(predicted, frame, max(0.18, settings.confidence * 0.55))
        events = []
        if settings.counting:
            events = self.counter.update(people, line, sign, dt=gap)
        if self.trace is not None:
            self._write_trace(width, height, settings, people, events, len(boxes), gap)

        styled = []
        for box in boxes:
            tid = int(box[0])
            direction = self.counter.direction_for(tid, line, sign) if settings.counting else ""
            fx = float(box[8]) if len(box) > 9 else float(box[6])
            fy = float(box[9]) if len(box) > 9 else float(box[7])
            styled.append((*box[:8], direction, fx, fy))

        elapsed = max(time.perf_counter() - started, 1e-6)
        instantaneous = 1.0 / elapsed
        self._fps = instantaneous if self._fps == 0 else (self._fps * 0.85) + (instantaneous * 0.15)

        self._overlay_boxes = styled
        self._overlay_size = (width, height)
        # The camera process draws the ring. Drawing it again here only
        # added time between the person and the count.
        annotated = (
            self._draw(
                frame,
                styled,
                line,
                sign,
                self.counter.entered,
                self.counter.exited,
            )
            if annotate
            else frame
        )
        return FrameResult(
            image=annotated,
            entered=self.counter.entered,
            exited=self.counter.exited,
            inside=max(0, self.counter.entered - self.counter.exited),
            visible=len(boxes),
            fps=self._fps,
            events=events,
        )

    def overlay(
        self,
        frame: np.ndarray,
        settings: DoorSettings,
        boxes: list | None = None,
        box_size: tuple[int, int] | None = None,
        entered: int | None = None,
        exited: int | None = None,
    ) -> np.ndarray:
        """Draw the door line and the latest people on a fresh camera frame."""
        height, width = frame.shape[:2]
        line = door_line(width, height, settings.orientation, settings.position)
        sign = inside_sign(settings.orientation, settings.inside)
        if boxes is None:
            boxes = self._overlay_boxes
            box_size = self._overlay_size
            entered = self.counter.entered
            exited = self.counter.exited
        # The caller owns this frame. Copying a full hallway picture here was
        # enough, with the JPEG, to drop the live view to a few frames a second.
        canvas = frame
        for item in self._scaled_boxes(width, height, boxes, box_size):
            tid, x1, y1, x2, y2, _confidence, hx, hy, direction = self._box_parts(item)
            self._mark_head(
                canvas, x1, y1, x2, y2, self._box_color(direction, tid), direction, hx, hy
            )
        self._draw_line(canvas, line, sign)
        return canvas

    def _scaled_boxes(
        self,
        width: int,
        height: int,
        boxes: list | None = None,
        box_size: tuple[int, int] | None = None,
    ) -> list[tuple]:
        src_w, src_h = box_size or self._overlay_size
        boxes = self._overlay_boxes if boxes is None else boxes
        if src_w <= 0 or src_h <= 0 or (src_w, src_h) == (width, height):
            return boxes
        sx = width / src_w
        sy = height / src_h
        scaled = []
        for item in boxes:
            tid, x1, y1, x2, y2, confidence, foot_x, foot_y, direction = self._box_parts(item)
            scaled.append(
                (
                    tid,
                    x1 * sx,
                    y1 * sy,
                    x2 * sx,
                    y2 * sy,
                    confidence,
                    foot_x * sx,
                    foot_y * sy,
                    direction,
                )
            )
        return scaled

    @staticmethod
    def _box_parts(item: tuple) -> tuple:
        tid, x1, y1, x2, y2, confidence, foot_x, foot_y = item[:8]
        direction = str(item[8]) if len(item) > 8 else ""
        return (
            int(tid),
            float(x1),
            float(y1),
            float(x2),
            float(y2),
            float(confidence),
            float(foot_x),
            float(foot_y),
            direction,
        )

    @staticmethod
    def _box_color(direction: str, tid: int) -> tuple[int, int, int]:
        if direction == "in":
            return COLOR_IN
        if direction == "out":
            return COLOR_OUT
        return COLOR_WAIT

    def _humans(
        self,
        predicted,
        frame: np.ndarray,
        adult_confidence: float,
    ) -> tuple[list[tuple[int, float, float]], list[tuple]]:
        detections = self._read_detections(predicted)
        height, width = frame.shape[:2]
        humans = human_detections(detections, adult_confidence, height)
        # A second face model on every empty frame kept the walk a step behind
        # the person. The body box is the detection.
        faces: list[tuple[float, float, float, float]] = []
        counted = split_carried_people(
            humans,
            faces,
            width,
            height,
            self._extra_tracks,
        )
        people = []
        boxes = []
        for person in counted:
            located = head_box(
                person.x1, person.y1, person.x2, person.y2, frame_height=height
            )
            if located is None:
                continue
            hx1, hy1, hx2, hy2, hx, hy = located
            # The ring and the count point are the skull. The feet stay on the
            # body so a head that is already past the line can still be counted
            # once, from the direction of the walk.
            fx = (person.x1 + person.x2) / 2.0
            fy = float(person.y2)
            people.append((person.track_id, fx, fy, hx, hy, hx, hy))
            boxes.append(
                (person.track_id, hx1, hy1, hx2, hy2, person.confidence, hx, hy, fx, fy)
            )
        self._counted_ids = {int(entry[0]) for entry in people}
        return people, boxes

    def _provisional_ids(self, xyxy) -> list[int]:
        """Stable ids for people the tracker has not confirmed yet.

        On a frame where the tracker returns nothing, the detections come back
        with no id. They used to be numbered 0, 1, 2 by their place in the list,
        so "id 0" could be one person on one frame and somebody else a moment
        later, which the counter reads as a person jumping across the hall.
        Here each box keeps its id from the last such frame while it stays close,
        and a person who is not close to any gets a new id that is never reused.
        """
        taken: set[int] = set()
        ids: list[int] = []
        points: list[tuple[int, float, float]] = []
        order = sorted(range(len(xyxy)), key=lambda i: -(float(xyxy[i][3]) - float(xyxy[i][1])))
        chosen: dict[int, int] = {}
        for index in order:
            x1, y1, x2, y2 = (float(v) for v in xyxy[index])
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            best, best_distance = None, 90.0
            for ident, mx, my in self._prov_memory:
                if ident in taken:
                    continue
                distance = ((cx - mx) ** 2 + (cy - my) ** 2) ** 0.5
                if distance < best_distance:
                    best, best_distance = ident, distance
            if best is None:
                best = self._prov_next
                self._prov_next += 1
            taken.add(best)
            chosen[index] = best
            points.append((best, cx, cy))
        for index in range(len(xyxy)):
            ids.append(chosen[index])
        self._prov_memory = points
        return ids

    def _write_trace(
        self, width: int, height: int, settings, people: list, events: list, visible: int, dt: float | None = None
    ) -> None:
        if self.trace is None:
            return
        self.trace.header(
            width=width,
            height=height,
            orientation=settings.orientation,
            position=settings.position,
            inside=settings.inside,
            deadband=5,
            confirm_hits=1,
            cool_frames=8,
            confidence=settings.confidence,
            model=self._model_name,
            imgsz=IMGSZ,
            det_conf=DET_CONF,
            max_det=MAX_DET,
            track_high=os.environ.get("DOOR_TRACK_HIGH", "") or "0.25 (default)",
            started=clock.stamp(),
        )
        used = self._counted_ids
        raw = [(b[0], b[1], b[2], b[3], b[4], b[5], 1 if b[0] in used else 0) for b in self._seen_bodies]
        self.trace.frame(raw, people, [(e.direction, e.track_id) for e in events], visible, dt)

    def _read_detections(self, predicted) -> list[Detection]:
        result_boxes = getattr(predicted, "boxes", None)
        if result_boxes is None or len(result_boxes) == 0:
            self._seen_bodies = []
            self._prov_memory = []
            return []
        xyxy = result_boxes.xyxy.detach().cpu().numpy()
        if result_boxes.id is None:
            track_ids = self._provisional_ids(xyxy)
        else:
            self._prov_memory = []
            track_ids = result_boxes.id.detach().cpu().numpy().astype(int)
        classes = result_boxes.cls.detach().cpu().numpy().astype(int)
        confidences = result_boxes.conf.detach().cpu().numpy()
        detections: list[Detection] = []
        seen: list[tuple] = []
        for box, track_id, class_id, confidence in zip(xyxy, track_ids, classes, confidences):
            x1, y1, x2, y2 = (float(value) for value in box)
            if class_id == PERSON_CLASS:
                # Kept even when the tracker has no id yet: an unconfirmed
                # person is exactly who the count goes on to miss.
                seen.append((int(track_id), x1, y1, x2, y2, float(confidence)))
            if track_id < 0:
                continue
            detections.append(
                Detection(int(track_id), int(class_id), float(confidence), x1, y1, x2, y2)
            )
        self._seen_bodies = seen
        return detections

    def _find_faces(self, frame: np.ndarray) -> list[tuple[float, float, float, float]]:
        detector = self._face_network()
        if detector is None:
            return []
        height, width = frame.shape[:2]
        if self._face_size != (width, height):
            detector.setInputSize((width, height))
            self._face_size = (width, height)
        found = detector.detect(frame)
        rows = found[1] if isinstance(found, tuple) else found
        if rows is None:
            return []
        faces: list[tuple[float, float, float, float]] = []
        for row in rows:
            x, y, w, h = (float(value) for value in row[:4])
            if w < 18 or h < 18:
                continue
            x1 = max(0.0, x)
            y1 = max(0.0, y)
            x2 = min(float(width - 1), x + w)
            y2 = min(float(height - 1), y + h)
            faces.append((x1, y1, x2, y2))
        return faces

    def _face_network(self):
        if self._face_detector is not None:
            return self._face_detector
        weights = FACE_DIR / "face_detection_yunet_2023mar.onnx"
        if not weights.is_file():
            return None
        self._face_detector = cv2.FaceDetectorYN.create(str(weights), "", (320, 240), 0.6, 0.3, 50)
        return self._face_detector

    def _draw(
        self,
        frame: np.ndarray,
        boxes: list[tuple],
        line: Line,
        sign: int,
        entered: int,
        exited: int,
    ) -> np.ndarray:
        canvas = frame.copy()
        active = set()
        for item in boxes:
            tid, x1, y1, x2, y2, _confidence, hx, hy, direction = self._box_parts(item)
            active.add(tid)
            trail = self._trails.setdefault(tid, deque(maxlen=8))
            trail.append((int(hx), int(hy)))
            color = self._box_color(direction, tid)
            self._mark_head(canvas, x1, y1, x2, y2, color, direction, hx, hy)
            points = list(trail)
            if len(points) >= 2:
                cv2.polylines(canvas, [np.array(points, dtype=np.int32)], False, color, 1, cv2.LINE_AA)

        for tid in [key for key in self._trails if key not in active]:
            self._trails.pop(tid, None)

        self._draw_line(canvas, line, sign)
        return canvas

    def _mark_head(
        self,
        canvas: np.ndarray,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: tuple[int, int, int],
        direction: str,
        hx: float | None = None,
        hy: float | None = None,
    ) -> None:
        """Corner lock on the skull. The dot is the point that crosses the line."""
        left = int(round(min(x1, x2)))
        top = int(round(min(y1, y2)))
        right = int(round(max(x1, x2)))
        bottom = int(round(max(y1, y2)))
        if right - left < 22:
            mid = (left + right) // 2
            left, right = mid - 12, mid + 12
        if bottom - top < 22:
            mid = (top + bottom) // 2
            top, bottom = mid - 14, mid + 14
        arm = max(10, min(18, (right - left) // 2))

        def _corner(x: int, y: int, dx: int, dy: int, ink: tuple[int, int, int], thick: int) -> None:
            cv2.line(canvas, (x, y), (x + dx * arm, y), ink, thick, cv2.LINE_AA)
            cv2.line(canvas, (x, y), (x, y + dy * arm), ink, thick, cv2.LINE_AA)

        for x, y, dx, dy in (
            (left, top, 1, 1),
            (right, top, -1, 1),
            (left, bottom, 1, -1),
            (right, bottom, -1, -1),
        ):
            _corner(x, y, dx, dy, (255, 255, 255), 4)
            _corner(x, y, dx, dy, color, 2)
        if hx is not None and hy is not None:
            cv2.circle(
                canvas,
                (int(round(hx)), int(round(hy))),
                2,
                color,
                -1,
                cv2.LINE_AA,
            )
        if direction == "in":
            self._label(canvas, "IN", right + 6, top + 12, color)
        elif direction == "out":
            self._label(canvas, "OUT", right + 6, top + 12, color)

    def _draw_line(self, canvas: np.ndarray, line: Line, sign: int) -> None:
        p1 = (int(line.x1), int(line.y1))
        p2 = (int(line.x2), int(line.y2))
        cv2.line(canvas, p1, p2, (26, 26, 26), 7, cv2.LINE_AA)
        cv2.line(canvas, p1, p2, (51, 150, 247), 3, cv2.LINE_AA)
        nx, ny = inside_normal(line, sign)
        # Keep the words off the middle of the carpet, where people walk.
        horizontal = abs(line.x2 - line.x1) >= abs(line.y2 - line.y1)
        if horizontal:
            anchor_x = max(line.x1, line.x2) - 78.0
            anchor_y = (line.y1 + line.y2) / 2.0
        else:
            anchor_x = (line.x1 + line.x2) / 2.0
            anchor_y = min(line.y1, line.y2) + 78.0
        tip = (int(anchor_x + nx * 22), int(anchor_y + ny * 22))
        base = (int(anchor_x + nx * 6), int(anchor_y + ny * 6))
        cv2.arrowedLine(canvas, base, tip, COLOR_IN, 2, cv2.LINE_AA, tipLength=0.35)
        self._label(canvas, "IN", tip[0] + 6, tip[1], COLOR_IN)
        out = (int(anchor_x - nx * 22), int(anchor_y - ny * 22))
        self._label(canvas, "OUT", out[0] + 6, out[1], COLOR_OUT)

    @staticmethod
    def _label(canvas: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.5
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
        x = max(4, min(x, canvas.shape[1] - tw - 8))
        y = max(th + 6, min(y, canvas.shape[0] - 6))
        cv2.rectangle(
            canvas,
            (x - 4, y - th - 6),
            (x + tw + 4, y + baseline),
            (16, 20, 24),
            -1,
        )
        cv2.putText(canvas, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)

    @staticmethod
    def _draw_hud(canvas: np.ndarray, entered: int, exited: int) -> None:
        """Counts stay on the page. Nothing is drawn over the camera picture."""
        return


def resolve_model_path(model_name: str | None, model_dir: Path | None = None) -> Path:
    """The weights to load from the models folder.

    A .pt file works, and so does an exported OpenVINO folder such as
    yolo26s_openvino_model (a folder holding an .xml). Anything else falls back
    to the base yolo26s.pt, as before. Before, only files were accepted, so an
    OpenVINO export would have been ignored without a word.
    """
    folder = MODEL_DIR if model_dir is None else model_dir
    requested = folder / (model_name or "yolo26s.pt")
    if requested.is_file() or (requested.is_dir() and any(requested.glob("*.xml"))):
        return requested
    return folder / "yolo26s.pt"


@lru_cache(maxsize=8)
def _tracker_path(track_high: str = "") -> str:
    """The tracker settings file. DOOR_TRACK_HIGH tries another score a person needs to start a track.

    A person whose detector score stays under that number never gets a track, so
    the counter never sees them cross. The shipped value is 0.25; lowering it is
    an experiment, so this writes a copy of the file instead of editing it.
    """
    if not TRACKER_CFG.is_file():
        return "bytetrack.yaml"
    try:
        value = float(track_high)
    except ValueError:
        return str(TRACKER_CFG)
    if not 0.05 <= value <= 0.9:
        return str(TRACKER_CFG)
    target = ROOT / "data" / "trace" / f"tracker-high-{value:g}.yaml"
    if not target.is_file():
        text = re.sub(
            r"^track_high_thresh:.*$", f"track_high_thresh: {value:g}", TRACKER_CFG.read_text(encoding="utf-8"), flags=re.M
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return str(target)


def fit_frame(frame: np.ndarray, max_width: int = FIT_WIDTH) -> np.ndarray:
    """Shrink a hallway frame before paint and detection.

    The model letterboxes to IMGSZ anyway. Encoding the full camera picture
    was the stall: a few frames a second, and the ring arrived late.
    """
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    scale = max_width / width
    return cv2.resize(
        frame,
        (max_width, max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_LINEAR,
    )
