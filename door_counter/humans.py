"""Keep humans only, and count a carried child as a separate person.

Dogs, cats, and other animals are ignored. A second face on someone who is
carrying a child becomes its own crossing, using the carrier's feet so both
are counted when they pass the doorway.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

PERSON_CLASS = 0
ANIMAL_CLASSES = frozenset(range(15, 24))
CHILD_CONFIDENCE = 0.20


@dataclass(frozen=True)
class Detection:
    track_id: int
    class_id: int
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class CountedPerson:
    track_id: int
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    foot_x: float
    foot_y: float


def _area(x1: float, y1: float, x2: float, y2: float) -> float:
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _iou(a: Detection, b: Detection) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = _area(ix1, iy1, ix2, iy2)
    union = _area(a.x1, a.y1, a.x2, a.y2) + _area(b.x1, b.y1, b.x2, b.y2) - inter
    if union <= 0:
        return 0.0
    return inter / union


def human_detections(
    detections: list[Detection],
    adult_confidence: float,
    frame_height: int,
) -> list[Detection]:
    """Person boxes only. A box that is really a pet is removed."""
    animals = [item for item in detections if item.class_id in ANIMAL_CLASSES]
    kept: list[Detection] = []
    for item in detections:
        if item.class_id != PERSON_CLASS or item.track_id < 0:
            continue
        height = item.y2 - item.y1
        # Someone at the far end of the hall is a short box. Keep them if the
        # score is real. A person close to the camera still has to clear the
        # adult score.
        small = height < frame_height * 0.28
        if item.confidence < (0.12 if small else adult_confidence):
            continue
        hidden_pet = any(
            _iou(item, animal) > 0.45 and animal.confidence + 0.05 >= item.confidence
            for animal in animals
        )
        if hidden_pet:
            continue
        kept.append(item)
    return kept


def _face_in_upper_body(face: tuple[float, float, float, float], person: Detection) -> bool:
    x1, y1, x2, y2 = face
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    width = person.x2 - person.x1
    height = person.y2 - person.y1
    in_x = person.x1 - (0.12 * width) <= cx <= person.x2 + (0.12 * width)
    in_y = person.y1 - (0.35 * height) <= cy <= person.y1 + (0.72 * height)
    return in_x and in_y


def head_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    frame_height: int = 0,
) -> tuple[float, float, float, float, float, float] | None:
    """Skull box on a standing person, or nothing.

    The mark sits on the crown. A shoe, a leg, or a chair has no skull,
    so it gets no ring and it is not counted.
    """
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    # A person walking in from the far end is small, but still a tall body.
    # Seen from behind, the shoulders are a little wide. A foot or a chair is not.
    minimum = 48.0 if frame_height <= 0 else max(48.0, frame_height * 0.065)
    # Walking out toward the camera, the body is cut off at the bottom.
    # The crown is still the top of that body. A chair does not sit on the near edge.
    at_camera = (
        frame_height > 0
        and y2 >= frame_height - 12.0
        and height >= 64.0
        and height >= width * 0.70
    )
    if not at_camera and (height < minimum or height < width * 1.15):
        return None
    # Legs or shoes at the far end are a short box with no head in it.
    # A person standing at the top of this hall is short in the picture but
    # still a body on the top edge. A chair sits lower than that.
    if (
        frame_height > 0
        and y2 < frame_height * 0.32
        and height < frame_height * 0.20
    ):
        person_at_far_end = (
            y1 <= frame_height * 0.03
            and height >= 72.0
            and height >= width * 1.35
        )
        if not person_at_far_end:
            return None
    side = max(12.0, min(width * 0.30, height * 0.15, 56.0))
    cx = (x1 + x2) / 2.0
    # The crown of the skull, not the neck.
    return cx - side / 2.0, y1, cx + side / 2.0, y1 + side, cx, y1 + side * 0.22


def _as_person(item: Detection) -> CountedPerson:
    return CountedPerson(
        track_id=item.track_id,
        confidence=item.confidence,
        x1=item.x1,
        y1=item.y1,
        x2=item.x2,
        y2=item.y2,
        foot_x=(item.x1 + item.x2) / 2.0,
        foot_y=item.y2,
    )


def _carried_person(
    owner: Detection,
    face: tuple[float, float, float, float],
    number: int,
    frame_height: int,
    frame_width: int,
) -> CountedPerson:
    x1, y1, x2, y2 = face
    pad = (x2 - x1) * 0.15
    return CountedPerson(
        track_id=owner.track_id * 1000 + number,
        confidence=max(owner.confidence, 0.5),
        x1=max(0.0, x1 - pad),
        y1=max(0.0, y1 - pad),
        x2=min(float(frame_width - 1), x2 + pad),
        y2=min(float(frame_height - 1), owner.y2),
        foot_x=(owner.x1 + owner.x2) / 2.0,
        foot_y=owner.y2,
    )


class ExtraTracks:
    """Stable ids for a person the body detector missed, matched by face position."""

    def __init__(self) -> None:
        self._memory: list[tuple[int, float, float]] = []
        self._next = 200_000

    def id_near(self, cx: float, cy: float) -> int:
        best_id = None
        best_distance = 90.0
        for track_id, x, y in self._memory:
            distance = math.hypot(cx - x, cy - y)
            if distance < best_distance:
                best_id = track_id
                best_distance = distance
        if best_id is None:
            best_id = self._next
            self._next += 1
        return best_id

    def remember(self, points: list[tuple[int, float, float]]) -> None:
        self._memory = points


def split_carried_people(
    humans: list[Detection],
    faces: list[tuple[float, float, float, float]],
    frame_width: int,
    frame_height: int,
    extras: ExtraTracks,
) -> list[CountedPerson]:
    """One body with two faces counts as two people. The extra one is the carried child."""
    usable = [face for face in faces if (face[3] - face[1]) >= 18]
    buckets: dict[int, list[tuple[float, float, float, float]]] = {
        person.track_id: [] for person in humans
    }
    claimed: set[int] = set()
    by_smallest = sorted(humans, key=lambda person: _area(person.x1, person.y1, person.x2, person.y2))
    for index, face in enumerate(usable):
        for person in by_smallest:
            if _face_in_upper_body(face, person):
                buckets[person.track_id].append(face)
                claimed.add(index)
                break

    counted = [_as_person(person) for person in humans]
    for person in humans:
        faces_here = sorted(buckets[person.track_id], key=lambda face: _area(*face), reverse=True)
        for number, face in enumerate(faces_here[1:], start=1):
            counted.append(_carried_person(person, face, number, frame_height, frame_width))

    remembered: list[tuple[int, float, float]] = []
    for index, face in enumerate(usable):
        if index in claimed:
            continue
        x1, y1, x2, y2 = face
        height = y2 - y1
        if height < 24:
            continue
        cx = (x1 + x2) / 2.0
        track_id = extras.id_near(cx, (y1 + y2) / 2.0)
        foot_y = min(float(frame_height - 1), y2 + height * 2.4)
        counted.append(
            CountedPerson(
                track_id=track_id,
                confidence=0.45,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=foot_y,
                foot_x=cx,
                foot_y=foot_y,
            )
        )
        remembered.append((track_id, cx, (y1 + y2) / 2.0))
    extras.remember(remembered)
    return counted
