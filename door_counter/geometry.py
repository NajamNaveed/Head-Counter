"""Door-line crossing logic.

Simple tripwire: body point changes side of the doorway line → one count.
Same person cannot double-count the same direction until they reverse or leave.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


# Label swap between two bodies: the labels must be off by this many pixels as given,
# and fit at most this share of that misfit once crossed over.
_SWAP_MIN_MISFIT = 60.0
_SWAP_RATIO = 0.4
_SWAP_MIN_SPEED = 6.0


@dataclass(frozen=True)
class Line:
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class Crossing:
    track_id: int
    direction: str  # "in" or "out"


@dataclass
class _Track:
    cx: float
    cy: float
    side: int
    missing: int = 0
    cool_down: int = 0
    last_dir: str = ""
    person_key: int = 0
    path: list | None = None
    along: float = 0.0
    pending_dir: str = ""
    pending_side: int = 0
    hx: float | None = None
    hy: float | None = None
    head_side: int = 0
    hold_side: int = 0
    vx: float = 0.0
    vy: float = 0.0
    born: int = 0


@dataclass
class _Ghost:
    """A person who has been counted, followed by position alone.

    The tracker may hand a person a new id while they are still standing on the
    line. The id is new but the body is not, so it must not be counted again.
    The ghost remembers where the counted body was and where it was heading, and
    hands "already counted" to whichever new id turns up there.
    """

    key: int
    direction: str
    label: int
    hx: float
    hy: float
    fx: float
    fy: float
    vx: float = 0.0
    vy: float = 0.0
    missing: int = 0
    born: int = 0


import os as _os

# How long "just counted" lasts, in seconds, so it means the same thing at any speed.
_RECENT_SECONDS = float(_os.environ.get("DOOR_RECENT_S", "0.8"))
_COOL_SECONDS = float(_os.environ.get("DOOR_COOL_S", "0.5"))
_GHOST_GATE = 0.25  # share of the body's height a new id may sit from where the counted body should be
_GHOST_MIN_GATE = 50.0
_GHOST_MAX_GATE = 170.0
_GHOST_LOST_SECONDS = 1.2
_GHOST_LIFE_SECONDS = 10.0


def door_line(
    width: int,
    height: int,
    orientation: str,
    position: float,
    inset: float = 0.0,
) -> Line:
    """Build a doorway segment. `position` is 0..1 across the frame."""
    position = min(0.95, max(0.05, position))
    inset = min(0.4, max(0.0, inset))
    if orientation == "vertical":
        x = width * position
        return Line(x, height * inset, x, height * (1.0 - inset))
    y = height * position
    return Line(width * inset, y, width * (1.0 - inset), y)


def inside_sign(orientation: str, inside: str) -> int:
    """Return the geometry sign that means 'inside the room'.

    Horizontal line points left to right: below is +, above is -.
    Vertical line points top to bottom: left is +, right is -.
    """
    if orientation == "vertical":
        return 1 if inside == "left" else -1
    return 1 if inside == "below" else -1


def _cross(ox: float, oy: float, px: float, py: float, qx: float, qy: float) -> float:
    return (px - ox) * (qy - oy) - (py - oy) * (qx - ox)


def side_of(line: Line, x: float, y: float, deadband: float) -> int:
    """+1 / -1 for a point clear of the line, else 0 while inside the deadband."""
    dx = line.x2 - line.x1
    dy = line.y2 - line.y1
    length = math.hypot(dx, dy) or 1.0
    signed = _cross(line.x1, line.y1, line.x2, line.y2, x, y)
    if abs(signed) / length < deadband:
        return 0
    return 1 if signed > 0 else -1


def _raw_side(line: Line, x: float, y: float) -> int:
    signed = _cross(line.x1, line.y1, line.x2, line.y2, x, y)
    if signed == 0:
        return 0
    return 1 if signed > 0 else -1


def _ends(person: tuple) -> tuple[tuple[float, float], tuple[float, float]]:
    """Feet and head. A 3-tuple has only the counting point."""
    foot = (float(person[1]), float(person[2]))
    if len(person) >= 5:
        return foot, (float(person[3]), float(person[4]))
    return foot, foot


def crossing_point(
    head_x: float,
    head_y: float,
    foot_x: float,
    foot_y: float,
) -> tuple[float, float]:
    """Upper body. The crown is drawn; this is what crosses the line.

    On this hallway the skull can stay inside while the person has already
    walked out toward the camera. The shoes are not the count.
    """
    span = float(foot_y) - float(head_y)
    if span < 18.0:
        return float(head_x), float(head_y)
    return float(head_x), float(head_y) + (span * 0.42)


def _separate_walk(
    track: "_Track | None",
    current: int,
    x: float,
    y: float,
    minimum: float = 36.0,
) -> bool:
    """True when this body was seen on the other side and then crossed.

    A new tracker id sitting on the last count is still one person.
    The next person in a queue was already on the other side of the line.
    """
    if track is None or current == 0:
        return False
    best = 0.0
    if track.side != 0 and track.side != current:
        best = math.hypot(track.cx - x, track.cy - y)
    for px, py, ps in track.path or []:
        if ps != 0 and ps != current:
            best = max(best, math.hypot(float(px) - x, float(py) - y))
    return best >= minimum


def _person_points(person: tuple) -> tuple[int, float, float, int]:
    """Return track_id, counting-point x/y, and a clear side hint source.

    Prefer body center (overhead cams). Else blend head+feet. Else feet.
    """
    track_id = int(person[0])
    foot_x, foot_y = float(person[1]), float(person[2])
    if len(person) >= 7:
        return track_id, float(person[5]), float(person[6]), 1
    if len(person) >= 5:
        head_x, head_y = float(person[3]), float(person[4])
        return track_id, head_x, head_y, 0
    return track_id, foot_x, foot_y, 0


def _on_span(line: Line, x: float, y: float, pad: float | None = None) -> bool:
    horizontal = abs(line.x2 - line.x1) >= abs(line.y2 - line.y1)
    span = abs(line.x2 - line.x1) if horizontal else abs(line.y2 - line.y1)
    if pad is None:
        pad = max(40.0, min(120.0, span * 0.2))
    if horizontal:
        return min(line.x1, line.x2) - pad <= x <= max(line.x1, line.x2) + pad
    return min(line.y1, line.y2) - pad <= y <= max(line.y1, line.y2) + pad


def _segments_cross(ax: float, ay: float, bx: float, by: float, line: Line) -> bool:
    d1 = _cross(line.x1, line.y1, line.x2, line.y2, ax, ay)
    d2 = _cross(line.x1, line.y1, line.x2, line.y2, bx, by)
    d3 = _cross(ax, ay, bx, by, line.x1, line.y1)
    d4 = _cross(ax, ay, bx, by, line.x2, line.y2)
    return d1 * d2 < 0 and d3 * d4 < 0


def _line_distance(line: Line, x: float, y: float) -> float:
    dx = line.x2 - line.x1
    dy = line.y2 - line.y1
    length = math.hypot(dx, dy) or 1.0
    return abs(_cross(line.x1, line.y1, line.x2, line.y2, x, y)) / length


def inside_normal(line: Line, sign: int) -> tuple[float, float]:
    dx = line.x2 - line.x1
    dy = line.y2 - line.y1
    length = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / length, dx / length
    if sign < 0:
        nx, ny = -nx, -ny
    return nx, ny


class PeopleCounter:
    """Counts doorway crossings from tracked body points."""

    def __init__(
        self,
        deadband: float = 4.0,
        max_missing: int = 45,
        confirm_hits: int = 1,
        cool_frames: int = 8,
    ) -> None:
        self.deadband = deadband
        self.max_missing = max_missing
        self.confirm_hits = max(1, confirm_hits)
        self.cool_frames = max(0, cool_frames)
        self.tracks: dict[int, _Track] = {}
        self.entered = 0
        self.exited = 0
        self.events: list[Crossing] = []
        self._last_dir: dict[int, str] = {}
        # Last accepted count: direction and where it happened. A second
        # direction a few pixels away is the same walk, not a return.
        self._last_pos: tuple[str, float, float] | None = None
        self._last_key: int | None = None
        # (direction, x, y, frames_left, person_key, ttl)
        self._recent: list[tuple[str, float, float, int, int, int]] = []
        # Person keys handed out after a label swap. Far above any tracker id,
        # so a key can never be mistaken for somebody's label.
        self._next_key = 1_000_000
        self._ghosts: list[_Ghost] = []
        self._points: dict[int, tuple[tuple[float, float], tuple[float, float]]] = {}
        self._frame = 0
        self._dt = 0.2

    def reset(self) -> None:
        self.tracks.clear()
        self._last_dir.clear()
        self._last_pos = None
        self._last_key = None
        self._recent.clear()
        self._ghosts.clear()
        self.entered = 0
        self.exited = 0
        self.events.clear()

    def retarget(self) -> None:
        self.tracks.clear()
        self._last_dir.clear()
        self._last_pos = None
        self._last_key = None
        self._recent.clear()
        self._ghosts.clear()

    def inside_count(self, sign: int) -> int:
        return sum(
            1
            for track in self.tracks.values()
            if track.missing == 0 and track.side == sign
        )

    def direction_for(self, track_id: int, line: Line, sign: int) -> str:
        """'in' / 'out' only after that head has actually been counted."""
        track = self.tracks.get(track_id)
        if track is not None and track.last_dir in {"in", "out"}:
            return track.last_dir
        key = int(getattr(track, "person_key", 0) or track_id) if track is not None else track_id
        remembered = self._last_dir.get(key) or self._last_dir.get(track_id) or ""
        if remembered in {"in", "out"}:
            return remembered
        return ""

    def update(
        self,
        people: list[tuple],
        line: Line,
        sign: int,
        dt: float | None = None,
    ) -> list[Crossing]:
        seen: set[int] = set()
        fresh: list[Crossing] = []
        self._batch: list[tuple[int, str, float, float]] = []
        self._tick_locks()
        self._frame += 1
        if dt is not None and 0.0 < dt < 5.0:
            self._dt = 0.7 * self._dt + 0.3 * dt

        band = min(5.0, max(2.0, self.deadband))
        newcomers: list[tuple[int, float, float, int]] = []
        self._points = {int(person[0]): _ends(person) for person in people}
        self._untangle(people)
        self._follow_ghosts(people, line)

        for person in people:
            track_id, cx, cy, _kind = _person_points(person)
            foot, head = _ends(person)
            seen.add(track_id)
            side = side_of(line, cx, cy, band)
            if side == 0:
                side = _raw_side(line, cx, cy)
            track = self.tracks.get(track_id)
            if track is None:
                newcomers.append((track_id, cx, cy, side, foot, head))
                continue

            if track.missing >= 1 and self._is_someone_else(track, cx, cy):
                # Same id, but not where this person would be by now. It is
                # where the last one was last seen: the next person has been
                # given the old id. Start them fresh so they can count.
                self._last_dir.pop(track_id, None)
                self._last_dir.pop(int(track.person_key or track_id), None)
                key = self._next_key
                self._next_key += 1
                track = _Track(
                    cx=cx,
                    cy=cy,
                    side=side,
                    path=[(cx, cy, side)] if side != 0 else [],
                    person_key=key,
                    hx=float(head[0]),
                    hy=float(head[1]),
                    head_side=_raw_side(line, float(head[0]), float(head[1])),
                    born=self._frame,
                )
                self.tracks[track_id] = track
            track.missing = 0
            track.vx = 0.5 * track.vx + 0.5 * (cx - track.cx)
            track.vy = 0.5 * track.vy + 0.5 * (cy - track.cy)
            self._take_pending(track, track_id, side, cx, cy, line, sign, fresh)
            crossed = self._side_flip(track, cx, cy, side, line)
            counted = False
            if crossed is not None:
                counted = self._record(track_id, crossed, sign, fresh, cx, cy, line, track)
            if not counted:
                head_side = self._head_cross(track, head, cx, cy, side, line)
                if head_side is not None:
                    counted = self._record(
                        track_id, head_side, sign, fresh, float(head[0]), float(head[1]), line, track
                    )
            if not counted:
                self._count_along(track, track_id, cx, cy, foot, head, line, sign, fresh)

            if track.path is None:
                track.path = []
            if side != 0:
                track.path.append((cx, cy, side))
                track.path = track.path[-16:]
                track.cx, track.cy, track.side = cx, cy, side
            track.hx, track.hy = float(head[0]), float(head[1])
            track.head_side = _raw_side(line, float(head[0]), float(head[1]))

        for track_id, cx, cy, side, foot, head in newcomers:
            donor_id = self._donor(cx, cy, seen)
            if donor_id is None:
                seed = [(cx, cy, side)] if side != 0 else []
                self.tracks[track_id] = _Track(
                    cx=cx,
                    cy=cy,
                    side=side,
                    path=seed,
                    person_key=track_id,
                    hx=float(head[0]),
                    hy=float(head[1]),
                    head_side=_raw_side(line, float(head[0]), float(head[1])),
                )
                continue

            donor = self.tracks.pop(donor_id)
            travel = math.hypot(donor.cx - cx, donor.cy - cy)
            opposite = side != 0 and donor.side != 0 and side != donor.side
            # Tracker lost the id while the person was still crossing.
            split_cross = opposite and travel >= 18 and donor.missing <= 3
            # The person was missed while they crossed. A later id on the
            # other side is still that walk, not a brand new body.
            if (
                not split_cross
                and opposite
                and travel >= 36
                and donor.missing <= 8
                and not donor.last_dir
            ):
                split_cross = True
            brief_flip = (
                donor.missing <= 2
                and travel < 48
                and not split_cross
                and abs(donor.cx - cx) < 28
            )
            incoming = "in" if side == sign else "out" if side != 0 else ""
            # Same spot, or a cross that has not been counted, or a return.
            # Anything else with a finished direction is the next person in
            # the doorway. Adopting that track used to drop their exit.
            unfinished = split_cross and not donor.last_dir
            # A short step back onto the other side can be the same person.
            # A body already finished this way, even a few pixels over, is the
            # next one in the queue.
            returning = bool(
                split_cross
                and donor.last_dir
                and donor.last_dir != incoming
                and travel < 140
            )
            same_body = unfinished or returning or (brief_flip and not donor.last_dir)
            if donor.last_dir and not same_body:
                self.tracks[donor_id] = donor
                seed = [(cx, cy, side)] if side != 0 else []
                self.tracks[track_id] = _Track(
                    cx=cx,
                    cy=cy,
                    side=side,
                    path=seed,
                    person_key=track_id,
                    hx=float(head[0]),
                    hy=float(head[1]),
                    head_side=_raw_side(line, float(head[0]), float(head[1])),
                )
                continue
            key = int(donor.person_key or donor_id) if (brief_flip or split_cross) else track_id
            if not brief_flip and not split_cross and travel >= 200:
                # Far enough to be the next visit. A small jump is the same
                # person with a new id, and must not count the same way again.
                self._last_dir.pop(donor_id, None)
                self._last_dir.pop(int(donor.person_key or donor_id), None)
                donor.last_dir = ""
                donor.cool_down = 0
                donor.along = 0.0
                donor.pending_dir = ""
                donor.pending_side = 0
                donor.path = []
                donor.side = 0
            else:
                inherited = self._last_dir.get(key) or self._last_dir.pop(donor_id, None) or ""
                if inherited and not donor.last_dir:
                    donor.last_dir = inherited
            donor.person_key = key
            if donor.path is None:
                donor.path = []

            self._take_pending(donor, track_id, side, cx, cy, line, sign, fresh)
            crossed = self._side_flip(donor, cx, cy, side, line)
            counted = False
            if crossed is not None:
                counted = self._record(track_id, crossed, sign, fresh, cx, cy, line, donor)
            if not counted:
                head_side = self._head_cross(donor, head, cx, cy, side, line)
                if head_side is not None:
                    counted = self._record(
                        track_id, head_side, sign, fresh, float(head[0]), float(head[1]), line, donor
                    )
            if not counted:
                counted = self._count_along(donor, track_id, cx, cy, foot, head, line, sign, fresh)
            if brief_flip and donor.last_dir and not counted:
                self._last_dir[track_id] = donor.last_dir
                self._last_dir[key] = donor.last_dir

            if side != 0:
                donor.path.append((cx, cy, side))
                donor.path = donor.path[-16:]
            self.tracks[track_id] = _Track(
                cx=cx if side != 0 else donor.cx,
                cy=cy if side != 0 else donor.cy,
                side=side if side != 0 else donor.side,
                cool_down=donor.cool_down,
                last_dir=donor.last_dir,
                person_key=key,
                path=list(donor.path or []),
                along=donor.along,
                pending_dir=donor.pending_dir,
                pending_side=donor.pending_side,
                hx=float(head[0]),
                hy=float(head[1]),
                head_side=_raw_side(line, float(head[0]), float(head[1])),
                hold_side=donor.hold_side,
                vx=donor.vx,
                vy=donor.vy,
            )

        for track in self.tracks.values():
            if track.born == 0:
                track.born = self._frame
        for track_id in [tid for tid in self.tracks if tid not in seen]:
            track = self.tracks[track_id]
            track.missing += 1
            # Keep the direction through a short detection gap. Clearing it
            # here made one person count Out again while they were still
            # outside the door.
            if track.missing > self.max_missing:
                key = int(track.person_key or track_id)
                del self.tracks[track_id]
                self._last_dir.pop(track_id, None)
                self._last_dir.pop(key, None)

        return fresh

    def _cool(self) -> int:
        """Frames to hold off a reverse count after a count, worth _COOL_SECONDS of time."""
        return max(2, round(_COOL_SECONDS / self._dt))

    def _is_someone_else(self, track: _Track, cx: float, cy: float) -> bool:
        """A track that went missing and came back where it was last seen, not where it was heading."""
        speed = math.hypot(track.vx, track.vy)
        if speed < 8.0:
            return False
        gap = track.missing + 1
        expected_x = track.cx + track.vx * gap
        expected_y = track.cy + track.vy * gap
        off_path = math.hypot(cx - expected_x, cy - expected_y)
        from_last = math.hypot(cx - track.cx, cy - track.cy)
        if from_last > 2.0 * speed * gap + 120.0:
            return True  # farther than anyone walking could have got in that time
        return off_path > max(90.0, 2.5 * speed) and from_last < 0.6 * off_path

    def _start_ghost(self, track_id: int, person_key: int, direction: str) -> None:
        points = self._points.get(track_id)
        if points is None:
            return
        (fx, fy), (hx, hy) = points
        for ghost in self._ghosts:
            if ghost.label == track_id or ghost.key == person_key:
                ghost.direction, ghost.hx, ghost.hy, ghost.fx, ghost.fy, ghost.missing = direction, hx, hy, fx, fy, 0
                return
        mover = self.tracks.get(track_id)
        self._ghosts.append(
            _Ghost(
                key=person_key,
                direction=direction,
                label=track_id,
                hx=hx,
                hy=hy,
                fx=fx,
                fy=fy,
                vx=mover.vx if mover is not None else 0.0,
                vy=mover.vy if mover is not None else 0.0,
                born=self._frame,
            )
        )

    def _follow_ghosts(self, people: list[tuple], line: Line) -> None:
        """Keep each counted body marked, whatever id the tracker gives it next."""
        if not self._ghosts:
            return
        here = {int(person[0]): _ends(person) for person in people}
        lost_limit = max(2, round(_GHOST_LOST_SECONDS / self._dt))
        life_limit = max(8, round(_GHOST_LIFE_SECONDS / self._dt))
        young = max(2, round(0.5 / self._dt))
        newborn = {
            tid
            for tid in here
            if tid not in self.tracks
            or (
                not self.tracks[tid].last_dir
                and 0 < self.tracks[tid].born
                and self._frame - self.tracks[tid].born <= young
            )
        }
        claimed: set[int] = set()
        keep: list[_Ghost] = []
        for ghost in self._ghosts:
            if self._frame - ghost.born > life_limit:
                continue
            if ghost.label in here:
                (fx, fy), (hx, hy) = here[ghost.label]
                gap = ghost.missing + 1
                off_path = math.hypot(hx - (ghost.hx + ghost.vx * gap), hy - (ghost.hy + ghost.vy * gap))
                body = math.hypot(ghost.fx - ghost.hx, ghost.fy - ghost.hy)
                allowed = max(110.0, 1.5 * min(_GHOST_MAX_GATE, max(_GHOST_MIN_GATE, _GHOST_GATE * body)))
                if off_path <= allowed:
                    ghost.vx, ghost.vy = 0.5 * ghost.vx + 0.5 * (hx - ghost.hx), 0.5 * ghost.vy + 0.5 * (hy - ghost.hy)
                    ghost.hx, ghost.hy, ghost.fx, ghost.fy, ghost.missing = hx, hy, fx, fy, 0
                    keep.append(ghost)
                    continue
                # The tracker has given this id to somebody else. The counted
                # body is not this one; let it look for its own new id instead.
                ghost.label = -1
            ghost.missing += 1
            if ghost.missing > lost_limit:
                continue
            keep.append(ghost)
            size = math.hypot(ghost.fx - ghost.hx, ghost.fy - ghost.hy)
            gate = min(_GHOST_MAX_GATE, max(_GHOST_MIN_GATE, _GHOST_GATE * size))
            expected_x = ghost.hx + ghost.vx * ghost.missing
            expected_y = ghost.hy + ghost.vy * ghost.missing
            best, best_distance = None, gate
            for tid in newborn - claimed:
                (cfx, cfy), (hx, hy) = here[tid]
                # The same body keeps about the same height in the picture.
                height = math.hypot(cfx - hx, cfy - hy)
                if size > 0 and not (0.6 <= height / size <= 1.7):
                    continue
                distance = math.hypot(hx - expected_x, hy - expected_y)
                if distance < best_distance:
                    best, best_distance = tid, distance
            if best is None:
                continue
            claimed.add(best)
            (fx, fy), (hx, hy) = here[best]
            ghost.label, ghost.hx, ghost.hy, ghost.fx, ghost.fy, ghost.missing = best, hx, hy, fx, fy, 0
            # The new id is the body that was already counted.
            cx, cy = (fx + hx) / 2.0, (fy + hy) / 2.0
            side = side_of(line, cx, cy, 2.0) or _raw_side(line, cx, cy)
            self.tracks[best] = _Track(
                cx=cx,
                cy=cy,
                side=side,
                cool_down=max(0, self._cool() - (self._frame - ghost.born)),
                last_dir=ghost.direction,
                person_key=ghost.key,
                path=[(cx, cy, side)] if side != 0 else [],
                hx=hx,
                hy=hy,
                head_side=_raw_side(line, hx, hy),
                vx=ghost.vx,
                vy=ghost.vy,
                born=self._frame,
            )
            self._last_dir[ghost.key] = ghost.direction
            self._last_dir[best] = ghost.direction
        self._ghosts = keep

    def _untangle(self, people: list[tuple]) -> None:
        """Undo a tracker label swap between two people.

        When two people walk in together, one a step behind the other, the
        tracker can hand each label to the other body for a frame. Read
        literally, the label that was past the line is now back behind it and
        the other label has jumped across: an Out for one person and a second
        In for the other. Each body keeps walking the way it was walking, so
        if the labels fit the bodies much better crossed over than as given,
        hand the stored histories across and let each body keep its own.
        """
        here: dict[int, tuple[float, float]] = {}
        for person in people:
            track_id, cx, cy, _kind = _person_points(person)
            here[track_id] = (cx, cy)
        ids = [tid for tid in here if tid in self.tracks and self.tracks[tid].missing == 0]
        for index, first in enumerate(ids):
            for second in ids[index + 1 :]:
                one, two = self.tracks[first], self.tracks[second]
                fx, fy = here[first]
                sx, sy = here[second]
                ox, oy = one.cx + one.vx, one.cy + one.vy
                tx, ty = two.cx + two.vx, two.cy + two.vy
                as_given = math.hypot(fx - ox, fy - oy) + math.hypot(sx - tx, sy - ty)
                crossed = math.hypot(sx - ox, sy - oy) + math.hypot(fx - tx, fy - ty)
                if as_given < _SWAP_MIN_MISFIT or crossed > _SWAP_RATIO * as_given:
                    continue
                # Both bodies must already have been walking. Two people who
                # have not moved yet cannot tell a swap from a pass.
                if min(math.hypot(one.vx, one.vy), math.hypot(two.vx, two.vy)) < _SWAP_MIN_SPEED:
                    continue
                self.tracks[first], self.tracks[second] = two, one
                remembered_first = self._last_dir.pop(first, None)
                remembered_second = self._last_dir.pop(second, None)
                if remembered_second is not None:
                    self._last_dir[first] = remembered_second
                if remembered_first is not None:
                    self._last_dir[second] = remembered_first
                # A person is remembered by a key, and until now that key was
                # also the label. After a swap a label belongs to somebody
                # else, so give each body a key of its own and carry over
                # what was remembered about it.
                moves: dict[int, int] = {}
                for body, label in ((one, first), (two, second)):
                    old_key = int(body.person_key or label)
                    new_key = self._next_key
                    self._next_key += 1
                    moves[old_key] = new_key
                    if old_key in self._last_dir and old_key not in (first, second):
                        self._last_dir[new_key] = self._last_dir.pop(old_key)
                    elif body.last_dir:
                        self._last_dir[new_key] = body.last_dir
                    body.person_key = new_key
                self._recent = [
                    (way, x, y, left, moves.get(key, key), ttl)
                    for way, x, y, left, key, ttl in self._recent
                ]
                if self._last_key in moves:
                    self._last_key = moves[self._last_key]

    def _tick_locks(self) -> None:
        kept: list[tuple[str, float, float, int, int, int]] = []
        for direction, x, y, left, key, ttl in self._recent:
            if left > 1:
                kept.append((direction, x, y, left - 1, key, ttl))
        self._recent = kept
        for track in self.tracks.values():
            if track.cool_down > 0:
                track.cool_down -= 1

    def _side_flip(
        self,
        track: _Track,
        cx: float,
        cy: float,
        side: int,
        line: Line,
    ) -> int | None:
        """Return the new side when the body has clearly crossed the line."""
        if side == 0:
            return None
        prev_side = track.side
        path = track.path or []

        # Prefer a stored sample from the other side (handles sparse YOLO).
        for px, py, ps in reversed(path):
            if ps == 0 or ps == side:
                continue
            if not (_on_span(line, cx, cy) or _on_span(line, px, py)):
                continue
            travel = math.hypot(cx - px, cy - py)
            if _segments_cross(px, py, cx, cy, line) or travel >= 6:
                return side
            break

        if prev_side == 0 or prev_side == side:
            return None
        if not (_on_span(line, cx, cy) or _on_span(line, track.cx, track.cy)):
            return None
        travel = math.hypot(cx - track.cx, cy - track.cy)
        if _segments_cross(track.cx, track.cy, cx, cy, line) or travel >= 6:
            return side
        return None

    def _head_cross(
        self,
        track: _Track,
        head: tuple[float, float],
        cx: float,
        cy: float,
        body_side: int,
        line: Line,
    ) -> int | None:
        """Count the skull once it has gone through the line.

        The bracket sits on the head, so that is the cross a person sees.
        The upper body can still be on the old side for a sample. A box that
        only grows over the line leaves that body far on the old side.
        """
        if track.hx is None or track.hy is None or track.head_side == 0:
            return None
        hx, hy = float(head[0]), float(head[1])
        head_side = _raw_side(line, hx, hy)
        if head_side == 0:
            return None
        # The skull stayed across after the first sample. A box edge pops
        # back. A second person keeps walking toward the line.
        if head_side == track.head_side:
            if (
                track.hold_side == head_side
                and head_side != track.side
                and _line_distance(line, cx, cy) + 8 <= _line_distance(line, track.cx, track.cy)
            ):
                track.hold_side = 0
                return head_side
            return None
        if math.hypot(hx - float(track.hx), hy - float(track.hy)) < 36:
            return None
        # The skull dropped back onto the side the body never left.
        # A box edge does that. A real return is a long step of the head
        # while the body walks the same way.
        if head_side == track.side:
            track.hold_side = 0
            moved = math.hypot(hx - float(track.hx), hy - float(track.hy))
            nx, ny = inside_normal(line, head_side)
            body_step = (cx - track.cx) * nx + (cy - track.cy) * ny
            if track.last_dir and moved >= 80.0 and body_step >= 12.0:
                return head_side
            return None
        if body_side == head_side or _line_distance(line, cx, cy) <= 55:
            track.hold_side = 0
            return head_side
        track.hold_side = head_side
        return None

    def _count_along(
        self,
        track: _Track,
        track_id: int,
        cx: float,
        cy: float,
        foot: tuple[float, float],
        head: tuple[float, float],
        line: Line,
        sign: int,
        fresh: list[Crossing],
    ) -> bool:
        """Count a walk whose box cuts the line even if the center stays on one side.

        Overhead hallway cameras often keep the body center on the camera side
        while the person is clearly passing the doorway.
        """
        if math.hypot(head[0] - foot[0], head[1] - foot[1]) < 8:
            track.along = 0.0
            return False
        cuts = _segments_cross(foot[0], foot[1], head[0], head[1], line)
        if not cuts:
            # One missed straddle should not wipe a walk that is still crossing.
            track.along *= 0.5
            if abs(track.along) < 4:
                track.along = 0.0
            return False
        if not (
            _on_span(line, cx, cy)
            or _on_span(line, foot[0], foot[1])
            or _on_span(line, head[0], head[1])
        ):
            return False
        nx, ny = inside_normal(line, sign)
        step = (cx - track.cx) * nx + (cy - track.cy) * ny
        if abs(step) < 2:
            return False
        track.along += step
        counted = False
        # At the doorway, the box is already green/red for In/Out. A short step
        # there is the cross. Far from the line, keep the larger threshold so a
        # head that only jitters across does not count.
        near_door = _line_distance(line, cx, cy) <= 45
        trip = 10 if near_door else 24
        if track.along >= trip:
            counted = self._record(track_id, sign, sign, fresh, cx, cy, line, track)
        elif track.along <= -trip:
            counted = self._record(track_id, -sign, sign, fresh, cx, cy, line, track)
        if counted:
            track.along = 0.0
        return counted

    def _take_pending(
        self,
        track: _Track,
        track_id: int,
        side: int,
        cx: float,
        cy: float,
        line: Line,
        sign: int,
        fresh: list[Crossing],
    ) -> None:
        """Count a reverse that happened during the bounce lock, if they stayed."""
        if not track.pending_dir:
            return
        if side != 0 and track.pending_side != 0 and side != track.pending_side:
            track.pending_dir = ""
            track.pending_side = 0
            return
        if track.cool_down > 0 or side != track.pending_side:
            return
        pending_side = track.pending_side
        track.pending_dir = ""
        track.pending_side = 0
        self._record(track_id, pending_side, sign, fresh, cx, cy, line, track)

    def _record(
        self,
        track_id: int,
        current: int,
        sign: int,
        fresh: list[Crossing],
        x: float,
        y: float,
        line: Line,
        track: _Track | None = None,
    ) -> bool:
        if current == 0 or not _on_span(line, x, y):
            return False
        direction = "in" if current == sign else "out"
        person_key = int(track.person_key or track_id) if track is not None else track_id
        # A new tracker id a step from the last count is the same person.
        # The same id can still turn around after a real walk back.
        # A short step still counts in this narrow hall. 36px hid the
        # second person walking back in.
        separate = _separate_walk(track, current, x, y, 18.0)
        if (
            self._last_pos is not None
            and self._last_key is not None
            and person_key != self._last_key
            and not separate
        ):
            prev_dir, lx, ly = self._last_pos
            if prev_dir != direction and math.hypot(lx - x, ly - y) < 110:
                return False

        # Same direction again while this person is still around.
        if track is not None and track.last_dir == direction:
            return False
        if self._last_dir.get(person_key) == direction:
            return False
        # A one-frame bounce is ignored. A real reverse during the lock is
        # kept and counted once they are still on the new side.
        if track is not None and track.cool_down > 0:
            travel = math.hypot(x - track.cx, y - track.cy)
            decisive = bool(track.last_dir) and direction != track.last_dir and travel >= 110
            if not decisive:
                if track.last_dir and direction != track.last_dir:
                    track.pending_dir = direction
                    track.pending_side = current
                return False

        # Same person already counted this direction (including id-flip donor key).
        # A brand-new tracker id on the same head, a few frames later, is not
        # a second person. The next real person, a moment after that, still counts.
        for previous, px, py, left, key, ttl in self._recent:
            if previous != direction:
                continue
            if key == person_key:
                return False
            age = ttl - left
            if age < 1:
                continue
            # The next person in a queue shares this lane. They already
            # walked across from the other side, so they are not a new id
            # of the person who just counted.
            if _separate_walk(track, current, x, y, 18.0):
                continue
            # A different column is the next person. A small sideways
            # shift of the same skull, a new id, is not.
            if abs(px - x) >= 46:
                continue
            if age <= 3 and math.hypot(px - x, py - y) < 60:
                return False
            # One person, a new tracker id, still in this doorway. Side by side
            # people are counted in the same frame, before this check.
            if abs(px - x) < 100 and _line_distance(line, x, y) <= 220:
                return False
            # The same walk, new id, already far past the line. Two people
            # side by side still count: they cross near the line together.
            if age <= ttl and abs(px - x) < 90 and _line_distance(line, x, y) > 150:
                return False

        # Two detection boxes on one adult in the same frame — not a 2nd person.
        # Carried-child ids (>=1000) are allowed at the same feet point.
        if track_id < 1000:
            for other_id, previous, px, py in self._batch:
                if (
                    other_id < 1000
                    and previous == direction
                    and math.hypot(px - x, py - y) <= 16
                ):
                    return False

        self._last_dir[person_key] = direction
        self._last_dir[track_id] = direction
        self._last_pos = (direction, x, y)
        self._last_key = person_key
        self._batch.append((track_id, direction, x, y))
        ttl = max(2, round(_RECENT_SECONDS / self._dt))
        self._recent.append((direction, x, y, ttl, person_key, ttl))
        if track is not None:
            track.last_dir = direction
            track.cool_down = self._cool()
            track.person_key = person_key
            track.side = current
            track.cx, track.cy = x, y
            track.pending_dir = ""
            track.pending_side = 0

        self._start_ghost(track_id, person_key, direction)
        event = Crossing(track_id=track_id, direction=direction)
        fresh.append(event)
        self.events.append(event)
        if direction == "in":
            self.entered += 1
        else:
            self.exited += 1
        return True

    def _donor(self, x: float, y: float, seen: set[int]) -> int | None:
        """Match a track that just vanished — same person, new tracker id."""
        best_id = None
        best_score = 1e9
        for track_id, track in self.tracks.items():
            if track_id in seen or track.missing > 8:
                continue
            gap = math.hypot(track.cx - x, track.cy - y)
            # A slow CPU detector can move someone most of the hallway between frames.
            limit = 480 if track.missing <= 3 else 160
            if gap >= limit:
                continue
            score = gap + track.missing * 30.0
            if score < best_score:
                best_id = track_id
                best_score = score
        return best_id


class HeadMotion:
    """Keep the bracket on the skull while that person is walking.

    The count uses the detected point. The drawn box slides with this head's
    own speed for a short step, then it goes away. A jump is not a walk, so
    the box is not thrown onto a chair or the empty floor.
    """

    def __init__(self) -> None:
        self._tracks: dict[int, dict] = {}

    def observe(
        self,
        track_id: int,
        x: float,
        y: float,
        when: float,
        box: tuple[float, float, float, float, float],
    ) -> None:
        prev = self._tracks.get(int(track_id))
        vx, vy = 0.0, 0.0
        if prev is not None:
            dt = float(when) - float(prev["t"])
            # This CPU often reports the head about a second later.
            # That gap is still a walk, so the bracket can keep moving.
            if 0.04 <= dt <= 1.60:
                vx = (float(x) - float(prev["x"])) / dt
                vy = (float(y) - float(prev["y"])) / dt
                speed = math.hypot(vx, vy)
                # Standing still, or a tracker jump, is not a walk.
                if speed < 12.0 or speed > 420.0:
                    vx, vy = 0.0, 0.0
                else:
                    old_vx = float(prev.get("vx") or 0.0)
                    old_vy = float(prev.get("vy") or 0.0)
                    if math.hypot(old_vx, old_vy) > 12.0 and (old_vx * vx + old_vy * vy) < 0:
                        vx, vy = 0.0, 0.0
        self._tracks[int(track_id)] = {
            "x": float(x),
            "y": float(y),
            "t": float(when),
            "box": box,
            "vx": vx,
            "vy": vy,
        }

    def where(self, now: float, keep: float = 0.45) -> list[tuple]:
        """Heads still on screen. Each item is (id, x1, y1, x2, y2, conf, hx, hy)."""
        fresh: list[tuple] = []
        drop: list[int] = []
        for track_id, item in self._tracks.items():
            age = now - float(item["t"])
            if age < -0.05 or age > keep:
                drop.append(track_id)
                continue
            x1, y1, x2, y2, conf = item["box"]
            lead = min(max(age, 0.0), 0.70)
            dx = float(item.get("vx") or 0.0) * lead
            dy = float(item.get("vy") or 0.0) * lead
            dist = math.hypot(dx, dy)
            if dist > 96.0:
                scale = 96.0 / dist
                dx *= scale
                dy *= scale
            fresh.append(
                (
                    track_id,
                    float(x1) + dx,
                    float(y1) + dy,
                    float(x2) + dx,
                    float(y2) + dy,
                    float(conf),
                    float(item["x"]) + dx,
                    float(item["y"]) + dy,
                )
            )
        for track_id in drop:
            del self._tracks[track_id]
        return fresh
