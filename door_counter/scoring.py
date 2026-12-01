"""Score counted crossings against a hand-written truth file, event by event.

A single total hides errors: one missed person and one false count cancel to
"error 0". Here every counted crossing is matched to a true crossing of the
same direction at about the same time, so misses, false counts and flipped
directions are reported apart.

Truth file: one crossing per line, "<seconds> <in|out>". Blank lines and
anything after # are ignored.

    12.5 in
    31.0 out   # walked back out
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_TOLERANCE = 1.5  # seconds


@dataclass(frozen=True)
class Event:
    at: float
    direction: str


@dataclass
class Score:
    matched: list[tuple[Event, Event]] = field(default_factory=list)
    missed: list[Event] = field(default_factory=list)  # true crossings not counted
    false_counts: list[Event] = field(default_factory=list)  # counted, never happened
    flipped: list[tuple[Event, Event]] = field(default_factory=list)  # right time, wrong way

    @property
    def truth_total(self) -> int:
        return len(self.matched) + len(self.missed) + len(self.flipped)

    @property
    def counted_total(self) -> int:
        return len(self.matched) + len(self.false_counts) + len(self.flipped)

    @property
    def recall(self) -> float:
        return 1.0 if self.truth_total == 0 else len(self.matched) / self.truth_total

    @property
    def precision(self) -> float:
        return 1.0 if self.counted_total == 0 else len(self.matched) / self.counted_total


def parse_truth(text: str) -> list[Event]:
    events: list[Event] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2 or parts[1].lower() not in {"in", "out"}:
            raise ValueError(f"truth line {number}: expected '<seconds> <in|out>', got {raw!r}")
        try:
            seconds = float(parts[0])
        except ValueError:
            raise ValueError(f"truth line {number}: {parts[0]!r} is not a number of seconds") from None
        events.append(Event(seconds, parts[1].lower()))
    return sorted(events, key=lambda event: event.at)


def load_truth(path: Path) -> list[Event]:
    return parse_truth(Path(path).read_text(encoding="utf-8"))


def _pair_up(truth: list[Event], counted: list[Event], tolerance: float, same_direction: bool):
    """Greedy one-to-one matching, closest in time first."""
    candidates = sorted(
        (
            (abs(t.at - c.at), ti, ci)
            for ti, t in enumerate(truth)
            for ci, c in enumerate(counted)
            if abs(t.at - c.at) <= tolerance and (t.direction == c.direction) == same_direction
        )
    )
    used_t: set[int] = set()
    used_c: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _gap, ti, ci in candidates:
        if ti in used_t or ci in used_c:
            continue
        used_t.add(ti)
        used_c.add(ci)
        pairs.append((ti, ci))
    return pairs, used_t, used_c


def score_events(
    truth: list[Event],
    counted: list[Event],
    tolerance: float = DEFAULT_TOLERANCE,
) -> Score:
    """Match counted crossings to true ones. Same direction first, then flips."""
    result = Score()
    pairs, used_t, used_c = _pair_up(truth, counted, tolerance, same_direction=True)
    result.matched = [(truth[ti], counted[ci]) for ti, ci in pairs]

    left_t = [i for i in range(len(truth)) if i not in used_t]
    left_c = [i for i in range(len(counted)) if i not in used_c]
    sub_t = [truth[i] for i in left_t]
    sub_c = [counted[i] for i in left_c]
    flips, flip_t, flip_c = _pair_up(sub_t, sub_c, tolerance, same_direction=False)
    result.flipped = [(sub_t[ti], sub_c[ci]) for ti, ci in flips]
    result.missed = [sub_t[i] for i in range(len(sub_t)) if i not in flip_t]
    result.false_counts = [sub_c[i] for i in range(len(sub_c)) if i not in flip_c]
    return result


def format_score(score: Score) -> str:
    lines = [
        f"truth           {score.truth_total} crossings, counter gave {score.counted_total}",
        f"right           {len(score.matched)} counted at the right time and direction",
        f"missed          {len(score.missed)}"
        + _times(score.missed),
        f"false counts    {len(score.false_counts)}"
        + _times(score.false_counts),
        f"wrong way       {len(score.flipped)}"
        + "".join(f"  truth {t.direction} @{t.at:.1f}s, counted {c.direction}" for t, c in score.flipped),
        f"recall          {score.recall * 100:.1f}%   precision {score.precision * 100:.1f}%",
    ]
    return "\n".join(lines)


def _times(events: list[Event]) -> str:
    if not events:
        return ""
    return "  " + ", ".join(f"{event.direction}@{event.at:.1f}s" for event in events)
