"""Real clips, replayed.

tests/fixtures/traces holds what the detector and tracker saw on the group and
cut clips (boxes only, no pictures), at the speed the live app runs (5 pictures
a second, from each of the six starting points) and at full speed. Replaying
them runs the real counting code on real input, so a change that makes a count
worse shows up here, without a camera or a model.

The numbers below are a floor. If a change improves the counter, raise them.

To keep a new clip as a test: run it in the test lab, download the traces, put the .jsonl
files in tests/fixtures/traces and its truth file in clips/<clip>.truth.txt. Then raise
the floor to match what the counter now achieves on the larger set.
"""

import glob
import json
import os
import re
import unittest
from pathlib import Path

from door_counter.geometry import PeopleCounter, door_line, inside_sign
from door_counter.scoring import Event, load_truth, score_events

ROOT = Path(__file__).resolve().parent.parent
TRACES = sorted(glob.glob(str(ROOT / "tests" / "fixtures" / "traces" / "*.jsonl")))
CLIP_FPS = 30.0


def _truth_for(name: str) -> Path:
    """clips/<clip>.truth.txt, for any clip name. The old cut1..cut5 fixtures map to cut-01..cut-05."""
    clip = re.sub(r"_(?:p\d|30fps)$", "", name)
    plain = ROOT / "clips" / f"{clip}.truth.txt"
    if plain.is_file():
        return plain
    old_cut = re.fullmatch(r"cut(\d)", clip)
    return ROOT / "clips" / (f"cut-0{old_cut.group(1)}.truth.txt" if old_cut else f"{clip}.truth.txt")


def _replay(path: str):
    name = os.path.basename(path)[:-6]
    match = re.search(r"_(?:p(\d)|(30fps))$", name)
    step, phase = (1, 0) if match.group(2) else (6, int(match.group(1)))
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    header = next(row for row in rows if row["kind"] == "header")
    frames = {row["i"]: row for row in rows if row["kind"] == "frame"}
    line = door_line(header["width"], header["height"], header["orientation"], header["position"])
    sign = inside_sign(header["orientation"], header["inside"])
    counter = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=8)
    events: list[Event] = []
    for index in range(max(frames) + 1 if frames else 0):
        people = [tuple(p) for p in frames[index]["people"]] if index in frames else []
        for crossing in counter.update(people, line, sign, dt=step / CLIP_FPS):
            events.append(Event((phase + index * step) / CLIP_FPS, crossing.direction))
    return name, load_truth(_truth_for(name)), events


class RealClipTests(unittest.TestCase):
    def test_the_traces_are_there(self) -> None:
        self.assertGreaterEqual(len(TRACES), 40)

    def test_replayed_clips_stay_at_least_this_good(self) -> None:
        exact = 0
        missed = false_counts = wrong_way = 0
        bad = []
        for path in TRACES:
            name, truth, events = _replay(path)
            score = score_events(truth, events)
            missed += len(score.missed)
            false_counts += len(score.false_counts)
            wrong_way += len(score.flipped)
            truth_in = sum(1 for e in truth if e.direction == "in")
            counted_in = sum(1 for e in events if e.direction == "in")
            same_totals = truth_in == counted_in and len(truth) - truth_in == len(events) - counted_in
            exact += same_totals
            if not same_totals:
                bad.append(name)
        self.assertEqual(wrong_way, 0, "a person was counted the wrong way")
        self.assertLessEqual(false_counts, 2, f"people counted who did not cross: {bad}")
        self.assertLessEqual(missed, 3, f"people who crossed and were not counted: {bad}")
        self.assertGreaterEqual(exact, len(TRACES) - 3, f"clips with the wrong In/Out totals: {bad}")

    def test_the_empty_hallway_never_counts_anyone(self) -> None:
        for path in TRACES:
            if os.path.basename(path).startswith("cut1_"):
                _name, _truth, events = _replay(path)
                self.assertEqual(events, [], path)


if __name__ == "__main__":
    unittest.main()
