import tempfile
import unittest
from pathlib import Path

import numpy as np

from door_counter.engine import DoorCounter
from door_counter.geometry import PeopleCounter, door_line, inside_sign
from door_counter.replay import replay
from door_counter.trace import TraceLog, read_trace


class TraceFileTests(unittest.TestCase):
    def test_round_trip_and_empty_frames_are_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.jsonl"
            log = TraceLog(path)
            log.header(width=640, height=600, orientation="horizontal", position=0.5, inside="above")
            log.frame([], [], [])  # nobody: not written
            log.frame([(7, 10.04, 20, 30, 40, 0.5123, 1)], [(7, 1, 2, 3, 4, 3, 4)], [("in", 7)])
            log.close()
            header, frames = read_trace(path)
            self.assertEqual(header["width"], 640)
            self.assertEqual(len(frames), 1)
            self.assertEqual(frames[0]["i"], 1)  # frame numbers still count the empty one
            self.assertEqual(frames[0]["events"], [["in", 7]])
            self.assertEqual(frames[0]["raw"][0][5], 0.512)

    def test_size_limit_stops_writing_with_a_note(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.jsonl"
            log = TraceLog(path, max_bytes=400)
            log.header(width=1, height=1, orientation="horizontal", position=0.5, inside="above")
            for _ in range(50):
                log.frame([(1, 1, 2, 3, 4, 0.9, 1)], [(1, 1, 2, 3, 4, 3, 4)], [])
            log.close()
            self.assertTrue(log.full)
            self.assertLess(path.stat().st_size, 900)


class ReplayTests(unittest.TestCase):
    def test_replay_reproduces_the_live_run(self) -> None:
        width, height = 640, 600
        line = door_line(width, height, "horizontal", 0.5)
        sign = inside_sign("horizontal", "above")
        live = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.jsonl"
            log = TraceLog(path)
            log.header(width=width, height=height, orientation="horizontal", position=0.5, inside="above",
                       deadband=5, confirm_hits=1, cool_frames=8)
            for index in range(40):
                a_feet = 560 - 22 * index
                people = [(1, 250, a_feet, 250, a_feet - 140, 250, a_feet - 140),
                          (2, 330, a_feet + 100, 330, a_feet - 40, 330, a_feet - 40)]
                events = live.update(people, line, sign)
                log.frame([], people, [(e.direction, e.track_id) for e in events])
            log.close()
            seen_live, seen_again = replay(path)
        self.assertEqual([e[2] for e in seen_live], ["in", "in"])
        self.assertEqual([(e[2], e[3]) for e in seen_live], [(e[2], e[3]) for e in seen_again])


class _Tensor:
    def __init__(self, values):
        self._values = np.array(values, dtype=float)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._values


class _Boxes:
    def __init__(self, boxes, ids=None):
        self.xyxy = _Tensor(boxes)
        self.id = None if ids is None else _Tensor(ids)
        self.cls = _Tensor([0] * len(boxes))
        self.conf = _Tensor([0.5] * len(boxes))

    def __len__(self) -> int:
        return len(self.xyxy.numpy())


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


class UnconfirmedPeopleTests(unittest.TestCase):
    def test_people_without_a_tracker_id_keep_their_own_id_between_frames(self) -> None:
        counter = DoorCounter()
        first = counter._read_detections(_Result(_Boxes([[100, 100, 160, 300], [400, 120, 460, 320]])))
        # Same two people a moment later, listed in the opposite order.
        second = counter._read_detections(_Result(_Boxes([[404, 126, 464, 326], [104, 106, 164, 306]])))
        ids_first = {round(d.x1): d.track_id for d in first}
        ids_second = {round(d.x1): d.track_id for d in second}
        self.assertEqual(ids_first[100], ids_second[104])
        self.assertEqual(ids_first[400], ids_second[404])
        self.assertNotEqual(ids_first[100], ids_first[400])
        self.assertTrue(all(ident >= 400_000 for ident in ids_first.values()))

    def test_a_new_person_far_from_the_others_gets_a_new_id(self) -> None:
        counter = DoorCounter()
        first = counter._read_detections(_Result(_Boxes([[100, 100, 160, 300]])))
        second = counter._read_detections(_Result(_Boxes([[100, 100, 160, 300], [500, 100, 560, 300]])))
        self.assertEqual(len({d.track_id for d in second}), 2)
        self.assertIn(first[0].track_id, {d.track_id for d in second})

    def test_ids_are_never_reused_for_somebody_else(self) -> None:
        counter = DoorCounter()
        a = counter._read_detections(_Result(_Boxes([[100, 100, 160, 300]])))[0].track_id
        counter._read_detections(_Result(_Boxes([])))  # nobody for a moment
        b = counter._read_detections(_Result(_Boxes([[500, 100, 560, 300]])))[0].track_id
        self.assertNotEqual(a, b)

    def test_real_tracker_ids_are_passed_through(self) -> None:
        counter = DoorCounter()
        out = counter._read_detections(_Result(_Boxes([[100, 100, 160, 300]], ids=[57])))
        self.assertEqual(out[0].track_id, 57)


class TrackerThresholdTests(unittest.TestCase):
    def test_default_uses_the_shipped_file_and_an_override_writes_a_copy(self) -> None:
        from door_counter import engine

        engine._tracker_path.cache_clear()
        self.assertEqual(engine._tracker_path(""), str(engine.TRACKER_CFG))
        self.assertEqual(engine._tracker_path("not a number"), str(engine.TRACKER_CFG))
        self.assertEqual(engine._tracker_path("5"), str(engine.TRACKER_CFG))
        copy = Path(engine._tracker_path("0.12"))
        try:
            self.assertNotEqual(copy, engine.TRACKER_CFG)
            text = copy.read_text(encoding="utf-8")
            self.assertIn("track_high_thresh: 0.12", text)
            self.assertIn("new_track_thresh: 0.10", text)  # everything else is untouched
        finally:
            copy.unlink(missing_ok=True)
            engine._tracker_path.cache_clear()


if __name__ == "__main__":
    unittest.main()
