import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from door_counter.baseline import Row, counted_events, summarise
from door_counter.scoring import Event


def _row(ms=20.0, seen=(), counted=(), events=(), visible=0) -> Row:
    return Row(
        ms=ms,
        seen=[(tid, 1.0, 1.0, 5.0, 9.0, 0.5) for tid in seen],
        counted=set(counted),
        events=list(events),
        visible=visible,
    )


class SummariseTests(unittest.TestCase):
    def test_seen_but_never_counted_is_named(self) -> None:
        rows = [_row(seen=(3, 4, 7), counted=(3,)), _row(seen=(4, 7), counted=(4,))]
        summary = summarise(rows)
        self.assertEqual(summary["ids"], 3)
        self.assertEqual(summary["counted_ids"], 2)
        self.assertEqual(summary["missed"], [7])

    def test_boxes_without_an_id_are_reported_apart(self) -> None:
        rows = [_row(seen=(-1, -1, 5), counted=(5,))]
        summary = summarise(rows)
        self.assertEqual(summary["boxes"], 3)
        self.assertEqual(summary["unconfirmed"], 2)
        self.assertEqual(summary["ids"], 1)
        self.assertEqual(summary["missed"], [])

    def test_a_frame_that_fills_the_budget_is_flagged(self) -> None:
        rows = [_row(seen=(1, 2, 3)), _row(seen=(1,)), _row(seen=(1, 2, 3, 4))]
        summary = summarise(rows, budget=3)
        self.assertEqual(summary["cap_bound"], 2)
        self.assertEqual(summary["crowded"], 2)
        self.assertEqual(summary["widest"], 4)

    def test_crossings_are_scored_against_truth(self) -> None:
        rows = [
            _row(events=((1, "in"), (2, "in"))),
            _row(events=((1, "out"),)),
        ]
        summary = summarise(rows, truth=4)
        self.assertEqual(summary["entered"], 2)
        self.assertEqual(summary["exited"], 1)
        self.assertEqual(summary["crossings"], 3)
        self.assertEqual(summary["error"], -1)

    def test_counted_events_carry_their_time_in_the_clip(self) -> None:
        rows = [
            Row(ms=1.0, seen=[], counted=set(), events=[(1, "in")], visible=0, at=2.0),
            Row(ms=1.0, seen=[], counted=set(), events=[], visible=0, at=2.1),
            Row(ms=1.0, seen=[], counted=set(), events=[(2, "out")], visible=0, at=9.5),
        ]
        self.assertEqual(counted_events(rows), [Event(2.0, "in"), Event(9.5, "out")])

    def test_warmup_frames_do_not_set_the_timing(self) -> None:
        rows = [_row(ms=900.0)] + [_row(ms=20.0) for _ in range(9)]
        summary = summarise(rows, warmup=1)
        self.assertAlmostEqual(summary["p50"], 20.0)
        self.assertAlmostEqual(summary["p95"], 20.0)



class PreviewTests(unittest.TestCase):
    def test_preview_clip_keeps_every_frame_and_draws_the_clock(self) -> None:
        from door_counter import baseline
        from door_counter.engine import DoorSettings

        class Crossing:
            track_id = 1
            direction = "out"

        class Result:
            def __init__(self, image, events):
                self.image, self.events = image, events
                self.entered, self.exited, self.visible = 0, 1, 0

        class Stand:
            def __init__(self):
                self.calls = 0
                self._seen_bodies = []
                self._counted_ids = set()

            def process(self, frame, settings, annotate=False):
                self.calls += 1
                return Result(frame.copy(), [Crossing()] if self.calls == 10 else [])

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / "in.mp4"
            writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
            for _ in range(30):
                writer.write(np.zeros((240, 320, 3), np.uint8))
            writer.release()
            out = Path(folder) / "sub" / "preview.mp4"
            with mock.patch.object(baseline, "DoorCounter", Stand):
                rows = baseline.run(clip, DoorSettings(counting=True), limit=0, preview=out)
            self.assertEqual(len(rows), 30)
            self.assertTrue(out.is_file())
            check = cv2.VideoCapture(str(out))
            self.assertEqual(int(check.get(cv2.CAP_PROP_FRAME_COUNT)), 30)
            ok, first = check.read()
            self.assertTrue(ok)
            self.assertGreater(int(first[:34, :250].sum()), 0)  # the clock is drawn, not left black
            check.release()


if __name__ == "__main__":
    unittest.main()
