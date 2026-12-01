import unittest

from door_counter.batches import BatchSheet
from door_counter.slip import render_slip


class SlipTests(unittest.TestCase):
    def test_slip_lists_totals_and_each_person(self) -> None:
        batch = BatchSheet(
            id="DS-B-20261104-1109-9B6B",
            name="afternoon <shift>",
            status="open",
            entered=2,
            exited=1,
            created_at="2026-11-04 11:09:38",
            events=[
                {"at": "2026-11-04 11:13:14", "direction": "out", "track_id": 197},
                {"at": "2026-11-04 11:13:25", "direction": "in", "track_id": 197},
                {"at": "2026-11-04 11:26:40", "direction": "in", "track_id": 44},
            ],
        )
        html = render_slip(batch)
        self.assertIn("Digital Head Counter", html)
        self.assertIn("Persons in", html)
        self.assertIn(">2<", html)
        self.assertIn(">1<", html)
        self.assertIn("Person 197", html)
        self.assertIn("Person 44", html)
        self.assertIn("afternoon &lt;shift&gt;", html)
        self.assertNotIn("afternoon <shift>", html)
        self.assertIn("04 Nov 2026, 11:13", html)

    def test_short_register_says_totals_are_the_full_sheet(self) -> None:
        batch = BatchSheet(
            id="DS-B-1",
            name="morning",
            status="closed",
            entered=4,
            exited=1,
            created_at="2026-11-04 10:03:00",
            closed_at="2026-11-04 12:00:00",
            events=[{"at": "2026-11-04 10:10:00", "direction": "in", "track_id": 3}],
        )
        html = render_slip(batch)
        self.assertIn("full sheet", html)
        self.assertIn(">4<", html)
        self.assertIn("Closed", html)
