import os
import unittest
from datetime import timedelta
from unittest import mock

from door_counter import clock


class TwelveHourTests(unittest.TestCase):
    def test_afternoon_morning_noon_and_midnight(self) -> None:
        self.assertEqual(clock.clock_12("16:21:56"), "4:21:56 PM")
        self.assertEqual(clock.clock_12("09:05:00"), "9:05:00 AM")
        self.assertEqual(clock.clock_12("12:00:00"), "12:00:00 PM")
        self.assertEqual(clock.clock_12("00:05:09"), "12:05:09 AM")

    def test_a_full_stamp_keeps_only_the_time_for_clock_12(self) -> None:
        self.assertEqual(clock.clock_12("2026-12-01 16:21:56"), "4:21:56 PM")
        self.assertEqual(clock.clock_12("2026-12-01 16:21:56", seconds=False), "4:21 PM")

    def test_date_and_time(self) -> None:
        self.assertEqual(clock.date_time_12("2026-12-01 09:05:00"), "1 Dec 2026, 9:05 AM")
        self.assertEqual(clock.date_time_12("2026-12-01 21:30:45", seconds=True), "1 Dec 2026, 9:30:45 PM")
        self.assertEqual(clock.date_time_12("21:30:45", seconds=True), "9:30:45 PM")

    def test_unreadable_text_is_not_hidden(self) -> None:
        self.assertEqual(clock.clock_12("soon"), "soon")
        self.assertEqual(clock.clock_12(""), "—")
        self.assertEqual(clock.date_time_12(None), "—")


class OffsetTests(unittest.TestCase):
    def test_the_offset_moves_every_stored_time(self) -> None:
        with mock.patch.dict(os.environ, {"DOOR_UTC_OFFSET": "5"}):
            self.assertEqual(clock.now().utcoffset(), timedelta(hours=5))
            self.assertEqual(len(clock.stamp()), 19)

    def test_half_hour_offsets_work(self) -> None:
        with mock.patch.dict(os.environ, {"DOOR_UTC_OFFSET": "5.5"}):
            self.assertEqual(clock.now().utcoffset(), timedelta(hours=5, minutes=30))

    def test_bad_values_fall_back_to_the_machine_clock(self) -> None:
        for bad in ("abc", "99", ""):
            with mock.patch.dict(os.environ, {"DOOR_UTC_OFFSET": bad}):
                self.assertIsNone(clock.now().utcoffset())

    def test_default_shift_name_reads_in_12_hour_form(self) -> None:
        self.assertRegex(clock.shift_name(), r"^Door shift \d{1,2}:\d{2} (AM|PM)$")


if __name__ == "__main__":
    unittest.main()
