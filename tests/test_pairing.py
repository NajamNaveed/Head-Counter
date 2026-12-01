import unittest
from collections import deque

from door_counter.session import _ignore_token, _matched_job


class ResultPairingTests(unittest.TestCase):
    def test_a_result_stays_with_its_own_frame(self) -> None:
        inflight = deque([(object(), 10.0, 4)])
        found = _matched_job(4, inflight, set())
        self.assertIsNotNone(found)
        self.assertEqual(found[2], 4)
        self.assertEqual(len(inflight), 0)

    def test_a_late_result_is_not_painted_on_the_next_frame(self) -> None:
        stale: set[int] = set()
        order: deque[int] = deque(maxlen=40)
        _ignore_token(stale, order, 4)
        newer = object()
        inflight = deque([(newer, 12.0, 5)])
        self.assertIsNone(_matched_job(4, inflight, stale))
        self.assertEqual(len(inflight), 1)
        self.assertIs(inflight[0][0], newer)

    def test_an_unknown_token_does_not_steal_the_frame_in_flight(self) -> None:
        inflight = deque([(object(), 12.0, 5)])
        self.assertIsNone(_matched_job(9, inflight, set()))
        self.assertEqual(len(inflight), 1)
