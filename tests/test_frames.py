import unittest
from collections import deque

from door_counter.session import thin_pending


class FrameBufferTests(unittest.TestCase):
    def test_a_short_queue_is_left_in_order(self) -> None:
        frames = deque([1, 2, 3])
        thin_pending(frames, 8)
        self.assertEqual(list(frames), [1, 2, 3])

    def test_a_busy_queue_keeps_the_newest_frame(self) -> None:
        frames = deque(range(15))
        thin_pending(frames, 1)
        self.assertEqual(list(frames), [14])
