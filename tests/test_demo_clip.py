import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from door_counter import sources


def _make_clip(frames: int = 20, fps: int = 20, name: str = "demo.mp4") -> Path:
    path = Path(tempfile.mkdtemp()) / name
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for index in range(frames):
        writer.write(np.full((48, 64, 3), index * 10 % 255, np.uint8))
    writer.release()
    return path


class ClipPathTests(unittest.TestCase):
    def test_a_real_video_file_is_a_clip(self) -> None:
        clip = _make_clip()
        self.assertEqual(sources.clip_path(str(clip)), clip.resolve())
        self.assertEqual(sources.clip_path(f'  "{clip}"  '), clip.resolve())

    def test_cameras_and_webcams_are_never_a_clip(self) -> None:
        for source in (0, 1, "rtsp://user:pass@10.0.0.5:554/stream.mp4", "http://camera/video.mp4", "https://x/y.mp4"):
            self.assertIsNone(sources.clip_path(source), source)

    def test_missing_or_non_video_paths_are_not_clips(self) -> None:
        self.assertIsNone(sources.clip_path("no/such/folder/clip.mp4"))
        text = Path(tempfile.mkdtemp()) / "notes.txt"
        text.write_text("hi")
        self.assertIsNone(sources.clip_path(str(text)))
        self.assertIsNone(sources.clip_path(""))

    def test_a_clip_is_labelled_as_a_demo_never_as_a_camera(self) -> None:
        clip = _make_clip(name="group3.mp4")
        self.assertEqual(sources.public_address(str(clip)), "Demo clip: group3.mp4")
        self.assertEqual(sources.public_address("rtsp://u:secret@10.0.0.5:554/x"), "rtsp://10.0.0.5:554/x")


class ClipCaptureTests(unittest.TestCase):
    def test_open_capture_returns_the_clip_player_for_a_clip(self) -> None:
        capture = sources.open_capture(str(_make_clip()))
        try:
            self.assertIsInstance(capture, sources.ClipCapture)
            self.assertTrue(capture.isOpened())
        finally:
            capture.release()

    def test_it_plays_at_the_clips_own_speed_not_as_fast_as_it_can_decode(self) -> None:
        capture = sources.ClipCapture(_make_clip(frames=40, fps=20), loop=True)
        try:
            started = time.perf_counter()
            for _ in range(10):
                ok, frame = capture.read()
                self.assertTrue(ok)
                self.assertEqual(frame.shape, (48, 64, 3))
            took = time.perf_counter() - started
        finally:
            capture.release()
        # 10 pictures at 20 a second take about half a second (the first is immediate).
        self.assertGreater(took, 0.35)
        self.assertLess(took, 1.2)

    def test_it_goes_round_again_at_the_end(self) -> None:
        capture = sources.ClipCapture(_make_clip(frames=5, fps=60), loop=True)
        try:
            results = [capture.read()[0] for _ in range(12)]
        finally:
            capture.release()
        self.assertTrue(all(results))

    def test_it_can_play_once(self) -> None:
        capture = sources.ClipCapture(_make_clip(frames=5, fps=60), loop=False)
        try:
            results = [capture.read()[0] for _ in range(8)]
        finally:
            capture.release()
        self.assertEqual(results[:5], [True] * 5)
        self.assertFalse(results[-1])

    def test_the_loop_can_be_switched_off_by_setting(self) -> None:
        with mock.patch.dict(os.environ, {"DOOR_DEMO_LOOP": "0"}):
            capture = sources.ClipCapture(_make_clip(frames=3, fps=60))
        try:
            self.assertFalse(all(capture.read()[0] for _ in range(6)))
        finally:
            capture.release()


if __name__ == "__main__":
    unittest.main()
