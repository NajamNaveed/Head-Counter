import os
import tempfile
import unittest
import zipfile
import io
from pathlib import Path
from unittest import mock

import numpy as np

from door_counter import lab
from door_counter.scoring import Event, score_events


class SwitchTests(unittest.TestCase):
    def test_off_unless_switched_on(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(lab.ENV, None)
            self.assertFalse(lab.enabled())
            self.assertFalse(lab.show())  # draws nothing and asks the console to carry on
        for value in ("0", "", "no", "off"):
            with mock.patch.dict(os.environ, {lab.ENV: value}):
                self.assertFalse(lab.enabled(), value)
        for value in ("1", "true", "YES", "on"):
            with mock.patch.dict(os.environ, {lab.ENV: value}):
                self.assertTrue(lab.enabled(), value)


class HelperTests(unittest.TestCase):
    def test_black_bars_are_found(self) -> None:
        frame = np.zeros((400, 300, 3), np.uint8)
        frame[80:320, :, :] = 120
        self.assertEqual(lab.find_bars(frame), (0, 80, 300, 320))

    def test_a_full_picture_is_left_alone(self) -> None:
        self.assertIsNone(lab.find_bars(np.full((400, 300, 3), 120, np.uint8)))

    def test_an_almost_black_clip_is_left_alone(self) -> None:
        frame = np.zeros((400, 300, 3), np.uint8)
        frame[200:210, 100:110] = 200
        self.assertIsNone(lab.find_bars(frame))

    def test_settings_follow_the_console_words(self) -> None:
        settings = lab.build_settings("Across", "Above", 0.47, 0.3, "YOLO26 Small (OpenVINO, faster)")
        self.assertEqual((settings.orientation, settings.inside, settings.model_name), ("horizontal", "above", "yolo26s_openvino_model"))
        self.assertTrue(settings.counting)
        down = lab.build_settings("Down", "Above", 0.9, 0.05, "YOLO26 Nano")  # a stale choice and values out of range
        self.assertEqual((down.orientation, down.inside, down.position, down.confidence), ("vertical", "right", 0.85, 0.1))

    def test_a_truth_file_is_matched_by_clip_name(self) -> None:
        texts = {"group1.truth.txt": "1.0 in", "other.txt": "2.0 out"}
        self.assertEqual(lab.match_truth("Group1.mp4", texts), "1.0 in")
        self.assertEqual(lab.match_truth("other.mov", texts), "2.0 out")
        self.assertIsNone(lab.match_truth("missing.mp4", texts))

    def test_summary_counts_runs_with_exactly_the_right_totals(self) -> None:
        truth = [Event(5.0, "in"), Event(9.0, "out")]
        good = {"score": score_events(truth, [Event(5.1, "in"), Event(9.2, "out")]), "exact": True}
        bad = {"score": score_events(truth, [Event(5.1, "in"), Event(20.0, "in")]), "exact": False}
        unscored = {"score": None, "exact": False}
        total = lab.summarize([good, bad, unscored])
        self.assertEqual((total["runs"], total["scored"], total["exact"]), (3, 2, 1))
        self.assertEqual((total["missed"], total["false"]), (1, 1))

    def test_traces_are_named_like_the_test_fixtures(self) -> None:
        runs = [
            {"clip": "group5.mp4", "step": 6, "phase": 3, "trace": "{}\n"},
            {"clip": "group5.mp4", "step": 1, "phase": 0, "trace": "{}\n"},
            {"clip": "skipped.mp4", "step": 6, "phase": 0, "trace": ""},
        ]
        names = zipfile.ZipFile(io.BytesIO(lab.traces_zip(runs))).namelist()
        self.assertEqual(sorted(names), ["group5_30fps.jsonl", "group5_p3.jsonl"])


class HookTests(unittest.TestCase):
    SOURCE = (
        "def _run_app() -> None:\n"
        "    setup()\n"
        '    if not st.session_state.get("signed_in"):\n'
        "        _login_screen()\n"
        "        return\n"
        "\n"
        "    st.session_state.setdefault('counting', False)\n"
    )

    def _file(self, text: str) -> Path:
        folder = tempfile.mkdtemp()
        path = Path(folder) / "streamlit_app.py"
        path.write_text(text, encoding="utf-8")
        return path

    def test_install_then_remove_restores_the_file_exactly(self) -> None:
        path = self._file(self.SOURCE)
        self.assertIn("Hook added", lab.install_hook(path))
        added = path.read_text(encoding="utf-8")
        self.assertIn("_lab.show()", added)
        compile(added, "streamlit_app.py", "exec")  # still valid Python
        self.assertIn("already", lab.install_hook(path))
        self.assertEqual(added.count("_lab.show()"), 1)
        self.assertIn("removed", lab.remove_hook(path))
        self.assertEqual(path.read_text(encoding="utf-8"), self.SOURCE)

    def test_a_changed_app_gets_manual_instructions_and_is_not_touched(self) -> None:
        path = self._file("def _run_app():\n    pass\n")
        message = lab.install_hook(path)
        self.assertIn("by hand", message)
        self.assertIn("_lab.show()", message)
        self.assertEqual(path.read_text(encoding="utf-8"), "def _run_app():\n    pass\n")

    def test_removing_when_there_is_no_hook_says_so(self) -> None:
        path = self._file(self.SOURCE)
        self.assertIn("no test lab hook", lab.remove_hook(path))
        self.assertEqual(path.read_text(encoding="utf-8"), self.SOURCE)


if __name__ == "__main__":
    unittest.main()
