import tempfile
import unittest
from pathlib import Path

from door_counter.engine import resolve_model_path


class ResolveModelPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_a_weights_file_is_used(self) -> None:
        (self.folder / "yolo26m.pt").write_bytes(b"x")
        self.assertEqual(resolve_model_path("yolo26m.pt", self.folder), self.folder / "yolo26m.pt")

    def test_an_openvino_export_folder_is_used(self) -> None:
        export = self.folder / "yolo26s_openvino_model"
        export.mkdir()
        (export / "yolo26s.xml").write_text("<net/>")
        self.assertEqual(resolve_model_path("yolo26s_openvino_model", self.folder), export)

    def test_an_empty_folder_is_not_a_model(self) -> None:
        (self.folder / "yolo26s_openvino_model").mkdir()
        self.assertEqual(resolve_model_path("yolo26s_openvino_model", self.folder), self.folder / "yolo26s.pt")

    def test_unknown_or_blank_names_fall_back_to_the_base_model(self) -> None:
        base = self.folder / "yolo26s.pt"
        self.assertEqual(resolve_model_path("missing.pt", self.folder), base)
        self.assertEqual(resolve_model_path("", self.folder), base)
        self.assertEqual(resolve_model_path(None, self.folder), base)


if __name__ == "__main__":
    unittest.main()
