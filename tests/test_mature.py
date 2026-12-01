import json
from pathlib import Path
import shutil
import tempfile
import unittest
import os

import numpy as np

from door_counter import mature_store
from door_counter.engine import DoorCounter


class _Tensor:
    def __init__(self, data: np.ndarray) -> None:
        self._data = data

    def detach(self) -> "_Tensor":
        return self

    def cpu(self) -> "_Tensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._data


class _Boxes:
    def __init__(self, xyxy, ids, classes, conf) -> None:
        self.xyxy = _Tensor(np.asarray(xyxy, dtype=float))
        self.id = None if ids is None else _Tensor(np.asarray(ids, dtype=int))
        self.cls = _Tensor(np.asarray(classes, dtype=int))
        self.conf = _Tensor(np.asarray(conf, dtype=float))

    def __len__(self) -> int:
        return len(self.xyxy.numpy())


class _Predicted:
    def __init__(self, boxes: _Boxes | None) -> None:
        self.boxes = boxes


class CaptureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self._saved_dirs = (
            mature_store.ROOT,
            mature_store.MATURE_DIR,
            mature_store.IMAGE_DIR,
            mature_store.LABEL_DIR,
            mature_store.META_DIR,
            mature_store.SPLIT_DIR,
            mature_store.DATASET_YAML,
        )
        mature_store.ROOT = self.root
        mature_store.MATURE_DIR = self.root / "data" / "mature"
        mature_store.IMAGE_DIR = mature_store.MATURE_DIR / "images"
        mature_store.LABEL_DIR = mature_store.MATURE_DIR / "labels"
        mature_store.META_DIR = mature_store.MATURE_DIR / "meta"
        mature_store.SPLIT_DIR = mature_store.MATURE_DIR / "splits"
        mature_store.DATASET_YAML = mature_store.MATURE_DIR / "dataset.yaml"
        mature_store._last_save = 0.0
        mature_store._saved = 0
        self._had_limit = os.environ.get("DOOR_CAPTURE_LIMIT")
        os.environ.pop("DOOR_CAPTURE_LIMIT", None)
        self._space_check = mature_store._room_to_write
        mature_store._room_to_write = lambda: True

    def tearDown(self) -> None:
        (
            mature_store.ROOT,
            mature_store.MATURE_DIR,
            mature_store.IMAGE_DIR,
            mature_store.LABEL_DIR,
            mature_store.META_DIR,
            mature_store.SPLIT_DIR,
            mature_store.DATASET_YAML,
        ) = self._saved_dirs
        mature_store._room_to_write = self._space_check
        if self._had_limit is None:
            os.environ.pop("DOOR_CAPTURE_LIMIT", None)
        else:
            os.environ["DOOR_CAPTURE_LIMIT"] = self._had_limit
        shutil.rmtree(self.root, ignore_errors=True)

    def _capture(self, bodies, counted, crowded=True, crossing=False):
        frame = np.zeros((400, 200, 3), dtype=np.uint8)
        return mature_store.maybe_save_sample(
            frame,
            bodies,
            counted,
            crowded=crowded,
            crossing=crossing,
            counts=(2, 0, 4, 4),
        )

    def test_group_frame_is_saved_with_full_body_labels(self) -> None:
        bodies = [(3, 0.0, 0.0, 100.0, 200.0, 0.6), (4, 100.0, 200.0, 200.0, 400.0, 0.4)]
        truth = self._capture(bodies, {3})
        self.assertIsNotNone(truth)
        rows = truth.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(rows), 2)
        # cx cy w h, normalized: the first box is the top-left quarter.
        self.assertEqual(rows[0], "0 0.250000 0.250000 0.500000 0.500000")
        self.assertTrue((mature_store.IMAGE_DIR / truth.name.replace(".txt", ".jpg")).is_file())

    def test_skipped_people_are_named_in_the_meta(self) -> None:
        bodies = [(3, 0.0, 0.0, 50.0, 100.0, 0.6), (4, 0.0, 0.0, 50.0, 100.0, 0.5), (-1, 0.0, 0.0, 40.0, 90.0, 0.2)]
        truth = self._capture(bodies, {3})
        meta = json.loads((mature_store.META_DIR / f"{truth.stem}.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["people"], 3)
        self.assertEqual(meta["counted"], [3])
        # The unconfirmed box (-1) is a person the counter cannot see at all.
        self.assertEqual(meta["never_counted"], [-1, 4])

    def test_one_person_with_no_crossing_is_not_saved(self) -> None:
        self.assertIsNone(self._capture([(3, 0.0, 0.0, 50.0, 100.0, 0.6)], {3}, crowded=False))
        self.assertEqual(list(mature_store.IMAGE_DIR.glob("*.jpg")), [])

    def test_a_crossing_is_saved_even_with_one_person(self) -> None:
        truth = self._capture([(3, 0.0, 0.0, 50.0, 100.0, 0.6)], {3}, crowded=False, crossing=True)
        self.assertIsNotNone(truth)

    def test_capture_stops_at_the_limit(self) -> None:
        os.environ["DOOR_CAPTURE_LIMIT"] = "1"
        mature_store._last_save = 0.0
        self.assertIsNotNone(self._capture([(3, 0.0, 0.0, 50.0, 100.0, 0.6)], {3}))
        mature_store._last_save = 0.0
        self.assertIsNone(self._capture([(4, 0.0, 0.0, 50.0, 100.0, 0.6)], {4}))

    def test_splits_and_dataset_are_written(self) -> None:
        self._capture([(3, 0.0, 0.0, 50.0, 100.0, 0.6)], {3})
        listed = [path.read_text(encoding="utf-8").strip() for path in mature_store.SPLIT_DIR.glob("*.txt")]
        self.assertEqual(sum(len(item.splitlines()) for item in listed), 1)
        # No absolute or container paths: the tree has to survive a zip to Kaggle.
        self.assertTrue(listed[0].splitlines()[0].startswith("images/"))
        self.assertNotIn("/app", listed[0])
        dataset = mature_store.DATASET_YAML.read_text(encoding="utf-8")
        self.assertIn("path: .", dataset)
        self.assertIn("train: splits/train.txt", dataset)


class SeenBodiesTests(unittest.TestCase):
    def test_unconfirmed_person_is_recorded_but_not_counted(self) -> None:
        counter = DoorCounter()
        predicted = _Predicted(
            _Boxes(
                xyxy=[[0.0, 0.0, 40.0, 120.0], [50.0, 0.0, 90.0, 120.0]],
                ids=[7, -1],
                classes=[0, 0],
                conf=[0.6, 0.3],
            )
        )
        detections = counter._read_detections(predicted)
        self.assertEqual([item.track_id for item in detections], [7])
        self.assertEqual([body[0] for body in counter._seen_bodies], [7, -1])

    def test_animal_boxes_are_not_recorded_as_people(self) -> None:
        counter = DoorCounter()
        predicted = _Predicted(
            _Boxes(
                xyxy=[[0.0, 0.0, 40.0, 60.0]],
                ids=[2],
                classes=[17],
                conf=[0.9],
            )
        )
        counter._read_detections(predicted)
        self.assertEqual(counter._seen_bodies, [])


if __name__ == "__main__":
    unittest.main()
