import unittest

from door_counter.humans import (
    Detection,
    ExtraTracks,
    head_box,
    human_detections,
    split_carried_people,
)


def person(track_id: int, box: tuple[float, float, float, float], confidence: float = 0.8) -> Detection:
    x1, y1, x2, y2 = box
    return Detection(track_id, 0, confidence, x1, y1, x2, y2)


class HumanFilterTests(unittest.TestCase):
    def test_dog_is_not_a_person(self) -> None:
        dog = Detection(3, 16, 0.9, 10, 10, 80, 60)
        kept = human_detections([dog], adult_confidence=0.4, frame_height=480)
        self.assertEqual(kept, [])

    def test_person_overlapping_a_dog_is_removed(self) -> None:
        body = person(1, (10, 10, 90, 160), confidence=0.42)
        dog = Detection(2, 16, 0.7, 12, 20, 88, 150)
        kept = human_detections([body, dog], adult_confidence=0.4, frame_height=480)
        self.assertEqual(kept, [])

    def test_person_beside_a_dog_is_kept(self) -> None:
        body = person(1, (10, 20, 70, 200))
        dog = Detection(2, 16, 0.9, 200, 80, 280, 140)
        kept = human_detections([body, dog], adult_confidence=0.4, frame_height=480)
        self.assertEqual([item.track_id for item in kept], [1])

    def test_small_person_uses_a_lower_confidence(self) -> None:
        child = person(4, (10, 10, 40, 70), confidence=0.22)
        kept = human_detections([child], adult_confidence=0.55, frame_height=480)
        self.assertEqual(len(kept), 1)

    def test_large_person_must_meet_the_adult_confidence(self) -> None:
        adult = person(4, (10, 10, 120, 400), confidence=0.3)
        kept = human_detections([adult], adult_confidence=0.55, frame_height=480)
        self.assertEqual(kept, [])


class HeadBoxTests(unittest.TestCase):
    def test_a_full_body_box_shrinks_to_the_skull(self) -> None:
        located = head_box(100, 40, 220, 400, frame_height=540)
        self.assertIsNotNone(located)
        assert located is not None
        x1, y1, x2, y2, px, py = located
        self.assertLess(y2, 120)
        self.assertGreater(y2, y1)
        self.assertLess(x2 - x1, 80)
        self.assertTrue(x1 <= px <= x2)
        self.assertTrue(y1 <= py <= y2)
        self.assertLess(py, 100)

    def test_a_foot_or_chair_is_not_a_head(self) -> None:
        self.assertIsNone(head_box(40, 40, 90, 95, frame_height=540))
        self.assertIsNone(head_box(50, 180, 400, 340, frame_height=540))
        self.assertIsNone(head_box(300, 40, 340, 90, frame_height=540))

    def test_legs_on_the_far_chair_are_not_a_head(self) -> None:
        # Measured from the hallway: only the seated person's legs are in frame.
        self.assertIsNone(head_box(300, 88, 338, 195, frame_height=843))

    def test_a_person_walking_the_hall_still_has_a_head(self) -> None:
        located = head_box(400, 90, 520, 620, frame_height=1080)
        self.assertIsNotNone(located)

    def test_a_person_cut_off_at_the_camera_keeps_a_head(self) -> None:
        located = head_box(250, 760, 400, 1072, frame_height=1080)
        self.assertIsNotNone(located)

    def test_shoes_at_the_far_end_are_not_a_head(self) -> None:
        # The live hall only showed the shoes. That is not a skull.
        self.assertIsNone(head_box(471, 0, 515, 53, frame_height=1080))
        self.assertIsNone(head_box(308, 0, 326, 47, frame_height=720))

    def test_a_person_at_the_far_end_of_the_hall_keeps_a_head(self) -> None:
        # This walk was a real body at the top of the picture, not a pair of shoes.
        located = head_box(324, 1, 377, 92, frame_height=560)
        self.assertIsNotNone(located)

    def test_the_crown_is_above_the_feet(self) -> None:
        located = head_box(300, 80, 380, 520, frame_height=720)
        self.assertIsNotNone(located)
        assert located is not None
        _x1, y1, _x2, y2, _px, py = located
        self.assertLess(y2, 160)
        self.assertLess(py, 120)
        self.assertGreaterEqual(py, y1)

    def test_a_person_still_up_the_hall_keeps_a_head(self) -> None:
        # Dropping every box in the top of the frame missed people walking in.
        located = head_box(400, 80, 480, 360, frame_height=1080)
        self.assertIsNotNone(located)


class CarriedChildTests(unittest.TestCase):
    def test_two_faces_on_one_person_count_as_two(self) -> None:
        adult = person(7, (100, 40, 220, 400))
        adult_face = (130, 50, 170, 100)
        child_face = (150, 140, 190, 185)
        counted = split_carried_people([adult], [adult_face, child_face], 640, 480, ExtraTracks())
        ids = sorted(item.track_id for item in counted)
        self.assertEqual(ids, [7, 7001])
        child = next(item for item in counted if item.track_id == 7001)
        self.assertEqual(child.foot_y, adult.y2)
        self.assertEqual(child.foot_x, (adult.x1 + adult.x2) / 2)

    def test_one_face_does_not_add_a_second_person(self) -> None:
        adult = person(2, (100, 40, 220, 400))
        counted = split_carried_people([adult], [(140, 50, 180, 110)], 640, 480, ExtraTracks())
        self.assertEqual([item.track_id for item in counted], [2])

    def test_face_on_the_smaller_box_is_not_counted_twice(self) -> None:
        adult = person(1, (80, 30, 250, 420))
        child = person(2, (150, 120, 210, 250))
        child_face = (160, 130, 200, 175)
        adult_face = (110, 40, 150, 95)
        counted = split_carried_people(
            [adult, child],
            [adult_face, child_face],
            640,
            480,
            ExtraTracks(),
        )
        self.assertEqual(sorted(item.track_id for item in counted), [1, 2])

    def test_a_lone_face_becomes_a_person_and_keeps_its_id(self) -> None:
        extras = ExtraTracks()
        first = split_carried_people([], [(40, 40, 80, 90)], 640, 480, extras)
        second = split_carried_people([], [(48, 46, 88, 96)], 640, 480, extras)
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0].track_id, second[0].track_id)


if __name__ == "__main__":
    unittest.main()
