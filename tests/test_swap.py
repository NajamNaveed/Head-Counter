import unittest

from door_counter.geometry import Line, PeopleCounter, inside_sign

LINE = Line(0, 300, 640, 300)
SIGN = inside_sign("horizontal", "above")  # walking up the picture is In


def person(label: int, x: float, feet_y: float) -> tuple:
    return (label, x, feet_y, x, feet_y - 140)


def count(frames: list[list[tuple]]) -> list[str]:
    counter = PeopleCounter(deadband=8)
    seen: list[str] = []
    for people in frames:
        seen += [event.direction for event in counter.update(people, LINE, SIGN)]
    return seen


def two_walk_in(lag: float, swap_frames: set[int], gap: float = 80, step: float = 22) -> list[list[tuple]]:
    """Two people walking In, the second `lag` pixels behind. The tracker swaps labels on swap_frames."""
    labels = {"a": 1, "b": 2}
    frames = []
    for index in range(40):
        a_feet = 560 - step * index
        if index in swap_frames:
            labels["a"], labels["b"] = labels["b"], labels["a"]
        frames.append([person(labels["a"], 250, a_feet), person(labels["b"], 250 + gap, a_feet + lag)])
    return frames


class LabelSwapTests(unittest.TestCase):
    def test_staggered_pair_with_a_label_swap_is_two_ins_and_no_out(self) -> None:
        # One person has crossed, the other has not. The tracker hands each the other's label.
        # Read literally that is a person walking back out and another jumping in.
        self.assertEqual(count(two_walk_in(lag=100, swap_frames={7})), ["in", "in"])

    def test_the_swap_can_happen_at_any_point_of_the_walk(self) -> None:
        for frame in range(3, 30):
            with self.subTest(swap_frame=frame):
                self.assertEqual(count(two_walk_in(lag=100, swap_frames={frame})), ["in", "in"])

    def test_side_by_side_pair_with_a_swap_still_counts_both(self) -> None:
        for frame in range(2, 30):
            with self.subTest(swap_frame=frame):
                self.assertEqual(count(two_walk_in(lag=0, swap_frames={frame})), ["in", "in"])

    def test_repeated_swaps_do_not_lose_anyone(self) -> None:
        self.assertEqual(count(two_walk_in(lag=60, swap_frames={6, 7, 12, 15, 18})), ["in", "in"])

    def test_two_people_passing_in_one_lane_are_still_one_in_and_one_out(self) -> None:
        frames = []
        for index in range(40):
            frames.append([person(1, 300, 560 - 22 * index), person(2, 360, 40 + 22 * index + 140)])
        self.assertEqual(sorted(count(frames)), ["in", "out"])

    def test_a_swap_between_people_walking_opposite_ways_is_repaired(self) -> None:
        labels = {"a": 1, "b": 2}
        frames = []
        for index in range(40):
            if index == 15:
                labels["a"], labels["b"] = labels["b"], labels["a"]
            frames.append([
                person(labels["a"], 300, 560 - 22 * index),
                person(labels["b"], 380, 40 + 22 * index + 140),
            ])
        self.assertEqual(sorted(count(frames)), ["in", "out"])

    def test_people_who_have_not_started_moving_are_never_swapped(self) -> None:
        # Two frames in, no history of motion: the counter must not guess.
        counter = PeopleCounter(deadband=6)
        line = Line(160, 0, 160, 240)
        sign = inside_sign("vertical", "right")
        counter.update([(1, 40, 120), (2, 280, 120)], line, sign)
        events = counter.update([(1, 250, 120), (2, 30, 120)], line, sign)
        self.assertEqual({event.track_id: event.direction for event in events}, {1: "in", 2: "out"})


if __name__ == "__main__":
    unittest.main()
