import unittest

from door_counter.geometry import PeopleCounter, door_line, inside_sign

LINE = door_line(640, 600, "horizontal", 0.5)  # y = 300
SIGN = inside_sign("horizontal", "above")  # walking up the picture is In


def walker(label: int, head_y: float, x: float = 300, height: float = 450) -> tuple:
    """A person close to the camera: a tall body that straddles the line for a long time."""
    return (label, x, head_y + height, x, head_y)


def run(frames: list[list[tuple]], dt: float = 0.2) -> list[str]:
    counter = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=8)
    seen: list[str] = []
    for people in frames:
        seen += [event.direction for event in counter.update(people, LINE, SIGN, dt=dt)]
    return seen


def walk_up(label_for_frame, start: float = 520, speed: float = 45, frames: int = 16, x: float = 300) -> list[list[tuple]]:
    return [[walker(label_for_frame(index), start - speed * index, x=x)] for index in range(frames)]


class SamePersonNewIdTests(unittest.TestCase):
    def test_a_new_id_on_a_body_still_across_the_line_is_not_counted_again(self) -> None:
        # One person. The tracker swaps their id to 2 while the tall body still straddles the line.
        frames = walk_up(lambda index: 1 if index < 9 else 2)
        self.assertEqual(run(frames), ["in"])

    def test_the_new_id_may_arrive_after_a_missed_picture(self) -> None:
        frames = walk_up(lambda index: 1 if index < 8 else 2)
        del frames[8]  # nothing detected for one picture
        self.assertEqual(run(frames), ["in"])

    def test_the_same_at_full_speed_and_at_live_speed(self) -> None:
        slow = walk_up(lambda index: 1 if index < 9 else 2)
        fast: list[list[tuple]] = []
        for index in range(1, 6 * 16):
            blend = index / 6.0
            low = int(blend)
            high = min(low + 1, 15)
            fraction = blend - low
            head = (520 - 45 * low) * (1 - fraction) + (520 - 45 * high) * fraction
            fast.append([walker(1 if index / 6.0 < 9 else 2, head)])
        self.assertEqual(run(slow, dt=0.2), ["in"])
        self.assertEqual(run(fast, dt=1 / 30), ["in"])


class DifferentPersonTests(unittest.TestCase):
    def test_a_reused_id_for_the_next_person_still_counts_them(self) -> None:
        # Person A walks in and the tracker loses them; person B arrives at the bottom with A's old id.
        first = walk_up(lambda index: 1, frames=12)
        gap: list[list[tuple]] = [[], []]
        second = walk_up(lambda index: 1, frames=12)
        self.assertEqual(run(first + gap + second), ["in", "in"])

    def test_the_next_person_in_the_queue_is_not_swallowed(self) -> None:
        # B is a body-length behind A and appears under a new id just as A's id disappears.
        frames = []
        for index in range(18):
            people = []
            if index < 8:
                people.append(walker(1, 520 - 45 * index))
            if index >= 6:
                people.append(walker(2, 520 - 45 * (index - 6) + 150, x=330))
            frames.append(people)
        self.assertEqual(run(frames), ["in", "in"])

    def test_two_people_side_by_side_both_count(self) -> None:
        frames = [[walker(1, 520 - 45 * index, x=240), walker(2, 520 - 45 * index, x=400)] for index in range(16)]
        self.assertEqual(run(frames), ["in", "in"])

    def test_a_real_turn_back_still_counts_the_way_out(self) -> None:
        up = [[walker(1, 520 - 45 * index)] for index in range(10)]
        down = [[walker(1, 520 - 45 * 9 + 45 * index)] for index in range(1, 14)]
        self.assertEqual(run(up + down), ["in", "out"])


if __name__ == "__main__":
    unittest.main()
