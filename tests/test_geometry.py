import unittest

from door_counter.geometry import (
    HeadMotion,
    Line,
    PeopleCounter,
    crossing_point,
    door_line,
    inside_sign,
    side_of,
)


class GeometryTests(unittest.TestCase):
    def test_horizontal_signs(self) -> None:
        line = Line(0, 100, 200, 100)
        self.assertEqual(side_of(line, 40, 160, deadband=4), 1)
        self.assertEqual(side_of(line, 40, 40, deadband=4), -1)
        self.assertEqual(side_of(line, 40, 102, deadband=8), 0)

    def test_vertical_signs(self) -> None:
        line = Line(100, 0, 100, 200)
        self.assertEqual(side_of(line, 40, 80, deadband=4), 1)
        self.assertEqual(side_of(line, 160, 80, deadband=4), -1)
        self.assertEqual(inside_sign("vertical", "left"), 1)
        self.assertEqual(inside_sign("vertical", "right"), -1)
        self.assertEqual(inside_sign("horizontal", "below"), 1)
        self.assertEqual(inside_sign("horizontal", "above"), -1)

    def test_enter_when_walking_below_a_horizontal_line(self) -> None:
        counter = PeopleCounter(deadband=8)
        line = door_line(200, 200, "horizontal", 0.5)
        sign = inside_sign("horizontal", "below")
        counter.update([(7, 40, 40)], line, sign)
        events = counter.update([(7, 40, 160)], line, sign)
        self.assertEqual([event.direction for event in events], ["in"])
        self.assertEqual(counter.entered, 1)
        self.assertEqual(counter.exited, 0)

    def test_walking_back_toward_the_camera_counts_out(self) -> None:
        counter = PeopleCounter(deadband=8)
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "above")
        # Head is still inside while the feet have already crossed.
        counter.update([(9, 80, 130, 80, 70)], line, sign)
        events = counter.update([(9, 80, 180, 80, 120)], line, sign)
        self.assertEqual([event.direction for event in events], ["out"])
        self.assertEqual(counter.exited, 1)
        self.assertEqual(counter.entered, 0)

    def test_the_head_counts_when_the_feet_stay_on_the_same_side(self) -> None:
        counter = PeopleCounter(deadband=8, cool_frames=0)
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "above")
        counter.update([(3, 80, 180, 80, 140)], line, sign)
        events = counter.update([(3, 80, 170, 80, 60)], line, sign)
        self.assertEqual([event.direction for event in events], ["in"])
        self.assertEqual(counter.entered, 1)
        again = counter.update([(3, 80, 165, 80, 40)], line, sign)
        self.assertEqual(again, [])
        leaving = counter.update([(3, 80, 190, 80, 150)], line, sign)
        self.assertEqual([event.direction for event in leaving], ["out"])
        self.assertEqual(counter.exited, 1)

    def test_a_line_through_the_body_still_counts(self) -> None:
        counter = PeopleCounter(deadband=8, cool_frames=0)
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "above")
        # Head stays above the line and feet stay below. The body center crosses.
        counter.update([(5, 80, 160, 80, 40, 80, 120)], line, sign)
        events = counter.update([(5, 80, 150, 80, 30, 80, 70)], line, sign)
        self.assertEqual([event.direction for event in events], ["in"])
        self.assertEqual(counter.entered, 1)
        again = counter.update([(5, 80, 140, 80, 20, 80, 50)], line, sign)
        self.assertEqual(again, [])
        leaving = counter.update([(5, 80, 170, 80, 50, 80, 130)], line, sign)
        self.assertEqual([event.direction for event in leaving], ["out"])
        self.assertEqual(counter.exited, 1)

    def test_head_and_feet_crossing_together_count_once(self) -> None:
        counter = PeopleCounter(deadband=8)
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "above")
        counter.update([(1, 80, 160, 80, 140)], line, sign)
        events = counter.update([(1, 80, 40, 80, 20)], line, sign)
        self.assertEqual([event.direction for event in events], ["in"])
        self.assertEqual(counter.entered, 1)

    def test_a_person_entering_is_not_counted_as_out(self) -> None:
        counter = PeopleCounter(deadband=8)
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "above")
        # Body center walks from the camera side into the room.
        counter.update([(9, 80, 160, 80, 100, 80, 140)], line, sign)
        events = counter.update([(9, 80, 80, 80, 30, 80, 50)], line, sign)
        self.assertEqual([event.direction for event in events], ["in"])
        self.assertEqual(counter.exited, 0)

    def test_exit_and_no_double_count(self) -> None:
        counter = PeopleCounter(deadband=8)
        line = door_line(200, 200, "horizontal", 0.5)
        sign = inside_sign("horizontal", "below")
        counter.update([(3, 40, 160)], line, sign)
        counter.update([(3, 40, 40)], line, sign)
        jitter = counter.update([(3, 40, 48)], line, sign)
        again = counter.update([(3, 40, 30)], line, sign)
        self.assertEqual(counter.exited, 1)
        self.assertEqual(counter.entered, 0)
        self.assertEqual(jitter, [])
        self.assertEqual(again, [])

    def test_crossing_is_kept_when_a_frame_lands_on_the_line(self) -> None:
        counter = PeopleCounter(deadband=8)
        line = Line(0, 100, 200, 100)
        counter.update([(4, 40, 130)], line, inside_sign("horizontal", "below"))
        counter.update([(4, 40, 104)], line, inside_sign("horizontal", "below"))
        events = counter.update([(4, 40, 70)], line, inside_sign("horizontal", "below"))
        self.assertEqual([event.direction for event in events], ["out"])
        self.assertEqual(counter.exited, 1)

    def test_two_boxes_on_one_person_count_once(self) -> None:
        counter = PeopleCounter()
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "below")
        counter.update([(1, 80, 40), (2, 96, 40)], line, sign)
        counter.update([(1, 80, 160), (2, 96, 160)], line, sign)
        self.assertEqual(counter.entered, 1)

    def test_two_people_in_a_narrow_door_both_count(self) -> None:
        counter = PeopleCounter()
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "below")
        counter.update([(1, 180, 40), (2, 210, 40)], line, sign)
        counter.update([(1, 180, 160), (2, 210, 160)], line, sign)
        self.assertEqual(counter.entered, 2)

    def test_a_carried_child_is_not_merged_with_the_adult(self) -> None:
        counter = PeopleCounter()
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "below")
        counter.update([(7, 80, 40), (7001, 80, 40)], line, sign)
        counter.update([(7, 80, 160), (7001, 80, 160)], line, sign)
        self.assertEqual(counter.entered, 2)

    def test_two_people_crossing_together_both_count(self) -> None:
        counter = PeopleCounter()
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "below")
        counter.update([(1, 40, 40), (2, 300, 40)], line, sign)
        counter.update([(1, 40, 160), (2, 300, 160)], line, sign)
        self.assertEqual(counter.entered, 2)

    def test_wobble_on_the_line_does_not_change_the_tally(self) -> None:
        counter = PeopleCounter(deadband=28)
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "below")
        counter.update([(4, 80, 40)], line, sign)
        counter.update([(4, 80, 78)], line, sign)
        counter.update([(4, 80, 88)], line, sign)
        self.assertEqual(counter.entered, 0)
        self.assertEqual(counter.exited, 0)
        counter.update([(4, 80, 160)], line, sign)
        self.assertEqual((counter.entered, counter.exited), (1, 0))

    def test_a_new_track_id_still_counts_the_same_crossing(self) -> None:
        counter = PeopleCounter(deadband=8)
        line = door_line(200, 200, "horizontal", 0.5)
        sign = inside_sign("horizontal", "below")
        counter.update([(7, 40, 40)], line, sign)
        events = counter.update([(8, 48, 160)], line, sign)
        self.assertEqual([event.direction for event in events], ["in"])
        self.assertEqual(counter.entered, 1)

    def test_person_beside_the_door_is_ignored(self) -> None:
        counter = PeopleCounter(deadband=4)
        line = Line(50, 100, 150, 100)
        sign = 1
        counter.update([(1, 5, 40)], line, sign)
        events = counter.update([(1, 5, 160)], line, sign)
        self.assertEqual(events, [])
        self.assertEqual(counter.entered, 0)

    def test_a_one_frame_bounce_after_in_is_not_counted_as_out(self) -> None:
        """Live hallway bug: In then an instant Out from box jitter."""
        counter = PeopleCounter(deadband=8, confirm_hits=1, cool_frames=20)
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "above")
        events = counter.update([(5, 80, 180, 80, 120, 80, 150)], line, sign)
        self.assertEqual(events, [])
        events = counter.update([(5, 80, 140, 80, 40, 80, 70)], line, sign)
        self.assertEqual([event.direction for event in events], ["in"])
        self.assertEqual(counter.entered, 1)
        # One-frame bounce back toward the camera must not add Out.
        bounce = counter.update([(5, 80, 170, 80, 90, 80, 130)], line, sign)
        self.assertEqual(bounce, [])
        self.assertEqual(counter.exited, 0)
        # Recovering on the inside during cooldown still stays In-only.
        again = counter.update([(5, 80, 125, 80, 25, 80, 50)], line, sign)
        self.assertEqual(again, [])
        self.assertEqual((counter.entered, counter.exited), (1, 0))

    def test_two_people_walking_in_both_count_with_confirm(self) -> None:
        counter = PeopleCounter(deadband=8, confirm_hits=1, cool_frames=10)
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "above")
        counter.update(
            [(1, 70, 220, 70, 120, 70, 150), (2, 240, 230, 240, 130, 240, 160)],
            line,
            sign,
        )
        events = counter.update(
            [(1, 70, 160, 70, 20, 70, 60), (2, 240, 170, 240, 30, 240, 70)],
            line,
            sign,
        )
        self.assertEqual([event.direction for event in events], ["in", "in"])
        self.assertEqual(counter.entered, 2)
        self.assertEqual(counter.exited, 0)

    def test_two_people_walking_out_are_not_split(self) -> None:
        counter = PeopleCounter(deadband=8)
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "above")
        counter.update(
            [
                (1, 70, 160, 70, 20, 70, 60),
                (2, 240, 170, 240, 30, 240, 70),
            ],
            line,
            sign,
        )
        events = counter.update(
            [
                (1, 70, 220, 70, 10, 70, 150),
                (2, 240, 230, 240, 20, 240, 160),
            ],
            line,
            sign,
        )
        self.assertEqual([event.direction for event in events], ["out", "out"])
        self.assertEqual(counter.entered, 0)
        self.assertEqual(counter.exited, 2)

    def test_two_people_walking_in_both_count(self) -> None:
        counter = PeopleCounter(deadband=8)
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "above")
        counter.update(
            [
                (1, 70, 220, 70, 120, 70, 150),
                (2, 240, 230, 240, 130, 240, 160),
            ],
            line,
            sign,
        )
        events = counter.update(
            [
                (1, 70, 160, 70, 20, 70, 60),
                (2, 240, 170, 240, 30, 240, 70),
            ],
            line,
            sign,
        )
        self.assertEqual([event.direction for event in events], ["in", "in"])
        self.assertEqual(counter.entered, 2)
        self.assertEqual(counter.exited, 0)

    def test_a_growing_box_does_not_count_the_opposite_way(self) -> None:
        counter = PeopleCounter(deadband=8)
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "above")
        # One person walks out. The other stays on the camera side while the
        # head of the box pops above the line.
        counter.update(
            [
                (1, 70, 180, 70, 40, 70, 70),
                (2, 220, 210, 220, 130, 220, 160),
            ],
            line,
            sign,
        )
        events = counter.update(
            [
                (1, 70, 230, 70, 80, 70, 150),
                (2, 220, 250, 220, 60, 220, 180),
            ],
            line,
            sign,
        )
        self.assertEqual([event.direction for event in events], ["out"])
        self.assertEqual(counter.entered, 0)
        self.assertEqual(counter.exited, 1)

    def test_body_center_cross_counts_even_if_box_bottom_jitters(self) -> None:
        """Overhead cams: feet/box-bottom often drift; body center is the truth."""
        counter = PeopleCounter(deadband=8, cool_frames=0)
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "above")
        counter.update([(4, 80, 140, 80, 90, 80, 130)], line, sign)
        events = counter.update([(4, 80, 200, 80, 40, 80, 70)], line, sign)
        self.assertEqual([event.direction for event in events], ["in"])
        self.assertEqual(counter.entered, 1)

    def test_two_people_opposite_directions(self) -> None:
        counter = PeopleCounter(deadband=6)
        line = door_line(320, 240, "vertical", 0.5)
        sign = inside_sign("vertical", "right")
        counter.update([(1, 40, 120), (2, 280, 120)], line, sign)
        events = counter.update([(1, 250, 120), (2, 30, 120)], line, sign)
        directions = {event.track_id: event.direction for event in events}
        self.assertEqual(directions[1], "in")
        self.assertEqual(directions[2], "out")
        self.assertEqual(counter.entered, 1)
        self.assertEqual(counter.exited, 1)

    def test_sparse_frames_still_count_in_then_out(self) -> None:
        """Slow detector: big jumps across the hallway line still tally."""
        counter = PeopleCounter(deadband=6, confirm_hits=1, cool_frames=4)
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "above")
        counter.update([(11, 90, 220, 90, 150, 90, 180)], line, sign)
        entered = counter.update([(11, 90, 40, 90, 10, 90, 30)], line, sign)
        self.assertEqual([event.direction for event in entered], ["in"])
        self.assertEqual(counter.entered, 1)
        for _ in range(6):
            counter.update([(11, 90, 35, 90, 8, 90, 25)], line, sign)
        left = counter.update([(11, 90, 230, 90, 160, 90, 190)], line, sign)
        self.assertEqual([event.direction for event in left], ["out"])
        self.assertEqual((counter.entered, counter.exited), (1, 1))

    def test_id_switch_does_not_double_count_out(self) -> None:
        """Live bug: one person leaves, ByteTrack flips id, Out becomes 2."""
        counter = PeopleCounter(deadband=6, confirm_hits=1, cool_frames=20)
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "above")
        counter.update([(5, 90, 40, 90, 10, 90, 30)], line, sign)
        first = counter.update([(5, 90, 220, 90, 150, 90, 180)], line, sign)
        self.assertEqual([event.direction for event in first], ["out"])
        self.assertEqual(counter.exited, 1)
        # Old id vanishes; new id appears still on the camera side.
        counter.update([], line, sign)
        again = counter.update([(9, 95, 230, 95, 160, 95, 190)], line, sign)
        self.assertEqual(again, [])
        self.assertEqual(counter.exited, 1)

    def test_fast_jump_out_still_counts_once(self) -> None:
        counter = PeopleCounter(deadband=6, confirm_hits=1, cool_frames=12)
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "above")
        counter.update([(3, 100, 50, 100, 15, 100, 35)], line, sign)
        events = counter.update([(3, 100, 240, 100, 170, 100, 200)], line, sign)
        self.assertEqual([event.direction for event in events], ["out"])
        self.assertEqual(counter.exited, 1)

    def test_next_person_can_count_after_previous_left(self) -> None:
        """Live bug: after a few In/Out, later people were detected but not counted."""
        counter = PeopleCounter(deadband=6, confirm_hits=1, cool_frames=8, max_missing=5)
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "above")
        counter.update([(1, 90, 220, 90, 150, 90, 180)], line, sign)
        counter.update([(1, 90, 40, 90, 10, 90, 30)], line, sign)
        self.assertEqual(counter.entered, 1)
        for _ in range(8):
            counter.update([], line, sign)
        # New person, same hallway path, same direction — must still count.
        counter.update([(2, 95, 230, 95, 160, 95, 185)], line, sign)
        events = counter.update([(2, 95, 45, 95, 12, 95, 32)], line, sign)
        self.assertEqual([event.direction for event in events], ["in"])
        self.assertEqual(counter.entered, 2)

    def test_a_new_id_far_along_the_hall_still_counts(self) -> None:
        """Slow detector: ByteTrack mints a new id after a big jump across the line."""
        counter = PeopleCounter(deadband=6, confirm_hits=1, cool_frames=8)
        line = Line(0, 100, 960, 100)
        sign = inside_sign("horizontal", "above")
        counter.update([(4, 400, 220, 400, 80, 400, 160)], line, sign)
        counter.update([], line, sign)
        events = counter.update([(19, 420, 40, 420, 10, 420, 30)], line, sign)
        self.assertEqual([event.direction for event in events], ["in"])
        self.assertEqual(counter.entered, 1)

    def test_a_short_step_on_the_line_still_counts_in(self) -> None:
        """Live bug: the box turned green for In, but a short step was not counted."""
        counter = PeopleCounter(deadband=6, confirm_hits=1, cool_frames=0)
        line = Line(0, 100, 960, 100)
        sign = inside_sign("horizontal", "above")
        counter.update([(8, 200, 150, 200, 70, 200, 118)], line, sign)
        events = counter.update([(8, 200, 138, 200, 58, 200, 106)], line, sign)
        self.assertEqual([event.direction for event in events], ["in"])
        self.assertEqual(counter.entered, 1)
        self.assertEqual(counter.exited, 0)

    def test_center_can_stay_outside_while_the_body_crosses(self) -> None:
        """Overhead hall: the box cuts the line but the center never changes side."""
        counter = PeopleCounter(deadband=6, confirm_hits=1, cool_frames=4)
        line = Line(0, 100, 960, 100)
        sign = inside_sign("horizontal", "above")
        counter.update([(4, 80, 200, 80, 60, 80, 140)], line, sign)
        events = counter.update([(4, 80, 280, 80, 80, 80, 210)], line, sign)
        self.assertEqual([event.direction for event in events], ["out"])
        self.assertEqual(counter.exited, 1)
        self.assertEqual(counter.entered, 0)

    def test_a_gap_outside_does_not_count_out_again(self) -> None:
        """Live bug: one person leaves, the box drops, Out becomes 2."""
        counter = PeopleCounter(deadband=6, confirm_hits=1, cool_frames=4)
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "above")
        counter.update([(5, 90, 40, 90, 10, 90, 30)], line, sign)
        first = counter.update([(5, 90, 220, 90, 150, 90, 180)], line, sign)
        self.assertEqual([event.direction for event in first], ["out"])
        for _ in range(10):
            counter.update([], line, sign)
        # Still outside. The box cuts the line and shifts, but it is the same exit.
        again = counter.update([(5, 100, 250, 100, 70, 100, 200)], line, sign)
        self.assertEqual(again, [])
        self.assertEqual(counter.exited, 1)
        # Coming back after that gap is the real In.
        back = counter.update([(5, 90, 30, 90, 8, 90, 20)], line, sign)
        self.assertEqual([event.direction for event in back], ["in"])
        self.assertEqual((counter.entered, counter.exited), (1, 1))

    def test_a_return_during_the_bounce_lock_still_counts(self) -> None:
        """Live bug: the way back started while the lock was on, so In was dropped."""
        counter = PeopleCounter(deadband=6, confirm_hits=1, cool_frames=4)
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "above")
        counter.update([(6, 80, 200, 80, 140, 80, 180)], line, sign)
        entered = counter.update([(6, 80, 40, 80, 10, 80, 30)], line, sign)
        self.assertEqual([event.direction for event in entered], ["in"])
        # Step back across the line, but not far enough to count inside the lock.
        held = counter.update([(6, 80, 150, 80, 70, 80, 105)], line, sign)
        self.assertEqual(held, [])
        self.assertEqual(counter.exited, 0)
        # They stay outside. The exit must land once the lock ends.
        later = []
        for _ in range(6):
            later.extend(counter.update([(6, 82, 200, 82, 130, 82, 170)], line, sign))
        self.assertEqual([event.direction for event in later], ["out"])
        self.assertEqual((counter.entered, counter.exited), (1, 1))

    def test_five_people_each_count_in_then_out(self) -> None:
        counter = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=0)
        line = door_line(800, 480, "horizontal", 0.5)
        sign = inside_sign("horizontal", "below")
        above = [(index, 80 + index * 70, 80) for index in range(5)]
        below = [(index, 80 + index * 70, 320) for index in range(5)]
        counter.update(above, line, sign)
        entered = counter.update(below, line, sign)
        self.assertEqual(sorted(event.direction for event in entered), ["in"] * 5)
        self.assertEqual(counter.entered, 5)
        left = counter.update(above, line, sign)
        self.assertEqual(sorted(event.direction for event in left), ["out"] * 5)
        self.assertEqual((counter.entered, counter.exited), (5, 5))

    def test_a_short_step_back_is_not_a_second_direction(self) -> None:
        """One walk through the door is one count. A wobble is not Out."""
        counter = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=6, max_missing=18)
        line = Line(0, 340, 640, 340)
        sign = inside_sign("horizontal", "above")
        counter.update([(1, 300, 480, 300, 400, 300, 440)], line, sign)
        entered = counter.update([(1, 300, 360, 300, 280, 300, 330)], line, sign)
        self.assertEqual([event.direction for event in entered], ["in"])
        wobble = counter.update([(1, 300, 450, 300, 360, 300, 390)], line, sign)
        self.assertEqual(wobble, [])
        self.assertEqual(counter.exited, 0)
        # They actually walk back out, well clear of the entry.
        left = counter.update([(1, 300, 560, 300, 430, 300, 500)], line, sign)
        self.assertEqual([event.direction for event in left], ["out"])
        self.assertEqual((counter.entered, counter.exited), (1, 1))

    def test_two_people_walking_back_in_both_count(self) -> None:
        """Both outs counted. Both coming back in must count too."""
        counter = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=6, max_missing=18)
        line = Line(0, 340, 640, 340)
        sign = inside_sign("horizontal", "above")
        counter.update(
            [
                (1, 300, 200, 300, 120, 300, 160),
                (2, 328, 200, 328, 120, 328, 160),
            ],
            line,
            sign,
        )
        left = counter.update(
            [
                (1, 300, 520, 300, 300, 300, 400),
                (2, 328, 520, 328, 300, 328, 400),
            ],
            line,
            sign,
        )
        self.assertEqual(sorted(event.direction for event in left), ["out", "out"])
        for _ in range(8):
            counter.update(
                [
                    (1, 300, 360, 300, 300, 300, 352),
                    (2, 328, 362, 328, 300, 328, 354),
                ],
                line,
                sign,
            )
        back = counter.update(
            [
                (1, 300, 300, 300, 250, 300, 328),
                (2, 328, 300, 328, 250, 328, 326),
            ],
            line,
            sign,
        )
        self.assertEqual(sorted(event.direction for event in back), ["in", "in"])
        self.assertEqual((counter.entered, counter.exited), (2, 2))

    def test_a_sideways_jitter_is_not_another_exit(self) -> None:
        """One person shifting a little to the side is not a second Out."""
        counter = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=6, max_missing=18)
        line = Line(0, 340, 640, 340)
        sign = inside_sign("horizontal", "above")
        counter.update([(1, 300, 200, 300, 120, 300, 160)], line, sign)
        first = counter.update([(1, 300, 520, 300, 300, 300, 400)], line, sign)
        self.assertEqual([event.direction for event in first], ["out"])
        # New id, already outside, a little to the side. Not another person.
        counter.update([(2, 332, 470, 332, 300, 332, 400)], line, sign)
        again = counter.update([(2, 332, 560, 332, 360, 332, 470)], line, sign)
        self.assertEqual(again, [])
        self.assertEqual(counter.exited, 1)

    def test_a_new_id_still_at_the_door_does_not_count_again(self) -> None:
        """One exit, then a new id while they are still in the doorway."""
        counter = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=6, max_missing=18)
        line = Line(0, 340, 640, 340)
        sign = inside_sign("horizontal", "above")
        counter.update([(1, 320, 400, 320, 180, 320, 200)], line, sign)
        first = counter.update([(1, 320, 480, 320, 360, 320, 400)], line, sign)
        self.assertEqual([event.direction for event in first], ["out"])
        for _ in range(4):
            counter.update([], line, sign)
        again = counter.update([(2, 330, 500, 330, 380, 330, 420)], line, sign)
        self.assertEqual(again, [])
        self.assertEqual(counter.exited, 1)

    def test_a_new_id_right_after_the_count_is_not_a_second_person(self) -> None:
        counter = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=8)
        line = door_line(800, 480, "horizontal", 0.5)
        sign = inside_sign("horizontal", "below")
        counter.update([(1, 200, 80)], line, sign)
        first = counter.update([(1, 200, 320)], line, sign)
        self.assertEqual([event.direction for event in first], ["in"])
        again = counter.update([(9, 220, 330)], line, sign)
        self.assertEqual(again, [])
        self.assertEqual((counter.entered, counter.exited), (1, 0))

    def test_the_next_person_counts_after_the_lock_passes(self) -> None:
        counter = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=8)
        line = door_line(800, 480, "horizontal", 0.5)
        sign = inside_sign("horizontal", "below")
        counter.update([(1, 200, 80)], line, sign)
        counter.update([(1, 200, 320)], line, sign)
        for _ in range(6):
            counter.update([], line, sign)
        counter.update([(2, 210, 80)], line, sign)
        second = counter.update([(2, 210, 320)], line, sign)
        self.assertEqual([event.direction for event in second], ["in"])
        self.assertEqual(counter.entered, 2)

    def test_the_exit_counts_when_the_skull_is_still_inside(self) -> None:
        """Walking out toward the camera: the crown stays inside, the body leaves."""
        counter = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=6, max_missing=18)
        line = Line(0, 340, 640, 340)
        sign = inside_sign("horizontal", "above")
        hx, hy, fx, fy = 300.0, 200.0, 300.0, 360.0
        cx, cy = crossing_point(hx, hy, fx, fy)
        self.assertLess(cy, 340)
        counter.update([(1, fx, fy, hx, hy, cx, cy)], line, sign)
        hx, hy, fx, fy = 300.0, 280.0, 300.0, 520.0
        cx, cy = crossing_point(hx, hy, fx, fy)
        self.assertGreater(cy, 340)
        self.assertLess(hy, 340)
        left = counter.update([(1, fx, fy, hx, hy, cx, cy)], line, sign)
        self.assertEqual([event.direction for event in left], ["out"])
        wobble_y = cy - 30
        wobble = counter.update([(1, fx, wobble_y + 80, hx, wobble_y - 40, fx, wobble_y)], line, sign)
        self.assertEqual(wobble, [])
        self.assertEqual((counter.entered, counter.exited), (0, 1))

    def test_the_head_counts_when_it_crosses_and_the_body_is_at_the_line(self) -> None:
        """The bracket is on the skull. That cross counts while the body is still at the line."""
        counter = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=6, max_missing=18)
        line = Line(0, 338, 640, 338)
        sign = inside_sign("horizontal", "above")
        counter.update([(1, 300, 420, 300, 200, 300, 280)], line, sign)
        left = counter.update([(1, 300, 520, 300, 360, 300, 308)], line, sign)
        self.assertEqual([event.direction for event in left], ["out"])
        counter.update([(1, 300, 500, 300, 340, 300, 300)], line, sign)
        back = counter.update([(1, 300, 400, 300, 180, 300, 270)], line, sign)
        self.assertEqual([event.direction for event in back], ["in"])
        self.assertEqual((counter.entered, counter.exited), (1, 1))

    def test_a_head_snap_back_does_not_flip_the_count(self) -> None:
        """Out, then the skull jumps back onto the body. That is not an In."""
        counter = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=6, max_missing=18)
        line = Line(0, 338, 640, 338)
        sign = inside_sign("horizontal", "above")
        counter.update([(1, 300, 420, 300, 200, 300, 280)], line, sign)
        left = counter.update([(1, 300, 520, 300, 360, 300, 308)], line, sign)
        self.assertEqual([event.direction for event in left], ["out"])
        snap = counter.update([(1, 300, 520, 300, 290, 300, 308)], line, sign)
        self.assertEqual(snap, [])
        self.assertEqual((counter.entered, counter.exited), (0, 1))

    def test_two_people_entering_together_both_count(self) -> None:
        """The person a step behind is detected. Their In is not dropped."""
        counter = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=6, max_missing=18)
        line = Line(0, 338, 640, 338)
        sign = inside_sign("horizontal", "above")
        # Both outside. The second is a step further from the door.
        counter.update(
            [
                (1, 260, 520, 260, 400, 260, 460),
                (2, 340, 620, 340, 470, 340, 540),
            ],
            line,
            sign,
        )
        # First person's body is inside. Second person's head is inside,
        # but the upper body is still well outside.
        counter.update(
            [
                (1, 260, 400, 260, 250, 260, 300),
                (2, 340, 560, 340, 300, 340, 420),
            ],
            line,
            sign,
        )
        # The second skull stays inside and the body walks toward the line.
        events = counter.update(
            [
                (1, 260, 360, 260, 200, 260, 260),
                (2, 340, 500, 340, 250, 340, 370),
            ],
            line,
            sign,
        )
        self.assertEqual(counter.entered, 2)
        self.assertEqual(counter.exited, 0)
        # Shoulder to shoulder: 20px apart is two people, not one box.
        close = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=6)
        line = Line(0, 100, 400, 100)
        sign = inside_sign("horizontal", "below")
        close.update([(1, 180, 40), (2, 200, 40)], line, sign)
        close.update([(1, 180, 160), (2, 200, 160)], line, sign)
        self.assertEqual(close.entered, 2)

    def test_six_people_leaving_in_a_file_all_count(self) -> None:
        """A queue through one narrow door, one after another, each counts out."""
        counter = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=6, max_missing=18)
        line = Line(0, 340, 640, 340)
        sign = inside_sign("horizontal", "above")
        xs = [250, 280, 310, 340, 370, 400]
        counter.update(
            [(index, x, 200, x, 120, x, 160) for index, x in enumerate(xs, start=1)],
            line,
            sign,
        )
        for index, x in enumerate(xs, start=1):
            frame = []
            for other, ox in enumerate(xs, start=1):
                if other <= index:
                    frame.append((other, ox, 520, ox, 300, ox, 400))
                else:
                    frame.append((other, ox, 200, ox, 120, ox, 160))
            counter.update(frame, line, sign)
        self.assertEqual((counter.entered, counter.exited), (0, 6))

    def test_the_next_person_from_inside_is_not_swallowed(self) -> None:
        """The first exit dropped its track. The next person out still counts."""
        counter = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=6, max_missing=18)
        line = Line(0, 340, 640, 340)
        sign = inside_sign("horizontal", "above")
        counter.update([(1, 300, 200, 300, 120, 300, 160)], line, sign)
        first = counter.update([(1, 300, 520, 300, 300, 300, 400)], line, sign)
        self.assertEqual([event.direction for event in first], ["out"])
        counter.update([], line, sign)
        counter.update([(2, 318, 200, 318, 120, 318, 160)], line, sign)
        second = counter.update([(2, 318, 520, 318, 300, 318, 400)], line, sign)
        self.assertEqual([event.direction for event in second], ["out"])
        self.assertEqual((counter.entered, counter.exited), (0, 2))


class HeadMotionTests(unittest.TestCase):
    def test_the_ring_stays_on_the_detected_head(self) -> None:
        motion = HeadMotion()
        motion.observe(1, 80, 280, 0.0, (70, 270, 90, 290, 0.8))
        motion.observe(1, 80, 160, 0.40, (70, 150, 90, 170, 0.8))
        held = motion.where(0.55)
        self.assertEqual(len(held), 1)
        _tid, x1, y1, _x2, _y2, _conf, hx, hy = held[0]
        # 300px/s upward for 0.15s, still on this head, not across the hall.
        self.assertAlmostEqual(hx, 80, delta=1)
        self.assertAlmostEqual(hy, 115, delta=2)
        self.assertAlmostEqual(x1, 70, delta=1)
        self.assertAlmostEqual(y1, 105, delta=2)
        self.assertEqual(motion.where(0.90), [])

    def test_a_slow_detector_still_slides_with_the_head(self) -> None:
        """A one-second gap is still this walk. The bracket keeps moving."""
        motion = HeadMotion()
        motion.observe(1, 80, 280, 0.0, (70, 270, 90, 290, 0.8))
        motion.observe(1, 80, 160, 1.20, (70, 150, 90, 170, 0.8))
        held = motion.where(1.90, keep=1.0)
        self.assertEqual(len(held), 1)
        _tid, _x1, y1, _x2, _y2, _conf, _hx, hy = held[0]
        self.assertAlmostEqual(hy, 90, delta=2)
        self.assertAlmostEqual(y1, 80, delta=2)

    def test_a_still_head_does_not_drift(self) -> None:
        motion = HeadMotion()
        motion.observe(1, 80, 160, 0.0, (70, 150, 90, 170, 0.8))
        motion.observe(1, 81, 161, 0.40, (71, 151, 91, 171, 0.8))
        held = motion.where(0.55)
        _tid, _x1, _y1, _x2, _y2, _conf, hx, hy = held[0]
        self.assertAlmostEqual(hx, 81, delta=1)
        self.assertAlmostEqual(hy, 161, delta=1)

    def test_a_jump_does_not_throw_the_mark(self) -> None:
        motion = HeadMotion()
        motion.observe(1, 80, 160, 0.0, (70, 150, 90, 170, 0.8))
        motion.observe(1, 400, 500, 0.30, (390, 490, 410, 510, 0.8))
        held = motion.where(0.45)
        _tid, _x1, _y1, _x2, _y2, _conf, hx, hy = held[0]
        self.assertAlmostEqual(hx, 400, delta=1)
        self.assertAlmostEqual(hy, 500, delta=1)

    def test_a_walk_counted_from_real_heads_counts_once(self) -> None:
        counter = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=8)
        line = Line(0, 200, 400, 200)
        sign = inside_sign("horizontal", "above")
        outside = [(4, 80, 280, 80, 280, 80, 280)]
        inside = [(4, 80, 80, 80, 80, 80, 80)]
        events = counter.update(outside, line, sign)
        events.extend(counter.update(inside, line, sign))
        self.assertEqual([event.direction for event in events], ["in"])
        self.assertEqual(counter.entered, 1)

    def test_the_same_walk_does_not_count_again_far_past_the_line(self) -> None:
        counter = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=8)
        line = Line(0, 400, 800, 400)
        sign = inside_sign("horizontal", "above")
        counter.update([(4, 200, 520, 200, 520, 200, 520)], line, sign)
        events = counter.update([(4, 200, 300, 200, 300, 200, 300)], line, sign)
        self.assertEqual([event.direction for event in events], ["in"])
        again = counter.update([(9, 210, 80, 210, 80, 210, 80)], line, sign)
        self.assertEqual(again, [])
        self.assertEqual(counter.entered, 1)

    def test_a_head_already_inside_still_counts_when_the_body_crosses(self) -> None:
        # Overhead view: the skull is past the line on the first sample.
        # The feet are still outside, and the next sample walks further in.
        counter = PeopleCounter(deadband=5, confirm_hits=1, cool_frames=8)
        line = Line(0, 400, 800, 400)
        sign = inside_sign("horizontal", "above")
        first = [(4, 200, 700, 200, 360, 200, 360)]
        second = [(4, 200, 640, 200, 320, 200, 320)]
        events = counter.update(first, line, sign)
        events.extend(counter.update(second, line, sign))
        self.assertEqual([event.direction for event in events], ["in"])
        self.assertEqual(counter.entered, 1)


if __name__ == "__main__":
    unittest.main()

