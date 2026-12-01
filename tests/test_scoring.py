import unittest

from door_counter.scoring import Event, parse_truth, score_events


class ParseTruthTests(unittest.TestCase):
    def test_comments_and_blank_lines_are_ignored(self) -> None:
        events = parse_truth("# clip 1\n\n12.5 in   # first\n31 OUT\n")
        self.assertEqual(events, [Event(12.5, "in"), Event(31.0, "out")])

    def test_bad_direction_names_the_line(self) -> None:
        with self.assertRaises(ValueError) as caught:
            parse_truth("1.0 in\n2.0 sideways\n")
        self.assertIn("line 2", str(caught.exception))

    def test_bad_time_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_truth("soon in\n")


class ScoreEventsTests(unittest.TestCase):
    def test_perfect_run(self) -> None:
        truth = [Event(5.0, "in"), Event(20.0, "out")]
        score = score_events(truth, [Event(5.4, "in"), Event(19.8, "out")])
        self.assertEqual(len(score.matched), 2)
        self.assertEqual((score.missed, score.false_counts, score.flipped), ([], [], []))
        self.assertEqual(score.recall, 1.0)
        self.assertEqual(score.precision, 1.0)

    def test_one_miss_and_one_false_count_do_not_cancel(self) -> None:
        # The totals agree (2 and 2); the events do not.
        truth = [Event(5.0, "in"), Event(20.0, "in")]
        counted = [Event(5.0, "in"), Event(40.0, "in")]
        score = score_events(truth, counted)
        self.assertEqual(len(score.matched), 1)
        self.assertEqual([e.at for e in score.missed], [20.0])
        self.assertEqual([e.at for e in score.false_counts], [40.0])

    def test_right_moment_wrong_direction_is_a_flip_not_two_errors(self) -> None:
        score = score_events([Event(8.0, "in")], [Event(8.2, "out")])
        self.assertEqual(len(score.flipped), 1)
        self.assertEqual(score.missed, [])
        self.assertEqual(score.false_counts, [])

    def test_two_people_together_need_two_counts(self) -> None:
        truth = [Event(10.0, "in"), Event(10.3, "in")]
        score = score_events(truth, [Event(10.1, "in")])
        self.assertEqual(len(score.matched), 1)
        self.assertEqual(len(score.missed), 1)

    def test_a_double_count_is_one_false_count(self) -> None:
        score = score_events([Event(10.0, "in")], [Event(10.0, "in"), Event(10.2, "in")])
        self.assertEqual(len(score.matched), 1)
        self.assertEqual(len(score.false_counts), 1)

    def test_outside_tolerance_is_not_a_match(self) -> None:
        score = score_events([Event(10.0, "in")], [Event(14.0, "in")], tolerance=1.5)
        self.assertEqual(score.matched, [])
        self.assertEqual(len(score.missed), 1)
        self.assertEqual(len(score.false_counts), 1)

    def test_an_empty_clip_with_no_counts_is_perfect(self) -> None:
        score = score_events([], [])
        self.assertEqual(score.recall, 1.0)
        self.assertEqual(score.precision, 1.0)


if __name__ == "__main__":
    unittest.main()
