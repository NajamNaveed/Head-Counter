import unittest

from door_counter.sources import preview_source, public_address


class PreviewSourceTests(unittest.TestCase):
    def test_dahua_address_stays_exactly_as_typed(self) -> None:
        url = "rtsp://user:secret@192.168.2.249:554/cam/realmonitor?channel=1&subtype=0"
        preview = preview_source(url)
        self.assertEqual(preview, url)
        self.assertIn("subtype=0", preview)
        self.assertIn("channel=1", preview)

    def test_truncated_dahua_path_is_completed(self) -> None:
        fixed = preview_source("rtsp://user:secret@192.168.2.253:554/cam/realmon")
        self.assertIn("/cam/realmonitor", fixed)
        self.assertIn("channel=1", fixed)
        self.assertIn("subtype=0", fixed)

    def test_each_channel_stays_its_own_camera(self) -> None:
        first = preview_source("rtsp://user:secret@192.168.2.249:554/cam/realmonitor?channel=1&subtype=0")
        second = preview_source("rtsp://user:secret@192.168.2.10:554/cam/realmonitor?channel=3&subtype=0")
        self.assertIn("channel=1", first)
        self.assertIn("192.168.2.249", first)
        self.assertIn("channel=3", second)
        self.assertIn("192.168.2.10", second)

    def test_public_address_hides_the_password_and_keeps_the_camera(self) -> None:
        shown = public_address(
            "rtsp://admin:s3cret-pass@192.168.2.249:554/cam/realmonitor?channel=2&subtype=0"
        )
        self.assertNotIn("s3cret-pass", shown)
        self.assertNotIn("admin", shown)
        self.assertIn("channel=2", shown)
        self.assertIn("192.168.2.249:554", shown)
        self.assertEqual(public_address(0), "Camera 1")

    def test_other_addresses_stay_unchanged(self) -> None:
        url = "rtsp://192.168.1.20:554/stream"
        self.assertEqual(preview_source(url), url)
        self.assertEqual(preview_source(0), 0)


if __name__ == "__main__":
    unittest.main()
