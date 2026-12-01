import unittest

from door_counter.db import hash_password, verify_password


class LoginTests(unittest.TestCase):
    def test_admin_password_matches_its_hash(self) -> None:
        stored = hash_password("admin")
        self.assertTrue(verify_password("admin", stored))
        self.assertFalse(verify_password("Admin", stored))
        self.assertFalse(verify_password("", stored))


if __name__ == "__main__":
    unittest.main()
