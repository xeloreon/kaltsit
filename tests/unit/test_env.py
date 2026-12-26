"""The environment system programs get from inside the frozen binary."""

from __future__ import annotations

import unittest

from kaltsit.utils.env import clean_env


class TestCleanEnv(unittest.TestCase):
    def test_bundle_paths_are_dropped(self):
        env = clean_env({"LD_LIBRARY_PATH": "/tmp/_MEIabc123:/opt/lib", "PATH": "/usr/bin"})
        self.assertEqual(env["LD_LIBRARY_PATH"], "/opt/lib")
        self.assertEqual(env["PATH"], "/usr/bin")

    def test_only_the_bundle_leaves_no_variable(self):
        self.assertNotIn("LD_LIBRARY_PATH", clean_env({"LD_LIBRARY_PATH": "/tmp/_MEIabc"}))

    def test_the_saved_original_is_restored(self):
        env = clean_env(
            {
                "LD_LIBRARY_PATH": "/tmp/_MEIabc",
                "LD_LIBRARY_PATH_ORIG": "/usr/local/lib",
            }
        )
        self.assertEqual(env["LD_LIBRARY_PATH"], "/usr/local/lib")
        self.assertNotIn("LD_LIBRARY_PATH_ORIG", env)

    def test_an_unfrozen_environment_is_unchanged(self):
        env = {"LD_LIBRARY_PATH": "/usr/local/lib", "PATH": "/usr/bin"}
        self.assertEqual(clean_env(env), env)


if __name__ == "__main__":
    unittest.main()
