# SPDX-License-Identifier: AGPL-3.0-or-later
"""cameras: the console's camera list and the names the user gives."""
import os
import sys
import tempfile
import unittest

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for _p in ("", "stage3_wss", "stage7_webui"):
    sys.path.insert(0, os.path.join(_ROOT, _p))

import activity  # noqa: E402
import cameras  # noqa: E402


class CamerasTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = tmp.name

    def test_seen_chosen_and_named(self):
        for camera in ("cam-a", "cam-b", "cam-a", "../x", ""):
            activity.record(self.d, "recognizeKeyFrames", camera=camera)
        cameras.rename(self.d, "cam-a", "  Front   door ")
        rows = cameras.listing(self.d, {"DIYKEY_PACKAGE_CAMERAS": "cam-c, cam-a"})
        self.assertEqual([(r["id"], r["name"], bool(r["last_seen"])) for r in rows],
                         [("cam-a", "Front door", True), ("cam-b", "", True),
                          ("cam-c", "", False)])
        cameras.rename(self.d, "cam-a", "")
        self.assertEqual(cameras.names(self.d), {})

    def test_refusals(self):
        for camera, name in (("../x", "a"), (None, "a"), ("cam", "x" * 61), ("cam", "a\x00"),
                             ("cam", None)):
            with self.assertRaises(ValueError):
                cameras.rename(self.d, camera, name)
        self.assertEqual(os.listdir(self.d), [])


if __name__ == "__main__":
    unittest.main()
