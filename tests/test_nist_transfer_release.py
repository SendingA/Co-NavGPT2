import json
import tempfile
import unittest
from pathlib import Path

from utils.fire_world.nist_release import MANIFEST, verify_frozen_release


class ReleaseIdentityTests(unittest.TestCase):
    def test_current_identity(self):
        r = verify_frozen_release()
        self.assertEqual(r["release_id"], "fireworld-nist-hm3d-v1")
        self.assertEqual(len(r["sha256"]), 7)

    def test_drift_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / MANIFEST).parent.mkdir(parents=True)
            (folder / "changed.json").write_text("{}")
            (folder / MANIFEST).write_text(json.dumps({"release_id":"test", "sha256":{
                "changed.json": "0"*64}}))
            with self.assertRaisesRegex(ValueError, "changed.json"):
                verify_frozen_release(folder)
