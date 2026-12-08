import json
import tempfile
import unittest
from pathlib import Path

from scripts import run_hm3d_fds_solver as fds
from scripts import check_hm3d_fds_resolution as resolution


AMBIENT = Path(__file__).parent / "fixtures/fds_backend/ambient.fds"


class TestFdsRunner(unittest.TestCase):
    def test_self_contained_chid(self):
        self.assertEqual(fds.read_chid(AMBIENT), "ambient")
        with tempfile.TemporaryDirectory() as tmp:
            deck = Path(tmp) / "bad.fds"
            for text in ("&HEAD CHID='../escape' /", "&HEAD CHID='a b' /", "! &HEAD CHID='fake' /"):
                deck.write_text(text)
                with self.assertRaises(ValueError):
                    fds.read_chid(deck)

    def test_refinement_edits_only_single_mesh_indices(self):
        source = AMBIENT.read_text()
        fine = resolution.refine_deck(source, [8, 7, 6])
        self.assertEqual(fine, source.replace("IJK=8,7,6", "IJK=16,14,12"))
        with self.assertRaisesRegex(ValueError, "single mesh"):
            resolution.refine_deck(source, [8, 8, 6])
        with self.assertRaisesRegex(ValueError, "single mesh"):
            resolution.refine_deck(source + source, [8, 7, 6])

    def test_bad_cache_and_bad_budget_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = fds.executable(root)
            exe.parent.mkdir(parents=True)
            exe.write_bytes(b"not the released binary")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                fds.install(root)
            out = root / "out"
            for threads, timeout in [(0, 1.0), (1, float("nan")), (1, -3.)]:
                with self.assertRaises(ValueError):
                    fds.run(AMBIENT, out, threads, timeout, root)
            self.assertFalse(out.exists())

    @unittest.skipUnless(fds.executable(fds.DEFAULT_ROOT).is_file(), "pinned official FDS not installed")
    def test_real_fds_success_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "fresh"
            record = fds.run(AMBIENT, out, timeout=45.0)
            self.assertEqual(record, json.loads((out / "run_manifest.json").read_text()))
            self.assertEqual(record["status"], "completed")
            self.assertEqual(record["deck_sha256"], fds.sha256(AMBIENT))
            self.assertEqual(record["release_sha256"], fds.RELEASE_SHA256)
            self.assertEqual(len(list(out.glob("*.sf"))), 3)
            self.assertIn("center_temp", (out / "ambient_devc.csv").read_text())
            with self.assertRaises(FileExistsError):
                fds.run(AMBIENT, out)

    @unittest.skipUnless(fds.executable(fds.DEFAULT_ROOT).is_file(), "pinned official FDS not installed")
    def test_invalid_fds_deck_is_not_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            deck = Path(tmp) / "invalid.fds"
            # Official FDS can issue a Fortran STOP with a zero process exit.
            deck.write_text("&HEAD CHID='invalid' /\n&TIME T_END=1.0 /\n&TAIL /\n")
            out = Path(tmp) / "result"
            with self.assertRaises(RuntimeError):
                fds.run(deck, out, timeout=45.)
            self.assertEqual(json.loads((out / "run_manifest.json").read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
