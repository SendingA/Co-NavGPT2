"""Regression checks for a portable, non-destructive validation snapshot."""
import tempfile
import unittest
from pathlib import Path

from scripts.package_fireworld_physical_fidelity import build, verify


class PhysicalFidelityBundleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.root = base / "project"
        self.dest = base / "snapshot"
        self.source = self.root / "raw" / "one.csv"
        self.source.parent.mkdir(parents=True)
        self.original = b"time,value\n0,12\n"
        self.source.write_bytes(self.original)
        self.mapping = {"measurements/nrc/one.csv": "raw/one.csv"}
        self.packed = self.dest / "measurements/nrc/one.csv"

    def test_artifacts_are_independent_and_verify_without_repo(self):
        build(self.root, self.dest, self.mapping)
        self.source.write_bytes(b"updated reference\n")
        self.assertFalse(self.packed.is_symlink())
        self.assertEqual(self.packed.read_bytes(), self.original)
        self.root.rename(self.root.with_name("relocated-project"))
        verify(self.dest)

    def test_tamper_detected_even_when_file_length_is_unchanged(self):
        build(self.root, self.dest, self.mapping)
        self.packed.write_bytes(self.original.replace(b"12", b"34"))
        with self.assertRaises(ValueError):
            verify(self.dest)

    def test_unlisted_file_rejected(self):
        build(self.root, self.dest, self.mapping)
        (self.packed.parent / "untracked.csv").write_text("surprise")
        with self.assertRaises(ValueError):
            verify(self.dest)

    def test_existing_destination_is_not_overwritten(self):
        self.dest.mkdir()
        existing = self.dest / "user-notes.txt"
        existing.write_text("retain")
        with self.assertRaises(FileExistsError):
            build(self.root, self.dest, self.mapping)
        self.assertEqual(existing.read_text(), "retain")
        self.assertFalse(self.packed.exists())

    def test_missing_input_is_rejected(self):
        with self.assertRaises((FileNotFoundError, ValueError)):
            build(self.root, self.dest, {"observations.csv": "raw/missing.csv"})

    def test_output_path_cannot_escape_snapshot(self):
        escape = self.dest.parent / "outside.csv"
        with self.assertRaises(ValueError):
            build(self.root, self.dest, {"../outside.csv": "raw/one.csv"})
        self.assertFalse(escape.exists())


if __name__ == "__main__":
    unittest.main()
