"""Tests for compact resumable episode metric records."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from utils.episode_metrics import (
    append_episode_metric,
    prepare_episode_metrics,
)


class EpisodeMetricsTests(unittest.TestCase):
    def test_resume_removes_uncheckpointed_tail_and_preserves_exact_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metrics" / "episode_metrics.jsonl"
            prepare_episode_metrics(path, episodes_completed=0)
            for episode_number, che in ((1, 0.125), (2, 0.25), (3, 0.75)):
                append_episode_metric(
                    path,
                    {
                        "episode_number": episode_number,
                        "metrics": {"risk/che_per_step": che},
                    },
                )

            prepare_episode_metrics(path, episodes_completed=2)
            records = [
                json.loads(line) for line in path.read_text().splitlines()
            ]

        self.assertEqual(
            [record["episode_number"] for record in records], [1, 2]
        )
        self.assertEqual(
            records[1]["metrics"]["risk/che_per_step"], 0.25
        )

    def test_invalid_episode_number_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "must be positive"):
                append_episode_metric(
                    Path(temporary) / "episode_metrics.jsonl",
                    {"episode_number": 0},
                )


if __name__ == "__main__":
    unittest.main()
