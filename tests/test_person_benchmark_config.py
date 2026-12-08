"""Regression tests for the static-person benchmark episode iterator."""
from __future__ import annotations

import unittest

from habitat.config.default import get_config


class PersonBenchmarkConfigTests(unittest.TestCase):
    def test_episode_prefix_does_not_depend_on_planner_step_counts(self) -> None:
        config = get_config("configs/person_objectnav_hm3d.yaml")
        options = config.habitat.environment.iterator_options

        self.assertEqual(options.max_scene_repeat_steps, -1)
        self.assertTrue(options.shuffle)
        self.assertTrue(options.group_by_scene)


if __name__ == "__main__":
    unittest.main()
