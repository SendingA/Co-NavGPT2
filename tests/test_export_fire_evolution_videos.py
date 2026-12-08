import unittest

import numpy as np

from scripts.capture_fire_type_gallery import DEFAULT_SCENARIOS, _load_plan
from scripts.export_fire_evolution_videos import (
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    PREFERRED_VIEW_INDEX,
    _camera_intrinsics,
    _gallery_source,
    compose_video_frame,
    sampled_fire_times,
)


class ExportFireEvolutionVideosTest(unittest.TestCase):
    def test_four_templates_are_unique(self):
        self.assertEqual(len(DEFAULT_SCENARIOS), 4)
        self.assertEqual(len({item.fire_type for item in DEFAULT_SCENARIOS}), 4)
        self.assertTrue(all("paper_spread" in item.plan_id for item in DEFAULT_SCENARIOS))

    def test_sampled_times_have_exact_frame_count_and_endpoints(self):
        times = sampled_fire_times(start_s=0.0, end_s=150.0, fps=12, video_duration_s=12.0)
        self.assertEqual(len(times), 144)
        self.assertEqual(float(times[0]), 0.0)
        self.assertEqual(float(times[-1]), 150.0)
        self.assertTrue(np.all(np.diff(times) > 0.0))

    def test_prior_gallery_source_resolves_without_habitat(self):
        from pathlib import Path

        scenario, manifest, source_dir = _gallery_source(
            Path("outputs/paper/fire_type_gallery_20260819"),
            "kitchen_grease_fire",
        )
        self.assertEqual(scenario.scene_id, "XB4GS9ShBRE")
        self.assertEqual(manifest["views"][0]["view_index"], 0)
        self.assertTrue(source_dir.is_dir())
        self.assertEqual(PREFERRED_VIEW_INDEX["multi_origin"], 1)

    def test_camera_intrinsics_scale_with_width(self):
        small = _camera_intrinsics(640, 480, 79.0)
        large = _camera_intrinsics(1280, 960, 79.0)
        self.assertAlmostEqual(large.fx, 2.0 * small.fx)
        self.assertAlmostEqual(large.fy, 2.0 * small.fy)

    def test_composed_frame_is_h264_compatible_bgr(self):
        scenario = DEFAULT_SCENARIOS[0]
        plan = _load_plan(scenario, __import__("pathlib").Path("scenes"))
        rgb = np.full((480, 640, 3), [220, 80, 20], dtype=np.uint8)
        frame = compose_video_frame(
            rgb,
            scenario=scenario,
            plan=plan,
            fire_time_s=40.0,
            frame_index=3,
            frame_count=10,
        )
        self.assertEqual(frame.shape, (VIDEO_HEIGHT, VIDEO_WIDTH, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertEqual(VIDEO_WIDTH % 2, 0)
        self.assertEqual(VIDEO_HEIGHT % 2, 0)


if __name__ == "__main__":
    unittest.main()
