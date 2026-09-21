"""Regression checks for the standalone normal-environment branch."""
import importlib.abc
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]


class SemanticNavigationTests(unittest.TestCase):
    def test_entrypoints_import_without_hazard_packages(self):
        # A fresh interpreter catches indirect and eagerly loaded dependencies.
        code = """
import importlib.abc
import sys
class RejectHazards(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('utils.fire_', 'utils.risk', 'utils.smoke_perception')):
            raise AssertionError('unexpected hazard import: ' + fullname)
sys.meta_path.insert(0, RejectHazards())
import main
import main_vec
from utils.global_planners import create_global_planner
for name in ('co_ut', 'nearest', 'fill', 'random'):
    assert create_global_planner(name).name == name
assert not any(name.startswith(('utils.fire_', 'utils.risk')) for name in sys.modules)
"""
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT,
            capture_output=True, text=True, timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_default_config_is_normal_rgbd_and_step_limit_is_explicit(self):
        from arguments import get_args, load_config

        with patch.object(sys, "argv", ["main.py", "--max_episode_steps", "10"]):
            args = get_args()
        self.assertEqual(args.nav_mode, "co_ut")
        self.assertEqual(args.local_planner, "fmm")
        self.assertFalse(any(
            key.startswith(("fire_", "risk_", "smoke_", "thermal_"))
            for key in vars(args)
        ))
        config = load_config(args)
        self.assertEqual(config.habitat.environment.max_episode_steps, 10)
        self.assertEqual(config.firenav.num_humans, 0)
        self.assertFalse(config.firenav.robot_models_enabled)
        self.assertEqual(len(config.habitat.simulator.agents_order), 2)
        for agent in config.habitat.simulator.agents.values():
            self.assertEqual(set(agent.sim_sensors), {"rgb_sensor", "depth_sensor"})
        args.max_episode_steps = 0
        with self.assertRaisesRegex(ValueError, "must be positive"):
            load_config(args)

    def test_rgb_detector_preserves_yolo_boxes_and_sam_masks(self):
        from utils.detection_segmentation import Object_Detection_and_Segmentation

        detector = Object_Detection_and_Segmentation.__new__(
            Object_Detection_and_Segmentation
        )
        boxes = SimpleNamespace(
            conf=torch.tensor([0.8]), cls=torch.tensor([0]),
            xyxy=torch.tensor([[1.0, 1.0, 4.0, 4.0]]),
        )
        mask = torch.zeros((1, 6, 6))
        mask[:, 1:4, 1:4] = 1
        detector.yolo_model_w_classes = SimpleNamespace(
            predict=lambda *args, **kwargs: [SimpleNamespace(boxes=boxes)]
        )
        detector.sam_predictor = SimpleNamespace(
            predict=lambda *args, **kwargs: [
                SimpleNamespace(masks=SimpleNamespace(data=mask))
            ]
        )
        result = detector.detect(np.zeros((6, 6, 3), dtype=np.uint8))
        np.testing.assert_array_equal(result.xyxy, boxes.xyxy.numpy())
        np.testing.assert_array_equal(result.class_id, [0])
        np.testing.assert_array_equal(result.mask, mask.numpy().astype(bool))


if __name__ == "__main__":
    unittest.main()
