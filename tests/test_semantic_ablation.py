"""Check privacy fallback, geometry preservation and paired presentation."""
from types import SimpleNamespace
import unittest

import numpy as np

from utils.semantic_ablation import (
    PALETTE, detection_labels, point_labels, render_candidate, snapped_palette_map,
)


class SemanticAblationTests(unittest.TestCase):
    def test_overlap_uses_confidence_and_unknown_never_uses_rgb(self):
        masks = np.zeros((2, 8, 8), bool)
        masks[0, 1:5, 1:5] = True
        masks[1, 3:7, 3:7] = True
        detection = SimpleNamespace(mask=masks, class_id=np.array([0, 1]), confidence=np.array([0.9, 0.6]))
        labels = detection_labels(detection, (8, 8))
        self.assertEqual(labels[3, 3], 1)
        self.assertEqual(labels[6, 6], 2)
        self.assertEqual(labels[0, 0], 0)
        blank = detection_labels(SimpleNamespace(mask=None), (8, 8))
        np.testing.assert_array_equal(PALETTE[blank], np.broadcast_to(PALETTE[0], (8, 8, 3)))

    def test_projection_keeps_point_geometry_and_random_state(self):
        points = np.array([[0., 0., 2.], [2., 0., 2.], [0., 0., -1.]])
        original = points.copy()
        labels = np.zeros((5, 5), np.uint8)
        labels[2, 2] = 1
        labels[2, 4] = 2
        k = SimpleNamespace(fx=2., fy=2., cx=2., cy=2.)
        before = np.random.get_state()
        ids = point_labels(points, np.eye(4), k, labels)
        after = np.random.get_state()
        np.testing.assert_array_equal(ids, [1, 2, 0])
        np.testing.assert_array_equal(points, original)
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_rounding_cannot_introduce_texture_or_fill_unobserved_space(self):
        colors = np.tile(PALETTE[2].astype(float) - 0.5, (3, 4, 1))
        observed = np.ones((3, 4), bool)
        observed[0, 0] = False
        result = snapped_palette_map(colors, observed)
        np.testing.assert_array_equal(result[0, 0], [0, 0, 0])
        np.testing.assert_array_equal(result[1, 1], PALETTE[2])

    def test_same_inputs_produce_identical_annotations_and_legend(self):
        shape = (30, 40)
        base = np.full((*shape, 3), 100, np.uint8)
        semantic = np.broadcast_to(PALETTE[0], (*shape, 3)).copy()
        semantic[5:20, 5:20] = PALETTE[1]
        obstacle = np.zeros(shape)
        obstacle[7:12, 8:14] = 1
        edges = np.zeros(shape)
        edges[15, 20:25] = 1
        args = (obstacle, edges, [[15, 22]], [[12, 18], [14, 18]], [0., 0.], 0, (0, 30, 0, 40), "chair")
        a = np.asarray(render_candidate(base, *args, semantic_categories=semantic))
        b = np.asarray(render_candidate(semantic, *args, semantic_categories=semantic))
        self.assertEqual(a.shape, (540, 720, 3))
        np.testing.assert_array_equal(a[:40], b[:40])
        np.testing.assert_array_equal(a[:, 490:], b[:, 490:])
        np.testing.assert_array_equal(base, np.full((*shape, 3), 100, np.uint8))


if __name__ == "__main__":
    unittest.main()
