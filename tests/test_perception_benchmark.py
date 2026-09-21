import unittest
import numpy as np
from src.perception.benchmark import confusion, instance_counts, semantic_labels, summarize_confusion


class PerceptionMetricTests(unittest.TestCase):
    def test_void_and_wrong_class(self):
        gt = np.array([[1, 1, 255], [0, 2, 2]], np.uint8)
        pred = np.array([[1, 2, 7], [1, 2, 2]], np.uint8)
        matrix = confusion(gt, pred)
        self.assertEqual(matrix.sum(), 5)
        result = summarize_confusion(matrix)
        self.assertAlmostEqual(result['class_iou'][0], 1/3)
        self.assertAlmostEqual(result['class_iou'][1], 2/3)
        self.assertAlmostEqual(result['miou'], .5)

    def test_overlap_uses_confidence_not_mask_order(self):
        masks = np.ones((2, 2, 2), bool)
        result = semantic_labels(masks, np.array([0, 1]), np.array([.2, .8]), (2, 2))
        np.testing.assert_array_equal(result, np.full((2, 2), 2))
        empty = semantic_labels(np.zeros((0, 2, 2), bool), [], [], (2, 2))
        self.assertFalse(empty.any())

    def test_duplicate_predictions_match_only_once(self):
        gt = np.ones((3, 3), np.uint8)
        instances = np.full((3, 3), 15)
        counts = instance_counts(gt, instances, np.ones((2, 3, 3), bool),
                                 np.array([0, 0]), np.array([.9, .8]), min_pixels=1)
        np.testing.assert_array_equal(counts[0], [1, 1, 0])
        counts = instance_counts(gt, instances, np.zeros((0, 3, 3), bool), [], [], min_pixels=1)
        np.testing.assert_array_equal(counts[0], [0, 0, 1])


if __name__ == '__main__':
    unittest.main()
