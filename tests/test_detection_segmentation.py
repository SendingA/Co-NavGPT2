"""Regression tests for YOLO/SAM detection cardinality handling."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from utils.detection_segmentation import Object_Detection_and_Segmentation


def _sam_result(mask_count, height=24, width=32):
    data = torch.zeros((mask_count, height, width), dtype=torch.float32)
    for index in range(mask_count):
        data[index, 2 + index:8 + index, 3 + index:11 + index] = 1
    return [SimpleNamespace(masks=SimpleNamespace(data=data))]


class _FakeYolo:
    def __init__(self, boxes):
        self.boxes = torch.as_tensor(boxes, dtype=torch.float32)

    def predict(self, image, conf, verbose):
        count = self.boxes.shape[0]
        result_boxes = SimpleNamespace(
            conf=torch.linspace(0.7, 0.9, count),
            cls=torch.arange(count, dtype=torch.float32),
            xyxy=self.boxes,
        )
        return [SimpleNamespace(boxes=result_boxes)]


class _FakeSam:
    def __init__(self, batch_count, single_counts):
        self.batch_count = batch_count
        self.single_counts = iter(single_counts)
        self.calls = 0

    def predict(self, image, bboxes, verbose):
        self.calls += 1
        if self.calls == 1:
            return _sam_result(self.batch_count, *image.shape[:2])
        return _sam_result(next(self.single_counts), *image.shape[:2])


def _detector(boxes, sam, classes=None):
    detector = Object_Detection_and_Segmentation.__new__(
        Object_Detection_and_Segmentation
    )
    detector.args = None
    detector.device = "cpu"
    detector.classes = classes or ["chair", "table", "sofa"]
    detector.fire_class_id = (
        detector.classes.index("fire")
        if "fire" in detector.classes
        else -1
    )
    detector.person_class_id = (
        detector.classes.index("person")
        if "person" in detector.classes
        else -1
    )
    detector.yolo_model_w_classes = _FakeYolo(boxes)
    detector.sam_predictor = sam
    return detector


class DetectionSegmentationCardinalityTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((24, 32, 3), dtype=np.uint8)
        self.boxes = [
            [2, 2, 10, 10],
            [11, 3, 20, 12],
            [20, 8, 30, 20],
        ]

    def test_missing_batch_mask_is_recovered_per_box_before_thermal_merge(self):
        detector = _detector(
            self.boxes,
            _FakeSam(batch_count=2, single_counts=[1, 1, 1]),
            classes=["chair", "table", "sofa", "person"],
        )
        human_mask = np.zeros(self.image.shape[:2], dtype=np.float32)
        human_mask[10:20, 2:12] = 1.0

        detections = detector.detect(
            self.image,
            thermal_human_mask=human_mask,
        )

        self.assertEqual(len(detections), 4)
        self.assertEqual(detections.mask.shape, (4, 24, 32))
        self.assertEqual(detector.sam_predictor.calls, 4)

    def test_unrecoverable_single_box_is_dropped_with_its_fields(self):
        detector = _detector(
            self.boxes[:2],
            _FakeSam(batch_count=1, single_counts=[1, 0]),
        )

        detections = detector.detect(self.image)

        self.assertEqual(len(detections), 1)
        self.assertEqual(detections.mask.shape, (1, 24, 32))
        np.testing.assert_allclose(detections.xyxy[0], self.boxes[0])

    def test_extra_batch_masks_are_repaired_per_box(self):
        detector = _detector(
            self.boxes,
            _FakeSam(batch_count=4, single_counts=[1, 1, 1]),
        )

        detections = detector.detect(self.image)

        self.assertEqual(len(detections), 3)
        self.assertEqual(detections.mask.shape, (3, 24, 32))

    def test_final_guard_creates_bbox_mask_for_missing_tail(self):
        detector = _detector(
            self.boxes,
            _FakeSam(batch_count=3, single_counts=[]),
        )
        detector._segment_yolo_boxes = lambda image, boxes: (
            np.zeros((2, 24, 32), dtype=bool),
            np.arange(3, dtype=np.int64),
        )

        detections = detector.detect(self.image)

        self.assertEqual(len(detections), 3)
        self.assertEqual(detections.mask.shape, (3, 24, 32))
        self.assertTrue(detections.mask[2, 8:20, 20:30].all())


if __name__ == "__main__":
    unittest.main()
