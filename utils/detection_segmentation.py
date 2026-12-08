import logging
import numpy as np
import torch
import torch.nn.functional as F
import os
import time
import cv2
import torchvision
import supervision as sv

from PIL import Image

from ultralytics import YOLO
from ultralytics import SAM


class Object_Detection_and_Segmentation():
    r""" YOLO-World + SAM, augmented with a thermal flame detection.

    If the class list passed in contains ``"fire"`` we derive a smoke-
    invariant fire detection from the voxel thermal flame mask and merge
    its boxes/masks into the YOLO-derived detections. This is more robust
    than relying on YOLO-World alone for the synthetic flames produced by
    the fire-scene simulator.
    """

    def __init__(self, args, classes, device):
        self.args = args
        self.device = device
        self.classes = list(classes)

        self.sam_predictor = SAM('mobile_sam.pt').to(self.device)

        # Initialize a YOLO-World model
        self.yolo_model_w_classes = YOLO('yolov8l-world.pt').to(self.device)
        self.yolo_model_w_classes.set_classes(self.classes)

        # Resolve fire id once. -1 means caller did not opt in.
        self.fire_class_id = (
            self.classes.index("fire") if "fire" in self.classes else -1
        )
        # Resolve person id once. Used to inject a smoke-invariant person
        # detection from the voxel thermal human mask, mirroring fire.
        self.person_class_id = (
            self.classes.index("person") if "person" in self.classes else -1
        )

    @staticmethod
    def _sam_mask_array(result):
        """Return a SAM result as an ``N x H x W`` boolean array."""
        masks = getattr(result, "masks", None)
        if masks is None:
            return None
        data = getattr(masks, "data", masks)
        if torch.is_tensor(data):
            data = data.detach().cpu().numpy()
        array = np.asarray(data)
        if array.ndim == 2:
            array = array[None, ...]
        if array.ndim != 3:
            return None
        return array.astype(bool, copy=False)

    @staticmethod
    def _bbox_masks(xyxy, target_hw):
        """Build conservative fallback masks for detection boxes."""
        height, width = target_hw
        masks = np.zeros((len(xyxy), height, width), dtype=bool)
        for index, box in enumerate(np.asarray(xyxy)):
            x1, y1, x2, y2 = box
            x1 = int(np.clip(np.floor(x1), 0, width))
            y1 = int(np.clip(np.floor(y1), 0, height))
            x2 = int(np.clip(np.ceil(x2), 0, width))
            y2 = int(np.clip(np.ceil(y2), 0, height))
            if x2 > x1 and y2 > y1:
                masks[index, y1:y2, x1:x2] = True
        return masks

    def _segment_yolo_boxes(self, image, xyxy_tensor):
        """Segment YOLO boxes while preserving prompt/mask cardinality."""
        expected = int(xyxy_tensor.shape[0])
        with torch.no_grad():
            sam_out = self.sam_predictor.predict(
                image, bboxes=xyxy_tensor, verbose=False
            )
        batch_masks = self._sam_mask_array(sam_out[0] if sam_out else None)
        if batch_masks is not None and batch_masks.shape[0] == expected:
            return batch_masks, np.arange(expected, dtype=np.int64)

        observed = 0 if batch_masks is None else int(batch_masks.shape[0])
        logging.warning(
            "SAM returned %d masks for %d YOLO boxes; retrying per box",
            observed,
            expected,
        )
        recovered_masks = []
        kept_indices = []
        target_h, target_w = image.shape[:2]
        for index in range(expected):
            try:
                with torch.no_grad():
                    one_out = self.sam_predictor.predict(
                        image,
                        bboxes=xyxy_tensor[index:index + 1],
                        verbose=False,
                    )
                one_masks = self._sam_mask_array(
                    one_out[0] if one_out else None
                )
            except Exception:
                logging.exception(
                    "SAM per-box retry failed for YOLO box %d", index
                )
                continue
            if one_masks is None or one_masks.shape[0] == 0:
                logging.warning(
                    "SAM produced no mask for YOLO box %d; dropping box",
                    index,
                )
                continue
            mask = one_masks[0]
            if mask.shape != (target_h, target_w):
                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (target_w, target_h),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
            recovered_masks.append(mask)
            kept_indices.append(index)

        if not recovered_masks:
            return (
                np.zeros((0, target_h, target_w), dtype=bool),
                np.zeros((0,), dtype=np.int64),
            )
        return (
            np.stack(recovered_masks, axis=0),
            np.asarray(kept_indices, dtype=np.int64),
        )

    # ------------------------------------------------------------------
    def detect(self, image, thermal_flame_mask=None, thermal_human_mask=None):
        """Run YOLO-World on ``image`` and merge thermal detections.

        Args:
            image: HxWx3 uint8 BGR (matches the rest of the pipeline).
            thermal_flame_mask: optional float32 in [0, 1], shape (H, W).
                If provided and the ``fire`` class is registered, fire
                detections are derived from this (smoke-invariant) voxel
                thermal mask.
            thermal_human_mask: optional float32 in [0, 1], shape (H, W).
                If provided and the ``person`` class is registered, person
                detections are derived from this (smoke-invariant) voxel
                thermal human mask, so a human stays findable through
                smoke that would blind the RGB YOLO detector.
        """
        # ----------------------- 1) YOLO-World ------------------------
        yolo_s_time = time.time()
        with torch.no_grad():
            yolo_results_w_classes = self.yolo_model_w_classes.predict(
                image, conf=0.1, verbose=False
            )
        yolo_e_time = time.time()

        confidences = yolo_results_w_classes[0].boxes.conf.cpu().numpy()
        detection_class_ids = (
            yolo_results_w_classes[0].boxes.cls.cpu().numpy().astype(int)
        )
        xyxy_tensor = yolo_results_w_classes[0].boxes.xyxy
        xyxy_np = xyxy_tensor.cpu().numpy()

        # ----------------------- 2) SAM masks for YOLO boxes ----------
        masks_np = None
        if len(confidences) > 0:
            masks_np, kept_indices = self._segment_yolo_boxes(
                image, xyxy_tensor
            )
            if len(kept_indices) != len(confidences):
                xyxy_np = xyxy_np[kept_indices]
                confidences = confidences[kept_indices]
                detection_class_ids = detection_class_ids[kept_indices]

        # ----------------------- 3) Fire detection --------------------
        # Fire detections are derived from the voxel thermal flame mask,
        # which is unaffected by smoke.
        if self.fire_class_id >= 0 and thermal_flame_mask is not None:
            from utils.smoke_perception import thermal_mask_to_detections

            target_hw = (
                masks_np.shape[1:] if masks_np is not None else image.shape[:2]
            )
            fire_xyxy, fire_masks, fire_scores = thermal_mask_to_detections(
                np.asarray(thermal_flame_mask, dtype=np.float32),
                target_hw=target_hw,
            )

            if len(fire_xyxy) > 0:
                # Align mask spatial dims with YOLO/SAM masks if any.
                if masks_np is not None and masks_np.shape[1:] != fire_masks.shape[1:]:
                    target_h, target_w = masks_np.shape[1:]
                    resized = np.zeros(
                        (fire_masks.shape[0], target_h, target_w), dtype=bool
                    )
                    for i, m in enumerate(fire_masks):
                        resized[i] = cv2.resize(
                            m.astype(np.uint8),
                            (target_w, target_h),
                            interpolation=cv2.INTER_NEAREST,
                        ).astype(bool)
                    fire_masks = resized

                fire_class_ids = np.full(
                    (len(fire_xyxy),), self.fire_class_id, dtype=int
                )

                if len(confidences) > 0:
                    xyxy_np = np.concatenate([xyxy_np, fire_xyxy], axis=0)
                    confidences = np.concatenate([confidences, fire_scores])
                    detection_class_ids = np.concatenate(
                        [detection_class_ids, fire_class_ids]
                    )
                    masks_np = np.concatenate([masks_np, fire_masks], axis=0)
                else:
                    xyxy_np = fire_xyxy
                    confidences = fire_scores
                    detection_class_ids = fire_class_ids
                    masks_np = fire_masks

        # ----------------------- 3b) Person detection -----------------
        # Person detections from the voxel thermal human mask (also
        # smoke-invariant), so a human is findable in dense smoke where
        # RGB YOLO would miss them. Mirrors the fire path above.
        if self.person_class_id >= 0 and thermal_human_mask is not None:
            from utils.smoke_perception import thermal_mask_to_detections

            target_hw = (
                masks_np.shape[1:] if masks_np is not None else image.shape[:2]
            )
            person_xyxy, person_masks, person_scores = thermal_mask_to_detections(
                np.asarray(thermal_human_mask, dtype=np.float32),
                target_hw=target_hw,
            )

            if len(person_xyxy) > 0:
                if masks_np is not None and masks_np.shape[1:] != person_masks.shape[1:]:
                    target_h, target_w = masks_np.shape[1:]
                    resized = np.zeros(
                        (person_masks.shape[0], target_h, target_w), dtype=bool
                    )
                    for i, m in enumerate(person_masks):
                        resized[i] = cv2.resize(
                            m.astype(np.uint8),
                            (target_w, target_h),
                            interpolation=cv2.INTER_NEAREST,
                        ).astype(bool)
                    person_masks = resized

                person_class_ids = np.full(
                    (len(person_xyxy),), self.person_class_id, dtype=int
                )

                if len(confidences) > 0:
                    xyxy_np = np.concatenate([xyxy_np, person_xyxy], axis=0)
                    confidences = np.concatenate([confidences, person_scores])
                    detection_class_ids = np.concatenate(
                        [detection_class_ids, person_class_ids]
                    )
                    masks_np = np.concatenate([masks_np, person_masks], axis=0)
                else:
                    xyxy_np = person_xyxy
                    confidences = person_scores
                    detection_class_ids = person_class_ids
                    masks_np = person_masks

        # ----------------------- 4) Pack detections -------------------
        detection_count = len(xyxy_np)
        mask_count = 0 if masks_np is None else len(masks_np)
        if detection_count > 0 and mask_count != detection_count:
            logging.error(
                "detection/mask cardinality mismatch after merging: "
                "%d detections, %d masks; using bbox-mask fallback",
                detection_count,
                mask_count,
            )
            fallback_masks = self._bbox_masks(xyxy_np, image.shape[:2])
            if masks_np is not None and np.asarray(masks_np).ndim == 3:
                reusable = min(mask_count, detection_count)
                for index in range(reusable):
                    mask = masks_np[index]
                    if mask.shape != image.shape[:2]:
                        mask = cv2.resize(
                            mask.astype(np.uint8),
                            (image.shape[1], image.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        ).astype(bool)
                    fallback_masks[index] = mask
            masks_np = fallback_masks
        detections = sv.Detections(
            xyxy=xyxy_np if len(xyxy_np) > 0 else np.zeros((0, 4), np.float32),
            confidence=(
                confidences if len(confidences) > 0 else np.zeros((0,), np.float32)
            ),
            class_id=(
                detection_class_ids
                if len(detection_class_ids) > 0
                else np.zeros((0,), int)
            ),
            mask=masks_np,
        )
        return detections
