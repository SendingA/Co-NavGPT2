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

class Object_Detection_and_Segmentation:
    """YOLO-World object detection with MobileSAM segmentation on RGB images."""

    def __init__(self, args, classes, device):
        self.args = args
        self.device = device
        self.classes = list(classes)
        self.sam_predictor = SAM('mobile_sam.pt').to(self.device)
        self.yolo_model_w_classes = YOLO('yolov8l-world.pt').to(self.device)
        self.yolo_model_w_classes.set_classes(self.classes)

    def detect(self, image):
        """Detect and segment semantic objects in an RGB image."""
        yolo_s_time = time.time()
        with torch.no_grad():
            yolo_results_w_classes = self.yolo_model_w_classes.predict(image, conf=0.1, verbose=False)
        yolo_e_time = time.time()
        confidences = yolo_results_w_classes[0].boxes.conf.cpu().numpy()
        detection_class_ids = yolo_results_w_classes[0].boxes.cls.cpu().numpy().astype(int)
        xyxy_tensor = yolo_results_w_classes[0].boxes.xyxy
        xyxy_np = xyxy_tensor.cpu().numpy()
        masks_np = None
        if len(confidences) > 0:
            with torch.no_grad():
                sam_out = self.sam_predictor.predict(image, bboxes=xyxy_tensor, verbose=False)
            masks_tensor = sam_out[0].masks.data
            masks_np = masks_tensor.cpu().numpy().astype(bool)
        detections = sv.Detections(xyxy=xyxy_np if len(xyxy_np) > 0 else np.zeros((0, 4), np.float32), confidence=confidences if len(confidences) > 0 else np.zeros((0,), np.float32), class_id=detection_class_ids if len(detection_class_ids) > 0 else np.zeros((0,), int), mask=masks_np)
        return detections
