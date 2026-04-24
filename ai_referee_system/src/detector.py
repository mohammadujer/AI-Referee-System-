"""
src/detector.py
---------------
Object Detection using YOLOv8.

This module wraps the Ultralytics YOLOv8 model and provides a clean
interface for running detection on single frames or video streams.

Key concepts for beginners:
- YOLOv8 takes an image (numpy array) and returns bounding boxes
- Each detection has: [x1, y1, x2, y2, confidence, class_id]
- We filter by confidence threshold to remove weak detections
"""

import cv2
import numpy as np
from ultralytics import YOLO
from dataclasses import dataclass, field
from typing import List, Optional
import yaml


@dataclass
class Detection:
    """
    Represents a single detected object in a frame.
    
    Attributes:
        bbox: [x1, y1, x2, y2] bounding box in pixel coordinates
        confidence: Detection score (0.0 to 1.0)
        class_id: Integer class ID (0=ball, 1=player, etc.)
        class_name: Human-readable class name
        track_id: Assigned by tracker (None before tracking)
    """
    bbox: List[float]        # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: str
    track_id: Optional[int] = None

    @property
    def center(self):
        """Returns the (x, y) center of the bounding box."""
        x1, y1, x2, y2 = self.bbox
        return (int((x1 + x2) / 2), int((y1 + y2) / 2))

    @property
    def bottom_center(self):
        """Returns the bottom-center point (useful for player foot position)."""
        x1, y1, x2, y2 = self.bbox
        return (int((x1 + x2) / 2), int(y2))

    @property
    def area(self):
        """Returns bounding box area in pixels²."""
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)


class FootballDetector:
    """
    Wraps YOLOv8 to detect football players, the ball, and referees.

    Usage:
        detector = FootballDetector("models/best.pt")
        detections = detector.detect(frame)
        for det in detections:
            print(det.class_name, det.confidence, det.center)
    """

    CLASS_NAMES = {0: "ball", 1: "player", 2: "referee", 3: "goalkeeper"}

    def __init__(self, weights_path: str, conf_threshold: float = 0.45,
                 iou_threshold: float = 0.45, device: str = "auto"):
        """
        Args:
            weights_path: Path to .pt weights file (e.g., "models/best.pt")
                          Use "yolov8n.pt" for the pretrained COCO model (no training needed)
            conf_threshold: Minimum confidence to keep a detection (0-1)
            iou_threshold: IOU threshold for Non-Max Suppression (0-1)
            device: "auto", "cpu", "cuda", or "mps" (Apple Silicon)
        """
        print(f"[Detector] Loading model from: {weights_path}")
        self.model = YOLO(weights_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        # Auto-select device: CUDA GPU > Apple MPS > CPU
        if device == "auto":
            import torch
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        print(f"[Detector] Using device: {self.device}")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run YOLOv8 detection on a single BGR frame (from OpenCV).

        Args:
            frame: numpy array with shape (H, W, 3), BGR color order

        Returns:
            List of Detection objects, sorted by confidence (highest first)
        """
        # YOLOv8 inference - verbose=False silences per-frame console output
        results = self.model(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )

        detections = []
        result = results[0]  # Single image, so index [0]

        if result.boxes is None or len(result.boxes) == 0:
            return detections

        # Convert YOLOv8 result tensors to our Detection objects
        for box in result.boxes:
            # .xyxy gives [x1, y1, x2, y2] in pixel coords
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            cls_name = self.CLASS_NAMES.get(cls_id, f"class_{cls_id}")

            detections.append(Detection(
                bbox=[x1, y1, x2, y2],
                confidence=conf,
                class_id=cls_id,
                class_name=cls_name
            ))

        # Sort: highest confidence first
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Detection]]:
        """
        Run detection on multiple frames at once (faster than one-by-one).
        
        Args:
            frames: List of BGR numpy arrays

        Returns:
            List of detection lists, one per frame
        """
        results = self.model(
            frames,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )

        all_detections = []
        for result in results:
            frame_detections = []
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    cls_name = self.CLASS_NAMES.get(cls_id, f"class_{cls_id}")
                    frame_detections.append(Detection(
                        bbox=[x1, y1, x2, y2],
                        confidence=conf,
                        class_id=cls_id,
                        class_name=cls_name
                    ))
            all_detections.append(sorted(frame_detections,
                                         key=lambda d: d.confidence, reverse=True))
        return all_detections

    def get_ball(self, detections: List[Detection],
                 min_conf: float = 0.40) -> Optional[Detection]:
        """
        Extract the highest-confidence ball detection from a list.

        Returns None if no ball found above min_conf.
        """
        balls = [d for d in detections
                 if d.class_id == 0 and d.confidence >= min_conf]
        return balls[0] if balls else None

    def get_players(self, detections: List[Detection]) -> List[Detection]:
        """Returns all player detections (class_id 1 and 3)."""
        return [d for d in detections if d.class_id in (1, 3)]

    def get_referees(self, detections: List[Detection]) -> List[Detection]:
        """Returns all referee detections."""
        return [d for d in detections if d.class_id == 2]
