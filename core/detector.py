"""
YOLOv8 Detector Wrapper.

Wraps Ultralytics YOLOv8 to provide a clean interface for per-frame detection.
Supports confidence filtering, class filtering, and returns structured results.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from ultralytics import YOLO

from config import DEFAULT_CONFIDENCE, DEFAULT_IOU_THRESHOLD, DEFAULT_MODEL

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """Represents a single detected object in a frame."""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str

    @property
    def bbox_ltwh(self):
        """Return bounding box in (left, top, width, height) format as required by DeepSORT."""
        return [self.x1, self.y1, self.x2 - self.x1, self.y2 - self.y1]

    @property
    def bbox_xyxy(self):
        """Return bounding box as (x1, y1, x2, y2)."""
        return [self.x1, self.y1, self.x2, self.y2]


class Detector:
    """
    YOLOv8 object detector with confidence and class filtering.

    Args:
        model_path: Path to YOLOv8 .pt weights file.
        confidence: Minimum confidence score to keep a detection [0,1].
        iou_threshold: NMS IoU threshold [0,1].
        allowed_classes: List of class IDs to retain. None = all classes.
        device: Inference device ('cpu', '0', 'cuda:0', etc.). None = auto.
    """

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL,
        confidence: float = DEFAULT_CONFIDENCE,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        allowed_classes: Optional[List[int]] = None,
        device: Optional[str] = None,
    ) -> None:
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.allowed_classes = allowed_classes

        logger.info(f"Loading YOLOv8 model: {model_path}")
        self.model = YOLO(model_path)
        self.class_names: dict[int, str] = self.model.names  # {id: name}

        # Move to device if specified
        if device is not None:
            self.model.to(device)

        logger.info(
            f"Detector ready — conf={confidence:.2f}, iou={iou_threshold:.2f}, "
            f"classes={allowed_classes or 'all'}"
        )

    # ------------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run inference on a single BGR frame.

        Args:
            frame: OpenCV BGR image (H, W, 3).

        Returns:
            List of Detection objects passing all filters.
        """
        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            classes=self.allowed_classes,
            verbose=False,
            stream=False,
        )

        detections: List[Detection] = []

        if not results or results[0].boxes is None:
            return detections

        boxes = results[0].boxes
        for box in boxes:
            # boxes.xyxy  -> tensor shape (N, 4)
            xyxy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            cls_id = int(box.cls[0].cpu().numpy())
            cls_name = self.class_names.get(cls_id, str(cls_id))

            detections.append(
                Detection(
                    x1=float(xyxy[0]),
                    y1=float(xyxy[1]),
                    x2=float(xyxy[2]),
                    y2=float(xyxy[3]),
                    confidence=conf,
                    class_id=cls_id,
                    class_name=cls_name,
                )
            )

        return detections

    # ------------------------------------------------------------------
    @property
    def num_classes(self) -> int:
        return len(self.class_names)
