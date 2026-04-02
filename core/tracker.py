"""
DeepSORT Tracker Wrapper.

Ingests detections from YOLOv8 and produces tracks with persistent IDs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort

from config import (
    TRACKER_MAX_AGE,
    TRACKER_MAX_COSINE_DISTANCE,
    TRACKER_N_INIT,
    TRACKER_NN_BUDGET,
)
from core.detector import Detection

logger = logging.getLogger(__name__)


@dataclass
class Track:
    """Represents a confirmed tracked object."""
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    class_name: str
    confidence: float

    @property
    def bbox_xyxy(self):
        return [int(self.x1), int(self.y1), int(self.x2), int(self.y2)]


class Tracker:
    """
    Wraps the deep_sort_realtime DeepSort tracker.

    Args:
        max_age: Frames a track is kept without a matching detection.
        n_init: Frames before a track is confirmed (visible to caller).
        max_cosine_distance: Appearance descriptor distance budget.
        nn_budget: Max stored descriptors per track.
    """

    def __init__(
        self,
        max_age: int = TRACKER_MAX_AGE,
        n_init: int = TRACKER_N_INIT,
        max_cosine_distance: float = TRACKER_MAX_COSINE_DISTANCE,
        nn_budget: Optional[int] = TRACKER_NN_BUDGET,
    ) -> None:
        self._tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            max_cosine_distance=max_cosine_distance,
            nn_budget=nn_budget,
            embedder="mobilenet",          # lightweight CNN appearance embedder
            half=True,                     # FP16 for speed
            bgr=True,                      # OpenCV BGR frames
        )
        logger.info(
            f"DeepSORT tracker initialised — max_age={max_age}, n_init={n_init}"
        )

    # ------------------------------------------------------------------
    def update(self, detections: List[Detection], frame: np.ndarray) -> List[Track]:
        """
        Feed new detections to the tracker and return confirmed tracks.

        Args:
            detections: Detections from the current frame.
            frame: The current BGR frame (used for appearance extraction).

        Returns:
            List of confirmed Track objects with persistent IDs.
        """
        # DeepSort expects: ([left, top, w, h], confidence, class_label)
        raw_inputs = [
            (det.bbox_ltwh, det.confidence, det.class_name)
            for det in detections
        ]

        # Build a mapping from class_name -> (class_id, confidence) for lookup
        det_meta: dict[str, tuple[int, float]] = {}
        for det in detections:
            det_meta[det.class_name] = (det.class_id, det.confidence)

        ds_tracks = self._tracker.update_tracks(raw_inputs, frame=frame)

        tracks: List[Track] = []
        for t in ds_tracks:
            if not t.is_confirmed():
                continue

            ltrb = t.to_ltrb()
            cls_name = t.get_det_class() or "unknown"
            cls_id, conf = det_meta.get(cls_name, (0, 0.0))

            tracks.append(
                Track(
                    track_id=int(t.track_id),
                    x1=float(ltrb[0]),
                    y1=float(ltrb[1]),
                    x2=float(ltrb[2]),
                    y2=float(ltrb[3]),
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                )
            )

        return tracks
