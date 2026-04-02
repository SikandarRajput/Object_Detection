"""
Visualizer — draws bounding boxes, tracking labels, and FPS overlay.
"""

from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np

from config import (
    BOX_THICKNESS,
    CLASS_COLORS,
    FONT_SCALE,
    FONT_THICKNESS,
    FPS_POSITION,
    LABEL_PADDING,
)
from core.tracker import Track


def _get_class_color(class_id: int) -> tuple[int, int, int]:
    """Return a consistent BGR colour for a given class ID."""
    return CLASS_COLORS[class_id % len(CLASS_COLORS)]


def draw_tracks(
    frame: np.ndarray,
    tracks: List[Track],
    fps: Optional[float] = None,
    show_confidence: bool = True,
) -> np.ndarray:
    """
    Render all confirmed tracks onto the frame in-place.

    Draws:
      • Coloured bounding box (per-class colour)
      • Label: "ClassName  ID:N  conf%"
      • FPS counter (top-left corner)

    Args:
        frame: BGR image to draw on (modified in-place).
        tracks: Confirmed Track objects from the tracker.
        fps: Current FPS value; None skips the FPS overlay.
        show_confidence: Whether to include confidence in the label.

    Returns:
        The annotated frame (same object as input).
    """
    for track in tracks:
        x1, y1, x2, y2 = track.bbox_xyxy
        color = _get_class_color(track.class_id)

        # --- Bounding box ---
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, BOX_THICKNESS)

        # --- Label text ---
        label_parts = [track.class_name, f"ID:{track.track_id}"]
        if show_confidence and track.confidence > 0:
            label_parts.append(f"{track.confidence:.0%}")
        label = "  ".join(label_parts)

        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS
        )

        # Background pill for the label
        label_y1 = max(y1 - text_h - 2 * LABEL_PADDING, 0)
        label_y2 = y1
        cv2.rectangle(
            frame,
            (x1, label_y1),
            (x1 + text_w + 2 * LABEL_PADDING, label_y2),
            color,
            cv2.FILLED,
        )

        # Determine readable text colour (white or black based on luminance)
        luminance = 0.299 * color[2] + 0.587 * color[1] + 0.114 * color[0]
        text_color = (0, 0, 0) if luminance > 128 else (255, 255, 255)

        cv2.putText(
            frame,
            label,
            (x1 + LABEL_PADDING, label_y2 - LABEL_PADDING),
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE,
            text_color,
            FONT_THICKNESS,
            cv2.LINE_AA,
        )

    # --- FPS Overlay ---
    if fps is not None:
        fps_label = f"FPS: {fps:.1f}"
        cv2.putText(
            frame,
            fps_label,
            FPS_POSITION,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    return frame


def draw_stats_overlay(
    frame: np.ndarray,
    num_detections: int,
    num_tracks: int,
) -> np.ndarray:
    """
    Renders a small stats bar at the bottom of the frame.

    Args:
        frame: BGR image to annotate.
        num_detections: Raw detections count this frame.
        num_tracks: Confirmed tracks count this frame.

    Returns:
        Annotated frame.
    """
    h, w = frame.shape[:2]
    bar_h = 28
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (30, 30, 30), cv2.FILLED)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    stats = f"Detections: {num_detections}   Tracks: {num_tracks}"
    cv2.putText(
        frame,
        stats,
        (10, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    return frame
