"""
Video stream handler — abstracts webcam and video file input via OpenCV.
"""

from __future__ import annotations

import logging
from typing import Iterator, Optional, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VideoStream:
    """
    Context-manager-friendly wrapper around cv2.VideoCapture.

    Supports webcam (integer index) and video file (str path).

    Usage::

        with VideoStream(source=0, width=1280, height=720) as stream:
            for frame in stream:
                # process frame ...
    """

    def __init__(
        self,
        source: Union[int, str] = 0,
        width: Optional[int] = None,
        height: Optional[int] = None,
        fps_limit: Optional[int] = None,
    ) -> None:
        self.source = source
        self._width = width
        self._height = height
        self._fps_limit = fps_limit
        self._cap: Optional[cv2.VideoCapture] = None

    # ------------------------------------------------------------------
    def open(self) -> "VideoStream":
        src = self.source
        self._cap = cv2.VideoCapture(src)

        if not self._cap.isOpened():
            raise IOError(f"Cannot open video source: {src!r}")

        if self._width:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        if self._height:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        if self._fps_limit:
            self._cap.set(cv2.CAP_PROP_FPS, self._fps_limit)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source_fps = self._cap.get(cv2.CAP_PROP_FPS) or 0

        logger.info(
            f"VideoStream opened — source={src!r}  "
            f"resolution={actual_w}x{actual_h}  fps={source_fps:.1f}"
        )
        return self

    def release(self) -> None:
        if self._cap and self._cap.isOpened():
            self._cap.release()
            logger.info("VideoStream released.")

    # ------------------------------------------------------------------
    def __enter__(self) -> "VideoStream":
        return self.open()

    def __exit__(self, *_) -> None:
        self.release()

    # ------------------------------------------------------------------
    def __iter__(self) -> Iterator[np.ndarray]:
        """Yield frames until the stream ends or 'q' is pressed."""
        if self._cap is None:
            raise RuntimeError("VideoStream is not open. Call open() first.")
        while True:
            ret, frame = self._cap.read()
            if not ret:
                logger.info("End of video stream.")
                break
            yield frame

    # ------------------------------------------------------------------
    @property
    def frame_size(self) -> Tuple[int, int]:
        """Return (width, height) of the current stream."""
        if self._cap is None:
            return (0, 0)
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    @property
    def source_fps(self) -> float:
        if self._cap is None:
            return 0.0
        return float(self._cap.get(cv2.CAP_PROP_FPS)) or 30.0

    @property
    def is_file(self) -> bool:
        return isinstance(self.source, str)
