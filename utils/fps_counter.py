"""
FPS Counter — rolling window average for stable FPS display.
"""

from __future__ import annotations

import time
from collections import deque


class FPSCounter:
    """
    Computes a rolling-average FPS over the last `window` frames.

    Usage::

        fps_counter = FPSCounter(window=30)
        fps_counter.start()

        while True:
            # ... process frame ...
            fps = fps_counter.tick()   # call once per frame
            print(f"FPS: {fps:.1f}")
    """

    def __init__(self, window: int = 30) -> None:
        self._window = window
        self._timestamps: deque[float] = deque(maxlen=window)
        self._start_time: float = 0.0

    def start(self) -> "FPSCounter":
        """Record the pipeline start time. Call once before the main loop."""
        self._start_time = time.perf_counter()
        return self

    def tick(self) -> float:
        """
        Record that a frame has completed. Return the rolling-average FPS.

        Returns:
            Frames per second (float). Returns 0.0 on the very first tick.
        """
        now = time.perf_counter()
        self._timestamps.append(now)

        if len(self._timestamps) < 2:
            return 0.0

        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0

        return (len(self._timestamps) - 1) / elapsed

    @property
    def total_elapsed(self) -> float:
        """Seconds since `start()` was called."""
        return time.perf_counter() - self._start_time
