"""
YOLOv8 + DeepSORT — Real-time Object Detection & Tracking
==========================================================

CLI Entry Point.

Usage examples
--------------
# Live webcam (default)
python main.py

# Video file with save
python main.py --source assets/sample.mp4 --save --output out.mp4

# Webcam, large model, high confidence, only persons & cars
python main.py --model yolov8m.pt --conf 0.6 --classes 0 2

# Headless (no display window) — useful for servers
python main.py --source video.mp4 --no-show --save
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import cv2

from config import (
    DEFAULT_CONFIDENCE,
    DEFAULT_MODEL,
    DEFAULT_SOURCE,
    FPS_WINDOW_SIZE,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    OUTPUT_FILE,
    OUTPUT_FPS,
    WINDOW_TITLE,
)
from core.detector import Detector
from core.tracker import Tracker
from core.visualizer import draw_stats_overlay, draw_tracks
from utils.fps_counter import FPSCounter
from utils.logger import setup_logger
from utils.video_stream import VideoStream

log = setup_logger("object_tracker", level=logging.INFO)


# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time Object Detection & Tracking — YOLOv8 + DeepSORT",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Input / output
    parser.add_argument(
        "--source",
        default=DEFAULT_SOURCE,
        help="Webcam index (int) or path to video file.",
    )
    parser.add_argument(
        "--output",
        default=OUTPUT_FILE,
        help="Output file name (used when --save is set).",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save the annotated video to --output.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Suppress the live display window (useful for headless environments).",
    )

    # Model & detection
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="YOLOv8 model variant file (e.g. yolov8n.pt, yolov8m.pt).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help="Minimum detection confidence threshold [0,1].",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        type=int,
        default=None,
        metavar="CLASS_ID",
        help="Filter detections by class IDs (COCO IDs). e.g. --classes 0 2 5",
    )

    # Resolution
    parser.add_argument("--width", type=int, default=INPUT_WIDTH, help="Video frame width.")
    parser.add_argument("--height", type=int, default=INPUT_HEIGHT, help="Video frame height.")

    # Debug
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose debug logging.",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
def _coerce_source(raw: str | int) -> str | int:
    """Convert source arg to int if it looks like a webcam index."""
    try:
        return int(raw)
    except (TypeError, ValueError):
        return str(raw)


def _build_writer(
    output_path: str,
    frame_w: int,
    frame_h: int,
    fps: float,
) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))
    if not writer.isOpened():
        raise IOError(f"Cannot open VideoWriter at: {output_path!r}")
    log.info(f"Recording output → {output_path} ({frame_w}x{frame_h} @ {fps:.0f} fps)")
    return writer


# ---------------------------------------------------------------------------
def run(args: argparse.Namespace) -> None:
    if args.debug:
        logging.getLogger("object_tracker").setLevel(logging.DEBUG)

    source = _coerce_source(args.source)

    # ---- Initialise detector & tracker ----
    detector = Detector(
        model_path=args.model,
        confidence=args.conf,
        allowed_classes=args.classes,
    )
    tracker = Tracker()

    writer: Optional[cv2.VideoWriter] = None

    # ---- Open video stream ----
    with VideoStream(source=source, width=args.width, height=args.height) as stream:
        frame_w, frame_h = stream.frame_size
        src_fps = stream.source_fps

        if args.save:
            writer = _build_writer(args.output, frame_w, frame_h, src_fps or OUTPUT_FPS)

        fps_counter = FPSCounter(window=FPS_WINDOW_SIZE).start()
        log.info("Pipeline started — press 'q' to quit.")

        for frame in stream:
            # 1. Detect
            detections = detector.detect(frame)

            # 2. Track
            tracks = tracker.update(detections, frame)

            # 3. Visualise
            fps = fps_counter.tick()
            frame = draw_tracks(frame, tracks, fps=fps)
            frame = draw_stats_overlay(frame, len(detections), len(tracks))

            # 4. Save
            if writer is not None:
                writer.write(frame)

            # 5. Display
            if not args.no_show:
                cv2.imshow(WINDOW_TITLE, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    log.info("'q' pressed — stopping pipeline.")
                    break
                # Press 's' to take a screenshot
                if key == ord("s"):
                    shot_path = f"screenshot_{int(fps_counter.total_elapsed)}.jpg"
                    cv2.imwrite(shot_path, frame)
                    log.info(f"Screenshot saved: {shot_path}")

        # ---- Cleanup ----
        log.info(
            f"Done. Total time: {fps_counter.total_elapsed:.1f}s  "
            f"Avg FPS: {fps:.1f}"
        )

    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    args = parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        log.info("Interrupted by user.")
        sys.exit(0)
    except Exception as exc:
        log.error(f"Fatal error: {exc}", exc_info=True)
        sys.exit(1)
