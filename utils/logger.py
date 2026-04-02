"""
Structured logger initialisation for the project.
"""

from __future__ import annotations

import logging
import sys
from typing import Optional


def setup_logger(
    name: str = "object_tracker",
    level: int = logging.INFO,
    fmt: Optional[str] = None,
) -> logging.Logger:
    """
    Configure and return a project-wide logger.

    Args:
        name: Logger name (hierarchical, e.g. 'object_tracker.core').
        level: Logging level (logging.DEBUG / INFO / WARNING / ERROR).
        fmt: Custom log format string. Defaults to a readable timestamp format.

    Returns:
        Configured logging.Logger instance.
    """
    if fmt is None:
        fmt = "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s"

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(fmt, datefmt="%H:%M:%S"))

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid duplicate handlers on repeated calls
    if not logger.handlers:
        logger.addHandler(handler)

    logger.propagate = False
    return logger
