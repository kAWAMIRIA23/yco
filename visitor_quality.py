"""
Quality gate for unknown-visitor auto-enrollment.

Auto-enrolling a stranger from a bad crop (blurry, tiny, half out of frame)
is far more costly to undo than simply not enrolling them this frame, so
these checks are deliberately independent of and stricter than the ones the
known-identity match path already applies via
config.MIN_DETECTION_CONFIDENCE_FOR_MATCH. Every threshold lives in config.py
so it can be tuned without touching this module.
"""
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

import config


@dataclass
class QualityResult:
    passed: bool
    reason: Optional[str] = None       # None when passed, else the failing gate's name
    blur_variance: Optional[float] = None  # populated whenever the blur check actually ran


def _touches_edge(box: np.ndarray, frame_shape: tuple, margin: int) -> bool:
    """Return True if `box` lies within `margin` px of any frame edge."""
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = box
    return x1 <= margin or y1 <= margin or x2 >= width - margin or y2 >= height - margin


def check_quality(frame: np.ndarray, box: np.ndarray, confidence: float) -> QualityResult:
    """
    Run every visitor-enrollment quality gate against one detection, in the
    cheapest-first order so an obviously-bad crop never pays for the blur
    computation.

    Args:
        frame: BGR source frame the box was detected in.
        box: [x1, y1, x2, y2] pixel box, already clamped to the frame by the
            detector.
        confidence: Detector confidence for this box.

    Returns:
        QualityResult; `passed` is True only if every gate clears.
    """
    if confidence < config.VISITOR_QUALITY_MIN_CONFIDENCE:
        return QualityResult(False, "confidence")

    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    if width < config.VISITOR_QUALITY_MIN_BOX_SIZE or height < config.VISITOR_QUALITY_MIN_BOX_SIZE:
        return QualityResult(False, "box_too_small")

    if _touches_edge(box, frame.shape, config.VISITOR_QUALITY_EDGE_MARGIN_PX):
        return QualityResult(False, "touches_edge")

    xi1, yi1, xi2, yi2 = int(x1), int(y1), int(x2), int(y2)
    crop = frame[yi1:yi2, xi1:xi2]
    if crop.size == 0:
        return QualityResult(False, "empty_crop")

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if variance < config.VISITOR_QUALITY_MIN_LAPLACIAN_VARIANCE:
        return QualityResult(False, "blurry", blur_variance=variance)

    return QualityResult(True, blur_variance=variance)
