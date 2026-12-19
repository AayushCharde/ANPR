"""Plate detection."""

from anpr.detect.yolo import (
    UNTRACKED,
    PlateDetector,
    VisionExtraMissing,
    crop_plate,
    ensure_weights,
)

__all__ = ["UNTRACKED", "PlateDetector", "VisionExtraMissing", "crop_plate", "ensure_weights"]
