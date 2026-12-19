"""Plate detection."""

import os

from anpr.detect.vehicle import VehicleFirstDetector
from anpr.detect.yolo import (
    UNTRACKED,
    PlateDetector,
    VisionExtraMissing,
    crop_plate,
    ensure_weights,
    plate_shaped,
)

DETECTION_MODE_ENV = "ANPR_DETECTION_MODE"


def build_detector() -> PlateDetector | VehicleFirstDetector:
    """The detector the service uses.

    Vehicle-first by default. Set ``ANPR_DETECTION_MODE=plate`` to run the plate
    detector on the whole frame instead.
    """
    mode = os.environ.get(DETECTION_MODE_ENV, "vehicle").lower()
    if mode == "plate":
        return PlateDetector()
    if mode == "vehicle":
        return VehicleFirstDetector()
    raise ValueError(f"{DETECTION_MODE_ENV} must be 'vehicle' or 'plate', not {mode!r}")


__all__ = [
    "UNTRACKED",
    "PlateDetector",
    "VehicleFirstDetector",
    "VisionExtraMissing",
    "build_detector",
    "crop_plate",
    "ensure_weights",
    "plate_shaped",
]
