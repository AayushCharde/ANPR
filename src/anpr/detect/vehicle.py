"""Vehicle-first detection: find vehicles, then look for a plate inside each one.

Compared with running the plate detector on the whole frame, a small plate gets
many more pixels, and plate-like things outside a vehicle, such as signage, are
never looked at. The cost is a second model and one plate inference per vehicle.

The vehicle model is COCO-pretrained YOLO26n, used as downloaded. COCO has no
auto-rickshaw class, so autos are found only when the model takes them for a
car or a truck, and a plate on a vehicle the model misses is lost.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from anpr.detect.yolo import (
    UNTRACKED,
    Box,
    PlateDetector,
    VisionExtraMissing,
    _to_numpy,
    crop_plate,
    default_weights_dir,
)
from anpr.types import PlateDetection

VEHICLE_WEIGHTS = "yolo26n.pt"
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
"""COCO class IDs of the vehicles that carry number plates."""


@dataclass(frozen=True, slots=True)
class Vehicle:
    box: Box
    conf: float
    vehicle_type: str
    track_id: int = UNTRACKED


def _load_vehicle_model(weights: Path) -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise VisionExtraMissing from exc
    weights.parent.mkdir(parents=True, exist_ok=True)
    return YOLO(str(weights))  # Ultralytics downloads the file if it is missing


def _iou(a: Box, b: Box) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    overlap = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union


def _area(box: Box) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


class VehicleFirstDetector:
    """Finds vehicles, then at most one plate on each vehicle."""

    def __init__(
        self,
        plate_detector: PlateDetector | None = None,
        *,
        vehicle_weights: Path | str | None = None,
        vehicle_imgsz: int = 960,
        vehicle_conf: float = 0.25,
        min_vehicle_height: float = 60.0,
        crop_imgsz: int = 480,
        max_plate_fraction: float = 0.25,
        device: str | None = None,
        vehicle_model: Any = None,
    ) -> None:
        """Build the detector.

        Vehicles shorter than ``min_vehicle_height`` pixels are skipped: their
        plates are too small to read. Each vehicle crop is passed to the plate
        detector at ``crop_imgsz``. A plate box covering more than
        ``max_plate_fraction`` of its vehicle box is rejected: that is a sign or
        a hoarding taken for a vehicle, not a plate. ``vehicle_model`` replaces
        the Ultralytics model, for tests.
        """
        self.plates = plate_detector if plate_detector is not None else PlateDetector(device=device)
        self.vehicle_imgsz = vehicle_imgsz
        self.vehicle_conf = vehicle_conf
        self.min_vehicle_height = min_vehicle_height
        self.crop_imgsz = crop_imgsz
        self.max_plate_fraction = max_plate_fraction
        self.device = device
        self._model = (
            vehicle_model
            if vehicle_model is not None
            else _load_vehicle_model(
                Path(vehicle_weights or default_weights_dir() / VEHICLE_WEIGHTS)
            )
        )

    def vehicles(self, frame: npt.NDArray[np.uint8], *, track: bool = False) -> list[Vehicle]:
        """Vehicles in one BGR frame. With ``track``, each carries a persistent track ID."""
        options = {
            "imgsz": self.vehicle_imgsz,
            "conf": self.vehicle_conf,
            "classes": list(VEHICLE_CLASSES),
            "device": self.device,
            "verbose": False,
        }
        if track:
            results = self._model.track(frame, tracker="bytetrack.yaml", persist=True, **options)
        else:
            results = self._model.predict(frame, **options)
        boxes = results[0].boxes
        if track and boxes.id is None:
            return []
        xyxy = _to_numpy(boxes.xyxy).reshape(-1, 4)
        confs = _to_numpy(boxes.conf).reshape(-1)
        classes = _to_numpy(boxes.cls).reshape(-1)
        ids = _to_numpy(boxes.id).reshape(-1) if track else [UNTRACKED] * len(confs)
        found = []
        for coords, conf, cls, track_id in zip(xyxy, confs, classes, ids, strict=True):
            box = (float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]))
            vehicle_type = VEHICLE_CLASSES.get(int(cls))
            if vehicle_type is None or box[3] - box[1] < self.min_vehicle_height:
                continue
            found.append(Vehicle(box, float(conf), vehicle_type, int(track_id)))
        return found

    def detect(self, frame: npt.NDArray[np.uint8], frame_no: int = 0) -> list[PlateDetection]:
        """Plates on the vehicles in one BGR frame, most confident first."""
        return self._plates(frame, frame_no, self.vehicles(frame))

    def track(self, frame: npt.NDArray[np.uint8], frame_no: int = 0) -> list[PlateDetection]:
        """Plates on the tracked vehicles in the next BGR frame of a video.

        The track ID is the vehicle's, which is steadier than tracking the plate
        itself. Frames must be passed in order, and one detector must not be
        shared between videos, because the tracker keeps state between calls.
        """
        return self._plates(frame, frame_no, self.vehicles(frame, track=True))

    def _plates(
        self, frame: npt.NDArray[np.uint8], frame_no: int, vehicles: list[Vehicle]
    ) -> list[PlateDetection]:
        crops, kept = [], []
        for vehicle in vehicles:
            crop = crop_plate(frame, vehicle.box, pad=0)
            if crop.size:
                crops.append(crop)
                kept.append(vehicle)
        candidates: list[tuple[Box, float, Vehicle]] = []
        for vehicle, found in zip(kept, self.plates.find(crops, self.crop_imgsz), strict=True):
            limit = self.max_plate_fraction * _area(vehicle.box)
            found = [plate for plate in found if _area(plate[0]) <= limit]
            if not found:
                continue
            (x1, y1, x2, y2), conf = found[0]  # the most confident plate on this vehicle
            left, top = max(round(vehicle.box[0]), 0), max(round(vehicle.box[1]), 0)
            candidates.append(((x1 + left, y1 + top, x2 + left, y2 + top), conf, vehicle))

        # Overlapping vehicles can both contain the same plate. It belongs to the
        # smaller box, which is usually the vehicle in front.
        candidates.sort(key=lambda c: _area(c[2].box))
        chosen: list[tuple[Box, float, Vehicle]] = []
        for candidate in candidates:
            if all(_iou(candidate[0], other[0]) < 0.5 for other in chosen):
                chosen.append(candidate)

        detections = []
        for box, conf, vehicle in chosen:
            plate_crop = crop_plate(frame, box, self.plates.pad)
            if plate_crop.size:
                detections.append(
                    PlateDetection(
                        track_id=vehicle.track_id,
                        frame_no=frame_no,
                        plate_crop=plate_crop,
                        box=box,
                        det_conf=conf,
                        vehicle_type=vehicle.vehicle_type,
                    )
                )
        return sorted(detections, key=lambda d: d.det_conf, reverse=True)
