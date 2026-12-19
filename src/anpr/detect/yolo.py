"""Plate detection with Ultralytics YOLO26.

Ultralytics and PyTorch are an optional extra (``uv sync --extra vision``), so
this module imports them only when a detector is built.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from anpr.types import PlateDetection

Box = tuple[float, float, float, float]

WEIGHTS_DIR_ENV = "ANPR_WEIGHTS_DIR"
WEIGHTS_ENV = "ANPR_DETECTOR_WEIGHTS"

# Pretrained plate weights, trained on a global dataset. Their model card says
# accuracy on Indian and two-line plates is not established; fine-tuned weights
# replace them once trained.
PRETRAINED_REPO = "ishaqinu/yolo26n-license-plate-detection"
PRETRAINED_FILE = "alpr_26n.pt"

MIN_ASPECT = 0.8
MAX_ASPECT = 7.0
"""Width-to-height limits of a plate box.

Indian plates run from about 1.7 (two-line) to 6.3 (long front plate); the
limits leave room for perspective. Starting values, not tuned on the test set.
"""

UNTRACKED = -1
"""``track_id`` of a detection that did not come from the tracker."""


class VisionExtraMissing(RuntimeError):
    """Raised when the detector is used without the ``vision`` extra installed."""

    def __init__(self) -> None:
        super().__init__("Plate detection needs the vision extra: run `uv sync --extra vision`.")


def default_weights_dir() -> Path:
    """Where downloaded weights are kept: ``$ANPR_WEIGHTS_DIR`` or the repository's ``weights/``."""
    if env := os.environ.get(WEIGHTS_DIR_ENV):
        return Path(env)
    return Path(__file__).resolve().parents[3] / "weights"


def ensure_weights(weights_dir: Path | None = None) -> Path:
    """Return the path of the detector weights, downloading the pretrained ones if needed.

    ``$ANPR_DETECTOR_WEIGHTS`` points at other weights, such as a fine-tuned model.
    """
    if env := os.environ.get(WEIGHTS_ENV):
        return Path(env)
    target = (weights_dir or default_weights_dir()) / PRETRAINED_FILE
    if target.exists():
        return target
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise VisionExtraMissing from exc
    target.parent.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(PRETRAINED_REPO, PRETRAINED_FILE, local_dir=target.parent))


def _load_model(weights: Path) -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise VisionExtraMissing from exc
    return YOLO(str(weights))


def _to_numpy(values: Any) -> npt.NDArray[np.float64]:
    """Turn a torch tensor or array-like into a float array."""
    if hasattr(values, "cpu"):
        values = values.cpu().numpy()
    return np.asarray(values, dtype=np.float64)


def crop_plate(frame: npt.NDArray[np.uint8], box: Box, pad: int) -> npt.NDArray[np.uint8]:
    """Cut the plate out of ``frame`` with ``pad`` pixels of margin, clipped to the frame."""
    height, width = frame.shape[:2]
    x1 = max(round(box[0]) - pad, 0)
    y1 = max(round(box[1]) - pad, 0)
    x2 = min(round(box[2]) + pad, width)
    y2 = min(round(box[3]) + pad, height)
    return frame[y1:y2, x1:x2].copy()


def plate_shaped(box: Box, min_aspect: float = MIN_ASPECT, max_aspect: float = MAX_ASPECT) -> bool:
    """Whether a box is wide and flat enough, but not too flat, to be a number plate."""
    width, height = box[2] - box[0], box[3] - box[1]
    return width > 0 and height > 0 and min_aspect <= width / height <= max_aspect


class PlateDetector:
    """Finds number plates in a frame."""

    def __init__(
        self,
        weights: Path | str | None = None,
        *,
        imgsz: int = 960,
        conf: float = 0.25,
        pad: int = 10,
        min_aspect: float = MIN_ASPECT,
        max_aspect: float = MAX_ASPECT,
        device: str | None = None,
        model: Any = None,
    ) -> None:
        """Build a detector.

        ``weights`` defaults to :func:`ensure_weights`. ``pad`` is the margin in
        pixels added around each crop so edge characters are not cut. Boxes whose
        width-to-height ratio is outside ``min_aspect`` to ``max_aspect`` are
        rejected. ``model`` replaces the Ultralytics model, for tests.
        """
        self.imgsz = imgsz
        self.conf = conf
        self.pad = pad
        self.min_aspect = min_aspect
        self.max_aspect = max_aspect
        self.device = device
        self._model = model if model is not None else _load_model(Path(weights or ensure_weights()))

    def find(
        self, images: list[npt.NDArray[np.uint8]], imgsz: int | None = None
    ) -> list[list[tuple[Box, float]]]:
        """Plate boxes and confidences for each image of a batch, most confident first.

        Boxes are in the pixel coordinates of their own image.
        """
        if not images:
            return []
        results = self._model.predict(
            images, imgsz=imgsz or self.imgsz, conf=self.conf, device=self.device, verbose=False
        )
        return [
            sorted(((box, conf) for box, conf, _ in self._boxes(r.boxes)), key=lambda b: -b[1])
            for r in results
        ]

    def detect(self, frame: npt.NDArray[np.uint8], frame_no: int = 0) -> list[PlateDetection]:
        """Detect plates in one BGR frame, most confident first."""
        results = self._model.predict(
            frame, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False
        )
        return self._detections(results[0].boxes, frame, frame_no)

    def track(self, frame: npt.NDArray[np.uint8], frame_no: int = 0) -> list[PlateDetection]:
        """Detect plates in the next BGR frame of a video and give each a persistent track ID.

        Uses ByteTrack. Frames must be passed in order, and one detector must not
        be shared between videos, because the tracker keeps state between calls.
        Plates the tracker has not confirmed yet are left out.
        """
        results = self._model.track(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            device=self.device,
            tracker="bytetrack.yaml",
            persist=True,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes.id is None:
            return []
        track_ids = [int(i) for i in _to_numpy(boxes.id).reshape(-1)]
        return self._detections(boxes, frame, frame_no, track_ids)

    def _boxes(
        self, boxes: Any, track_ids: list[int] | None = None
    ) -> list[tuple[Box, float, int]]:
        """Plate-shaped boxes as (box, confidence, track ID)."""
        xyxy = _to_numpy(boxes.xyxy).reshape(-1, 4)
        confs = _to_numpy(boxes.conf).reshape(-1)
        ids = track_ids if track_ids is not None else [UNTRACKED] * len(confs)
        kept = []
        for coords, det_conf, track_id in zip(xyxy, confs, ids, strict=True):
            box = (float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]))
            if plate_shaped(box, self.min_aspect, self.max_aspect):
                kept.append((box, float(det_conf), track_id))
        return kept

    def _detections(
        self,
        boxes: Any,
        frame: npt.NDArray[np.uint8],
        frame_no: int,
        track_ids: list[int] | None = None,
    ) -> list[PlateDetection]:
        detections = []
        for box, det_conf, track_id in self._boxes(boxes, track_ids):
            crop = crop_plate(frame, box, self.pad)
            if crop.size == 0:
                continue
            detections.append(
                PlateDetection(
                    track_id=track_id,
                    frame_no=frame_no,
                    plate_crop=crop,
                    box=box,
                    det_conf=det_conf,
                )
            )
        return sorted(detections, key=lambda d: d.det_conf, reverse=True)
