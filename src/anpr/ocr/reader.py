"""Plate text recognition with fast-plate-ocr.

fast-plate-ocr and ONNX Runtime are part of the optional ``vision`` extra, so
this module imports them only when a reader is built.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from anpr.decode.formats import normalise
from anpr.detect.yolo import VisionExtraMissing
from anpr.ocr.voting import PlateRead

# Pretrained on plates from many countries. Its accuracy on Indian and two-line
# plates has not been measured yet.
PRETRAINED_MODEL = "cct-s-v2-global-model"


def _load_model(name: str) -> Any:
    try:
        from fast_plate_ocr import LicensePlateRecognizer
    except ImportError as exc:
        raise VisionExtraMissing from exc
    return LicensePlateRecognizer(name)


class PlateReader:
    """Reads the text on a plate crop."""

    def __init__(self, model_name: str = PRETRAINED_MODEL, *, model: Any = None) -> None:
        """Build a reader. ``model`` replaces the fast-plate-ocr model, for tests."""
        self._model = model if model is not None else _load_model(model_name)

    def read(self, plate_crop: npt.NDArray[np.uint8]) -> PlateRead:
        """Read one BGR plate crop. Characters that are not letters or digits are dropped."""
        rgb = np.ascontiguousarray(plate_crop[:, :, ::-1])
        prediction = self._model.run(rgb, return_confidence=True)[0]
        text = str(prediction.plate).upper()
        probs = [float(p) for p in prediction.char_probs]
        kept = [(char, prob) for char, prob in zip(text, probs, strict=False) if normalise(char)]
        return PlateRead("".join(c for c, _ in kept), [p for _, p in kept])
