"""The two interfaces between pipeline layers.

Detector to recogniser: :class:`PlateDetection`.
Recogniser to platform: :class:`VehicleRecord`.

Both are fixed so that each layer can be built and tested against stub data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

PlateKind = Literal["standard", "bharat", "unrecognised"]
RtoStatus = Literal["current", "legacy"]


@dataclass(frozen=True, slots=True)
class PlateDetection:
    """One plate seen in one frame, handed from the detector to the recogniser."""

    track_id: int
    frame_no: int
    plate_crop: npt.NDArray[np.uint8]
    box: tuple[float, float, float, float]
    """Plate box in frame pixels as (x1, y1, x2, y2)."""
    det_conf: float
    vehicle_type: str | None = None
    """``car``, ``motorcycle``, ``bus`` or ``truck``, when the plate was found on a vehicle."""


class VehicleRecord(BaseModel):
    """One record per tracked vehicle, handed from the recogniser to the platform."""

    track_id: int
    plate_text: str = Field(description="Plate text after voting and grammar correction.")
    raw_text: str = Field(description="Voted text before grammar correction.")
    confidence: float = Field(
        ge=0.0, le=1.0, description="How strongly the reads of this vehicle agreed with each other."
    )
    ocr_confidence: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Mean OCR confidence of the plate text."
    )
    kind: PlateKind
    state_code: str | None = None
    state: str | None = None
    rto_code: str | None = None
    rto_office: str | None = None
    rto_district: str | None = None
    rto_status: RtoStatus | None = None
    vehicle_type: str | None = None
    notes: str = ""
    first_seen: float = Field(description="Seconds from the start of the video.")
    last_seen: float = Field(description="Seconds from the start of the video.")
    best_crop: str | None = Field(default=None, description="Path or URL of the best plate crop.")
