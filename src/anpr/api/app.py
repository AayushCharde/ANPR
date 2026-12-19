"""FastAPI service. Serves stub records until the models are wired in."""

from __future__ import annotations

import io
from functools import lru_cache
from typing import Annotated

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from anpr import __version__
from anpr.api.stub import stub_records
from anpr.api.videos import router as videos_router
from anpr.decode.rto import default_table
from anpr.detect import PlateDetector, VehicleFirstDetector, build_detector
from anpr.detect.yolo import VisionExtraMissing
from anpr.ocr.grammar import correct
from anpr.types import PlateKind, RtoStatus, VehicleRecord

app = FastAPI(
    title="ANPR India",
    version=__version__,
    summary="Indian number plates from video, with registering state and RTO district.",
)


app.include_router(videos_router)


class Health(BaseModel):
    status: str
    version: str
    rto_codes: int


class DecodeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=32, examples=["T5 O9 AB 1234"])


class DecodeResponse(BaseModel):
    kind: PlateKind
    raw_text: str
    plate_text: str
    corrections: int
    state_code: str | None
    state: str | None
    rto_code: str | None
    rto_office: str | None
    rto_district: str | None
    rto_status: RtoStatus | None
    notes: str


class DetectedPlate(BaseModel):
    box: tuple[float, float, float, float] = Field(description="(x1, y1, x2, y2) in pixels.")
    det_conf: float
    vehicle_type: str | None = None


class DetectResponse(BaseModel):
    width: int
    height: int
    plates: list[DetectedPlate]


MAX_IMAGE_BYTES = 20 * 1024 * 1024


@lru_cache(maxsize=1)
def get_detector() -> PlateDetector | VehicleFirstDetector:
    """The detector, loaded on first use and shared by every request."""
    try:
        return build_detector()
    except VisionExtraMissing as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/health")
def health() -> Health:
    return Health(status="ok", version=__version__, rto_codes=len(default_table().rto_entries))


@app.get("/records")
def list_records() -> list[VehicleRecord]:
    """One record per tracked vehicle. Stub data for now."""
    return stub_records()


@app.get("/records/{track_id}")
def get_record(track_id: int) -> VehicleRecord:
    for record in stub_records():
        if record.track_id == track_id:
            return record
    raise HTTPException(status_code=404, detail=f"No record for track {track_id}")


@app.post("/decode")
def decode(request: DecodeRequest) -> DecodeResponse:
    """Correct look-alike characters in plate text and decode state and RTO district."""
    table = default_table()
    corrected = correct(request.text, table.state_codes)
    decoded = table.decode(corrected.text)
    return DecodeResponse(
        kind=decoded.kind,
        raw_text=request.text,
        plate_text=decoded.formatted,
        corrections=corrected.changes,
        state_code=decoded.state_code,
        state=decoded.state,
        rto_code=decoded.rto_code,
        rto_office=decoded.rto_office,
        rto_district=decoded.district,
        rto_status=decoded.status,
        notes=decoded.notes,
    )


@app.post("/detect")
def detect(
    image: UploadFile,
    detector: Annotated[PlateDetector | VehicleFirstDetector, Depends(get_detector)],
) -> DetectResponse:
    """Find number plates in an uploaded image."""
    data = image.file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 20 MB.")
    try:
        rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="File is not a readable image.") from exc
    frame = np.ascontiguousarray(rgb[:, :, ::-1])  # the detector takes BGR
    plates = detector.detect(frame)
    return DetectResponse(
        width=frame.shape[1],
        height=frame.shape[0],
        plates=[
            DetectedPlate(box=p.box, det_conf=p.det_conf, vehicle_type=p.vehicle_type)
            for p in plates
        ],
    )
