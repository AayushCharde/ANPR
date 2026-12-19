"""FastAPI service. Serves stub records until the models are wired in."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from anpr import __version__
from anpr.api.stub import stub_records
from anpr.decode.rto import default_table
from anpr.ocr.grammar import correct
from anpr.types import PlateKind, RtoStatus, VehicleRecord

app = FastAPI(
    title="ANPR India",
    version=__version__,
    summary="Indian number plates from video, with registering state and RTO district.",
)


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
