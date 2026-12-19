"""Glue between pipeline stages.

Stages 6 and 7 (vote, correct, decode) are implemented here. Ingest, detection,
tracking, cropping and OCR plug in ahead of :func:`recognise_track` as they land.
"""

from __future__ import annotations

from collections.abc import Sequence

from anpr.decode.rto import RtoTable, default_table
from anpr.ocr.grammar import correct
from anpr.ocr.voting import PlateRead, vote
from anpr.types import VehicleRecord


def recognise_track(
    track_id: int,
    reads: Sequence[PlateRead],
    *,
    first_seen: float,
    last_seen: float,
    best_crop: str | None = None,
    table: RtoTable | None = None,
) -> VehicleRecord:
    """Turn every OCR read of one tracked vehicle into its output record."""
    table = table or default_table()
    voted = vote(reads)
    corrected = correct(voted.text, table.state_codes)
    decoded = table.decode(corrected.text)
    return VehicleRecord(
        track_id=track_id,
        plate_text=decoded.formatted,
        raw_text=voted.text,
        confidence=voted.confidence,
        kind=decoded.kind,
        state_code=decoded.state_code,
        state=decoded.state,
        rto_code=decoded.rto_code,
        rto_office=decoded.rto_office,
        rto_district=decoded.district,
        rto_status=decoded.status,
        notes=decoded.notes,
        first_seen=first_seen,
        last_seen=last_seen,
        best_crop=best_crop,
    )
