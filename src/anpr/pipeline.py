"""Glue between pipeline stages.

Stages 6 and 7 (vote, correct, decode) are implemented here. Ingest, detection,
tracking, cropping and OCR plug in ahead of :func:`recognise_track` as they land.
"""

from __future__ import annotations

from collections.abc import Sequence

from anpr.decode.rto import RtoTable, default_table
from anpr.ocr.grammar import correct
from anpr.ocr.voting import MIN_READ_CONFIDENCE, PlateRead, vote
from anpr.types import VehicleRecord


def recognise_track(
    track_id: int,
    reads: Sequence[PlateRead],
    *,
    first_seen: float,
    last_seen: float,
    best_crop: str | None = None,
    table: RtoTable | None = None,
    min_read_confidence: float = MIN_READ_CONFIDENCE,
) -> VehicleRecord:
    """Turn every OCR read of one tracked vehicle into its output record.

    Reads whose mean character confidence is below ``min_read_confidence`` do not
    vote. If none is left, the vehicle is reported as unread, with no plate text,
    state or district: a wrong state is worse than no state.
    """
    table = table or default_table()
    trusted = [r for r in reads if r.text and r.mean_confidence >= min_read_confidence]
    if not trusted:
        rejected = vote(reads)
        best = max((r.mean_confidence for r in reads), default=0.0)
        return VehicleRecord(
            track_id=track_id,
            plate_text="",
            raw_text=rejected.text,
            confidence=0.0,
            ocr_confidence=best,
            kind="unrecognised",
            notes=(
                f"Unread: no OCR read reached the minimum confidence of "
                f"{min_read_confidence:.2f} (best {best:.2f})."
                if reads
                else "Unread: no OCR read."
            ),
            first_seen=first_seen,
            last_seen=last_seen,
            best_crop=best_crop,
        )
    voted = vote(trusted)
    corrected = correct(voted.text, table.state_codes)
    decoded = table.decode(corrected.text)
    return VehicleRecord(
        track_id=track_id,
        plate_text=decoded.formatted,
        raw_text=voted.text,
        confidence=voted.confidence,
        ocr_confidence=voted.ocr_confidence,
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
