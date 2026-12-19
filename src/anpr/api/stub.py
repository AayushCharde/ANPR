"""Stub vehicle records, so the API and dashboard can be built before the models exist.

Each record is produced by running canned OCR reads through the real voting,
correction and decoding code, so the stub exercises everything downstream of OCR.
"""

from __future__ import annotations

from anpr.ocr.voting import PlateRead
from anpr.pipeline import recognise_track
from anpr.types import VehicleRecord

# (track_id, first_seen, last_seen, [(text, confidence), ...])
_TRACKS: list[tuple[int, float, float, list[tuple[str, float]]]] = [
    (1, 0.4, 2.1, [("TS09AB1234", 0.95), ("T5O9AB1234", 0.60), ("TS09AB1234", 0.90)]),
    (2, 1.2, 3.8, [("MH12DE1433", 0.92), ("MH12DE1433", 0.88), ("MH120E1433", 0.41)]),
    (3, 2.5, 4.0, [("DL3CAB1234", 0.85), ("DL3CAB1234", 0.80)]),
    (4, 3.1, 5.6, [("22BH1234AB", 0.90), ("22BH1234A8", 0.50), ("22BH1234AB", 0.86)]),
    (5, 4.4, 6.2, [("AP09CD5678", 0.83), ("AP09CD5678", 0.79)]),
    (6, 5.0, 6.9, [("KA05MN4321", 0.91), ("KA05MN432", 0.35), ("KA05MN4321", 0.87)]),
    (7, 6.3, 7.5, [("XX99ZZ9999", 0.70)]),
]


def stub_records() -> list[VehicleRecord]:
    """One record per stub track, in track order."""
    return [
        recognise_track(
            track_id,
            [PlateRead(text, [conf] * len(text)) for text, conf in reads],
            first_seen=first_seen,
            last_seen=last_seen,
        )
        for track_id, first_seen, last_seen, reads in _TRACKS
    ]
