import numpy as np
import pytest
from fastapi.testclient import TestClient

from anpr.api.app import app
from anpr.ocr.voting import PlateRead
from anpr.pipeline import recognise_track
from anpr.types import PlateDetection, VehicleRecord

client = TestClient(app)


def test_recognise_track_votes_corrects_and_decodes() -> None:
    reads = [
        PlateRead("T5O9AB1234", [0.6] * 10),
        PlateRead("T5O9AB1234", [0.6] * 10),
        PlateRead("TS09A81234", [0.5] * 10),
    ]
    record = recognise_track(7, reads, first_seen=1.0, last_seen=2.5, best_crop="crops/7.jpg")
    assert record.raw_text == "T5O9AB1234"
    assert record.plate_text == "TS 09 AB 1234"
    assert (record.state, record.rto_district, record.rto_status) == (
        "Telangana",
        "Hyderabad",
        "legacy",
    )
    assert (record.track_id, record.first_seen, record.last_seen) == (7, 1.0, 2.5)
    assert record.best_crop == "crops/7.jpg"
    assert 0.0 < record.confidence <= 1.0


def test_low_confidence_reads_are_reported_as_unread_not_decoded() -> None:
    reads = [PlateRead("HR09933", [0.27] * 7), PlateRead("HR90002", [0.22] * 7)]
    record = recognise_track(4, reads, first_seen=0.0, last_seen=1.0)
    assert (record.kind, record.plate_text, record.state) == ("unrecognised", "", None)
    assert record.raw_text  # what was seen is kept for inspection
    assert record.ocr_confidence == pytest.approx(0.27)
    assert "minimum confidence of 0.50 (best 0.27)" in record.notes


def test_low_confidence_reads_do_not_vote() -> None:
    reads = [PlateRead("MH12AB1234", [0.9] * 10)] + [PlateRead("MH12A81234", [0.4] * 10)] * 5
    record = recognise_track(1, reads, first_seen=0.0, last_seen=1.0)
    assert record.plate_text == "MH 12 AB 1234"
    assert record.ocr_confidence == pytest.approx(0.9)


def test_minimum_confidence_can_be_overridden() -> None:
    reads = [PlateRead("HR26AB1234", [0.3] * 10)]
    record = recognise_track(1, reads, first_seen=0.0, last_seen=1.0, min_read_confidence=0.2)
    assert (record.plate_text, record.state) == ("HR 26 AB 1234", "Haryana")


def test_recognise_track_with_no_reads_is_unrecognised() -> None:
    record = recognise_track(1, [], first_seen=0.0, last_seen=0.0)
    assert (record.kind, record.plate_text, record.confidence) == ("unrecognised", "", 0.0)


def test_plate_detection_interface() -> None:
    crop = np.zeros((40, 120, 3), dtype=np.uint8)
    det = PlateDetection(
        track_id=3, frame_no=12, plate_crop=crop, box=(10, 20, 130, 60), det_conf=0.9
    )
    assert det.plate_crop.shape == (40, 120, 3)


def test_health() -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["rto_codes"] > 100


def test_records_cover_every_decoder_case() -> None:
    response = client.get("/records")
    assert response.status_code == 200
    records = [VehicleRecord.model_validate(r) for r in response.json()]
    by_plate = {r.plate_text: r for r in records}
    assert by_plate["TS 09 AB 1234"].state == "Telangana"
    assert by_plate["MH 12 DE 1433"].rto_district == "Pune"
    assert by_plate["DL 3 CAB 1234"].rto_office == "Sheikh Sarai"
    assert by_plate["22 BH 1234 AB"].kind == "bharat"
    assert by_plate["AP 09 CD 5678"].rto_status == "legacy"
    assert by_plate["KA 05 MN 4321"].rto_district == "Bengaluru Urban"
    assert by_plate["XX99ZZ9999"].kind == "unrecognised"


def test_record_by_track_id() -> None:
    assert client.get("/records/1").json()["plate_text"] == "TS 09 AB 1234"
    assert client.get("/records/999").status_code == 404


def test_decode_endpoint_corrects_and_decodes() -> None:
    body = client.post("/decode", json={"text": "T5 O9 AB 1234"}).json()
    assert body["plate_text"] == "TS 09 AB 1234"
    assert body["corrections"] == 2
    assert (body["state"], body["rto_district"]) == ("Telangana", "Hyderabad")


def test_decode_endpoint_rejects_empty_text() -> None:
    assert client.post("/decode", json={"text": ""}).status_code == 422
