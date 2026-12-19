from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from anpr.annotate import boxes_by_frame, labels_for, output_size
from anpr.api import videos
from anpr.api.app import app
from anpr.api.store import JobStore, default_var_dir
from anpr.api.videos import get_store, get_video_processor, run_job
from anpr.detect.yolo import PlateDetector
from anpr.ocr.reader import PlateReader
from anpr.ocr.voting import PlateRead
from anpr.types import PlateDetection
from anpr.video import Progress, Sightings, TrackResult, VideoError, process_frames

CROP = np.full((30, 90, 3), 200, dtype=np.uint8)
FRAME = np.zeros((100, 200, 3), dtype=np.uint8)


def det(track_id: int, frame_no: int, height: float = 30.0, conf: float = 0.8) -> PlateDetection:
    return PlateDetection(track_id, frame_no, CROP, (10.0, 10.0, 100.0, 10.0 + height), conf)


class FakeTracker:
    """Returns the detections scripted for each frame number."""

    def __init__(self, script: dict[int, list[PlateDetection]]) -> None:
        self.script = script
        self.seen: list[int] = []

    def track(self, frame: Any, frame_no: int = 0) -> list[PlateDetection]:
        self.seen.append(frame_no)
        return self.script.get(frame_no, [])


class FakeReader:
    def __init__(self, texts: list[str]) -> None:
        self.texts = iter(texts)
        self.calls = 0

    def read(self, plate_crop: Any) -> PlateRead:
        self.calls += 1
        text = next(self.texts)
        return PlateRead(text, [0.9] * len(text))


def test_process_frames_makes_one_record_per_track() -> None:
    tracker = FakeTracker(
        {
            0: [det(1, 0)],
            2: [det(1, 2), det(2, 2)],
            4: [det(1, 4), det(2, 4)],
        }
    )
    reader = FakeReader(["T5O9AB1234", "TS09AB1234", "MH12DE1433", "TS09AB1234", "MH12DE1433"])
    progress: list[float] = []
    results = process_frames(
        [FRAME] * 6,
        fps=2.0,
        frame_count=6,
        tracker=tracker,
        reader=reader,
        on_progress=progress.append,
    )
    assert tracker.seen == [0, 2, 4]  # every 2nd frame
    assert [r.record.plate_text for r in results] == ["TS 09 AB 1234", "MH 12 DE 1433"]
    first, second = (r.record for r in results)
    assert (first.track_id, first.first_seen, first.last_seen) == (1, 0.0, 2.0)
    assert (second.first_seen, second.last_seen) == (1.0, 2.0)
    assert first.rto_district == "Hyderabad"
    assert results[0].crop is CROP
    assert progress == pytest.approx([1 / 6, 3 / 6, 5 / 6])


def test_small_plates_are_not_read_and_short_tracks_are_dropped() -> None:
    tracker = FakeTracker(
        {
            0: [det(1, 0, height=8), det(2, 0)],  # track 1 too small, track 2 seen once
            1: [det(1, 1, height=8)],
        }
    )
    reader = FakeReader(["KA05MN4321"])
    assert process_frames([FRAME] * 2, fps=30, tracker=tracker, reader=reader, frame_stride=1) == []
    assert reader.calls == 1


def test_reads_per_track_are_capped_and_empty_reads_ignored() -> None:
    tracker = FakeTracker({i: [det(1, i)] for i in range(5)})
    reader = FakeReader(["", "KA05MN4321", "KA05MN4321"])
    results = process_frames(
        [FRAME] * 5, fps=30, tracker=tracker, reader=reader, frame_stride=1, max_reads_per_track=2
    )
    assert reader.calls == 3
    assert results[0].record.plate_text == "KA 05 MN 4321"


def test_frame_stride_must_be_positive() -> None:
    with pytest.raises(ValueError, match="frame_stride"):
        process_frames([], fps=30, tracker=FakeTracker({}), reader=FakeReader([]), frame_stride=0)


def test_detector_track_keeps_track_ids() -> None:
    boxes = SimpleNamespace(xyxy=[[50, 40, 110, 60], [0, 0, 30, 10]], conf=[0.6, 0.9], id=[7, 3])
    model = SimpleNamespace(track=lambda frame, **kwargs: [SimpleNamespace(boxes=boxes)])
    detections = PlateDetector(model=model).track(FRAME, frame_no=4)
    assert [(d.track_id, d.frame_no) for d in detections] == [(3, 4), (7, 4)]


def test_detector_track_without_confirmed_tracks() -> None:
    boxes = SimpleNamespace(xyxy=[[50, 40, 110, 60]], conf=[0.6], id=None)
    model = SimpleNamespace(track=lambda frame, **kwargs: [SimpleNamespace(boxes=boxes)])
    assert PlateDetector(model=model).track(FRAME) == []


def test_reader_drops_pad_characters_and_passes_rgb() -> None:
    seen: dict[str, Any] = {}

    def run(image: Any, return_confidence: bool) -> list[Any]:
        seen["pixel"] = tuple(int(v) for v in image[0, 0])
        return [SimpleNamespace(plate="mh12_ab-1234", char_probs=[0.9] * 12)]

    crop = np.zeros((10, 30, 3), dtype=np.uint8)
    crop[:, :] = (1, 2, 3)  # BGR
    read = PlateReader(model=SimpleNamespace(run=run)).read(crop)
    assert read.text == "MH12AB1234"
    assert len(read.char_confidences) == 10
    assert seen["pixel"] == (3, 2, 1)


# --- API ---------------------------------------------------------------------------


def fake_processor(path: Path, annotated: Path, on_progress: Progress) -> list[TrackResult]:
    assert path.is_file()
    annotated.write_bytes(b"annotated video")
    on_progress(0.5)
    tracker = FakeTracker({0: [det(1, 0)], 1: [det(1, 1)]})
    reader = FakeReader(["TS09AB1234", "TS09AB1234"])
    return process_frames([FRAME] * 2, fps=1, tracker=tracker, reader=reader, frame_stride=1)


@pytest.fixture
def store(tmp_path: Path) -> JobStore:
    return JobStore(tmp_path)


@pytest.fixture
def client(store: JobStore) -> Any:
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_video_processor] = lambda: fake_processor
    yield TestClient(app)
    app.dependency_overrides.clear()


def upload(client: TestClient, name: str = "clip.mp4", data: bytes = b"video bytes") -> Any:
    return client.post("/videos", files={"video": (name, data, "video/mp4")})


def test_upload_processes_the_video_and_deletes_it(client: TestClient, store: JobStore) -> None:
    response = upload(client)
    assert response.status_code == 202
    job_id = response.json()["id"]
    assert response.json()["filename"] == "clip.mp4"

    job = client.get(f"/jobs/{job_id}").json()
    assert (job["status"], job["progress"], job["vehicles"]) == ("done", 1.0, 1)
    assert job["finished_at"]
    assert list(store.uploads_dir.iterdir()) == []

    records = client.get(f"/jobs/{job_id}/records").json()
    assert records[0]["plate_text"] == "TS 09 AB 1234"
    assert records[0]["best_crop"] == f"/jobs/{job_id}/crops/1"

    crop = client.get(records[0]["best_crop"])
    assert crop.status_code == 200
    assert crop.headers["content-type"] == "image/jpeg"
    assert client.get(f"/jobs/{job_id}/crops/99").status_code == 404
    assert [j["id"] for j in client.get("/jobs").json()] == [job_id]

    assert job["video"] == f"/jobs/{job_id}/video"
    video = client.get(job["video"])
    assert video.status_code == 200
    assert video.headers["content-type"] == "video/mp4"
    assert video.content == b"annotated video"


def test_upload_rejects_other_file_types(client: TestClient) -> None:
    response = upload(client, name="notes.txt")
    assert response.status_code == 415


def test_upload_rejects_empty_and_oversized_files(
    client: TestClient, store: JobStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert upload(client, data=b"").status_code == 400
    monkeypatch.setattr(videos, "MAX_VIDEO_BYTES", 4)
    assert upload(client, data=b"12345").status_code == 413
    assert list(store.uploads_dir.iterdir()) == []
    assert {j["status"] for j in client.get("/jobs").json()} == {"failed"}


def test_unknown_job_is_404(client: TestClient) -> None:
    assert client.get("/jobs/nope").status_code == 404
    assert client.get("/jobs/nope/records").status_code == 404
    assert client.get("/jobs/nope/crops/1").status_code == 404
    assert client.get("/jobs/nope/video").status_code == 404


def test_job_without_annotated_video(client: TestClient, store: JobStore) -> None:
    job = store.create_job("clip.mp4")
    assert client.get(f"/jobs/{job.id}").json()["video"] is None
    assert client.get(f"/jobs/{job.id}/video").status_code == 404


def test_sightings_and_annotation_helpers() -> None:
    tracker = FakeTracker({0: [det(1, 0), det(2, 0, height=8)], 1: [det(1, 1)]})
    reader = FakeReader(["TS09AB1234", "TS09AB1234"])
    sightings: Sightings = {}
    results = process_frames(
        [FRAME] * 2, fps=1, tracker=tracker, reader=reader, frame_stride=1, sightings=sightings
    )
    assert {track: [f for f, _ in seen] for track, seen in sightings.items()} == {1: [0, 1], 2: [0]}

    records = [r.record for r in results]
    labels = labels_for(records)
    assert labels == {1: ("TS 09 AB 1234  Hyderabad", True)}
    unread = records[0].model_copy(
        update={
            "track_id": 5,
            "kind": "unrecognised",
            "plate_text": "",
            "rto_district": None,
            "state": None,
        }
    )
    assert labels_for([unread]) == {5: ("#5", False)}

    frames = boxes_by_frame(sightings, set(labels))
    assert sorted(frames) == [0, 1]
    assert [track for track, _ in frames[0]] == [1]  # track 2 has no record, so no box

    assert output_size(1920, 1080) == (1280, 720)
    assert output_size(641, 361) == (640, 360)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (VideoError("File could not be opened as a video."), "could not be opened"),
        (RuntimeError("boom"), "Processing failed"),
    ],
)
def test_failed_job_reports_the_error_and_deletes_the_upload(
    store: JobStore, error: Exception, message: str
) -> None:
    def broken(path: Path, annotated: Path, on_progress: Progress) -> list[TrackResult]:
        raise error

    job = store.create_job("clip.mp4")
    video = store.uploads_dir / "clip.mp4"
    video.write_bytes(b"x")
    run_job(job.id, video, store, broken)
    failed = store.get_job(job.id)
    assert failed is not None
    assert failed.status == "failed"
    assert message in (failed.error or "")
    assert not video.exists()


def test_upload_without_vision_extra_is_503(
    store: JobStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    app.dependency_overrides[get_store] = lambda: store
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    try:
        response = upload(TestClient(app))
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 503
    assert "vision extra" in response.json()["detail"]


def test_var_dir_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ANPR_VAR_DIR", str(tmp_path))
    assert default_var_dir() == tmp_path
    monkeypatch.delenv("ANPR_VAR_DIR")
    assert default_var_dir().name == "var"
