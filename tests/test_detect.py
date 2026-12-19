import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from anpr.api.app import app, get_detector
from anpr.detect import yolo
from anpr.detect.yolo import (
    UNTRACKED,
    PlateDetector,
    VisionExtraMissing,
    crop_plate,
    ensure_weights,
)


class FakeTensor:
    def __init__(self, values: list[Any]) -> None:
        self._values = values

    def cpu(self) -> "FakeTensor":
        return self

    def numpy(self) -> np.ndarray[Any, Any]:
        return np.array(self._values, dtype=np.float32)


class FakeModel:
    def __init__(self, boxes: list[list[float]], confs: list[float]) -> None:
        self.boxes, self.confs = boxes, confs
        self.kwargs: dict[str, Any] = {}

    def predict(self, frame: Any, **kwargs: Any) -> list[Any]:
        self.kwargs = kwargs
        return [
            SimpleNamespace(boxes=SimpleNamespace(xyxy=FakeTensor(self.boxes), conf=self.confs))
        ]


FRAME = np.arange(100 * 200 * 3, dtype=np.uint8).reshape(100, 200, 3)


def test_detect_returns_padded_crops_most_confident_first() -> None:
    model = FakeModel([[50, 40, 110, 60], [0, 0, 30, 10]], [0.6, 0.9])
    detections = PlateDetector(model=model, pad=10, imgsz=640, conf=0.3).detect(FRAME, frame_no=7)
    assert [d.det_conf for d in detections] == pytest.approx([0.9, 0.6])
    assert all(d.track_id == UNTRACKED and d.frame_no == 7 for d in detections)
    assert detections[1].box == (50.0, 40.0, 110.0, 60.0)
    assert detections[1].plate_crop.shape == (40, 80, 3)
    assert detections[0].plate_crop.shape == (20, 40, 3)  # padding is clipped at the frame edge
    assert model.kwargs["imgsz"] == 640 and model.kwargs["conf"] == 0.3


def test_detect_with_no_plates() -> None:
    assert PlateDetector(model=FakeModel([], [])).detect(FRAME) == []


def test_boxes_outside_the_frame_are_dropped() -> None:
    assert PlateDetector(model=FakeModel([[500, 500, 600, 520]], [0.9])).detect(FRAME) == []


def test_crop_is_a_copy() -> None:
    crop = crop_plate(FRAME, (10, 10, 20, 20), pad=0)
    crop[:] = 0
    assert FRAME[10:20, 10:20].any()


def test_ensure_weights_uses_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(yolo.WEIGHTS_ENV, "/models/fine_tuned.pt")
    assert ensure_weights() == Path("/models/fine_tuned.pt")


def test_ensure_weights_returns_existing_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(yolo.WEIGHTS_ENV, raising=False)
    monkeypatch.setenv(yolo.WEIGHTS_DIR_ENV, str(tmp_path))
    (tmp_path / yolo.PRETRAINED_FILE).write_bytes(b"weights")
    assert ensure_weights() == tmp_path / yolo.PRETRAINED_FILE


def test_default_weights_dir_is_in_the_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(yolo.WEIGHTS_DIR_ENV, raising=False)
    assert yolo.default_weights_dir().name == "weights"


def _png(width: int = 200, height: int = 100) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def client() -> Any:
    app.dependency_overrides[get_detector] = lambda: PlateDetector(
        model=FakeModel([[50, 40, 110, 60]], [0.8])
    )
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_detect_endpoint(client: TestClient) -> None:
    response = client.post("/detect", files={"image": ("car.png", _png(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert (body["width"], body["height"]) == (200, 100)
    assert body["plates"][0]["box"] == [50.0, 40.0, 110.0, 60.0]
    assert body["plates"][0]["det_conf"] == pytest.approx(0.8)


def test_detect_endpoint_rejects_non_images(client: TestClient) -> None:
    response = client.post("/detect", files={"image": ("x.txt", b"not an image", "text/plain")})
    assert response.status_code == 400


def test_detect_endpoint_without_vision_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*args: Any, **kwargs: Any) -> Any:
        raise VisionExtraMissing

    get_detector.cache_clear()
    monkeypatch.setattr("anpr.api.app.build_detector", missing)
    response = TestClient(app).post("/detect", files={"image": ("car.png", _png(), "image/png")})
    get_detector.cache_clear()
    assert response.status_code == 503
    assert "vision extra" in response.json()["detail"]
