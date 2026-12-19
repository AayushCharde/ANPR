from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from anpr import detect
from anpr.detect import PlateDetector, VehicleFirstDetector, build_detector, plate_shaped
from anpr.detect.vehicle import _iou
from anpr.ocr.voting import PlateRead
from anpr.types import PlateDetection
from anpr.video import process_frames

FRAME = np.zeros((400, 600, 3), dtype=np.uint8)


def boxes(xyxy: list[list[float]], conf: list[float], **extra: Any) -> SimpleNamespace:
    return SimpleNamespace(xyxy=xyxy, conf=conf, **extra)


class FakePlateModel:
    """Returns the scripted plate boxes for each image of a batch, in order."""

    def __init__(self, per_image: list[tuple[list[list[float]], list[float]]]) -> None:
        self.per_image = per_image
        self.kwargs: dict[str, Any] = {}
        self.shapes: list[tuple[int, ...]] = []

    def predict(self, images: Any, **kwargs: Any) -> list[Any]:
        self.kwargs = kwargs
        self.shapes = [image.shape for image in images]
        return [SimpleNamespace(boxes=boxes(*self.per_image[i])) for i in range(len(images))]


class FakeVehicleModel:
    def __init__(self, result: SimpleNamespace) -> None:
        self.result = result
        self.kwargs: dict[str, Any] = {}

    def predict(self, frame: Any, **kwargs: Any) -> list[Any]:
        self.kwargs = kwargs
        return [SimpleNamespace(boxes=self.result)]

    def track(self, frame: Any, **kwargs: Any) -> list[Any]:
        self.kwargs = kwargs
        return [SimpleNamespace(boxes=self.result)]


def detector(vehicles: SimpleNamespace, plates: FakePlateModel) -> VehicleFirstDetector:
    return VehicleFirstDetector(
        PlateDetector(model=plates, pad=0), vehicle_model=FakeVehicleModel(vehicles)
    )


@pytest.mark.parametrize(
    ("box", "expected"),
    [
        ((0, 0, 100, 25), True),  # single-line plate
        ((0, 0, 100, 60), True),  # two-line plate
        ((0, 0, 100, 10), False),  # banner
        ((0, 0, 40, 100), False),  # upright sign
        ((0, 0, 0, 10), False),
    ],
)
def test_plate_shaped(box: tuple[float, float, float, float], expected: bool) -> None:
    assert plate_shaped(box) is expected


def test_plate_detector_drops_boxes_that_are_not_plate_shaped() -> None:
    model = FakePlateModel([([[0, 0, 100, 25], [0, 0, 300, 20], [0, 0, 30, 90]], [0.5, 0.9, 0.9])])
    found = PlateDetector(model=model).find([FRAME])
    assert found == [[((0.0, 0.0, 100.0, 25.0), 0.5)]]
    assert PlateDetector(model=model).find([]) == []


def test_plates_are_found_inside_vehicles_and_mapped_to_frame_coordinates() -> None:
    vehicles = boxes(
        [[100, 100, 300, 300], [350, 50, 550, 350], [10, 10, 50, 40]],
        [0.9, 0.8, 0.9],
        cls=[2, 5, 2],  # car, bus, and a car too small to bother with
    )
    plates = FakePlateModel(
        [
            ([[50, 150, 130, 175], [10, 10, 60, 25]], [0.7, 0.9]),  # two on the car: keep the best
            ([[20, 250, 120, 280]], [0.6]),
        ]
    )
    found = detector(vehicles, plates).detect(FRAME, frame_no=3)
    assert plates.shapes == [(200, 200, 3), (300, 200, 3)]  # only the two large vehicles
    assert plates.kwargs["imgsz"] == 480
    assert [(d.vehicle_type, d.box, d.det_conf) for d in found] == [
        ("car", (110.0, 110.0, 160.0, 125.0), 0.9),
        ("bus", (370.0, 300.0, 470.0, 330.0), 0.6),
    ]
    assert found[0].plate_crop.shape == (15, 50, 3)
    assert all(d.frame_no == 3 for d in found)


def test_a_plate_inside_two_overlapping_vehicles_goes_to_the_smaller_one() -> None:
    vehicles = boxes([[0, 0, 400, 400], [100, 100, 300, 300]], [0.9, 0.9], cls=[5, 2])
    plates = FakePlateModel([([[150, 250, 230, 275]], [0.9]), ([[50, 150, 130, 175]], [0.6])])
    found = detector(vehicles, plates).detect(FRAME)
    assert [(d.vehicle_type, d.det_conf) for d in found] == [("car", 0.6)]


def test_a_plate_that_fills_its_vehicle_box_is_a_sign_not_a_plate() -> None:
    vehicles = boxes([[100, 100, 300, 200]], [0.9], cls=[5])
    plates = FakePlateModel([([[5, 5, 195, 95], [80, 70, 130, 85]], [0.9, 0.4])])
    found = detector(vehicles, plates).detect(FRAME)
    assert [(d.box, d.det_conf) for d in found] == [((180.0, 170.0, 230.0, 185.0), 0.4)]


def test_vehicle_without_a_plate_and_other_classes_give_nothing() -> None:
    vehicles = boxes([[100, 100, 300, 300], [100, 100, 300, 300]], [0.9, 0.9], cls=[2, 0])
    plates = FakePlateModel([([], [])])
    first = detector(vehicles, plates)
    assert first.detect(FRAME) == []
    assert first._model.kwargs["classes"] == [2, 3, 5, 7]
    assert len(plates.shapes) == 1  # the person (class 0) is not searched


def test_track_uses_the_vehicle_track_id() -> None:
    vehicles = boxes([[100, 100, 300, 300]], [0.9], cls=[3], id=[42])
    plates = FakePlateModel([([[50, 150, 130, 175]], [0.7])])
    found = detector(vehicles, plates).track(FRAME, frame_no=8)
    assert [(d.track_id, d.vehicle_type, d.frame_no) for d in found] == [(42, "motorcycle", 8)]


def test_track_before_the_tracker_confirms_anything() -> None:
    vehicles = boxes([[100, 100, 300, 300]], [0.9], cls=[2], id=None)
    assert detector(vehicles, FakePlateModel([])).track(FRAME) == []


def test_iou() -> None:
    assert _iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert _iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert _iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_record_carries_the_most_common_vehicle_type() -> None:
    crop = np.full((30, 90, 3), 200, dtype=np.uint8)

    class Tracker:
        types = iter(["car", "truck", "car"])

        def track(self, frame: Any, frame_no: int = 0) -> list[PlateDetection]:
            box = (10.0, 10.0, 100.0, 40.0)
            return [PlateDetection(1, frame_no, crop, box, 0.8, vehicle_type=next(self.types))]

    class Reader:
        def read(self, plate_crop: Any) -> PlateRead:
            return PlateRead("MH12AB1234", [0.9] * 10)

    results = process_frames(
        [FRAME] * 3, fps=30, tracker=Tracker(), reader=Reader(), frame_stride=1
    )
    assert results[0].record.vehicle_type == "car"


def test_build_detector_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detect, "PlateDetector", lambda: "plate-only")
    monkeypatch.setattr(detect, "VehicleFirstDetector", lambda: "vehicle-first")
    monkeypatch.delenv(detect.DETECTION_MODE_ENV, raising=False)
    assert build_detector() == "vehicle-first"  # type: ignore[comparison-overlap]
    monkeypatch.setenv(detect.DETECTION_MODE_ENV, "plate")
    assert build_detector() == "plate-only"  # type: ignore[comparison-overlap]
    monkeypatch.setenv(detect.DETECTION_MODE_ENV, "both")
    with pytest.raises(ValueError, match="must be 'vehicle' or 'plate'"):
        build_detector()
