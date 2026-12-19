"""Video processing: frames in, one record per tracked vehicle out."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

from anpr.decode.rto import RtoTable
from anpr.ocr.voting import MIN_READ_CONFIDENCE, PlateRead
from anpr.pipeline import recognise_track
from anpr.types import PlateDetection, VehicleRecord

Frame = npt.NDArray[np.uint8]
Progress = Callable[[float], None]
Box = tuple[float, float, float, float]
Sightings = dict[int, list[tuple[int, Box]]]
"""Track ID -> every (frame number, box) where the tracker saw that plate."""


class Tracker(Protocol):
    def track(self, frame: Frame, frame_no: int = 0) -> list[PlateDetection]: ...


class Reader(Protocol):
    def read(self, plate_crop: Frame) -> PlateRead: ...


class VideoError(ValueError):
    """The file could not be read as a video."""


@dataclass(frozen=True, slots=True)
class TrackResult:
    """The record for one vehicle and the sharpest crop of its plate."""

    record: VehicleRecord
    crop: Frame


@dataclass(slots=True)
class _Track:
    first_frame: int
    last_frame: int
    hits: int = 0
    reads: list[PlateRead] = field(default_factory=list)
    vehicle_types: list[str | None] = field(default_factory=list)
    best_score: float = -1.0
    best_crop: Frame | None = None


def open_video(path: Path) -> tuple[float, int, Iterator[Frame]]:  # pragma: no cover
    """Open a video with OpenCV. Returns (frames per second, frame count, frames).

    Needs the ``vision`` extra. The frame count comes from the container and may be 0.
    """
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise VideoError("File could not be opened as a video.")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not 1.0 <= fps <= 240.0:  # some containers report nonsense; fall back to a common rate
        fps = 30.0
    frame_count = max(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 0)

    def frames() -> Iterator[Frame]:
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    return
                yield frame
        finally:
            capture.release()

    return fps, frame_count, frames()


def process_frames(
    frames: Iterable[Frame],
    *,
    fps: float,
    tracker: Tracker,
    reader: Reader,
    table: RtoTable | None = None,
    frame_count: int = 0,
    frame_stride: int = 2,
    min_plate_height: float = 14.0,
    min_hits: int = 2,
    max_reads_per_track: int = 25,
    min_read_confidence: float = MIN_READ_CONFIDENCE,
    on_progress: Progress | None = None,
    sightings: Sightings | None = None,
) -> list[TrackResult]:
    """Run tracking, OCR, voting and decoding over the frames of one video.

    Every ``frame_stride``-th frame is processed. A plate is read only when its
    box is at least ``min_plate_height`` pixels tall, and a track becomes a record
    only if it was seen on ``min_hits`` processed frames and read at least once.
    A track with no read of at least ``min_read_confidence`` is reported as unread.
    If ``sightings`` is given, it is filled with every box the tracker reported.
    """
    if frame_stride < 1:
        raise ValueError("frame_stride must be at least 1")
    tracks: dict[int, _Track] = {}
    for frame_no, frame in enumerate(frames):
        if frame_no % frame_stride:
            continue
        for det in tracker.track(frame, frame_no):
            track = tracks.setdefault(det.track_id, _Track(frame_no, frame_no))
            track.last_frame = frame_no
            track.hits += 1
            track.vehicle_types.append(det.vehicle_type)
            if sightings is not None:
                sightings.setdefault(det.track_id, []).append((frame_no, det.box))
            height = det.box[3] - det.box[1]
            if height < min_plate_height:
                continue
            if len(track.reads) < max_reads_per_track:
                read = reader.read(det.plate_crop)
                if read.text:
                    track.reads.append(read)
            score = det.det_conf * height
            if score > track.best_score:
                track.best_score, track.best_crop = score, det.plate_crop
        if on_progress and frame_count:
            on_progress(min((frame_no + 1) / frame_count, 1.0))

    results = []
    for track_id, track in sorted(tracks.items()):
        if track.hits < min_hits or not track.reads or track.best_crop is None:
            continue
        record = recognise_track(
            track_id,
            track.reads,
            first_seen=round(track.first_frame / fps, 2),
            last_seen=round(track.last_frame / fps, 2),
            table=table,
            min_read_confidence=min_read_confidence,
        )
        counts = Counter(t for t in track.vehicle_types if t)
        if counts:
            record = record.model_copy(update={"vehicle_type": counts.most_common(1)[0][0]})
        results.append(TrackResult(record=record, crop=track.best_crop))
    return results
