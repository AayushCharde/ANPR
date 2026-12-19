"""Annotated video: the uploaded video with a box and plate text on each tracked plate."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from anpr.types import VehicleRecord
from anpr.video import Frame, Progress, Sightings, open_video

MAX_WIDTH = 1280
_READ = (83, 200, 0)  # BGR green: plate decoded
_UNREAD = (0, 165, 255)  # BGR orange: text did not match a plate format


def labels_for(records: list[VehicleRecord]) -> dict[int, tuple[str, bool]]:
    """Map each track ID to its label and whether the plate was recognised."""
    labels = {}
    for record in records:
        recognised = record.kind != "unrecognised"
        place = record.rto_district or record.state
        text = record.plate_text or f"#{record.track_id}"
        labels[record.track_id] = (f"{text}  {place}" if place else text, recognised)
    return labels


def boxes_by_frame(
    sightings: Sightings, track_ids: set[int]
) -> dict[int, list[tuple[int, tuple[float, float, float, float]]]]:
    """Regroup sightings of the given tracks as frame number -> [(track ID, box)]."""
    frames: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = {}
    for track_id, seen in sightings.items():
        if track_id not in track_ids:
            continue
        for frame_no, box in seen:
            frames.setdefault(frame_no, []).append((track_id, box))
    return frames


def output_size(width: int, height: int, max_width: int = MAX_WIDTH) -> tuple[int, int]:
    """Scale down to ``max_width`` and round to even numbers, which H.264 needs."""
    scale = min(1.0, max_width / width)
    return max(int(width * scale) // 2 * 2, 2), max(int(height * scale) // 2 * 2, 2)


def _draw(frame: Frame, boxes: list[Any], labels: Mapping[int, tuple[str, bool]]) -> None:
    import cv2  # pragma: no cover

    thickness = max(2, round(frame.shape[1] / 480))  # pragma: no cover
    scale = frame.shape[1] / 1600  # pragma: no cover
    for track_id, box in boxes:  # pragma: no cover
        text, recognised = labels[track_id]
        colour = _READ if recognised else _UNREAD
        x1, y1, x2, y2 = (round(v) for v in box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thickness)
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        top = max(y1 - th - base - 6, 0)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 8, top + th + base + 6), colour, -1)
        cv2.putText(
            frame,
            text,
            (x1 + 4, top + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            max(thickness - 1, 1),
            cv2.LINE_AA,
        )


def write_annotated(
    source: Path,
    target: Path,
    sightings: Sightings,
    records: list[VehicleRecord],
    *,
    on_progress: Progress | None = None,
) -> None:  # pragma: no cover
    """Write ``source`` to ``target`` as H.264 MP4 with plate boxes and labels drawn.

    Boxes exist only for the frames that were processed; frames in between reuse
    the boxes of the last processed frame. Needs the ``vision`` extra.
    """
    import cv2
    import imageio_ffmpeg

    labels = labels_for(records)
    per_frame = boxes_by_frame(sightings, set(labels))
    processed = {frame_no for seen in sightings.values() for frame_no, _ in seen}
    fps, frame_count, frames = open_video(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    current: list[Any] = []
    try:
        for frame_no, frame in enumerate(frames):
            if frame_no in processed:
                current = per_frame.get(frame_no, [])
            _draw(frame, current, labels)
            size = output_size(frame.shape[1], frame.shape[0])
            if writer is None:
                writer = imageio_ffmpeg.write_frames(
                    str(target),
                    size,
                    fps=fps,
                    codec="libx264",
                    pix_fmt_in="bgr24",
                    pix_fmt_out="yuv420p",
                    macro_block_size=2,
                    output_params=["-crf", "23", "-preset", "veryfast", "-movflags", "+faststart"],
                )
                writer.send(None)
            if (frame.shape[1], frame.shape[0]) != size:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            writer.send(frame.tobytes())
            if on_progress and frame_count:
                on_progress(min((frame_no + 1) / frame_count, 1.0))
    finally:
        if writer is not None:
            writer.close()
