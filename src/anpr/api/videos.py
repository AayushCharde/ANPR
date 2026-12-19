"""Video upload: the file is processed as a background job and then deleted."""

from __future__ import annotations

import importlib.util
import logging
import threading
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

from anpr.annotate import write_annotated
from anpr.api.store import Job, JobStore
from anpr.detect import build_detector
from anpr.detect.yolo import VisionExtraMissing
from anpr.ocr.reader import PlateReader
from anpr.types import VehicleRecord
from anpr.video import (
    Frame,
    Progress,
    Sightings,
    TrackResult,
    VideoError,
    open_video,
    process_frames,
)

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_VIDEO_BYTES = 200 * 1024 * 1024
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".ogg", ".ogv", ".m4v"}
_CHUNK = 1024 * 1024

VideoProcessor = Callable[[Path, Path, Progress], list[TrackResult]]
"""(uploaded video, where to write the annotated video, progress callback) -> results."""

# One video at a time: the models are not built for concurrent use on one machine.
_processing = threading.Lock()


@lru_cache(maxsize=1)
def get_store() -> JobStore:
    return JobStore()


@lru_cache(maxsize=1)
def _reader() -> PlateReader:  # pragma: no cover
    return PlateReader()


def _process_video(
    path: Path, annotated: Path, on_progress: Progress
) -> list[TrackResult]:  # pragma: no cover
    fps, frame_count, frames = open_video(path)
    sightings: Sightings = {}
    with _processing:
        # A new detector for each video, because the tracker keeps state between frames.
        results = process_frames(
            frames,
            fps=fps,
            frame_count=frame_count,
            tracker=build_detector(),
            reader=_reader(),
            on_progress=lambda f: on_progress(f * 0.8),
            sightings=sightings,
        )
        try:
            write_annotated(
                path,
                annotated,
                sightings,
                [r.record for r in results],
                on_progress=lambda f: on_progress(0.8 + f * 0.2),
            )
        except Exception:
            # The records are still good without the playback video.
            logger.exception("Could not write the annotated video for %s", path.name)
            annotated.unlink(missing_ok=True)
    return results


def get_video_processor() -> VideoProcessor:
    """The real video pipeline, or 503 if the vision extra is not installed."""
    if any(importlib.util.find_spec(m) is None for m in ("ultralytics", "fast_plate_ocr", "cv2")):
        raise HTTPException(status_code=503, detail=str(VisionExtraMissing()))
    return _process_video  # pragma: no cover


def _save_crop(path: Path, crop: Frame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(crop[:, :, ::-1])).save(path, format="JPEG", quality=90)


def run_job(job_id: str, video: Path, store: JobStore, processor: VideoProcessor) -> None:
    """Process one uploaded video, store its records, and delete the upload."""
    last = -1.0

    def on_progress(fraction: float) -> None:
        nonlocal last
        if fraction - last >= 0.02:  # keep database writes to about 50 per job
            last = fraction
            store.set_progress(job_id, min(fraction, 0.99))

    try:
        store.set_progress(job_id, 0.0)
        results = processor(video, store.video_path(job_id), on_progress)
        records = []
        for result in results:
            _save_crop(store.crop_path(job_id, result.record.track_id), result.crop)
            records.append(
                result.record.model_copy(
                    update={"best_crop": f"/jobs/{job_id}/crops/{result.record.track_id}"}
                )
            )
        store.finish(job_id, records)
    except (VideoError, VisionExtraMissing) as exc:
        store.fail(job_id, str(exc))
    except Exception:
        logger.exception("Video job %s failed", job_id)
        store.fail(job_id, "Processing failed. See the API log for details.")
    finally:
        video.unlink(missing_ok=True)


@router.post("/videos", status_code=202)
def upload_video(
    video: UploadFile,
    background: BackgroundTasks,
    store: Annotated[JobStore, Depends(get_store)],
    processor: Annotated[VideoProcessor, Depends(get_video_processor)],
) -> Job:
    """Upload a video of up to 200 MB. Returns a job to poll at ``/jobs/{id}``."""
    suffix = Path(video.filename or "").suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        allowed = ", ".join(sorted(VIDEO_SUFFIXES))
        raise HTTPException(status_code=415, detail=f"Not a video file. Use one of: {allowed}.")
    job = store.create_job(Path(video.filename or "video").name)
    target = store.uploads_dir / f"{job.id}{suffix}"
    size = 0
    with target.open("wb") as out:
        while chunk := video.file.read(_CHUNK):
            size += len(chunk)
            if size > MAX_VIDEO_BYTES:
                break
            out.write(chunk)
    if size > MAX_VIDEO_BYTES or size == 0:
        target.unlink(missing_ok=True)
        too_large = size > MAX_VIDEO_BYTES
        detail = "Video is larger than 200 MB." if too_large else "Video file is empty."
        store.fail(job.id, detail)
        raise HTTPException(status_code=413 if too_large else 400, detail=detail)
    background.add_task(run_job, job.id, target, store, processor)
    return job


def _job_or_404(job_id: str, store: JobStore) -> Job:
    job = store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"No job {job_id}")
    return job


@router.get("/jobs")
def list_jobs(store: Annotated[JobStore, Depends(get_store)]) -> list[Job]:
    """Every video job, newest first."""
    return store.list_jobs()


@router.get("/jobs/{job_id}")
def get_job(job_id: str, store: Annotated[JobStore, Depends(get_store)]) -> Job:
    return _job_or_404(job_id, store)


@router.get("/jobs/{job_id}/records")
def job_records(job_id: str, store: Annotated[JobStore, Depends(get_store)]) -> list[VehicleRecord]:
    """One record per vehicle found in the video. Empty until the job is done."""
    _job_or_404(job_id, store)
    return store.get_records(job_id)


@router.get("/jobs/{job_id}/crops/{track_id}")
def job_crop(
    job_id: str, track_id: int, store: Annotated[JobStore, Depends(get_store)]
) -> FileResponse:
    """The best plate crop of one vehicle, as a JPEG."""
    _job_or_404(job_id, store)
    path = store.crop_path(job_id, track_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"No crop for track {track_id}")
    return FileResponse(path, media_type="image/jpeg")


@router.get("/jobs/{job_id}/video")
def job_video(job_id: str, store: Annotated[JobStore, Depends(get_store)]) -> FileResponse:
    """The uploaded video with a box and plate text on each tracked plate, as H.264 MP4."""
    _job_or_404(job_id, store)
    path = store.video_path(job_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="No annotated video for this job")
    return FileResponse(path, media_type="video/mp4")
