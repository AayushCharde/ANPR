"""SQLite storage for video jobs and their vehicle records."""

from __future__ import annotations

import os
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from anpr.types import VehicleRecord

VAR_DIR_ENV = "ANPR_VAR_DIR"

JobStatus = Literal["queued", "processing", "done", "failed"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    status TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0,
    error TEXT,
    vehicles INTEGER,
    created_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE TABLE IF NOT EXISTS records (
    job_id TEXT NOT NULL REFERENCES jobs(id),
    track_id INTEGER NOT NULL,
    record TEXT NOT NULL,
    PRIMARY KEY (job_id, track_id)
);
"""


class Job(BaseModel):
    id: str
    filename: str
    status: JobStatus
    progress: float
    error: str | None = None
    vehicles: int | None = None
    created_at: str
    finished_at: str | None = None
    video: str | None = None
    """URL path of the annotated video, once it exists."""


def default_var_dir() -> Path:
    """Database, uploads and crops folder: ``$ANPR_VAR_DIR`` or the repository's ``var/``."""
    if env := os.environ.get(VAR_DIR_ENV):
        return Path(env)
    return Path(__file__).resolve().parents[3] / "var"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class JobStore:
    """Jobs and records in one SQLite file, plus the folders for uploads and crops."""

    def __init__(self, var_dir: Path | None = None) -> None:
        self.var_dir = var_dir or default_var_dir()
        self.uploads_dir = self.var_dir / "uploads"
        self.crops_dir = self.var_dir / "crops"
        self.videos_dir = self.var_dir / "videos"
        for folder in (self.uploads_dir, self.crops_dir, self.videos_dir):
            folder.mkdir(parents=True, exist_ok=True)
        self._db = self.var_dir / "anpr.sqlite"
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._db, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def crop_path(self, job_id: str, track_id: int) -> Path:
        return self.crops_dir / job_id / f"{track_id}.jpg"

    def video_path(self, job_id: str) -> Path:
        """Where the annotated video of a job is kept."""
        return self.videos_dir / f"{job_id}.mp4"

    def _job(self, row: sqlite3.Row) -> Job:
        job = Job(**dict(row))
        if self.video_path(job.id).is_file():
            job.video = f"/jobs/{job.id}/video"
        return job

    def create_job(self, filename: str) -> Job:
        job = Job(
            id=uuid.uuid4().hex[:12],
            filename=filename,
            status="queued",
            progress=0.0,
            created_at=_now(),
        )
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO jobs (id, filename, status, progress, created_at) VALUES (?,?,?,?,?)",
                (job.id, job.filename, job.status, job.progress, job.created_at),
            )
        return job

    def get_job(self, job_id: str) -> Job | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._job(row) if row else None

    def list_jobs(self) -> list[Job]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC, rowid DESC")
            return [self._job(row) for row in rows]

    def set_progress(self, job_id: str, progress: float) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET status = 'processing', progress = ? WHERE id = ?",
                (progress, job_id),
            )

    def finish(self, job_id: str, records: list[VehicleRecord]) -> None:
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO records (job_id, track_id, record) VALUES (?,?,?)",
                [(job_id, r.track_id, r.model_dump_json()) for r in records],
            )
            conn.execute(
                "UPDATE jobs SET status = 'done', progress = 1, vehicles = ?, finished_at = ? "
                "WHERE id = ?",
                (len(records), _now(), job_id),
            )

    def fail(self, job_id: str, error: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET status = 'failed', error = ?, finished_at = ? WHERE id = ?",
                (error, _now(), job_id),
            )

    def get_records(self, job_id: str) -> list[VehicleRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT record FROM records WHERE job_id = ? ORDER BY track_id", (job_id,)
            )
            return [VehicleRecord.model_validate_json(row["record"]) for row in rows]
