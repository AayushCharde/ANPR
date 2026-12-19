"""Minimal Streamlit dashboard. A thin client of the API.

Run the API first, then:

    uv run --extra ui streamlit run app/dashboard.py
"""

from __future__ import annotations

import csv
import io
import os
import time
from typing import Any

import httpx
import streamlit as st
from PIL import Image, ImageDraw

API_URL = os.environ.get("ANPR_API_URL", "http://localhost:8000").rstrip("/")
RECORD_COLUMNS = [
    "track_id",
    "plate_text",
    "vehicle_type",
    "kind",
    "state",
    "rto_district",
    "rto_office",
    "rto_status",
    "ocr_confidence",
    "confidence",
    "first_seen",
    "last_seen",
]
BOX_COLOUR = (0, 200, 83)


def api(method: str, path: str, **kwargs: Any) -> Any:
    """Call the API and return the JSON body. Stops the page with a message on failure."""
    try:
        response = httpx.request(method, f"{API_URL}{path}", timeout=120, **kwargs)
    except httpx.HTTPError as exc:
        st.error(
            f"Cannot reach the API at {API_URL}. Start it with `uv run uvicorn anpr.api.app:app`."
        )
        st.caption(str(exc))
        st.stop()
    if response.is_error:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        st.error(f"{response.status_code}: {detail}")
        st.stop()
    return response.json()


def draw_boxes(image: Image.Image, plates: list[dict[str, Any]]) -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    width = max(2, round(max(image.size) / 300))
    for number, plate in enumerate(plates, start=1):
        x1, y1, x2, y2 = plate["box"]
        draw.rectangle((x1, y1, x2, y2), outline=BOX_COLOUR, width=width)
        draw.text((x1, max(y1 - 14, 0)), f"{number}  {plate['det_conf']:.2f}", fill=BOX_COLOUR)
    return annotated


def records_csv(records: list[dict[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=RECORD_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(records)
    return buffer.getvalue()


def show_records(records: list[dict[str, Any]], file_name: str) -> None:
    """Records table with plate crops, and a CSV download."""
    rows = [
        {
            "plate": f"{API_URL}{record['best_crop']}" if record.get("best_crop") else None,
            **{column: record.get(column) for column in RECORD_COLUMNS},
        }
        for record in records
    ]
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        column_config={"plate": st.column_config.ImageColumn("plate", width="medium")},
    )
    st.download_button("Download CSV", records_csv(records), file_name=file_name, mime="text/csv")


def video_tab() -> None:
    st.caption(
        "Upload a video of up to 200 MB. Plates are tracked across frames and each vehicle "
        "gets one record. The video is deleted from the server once it has been processed."
    )
    upload = st.file_uploader(
        "Video", type=["mp4", "mov", "avi", "mkv", "webm", "m4v"], key="video_upload"
    )
    if upload is not None and st.button("Process video", type="primary"):
        with st.spinner("Uploading"):
            files = {"video": (upload.name, upload.getvalue(), upload.type)}
            st.session_state["job_id"] = api("POST", "/videos", files=files)["id"]

    job_id = st.session_state.get("job_id")
    if job_id is None:
        return
    job = api("GET", f"/jobs/{job_id}")
    bar = st.progress(0.0, text="Waiting to start")
    while job["status"] in ("queued", "processing"):
        bar.progress(job["progress"], text=f"Processing {job['filename']}")
        time.sleep(1)
        job = api("GET", f"/jobs/{job_id}")
    bar.empty()
    if job["status"] == "failed":
        st.error(f"{job['filename']}: {job['error']}")
        return
    records = api("GET", f"/jobs/{job_id}/records")
    st.subheader(f"{job['filename']}: {len(records)} vehicle(s)")
    if job.get("video"):
        st.video(f"{API_URL}{job['video']}")
        st.caption("Green: plate decoded. Orange: plate unread or not a known plate format.")
    if not records:
        st.info("No readable plate was found in this video.")
        return
    unread = sum(record["kind"] == "unrecognised" for record in records)
    if unread:
        st.caption(
            f"{unread} of {len(records)} plates could not be read with enough confidence "
            "or did not match a known plate format."
        )
    show_records(records, f"anpr_{job_id}.csv")


def detect_tab() -> None:
    st.caption(
        "Finds plates with the pretrained YOLO26n plate weights. "
        "Reading the plate text from an image is not wired in yet."
    )
    upload = st.file_uploader("Image of a vehicle", type=["jpg", "jpeg", "png", "webp", "bmp"])
    if upload is None:
        return
    data = upload.getvalue()
    with st.spinner("Detecting plates"):
        result = api("POST", "/detect", files={"image": (upload.name, data, upload.type)})
    plates = result["plates"]
    image = Image.open(io.BytesIO(data)).convert("RGB")
    st.image(draw_boxes(image, plates), caption=f"{len(plates)} plate(s) found")
    if not plates:
        st.info("No plate found in this image.")
        return
    columns = st.columns(min(len(plates), 4))
    for number, plate in enumerate(plates, start=1):
        with columns[(number - 1) % len(columns)]:
            st.image(image.crop(tuple(round(v) for v in plate["box"])))
            st.caption(f"Plate {number}, confidence {plate['det_conf']:.2f}")


def records_tab() -> None:
    st.caption("Example records from stub data, covering each kind of plate the decoder handles.")
    show_records(api("GET", "/records"), "anpr_records.csv")


def decode_tab() -> None:
    st.caption("Fixes look-alike characters by position, then looks up state and RTO district.")
    text = st.text_input("Plate text", value="T5 O9 AB 1234", max_chars=32)
    if not text.strip():
        return
    result = api("POST", "/decode", json={"text": text})
    if result["kind"] == "unrecognised":
        st.warning(f"Unrecognised: {result['notes']}")
        return
    left, middle, right = st.columns(3)
    left.metric("Plate", result["plate_text"])
    middle.metric("State", result["state"] or "Bharat series")
    right.metric("RTO district", result["rto_district"] or "Not known")
    details = [
        f"RTO office: {result['rto_office']}" if result["rto_office"] else "",
        f"Status: {result['rto_status']}" if result["rto_status"] else "",
        f"Characters corrected: {result['corrections']}",
        result["notes"],
    ]
    st.caption(" · ".join(d for d in details if d))


def main() -> None:
    st.set_page_config(page_title="ANPR India", page_icon=":car:", layout="wide")
    st.title("ANPR India")
    video, detect, records, decode = st.tabs(
        ["Process video", "Detect plates in an image", "Example records", "Decode plate text"]
    )
    with video:
        video_tab()
    with detect:
        detect_tab()
    with records:
        records_tab()
    with decode:
        decode_tab()


main()
