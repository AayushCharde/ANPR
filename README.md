# ANPR India

Reads Indian number plates from video and reports the registering state and RTO district for each vehicle.

A fine-tuned YOLO model finds the plate, a tracker follows it across frames, a plate OCR model reads it, and a lookup table turns the first four characters into state and district. `TS 09 AB 1234` decodes as Telangana, Hyderabad, because `TS` is the state code and `09` is the RTO code.

The full plan, with scope, datasets, targets and the 8-week timeline, is in [docs/project-plan.md](docs/project-plan.md). Work is tracked in [issues](https://github.com/AayushCharde/ANPR/issues), grouped by team label and weekly milestone.

## Status

Early development. The whole pipeline runs on an uploaded video using pretrained models, but no model has been fine-tuned or measured on Indian plates yet, so expect misreads.

| Stage | State |
| --- | --- |
| 1. Ingest video or stream | Uploaded video files; no live stream yet |
| 2. Detect plates (YOLO26) | Working: vehicles first (COCO YOLO26n), then one plate inside each vehicle (pretrained YOLO26n plate weights) |
| 3. Track (ByteTrack) | Working on vehicles, thresholds not tuned |
| 4. Crop and clean | Padding and a minimum plate height only; no deskew or blur filter |
| 5. Read (fast-plate-ocr) | Working, with the pretrained global model |
| 6. Vote across frames and correct by plate grammar | Working |
| 7. Decode state and RTO district | Working, with a seed RTO table |
| API | Video upload as a background job with SQLite storage and an annotated video, `/detect` on an image, `/decode` on plate text |
| Dashboard | Video upload with annotated playback, results table and CSV export; image detection; decode box |

No accuracy numbers are published yet. Baseline results go here once the frozen test set exists.

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run uvicorn anpr.api.app:app --reload
```

Then open <http://localhost:8000/docs>, or:

```bash
curl -s -X POST localhost:8000/decode -H 'content-type: application/json' -d '{"text": "T5 O9 AB 1234"}'
```

```json
{
  "kind": "standard",
  "raw_text": "T5 O9 AB 1234",
  "plate_text": "TS 09 AB 1234",
  "corrections": 2,
  "state_code": "TS",
  "state": "Telangana",
  "rto_code": "09",
  "rto_office": "Hyderabad Central (Khairatabad)",
  "rto_district": "Hyderabad",
  "rto_status": "legacy",
  "notes": "Replaced by TG for new registrations from March 2024; TS plates remain valid"
}
```

### Plate detection and the dashboard

Detection, tracking and OCR need PyTorch, Ultralytics and fast-plate-ocr, and the dashboard needs Streamlit. Both are optional extras so the decoder and CI stay light.

```bash
uv sync --extra vision --extra ui
uv run uvicorn anpr.api.app:app                 # terminal 1
uv run streamlit run app/dashboard.py           # terminal 2, opens http://localhost:8501
```

Detection is vehicle-first: a COCO-pretrained YOLO26n finds cars, motorcycles, buses and trucks, and the plate detector then looks for one plate inside each vehicle. Plate-like things outside a vehicle, such as signage, are never looked at, boxes that are not plate-shaped are rejected, and each record carries a vehicle type. It costs about four times the compute of plate-only detection on a busy street, COCO has no auto-rickshaw class, and the vehicle type is often wrong. Set `ANPR_DETECTION_MODE=plate` to run the plate detector on the whole frame instead.

The first detection downloads the pretrained plate weights ([ishaqinu/yolo26n-license-plate-detection](https://huggingface.co/ishaqinu/yolo26n-license-plate-detection), AGPL-3.0) into `weights/`, which is not committed. They were trained on a global dataset; their model card says accuracy on Indian and two-line plates is not established. Set `ANPR_DETECTOR_WEIGHTS` to use other weights.

Upload a video of up to 200 MB in the dashboard, or through the API:

```bash
curl -s -X POST localhost:8000/videos -F video=@clip.mp4      # returns a job id
curl -s localhost:8000/jobs/<id>                              # status and progress
curl -s localhost:8000/jobs/<id>/records                      # one record per vehicle
curl -s -o annotated.mp4 localhost:8000/jobs/<id>/video       # video with plate boxes and text
curl -s -X POST localhost:8000/detect -F image=@car.jpg       # plate boxes in one image
```

The video is processed as a background job, one at a time, and the uploaded file is deleted when the job finishes. Jobs, records, plate crops and the annotated video are kept in `var/`, which is not committed. The annotated video is an H.264 MP4 scaled to at most 1280 px wide, with a green box on each decoded plate and an orange box where the text did not match a plate format.

The Docker image does not include the vision extra yet, so `/videos` and `/detect` return 503 there.

### Checking the detector by eye

[notebooks/01_detector_check.ipynb](notebooks/01_detector_check.ipynb) loads the YOLO26 plate model and shows what it finds on the photos in `tests/media/images/` and on frames of a test video. It is a visual check, not an accuracy measurement.

```bash
uv sync --extra vision --group notebook
uv run jupyter lab notebooks/01_detector_check.ipynb
```

With Docker:

```bash
docker compose -f docker/compose.yaml up --build
```

## How decoding works

| Case | Example | Result |
| --- | --- | --- |
| Standard plate | `MH 12 AB 1234` | Maharashtra, Pune |
| Renamed state code | `TS 09`, `TG 09` | Both Telangana; `TS` is marked legacy |
| Reorganised state | `AP 09` | Telangana, Hyderabad, marked legacy |
| Bharat series | `22 BH 1234 AB` | BH series, no state or district |
| Delhi, one-digit RTO | `DL 3C AB 1234` | Delhi, RTO 03 |
| Known state, RTO not in the table | `MH 99 AB 1234` | Maharashtra, no district |
| Low-confidence read | any text read at under 0.5 | Unread, no plate text or state |
| Unknown state code | `XX 99 ZZ 9999` | Unrecognised, raw text kept |

An OCR read whose mean character confidence is below 0.5 does not vote, and a vehicle with no read above that is reported as unread, with no state or district, because a wrong state is worse than no state. The 0.5 is a starting value that still needs tuning on the test set.

Before decoding, look-alike characters are swapped by position (`O`/`0`, `I`/`1`, `B`/`8`, `S`/`5`, `Z`/`2`), so `T5 O9` becomes `TS 09`. All reads of one tracked vehicle are combined first with a confidence-weighted vote per character.

### Limits

- **District means the district of the registering RTO.** It says where the vehicle was registered, not where it is now. Some districts have several RTO codes.
- **The RTO table is a seed.** [data/rto_codes.csv](data/rto_codes.csv) holds about 150 well-known codes written by hand and not yet checked against state transport sites. Every state and Union Territory code is in [data/state_codes.csv](data/state_codes.csv), so the state is decoded even when the RTO code is missing.
- **The Delhi and Bharat series patterns are not yet checked against an official source.**

## Interfaces

The layers meet at two fixed interfaces, defined in [src/anpr/types.py](src/anpr/types.py):

- **Detector to recogniser:** `PlateDetection(track_id, frame_no, plate_crop, box, det_conf)`.
- **Recogniser to platform:** `VehicleRecord`, one JSON record per tracked vehicle with plate text, confidence, state, RTO district, track ID, first-seen and last-seen times, and the best plate crop.

## Repository layout

```text
src/anpr/
  detect/        YOLO26 plate detector
  decode/        plate formats, RTO lookup
  ocr/           per-track voting, grammar correction
  api/           FastAPI app
  video.py       frames in, one record per vehicle out
  annotate.py    writes the annotated video
  pipeline.py    vote, correct and decode one track
  types.py       the two interfaces
app/             Streamlit dashboard
data/            rto_codes.csv, state_codes.csv
tests/           unit and API tests
docker/          Dockerfile, compose file
notebooks/       visual checks of the models
docs/            project plan
```

## Contributing

- Pick an issue, or open one, and get it assigned before starting.
- Branch from `main`; commits follow [Conventional Commits](https://www.conventionalcommits.org/).
- `uv run pre-commit install` once, then Ruff, mypy and pytest run on every commit and in CI.
- Every row of the RTO table is decoded in the test suite, so table edits are tested like code.

## Privacy

Number plates count as personal data once linked to a person. This repository holds no raw footage of other people's vehicles. Sample media is self-recorded with consent or has other plates blurred.

## Licence and cost

AGPL-3.0, see [LICENSE](LICENSE). This is a personal, non-commercial project. Everything in it is open source and nothing is paid: no paid tools, no paid hosting, no commercial licences.
