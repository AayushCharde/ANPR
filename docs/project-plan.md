# Indian number plate recognition: project plan for a team of 3

Dec 19, 2026 · @Ayush Charde

## Summary and assumptions

Three teams build an open-source pipeline in 8 weeks that reads Indian number plates from video and reports the registering state and RTO district for each vehicle. A fine-tuned YOLO model finds the plate, a tracker follows it across frames, a plate OCR model reads it, and a lookup table turns the first four characters into state and district.

The state and district come from the plate text, not from a separate vision model. `TS 09 AB 1234` decodes as Telangana, Hyderabad Central because `TS` is the state code and `09` is the RTO code. This makes OCR accuracy on the first four characters the number that matters most.

Three things were not specified, so this plan assumes:

| Open point | Assumption used here |
| --- | --- |
| Input and deployment | Recorded video and images first, then one live RTSP or webcam stream as the final demo. Runs on a single consumer GPU, with a CPU fallback through ONNX. |
| Timeline | 8 weeks, about 8 to 10 hours per person per week. |
| Team skills | One person strongest in CV and model training, one comfortable with Python and data work, one comfortable with backend, Docker and GitHub Actions. |

This is a personal, non-commercial project published on GitHub with CI/CD. Everything is open source and nothing in it is paid: no paid tools, no paid hosting, no commercial licences. The plan favours reproducibility, measured results and a clean repository over scale.

## Scope

Version 1 reads standard Indian private and commercial plates from daytime video and returns one result per vehicle.

| In scope for v1 | Out of scope for v1 |
| --- | --- |
| Standard plates in the `SS DD LL NNNN` format, single-line and two-line | Owner or vehicle lookup against Vahan or any other registry |
| Cars, bikes, autos, trucks and buses | Night and heavy-rain footage (stretch goal) |
| One input at a time: an uploaded video file or one camera stream | Multi-camera tracking and re-identification |
| State and RTO district from the plate text | Speed estimation, violation detection, vehicle make or colour |
| BH-series plates detected and labelled as Bharat series, with no state | Military, diplomatic and temporary plates |

Video upload is the main way to test the system. A user uploads a video in the dashboard, the API processes it as a background job, and the dashboard shows the annotated video with the results table and a CSV export. Uploads are capped at 200 MB and the file is deleted once processing finishes.

The output for each tracked vehicle is one JSON record: plate text, confidence, state, RTO district, track ID, first-seen and last-seen timestamps, and the best plate crop.

Number plates count as personal data once linked to a person. The public repository holds no raw footage of other people’s vehicles; sample media is either self-recorded with consent or has plates outside the demo vehicle blurred.

## Pipeline architecture

Each frame passes through seven stages, and only the last frame of a track produces an output record.

1. **Ingest.** Read an uploaded video file or an RTSP stream with OpenCV or PyAV and process every 2nd or 3rd frame.
2. **Detect plates.** A YOLO26s model fine-tuned on one class, `plate`, at 960 to 1280 px input so distant plates stay readable.
3. **Track.** ByteTrack, through the Ultralytics `track` mode, gives each plate a persistent ID so one vehicle is counted once.
4. **Crop and clean.** Pad the box by about 10 px so edge characters are not cut, then deskew. Discard crops that are too small or too blurred, using plate height in pixels and Laplacian variance.
5. **Read.** A plate OCR model returns text and a confidence for each character. Two-line plates are read as a single sequence.
6. **Vote and correct.** Combine all reads for one track with a confidence-weighted vote per character position. Then apply the plate grammar: positions 1 to 2 are letters, 3 to 4 digits, the last 4 digits. Swap look-alikes by position (`O`/`0`, `I`/`1`, `B`/`8`, `S`/`5`, `Z`/`2`).
7. **Decode and store.** Look up state and RTO district, write the record to the database, and expose it through the API and dashboard.

Three design choices carry most of the accuracy:

- **Voting across frames beats any single read.** A vehicle is seen for 10 to 50 frames; per-character voting removes most one-off OCR errors.
- **The grammar check protects the state code.** A plate read as `T5 O9` becomes `TS 09` because the positions fix which characters are legal.
- **Two-line plates need explicit attention.** The largest public Indian dataset reports that a standard single-line recogniser reached only 75.6% character accuracy, mainly because of two-row plates ([Tanwar et al.](https://arxiv.org/pdf/2111.06054)).

Stretch version: add a COCO-pretrained vehicle detector, track vehicles instead of plates, and attach each plate to its vehicle. Vehicle boxes are larger and track more stably than plates.

## State and district decoding

Decoding is a lookup on the first four characters, backed by a versioned CSV of RTO codes that the team builds and tests like code.

The lookup table has one row per RTO code with these columns: `state_code`, `rto_code`, `state_name`, `rto_office`, `district`, `status` (current or legacy), `notes`. The starting source is the Wikipedia [list of RTO districts in India](https://en.wikipedia.org/wiki/List_of_Regional_Transport_Office_districts_in_India), scraped once and then corrected by hand against state transport sites.

The decoder handles these cases:

| Case | Example | Decoder behaviour |
| --- | --- | --- |
| Standard plate | `MH 12 AB 1234` | State from letters 1 to 2, RTO from digits 3 to 4 |
| Renamed state code | `TS 09` and `TG 09` | Both map to Telangana. New registrations switched from TS to TG in March 2024, and TS plates stay on the road ([The Hindu](https://www.inkl.com/news/centre-gives-nod-new-number-plates-in-telangana-to-have-tg)). |
| Reorganised state | `AP 09` on an older Hyderabad vehicle | Marked legacy. Vehicles bought before June 2014 in today’s Telangana still carry AP plates ([Telangana Today](https://telanganatoday.com/only-new-vehicles-to-have-tg-number-plates-in-telangana)). |
| Bharat series | `22 BH 1234 AB` | Returned as BH series with no state or district |
| Delhi format | `DL 3C AB 1234` | RTO code is one digit, followed by a vehicle-class letter |
| Unknown code | `XX 99` | Returned as unrecognised, with the raw text kept |

The Bharat series and Delhi formats in this table are written from general knowledge and need checking against an official source before the regexes are final.

“District” here means the district of the registering RTO. It says where the vehicle was registered, not where it is now, and some districts have several RTO codes. The README states this limit plainly.

The standard high-security plate (HSRP) has four parts, which the decoder reads left to right:

| Part | Content | Example | Used for |
| --- | --- | --- | --- |
| 1 | Two-letter state or Union Territory code | `XX` | State |
| 2 | Two-digit regional transport office code | `88` | District |
| 3 | Series code of 1 to 3 characters, set by the RTO | `XY` | Kept in the plate text only |
| 4 | Four-digit number unique to the vehicle | `8888` | Kept in the plate text only |

The left edge of the plate also carries a holographic Ashoka Chakra, the blue `IND` country code and a small laser-etched serial number. These are not part of the registration number, so the detector crop keeps them but the OCR output must exclude them. `IND` read as plate text is a known failure to test for.

## Datasets

Public Indian plate datasets are enough to train the detector; the OCR model and the final test set need data the team labels itself.

| Dataset | Size and labels | Use | Watch for |
| --- | --- | --- | --- |
| [Indian Licence Plate Dataset in the wild](https://arxiv.org/pdf/2111.06054) | 16,192 images, 21,683 plates, 4 corner points per plate and per-character labels, from 10 states | Detector training, OCR training, deskew | No licence stated in the paper; the GitHub link printed in the paper appears to contain a typo |
| [NPDS, Mendeley Data](https://data.mendeley.com/datasets/sxrnr7hwtk/1) | 19,309 images, plate boxes in COCO format, CC BY 4.0 | Detector training | Includes augmented copies; split by source image to avoid leakage between train and test |
| [Indian License Plate Recognition Dataset, IEEE DataPort](https://ieee-dataport.org/documents/indian-license-plate-recognition-dataset-yolo-ocr) | YOLO-format plate boxes plus cropped character images, with hand-painted and obstructed plates | Hard-case detection and character data | Use only if it downloads free without a subscription; otherwise leave it out |
| Team-collected set | 500 to 800 frames from self-recorded video, covering at least 8 state codes | Held-out test set only, never trained on | Needs manual plate text labels; about 2 person-days |
| Synthetic plates | 20,000 or more rendered plates covering every state and RTO code | OCR fine-tuning, to balance rare state codes | Must be mixed with real crops or the model overfits to clean fonts |

Two data rules apply from week 1:

- **The test set is frozen before any training starts.** It comes from the team’s own footage so no public dataset image can leak into it.
- **State coverage is tracked.** Public data is concentrated in a few states, so a model can look accurate while failing on rare codes. Synthetic plates fill the gap for OCR.

Dataset versions are tracked with DVC so that every reported number can be tied to an exact data snapshot.

## Chosen model and training data

The detector is YOLO26, started from free pretrained plate weights and fine-tuned on the NPDS Indian dataset. Everything in this section is free to download.

**Pretrained plate weights**

| Model | Architecture | Licence | Reported result | Role in this project |
| --- | --- | --- | --- | --- |
| [ishaqinu/yolo26n-license-plate-detection](https://huggingface.co/ishaqinu/yolo26n-license-plate-detection) | YOLO26n, `.pt` and `.onnx` | AGPL-3.0 | mAP50 0.964, recall 0.959 on its own test split at 640 px | **Starting weights** for the week-2 baseline and for fine-tuning |
| [Ultralytics YOLO26](https://huggingface.co/Ultralytics/YOLO26) `yolo26s.pt` | YOLO26s, COCO-pretrained | AGPL-3.0 | 48.6 mAP on COCO, no plate training | Starting weights for the larger model; no free YOLO26s plate weights were found |
| [open-image-models](https://github.com/ankandrew/open-image-models) | YOLOv9, ONNX only | MIT | mAP50 0.966 for the `s-608` model | Comparison baseline only; not YOLO26 |
| [bola23/trafficvision-plate-yolo26n](https://huggingface.co/bola23/trafficvision-plate-yolo26n) | YOLO26n | Non-commercial research, under review | mAP50 0.961 | Not used; licence is unclear |

The chosen plate weights were trained on a global dataset. Their model card says accuracy is not established for Indian plates and drops on two-line plates, so fine-tuning on Indian data is required, not optional.

**Fine-tuning data**

| Dataset | Licence | Decision |
| --- | --- | --- |
| [NPDS, Mendeley Data](https://data.mendeley.com/datasets/sxrnr7hwtk/1): 19,309 Indian images, COCO boxes | CC BY 4.0 | **Primary detector training set.** Clear open licence; convert COCO to YOLO format |
| [Indian Licence Plate Dataset in the wild](https://arxiv.org/pdf/2111.06054): 16,192 images with corner points and character labels | Not stated | Second training source and the main source of OCR crops; trained on locally, never redistributed |
| [DataCluster Indian number plates, free sample](https://huggingface.co/datasets/Dataclusterlabspvtltd/indian-number-plates-dataset): about 200 images with plate text | CC BY-NC-ND 4.0 | Extra evaluation set only; the full 15,000-image set is paid and is not used |
| Team-recorded footage | Own | Frozen test set |

**Training commands**

```bash
pip install "ultralytics==8.4.155" huggingface_hub

# 1. Baseline: score the pretrained plate weights on the frozen test set
hf download ishaqinu/yolo26n-license-plate-detection alpr_26n.pt --local-dir weights
yolo detect val model=weights/alpr_26n.pt data=data/test_frozen.yaml imgsz=960

# 2. Fine-tune the plate weights on Indian data
yolo detect train model=weights/alpr_26n.pt data=data/npds.yaml imgsz=960 epochs=80 batch=16 patience=15

# 3. Larger model, from COCO weights
yolo detect train model=yolo26s.pt data=data/npds.yaml imgsz=960 epochs=100 batch=16
```

The Ultralytics version is the one pinned on the plate model card. Epochs, batch size and image size are starting values to tune; a free Colab or Kaggle GPU is enough for the `n` model.

## Tech stack

The stack is Python end to end, with ONNX as the deployment format so the demo runs on a laptop CPU as well as a GPU.

| Layer | Choice | Why |
| --- | --- | --- |
| Plate detection | [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26) `s`, with `n` as the CPU option | Current Ultralytics release (January 2026); the `s` model lists 48.6 mAP on COCO at 9.5M parameters, and its training recipe targets small objects |
| Tracking | ByteTrack via Ultralytics, with [Supervision](https://github.com/roboflow/supervision) for annotation and zones | No extra model to train |
| OCR | [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) `cct-s-v2-global-model`, fine-tuned on Indian crops | MIT licence, ONNX runtime, supports fine-tuning on a custom plate dataset |
| OCR fallback | PaddleOCR, as the comparison baseline | Shows in the README how much the specialised model gains |
| Decoding | Plain Python module plus the RTO CSV | Fully unit-testable, no model involved |
| Training and tracking | PyTorch, MLflow for runs, DVC for data | Reproducible experiments |
| Labelling | Label Studio or CVAT | Free and self-hosted |
| Serving | FastAPI, ONNX Runtime, SQLite for v1 | Small footprint; Postgres only if needed |
| Dashboard | Streamlit | Fastest route to a live video view with a results table |
| Packaging | Docker and docker-compose, `uv` for dependencies | One-command run for anyone cloning the repository |
| CI/CD | GitHub Actions, GitHub Container Registry, Hugging Face Spaces for the public demo | Free for public repositories |
| Code quality | Ruff, mypy, pytest, pre-commit | Enforced in CI |

The repository is published under AGPL-3.0. Ultralytics code and models are AGPL-3.0, which is free for a fully public project, so no Ultralytics Enterprise Licence is needed.

Every library and model in the stack is open source and free to use. GitHub, Hugging Face Spaces, Colab and Kaggle are hosted services used only on their free tiers; they cost nothing but are not themselves open-source software. Trained weights, the RTO table, the synthetic plate generator and all training code are published with the repository.

The fast-plate-ocr page does not say whether its global models cover Indian or two-line plates, so week 2 measures the pretrained model on the frozen test set before any fine-tuning.

## Three teams

The work is split into three teams, each owning one layer of the pipeline end to end. The layers meet at two fixed interfaces agreed in week 1. A team can be one person or several.

| Team | Owns | Work packages | Hands over |
| --- | --- | --- | --- |
| Team 1: Vision | Finding and following plates in video | Merge public datasets into YOLO format; fine-tune YOLO26 `n` and `s`; tune ByteTrack on video; crop quality filter and deskew; ONNX export, speed profiling and RTSP input | Plate crops with track IDs; detector weights; detection and tracking metrics; model card |
| Team 2: Recognition and data | Turning a plate crop into text, state and district | Record, label and freeze the test set; synthetic plate generator; OCR baseline and fine-tune; per-track voting and format correction; RTO table and decoder with unit tests | Per-vehicle JSON record; OCR weights; RTO CSV; dataset card |
| Team 3: Platform and MLOps | Everything around the models | Repository, pre-commit and CI; evaluation CLI and accuracy regression gate; FastAPI service with SQLite and a video upload endpoint; Streamlit dashboard with video upload, built from the prototype; Docker, releases, hosted demo and README | Running app; container image; CI/CD pipelines; v1.0.0 release |

The two interfaces:

- **Detector to recogniser:** a list of `(track_id, frame_no, plate_crop, box, det_conf)`.
- **Recogniser to platform:** the per-vehicle JSON record described under Scope.

With these fixed, Team 3 builds the API and dashboard against stub data from week 1, and no team waits on a trained model.

Shared duties: every pull request needs one review from a different team, and all three teams label data in weeks 1 and 2, since labelling is the largest single task.

## Timeline

The 8 weeks run in four phases: baseline by week 2, trained models by week 4, a working end-to-end system by week 6, and a public release in week 8.

| Week | Team 1: Vision | Team 2: Recognition and data | Team 3: Platform and MLOps | Milestone |
| --- | --- | --- | --- | --- |
| 1 | Download and merge public datasets; convert to YOLO format | Record team footage; define labelling guide; start RTO CSV | Create repository, pre-commit, CI lint and test jobs, Docker skeleton | Interfaces agreed; CI green on an empty pipeline |
| 2 | Score the pretrained YOLO26n plate weights on the test set, then fine-tune them on NPDS | Label and freeze test set; measure pretrained OCR on it | FastAPI and Streamlit on stub data; MLflow and DVC set up | **Baseline numbers published in the README** |
| 3 | Train YOLO26s at 960 px; error analysis on small and angled plates | Build synthetic plate generator; prepare OCR training crops | Evaluation script as a CLI; CI runs it on a 50-image smoke set |  |
| 4 | Add ByteTrack; tune thresholds on video; export ONNX | Fine-tune OCR on real plus synthetic crops | Model registry flow: weights released as GitHub release assets | **Trained detector and OCR meet week-4 targets** |
| 5 | Crop quality filter and deskew | Per-track voting and grammar correction; decoder with full unit tests | Wire real models into the API; video upload endpoint with a background job; SQLite storage; result endpoints |  |
| 6 | Speed profiling; frame skipping; CPU path | Error analysis by state code; fix RTO table gaps | Dashboard with video upload, annotated playback, track overlays and results table | **End-to-end demo on recorded video** |
| 7 | RTSP or webcam input; hard-case retraining round | Second OCR round on failure cases | CD: build and push image on tag, deploy demo to Hugging Face Spaces; accuracy regression gate in CI | Live stream demo works |
| 8 | Final metrics run; model card | Dataset card; decoder documentation | README, architecture diagram, demo GIF, v1.0.0 release | **Public v1.0.0 release** |

Week 2 is the checkpoint that matters most. If the pretrained OCR model already reads Indian plates well, weeks 3 and 4 shift effort from OCR training to hard cases. If it reads them poorly, the synthetic generator becomes the priority.

## Repository and CI/CD

One repository holds everything, with model weights and datasets kept out of git and pulled through DVC or release assets.

```text
anpr-india/
  src/anpr/
    detect/        # YOLO wrapper, ONNX inference
    track/         # tracker config, track state
    ocr/           # recogniser, voting, grammar correction
    decode/        # RTO lookup, plate formats
    pipeline.py    # glues the stages together
    api/           # FastAPI app
  app/             # Streamlit dashboard
  data/            # DVC pointers only; rto_codes.csv is committed
  training/        # detector and OCR training scripts, configs
  eval/            # evaluation CLI, smoke set of 50 images
  tests/           # unit and integration tests
  docker/          # Dockerfile, compose file
  .github/workflows/
  docs/            # architecture, model card, dataset card
```

Four GitHub Actions workflows cover the lifecycle:

| Workflow | Trigger | What it does |
| --- | --- | --- |
| `ci.yml` | Every pull request | Ruff, mypy, pytest with coverage; decoder tests must pass for every row of the RTO CSV |
| `eval.yml` | Pull requests touching models, OCR or pipeline code | Runs the pipeline on the 50-image smoke set on CPU and fails if plate accuracy drops more than 2 points below the stored baseline |
| `docker.yml` | Push to `main` | Builds the image and pushes it to GitHub Container Registry |
| `release.yml` | Version tag | Attaches ONNX weights to a GitHub release, publishes the tagged image, deploys the demo to Hugging Face Spaces |

Branch rules: `main` is protected, changes arrive through pull requests with one approval, and commits follow Conventional Commits so the changelog is generated.

Training does not run in CI. GitHub’s free runners have no GPU, so training runs locally or on Colab or Kaggle, logs to MLflow, and CI checks only the exported model.

## Evaluation targets

The headline metric is end-to-end state and district accuracy per vehicle on the team’s frozen test set. The targets below are proposed starting goals, to be revised after the week-2 baseline.

| Metric | What it measures | Week-4 target | Release target |
| --- | --- | --- | --- |
| Plate detection mAP@50 | Detector alone | 0.93 | 0.97 |
| Plate detection recall | Plates not missed | 0.90 | 0.95 |
| Character accuracy | OCR alone, on cropped plates | 92% | 97% |
| Full-plate accuracy, single frame | Every character correct in one read | 75% | 88% |
| Full-plate accuracy, per track | After voting and grammar correction | Built in week 5 | 93% |
| State and district accuracy, per track | First four characters correct and decoded | Built in week 5 | 97% |
| Speed on one consumer GPU | Whole pipeline | Profiled in week 6 | 25 FPS at 1080p |
| Speed on laptop CPU with ONNX | Whole pipeline | Profiled in week 6 | 5 FPS |

Every metric is also reported per vehicle type and per state code, because an average hides failures on bikes, two-line plates and rare states.

The README shows a results table for three configurations: pretrained models only, fine-tuned models on single frames, and fine-tuned models with tracking and voting. The difference between rows is the evidence of what each stage contributes.

## Risks and open decisions

The largest risk is OCR on real Indian plates, not detection; detection on this problem is well covered by public data.

| Risk | Effect | Mitigation |
| --- | --- | --- |
| Non-standard, hand-painted and two-line plates | OCR accuracy well below target | Synthetic two-line plates; hard-case retraining in week 7; report accuracy separately for standard HSRP plates |
| Few states in the training data | State accuracy looks high but fails on rare codes | Synthetic plates for every RTO code; per-state reporting |
| Labelling takes longer than planned | Test set too small to trust | All three label in weeks 1 and 2; minimum of 500 frames before any training result is quoted |
| RTO table is wrong or stale | Correct read, wrong district | CSV reviewed by hand for the 5 most common states first; legacy codes marked; unknown codes returned as unrecognised |
| No GPU for one or more team members | Training blocked | Colab or Kaggle for training; ONNX CPU path for everyone else |
| Dataset licence unclear | Cannot redistribute data or weights trained on it | Repository ships download scripts, not data; licence noted per dataset in the dataset card |

Decisions the team needs to make in week 1:

- [ ] Confirm the 8-week timeline and weekly hours per person
- [ ] Assign people to Team 1, Team 2 and Team 3
- [ ] Confirm GPU access for training
- [ ] Add the AGPL-3.0 licence file and state the no-paid-services rule in the README
- [ ] Decide where test footage is recorded and who records it

## Sources

- [Ultralytics YOLO26 documentation](https://docs.ultralytics.com/models/yolo26)
- [fast-plate-ocr repository](https://github.com/ankandrew/fast-plate-ocr)
- [Indian Licence Plate Dataset in the wild, Tanwar et al.](https://arxiv.org/pdf/2111.06054)
- [NPDS Indian Number Plate Dataset, Mendeley Data](https://data.mendeley.com/datasets/sxrnr7hwtk/1)
- [Centre gives nod; TG replaces TS, The Hindu](https://www.inkl.com/news/centre-gives-nod-new-number-plates-in-telangana-to-have-tg)
- [Only new vehicles to have TG number plates, Telangana Today](https://telanganatoday.com/only-new-vehicles-to-have-tg-number-plates-in-telangana)

* [YOLO26n licence plate detector, ishaqinu](https://huggingface.co/ishaqinu/yolo26n-license-plate-detection)
* [TrafficVision plate detector, bola23](https://huggingface.co/bola23/trafficvision-plate-yolo26n)
* [DataCluster Indian number plates sample](https://huggingface.co/datasets/Dataclusterlabspvtltd/indian-number-plates-dataset)
* [open-image-models, PyPI](https://pypi.org/p/open-image-models)

The IEEE DataPort dataset page and the Wikipedia RTO list are linked in the text from search results and were not opened in full.
