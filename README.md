# Traffic Violation Detection & Indian ANPR

A local Streamlit dashboard for reviewing uploaded traffic videos, tracking
vehicles, and recording candidate helmetless, triple-riding, wrong-way, and
red-light events. It uses YOLOv8n for default vehicle/person detections,
Ultralytics BoT-SORT IDs, custom helmet/plate weights, a plate-specific
OCR model (`fast-plate-ocr`, with Tesseract as a fallback), SQLite, and local
evidence images.

> **Important:** This is a prototype decision-support system. Detection and OCR
> can be wrong; a human must verify every record before any enforcement action.
> Check applicable Indian privacy, evidence-retention, and traffic-enforcement
> requirements before deployment.

## Requirements

- Windows, Linux, or macOS with Python **3.10, 3.11, or 3.12**.
- A CPU works for inference; a compatible NVIDIA driver/CUDA PyTorch build is
  optional for faster inference. CPU runs use the cached OpenVINO export for
  the base YOLOv8n detector when available, falling back to its `.pt` weights
  if export or loading fails. The custom helmet and plate models run directly
  from their `.pt` weights in PyTorch to avoid incompatible Colab tracing.
- Internet access on first run: the plate OCR model (about 7 MB) is downloaded
  once and cached; later runs work offline.
- Optional: Tesseract OCR with English data, used only if the plate OCR model
  cannot be loaded. On Windows:

  ```powershell
  winget install --id tesseract-ocr.tesseract --exact `
    --location "$env:LOCALAPPDATA\Programs\Tesseract-OCR"
  ```

Python 3.13+ is not included in the tested dependency range because the pinned
PyTorch build may not provide compatible wheels for all platforms.

## Setup

```powershell
cd traffic_violation_anpr
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

In the sidebar, upload an `.mp4`, `.avi`, or `.mov` file, choose the expected
motorcycle direction in the video if you want wrong-way checks, then select
**Start processing**. The app updates the results only when it finds a
candidate violation and updates progress. Images (`.jpg`, `.png`) can also be
uploaded for a single-frame check.

On Windows you can instead double-click `setup_windows.bat` once, then
`run_app.bat` each time you want to start the app.

To run the automated tests: `pytest`.

`yolov8n.pt` is included in the project root (Ultralytics downloads it if it is
missing). Custom weights are read from the project root:

- `helmet_model.pt`: classes `{0: helmet, 1: non-helmet}`. Helmet detections
  use class 0 for head counting, and class 1 for helmetless violations.
- `plate_model.pt`: class `{0: License-Plate}` for plate localization. Plate
  crops are sent to the OCR reader. The vehicle and helmet models use a
  416×416 inference size; the plate detector uses 640×640 with a 0.20
  confidence threshold, on a crop of the vehicle's lower chassis.

The default YOLO COCO model detects common vehicle/person classes and
traffic-light ROIs. Triple-riding counts person detections in a motorcycle's
expanded rider area; this heuristic can miss riders or count nearby people.
Wrong-way checks compare tracked motorcycle movement with the selected
left/right/up/down screen direction. For a single-flow road, choose its normal
direction; the default confidence threshold is 0.25 to favor recall, with more
false positives possible. Wrong-way checks require a mostly stationary camera
and do not detect lane markings or prove a legal violation. Phone videos may
work for vehicle/person detections when the subjects are clear and large enough
in the frame, but camera motion, blur, distance, occlusion, or unusual angles
can reduce accuracy.

Without `helmet_model.pt`, helmetless detection cannot produce detections; the
default COCO model does not classify helmets. The helmet model must include
helmet class 0 and non-helmet class 1. Red-light and stop-line
detection are intended for fixed-camera footage and may be unreliable in
handheld/oblique videos. Without `plate_model.pt`, ANPR checks overlapping
lower-front and lower-rear vehicle regions and OCRs the sharpest buffered
frames for each tracker. OCR runs only when a candidate violation occurs. Every candidate and plate reading requires human review and should not
be treated as an automatic enforcement decision.

## Detection behavior and caveats

- YOLO's persistent BoT-SORT assigns IDs across processed frames and keeps
  missing tracks for up to 120 processed frames to help bridge short occlusions.
  The pipeline also re-associates a motorcycle's ID across brief, spatially
  consistent BoT-SORT ID switches. IDs may still change after longer gaps or
  ambiguous crossings, and are not stable across separate processing runs. A
  `(track ID, violation type)` is recorded at most once per processing session;
  both the in-memory session set and database check are permanent for that
  session, while different violation types remain independent. New tracks
  must be observed in at least four processed frames before they can log
  violations. Two motorcycles can never share one application ID in the same
  frame. Implausibly wide motorcycle boxes are rejected, and recently logged
  motorcycle violations are matched to new IDs by predicted position within
  380 px (or 2.2 times the vehicle width) for up to 240 processed frames. Valid
  normalized plates still provide the existing secondary cooldown check.
  BoT-SORT ReID
  uses native detector embeddings (`model: auto`); the project pins
  Ultralytics 8.3.150, which provides this encoder. On CPU, native ReID uses
  the PyTorch detector rather than the OpenVINO export so its feature hook is
  available.
- Helmetless riding requires class `1` (`non-helmet`) from the custom helmet
  model inside a tracked motorcycle's expanded rider zone, which extends 65%
  of the motorcycle-box height above and 12% beyond each side of the box.
  Helmet inference uses a 0.28 confidence threshold, runs on 2× enlarged,
  contrast-enhanced crops, and batches multiple motorcycles per frame. Each head detection is
  assigned to only one motorcycle, favoring rider-zone overlap and then
  horizontal center distance.
  Head detections are matched to person detections to distinguish the leading
  rider from rear pillions; a pillion violation requires at least two detected
  riders on that motorcycle. The rider zone is clipped to the frame border.
- Person detections use a 0.25 confidence threshold and class-agnostic NMS at
  IoU 0.55. A person counts toward a motorcycle when at least 35% of the person
  box lies inside the motorcycle box padded 15% horizontally and 35% upward;
  overlapping motorcycles compete for each person by distance from the person's
  feet to the motorcycle's bottom-center. Triple-seat riding also counts
  helmeted and unhelmeted head detections in the upper rider area. The larger
  count is used, and
  **Triple-Seat Riding** requires at least three riders in at least three frames
  within a rolling 10-frame window.
- Every violation candidate must persist for two consecutive processed frames
  (a single missed frame is tolerated) before it can be written to the
  database.
- Wrong-way riding is disabled when direction is **Off**. Otherwise it compares
  displacement over an eight-frame window with one global screen direction and
  requires three matching movement votes out of five. It is not lane-aware and
  should only be used with a fixed camera and a single expected traffic
  direction. **Auto (Majority flow)** assumes most vehicles travel the same way;
  on a two-way road choose the direction manually or turn the check off.
- Red-light detection looks for red/green pixels in the best detected traffic
  light ROI. In `Auto`, no signal ROI or ambiguous colors mean `UNKNOWN`; a
  red-light violation is not generated. The override is intended for testing.
- The stop line is horizontal and positioned as a fraction of frame height.
  Vehicles must cross it from above to below while the signal is red.
- Plate localization and OCR are attempted for candidate-violation vehicles,
  not every tracked vehicle. A plate is stored on a record only if it matches
  the Indian format `^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$`; partial or garbled
  reads are discarded and the record is saved without a plate. Plate crops are
  ranked by sharpness from up to 12 recent frames and the three sharpest are
  read by the plate OCR model. That model outputs at most 9 characters while
  Indian plates have 10, so each plate is read in two parts (top/bottom line or
  left/right half) and the parts are merged and checked against the format. If that model cannot load, Tesseract is used
  after 2.5× upscaling and contrast enhancement. If plate localization fails,
  the fallback selects the upper front apron for vehicles moving down-frame
  and the lower rear region for vehicles moving up-frame. A format-valid plate
  can still be wrong (for example one missing character), and OCR confidence is
  not proof of correctness, so every plate needs human verification. Small or
  distant plates (under roughly 100 px wide) are often unreadable. BH-series
  plates are not supported.
- The dashboard detects and tracks every frame by default and shows progress
  and an estimated time remaining. Use **Frame sampling** to sample less often
  for faster processing (which may miss brief events), or adjust the start/end
  times to process a segment of an uploaded video.
- **Fast Mode** refreshes the preview every 15 frames without changing
  detection or tracking frequency. The default 25% top crop excludes sky from
  inference; coordinates are mapped back to the full frame for evidence crops.
  The crop is disabled while automatic red-light detection is on, because
  traffic lights sit in the top of the frame.
- The dashboard processes one video each time **Start processing** is pressed.
  It does not expose a network stream or automatically issue legal challans.

## Training custom models in Google Colab

1. Open `train_custom.ipynb` in Google Colab and select a GPU runtime.
2. Set the Roboflow workspace, project, and version placeholders for both
   datasets. Provide the API key with the `ROBOFLOW_API_KEY` environment
   variable or enter it when prompted. The datasets must be exported in
   Ultralytics YOLO format. Check class names: the helmet dataset must include
   `helmet` and `non-helmet` (class IDs 0 and 1); the plate dataset must
   include a `license_plate` class.
3. Run all cells. The notebook trains separate YOLOv8n models with the
   configured settings, prints both model class dictionaries, and downloads
   `helmet_model.pt`, `plate_model.pt`, and the four training diagnostic plots.
4. Put the downloaded weights in this project's root directory and restart
   the app.

Roboflow requires valid dataset access and a user-provided API key. Do not
commit API keys or private dataset credentials.

## Data and files

- `violations.db`: SQLite log created automatically.
- `evidence/`: annotated full-frame and plate/vehicle-crop JPEGs.
- `tests/`: automated tests (`pytest`).
- `train_custom.ipynb`, `train_colab.ipynb`: Colab notebooks used for training.

Use the **E-Challan Records** tab to search/filter, export the currently
filtered table to CSV, or clear the records and their generated evidence.
Database and evidence files are local to this project directory.

## Known limitations

- Reported accuracy comes from the training datasets' validation split; it has
  not been measured on a large independent test set of real road footage.
- Night, rain, heavy blur, and small or occluded riders reduce accuracy.
- Wrong-way and red-light checks assume a fixed camera; stop-line crossing is
  top-to-bottom only.
- Violations are candidates for human review, not automatic challans.
