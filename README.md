# yolo-10-nd-ada

A modular, CPU-first face detection and recognition desktop application for
Windows. YOLOv8/YOLOv10 face detection is paired with a CVLFace
(AdaFace/ArcFace) embedding engine inside a PyQt5 UI, with local SQLite
identity storage, threshold-tunable matching, and an unknown-visitor
re-identification system layered on top.

Built and tuned against CPU-only, integrated-graphics laptop hardware
(Intel Iris Xe class) rather than assuming a discrete GPU is available.

## Features

- **Live camera or video-file input**, run through the same detect → embed →
  match → display pipeline (video files are detection-only; see
  [Video-file test mode](#video-file-test-mode)).
- **Two detector backends**, selectable without touching the pipeline code:
  Ultralytics (`.pt` checkpoints, YOLOv8/YOLOv10) or ONNX Runtime
  (`CPUExecutionProvider`, `yolov8*-face.onnx`) — see
  [Detector backend](#detector-backend-torch-vs-onnx-runtime).
- **Multi-shot enrollment**: averages several quality-gated frames per
  identity into one embedding rather than trusting a single frame.
- **Runtime-adjustable match threshold** via a slider in the UI, plus a
  scrolling, timestamped activity log of every match/no-match event.
- **Unknown-visitor re-identification**: unmatched faces are tracked in a
  separate gallery (`visitor_store.py` / `visitor_matcher.py`) so a
  returning stranger is recognized as "seen before" without being enrolled
  as a named identity — reviewable and manageable from the Visitors panel.
- **Opt-in auto-registration** of persisting unknown visitors into the named
  identity gallery (`config.AUTO_REGISTER_UNKNOWN_VISITORS`, off by default;
  always shown with a persistent on-screen indicator when enabled).
- **SQLite-only storage** for enrolled embeddings — no pickle files. Vectors
  are stored as raw float32 blobs, so the database has no deserialization
  code-execution surface and stays portable across Python versions.
- **Decoupled capture/inference threading**: the camera-read loop and the
  detection/recognition loop run as independent `QThread`s joined by a
  single-slot frame mailbox, so a slow inference pass drops stale frames
  instead of accumulating lag (see `rules.md` section 6 for the full
  rationale).

## Architecture

```
main.py            Entry point. Enforces torch-before-PyQt5 import order (Windows).
app.py              PyQt5 MainWindow: video viewport, enrollment panel, threshold
                    slider, activity log, Visitors panel host.
camera_worker.py    CameraWorker (QThread): capture loop + decoupled inference
                    loop. Owns detector/recognizer lifecycle, matching, enrollment,
                    unknown-visitor and auto-register pipelines.
detector.py         YOLODetector (Ultralytics/torch) and ONNXFaceDetector
                    (onnxruntime); create_detector() picks one via config.
recognizer.py       FaceRecognizer: CVLFace (AdaFace/ArcFace) embedding engine
                    (torch only — see the dual-runtime note at the top of the file).
matcher.py          FaceMatcher: crop-size gate, strict-Unknown cosine matching,
                    multi-frame enrollment averaging, for the ONNX-backend pipeline.
database.py         EmbeddingDatabase: SQLite store for named identities.
visitor_store.py    VisitorStore: SQLite store for the unknown-visitor gallery.
visitor_matcher.py  VisitorMatcher: cosine matching against the visitor gallery.
visitor_quality.py  Quality gate deciding whether a crop is trustworthy enough
                    to create/strengthen a visitor template.
visitors_panel.py   PyQt5 widget: unknown-visitor grid, returning-visitor
                    banner, uncertain-sightings review queue.
config.py           Every tunable constant in the application, in one place.
utils.py            PyInstaller-safe resource paths, logging, GPU cleanup.
```

## Requirements

- Windows (the import-order and camera-backend notes below are
  Windows-specific; other platforms are not actively tested).
- Python ≥ 3.13 (see `pyproject.toml`).
- A webcam, or a video file for [test mode](#video-file-test-mode).

## Installation

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins torch/torchvision to a single CPU-only index by
default. **Do not** `pip install` a CUDA build on top of an existing CPU
install (or vice versa) in the same environment — mixing wheels is the
usual cause of `WinError 1114: DLL initialization routine failed` when
torch's `c10.dll` loads. See the comment block at the top of
`requirements.txt` for the CUDA-alternative install steps if you have a GPU
you want to opt into (`YOLO_DEVICE=cuda:0`, `RECOGNIZER_DEVICE=cuda:0`).

## Running

```powershell
python main.py
```

`main.py` imports `torch` before `PyQt5` deliberately (see the module
docstring) and reports a failed torch import through a `QMessageBox`
instead of a raw traceback. Do not reorder these imports.

## Model weights

### Detection

`config.YOLO_MODEL_PATH` defaults to `weights/yolov8m-face.pt` (relative to
the project root). Point it at any face-tuned YOLOv8 or YOLOv10 checkpoint
(both are supported interchangeably — see `detector.YOLODetector`) to enable
real face detection; without it the app falls back to the stock COCO
`yolov10n.pt` weights (person-class only, meaningfully worse recognition
accuracy — a startup log warning makes this fallback impossible to miss).

To train your own face-tuned checkpoint, see [training/](training/) —
`train_yolov10_face.ipynb` fine-tunes YOLOv10 on WIDER FACE and exports to
`training/output/yolov10n-face.pt`, ready to copy into `weights/`.

### Recognition

`config.RECOGNIZER_BACKEND` names a CVLFace checkpoint on the Hugging Face
Hub (default `minchul/cvlface_adaface_ir50_ms1mv2`), downloaded and cached
on first use. Set `config.RECOGNIZER_LOCAL_WEIGHTS` to a local `.pt`/`.pth`
checkpoint to skip the network entirely.

## Detector backend: torch vs. ONNX Runtime

`config.INFERENCE_BACKEND` (env `INFERENCE_BACKEND`, default `"torch"`)
selects which engine `detector.create_detector()` returns — this is what
`camera_worker.py` actually calls at startup, so the choice applies to the
live application, not just a standalone script:

| | `"torch"` (default) | `"onnx"` |
|---|---|---|
| Engine | `detector.YOLODetector` | `detector.ONNXFaceDetector` |
| Runtime | Ultralytics | `onnxruntime`, `CPUExecutionProvider` only |
| Checkpoint | `config.YOLO_MODEL_PATH` (`.pt`) | `config.ONNX_DETECTOR_MODEL_PATH` (`.onnx`, default `yolov8l-face-lindevs.onnx` in the project root) |

Both backends implement the identical `.detect(frame) -> List[Detection]`
contract, so nothing outside `detector.py` branches on which one is active.
`recognizer.py` (CVLFace) is **unaffected by this flag either way** — it
always runs on torch; see the dual-runtime note at the top of that file for
why the embedder wasn't also moved to ONNX.

Switch backends without any code changes:

```powershell
$env:INFERENCE_BACKEND = "onnx"
python main.py
```

### CPU thread budgeting

Relevant only when `INFERENCE_BACKEND=onnx`: OpenCV and ONNX Runtime both
default to claiming every logical core, which causes contention rather than
speedup. `ONNXFaceDetector` reserves `config.CV2_RESERVED_THREADS` cores for
OpenCV/Qt via `cv2.setNumThreads()` and gives the remainder to ORT's
`intra_op_num_threads`; the resolved split is logged at startup, e.g.:

```
ONNXFaceDetector ready: model='...\yolov8l-face-lindevs.onnx' providers=['CPUExecutionProvider'] |
thread budget: cpu_count=8 cv2_threads=2 ort_intra_op_threads=6 ort_inter_op_threads=1
```

### Measured performance — read before deploying the ONNX backend

Measured with `bench/onnx_pipeline_bench.py` on an **i5-1145G7 (4 cores /
8 threads, Iris Xe)** — the target hardware class this project is built
for:

- **Detection** (`yolov8l-face-lindevs.onnx`, 640×640): **~1000–1100 ms/frame
  (≈1 fps)**, even at the empirically-best thread split (1 thread measured
  2210 ms; 6 threads 1088 ms; using all 8 threads was *slower* than
  reserving 2 for OpenCV, at 1238 ms).
- **Embedding** (CVLFace IR-50, torch): **~104 ms/face**.

**This is not a real-time result.** `yolov8l-face` is the heaviest
checkpoint in the lindevs/yolov8-face family. Before using the ONNX backend
in production, re-run `bench/onnx_pipeline_bench.py` against
`yolov8n-face.onnx` / `yolov8s-face.onnx` — swapping
`config.ONNX_DETECTOR_MODEL_PATH` is a one-line change, not a rewrite — and
compare. No prior yolov10n/yolov10l/yolov8m benchmark exists in this repo to
compare these numbers against directly; treat the figures above as a fresh
baseline, not a verdict on the torch backend's relative speed.

Separately: `matcher.py`'s crop-size gate
(`config.MATCHER_MIN_CROP_SIZE`, 64px) means a wide or elevated shot with
small/distant faces can show 0 embedded faces even with many detected —
that is the gate working as designed (a 32px crop upsampled ~3.5× to the
112×112 embedding input degrades too much to trust), not a bug.

## Matching

`config.DEFAULT_MATCH_THRESHOLD` (torch pipeline, UI slider range
0.35–0.50) and `config.MATCHER_DEFAULT_THRESHOLD` (ONNX pipeline via
`matcher.py`, default 0.55) are **unvalidated starting points**, not tuned
values. Once real enrollment/match traffic is flowing on your deployment,
plot cosine similarity for known-same-person pairs against
known-different-person pairs and pick the threshold sitting in the valley
between the two distributions.

## Video-file test mode

Load a video file from the UI (`Load Video File...`) to run the exact same
detect → embed → match pipeline against recorded footage, paced at the
file's own reported FPS. This is detection-only: enrollment is disabled for
video sources, and reaching end-of-file stops playback cleanly with no
looping. See `rules.md` section 7 for the full constraints.

## Testing

```powershell
python -m pytest tests/ -v
```

Covers auto-registration, unknown-visitor re-identification, and
`matcher.py`'s crop-size gate / strict-Unknown / averaging logic, all
against temporary SQLite files — never the real `data/embeddings.db`.

## Benchmarking

```powershell
python bench/visitor_match_bench.py     # gallery scan latency budget (visitor re-id)
python bench/onnx_pipeline_bench.py     # ONNX detector + embedding throughput
```

`bench/onnx_pipeline_bench.py` accepts a video path as `argv[1]` (or
`ONNX_BENCH_VIDEO`); see the module docstring for what it measures and why
its default test clip was chosen.

## Packaging

`utils.get_resource_path()` resolves asset paths (weights, ONNX checkpoints,
the SQLite database, visitor thumbnails) so they work identically running
from source and frozen into a PyInstaller executable (`sys._MEIPASS`). Point
`pyinstaller` at `main.py`.

## Project conventions

`rules.md` documents the hard-won architectural constraints behind this
codebase — threading, path resolution, the capture/inference decoupling
design, and the Windows torch-import-order requirement. Read it before
making structural changes to `camera_worker.py`, `detector.py`, or
`recognizer.py`.
