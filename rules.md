# Developer Guardrails & Code Quality Rules

When implementing the **YOLOv10 + CVLFace + PyQt5** application, you must strictly follow these engineering rules, architectural constraints, and code quality guidelines:

---

## 1. Architectural & Threading Rules
- **Main Thread Isolation:** Never perform video frame capture, YOLOv10 object/face detection, or CVLFace matrix operations on the PyQt5 main GUI thread. All processing MUST take place inside a dedicated `QThread` (e.g., `CameraWorker`).
- **Signal-Based Communication:** All updates to the UI (video frames, recognition logs, status indicators) MUST be emitted via `pyqtSignal`. Never modify UI widgets directly from worker threads.
- **Frame Drop Strategy:** If processing latency exceeds the camera feed frame rate, drop intermediate frames rather than buffering them. Keep the live preview strictly real-time with zero lag accumulation.

---

## 2. Resource & Path Management Rules
- **PyInstaller Path Resolution:** All external assets (YOLO weights `.pt`, CVLFace checkpoints, configuration files, UI icons) MUST be loaded using a PyInstaller-compatible path resolver (`get_resource_path()` using `sys._MEIPASS`). Hardcoded relative or absolute string paths are strictly forbidden.
- **Explicit Memory Cleanup:** Ensure video capture objects (`cv2.VideoCapture`), GPU CUDA caches (`torch.cuda.empty_cache()`), and threads are explicitly released and stopped when closing the application or stopping the stream.

---

## 3. Computer Vision & ML Pipeline Rules
- **Safe Crop Boundaries:** Bounding box coordinates returned by YOLOv10 MUST be clamped within the frame dimensions `[0, frame_height]` and `[0, frame_width]` prior to cropping to prevent out-of-bounds indexing errors.
- **Null Crop Guards:** Always check if a cropped bounding box region is empty (`crop.size == 0`) before attempting resizing or feeding it into CVLFace tensor conversion.
- **Normalization Consistency:** Face crops MUST be resized to standard $112 \times 112$ pixels and normalized to range $[-1, 1]$ before passing to CVLFace model backbones.
- **Unit Vector Normalization:** Always normalize feature output embeddings using $L_2$ norm (`torch.nn.functional.normalize(embedding, p=2, dim=1)`) before calculating Cosine Similarity via dot products.

---

## 4. UI/UX & Code Quality Rules
- **Modular File Separation:** Do NOT combine all code into a single file. Keep detector logic (`detector.py`), recognition engine (`recognizer.py`), worker threads (`camera_worker.py`), and GUI components (`app.py`) strictly decoupled.
- **Graceful Error Handling:** Wrap webcam initialization, model loading, and file I/O operations in `try-except` blocks. If a camera is disconnected or weight files are missing, display an intuitive PyQt `QMessageBox` error dialog instead of crashing silently.
- **Type Hinting & Documentation:** All function declarations must include Python type hints and concise docstrings explaining input/output signatures.

---

## 5. Windows Import Order (project-specific)
- **torch before PyQt5:** `import torch` MUST be the first import in the process, ahead of any PyQt5 import. On Windows, letting PyQt5 load first can make `torch\lib\c10.dll` fail with `WinError 1114: DLL initialization routine failed`. `main.py` enforces this and reports a failed torch import through a `QMessageBox` rather than a traceback; `app.py` repeats the import at the top of the module so direct execution stays safe. Do not move or defer these imports.
- **Single torch index:** `requirements.txt` pins torch/torchvision to one explicit index (CPU-only by default). Never mix CPU and CUDA wheels, or two different CUDA builds, in one environment -- that is the usual root cause of the DLL failure above.

---

## 6. Capture/Inference Decoupling (project-specific)
- **Never read the camera and run inference on the same loop.** `CameraWorker.run()` is a pure capture loop and `_InferenceWorker.run()` is a pure inference loop; they are joined only by `_FrameSlot`. A single loop cannot drain the driver's queue while inference is running, so the preview drifts further behind reality the longer inference takes. Do not "simplify" these back together.
- **The frame hand-off must stay one-deep.** `_FrameSlot.put()` overwrites any unconsumed frame. Never replace it with a `queue.Queue`, a `deque`, or any structure that can hold more than one frame -- that reintroduces lag accumulation, which the Frame Drop Strategy in section 1 forbids. Frame dropping must be a property of the data structure, not a comment.
- **Do not rely on `CAP_PROP_BUFFERSIZE`.** Every Windows backend tested here rejects it (`cap.set` returns `False`). It is set as a first line of defence only; the continuous-drain capture loop is the actual fix.
- **Backend choice is measured, not assumed.** `CAP_DSHOW` benchmarked at roughly half the frame rate of `CAP_ANY`/`CAP_MSMF` on this hardware, so `config.CAMERA_BACKEND` defaults to `"auto"`. Re-measure before changing the default; never hardcode a platform-specific backend.
- **Device fallback is never silent.** `CameraWorker._log_device_resolution()` logs whether `YOLO_DEVICE` and `RECOGNIZER_DEVICE` resolved to CUDA or fell back to CPU. Keep that logging when touching model construction.

---

## 7. Video-File Test Mode (project-specific)
- **One source at a time.** `CameraWorker` takes either a `camera_index` or a `video_path`, never both, and `MainWindow._start_worker()` refuses to start a second worker while one exists. Switching sources requires clicking Stop first -- never open a new capture while another is live.
- **One pipeline, not two.** A video source reuses the exact same detect -> embed -> match -> `frame_ready`/`detection_event` path as the camera. Only the source, the pacing and the meaning of a failed read differ. Never fork a parallel pipeline for test footage.
- **Video sources are detection-only.** Enrollment is disabled for video: the UI greys out the panel and `CameraWorker.request_enrollment()` refuses the call. Test footage must never enter the identity gallery.
- **No implicit looping.** Reaching EOF stops capture cleanly and emits the existing `stopped_capture` signal, exactly as clicking Stop does -- no error dialog, no restart. `MainWindow._release_worker()` must be reachable from that path or the finished thread leaks and the next Start is refused.
- **Pace video by its own reported FPS**, not `TARGET_FPS` and not as fast as inference allows, so footage plays at realistic speed. Cameras stay free-running (see section 6) -- sleeping in the camera path would let the driver queue frames and reintroduce lag.
