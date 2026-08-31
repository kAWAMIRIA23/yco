# Role & Objective
You are a Principal Computer Vision & Systems Engineer. Write a modular, production-ready Python application that integrates **YOLOv10** (for high-speed object/face detection) with **CVLFace** (using AdaFace/ArcFace backbones for high-precision 512-dimensional feature embedding extraction) wrapped inside a modern, responsive **PyQt5** desktop user interface.

---

## Architecture & Requirements

### 1. Detection Engine (`detector.py`)
- Instantiate YOLOv10 using `ultralytics.YOLO("yolov10n.pt")` (or a custom fine-tuned YOLOv10 weight file).
- Process incoming frames off the main thread to extract bounding box coordinates $[x_1, y_1, x_2, y_2]$ and confidence scores.
- Remove Non-Maximum Suppression (NMS) latency bottlenecks by leveraging YOLOv10's native architecture.

### 2. Feature Embedding Engine (`recognizer.py`)
- Load pre-trained CVLFace model weights (e.g., AdaFace or IR101 backbone via Hugging Face/torch.hub).
- Perform standard pre-processing: crop bounding box regions, align faces to standard dimensions ($112 \times 112$ pixels), normalize pixel intensities to $[-1, 1]$, and format tensors to `[1, 3, 112, 112]`.
- Output normalized 512-dimensional feature vectors and implement cosine similarity matching against a target embedding database.

### 3. Asynchronous Worker & UI Threading (`camera_worker.py`)
- Implement a `QThread` pipeline wrapper (`CameraWorker`) to handle video frame capture, detection, crop alignment, and inference sequentially off the main thread.
- Use `pyqtSignal` to emit processed frames and detection event metadata safely back to the PyQt5 GUI thread, maintaining a smooth 60 FPS interface without UI freezing.

### 4. Graphical Interface (`app.py`)
- **Main Viewport:** High-resolution video stream with color-coded bounding boxes and dynamic text labels (Green for verified matches, Red for unverified/unknown).
- **Controls & Panels:** 
  - **Registration / Enrollment Panel:** Input fields to capture and save identity profiles with corresponding 512D embeddings into a local storage file (`embeddings.pkl` or SQLite/Vector DB).
  - **Threshold Adjustment:** Interactive slider to tune the cosine similarity matching threshold dynamically at runtime (default range $0.35 - 0.50$).
  - **Activity Log Feed:** Scrolling timestamped log table highlighting recognition events and system alerts.

### 5. Packaging & Production Readiness
- Include a helper utility for PyInstaller asset resolution:
  ```python
  import sys, os
  def get_resource_path(relative_path):
      if hasattr(sys, '_MEIPASS'):
          return os.path.join(sys._MEIPASS, relative_path)
      return os.path.join(os.path.abspath("."), relative_path)