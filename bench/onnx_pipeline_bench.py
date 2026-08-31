"""
Benchmark: detection time, per-face embedding time, and total inference-loop
time for the ONNX detector backend (config.INFERENCE_BACKEND == "onnx",
yolov8l-face-lindevs.onnx via detector.ONNXFaceDetector) against a real
video, decoupled from the live camera/Qt pipeline so it can run headless.

This is a FRESH baseline, not a comparison. No prior yolov10n / yolov10l /
yolov8m timing run (nor the "crowded test video" it would have used) exists
anywhere in this repo -- checked git history (none), weights/ (empty), and
the filesystem broadly. If those numbers exist somewhere outside this repo,
point ONNX_BENCH_VIDEO at the same footage and re-run; until then treat
this output as the first measurement of this specific pipeline, not as
evidence it beats or loses to anything else.

Run with:  python bench/onnx_pipeline_bench.py [video_path]
Default video_path is ONNX_BENCH_VIDEO below (the fairground clip picked
for having a dense, sharp, non-overhead crowd -- see conversation).
"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402

config.INFERENCE_BACKEND = "onnx"

from detector import ONNXFaceDetector  # noqa: E402
from matcher import FaceMatcher  # noqa: E402
from recognizer import FaceRecognizer  # noqa: E402

ONNX_BENCH_VIDEO = os.environ.get(
    "ONNX_BENCH_VIDEO",
    r"C:\Users\LENOVO\Downloads\2402-158039828.mp4",
)
MAX_FRAMES = int(os.environ.get("ONNX_BENCH_MAX_FRAMES", "150"))
WARMUP_FRAMES = 3


def _percentile(sorted_vals, pct: float) -> float:
    if not sorted_vals:
        return float("nan")
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * pct))
    return sorted_vals[idx]


def main() -> int:
    video_path = sys.argv[1] if len(sys.argv) > 1 else ONNX_BENCH_VIDEO
    if not os.path.isfile(video_path):
        print(f"Video not found: {video_path}")
        print("Pass a path as argv[1] or set ONNX_BENCH_VIDEO.")
        return 1

    print(f"Loading models (INFERENCE_BACKEND={config.INFERENCE_BACKEND}) ...")
    detector = ONNXFaceDetector()
    recognizer = FaceRecognizer()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Failed to open video: {video_path}")
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(
        f"Video: {video_path}\n"
        f"  {width}x{height} @ {fps:.1f}fps, {total_frames} frames "
        f"(benchmarking up to {MAX_FRAMES} frames after {WARMUP_FRAMES} warm-up)"
    )

    detect_times_ms = []
    embed_times_per_face_ms = []
    total_loop_times_ms = []
    face_counts = []
    embedded_counts = []

    frame_idx = 0
    while frame_idx < WARMUP_FRAMES + MAX_FRAMES:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frame_idx += 1
        is_warmup = frame_idx <= WARMUP_FRAMES

        loop_start = time.perf_counter()

        detect_start = time.perf_counter()
        detections = detector.detect(frame)
        detect_ms = (time.perf_counter() - detect_start) * 1000.0

        embed_count = 0
        embed_total_ms = 0.0
        for det in detections:
            if det.confidence < config.MIN_DETECTION_CONFIDENCE_FOR_MATCH:
                continue
            if FaceMatcher.is_crop_too_small(det.box):
                continue
            embed_start = time.perf_counter()
            recognizer.get_embedding(frame, det.box)
            embed_total_ms += (time.perf_counter() - embed_start) * 1000.0
            embed_count += 1

        loop_ms = (time.perf_counter() - loop_start) * 1000.0

        if not is_warmup:
            detect_times_ms.append(detect_ms)
            total_loop_times_ms.append(loop_ms)
            face_counts.append(len(detections))
            embedded_counts.append(embed_count)
            if embed_count > 0:
                embed_times_per_face_ms.append(embed_total_ms / embed_count)

    cap.release()

    n = len(detect_times_ms)
    if n == 0:
        print("No frames benchmarked (video too short or unreadable after warm-up).")
        return 1

    detect_times_ms.sort()
    total_loop_times_ms.sort()
    embed_times_per_face_ms.sort()

    print(f"\n--- Results over {n} frames (excluding {WARMUP_FRAMES} warm-up frames) ---")
    print(
        f"Detection time (ms/frame):   "
        f"mean={sum(detect_times_ms)/n:.1f}  "
        f"p50={_percentile(detect_times_ms, 0.50):.1f}  "
        f"p95={_percentile(detect_times_ms, 0.95):.1f}  "
        f"max={detect_times_ms[-1]:.1f}"
    )
    if embed_times_per_face_ms:
        m = len(embed_times_per_face_ms)
        print(
            f"Embedding time (ms/face):    "
            f"mean={sum(embed_times_per_face_ms)/m:.1f}  "
            f"p50={_percentile(embed_times_per_face_ms, 0.50):.1f}  "
            f"p95={_percentile(embed_times_per_face_ms, 0.95):.1f}  "
            f"max={embed_times_per_face_ms[-1]:.1f}  (n={m} frames with >=1 embedded face)"
        )
    else:
        print("Embedding time (ms/face):    no frames had an embeddable face")
    print(
        f"Total inference-loop time (ms/frame): "
        f"mean={sum(total_loop_times_ms)/n:.1f}  "
        f"p50={_percentile(total_loop_times_ms, 0.50):.1f}  "
        f"p95={_percentile(total_loop_times_ms, 0.95):.1f}  "
        f"max={total_loop_times_ms[-1]:.1f}"
    )
    print(
        f"Faces detected/frame: mean={sum(face_counts)/n:.1f}  max={max(face_counts)}  "
        f"| Faces embedded/frame: mean={sum(embedded_counts)/n:.1f}  max={max(embedded_counts)}"
    )
    achievable_fps = 1000.0 / (sum(total_loop_times_ms) / n)
    print(f"Achievable throughput (detector + embedding, no display/UI overhead): {achievable_fps:.1f} fps")

    return 0


if __name__ == "__main__":
    sys.exit(main())
