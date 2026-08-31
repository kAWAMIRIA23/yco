"""
YOLO detection engine (YOLOv8 or YOLOv10 checkpoints).

Ultralytics' `YOLO(...)` wrapper exposes the identical `.predict()` ->
`result.boxes.xyxy/.conf/.cls` + `result.names` API regardless of which
architecture the checkpoint was trained with, which is what lets this class
(and config.YOLO_MODEL_PATH) point at either family without any parsing
changes here -- verified directly against both a yolov10n-face.pt and a
yolov8m-face.pt checkpoint, not assumed.

The two families differ in one behaviourally relevant way, both handled by
simply passing `conf`/`iou` through to `predict()` unconditionally:
  * YOLOv10 (Wang et al., 2024) drops the learned one-to-many head + NMS
    post-processing that YOLOv5-v9/v8 rely on, in favour of a consistent
    dual-assignment head that is one-to-one at inference time. For a genuine
    yolov10*.pt weight, `predict()` already returns de-duplicated boxes, so
    the `iou` argument is a no-op safety net rather than an active filter.
  * YOLOv8 (and v5-v9) still do real NMS at inference, so for those
    checkpoints `iou` (config.YOLO_IOU_THRESHOLD) is an active filter that
    actually suppresses overlapping boxes.
"""
import os
from dataclasses import dataclass
from typing import List, Optional, Set, Union

import cv2
import numpy as np

import config
from utils import setup_logger

logger = setup_logger(__name__)


@dataclass
class Detection:
    box: np.ndarray        # [x1, y1, x2, y2] in pixel coordinates
    confidence: float
    class_id: int
    class_name: str


def _clamp_box(box: np.ndarray, frame_shape: tuple) -> np.ndarray:
    """
    Clamp an [x1, y1, x2, y2] box to the frame's bounds.

    Args:
        box: Decoded box in pixel coordinates, shape (4,).
        frame_shape: The source frame's `.shape` tuple (H, W, C).

    Returns:
        A new float32 (4,) array with x in [0, width] and y in [0, height].
        Letterbox/resize round-off in the model head can push coordinates a
        pixel or two outside the frame; clamping here means every consumer
        (recognizer crops, UI rectangles) gets in-bounds boxes rather than
        each having to defend itself. Shared by YOLODetector and
        ONNXFaceDetector so both backends clamp identically.
    """
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = box.astype(np.float32)
    return np.array(
        [
            float(np.clip(x1, 0, width)),
            float(np.clip(y1, 0, height)),
            float(np.clip(x2, 0, width)),
            float(np.clip(y2, 0, height)),
        ],
        dtype=np.float32,
    )


class YOLODetector:
    """Thin, thread-safe wrapper around an Ultralytics YOLO model (v8 or v10 checkpoint)."""

    def __init__(
        self,
        model_path: str = config.YOLO_MODEL_PATH,
        device: str = config.YOLO_DEVICE,
        conf_threshold: float = config.YOLO_CONF_THRESHOLD,
        iou_threshold: float = config.YOLO_IOU_THRESHOLD,
        img_size: int = config.YOLO_IMG_SIZE,
    ) -> None:
        """
        Load a YOLOv8 or YOLOv10 checkpoint onto `device`.

        Args:
            model_path: Preferred (face-tuned) checkpoint path.
            device: "cuda:N" or "cpu"; downgraded to CPU if CUDA is absent.
            conf_threshold: Minimum detection confidence to keep a box.
            iou_threshold: Passed through to Ultralytics. A no-op for genuine
                NMS-free YOLOv10 weights; an active NMS filter for YOLOv8 (and
                other pre-v10) weights.
            img_size: Square inference resolution.

        Raises:
            Exception: Propagated from Ultralytics if neither the requested
                checkpoint nor the fallback can be loaded. Callers
                (camera_worker.run) surface this as a QMessageBox.
        """
        from ultralytics import YOLO  # imported lazily so config-only usage stays light

        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.img_size = img_size
        self.device = self._resolve_device(device)

        self.using_fallback = False
        try:
            if not os.path.isfile(model_path):
                raise FileNotFoundError(model_path)
            self.model = YOLO(model_path)
            self._active_path = model_path
        except FileNotFoundError:
            logger.warning(
                "Face-tuned weights not found at '%s'; falling back to stock "
                "COCO weights '%s'. Detections will use the 'person' class "
                "and recognition accuracy will suffer -- point config.YOLO_MODEL_PATH "
                "at a real face-detection checkpoint (e.g. yolov10n-face.pt) for production use.",
                model_path,
                config.YOLO_FALLBACK_MODEL_PATH,
            )
            self.model = YOLO(config.YOLO_FALLBACK_MODEL_PATH)
            self._active_path = config.YOLO_FALLBACK_MODEL_PATH
            self.using_fallback = True

        self.model.to(self.device)
        # A face-tuned checkpoint is single-class, so every box it reports is
        # already a face and no filter is needed. The stock COCO fallback
        # reports all 80 classes, so it MUST be restricted to "person"
        # (class 0 in COCO) -- otherwise chairs and laptops get fed to the
        # face recognizer.
        self.target_class_ids: Optional[Set[int]] = (
            config.COCO_PERSON_CLASS_IDS if self.using_fallback else None
        )

    @staticmethod
    def _resolve_device(requested: str) -> str:
        """
        Return `requested` if it is usable, otherwise "cpu".

        Args:
            requested: Device string from config, e.g. "cuda:0" or "cpu".

        Returns:
            A device string that torch can actually allocate on.
        """
        import torch

        if requested.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available; falling back to CPU.")
            return "cpu"
        return requested

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run a single forward pass on a BGR frame (as returned by cv2.VideoCapture)
        and return decoded detections with boxes clamped to the frame bounds.
        Intended to be called from a background QThread (see camera_worker.py),
        never from the Qt main/UI thread.

        Args:
            frame: BGR uint8 image of shape (H, W, 3).

        Returns:
            A list of Detection records; empty if nothing cleared the
            confidence threshold or survived the class filter.
        """
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.img_size,
            device=self.device,
            verbose=False,
        )

        detections: List[Detection] = []
        if not results:
            return detections

        result = results[0]
        names = result.names
        boxes = result.boxes
        if boxes is None:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)

        for box, conf, cls_id in zip(xyxy, confs, cls_ids):
            if self.target_class_ids is not None and int(cls_id) not in self.target_class_ids:
                continue
            clamped = _clamp_box(box, frame.shape)
            if clamped[2] - clamped[0] <= 0 or clamped[3] - clamped[1] <= 0:
                # Degenerate after clamping (box lay entirely outside the frame).
                continue
            detections.append(
                Detection(
                    box=clamped,
                    confidence=float(conf),
                    class_id=int(cls_id),
                    class_name=names.get(int(cls_id), str(cls_id)),
                )
            )
        return detections


class _NamesShim:
    """
    Minimal stand-in for Ultralytics' `model.names` dict-like attribute.

    camera_worker.CameraWorker._log_device_resolution reads
    `self.detector.model.names` to log which classes the active checkpoint
    reports; giving ONNXFaceDetector the same shape here means that logging
    code works unmodified for either backend rather than needing an
    if/else on which detector is active.
    """

    def __init__(self, names: dict) -> None:
        self.names = names


class ONNXFaceDetector:
    """
    Face detector backed by onnxruntime (CPUExecutionProvider only),
    running a yolov8*-face.onnx checkpoint (lindevs/yolov8-face export).

    Exposes the same `.detect(frame) -> List[Detection]` contract as
    YOLODetector, plus the `.device` / `.using_fallback` / `._active_path` /
    `.model.names` attributes CameraWorker reads for startup logging, so the
    two backends are interchangeable from camera_worker.py's point of view
    (see create_detector()).
    """

    def __init__(
        self,
        model_path: str = config.ONNX_DETECTOR_MODEL_PATH,
        score_threshold: float = config.ONNX_DETECTOR_SCORE_THRESHOLD,
        iou_threshold: float = config.ONNX_DETECTOR_NMS_IOU_THRESHOLD,
        img_size: int = config.ONNX_DETECTOR_IMG_SIZE,
    ) -> None:
        """
        Load a yolov8*-face.onnx checkpoint and split the CPU thread budget
        between OpenCV and ONNX Runtime (see config.CV2_RESERVED_THREADS).

        Args:
            model_path: Path to a yolov8*-face.onnx checkpoint exporting a
                single "images" input [1, 3, img_size, img_size] and one
                output [1, 5, N] (cx, cy, w, h, face_score per anchor; no
                landmarks in the lindevs export used here).
            score_threshold: Minimum raw face score kept before NMS.
            iou_threshold: IoU threshold passed to cv2.dnn.NMSBoxes.
            img_size: Square inference resolution the checkpoint was
                exported for.

        Raises:
            FileNotFoundError: If `model_path` does not exist. Unlike
                YOLODetector there is no COCO fallback here -- an ONNX face
                checkpoint is the only thing this class knows how to run.
        """
        import onnxruntime as ort

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"ONNX face-detector weights not found at '{model_path}'. Set "
                "config.ONNX_DETECTOR_MODEL_PATH (or env ONNX_DETECTOR_MODEL_PATH) "
                "to a valid yolov8*-face.onnx checkpoint, or switch "
                "config.INFERENCE_BACKEND back to 'torch'."
            )

        cpu_count = os.cpu_count() or 4
        # Never reserve every core for OpenCV -- ORT needs at least one.
        reserved = max(0, min(config.CV2_RESERVED_THREADS, cpu_count - 1))
        intra_threads = max(1, cpu_count - reserved)
        cv2.setNumThreads(reserved)

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = intra_threads
        sess_options.inter_op_num_threads = config.ORT_INTER_OP_THREADS
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self.session = ort.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.score_threshold = score_threshold
        self.iou_threshold = iou_threshold
        self.img_size = img_size

        # Parity attributes with YOLODetector (see class docstring).
        self.device = "cpu"  # CPUExecutionProvider only, per architecture spec
        self.using_fallback = False
        self._active_path = model_path
        self.target_class_ids: Optional[Set[int]] = None
        self.model = _NamesShim({0: "face"})

        logger.info(
            "ONNXFaceDetector ready: model='%s' providers=%s | thread budget: "
            "cpu_count=%d cv2_threads=%d ort_intra_op_threads=%d ort_inter_op_threads=%d",
            model_path,
            self.session.get_providers(),
            cpu_count,
            reserved,
            intra_threads,
            config.ORT_INTER_OP_THREADS,
        )

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run a single forward pass on a BGR frame and return decoded, NMS'd,
        frame-clamped detections. Intended to be called from a background
        QThread (see camera_worker.py), never from the Qt main/UI thread.

        Pre-processing: plain (non-letterboxed) resize to
        img_size x img_size, BGR->RGB, normalize to [0.0, 1.0], NCHW.
        Post-processing: score-threshold the raw output, decode
        center-box -> corner-box and rescale to the source frame's
        resolution, then cv2.dnn.NMSBoxes to drop overlapping boxes.

        Args:
            frame: BGR uint8 image of shape (H, W, 3).

        Returns:
            A list of Detection records (class_id=0, class_name="face");
            empty if nothing cleared score_threshold or survived NMS.
        """
        frame_h, frame_w = frame.shape[:2]
        resized = cv2.resize(frame, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]  # HWC -> NCHW
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)

        outputs = self.session.run(None, {self.input_name: tensor})
        # [1, 5, N] -> [N, 5]: (cx, cy, w, h, face_score) per anchor, in
        # img_size x img_size coordinate space.
        preds = outputs[0][0].T

        scores = preds[:, 4]
        keep = scores >= self.score_threshold
        preds = preds[keep]
        scores = scores[keep]
        if preds.shape[0] == 0:
            return []

        # Plain resize (not letterboxed) means x/y scale independently.
        scale_x = frame_w / self.img_size
        scale_y = frame_h / self.img_size
        cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = (cx - w / 2.0) * scale_x
        y1 = (cy - h / 2.0) * scale_y
        box_w = w * scale_x
        box_h = h * scale_y

        # cv2.dnn.NMSBoxes wants [x, y, w, h] rects in the frame's own pixel
        # space, which is exactly what x1/y1/box_w/box_h already are here.
        rects = np.stack([x1, y1, box_w, box_h], axis=1)
        keep_indices = cv2.dnn.NMSBoxes(
            rects.tolist(), scores.tolist(), self.score_threshold, self.iou_threshold
        )

        detections: List[Detection] = []
        for idx in np.array(keep_indices).reshape(-1):
            rx, ry, rw, rh = rects[idx]
            box = _clamp_box(
                np.array([rx, ry, rx + rw, ry + rh], dtype=np.float32), frame.shape
            )
            if box[2] - box[0] <= 0 or box[3] - box[1] <= 0:
                # Degenerate after clamping (box lay entirely outside the frame).
                continue
            detections.append(
                Detection(box=box, confidence=float(scores[idx]), class_id=0, class_name="face")
            )
        return detections


def create_detector() -> Union[YOLODetector, ONNXFaceDetector]:
    """
    Instantiate the face detector selected by config.INFERENCE_BACKEND.

    Returns:
        A YOLODetector ("torch", the default -- Ultralytics + a .pt
        checkpoint) or an ONNXFaceDetector ("onnx" -- onnxruntime +
        ONNX_DETECTOR_MODEL_PATH). Both expose an identical `.detect()`
        contract, so camera_worker.py never needs to know which one is
        active.

    Raises:
        ValueError: If config.INFERENCE_BACKEND is neither "torch" nor "onnx".
    """
    backend = config.INFERENCE_BACKEND
    if backend == "onnx":
        return ONNXFaceDetector()
    if backend == "torch":
        return YOLODetector()
    raise ValueError(
        f"Unknown config.INFERENCE_BACKEND '{backend}'; expected 'torch' or 'onnx'."
    )
