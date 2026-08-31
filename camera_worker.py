"""
Background pipeline: capture -> detect -> align -> embed -> match.

Everything CPU/GPU-heavy runs here, off the Qt UI thread. Results cross back
to app.py exclusively through pyqtSignal emissions, which Qt marshals onto
the UI thread automatically -- app.py must never call into CameraWorker's
internals directly except through the thread-safe slots exposed below.

TWO DECOUPLED LOOPS
-------------------
Capture and inference run on separate threads joined by a *single-slot*
mailbox (`_FrameSlot`), not a queue:

    CameraWorker.run()      _FrameSlot          _InferenceWorker.run()
    (capture thread)        (1 frame max)       (inference thread)
      cap.read() -------------> put() ------------> take_fresh()
                                                    detect/embed/match
      emit frame_ready <------ take_if_new() <----- publish(FrameResult)
                              (_ResultSlot: frame + its own boxes)

Why it matters: a single synchronous loop cannot drain the camera while
inference is running, so the driver queues frames and the preview drifts
further behind reality the longer inference takes -- unbounded lag. Here the
capture thread does nothing but read and hand off, so it drains the driver at
full camera rate; `_FrameSlot.put` *overwrites* any unconsumed frame, so
frames are dropped rather than accumulated, and the slot holds at most one.
Inference always works on the newest available frame and can never block
capture.

What gets *displayed* is the frame inference actually ran on, carried back
with its own boxes in `_ResultSlot`. Publishing bare boxes and stamping them
onto the newest captured frame instead produced "ghost boxes" on fast-moving
footage -- rectangles sitting where subjects used to be. So the displayed
image trails live video by about one inference pass, in exchange for boxes
that are always spatially correct. Correctness over latency, deliberately.

Measured on this project's hardware, `cap.set(CAP_PROP_BUFFERSIZE, 1)` is
rejected by every Windows backend, so continuous draining is the actual fix
rather than a nicety -- see config.CAMERA_BUFFERSIZE.
"""
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple, Union

import cv2
import numpy as np
from PyQt5.QtCore import QMutex, QMutexLocker, QThread, QWaitCondition, pyqtSignal

import config
from database import EmbeddingDatabase
from detector import Detection, ONNXFaceDetector, YOLODetector, create_detector
from matcher import FaceMatcher
from recognizer import FaceRecognizer
from utils import release_gpu_memory, setup_logger
from visitor_matcher import VisitorMatcher
from visitor_store import VisitorStore

logger = setup_logger(__name__, level=config.LOG_LEVEL)


@dataclass
class RecognitionEvent:
    timestamp: float
    name: str
    similarity: float
    matched: bool
    box: np.ndarray
    # "recognition" (default) covers every pre-existing emission -- a normal
    # match/Unknown row or an enrollment-progress/result row, distinguished
    # as before via `matched` and the `name` text. "visitor_registered" is
    # the only other value in use today: it marks an
    # AUTO_REGISTER_UNKNOWN_VISITORS promotion event so app.py's Activity
    # Log can color it apart from both a normal match and a manual
    # "Enrolled:" row (see config.COLOR_VISITOR_REGISTERED).
    event_type: str = "recognition"


@dataclass
class FrameResult:
    """Everything app.py needs to paint one frame and stay in sync."""
    frame_bgr: np.ndarray
    detections: List[Detection] = field(default_factory=list)
    matches: List[Optional[dict]] = field(default_factory=list)
    # Parallel to detections: False for faces MAX_FACES_PER_INFERENCE_PASS
    # skipped embedding for this pass (drawn as "unscanned"), True otherwise.
    scanned: List[bool] = field(default_factory=list)


class _FrameSlot:
    """
    A one-deep mailbox holding only the most recent captured frame.

    This is deliberately NOT a queue. `put` overwrites whatever is sitting
    there, so a slow consumer causes frames to be *dropped* rather than
    banked -- which is what makes "zero lag accumulation" a property of the
    data structure instead of a comment. Memory use is one frame regardless
    of how far behind inference falls.

    A monotonically increasing sequence number lets the consumer tell a fresh
    frame from the one it already processed, so it never re-runs inference on
    a repeat.
    """

    def __init__(self) -> None:
        """Create an empty, open slot."""
        self._mutex = QMutex()
        self._frame_available = QWaitCondition()
        self._frame: Optional[np.ndarray] = None
        self._sequence = 0
        self._closed = False

    def put(self, frame: np.ndarray) -> None:
        """
        Publish the newest frame, discarding any previous unconsumed one.

        Args:
            frame: The freshly captured BGR frame.
        """
        with QMutexLocker(self._mutex):
            self._frame = frame
            self._sequence += 1
        self._frame_available.wakeAll()

    def take_fresh(self, last_sequence: int, timeout_ms: int) -> Tuple[Optional[np.ndarray], int]:
        """
        Block until a frame newer than `last_sequence` is available.

        Args:
            last_sequence: Sequence number the caller last processed; pass 0
                on the first call.
            timeout_ms: Maximum wait before giving up, so the caller can
                re-check its stop flag.

        Returns:
            (frame, sequence) for a frame the caller has not seen, or
            (None, last_sequence) if the wait timed out or the slot closed.
        """
        with QMutexLocker(self._mutex):
            if self._sequence == last_sequence and not self._closed:
                self._frame_available.wait(self._mutex, timeout_ms)
            if self._closed or self._sequence == last_sequence:
                return None, last_sequence
            return self._frame, self._sequence

    def close(self) -> None:
        """Close the slot and wake any waiter so it can observe shutdown."""
        with QMutexLocker(self._mutex):
            self._closed = True
            self._frame = None
        self._frame_available.wakeAll()


class _ResultSlot:
    """
    The most recent *complete* inference result: boxes welded to their frame.

    This deliberately carries the frame the detections were computed from,
    not just the detections. Publishing bare boxes and letting the capture
    loop stamp them onto whatever frame happened to be newest produced "ghost
    boxes": inference runs on frame N and finishes several frames later, so
    on fast-moving footage the rectangles landed where people *had been*, not
    where they were. Keeping the pair atomic makes that misalignment
    unrepresentable -- a FrameResult always describes one instant.

    The cost is that the displayed image trails live video by roughly one
    inference pass. That is the intended trade: spatially correct boxes beat
    a fresher but wrongly-annotated frame.
    """

    def __init__(self) -> None:
        """Create an empty result slot."""
        self._mutex = QMutex()
        self._result: Optional[FrameResult] = None
        self._sequence = 0

    def publish(self, result: FrameResult) -> None:
        """
        Replace the current result with a newly completed one.

        Args:
            result: Frame plus the detections/matches computed from that very
                frame.
        """
        with QMutexLocker(self._mutex):
            self._result = result
            self._sequence += 1

    def take_if_new(self, last_sequence: int) -> Tuple[Optional[FrameResult], int]:
        """
        Return the result only if it is newer than the caller has seen.

        Args:
            last_sequence: Sequence the caller last displayed; 0 initially.

        Returns:
            (result, sequence) when a newer result exists, otherwise
            (None, last_sequence). Non-blocking: the capture loop polls this
            and keeps reading frames regardless, so inference never stalls
            capture and the camera's driver buffer is still drained.
        """
        with QMutexLocker(self._mutex):
            if self._sequence == last_sequence:
                return None, last_sequence
            return self._result, self._sequence

    def clear(self) -> None:
        """Drop the held result and its frame reference on shutdown."""
        with QMutexLocker(self._mutex):
            self._result = None


@dataclass
class _EnrollmentSession:
    """
    In-flight multi-shot enrollment state.

    Lives on the worker thread only. A single frame's embedding is noisy
    (motion blur, blink, an unlucky head pose), so enrollment collects
    config.ENROLLMENT_SAMPLE_COUNT embeddings across consecutive inference
    frames, skipping low-confidence detections, and stores their mean.
    """
    name: str
    samples: List[np.ndarray] = field(default_factory=list)
    frames_seen: int = 0


@dataclass(eq=False)
class _UnregisteredFaceCandidate:
    """
    One still-unmatched face being tracked in memory toward possible
    AUTO_REGISTER_UNKNOWN_VISITORS promotion. Never persisted to disk -- if
    the process restarts, or the face simply isn't re-seen for long enough,
    tracking just starts over from nothing.

    eq=False (identity-based equality) deliberately: the default dataclass
    __eq__ would compare the `embedding` numpy arrays element-wise, which
    raises "truth value of an array is ambiguous" the moment
    _AutoRegisterTracker.discard() does a `list.remove()`.
    """
    embedding: np.ndarray       # L2-normalized, representative of first sighting
    first_seen_at: float
    last_seen_at: float


class _AutoRegisterTracker:
    """
    Worker-thread-only, in-memory tracker backing AUTO_REGISTER_UNKNOWN_VISITORS.

    Deliberately independent of VisitorStore/VisitorMatcher (the always-on
    unknown-visitor re-identification feature above): that system keeps its
    own separate gallery/tables and this one is never consulted by it or
    vice versa. This tracker only decides one thing -- "have I been seeing
    this same not-yet-registered face persist across frames" -- using
    config.VISITOR_REAPPEARANCE_THRESHOLD, which is intentionally a
    different scale from both DEFAULT_MATCH_THRESHOLD (named-identity
    matching) and VISITOR_MATCH_THRESHOLD (the other visitor system).

    Every method here is only ever reached when
    CameraWorker.get_auto_register() is True -- see
    CameraWorker._process_auto_register, the sole caller.
    """

    # A candidate not re-observed within this many seconds is dropped rather
    # than kept indefinitely. Without this, a much later and merely
    # similar-looking stranger could inherit a stale candidate's
    # first_seen_at and appear to have "persisted" for
    # VISITOR_MIN_SIGHTING_SECONDS instantly. Not exposed in config.py: it's
    # an implementation detail of what counts as "the same continuous
    # sighting", not a tunable a user needs to reach for.
    _STALE_TIMEOUT_S = 2.0

    def __init__(self) -> None:
        self._candidates: List[_UnregisteredFaceCandidate] = []

    def _prune(self, timestamp: float) -> None:
        self._candidates = [
            c for c in self._candidates if (timestamp - c.last_seen_at) <= self._STALE_TIMEOUT_S
        ]

    def observe(
        self, embedding: np.ndarray, timestamp: float
    ) -> Tuple[_UnregisteredFaceCandidate, float]:
        """
        Record one sighting of an unmatched face.

        Args:
            embedding: L2-normalized embedding for this detection.
            timestamp: Capture time.

        Returns:
            (candidate, persisted_seconds) -- the existing candidate this
            sighting matched (via VISITOR_REAPPEARANCE_THRESHOLD) or a
            newly-created one, and how long it has now been tracked
            (0.0 for a brand-new candidate).
        """
        self._prune(timestamp)

        query = embedding.astype(np.float32)
        norm = max(float(np.linalg.norm(query)), 1e-8)
        query = query / norm

        best, best_sim = None, -1.0
        for candidate in self._candidates:
            sim = float(np.dot(query, candidate.embedding))
            if sim > best_sim:
                best_sim, best = sim, candidate

        if best is not None and best_sim >= config.VISITOR_REAPPEARANCE_THRESHOLD:
            best.last_seen_at = timestamp
            return best, timestamp - best.first_seen_at

        new_candidate = _UnregisteredFaceCandidate(
            embedding=query, first_seen_at=timestamp, last_seen_at=timestamp
        )
        self._candidates.append(new_candidate)
        return new_candidate, 0.0

    def discard(self, candidate: _UnregisteredFaceCandidate) -> None:
        """Stop tracking a candidate once it has been promoted."""
        try:
            self._candidates.remove(candidate)
        except ValueError:
            pass  # already pruned/discarded; nothing to do


class _InferenceWorker(QThread):
    """
    Consumer thread: newest-frame -> detect -> embed -> match -> result.

    Kept as its own QThread rather than folded into CameraWorker.run() so the
    two loops are genuinely independent -- inference blocking on a slow
    forward pass cannot delay the next cap.read(). It is private to this
    module: app.py never sees it and never connects to it. Log events reach
    the UI by emitting the *owner's* existing signals, so the signal surface
    app.py binds to is unchanged.
    """

    def __init__(self, owner: "CameraWorker") -> None:
        """
        Args:
            owner: The CameraWorker whose models, database, frame slot and
                signals this loop borrows.
        """
        super().__init__()
        self._owner = owner
        self._running = True
        self._mutex = QMutex()

    def stop(self) -> None:
        """Ask the inference loop to exit. Safe from any thread; non-blocking."""
        with QMutexLocker(self._mutex):
            self._running = False

    def _should_run(self) -> bool:
        """Return whether the loop has been asked to keep going."""
        with QMutexLocker(self._mutex):
            return self._running

    def run(self) -> None:
        """
        Process the newest available frame, forever, until stopped.

        Never reads from the camera and never emits frame_ready -- it only
        consumes the frame slot and publishes completed results, so the
        capture loop keeps draining the device however slow this is.
        """
        owner = self._owner
        last_sequence = 0

        while self._should_run():
            frame, sequence = owner.frame_slot.take_fresh(
                last_sequence, config.INFERENCE_FRAME_WAIT_MS
            )
            if frame is None:
                continue  # timed out or shutting down; re-check the stop flag
            # Frames captured between last_sequence and here were dropped by
            # the slot, on purpose: working on the newest frame is what keeps
            # results current instead of replaying a backlog.
            last_sequence = sequence

            try:
                owner.process_frame(frame)
            except Exception:  # noqa: BLE001 - one bad frame must not kill the pipeline
                logger.exception("Inference failed on a frame; continuing")

    # Deliberately no UI access here: this thread only emits owner signals,
    # which Qt marshals onto the main thread.


class CameraWorker(QThread):
    # np.ndarray (BGR frame) + parallel detection/match metadata for drawing
    frame_ready = pyqtSignal(object)
    # one event per recognized/unrecognized face, for the activity log
    detection_event = pyqtSignal(object)
    # one event per unknown-visitor outcome (returning/new/uncertain), for
    # the Visitors panel. Never emitted for 'rejected' outcomes -- those are
    # a no-op by design and would just be UI noise.
    visitor_event = pyqtSignal(object)
    error = pyqtSignal(str)
    started_capture = pyqtSignal()
    stopped_capture = pyqtSignal()

    def __init__(
        self,
        camera_index: int = config.CAMERA_INDEX,
        db: Optional[EmbeddingDatabase] = None,
        visitor_store: Optional[VisitorStore] = None,
        video_path: Optional[str] = None,
        parent: Optional[object] = None,
    ) -> None:
        """
        Configure the worker. No device or model is touched until run().

        Args:
            camera_index: OpenCV capture device index. Ignored when
                `video_path` is given.
            db: Shared identity store; a private one is created if omitted.
            visitor_store: Shared unknown-visitor store; a private one is
                created if omitted. Passed in from MainWindow the same way
                `db` is, so promote/merge/purge actions taken from the UI are
                immediately visible to this worker's matching pass.
            video_path: Optional path to a video file to run instead of the
                live camera. cv2.VideoCapture accepts a path exactly where it
                accepts an index, so the whole detect -> embed -> match ->
                signal pipeline downstream is byte-for-byte the same; only the
                source, the pacing and EOF handling differ.
            parent: Optional QObject parent.
        """
        super().__init__(parent)
        self.camera_index = camera_index
        self.video_path = video_path
        self.db = db or EmbeddingDatabase()
        self.visitor_store = visitor_store or VisitorStore()
        self.visitor_matcher = VisitorMatcher(self.visitor_store)
        # Worker-thread-only throttle state for _log_known_sighting; never
        # touched from another thread, so no lock is needed.
        self._known_sighting_log_at: dict = {}

        # AUTO_REGISTER_UNKNOWN_VISITORS runtime state (opt-in, off by
        # default -- see config.py). The tracker and the touch-throttle dict
        # are worker-thread-only, same reasoning as _known_sighting_log_at
        # above; the enabled flag is guarded by self._mutex like _threshold,
        # since app.py's checkbox can flip it live from the UI thread.
        self._auto_register_enabled = config.AUTO_REGISTER_UNKNOWN_VISITORS
        self._auto_register_tracker = _AutoRegisterTracker()
        self._auto_register_touch_at: dict = {}

        self._running = False
        self._mutex = QMutex()
        self._threshold = config.DEFAULT_MATCH_THRESHOLD
        self._pending_enrollment_name: Optional[str] = None
        self._frames_in_flight = 0
        # Multi-shot enrollment in progress, worker-thread-owned (never read
        # or written from the UI thread -- the UI only sets the pending name).
        self._enrollment: Optional[_EnrollmentSession] = None

        # Hand-off between the capture thread and the inference thread. The
        # frame slot holds at most one frame; the result slot holds the last
        # completed inference result, frame and boxes together.
        self.frame_slot = _FrameSlot()
        self.results = _ResultSlot()
        self._inference: Optional[_InferenceWorker] = None

        # Set by stop() so an in-flight inference pass can bail out at a safe
        # point instead of running to completion during teardown.
        self._cancelled = False

        # Held for the duration of every inference pass. Teardown must acquire
        # it before clearing the models below, so the models can never be
        # nulled out from under a call that is still using them.
        self._model_mutex = QMutex()

        # Heavy models are constructed lazily inside run(), on the worker
        # thread itself, so CUDA contexts etc. are never touched from the UI
        # thread.
        self.detector: Optional[Union[YOLODetector, ONNXFaceDetector]] = None
        self.recognizer: Optional[FaceRecognizer] = None

    @property
    def is_video_source(self) -> bool:
        """True when this worker plays a file rather than a live camera."""
        return self.video_path is not None

    def source_label(self) -> str:
        """
        Return a short human-readable description of the active source.

        Returns:
            The video file's basename, or "Camera <index>" in live mode.
        """
        if self.is_video_source:
            return os.path.basename(self.video_path) or str(self.video_path)
        return f"Camera {self.camera_index}"

    # ------------------------------------------------------------------
    # Thread-safe controls (called from the UI thread)
    # ------------------------------------------------------------------
    def set_threshold(self, value: float) -> None:
        """Update the cosine-similarity match threshold. Safe from any thread."""
        with QMutexLocker(self._mutex):
            self._threshold = float(value)

    def get_threshold(self) -> float:
        """Return the current cosine-similarity match threshold."""
        with QMutexLocker(self._mutex):
            return self._threshold

    def set_auto_register(self, enabled: bool) -> None:
        """
        Enable/disable AUTO_REGISTER_UNKNOWN_VISITORS at runtime. Safe from
        any thread -- app.py calls this both at worker startup (seeding it
        from the checkbox's current state) and live, whenever the checkbox
        is toggled while a source is running.
        """
        with QMutexLocker(self._mutex):
            self._auto_register_enabled = bool(enabled)

    def get_auto_register(self) -> bool:
        """Return whether AUTO_REGISTER_UNKNOWN_VISITORS is currently active."""
        with QMutexLocker(self._mutex):
            return self._auto_register_enabled

    def invalidate_visitor_gallery(self) -> None:
        """
        Force the next visitor match to reload the in-memory gallery matrix.

        Call this after a promote/merge/purge action taken from the UI
        thread changes the shared VisitorStore out from under this worker.
        Safe from any thread; cheap (sets a flag, no I/O).
        """
        self.visitor_matcher.invalidate()

    def _camera_id(self) -> str:
        """Source identifier used to scope the visitor session-window dedupe."""
        return f"video:{os.path.basename(self.video_path)}" if self.is_video_source else str(self.camera_index)

    def request_enrollment(self, name: str) -> None:
        """
        Ask the worker to enroll `name` from the live stream.

        Starts a multi-shot capture: the worker collects
        config.ENROLLMENT_SAMPLE_COUNT embeddings of the largest sufficiently
        confident face across the next inference frames, averages them,
        re-normalizes, and persists the result. Non-blocking; progress and the
        final outcome surface as detection_event emissions.

        Enrollment is camera-only: video mode is a detection stress-test, and
        building a gallery from test footage is never the intent. The UI
        already disables the panel for a video source; this is the matching
        backstop so a stray call can't write a bogus identity.

        Args:
            name: Identity label to store the averaged embedding under.
        """
        if self.is_video_source:
            logger.warning(
                "Ignoring enrollment request for '%s': enrollment is disabled "
                "for video sources (detection-only test mode)",
                name,
            )
            return
        with QMutexLocker(self._mutex):
            self._pending_enrollment_name = name

    def notify_frame_consumed(self) -> None:
        """
        Tell the worker the UI has finished painting one frame.

        Called from app.MainWindow.on_frame_ready to release a slot in the
        back-pressure window; without it the worker would stop emitting after
        config.MAX_FRAMES_IN_FLIGHT frames. Safe from any thread.
        """
        with QMutexLocker(self._mutex):
            self._frames_in_flight = max(0, self._frames_in_flight - 1)

    def stop(self) -> None:
        """
        Ask both loops to exit. Safe from any thread; non-blocking.

        Sets the cancellation flag first, so a pass already inside
        process_frame abandons its remaining work at the next checkpoint
        rather than embedding every face before noticing the shutdown. Closing
        the frame slot then wakes the inference thread immediately instead of
        leaving it parked in take_fresh for up to INFERENCE_FRAME_WAIT_MS.
        Together these keep teardown short enough that the join below
        genuinely succeeds, which is what lets the models be released safely.
        """
        with QMutexLocker(self._mutex):
            self._running = False
            self._cancelled = True
        if self._inference is not None:
            self._inference.stop()
        self.frame_slot.close()

    def _is_running(self) -> bool:
        """Return whether the capture loop has been asked to keep going."""
        with QMutexLocker(self._mutex):
            return self._running

    def _is_cancelled(self) -> bool:
        """
        Return whether teardown has begun.

        Polled at safe points inside the inference pass so a stop request
        doesn't have to wait for a full detect + embed cycle to finish.
        """
        with QMutexLocker(self._mutex):
            return self._cancelled

    # ------------------------------------------------------------------
    # Startup helpers (worker-thread only)
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_backend() -> Tuple[int, str]:
        """
        Map config.CAMERA_BACKEND onto an OpenCV backend constant.

        Returns:
            (api_preference, label). Falls back to CAP_ANY with a warning for
            an unrecognized name, and for a platform-specific backend that
            this OpenCV build does not expose.
        """
        requested = config.CAMERA_BACKEND
        options = {
            "auto": cv2.CAP_ANY,
            "dshow": getattr(cv2, "CAP_DSHOW", None),
            "msmf": getattr(cv2, "CAP_MSMF", None),
            "v4l2": getattr(cv2, "CAP_V4L2", None),
        }
        if requested not in options:
            logger.warning(
                "Unknown CAMERA_BACKEND '%s'; falling back to 'auto'. Valid: %s",
                requested,
                ", ".join(sorted(options)),
            )
            return cv2.CAP_ANY, "auto"
        api = options[requested]
        if api is None:
            logger.warning(
                "CAMERA_BACKEND '%s' is not available in this OpenCV build; using 'auto'",
                requested,
            )
            return cv2.CAP_ANY, "auto"
        return api, requested

    def _log_device_resolution(self) -> None:
        """
        Log the device each model actually landed on.

        Both engines silently downgrade "cuda:N" to "cpu" when no CUDA runtime
        is present. Stating the resolved device explicitly at startup means a
        fallback shows up as a slow-but-explained pipeline rather than a
        mysterious one.
        """
        for label, requested, engine in (
            ("YOLO_DEVICE", config.YOLO_DEVICE, self.detector),
            ("RECOGNIZER_DEVICE", config.RECOGNIZER_DEVICE, self.recognizer),
        ):
            resolved = getattr(engine, "device", "unknown")
            kind = "CUDA" if str(resolved).startswith("cuda") else "CPU"
            if str(resolved) == str(requested):
                logger.info("%s: requested '%s' -> using %s", label, requested, kind)
            else:
                logger.warning(
                    "%s: requested '%s' but FELL BACK to '%s' (%s). Expect slower "
                    "inference; install a CUDA-enabled torch build if this is unintended.",
                    label,
                    requested,
                    resolved,
                    kind,
                )

        # Which checkpoint actually loaded matters as much as which device it
        # landed on: the face-tuned weights give single-class, unfiltered
        # detections while the COCO fallback is silently restricted to the
        # "person" class (see YOLODetector.target_class_ids) and will hurt
        # recognition accuracy. Surfacing this at startup means that mode is
        # never a surprise discovered later from bad boxes.
        if self.detector.using_fallback:
            logger.warning(
                "YOLO checkpoint: using COCO FALLBACK weights '%s' (person-class "
                "detections only). Add the face-tuned checkpoint at '%s' for real "
                "face detection.",
                self.detector._active_path,
                config.YOLO_MODEL_PATH,
            )
        else:
            logger.info(
                "YOLO checkpoint: using face-tuned weights '%s' (%d class%s: %s)",
                self.detector._active_path,
                len(self.detector.model.names),
                "" if len(self.detector.model.names) == 1 else "es",
                ", ".join(self.detector.model.names.values()),
            )

    def _open_video(self) -> Optional["cv2.VideoCapture"]:
        """
        Open the configured video file.

        Returns:
            An opened VideoCapture positioned at the first frame, or None
            after emitting `error` if the file could not be read.

        Note:
            No backend preference, no resolution and no buffer size is forced
            here -- those are camera concerns. A file has no driver queue to
            drain, so playback is paced instead (see _frame_interval).
        """
        path = self.video_path
        if not os.path.isfile(path):
            self.error.emit(f"Video file not found:\n{path}")
            return None
        try:
            cap = cv2.VideoCapture(path)
            opened = cap.isOpened()
        except Exception as exc:  # noqa: BLE001 - codec failures surface as raw cv2 errors
            self.error.emit(f"Could not open video file:\n{path}\n\n{exc}")
            return None

        if not opened:
            cap.release()
            self.error.emit(
                f"Could not open video file:\n{path}\n\nThe format or codec may "
                f"be unsupported by this OpenCV build."
            )
            return None

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        logger.info(
            "Video '%s' opened at %dx%d, %.2f fps, %d frames",
            os.path.basename(path),
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            cap.get(cv2.CAP_PROP_FPS) or 0.0,
            frame_count,
        )
        return cap

    def _frame_interval(self, cap: "cv2.VideoCapture") -> float:
        """
        Seconds to wait between emitted frames.

        Args:
            cap: The opened capture, queried for its declared frame rate.

        Returns:
            0.0 for a live camera -- cap.read() already blocks at the sensor's
            rate and any extra sleep would let the driver queue frames, which
            is the lag this pipeline exists to avoid. For a video file, the
            reciprocal of its own reported FPS, so footage plays at realistic
            speed instead of racing ahead as fast as inference allows.
            Containers that report a missing or absurd FPS fall back to
            config.VIDEO_FALLBACK_FPS.
        """
        if not self.is_video_source:
            return 0.0
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if not (0.0 < fps <= config.VIDEO_MAX_PLAUSIBLE_FPS):
            logger.warning(
                "Video reports an unusable frame rate (%.3f); pacing at %.1f fps instead",
                fps,
                config.VIDEO_FALLBACK_FPS,
            )
            fps = config.VIDEO_FALLBACK_FPS
        return 1.0 / fps

    def _open_capture(self) -> Optional["cv2.VideoCapture"]:
        """
        Open and configure the capture device.

        Returns:
            An opened VideoCapture, or None after emitting `error` if the
            device could not be opened. Dispatches to _open_video when a
            video_path was supplied.
        """
        if self.is_video_source:
            return self._open_video()

        api, label = self._resolve_backend()
        try:
            cap = cv2.VideoCapture(self.camera_index, api)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAPTURE_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAPTURE_HEIGHT)
            cap.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)
            # First line of defence against driver-side queueing. Most Windows
            # backends refuse it, which is why the capture loop also drains
            # continuously -- never rely on this alone.
            if not cap.set(cv2.CAP_PROP_BUFFERSIZE, config.CAMERA_BUFFERSIZE):
                logger.info(
                    "Backend '%s' rejected CAP_PROP_BUFFERSIZE=%d; relying on the "
                    "continuous-drain capture loop to keep latency flat.",
                    label,
                    config.CAMERA_BUFFERSIZE,
                )
            opened = cap.isOpened()
        except Exception as exc:  # noqa: BLE001 - backend failures surface as raw cv2 errors
            self.error.emit(f"Could not open camera index {self.camera_index}: {exc}")
            return None

        if not opened:
            cap.release()
            self.error.emit(
                f"Could not open camera index {self.camera_index} using backend "
                f"'{label}'. Check that the webcam is connected and not in use by "
                f"another application."
            )
            return None

        logger.info(
            "Camera %s opened via backend '%s' at %dx%d",
            self.camera_index,
            label,
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        return cap

    # ------------------------------------------------------------------
    # Worker thread body
    # ------------------------------------------------------------------
    def run(self) -> None:
        """
        Capture loop body. Runs on the worker thread; never call it directly
        -- start the QThread instead.

        Does no inference. It reads frames from the active source, publishes
        each into the single-slot mailbox for the inference thread, and emits
        completed results (frame + the boxes computed from that same frame)
        as they come back. Because nothing here waits on inference, a camera's
        internal driver buffer is drained continuously no matter how slow
        detection is -- which is what keeps latency from accumulating.

        The same loop serves both sources. The only differences are pacing
        (free-running for a camera, the file's own frame rate for a video --
        see _frame_interval) and what a failed read means (a hiccup to retry
        for a camera, end-of-file for a video).
        """
        try:
            # Backend picked by config.INFERENCE_BACKEND ("torch" ->
            # YOLODetector/Ultralytics, "onnx" -> ONNXFaceDetector/
            # onnxruntime); both expose the same .detect() contract so
            # nothing below this line needs to know which one is active.
            self.detector = create_detector()
            self.recognizer = FaceRecognizer()
        except Exception as exc:  # noqa: BLE001
            self.error.emit(f"Failed to initialize models: {exc}")
            release_gpu_memory()
            return

        self._log_device_resolution()

        cap = self._open_capture()
        if cap is None:
            release_gpu_memory()
            return

        with QMutexLocker(self._mutex):
            self._running = True

        self._inference = _InferenceWorker(self)
        self._inference.start()
        self.started_capture.emit()

        frame_interval = self._frame_interval(cap)
        next_frame_at = time.perf_counter()
        frames_read = 0
        consecutive_failures = 0
        result_sequence = 0
        published_result = False
        try:
            while self._is_running():
                ok, frame = cap.read()
                if not ok or frame is None:
                    if self.is_video_source:
                        # A file has no transient read errors: a failed read is
                        # end of stream. Stop cleanly -- the finally block emits
                        # stopped_capture exactly as a Stop click would, with no
                        # error dialog and no looping.
                        logger.info(
                            "Reached end of '%s' after %d frames; stopping playback",
                            self.source_label(),
                            frames_read,
                        )
                        break
                    consecutive_failures += 1
                    logger.warning(
                        "Dropped frame from camera %s (%d in a row)",
                        self.camera_index,
                        consecutive_failures,
                    )
                    if consecutive_failures >= config.MAX_CONSECUTIVE_READ_FAILURES:
                        self.error.emit(
                            f"Lost the video stream from camera {self.camera_index} "
                            f"after {consecutive_failures} consecutive failed reads. "
                            f"The device may have been unplugged."
                        )
                        break
                    # Brief pause so a dead device doesn't spin the CPU.
                    time.sleep(config.READ_FAILURE_BACKOFF_S)
                    continue
                consecutive_failures = 0
                frames_read += 1

                # Hand off for inference. This always overwrites any
                # unconsumed frame, so the camera's driver buffer keeps
                # draining and inference always gets the newest image.
                self.frame_slot.put(frame)

                # Display the frame inference actually ran on, together with
                # its own boxes -- never this newer frame with older boxes,
                # which is what made rectangles drift off moving subjects.
                result, result_sequence = self.results.take_if_new(result_sequence)
                if result is not None:
                    published_result = True
                    self._emit_frame(result)
                elif not published_result:
                    # Nothing has come back from inference yet. Show raw frames
                    # so the viewport isn't blank while the first pass runs;
                    # with no boxes drawn there is nothing to misalign.
                    self._emit_frame(FrameResult(frame_bgr=frame))

                if frame_interval > 0.0:
                    # Video only. Pace against a running deadline rather than
                    # sleeping a fixed interval, so decode time is absorbed and
                    # playback keeps the file's real duration. Inference still
                    # runs on its own thread and still drops frames it can't
                    # keep up with -- pacing never waits on it.
                    next_frame_at += frame_interval
                    remaining = next_frame_at - time.perf_counter()
                    if remaining > 0:
                        time.sleep(remaining)
                    else:
                        # Fell behind (slow decode); resync instead of trying
                        # to claw back time with a burst of unpaced frames.
                        next_frame_at = time.perf_counter()
        finally:
            self._shutdown(cap)

    def _shutdown(self, cap: "cv2.VideoCapture") -> None:
        """
        Stop the inference thread and release every resource it held.

        Ordering here is load-bearing. The models must not be cleared until
        the inference loop is confirmed stopped: nulling them while a pass was
        still running is what produced `AttributeError: 'NoneType' object has
        no attribute 'get_embedding'` on stop/EOF. If the join times out we
        log loudly and deliberately leak the models rather than pulling state
        out from under a thread that may still be using it -- a leaked model
        is recoverable, a crash mid-teardown is not.

        Args:
            cap: The capture device to release.
        """
        joined = True
        if self._inference is not None:
            self._inference.stop()
            with QMutexLocker(self._mutex):
                self._cancelled = True
            # Closing the slot wakes the loop immediately, so the join only has
            # to cover the tail of one in-flight pass -- and that pass checks
            # the cancellation flag at each checkpoint.
            self.frame_slot.close()
            joined = self._inference.wait(config.INFERENCE_JOIN_TIMEOUT_MS)
            if joined:
                self._inference = None
            else:
                logger.error(
                    "Inference thread did not stop within %dms. Leaving the "
                    "models and thread alive rather than freeing state it may "
                    "still be reading; this session will hold its memory until "
                    "the process exits.",
                    config.INFERENCE_JOIN_TIMEOUT_MS,
                )

        cap.release()
        self.frame_slot.close()
        self.results.clear()

        if joined:
            # Safe now: nothing else can be inside an inference pass. Take the
            # model mutex anyway so this is correct even if a future caller
            # reaches _shutdown by another path.
            with QMutexLocker(self._model_mutex):
                self.detector = None
                self.recognizer = None
            self._enrollment = None
            # Drop the models before flushing the allocator cache so the
            # weights themselves are freed, not just transient activations.
            release_gpu_memory()

        with QMutexLocker(self._mutex):
            self._frames_in_flight = 0
        self.stopped_capture.emit()

    # ------------------------------------------------------------------
    # Inference step (runs on the inference thread)
    # ------------------------------------------------------------------
    def process_frame(self, frame: np.ndarray) -> None:
        """
        Run one full detect -> embed -> match pass and publish the results.

        Called only by _InferenceWorker, never by the capture loop. Enrollment
        sampling happens here too, so multi-shot averaging draws from the
        inference stream (frames that were actually detected on) rather than
        from raw capture.

        Holds `_model_mutex` for its whole body and works through local
        references, so teardown cannot swap the models out mid-pass. Bails out
        at checkpoints once cancelled, keeping shutdown fast enough for the
        join in _shutdown to succeed.

        Args:
            frame: The newest frame taken from the slot.
        """
        with QMutexLocker(self._model_mutex):
            detector, recognizer = self.detector, self.recognizer
            if detector is None or recognizer is None or self._is_cancelled():
                return  # shutting down; nothing to do and nothing safe to touch

            threshold = self.get_threshold()

            # Consume the pending enrollment name here so a request is honoured
            # on the next frame inference reaches, never dropped in between.
            with QMutexLocker(self._mutex):
                pending_name = self._pending_enrollment_name
                self._pending_enrollment_name = None

            pass_start = time.perf_counter()

            detect_start = time.perf_counter()
            detections = detector.detect(frame)
            detect_elapsed = time.perf_counter() - detect_start
            if self._is_cancelled():
                return

            match_start = time.perf_counter()
            matches, embeddings, scanned, match_stats = self._match_all(
                frame, detections, threshold, recognizer, self._camera_id(), time.time()
            )
            match_elapsed = time.perf_counter() - match_start
            if self._is_cancelled():
                return

            # Publish the frame *with* the boxes computed from it, as one unit,
            # so the capture loop can never pair these results with a newer
            # frame (which is what made boxes drift off moving subjects).
            self.results.publish(
                FrameResult(
                    frame_bgr=frame, detections=detections, matches=matches, scanned=scanned
                )
            )

            # Per-stage timing for diagnosing lag regressions (e.g. a face
            # checkpoint that suddenly finds many more faces per frame than
            # the old COCO fallback did, turning sequential embedding into
            # the new bottleneck). Gated behind LOG_LEVEL=DEBUG like the
            # match-diagnostics logging in _match_all, so it costs nothing by
            # default -- logger.debug() below only pays for the argument
            # evaluation (a few float divisions), never for formatting or
            # emission, when DEBUG is not enabled.
            embed_count = match_stats["embed_count"]
            logger.debug(
                "Pass timing: detect=%.1fms faces=%d embed_total=%.1fms "
                "(avg=%.1fms/face over %d embedded) db_match_total=%.1fms "
                "match_stage_total=%.1fms loop_total=%.1fms",
                detect_elapsed * 1000.0,
                len(detections),
                match_stats["embed_time_s"] * 1000.0,
                (match_stats["embed_time_s"] * 1000.0 / embed_count) if embed_count else 0.0,
                embed_count,
                match_stats["db_match_time_s"] * 1000.0,
                match_elapsed * 1000.0,
                (time.perf_counter() - pass_start) * 1000.0,
            )

            if pending_name:
                self._begin_enrollment(pending_name)
            if self._enrollment is not None:
                self._collect_enrollment_sample(detections, embeddings, recognizer)

            for det, match in zip(detections, matches):
                self.detection_event.emit(
                    RecognitionEvent(
                        timestamp=time.time(),
                        name=match["name"] if match else "Unknown",
                        similarity=match["similarity"] if match else 0.0,
                        matched=match is not None,
                        box=det.box,
                    )
                )

    # ------------------------------------------------------------------
    # Helpers (worker-thread only)
    # ------------------------------------------------------------------
    def _emit_frame(self, result: FrameResult) -> bool:
        """
        Hand a frame to the UI thread unless too many are already queued.

        frame_ready is a queued cross-thread signal, so emitting faster than
        the UI can paint would grow Qt's event queue without bound, each event
        pinning a full-resolution frame and pushing the preview further behind
        live. Dropping instead keeps latency flat.

        Args:
            result: The frame and its detection/match metadata.

        Returns:
            True if the frame was emitted, False if it was dropped.
        """
        with QMutexLocker(self._mutex):
            if self._frames_in_flight >= config.MAX_FRAMES_IN_FLIGHT:
                return False
            self._frames_in_flight += 1
        self.frame_ready.emit(result)
        return True

    @staticmethod
    def _select_faces_to_embed(detections: List[Detection]) -> Set[int]:
        """
        Pick which detections are worth paying for an embedding this pass.

        A dense/crowd frame can carry far more real faces than the old COCO
        "person" fallback ever did, and CVLFace's backbone embeds each crop
        with its own sequential forward pass (batching was measured and found
        not to help -- see config.MAX_FACES_PER_INFERENCE_PASS), so an
        unbounded loop here is what turns one inference pass into several
        seconds on a crowded frame. Capping to the
        config.MAX_FACES_PER_INFERENCE_PASS largest faces by box area (the
        same "most reliable" heuristic already used to pick the enrollment
        sample in _collect_enrollment_sample) bounds worst-case pass latency
        instead of letting it scale with however many faces the detector
        happens to find.

        Args:
            detections: Boxes from YOLODetector.detect, in detector order.

        Returns:
            Indices into `detections` to embed and match this pass. All
            indices when the count is already within the cap.
        """
        if len(detections) <= config.MAX_FACES_PER_INFERENCE_PASS:
            return set(range(len(detections)))
        ranked = sorted(
            range(len(detections)),
            key=lambda i: (detections[i].box[2] - detections[i].box[0])
            * (detections[i].box[3] - detections[i].box[1]),
            reverse=True,
        )
        return set(ranked[: config.MAX_FACES_PER_INFERENCE_PASS])

    def _match_all(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        threshold: float,
        recognizer: FaceRecognizer,
        camera_id: str,
        capture_ts: float,
    ) -> Tuple[List[Optional[dict]], List[Optional[np.ndarray]], List[bool], dict]:
        """
        Embed every worthwhile detection once and match it against the gallery.

        Three gates apply, in order, and they do different jobs:
          * `config.MAX_FACES_PER_INFERENCE_PASS` bounds how many faces this
            pass will pay to embed at all, so a crowd frame can't stall the
            inference loop indefinitely. Faces outside the cap (the smallest,
            by box area) are skipped and reported as unscanned -- not
            Unknown -- so a caller can tell "we didn't get to this one" apart
            from "we checked and don't recognize it".
          * `config.MIN_DETECTION_CONFIDENCE_FOR_MATCH` decides whether a
            crop that *did* make the cap is worth embedding. It sits above
            the detector's own YOLO_CONF_THRESHOLD on purpose: a marginal box
            is often not a face at all, and with a small gallery its noisy
            embedding can still clear the cosine threshold and get
            confidently labelled with the only enrolled identity. These are
            reported as Unknown (scanned, just not trusted) without ever
            being embedded.
          * `threshold` is the cosine-similarity floor for calling a match.

        Every attempt is logged at DEBUG with its raw best similarity --
        including the ones that fail -- so thresholds can be tuned from real
        numbers instead of guesswork. Enable with LOG_LEVEL=DEBUG.

        Args:
            frame: BGR frame the detections came from.
            detections: Boxes from YOLODetector.detect.
            threshold: Minimum cosine similarity to count as a match.
            recognizer: Local reference held by the caller for the duration of
                the pass, so teardown cannot null it mid-loop.
            camera_id: Source identifier forwarded to the unknown-visitor
                pipeline for its session-window dedupe guard.
            capture_ts: Capture time forwarded to the unknown-visitor
                pipeline.

        Returns:
            (matches, embeddings, scanned, stats). matches, embeddings and
            scanned are all parallel to `detections`: a match is the dict
            from EmbeddingDatabase.find_best_match or None; an embedding is
            the unit vector, or None when the crop was unusable, too weak to
            bother embedding, or skipped by the cap; scanned is False only
            for detections the cap skipped entirely. Embeddings are returned
            so enrollment can reuse them instead of paying for a second
            forward pass on the same crop. stats carries the per-pass timing
            breakdown process_frame logs at DEBUG:
            {"embed_time_s": float, "embed_count": int, "db_match_time_s": float}.
        """
        embed_indices = self._select_faces_to_embed(detections)

        matches: List[Optional[dict]] = []
        embeddings: List[Optional[np.ndarray]] = []
        scanned: List[bool] = []
        embed_time_s = 0.0
        embed_count = 0
        db_match_time_s = 0.0
        for i, det in enumerate(detections):
            if self._is_cancelled():
                # Teardown began; stop embedding the rest and pad so the
                # returned lists stay parallel to `detections`.
                matches.extend([None] * (len(detections) - len(matches)))
                embeddings.extend([None] * (len(detections) - len(embeddings)))
                scanned.extend([False] * (len(detections) - len(scanned)))
                break

            if i not in embed_indices:
                embeddings.append(None)
                matches.append(None)
                scanned.append(False)
                continue

            if det.confidence < config.MIN_DETECTION_CONFIDENCE_FOR_MATCH:
                logger.debug(
                    "Skipping match: detection confidence %.3f < %.3f "
                    "(too weak to trust as a face crop)",
                    det.confidence,
                    config.MIN_DETECTION_CONFIDENCE_FOR_MATCH,
                )
                embeddings.append(None)
                matches.append(None)
                scanned.append(True)
                continue

            if FaceMatcher.is_crop_too_small(det.box):
                # A crop this small gets upsampled too aggressively to
                # FACE_ALIGN_SIZE (112x112) for the embedding to be trusted
                # -- see config.MATCHER_MIN_CROP_SIZE. Same treatment as the
                # confidence gate above: scanned, but not embedded.
                logger.debug(
                    "Skipping match: crop %s smaller than MATCHER_MIN_CROP_SIZE=%dpx",
                    det.box,
                    config.MATCHER_MIN_CROP_SIZE,
                )
                embeddings.append(None)
                matches.append(None)
                scanned.append(True)
                continue

            embed_start = time.perf_counter()
            embedding = recognizer.get_embedding(frame, det.box)
            embed_time_s += time.perf_counter() - embed_start
            embed_count += 1
            embeddings.append(embedding)
            scanned.append(True)
            if embedding is None:
                matches.append(None)
                continue

            # Ask for the best candidate regardless of threshold so the raw
            # score can be logged, then apply the real threshold here.
            db_match_start = time.perf_counter()
            best = self.db.find_best_match(embedding, config.ANY_SIMILARITY)
            db_match_time_s += time.perf_counter() - db_match_start
            if best is None:
                logger.debug(
                    "No match: gallery is empty (detection confidence %.3f)",
                    det.confidence,
                )
                self._handle_unmatched(frame, det, embedding, camera_id, capture_ts)
                matches.append(None)
                continue

            similarity = best["similarity"]
            accepted = similarity >= threshold
            logger.debug(
                "Match attempt: best='%s' similarity=%.4f threshold=%.2f "
                "detection_confidence=%.3f -> %s",
                best["name"],
                similarity,
                threshold,
                det.confidence,
                "MATCH" if accepted else "rejected",
            )
            if accepted:
                self._log_known_sighting(best, similarity, camera_id, capture_ts)
                if self.get_auto_register() and best.get("is_auto_registered"):
                    self._touch_auto_registered_last_seen(best["identity_id"], capture_ts)
            else:
                self._handle_unmatched(frame, det, embedding, camera_id, capture_ts)
            matches.append(best if accepted else None)

        if len(detections) > config.MAX_FACES_PER_INFERENCE_PASS:
            logger.debug(
                "Face cap active: %d detections, embedding %d largest "
                "(MAX_FACES_PER_INFERENCE_PASS=%d); %d drawn as unscanned",
                len(detections),
                len(embed_indices),
                config.MAX_FACES_PER_INFERENCE_PASS,
                len(detections) - len(embed_indices),
            )

        stats = {
            "embed_time_s": embed_time_s,
            "embed_count": embed_count,
            "db_match_time_s": db_match_time_s,
        }
        return matches, embeddings, scanned, stats

    # ------------------------------------------------------------------
    # Unknown-visitor re-identification (worker-thread only)
    # ------------------------------------------------------------------
    def _log_known_sighting(self, best: dict, similarity: float, camera_id: str, timestamp: float) -> None:
        """
        Passively record a known-identity match in the sightings log.

        Purely observational: called after the known-identity match has
        already been decided (see _match_all) and never influences `best` or
        `accepted`. Wrapped so a logging failure can never take down the
        known-identity match path it's reporting on. Cooldown-throttled
        (worker-thread-only dict, no lock needed) so a known face standing
        in frame doesn't cost a SQLite write on every single inference pass.
        """
        key = (camera_id, best["identity_id"])
        last_logged = self._known_sighting_log_at.get(key)
        if last_logged is not None and (timestamp - last_logged) < config.VISITOR_TOUCH_THROTTLE_S:
            return
        self._known_sighting_log_at[key] = timestamp
        try:
            self.visitor_store.log_sighting(
                None, "known", similarity, camera_id, timestamp, thumbnail_path=None
            )
        except Exception:  # noqa: BLE001 - a sightings-log failure must not affect matching
            logger.exception("Failed to log known-identity sighting for '%s'", best.get("name"))

    def _handle_unmatched(
        self,
        frame: np.ndarray,
        det: Detection,
        embedding: Optional[np.ndarray],
        camera_id: str,
        timestamp: float,
    ) -> None:
        """
        Run one detection that failed (or had no) known-identity match
        through both unmatched-face pipelines.

        The pre-existing, always-on VisitorStore/VisitorMatcher pipeline
        (_process_unknown_visitor) always runs, unchanged. The opt-in
        AUTO_REGISTER_UNKNOWN_VISITORS pipeline (_process_auto_register)
        additionally runs only when get_auto_register() is True -- when it
        is False (the default), this is exactly the call this method
        replaces, with nothing else added: zero behavior change.

        The two pipelines are independent: neither reads the other's state,
        and a face can be tracked by both (e.g. logged as an 'UNK-0001'
        unknown visitor AND, separately, on its way to becoming
        'Visitor_xxxx') at once.
        """
        self._process_unknown_visitor(frame, det, embedding, camera_id, timestamp)
        if embedding is not None and self.get_auto_register():
            self._process_auto_register(det, embedding, camera_id, timestamp)

    def _process_unknown_visitor(
        self,
        frame: np.ndarray,
        det: Detection,
        embedding: Optional[np.ndarray],
        camera_id: str,
        timestamp: float,
    ) -> None:
        """
        Run a detection that failed (or had no) known-identity match through
        the unknown-visitor pipeline and surface the outcome to the UI.

        Only called from _handle_unmatched -- never from the accepted-match
        branch -- so it can only ever affect a detection the known-identity
        path had already given up on.

        Args:
            frame: BGR source frame.
            det: The originating Detection.
            embedding: Already-computed embedding for this crop, or None if
                the crop was unusable (nothing to match/enroll in that case).
            camera_id: Source identifier for the session-window dedupe guard.
            timestamp: Capture time.
        """
        if embedding is None:
            return
        try:
            outcome = self.visitor_matcher.process(embedding, det, frame, camera_id, timestamp)
        except Exception:  # noqa: BLE001 - a visitor-pipeline failure must not affect matching
            logger.exception("Unknown-visitor pipeline failed on a detection; continuing")
            return

        # 'new'/'returning' always emit -- app.py needs the alert banner to
        # update live even on frames that didn't write anything (a returning
        # visitor still in their session window). 'uncertain' only emits when
        # the cooldown actually let it log something; the alternative is
        # firing this signal (and the UI-thread panel refresh it triggers)
        # on every single pass a borderline face is in view.
        if outcome.kind in ("new", "returning") or (outcome.kind == "uncertain" and outcome.logged):
            self.visitor_event.emit(outcome)
        elif outcome.kind == "rejected":
            logger.debug("Visitor quality gate rejected a detection: %s", outcome.reason)

    def _touch_auto_registered_last_seen(self, identity_id: int, timestamp: float) -> None:
        """
        Throttled last_seen_at update for an auto-registered identity.

        Only reachable when AUTO_REGISTER_UNKNOWN_VISITORS is enabled and
        the accepted match was itself auto-registered (see the call site in
        _match_all) -- feeds AUTO_REGISTERED_VISITOR_RETENTION_DAYS cleanup
        so a still-active visitor can be told apart from a stale one.
        Throttled the same way _log_known_sighting is, so a returning
        auto-registered visitor standing in frame doesn't cost a SQLite
        write on every single inference pass.
        """
        last_touch = self._auto_register_touch_at.get(identity_id)
        if last_touch is not None and (timestamp - last_touch) < config.VISITOR_TOUCH_THROTTLE_S:
            return
        self._auto_register_touch_at[identity_id] = timestamp
        try:
            self.db.touch_last_seen(identity_id, timestamp)
        except Exception:  # noqa: BLE001 - a last_seen write must not affect matching
            logger.exception(
                "Failed to update last_seen_at for auto-registered identity id=%s", identity_id
            )

    def _process_auto_register(
        self,
        det: Detection,
        embedding: np.ndarray,
        camera_id: str,
        timestamp: float,
    ) -> None:
        """
        Track an unmatched face and, once it has persisted for at least
        config.VISITOR_MIN_SIGHTING_SECONDS, promote it into a new known
        identity (config.AUTO_REGISTER_UNKNOWN_VISITORS).

        Only ever called from _handle_unmatched, and only when
        get_auto_register() is True -- this whole method (and everything it
        does: tracking, writing to self.db, emitting a
        'visitor_registered' event) is unreachable when the flag is off.

        Disabled for video sources for the same reason manual enrollment is
        (see request_enrollment and rules.md section 7): test footage must
        never enter the identity gallery. Silent, not logged -- this runs on
        every unmatched detection and would otherwise spam the log for the
        entire duration of a video-mode session.
        """
        if self.is_video_source:
            return
        try:
            candidate, persisted_s = self._auto_register_tracker.observe(embedding, timestamp)
            if persisted_s < config.VISITOR_MIN_SIGHTING_SECONDS:
                return

            visitor_name = f"{config.VISITOR_ID_PREFIX}{uuid.uuid4().hex[:8]}"
            identity_id = self.db.add_identity(visitor_name, candidate.embedding, is_auto_registered=True)
            self._auto_register_tracker.discard(candidate)
            logger.info(
                "Auto-registered visitor '%s' (id=%s) on %s after %.1fs of persistence",
                visitor_name, identity_id, camera_id, persisted_s,
            )
            self._emit_event(
                f"Visitor auto-registered: {visitor_name}",
                0.0,
                False,
                det.box,
                event_type="visitor_registered",
            )
        except Exception:  # noqa: BLE001 - an auto-register failure must not affect matching
            logger.exception("Auto-register pipeline failed on a detection; continuing")

    # ------------------------------------------------------------------
    # Multi-shot enrollment (worker-thread only)
    # ------------------------------------------------------------------
    def _emit_event(
        self,
        name: str,
        similarity: float,
        matched: bool,
        box: Optional[np.ndarray] = None,
        event_type: str = "recognition",
    ) -> None:
        """
        Push one activity-log row to the UI thread.

        Args:
            name: Text shown in the Identity column.
            similarity: Cosine similarity, or 0.0 for status rows.
            matched: Drives the row colour and the MATCH/UNKNOWN status.
            box: Associated face box; a zero box is used when there isn't one.
            event_type: See RecognitionEvent.event_type. Defaults to
                "recognition" so every pre-existing call site (enrollment
                progress/result rows) is unaffected.
        """
        self.detection_event.emit(
            RecognitionEvent(
                timestamp=time.time(),
                name=name,
                similarity=similarity,
                matched=matched,
                box=box if box is not None else np.zeros(4, dtype=np.float32),
                event_type=event_type,
            )
        )

    def _begin_enrollment(self, name: str) -> None:
        """
        Open a multi-shot enrollment session for `name`.

        A request that arrives while another session is still collecting is
        dropped with a warning rather than interleaving two sets of samples.

        Args:
            name: Identity label requested from the UI.
        """
        if self._enrollment is not None:
            logger.warning(
                "Enrollment for '%s' ignored: capture for '%s' still in progress",
                name,
                self._enrollment.name,
            )
            return
        self._enrollment = _EnrollmentSession(name=name)
        self._emit_event(f"Capturing: {name} (0/{config.ENROLLMENT_SAMPLE_COUNT})", 0.0, False)

    def _collect_enrollment_sample(
        self,
        detections: List[Detection],
        embeddings: List[Optional[np.ndarray]],
        recognizer: FaceRecognizer,
    ) -> None:
        """
        Advance the active enrollment session by one inference frame.

        Takes the largest detection whose confidence clears
        config.ENROLLMENT_MIN_CONFIDENCE and banks its embedding; frames with
        no face, a low-confidence face, or an unusable crop are skipped
        without consuming a sample slot (they still count toward the
        ENROLLMENT_MAX_FRAMES budget, so a user who walks away can't leave the
        session collecting forever). Finalizes once enough samples are in.

        Note that detections below MIN_DETECTION_CONFIDENCE_FOR_MATCH arrive
        here with a None embedding (never embedded at all), so they are
        skipped by the same guard that skips unusable crops.

        Args:
            detections: Boxes for the current inference frame.
            embeddings: Embeddings parallel to `detections`, from _match_all.
            recognizer: Caller's local model reference, forwarded to
                _finalize_enrollment so teardown can't null it mid-call.
        """
        session = self._enrollment
        if session is None:
            return

        session.frames_seen += 1

        candidates = [
            (det, emb)
            for det, emb in zip(detections, embeddings)
            if emb is not None and det.confidence >= config.ENROLLMENT_MIN_CONFIDENCE
        ]
        if candidates:
            det, embedding = max(
                candidates,
                key=lambda pair: (pair[0].box[2] - pair[0].box[0])
                * (pair[0].box[3] - pair[0].box[1]),
            )
            session.samples.append(embedding)
            self._emit_event(
                f"Capturing: {session.name} "
                f"({len(session.samples)}/{config.ENROLLMENT_SAMPLE_COUNT})",
                float(det.confidence),
                False,
                det.box,
            )

        if len(session.samples) >= config.ENROLLMENT_SAMPLE_COUNT:
            self._finalize_enrollment(session, recognizer)
        elif session.frames_seen >= config.ENROLLMENT_MAX_FRAMES:
            self._abort_enrollment(session)

    def _finalize_enrollment(
        self, session: _EnrollmentSession, recognizer: FaceRecognizer
    ) -> None:
        """
        Average the collected embeddings, re-normalize, and persist.

        The mean of unit vectors is not a unit vector, so the average is put
        back on the unit sphere via FaceRecognizer.normalize before storage --
        every cosine comparison downstream assumes unit length.

        Args:
            session: The completed session; cleared before returning.
            recognizer: The caller's local model reference. Used instead of
                self.recognizer so no path in the inference pass depends on
                the attribute still being set during teardown.
        """
        self._enrollment = None
        averaged = np.mean(np.stack(session.samples, axis=0), axis=0)
        embedding = recognizer.normalize(averaged)
        try:
            self.db.add_identity(session.name, embedding)
        except Exception as exc:  # noqa: BLE001 - a bad write must not kill the thread
            logger.exception("Failed to persist enrollment for '%s'", session.name)
            self._emit_event(f"Enrollment failed: {session.name} ({exc})", 0.0, False)
            return
        self._emit_event(f"Enrolled: {session.name}", 1.0, True)
        logger.info(
            "Enrolled '%s' from %d averaged samples", session.name, len(session.samples)
        )

    def _abort_enrollment(self, session: _EnrollmentSession) -> None:
        """
        End a session that ran out of frames before collecting enough samples.

        Args:
            session: The timed-out session; cleared before returning.
        """
        self._enrollment = None
        logger.warning(
            "Enrollment for '%s' timed out after %d frames with %d/%d usable samples",
            session.name,
            session.frames_seen,
            len(session.samples),
            config.ENROLLMENT_SAMPLE_COUNT,
        )
        self._emit_event(
            f"Enrollment failed: {session.name} "
            f"(only {len(session.samples)}/{config.ENROLLMENT_SAMPLE_COUNT} good frames)",
            0.0,
            False,
        )
