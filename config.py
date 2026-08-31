"""
Central configuration for the YOLOv10 + CVLFace recognition application.

Keeping every tunable in one module means detector.py, recognizer.py,
camera_worker.py and app.py never hard-code a path or a magic number --
they all import from here.
"""
import logging
import os

from utils import get_resource_path

# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
# Set LOG_LEVEL=DEBUG to see per-detection match diagnostics (raw cosine
# similarity for every attempt, including rejected ones), which is what makes
# MIN_DETECTION_CONFIDENCE_FOR_MATCH and the match threshold tunable from real
# numbers rather than guesswork.
LOG_LEVEL = getattr(
    logging, os.environ.get("LOG_LEVEL", "INFO").strip().upper(), logging.INFO
)

# --------------------------------------------------------------------------
# Detection (YOLOv8 / YOLOv10 -- Ultralytics' YOLO() wrapper exposes the same
# result.boxes.xyxy/.conf/.cls + result.names API across both families, so
# detector.py doesn't care which one is active)
# --------------------------------------------------------------------------
# Point this at a face-tuned checkpoint (e.g. "yolov10n-face.pt",
# "yolov8m-face.pt") for real face recognition. "yolov10n.pt" is the stock
# COCO checkpoint and only has a "person" class -- it is kept as the
# zero-config fallback so the app runs out of the box, but
# DETECTION_CLASSES/FALLBACK_MODE below adapt the rest of the pipeline to
# whichever weight file is actually loaded. Other checkpoints kept in
# weights/ for comparison/rollback (yolov10n-face.pt) are not deleted when
# switching the active one here.
YOLO_MODEL_PATH = os.environ.get("YOLO_MODEL_PATH", get_resource_path("weights/yolov8m-face.pt"))
# Bare alias (not a local path) so Ultralytics can auto-download it from the
# official release assets on first use if it isn't cached yet.
YOLO_FALLBACK_MODEL_PATH = os.environ.get("YOLO_FALLBACK_MODEL_PATH", "yolov10n.pt")
YOLO_CONF_THRESHOLD = 0.45
YOLO_IOU_THRESHOLD = 0.45          # active NMS threshold for YOLOv8 checkpoints; a no-op
                                    # safety net only for genuinely NMS-free YOLOv10 ones
YOLO_IMG_SIZE = 640
YOLO_DEVICE = os.environ.get("YOLO_DEVICE", "cpu")   # set YOLO_DEVICE=cuda:0 to opt back into GPU
# Class ids kept when the stock COCO checkpoint is loaded as a fallback. COCO
# class 0 is "person"; without this filter the fallback would hand all 80
# classes to the face recognizer. Ignored entirely when a real single-class
# face checkpoint is active (see YOLODetector.using_fallback).
COCO_PERSON_CLASS_IDS = {0}

# --------------------------------------------------------------------------
# Inference backend selection
# --------------------------------------------------------------------------
# "torch"  -- detector.YOLODetector (Ultralytics, YOLO_MODEL_PATH above).
# "onnx"   -- detector.ONNXFaceDetector (onnxruntime, CPUExecutionProvider
#             only, ONNX_DETECTOR_MODEL_PATH below). Selected at
#             CameraWorker.run() via detector.create_detector().
# recognizer.py is unaffected by this flag either way: CVLFace's HF
# `trust_remote_code` backbone is not exported to ONNX here (see the
# dual-runtime note at the top of recognizer.py for why), so FaceRecognizer
# (torch) is always the embedder regardless of which detector backend is
# active. That means "onnx" does not eliminate torch from the process; it
# only replaces the detector's runtime, and thread budgeting below is
# scoped accordingly.
INFERENCE_BACKEND = os.environ.get("INFERENCE_BACKEND", "torch").strip().lower()

# --------------------------------------------------------------------------
# ONNX Runtime face detector (yolov8l-face -- lindevs/yolov8-face export)
# --------------------------------------------------------------------------
# "l" is the heaviest checkpoint in this family. It has NOT been benchmarked
# here against the "n"/"s" variants on this project's target CPU-only
# hardware -- see the Required benchmark step this was built against
# (bench/onnx_pipeline_bench.py) before committing to "l" in production.
# The path is a config constant specifically so dropping to
# "yolov8n-face.onnx" or "yolov8s-face.onnx" is a one-line change here, not
# a rewrite of detector.py.
ONNX_DETECTOR_MODEL_PATH = os.environ.get(
    "ONNX_DETECTOR_MODEL_PATH", get_resource_path("yolov8l-face-lindevs.onnx")
)
ONNX_DETECTOR_IMG_SIZE = 640
# Score threshold is deliberately separate from YOLO_CONF_THRESHOLD above --
# that constant belongs to the torch/Ultralytics backend's predict() call;
# this one gates the raw ONNX output before cv2.dnn.NMSBoxes ever runs.
ONNX_DETECTOR_SCORE_THRESHOLD = float(os.environ.get("ONNX_DETECTOR_SCORE_THRESHOLD", "0.5"))
ONNX_DETECTOR_NMS_IOU_THRESHOLD = 0.45

# --------------------------------------------------------------------------
# CPU thread budgeting (ONNX backend only -- Ultralytics/torch manage their
# own internal thread pool when INFERENCE_BACKEND == "torch", so this
# section is a no-op in that mode)
# --------------------------------------------------------------------------
# OpenCV (capture/decode/resize) and ONNX Runtime both default to claiming
# every logical core on the machine. Left uncoordinated that's contention,
# not speedup, on typical Iris-Xe-class laptop CPUs (4-8 cores) -- and it
# bites harder with the "l" checkpoint's heavier compute load than it would
# with "n"/"s". detector.ONNXFaceDetector reserves this many cores for
# OpenCV/Qt via cv2.setNumThreads() and hands the rest to ORT's
# intra_op_num_threads, logging the resolved split at startup so it's
# verifiable rather than assumed. This default is a starting point for a
# quad-core machine, not a value tuned against real target hardware --
# re-measure and adjust.
CV2_RESERVED_THREADS = int(os.environ.get("CV2_RESERVED_THREADS", "2"))
# inter_op stays at 1 deliberately: this pipeline runs one ONNX graph at a
# time per frame (detector, then -- via FaceRecognizer -- the torch
# embedder), never two ORT graphs concurrently, so there is nothing for
# inter-op parallelism to actually parallelize here; raising it would only
# add scheduler overhead.
ORT_INTER_OP_THREADS = 1

# --------------------------------------------------------------------------
# matcher.py -- known-identity matching for the ONNX-backend pipeline
# --------------------------------------------------------------------------
# Starting point only -- NOT validated against this deployment's real
# embeddings. Once actual enrollment/match traffic is flowing, plot cosine
# similarity for known-same-person pairs against known-different-person
# pairs and pick the threshold sitting in the valley between the two
# distributions (the same way DEFAULT_MATCH_THRESHOLD below was intended to
# be tuned). Do not treat 0.55 as production-ready on its own.
MATCHER_DEFAULT_THRESHOLD = float(os.environ.get("MATCHER_DEFAULT_THRESHOLD", "0.55"))
# A 32px crop upsampled ~3.5x to reach FACE_ALIGN_SIZE (112x112) introduces
# enough blur/artifact to degrade embedding quality -- 64px keeps the
# upsample factor under 2x.
MATCHER_MIN_CROP_SIZE = 64
MATCHER_ENROLLMENT_MIN_SAMPLES = 3
MATCHER_ENROLLMENT_MAX_SAMPLES = 5

# --------------------------------------------------------------------------
# Recognition (CVLFace / AdaFace / ArcFace)
# --------------------------------------------------------------------------
# IR-50 (43.6M params) instead of the previous IR-101 (~65M) -- meaningfully
# faster per-face embedding on CPU-only hardware, in exchange for the
# accuracy AdaFace's larger backbone gives; trained on MS1MV2 rather than
# WebFace12M, an older/smaller dataset than the IR-101 checkpoint used.
# Revert to "minchul/cvlface_adaface_ir101_webface12m" if accuracy matters
# more than latency on your hardware.
RECOGNIZER_BACKEND = os.environ.get("RECOGNIZER_BACKEND", "minchul/cvlface_adaface_ir50_ms1mv2")
RECOGNIZER_DEVICE = os.environ.get("RECOGNIZER_DEVICE", "cpu")  # set RECOGNIZER_DEVICE=cuda:0 to opt back into GPU
RECOGNIZER_LOCAL_WEIGHTS = os.environ.get("RECOGNIZER_LOCAL_WEIGHTS", "")  # optional local .pth/.ckpt override
FACE_ALIGN_SIZE = (112, 112)       # CVLFace/AdaFace/ArcFace standard input size
EMBEDDING_DIM = 512
FACE_CROP_MARGIN = 0.20            # fractional margin added around each detected box before alignment

# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------
DEFAULT_MATCH_THRESHOLD = 0.40
MIN_MATCH_THRESHOLD = 0.35
MAX_MATCH_THRESHOLD = 0.50

# Separate, stricter gate deciding whether a detection is worth embedding and
# matching at all. YOLO_CONF_THRESHOLD (0.45) governs what counts as a
# detection; this governs what counts as a *trustworthy face crop*. The two
# are deliberately different numbers: a marginal box is often not a face, and
# with a small gallery its noisy embedding can still clear the cosine
# threshold and be confidently labelled with the only enrolled identity.
# Detections below this are reported as Unknown without being embedded.
# Raise it if unrelated objects get labelled; lower it if real faces at the
# edge of frame are being ignored.
MIN_DETECTION_CONFIDENCE_FOR_MATCH = 0.60

# Sentinel threshold meaning "return the best candidate whatever its score".
# Used to retrieve the raw similarity for logging before the real threshold is
# applied; cosine similarity of unit vectors is bounded below by -1.
ANY_SIMILARITY = -1.0

# Hard cap on how many detections get embedded and matched in a single
# inference pass. CVLFace's ir101 backbone runs each face through its own
# forward pass (see camera_worker._match_all), and measured on this project's
# CPU-fallback hardware that costs roughly 1 second *per face* -- batching
# the crops into one forward call was tested and found not to help (the
# backbone is compute-bound, not call-overhead-bound, so batched wall time
# tracked sequential wall time). A face-tuned YOLO checkpoint routinely finds
# many more real faces per frame than the old COCO "person" fallback ever
# did, so without this cap a single dense/crowd frame can turn one inference
# pass into several seconds and stall recognition well behind the live feed.
# When a frame has more faces than this, only the MAX_FACES_PER_INFERENCE_PASS
# largest (by box area -- the same size heuristic already used to pick the
# enrollment sample) are embedded/matched; the rest still get a drawn box
# (labelled "unscanned") so nothing vanishes from the preview, they just
# aren't identified that pass.
MAX_FACES_PER_INFERENCE_PASS = 8

# --------------------------------------------------------------------------
# Unknown visitor re-identification
# --------------------------------------------------------------------------
# Quality gate a detection must clear before its embedding is allowed to
# create a new visitor or strengthen an existing one's template (see
# visitor_quality.check_quality). Deliberately stricter than
# MIN_DETECTION_CONFIDENCE_FOR_MATCH above: auto-enrolling a stranger from a
# bad crop is much more costly to undo than skipping one frame.
VISITOR_QUALITY_MIN_CONFIDENCE = 0.70
VISITOR_QUALITY_MIN_BOX_SIZE = 80              # pixels, both width and height
VISITOR_QUALITY_MIN_LAPLACIAN_VARIANCE = 60.0  # blur floor -- tune from real footage
VISITOR_QUALITY_EDGE_MARGIN_PX = 2             # box within this many px of any edge is rejected

# Matching against the unknown-visitor gallery. Deliberately a separate scale
# from DEFAULT_MATCH_THRESHOLD (which only applies to enrolled known
# identities) -- the two galleries answer different questions ("who is this"
# vs. "have I seen this face before") and are tuned independently.
VISITOR_MATCH_THRESHOLD = 0.62
VISITOR_REVIEW_THRESHOLD = 0.50   # [REVIEW, MATCH) -> logged 'uncertain', gallery untouched

# A "visit" is a session, not a frame: repeat sightings of the same visitor
# on the same camera inside this window update last_seen_at but do not
# increment sighting_count.
VISITOR_SESSION_WINDOW_S = 5 * 60

# Cap on stored template embeddings per visitor, keeping per-visitor storage
# and the in-memory match matrix bounded as sightings accumulate.
VISITOR_MAX_EMBEDDINGS_PER_VISITOR = 5

# Purge visitors with no sighting in this many days (embeddings + thumbnails
# deleted too). Applied only when visitor_store.purge_stale_visitors() is
# actually called -- it is a callable maintenance function, not a background
# job wired up automatically.
VISITOR_RETENTION_DAYS = 90

# Where visitor thumbnail crops are written.
VISITOR_THUMBNAIL_DIR = get_resource_path("data/visitor_thumbnails")

# Hot-path throttles. A matched returning visitor gets re-processed on every
# single inference pass they're in frame for, and each pass was originally
# paying for a handful of synchronous SQLite round-trips (a WAL-mode local
# write is normally sub-millisecond, but on this project's measured
# CPU-only pipeline every extra blocking call on the inference thread still
# eats into the frame budget) -- these bound that cost to a fixed cadence
# instead of once per pass, independent of camera frame rate.
VISITOR_TOUCH_THROTTLE_S = 5.0        # min seconds between last_seen_at writes for the same visitor
VISITOR_UNCERTAIN_LOG_COOLDOWN_S = 10.0  # min seconds between logged 'uncertain' sightings per camera

# --------------------------------------------------------------------------
# Auto-register unknown visitors (opt-in, OFF by default)
# --------------------------------------------------------------------------
# This is a SEPARATE feature from "Unknown visitor re-identification" above
# (VisitorStore/VisitorMatcher, the UNK-xxxx grid) -- that system tracks
# unknowns in its own gallery/tables and never touches the known-identity
# `identities` table. This one, when enabled, promotes a persisting unknown
# face straight into `identities` (see database.EmbeddingDatabase.add_identity's
# is_auto_registered flag), so a returning auto-registered visitor is matched
# thereafter by the exact same find_best_match() path as any manually-
# enrolled identity -- no special-casing needed in the matching logic.
#
# Building biometric profiles of unrecognized people automatically is a
# meaningful privacy posture change, so this stays OFF unless explicitly
# turned on. Never flip this default; app.py must always show a persistent
# on-screen indicator whenever it's active.
AUTO_REGISTER_UNKNOWN_VISITORS = False

# Matching an unknown face against OTHER currently-tracked-but-unregistered
# faces only (in-memory, per camera_worker._AutoRegisterTracker) -- NOT the
# named-identity gallery, and a deliberately DIFFERENT scale from both
# DEFAULT_MATCH_THRESHOLD and VISITOR_MATCH_THRESHOLD above: this answers
# "is this still the same still-unknown person persisting across frames",
# not "who is this" or "have I seen this face before". Set stricter
# (higher) than DEFAULT_MATCH_THRESHOLD on purpose -- merging two different
# strangers into one visitor identity is a worse mistake here than failing
# to merge them (that failure mode just costs an extra Visitor_ id for the
# same person, which is harmless and correctable via Rename).
VISITOR_REAPPEARANCE_THRESHOLD = 0.45

# An unknown face must be tracked as "the same still-unknown person"
# persisting for at least this many seconds before it is promoted to a new
# registered visitor identity. Guards against a single momentary or blurry
# misdetection becoming a permanent gallery entry.
VISITOR_MIN_SIGHTING_SECONDS = 3.0

# Prefix for auto-generated visitor identity names, e.g. "Visitor_3f9a21bd".
VISITOR_ID_PREFIX = "Visitor_"

# Auto-registered identities not re-matched within this many days are
# eligible for the manual, opt-in "Clean up stale visitors" review-and-
# delete action in app.py -- see database.EmbeddingDatabase.
# list_stale_auto_registered. Deliberately NOT named VISITOR_RETENTION_DAYS:
# that name is already taken by the older, always-on visitor_store.py
# feature above (default 90, unrelated table) -- reusing it here would
# silently repoint that existing feature's retention window too.
AUTO_REGISTERED_VISITOR_RETENTION_DAYS = 30

# --------------------------------------------------------------------------
# Enrollment (multi-shot capture)
# --------------------------------------------------------------------------
# Enrollment averages embeddings across several consecutive inference frames
# instead of trusting a single frame, which smooths out momentary blur, blink
# and head-pose noise in the stored gallery vector.
ENROLLMENT_SAMPLE_COUNT = 7           # embeddings to average before persisting
ENROLLMENT_MIN_CONFIDENCE = 0.60      # detection confidence required to keep a sample
ENROLLMENT_MAX_FRAMES = 40            # give up after this many inference frames

# --------------------------------------------------------------------------
# Storage
# --------------------------------------------------------------------------
DATABASE_PATH = get_resource_path("data/embeddings.db")

# --------------------------------------------------------------------------
# Camera / worker pipeline
# --------------------------------------------------------------------------
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))
TARGET_FPS = 60
CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720

# OpenCV capture backend. "auto" lets OpenCV pick (CAP_ANY), which on this
# hardware measured ~28 fps; the Windows-specific "dshow" backend measured
# ~10 fps on the same camera *and* returned more stale post-stall frames, so
# it is deliberately NOT the default -- it is offered as an opt-out for
# webcams whose MSMF driver misbehaves. Set CAMERA_BACKEND=dshow to try it.
# Valid values: "auto", "dshow", "msmf", "v4l2".
CAMERA_BACKEND = os.environ.get("CAMERA_BACKEND", "auto").strip().lower()
# Requested driver-side queue depth. Most Windows backends reject this
# outright (cap.set returns False), which is exactly why CameraWorker drains
# the camera continuously instead of relying on it -- treat this as a first
# line of defence only, never as the fix.
CAMERA_BUFFERSIZE = 1
# How long the inference loop waits for a fresh frame before re-checking the
# stop flag. Only bounds shutdown latency; it never throttles inference.
INFERENCE_FRAME_WAIT_MS = 100
# A disconnected webcam makes cap.read() fail immediately and forever; give up
# (with a dialog) after this many consecutive failures instead of spinning.
MAX_CONSECUTIVE_READ_FAILURES = 60
READ_FAILURE_BACKOFF_S = 0.01
# How long the capture thread waits to join the inference thread on shutdown.
# This is a backstop, not the expected wait: stop() sets a cancellation flag
# that an in-flight pass checks right after detection and between faces, so
# teardown normally costs one YOLO forward pass (well under a second) and the
# join succeeds immediately.
#
# It intentionally exceeds app.MainWindow.stop_camera's own 3s wait. Joining
# is what makes clearing the models safe -- too short a timeout is exactly
# what caused the "'NoneType' has no attribute 'get_embedding'" crash on
# stop/EOF. If this backstop is ever actually reached, the models are left
# alive (see CameraWorker._shutdown) and the UI will have already logged that
# it abandoned the capture thread; that degrades to a leak, never a crash.
INFERENCE_JOIN_TIMEOUT_MS = 8000

# --------------------------------------------------------------------------
# Video-file test mode
# --------------------------------------------------------------------------
# Detection-only stress-test source: the same worker, models and pipeline as
# the live camera, just fed from a file. Enrollment stays disabled here --
# building a gallery from test footage is never the intent.
VIDEO_FILE_FILTER = (
    "Video files (*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm *.m4v *.mpg *.mpeg);;"
    "All files (*)"
)
# Used when a container reports a missing, zero or implausible frame rate.
VIDEO_FALLBACK_FPS = 30.0
VIDEO_MAX_PLAUSIBLE_FPS = 240.0
# Back-pressure cap on frames handed to the UI thread. frame_ready is a queued
# cross-thread signal, so if painting is slower than capture, Qt's event queue
# would grow without bound -- each pending event pinning a full frame buffer.
# The worker drops new frames while this many are already in flight, which
# keeps the preview live rather than letting it drift behind reality.
MAX_FRAMES_IN_FLIGHT = 2

# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
APP_NAME = "YOLO + CVLFace Recognition"
LOG_TABLE_MAX_ROWS = 500
COLOR_MATCH = (0, 200, 0)      # BGR - green
COLOR_UNKNOWN = (0, 0, 220)    # BGR - red
COLOR_UNSCANNED = (0, 165, 255)  # BGR - amber; face detected but skipped this
                                  # pass by MAX_FACES_PER_INFERENCE_PASS
COLOR_VISITOR_REGISTERED = (200, 0, 200)  # BGR - magenta; AUTO_REGISTER_UNKNOWN_VISITORS
                                            # promotion events, distinct from
                                            # COLOR_MATCH/COLOR_UNKNOWN/COLOR_UNSCANNED
