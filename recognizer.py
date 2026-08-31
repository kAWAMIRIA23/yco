"""
CVLFace-based feature embedding engine (AdaFace / ArcFace backbones).

Loads a pretrained face-recognition backbone from the CVLFace Hugging Face
Hub collection, aligns/crops detected face regions to the network's expected
112x112 input, and produces L2-normalized 512-D embeddings for cosine-
similarity matching against config.EMBEDDING_DIM-sized gallery vectors.

DUAL-RUNTIME NOTE (read before "optimizing" this module)
----------------------------------------------------------
When config.INFERENCE_BACKEND == "onnx", detector.py's ONNXFaceDetector runs
the face detector through onnxruntime while this module still runs the
embedder through torch -- two separate heavy runtimes competing for the same
CPU cores in the same process, which is exactly the situation the
project's thread-budgeting design (config.CV2_RESERVED_THREADS,
ORT_INTER_OP_THREADS) tries to avoid for the detector/OpenCV split, but
cannot fully avoid here.

CVLFace's backbone was NOT exported to ONNX for this project. It ships as a
custom `transformers.AutoModel` with `trust_remote_code=True` (see
_load_model below) rather than a plain nn.Module -- the wrapper's forward
pass, its config-driven backbone construction and its relative-path model
loading all make a clean `torch.onnx.export` non-trivial to get right and
verify without also re-validating embedding quality/parity end to end,
which was out of scope for the detector-side ONNX migration this module
was touched for. If CPU contention between the two runtimes shows up as a
measured problem on target hardware (see bench/onnx_pipeline_bench.py),
the two real options are: (a) export this backbone to ONNX properly, with
numerical parity verified against the torch outputs on a real gallery
before trusting it, or (b) accept the dual-runtime cost and lean harder on
config.CV2_RESERVED_THREADS to keep OpenCV out of the way. Don't silently
attempt a partial/unverified ONNX export as a quick fix -- a silently wrong
embedding is worse than a slow correct one.
"""
import os
import sys
from typing import TYPE_CHECKING, Optional, Tuple

import cv2
import numpy as np

if TYPE_CHECKING:  # torch is imported lazily at runtime (see FaceRecognizer.__init__)
    import torch

import config
from utils import setup_logger

logger = setup_logger(__name__)

_patched_tied_weights = False


def _patch_transformers_missing_tied_weights() -> None:
    """
    CVLFace's HF `wrapper.py` (CVLFaceRecognitionModel) builds its weights
    manually inside `__init__` and never calls `self.post_init()`, so
    `all_tied_weights_keys` -- an attribute recent `transformers` releases
    (>=4.5x) expect every PreTrainedModel to have set before
    `_finalize_model_loading` runs -- is missing, raising an AttributeError
    on an otherwise fully-loaded model. Patching in a safe empty default
    only when the attribute is absent reproduces what `post_init()` would
    have set for a model with no tied weights (true for this backbone),
    without touching unrelated model classes' real tied-weight bookkeeping.
    """
    global _patched_tied_weights
    if _patched_tied_weights:
        return

    from transformers.modeling_utils import PreTrainedModel

    original = PreTrainedModel._move_missing_keys_from_meta_to_device

    def patched(
        self,
        missing_keys: object,
        device_map: object,
        device_mesh: object,
        hf_quantizer: object,
    ) -> object:
        """
        Fill in `all_tied_weights_keys` before delegating upstream.

        Args/Returns mirror the wrapped
        `PreTrainedModel._move_missing_keys_from_meta_to_device`; the signature
        is fixed by transformers and the arguments are passed straight through
        untouched.
        """
        if not hasattr(self, "all_tied_weights_keys"):
            self.all_tied_weights_keys = {}
        return original(self, missing_keys, device_map, device_mesh, hf_quantizer)

    PreTrainedModel._move_missing_keys_from_meta_to_device = patched
    _patched_tied_weights = True


class FaceRecognizer:
    """Wraps a CVLFace backbone and exposes a simple crop -> embedding API."""

    def __init__(
        self,
        backend: str = config.RECOGNIZER_BACKEND,
        device: str = config.RECOGNIZER_DEVICE,
        local_weights: str = config.RECOGNIZER_LOCAL_WEIGHTS,
    ) -> None:
        """
        Load a CVLFace backbone onto `device` and put it in eval mode.

        Args:
            backend: HF model id (or local snapshot directory) for the backbone.
            device: "cuda:N" or "cpu"; downgraded to CPU if CUDA is absent.
            local_weights: Optional path to a locally saved full nn.Module
                checkpoint, which takes priority over `backend`.

        Raises:
            RuntimeError: If the backbone cannot be resolved or loaded.
        """
        import torch

        self.device = self._resolve_device(device)
        self.backend = backend
        self.model = self._load_model(backend, local_weights)
        self.model.to(self.device)
        self.model.eval()
        self._torch = torch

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

    def _load_model(self, backend: str, local_weights: str) -> "torch.nn.Module":
        """
        Resolve a CVLFace backbone.

        Args:
            backend: HF model id or local snapshot directory.
            local_weights: Optional path to a full saved nn.Module checkpoint.

        Returns:
            A runnable torch module producing EMBEDDING_DIM-wide features.

        Raises:
            RuntimeError: If neither path yields a usable module.

        Two supported paths, in priority order:
          1. `local_weights` points at a locally downloaded checkpoint
             (.pt/.pth/.ckpt) -- loaded directly, no network access needed.
          2. Otherwise fetch the named pretrained backbone from the CVLFace
             Hugging Face Hub org (https://huggingface.co/minchul), e.g.
             "minchul/cvlface_adaface_ir101_webface12m".

        CVLFace ships its model code as a custom `transformers.AutoModel`
        (`trust_remote_code=True`, so only point this at model ids you
        trust) rather than a torch.hub entrypoint. Two rough edges in that
        remote code are worked around here rather than upstream:
          * `wrapper.py` opens `pretrained_model/model.yaml` and
            `pretrained_model/model.pt` via *relative* paths and does
            `from models import get_model` as a top-level import -- both only
            resolve correctly if the process cwd and sys.path point at the
            downloaded snapshot directory, which plain
            `AutoModel.from_pretrained(repo_id, ...)` does not guarantee. We
            snapshot-download explicitly and chdir/sys.path into it for the
            duration of the load.
          * `wrapper.py` never calls `self.post_init()`, so recent
            `transformers` releases raise on a missing `all_tied_weights_keys`
            attribute after the (successful) weight load -- see
            `_patch_transformers_missing_tied_weights`.

        Swap `backend` (config.RECOGNIZER_BACKEND) for any other checkpoint in
        the CVLFace HF collection (e.g. an ArcFace or ViT+KPRPE variant)
        without touching the rest of the pipeline -- everything downstream
        only assumes a 512-D output.
        """
        import torch

        if local_weights:
            logger.info("Loading local CVLFace checkpoint from '%s'", local_weights)
            model = torch.load(local_weights, map_location="cpu")
            if hasattr(model, "eval"):
                return model
            raise RuntimeError(
                f"'{local_weights}' did not deserialize into a runnable module. "
                "Export the checkpoint as a full torch.nn.Module (torch.save(model, ...)) "
                "rather than a state_dict, or adapt this loader to instantiate the "
                "matching architecture and load_state_dict() onto it."
            )

        try:
            from huggingface_hub import snapshot_download
            from transformers import AutoModel

            _patch_transformers_missing_tied_weights()

            snapshot_dir = backend if os.path.isdir(backend) else snapshot_download(backend)
            logger.info(
                "Loading CVLFace backbone '%s' from Hugging Face Hub snapshot at '%s'",
                backend,
                snapshot_dir,
            )

            if snapshot_dir not in sys.path:
                sys.path.insert(0, snapshot_dir)
            previous_cwd = os.getcwd()
            os.chdir(snapshot_dir)
            try:
                model = AutoModel.from_pretrained(snapshot_dir, trust_remote_code=True)
            finally:
                os.chdir(previous_cwd)
            return model
        except Exception as exc:  # noqa: BLE001 - surface a clear actionable error
            hint = ""
            if isinstance(exc, OSError) and "privilege is not held" in str(exc):
                # Windows without Developer Mode (or without admin) can't create
                # the symlinks huggingface_hub's cache uses on first download of
                # a not-yet-cached checkpoint -- confirmed on this project's own
                # Windows dev environment switching RECOGNIZER_BACKEND. Setting
                # this env var makes the hub copy files instead of symlinking.
                hint = (
                    " This looks like the Windows symlink-privilege error: set the "
                    "environment variable HF_HUB_DISABLE_SYMLINKS=1 (or enable "
                    "Developer Mode) and retry."
                )
            raise RuntimeError(
                f"Failed to load CVLFace backbone '{backend}' from Hugging Face Hub. "
                f"Check network access, that the model id is correct, and that you're "
                f"logged in via `huggingface-cli login` if the checkpoint is gated."
                f"{hint} Alternatively set config.RECOGNIZER_LOCAL_WEIGHTS to a locally "
                f"downloaded AdaFace/ArcFace checkpoint. Original error: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Pre-processing
    # ------------------------------------------------------------------
    @staticmethod
    def _expand_box(box: np.ndarray, frame_shape: Tuple[int, ...], margin: float) -> np.ndarray:
        """
        Grow a face box by a fractional margin, staying inside the frame.

        Args:
            box: [x1, y1, x2, y2] in pixels.
            frame_shape: The source frame's `.shape` tuple (H, W, C).
            margin: Fraction of box width/height to add on each side.

        Returns:
            The expanded, in-bounds box as a float32 (4,) array.
        """
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        mx, my = w * margin, h * margin
        H, W = frame_shape[:2]
        return np.array(
            [
                max(0, x1 - mx),
                max(0, y1 - my),
                min(W, x2 + mx),
                min(H, y2 + my),
            ],
            dtype=np.float32,
        )

    def preprocess(self, frame: np.ndarray, box: np.ndarray) -> Optional[np.ndarray]:
        """
        Crop `box` out of a BGR frame with margin, align to
        config.FACE_ALIGN_SIZE, normalize to [-1, 1] and return a
        [1, 3, H, W] float32 tensor ready for the backbone.

        Args:
            frame: BGR uint8 source frame.
            box: [x1, y1, x2, y2] pixel box.

        Returns:
            An NCHW float32 array, or None if the crop is degenerate (e.g. a
            zero-area box, or one that clipped fully out of frame).
        """
        expanded = self._expand_box(box, frame.shape, config.FACE_CROP_MARGIN)
        x1, y1, x2, y2 = expanded.astype(int)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        aligned = cv2.resize(crop, config.FACE_ALIGN_SIZE, interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)

        # Standard AdaFace/ArcFace normalization: pixel/127.5 - 1.0 => [-1, 1]
        normalized = (rgb / 127.5) - 1.0
        tensor = np.transpose(normalized, (2, 0, 1))          # HWC -> CHW
        tensor = np.expand_dims(tensor, axis=0)                # CHW -> NCHW
        return np.ascontiguousarray(tensor, dtype=np.float32)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def get_embedding(self, frame: np.ndarray, box: np.ndarray) -> Optional[np.ndarray]:
        """
        Full crop -> align -> normalize -> infer pipeline for one detected
        face box.

        Args:
            frame: BGR uint8 source frame.
            box: [x1, y1, x2, y2] pixel box, already clamped by the detector.

        Returns:
            An L2-normalized (EMBEDDING_DIM,) float32 unit vector suitable for
            cosine similarity via a plain dot product, or None if the box
            couldn't be cropped. Normalization is done with
            torch.nn.functional.normalize on the still-batched [1, D] tensor
            so it happens inside the same torch graph/device as inference,
            rather than as a separate numpy step after the transfer.
        """
        tensor = self.preprocess(frame, box)
        if tensor is None:
            return None

        torch = self._torch
        with torch.no_grad():
            input_tensor = torch.from_numpy(tensor).to(self.device)
            output = self.model(input_tensor)
            # Some CVLFace hub entrypoints return (embedding, norm) tuples;
            # normalize either shape down to a single feature tensor.
            if isinstance(output, (tuple, list)):
                output = output[0]
            # Force [N, D] so dim=1 is unambiguously the feature axis even if a
            # backbone returns a flat [D] vector.
            features = output.detach().float().reshape(1, -1)
            normalized = torch.nn.functional.normalize(features, p=2, dim=1)
            embedding = normalized.cpu().numpy().reshape(-1)

        if embedding.shape[0] != config.EMBEDDING_DIM:
            logger.warning(
                "Backbone '%s' produced a %d-D embedding, expected %d; "
                "check RECOGNIZER_BACKEND matches EMBEDDING_DIM.",
                self.backend,
                embedding.shape[0],
                config.EMBEDDING_DIM,
            )

        return embedding.astype(np.float32)

    def normalize(self, embedding: np.ndarray) -> np.ndarray:
        """
        Re-project an arbitrary feature vector back onto the unit sphere.

        Used after averaging several per-frame embeddings during multi-shot
        enrollment (see camera_worker._collect_enrollment_sample): the mean of
        unit vectors is not itself a unit vector, and every downstream cosine
        comparison assumes it is. Goes through
        torch.nn.functional.normalize for consistency with get_embedding.

        Args:
            embedding: A (D,) or (1, D) float array.

        Returns:
            An L2-normalized (D,) float32 vector.
        """
        torch = self._torch
        with torch.no_grad():
            tensor = torch.from_numpy(
                np.ascontiguousarray(embedding, dtype=np.float32)
            ).reshape(1, -1)
            normalized = torch.nn.functional.normalize(tensor, p=2, dim=1)
            return normalized.numpy().reshape(-1).astype(np.float32)

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """
        Cosine similarity between two embeddings.

        Args:
            a: First embedding, (D,).
            b: Second embedding, (D,).

        Returns:
            Similarity in [-1, 1]. Both inputs are re-normalized defensively so
            this stays correct for callers holding un-normalized vectors.
        """
        a_norm = a / (np.linalg.norm(a) + 1e-8)
        b_norm = b / (np.linalg.norm(b) + 1e-8)
        return float(np.dot(a_norm, b_norm))
