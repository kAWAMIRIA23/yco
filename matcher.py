"""
Known-identity matching and multi-frame enrollment averaging for the
ONNX-backend pipeline (detector.ONNXFaceDetector + recognizer.FaceRecognizer).

Deliberately thin: the actual gallery scan + cosine similarity comparison
already lives in database.EmbeddingDatabase.find_best_match, shared with the
existing torch/Ultralytics pipeline in camera_worker.py. Reimplementing that
scan here would give the two backends two different sources of truth for
what "a match" means, and camera_worker.py's version is already exercised
by tests/. This module owns only the policy specific to the flow described
in this project's ONNX-migration spec: the minimum-crop-size gate, the
strict "no best-guess fallback" Unknown contract, and per-enrollment
embedding averaging.
"""
from typing import List, Optional

import numpy as np

import config
from database import EmbeddingDatabase
from utils import setup_logger

logger = setup_logger(__name__)


class FaceMatcher:
    """Cosine-similarity matcher over an EmbeddingDatabase gallery."""

    def __init__(
        self,
        database: EmbeddingDatabase,
        threshold: float = config.MATCHER_DEFAULT_THRESHOLD,
    ) -> None:
        """
        Args:
            database: Gallery of enrolled identities to match against.
            threshold: Minimum cosine similarity to accept a match. Defaults
                to config.MATCHER_DEFAULT_THRESHOLD -- an UNVALIDATED
                starting point (see the config.py comment above that
                constant). Re-tune once real embeddings are flowing.
        """
        self.database = database
        self.threshold = threshold

    @staticmethod
    def is_crop_too_small(
        box: np.ndarray, min_size: int = config.MATCHER_MIN_CROP_SIZE
    ) -> bool:
        """
        Reject a detection box before it is even embedded.

        Args:
            box: [x1, y1, x2, y2] pixel box, already clamped by the detector.
            min_size: Minimum width/height in pixels (default
                config.MATCHER_MIN_CROP_SIZE == 64; see that constant's
                comment for why 64 and not 32).

        Returns:
            True if either dimension is below `min_size`.
        """
        x1, y1, x2, y2 = box
        return (x2 - x1) < min_size or (y2 - y1) < min_size

    def match(self, embedding: Optional[np.ndarray]) -> Optional[dict]:
        """
        Match one embedding against the gallery.

        Args:
            embedding: L2-normalized (EMBEDDING_DIM,) vector, or None (e.g.
                a crop that failed preprocessing) -- always reported Unknown.

        Returns:
            {"name", "identity_id", "similarity", "is_auto_registered"} if
            the best gallery candidate's cosine similarity clears
            self.threshold, otherwise None ("Unknown"). No best-guess
            fallback: a below-threshold best candidate is discarded
            entirely, not returned with a caveat.
        """
        if embedding is None:
            return None
        return self.database.find_best_match(embedding, self.threshold)

    @staticmethod
    def average_embeddings(embeddings: List[np.ndarray]) -> np.ndarray:
        """
        Combine several per-frame embeddings from one enrollment session
        into a single gallery template.

        Args:
            embeddings: 3-5 embeddings (config.MATCHER_ENROLLMENT_MIN_SAMPLES
                .. MATCHER_ENROLLMENT_MAX_SAMPLES) of the same person from
                distinct quality-gated frames. Each is L2-normalized
                individually before averaging -- the mean of already-unit
                vectors is not itself a unit vector, so skipping this step
                would silently bias the template toward whichever input
                frame happened to have larger raw magnitude.

        Returns:
            A single L2-normalized (EMBEDDING_DIM,) float32 vector.

        Raises:
            ValueError: If `embeddings` is empty.
        """
        if not embeddings:
            raise ValueError("average_embeddings requires at least one embedding")

        normalized = [e / (np.linalg.norm(e) + 1e-8) for e in embeddings]
        mean = np.mean(normalized, axis=0)
        return (mean / (np.linalg.norm(mean) + 1e-8)).astype(np.float32)
