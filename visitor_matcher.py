"""
In-memory matching engine for unknown-visitor re-identification.

Owns a single normalized (N, EMBEDDING_DIM) numpy matrix of every active
visitor's template embeddings and matches a query with one matmul, per
config's CPU-only performance target (see bench/visitor_match_bench.py). The
matrix is rebuilt lazily -- only on the first match() call after something
actually changed the gallery (a new visitor, an appended template, a
promote/merge/purge) -- never on every frame.

This module implements the five-step matching order from the spec:
  1. (done by the caller, camera_worker._match_all, against the *known*-
     identity gallery -- this module is only ever reached once that lookup
     has already failed or been rejected.)
  2. Match against every stored unknown-visitor embedding; best score per
     visitor via one matmul + a vectorized per-visitor max reduction.
  3. best >= VISITOR_MATCH_THRESHOLD -> returning visitor: bump the visit
     counter (subject to the session-window dedupe guard) and optionally
     strengthen the template.
  4. REVIEW_THRESHOLD <= best < MATCH_THRESHOLD -> 'uncertain': logged for
     manual review, gallery untouched.
  5. best < REVIEW_THRESHOLD and the quality gate passes -> brand-new
     visitor.
"""
import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PyQt5.QtCore import QMutex, QMutexLocker

import config
from detector import Detection
from utils import ensure_parent_dir, setup_logger
from visitor_quality import check_quality
from visitor_store import VisitorStore

logger = setup_logger(__name__)


@dataclass
class VisitorOutcome:
    kind: str  # 'returning' | 'new' | 'uncertain' | 'rejected'
    visitor_id: Optional[str] = None
    similarity: Optional[float] = None
    visit_count: Optional[int] = None
    first_seen_at: Optional[float] = None
    alert_text: Optional[str] = None
    box: Optional[np.ndarray] = None
    reason: Optional[str] = None  # populated for 'rejected'
    # True only when this outcome actually wrote to the store (a new
    # session, a new visitor, or a cooldown-cleared uncertain sighting).
    # camera_worker/app.py use this to skip the expensive Visitors-panel
    # SQL-refresh on the many frames that don't change anything -- the
    # banner text (alert_text) is still updated every time regardless.
    logged: bool = False


def _format_date(timestamp: float) -> str:
    return time.strftime("%d %b %Y", time.localtime(timestamp))


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _save_thumbnail(frame: np.ndarray, box: np.ndarray, prefix: str) -> Optional[str]:
    """
    Crop and save a face thumbnail to config.VISITOR_THUMBNAIL_DIR.

    Args:
        frame: BGR source frame.
        box: [x1, y1, x2, y2] pixel box.
        prefix: Filename prefix (e.g. a visitor id or "pending").

    Returns:
        The saved file path, or None if the crop was empty or the write
        failed -- a missing thumbnail is never fatal to the matching pass.
    """
    x1, y1, x2, y2 = box.astype(int)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    ensure_parent_dir(os.path.join(config.VISITOR_THUMBNAIL_DIR, "_"))
    filename = f"{prefix}_{int(time.time() * 1000)}.jpg"
    path = os.path.join(config.VISITOR_THUMBNAIL_DIR, filename)
    try:
        cv2.imwrite(path, crop)
    except Exception:  # noqa: BLE001 - a thumbnail write must never break matching
        logger.exception("Failed to save visitor thumbnail to '%s'", path)
        return None
    return path


class VisitorMatcher:
    """
    Per-CameraWorker matching engine over the shared VisitorStore.

    Not thread-safe across concurrent match() calls (none occur today --
    only the single inference thread ever calls process()), but invalidate()
    is safe from any thread since the UI thread calls it after a
    promote/merge/purge action changes the gallery out from under a running
    worker.
    """

    def __init__(self, store: VisitorStore) -> None:
        self.store = store
        self._mutex = QMutex()
        self._dirty = True
        self._matrix: Optional[np.ndarray] = None          # (N, D) float32, L2-normalized rows
        self._row_visitor_ids: List[str] = []               # parallel to matrix rows
        self._unique_ids: np.ndarray = np.array([], dtype=object)
        self._inverse: np.ndarray = np.array([], dtype=np.int64)

        # Per-visitor hot-path cache, worker-thread-owned (process() is only
        # ever called from the single inference thread). Keeps a returning
        # visitor standing in frame from paying for a SQLite round-trip on
        # every single inference pass -- see config.VISITOR_TOUCH_THROTTLE_S.
        # (first_seen_at, sighting_count, embedding_count, last_touch_at)
        self._meta_cache: dict = {}
        # Per-camera cooldown for logging 'uncertain' sightings -- otherwise
        # a face that sits right on the review-band boundary writes a
        # thumbnail + DB row on every pass it's visible for.
        self._last_uncertain_log_at: dict = {}

    def invalidate(self) -> None:
        """
        Mark the in-memory gallery matrix stale and drop the per-visitor
        metadata cache. Safe from any thread -- called both after this
        matcher's own writes and after a promote/merge/purge from the UI
        thread changes the store out from under a running worker.
        """
        with QMutexLocker(self._mutex):
            self._dirty = True
            self._meta_cache = {}

    def _is_dirty(self) -> bool:
        with QMutexLocker(self._mutex):
            return self._dirty

    def _rebuild_matrix(self) -> None:
        """Reload every active visitor's embeddings into one normalized matrix."""
        rows = self.store.get_all_embeddings()
        if not rows:
            self._matrix = None
            self._row_visitor_ids = []
            self._unique_ids = np.array([], dtype=object)
            self._inverse = np.array([], dtype=np.int64)
        else:
            ids, vecs = zip(*rows)
            matrix = np.stack(vecs).astype(np.float32)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms < 1e-8] = 1e-8
            self._matrix = matrix / norms
            self._row_visitor_ids = list(ids)
            self._unique_ids, self._inverse = np.unique(
                np.asarray(self._row_visitor_ids, dtype=object), return_inverse=True
            )
        with QMutexLocker(self._mutex):
            self._dirty = False
        logger.debug("Visitor gallery matrix rebuilt: %d embeddings, %d visitors",
                     len(self._row_visitor_ids), len(self._unique_ids))

    def _best_match(self, embedding: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Best (visitor_id, similarity) for `embedding` against the whole
        gallery in a single matmul, or (None, -1.0) if the gallery is empty.
        """
        if self._is_dirty():
            self._rebuild_matrix()
        if self._matrix is None:
            return None, -1.0

        query = embedding.astype(np.float32)
        query = query / max(float(np.linalg.norm(query)), 1e-8)

        sims = self._matrix @ query  # one matmul over the whole gallery
        maxima = np.full(len(self._unique_ids), -1.0, dtype=np.float32)
        np.maximum.at(maxima, self._inverse, sims)

        best_idx = int(np.argmax(maxima))
        return str(self._unique_ids[best_idx]), float(maxima[best_idx])

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def process(
        self,
        embedding: np.ndarray,
        detection: Detection,
        frame: np.ndarray,
        camera_id: str,
        timestamp: float,
    ) -> VisitorOutcome:
        """
        Run one detection (that already failed the known-identity match)
        through the unknown-visitor pipeline.

        Args:
            embedding: L2-normalized embedding already computed by the
                caller for the known-identity match attempt -- reused here
                rather than re-embedding the same crop.
            detection: The originating Detection (box, confidence).
            frame: BGR source frame.
            camera_id: Source identifier (camera index or video filename),
                used to scope the session-window dedupe guard per spec.
            timestamp: Capture time.

        Returns:
            A VisitorOutcome describing what happened.
        """
        visitor_id, similarity = self._best_match(embedding)

        if visitor_id is not None and similarity >= config.VISITOR_MATCH_THRESHOLD:
            return self._handle_returning(visitor_id, similarity, embedding, detection, frame, camera_id, timestamp)

        if visitor_id is not None and similarity >= config.VISITOR_REVIEW_THRESHOLD:
            return self._handle_uncertain(similarity, embedding, detection, frame, camera_id, timestamp)

        quality = check_quality(frame, detection.box, detection.confidence)
        if quality.passed:
            return self._handle_new_visitor(embedding, quality.blur_variance, detection, frame, camera_id, timestamp)

        return VisitorOutcome(kind="rejected", reason=quality.reason, box=detection.box)

    # ------------------------------------------------------------------
    # Branch handlers
    # ------------------------------------------------------------------
    def _get_meta(self, visitor_id: str, camera_id: str) -> dict:
        """
        Return this visitor's cached (first_seen_at, sighting_count,
        embedding_count, last_touch_at, session_start), fetching from the
        store and populating the cache on first access (or after
        invalidate()). Every field after this first read is maintained purely
        in memory -- see _handle_returning -- so a visitor sitting in frame
        for minutes costs one DB round trip total, not one per pass.
        """
        meta = self._meta_cache.get(visitor_id)
        if meta is not None:
            return meta
        visitor = self.store.get_visitor(visitor_id)
        meta = {
            "first_seen_at": visitor.first_seen_at if visitor else time.time(),
            "sighting_count": visitor.sighting_count if visitor else 1,
            "embedding_count": self.store.count_embeddings(visitor_id),
            "last_touch_at": 0.0,
            "session_start": self.store.get_last_session_start(visitor_id, camera_id),
        }
        self._meta_cache[visitor_id] = meta
        return meta

    def _handle_returning(
        self,
        visitor_id: str,
        similarity: float,
        embedding: np.ndarray,
        detection: Detection,
        frame: np.ndarray,
        camera_id: str,
        timestamp: float,
    ) -> VisitorOutcome:
        """
        Step 3: known unknown-visitor.

        A visitor standing in frame gets re-processed on every inference
        pass, so this leans on the in-memory meta cache to turn the common
        "still the same session, template already full" case into pure
        cache reads -- no SQLite call at all -- rather than paying for
        touch_visitor/get_visitor/count_embeddings every single pass.
        """
        meta = self._get_meta(visitor_id, camera_id)

        is_new_session = (
            meta["session_start"] is None
            or (timestamp - meta["session_start"]) >= config.VISITOR_SESSION_WINDOW_S
        )
        due_for_touch = (
            is_new_session or (timestamp - meta["last_touch_at"]) >= config.VISITOR_TOUCH_THROTTLE_S
        )

        logged = False
        if due_for_touch:
            meta["sighting_count"] = self.store.touch_visitor(visitor_id, timestamp, increment=is_new_session)
            meta["last_touch_at"] = timestamp
            if is_new_session:
                meta["session_start"] = timestamp
                thumbnail_path = _save_thumbnail(frame, detection.box, visitor_id)
                self.store.log_sighting(
                    visitor_id, "unknown", similarity, camera_id, timestamp, thumbnail_path
                )
                logged = True

        if meta["embedding_count"] < config.VISITOR_MAX_EMBEDDINGS_PER_VISITOR:
            quality = check_quality(frame, detection.box, detection.confidence)
            if quality.passed:
                self.store.add_embedding(visitor_id, embedding, quality.blur_variance, timestamp)
                meta["embedding_count"] += 1
                self.invalidate()
                # invalidate() clears the whole cache (a merge/purge from the
                # UI could have changed anyone); re-seed this visitor's entry
                # immediately so the rest of this call keeps working from it
                # instead of re-fetching mid-call.
                self._meta_cache[visitor_id] = meta

        alert_text = (
            f"RETURNING VISITOR — {visitor_id}, {_ordinal(meta['sighting_count'])} visit, "
            f"first seen {_format_date(meta['first_seen_at'])}"
        )
        return VisitorOutcome(
            kind="returning",
            visitor_id=visitor_id,
            similarity=similarity,
            visit_count=meta["sighting_count"],
            first_seen_at=meta["first_seen_at"],
            alert_text=alert_text,
            box=detection.box,
            logged=logged,
        )

    def _handle_uncertain(
        self,
        similarity: float,
        embedding: np.ndarray,
        detection: Detection,
        frame: np.ndarray,
        camera_id: str,
        timestamp: float,
    ) -> VisitorOutcome:
        """
        Step 4: grey band. Log for manual review; gallery stays untouched.

        Cooldown-gated per camera: a face sitting right on the review-band
        boundary would otherwise write a thumbnail + DB row on every single
        pass it's visible for.
        """
        last_logged = self._last_uncertain_log_at.get(camera_id)
        if last_logged is not None and (timestamp - last_logged) < config.VISITOR_UNCERTAIN_LOG_COOLDOWN_S:
            return VisitorOutcome(kind="uncertain", similarity=similarity, box=detection.box, logged=False)

        self._last_uncertain_log_at[camera_id] = timestamp
        thumbnail_path = _save_thumbnail(frame, detection.box, "uncertain")
        self.store.log_sighting(
            None, "uncertain", similarity, camera_id, timestamp, thumbnail_path, embedding=embedding
        )
        return VisitorOutcome(kind="uncertain", similarity=similarity, box=detection.box, logged=True)

    def _handle_new_visitor(
        self,
        embedding: np.ndarray,
        quality_score: Optional[float],
        detection: Detection,
        frame: np.ndarray,
        camera_id: str,
        timestamp: float,
    ) -> VisitorOutcome:
        """Step 5: nothing close enough in the gallery. Enroll a new visitor."""
        thumbnail_path = _save_thumbnail(frame, detection.box, "new")
        visitor_id = self.store.create_visitor(embedding, quality_score, thumbnail_path, timestamp)
        self.invalidate()
        self.store.log_sighting(visitor_id, "unknown", None, camera_id, timestamp, thumbnail_path)
        # Seed the meta cache immediately so the very next pass this visitor
        # is matched in (a near-certainty one frame later) is a cache hit.
        self._meta_cache[visitor_id] = {
            "first_seen_at": timestamp,
            "sighting_count": 1,
            "embedding_count": 1,
            "last_touch_at": timestamp,
            "session_start": timestamp,
        }

        alert_text = f"NEW VISITOR — {visitor_id} first seen {_format_date(timestamp)}"
        return VisitorOutcome(
            kind="new",
            visitor_id=visitor_id,
            visit_count=1,
            first_seen_at=timestamp,
            alert_text=alert_text,
            box=detection.box,
            logged=True,
        )
