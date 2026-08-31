"""
SQLite-backed store for unknown-visitor re-identification.

Deliberately a *separate* module and a *separate* sqlite3 connection from
database.EmbeddingDatabase, even though both point at the same
config.DATABASE_PATH file: the goal is that this feature can be added,
audited or removed without touching a single line of the existing known-
identity enrollment/matching code path. Multiple connections to the same
SQLite file are safe (SQLite itself serializes writers); this module takes
its own lock the same way EmbeddingDatabase does, for the same reason.

Schema is additive-only (CREATE TABLE IF NOT EXISTS, no ALTER/DROP on
existing tables), so running this against an already-deployed database.db
just adds three new tables and leaves `identities` untouched.

Table shapes follow the spec with two intentional additions, both isolated
to the new `sightings` table so the existing three-table shape stays honest
about what's stored:
  * `sightings.embedding` -- an uncertain sighting has nowhere else to keep
    its embedding for later manual confirm/promote, since it doesn't (yet)
    belong to any visitor's template.
  * `sightings.review_status` -- backs the manual confirm/reject review
    queue ('pending' | 'confirmed' | 'rejected'); only meaningful for
    subject_type='uncertain' rows.
"""
import os
import sqlite3
import struct
import threading
import time
from dataclasses import dataclass
from typing import List, NamedTuple, Optional, Tuple

import numpy as np

import config
from utils import ensure_parent_dir, setup_logger

logger = setup_logger(__name__)


class VisitorRecord(NamedTuple):
    id: str
    first_seen_at: float
    last_seen_at: float
    sighting_count: int
    status: str
    merged_into_id: Optional[str]
    thumbnail_path: Optional[str]


@dataclass
class UncertainSighting:
    sighting_id: int
    camera_id: Optional[str]
    similarity_score: Optional[float]
    timestamp: float
    thumbnail_path: Optional[str]
    embedding: Optional[np.ndarray]
    review_status: str


def _pack(embedding: np.ndarray) -> bytes:
    """Serialize an embedding to a little-endian float32 blob."""
    vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if vec.shape[0] != config.EMBEDDING_DIM:
        raise ValueError(f"Expected a {config.EMBEDDING_DIM}-D embedding, got {vec.shape[0]}")
    return struct.pack(f"<{config.EMBEDDING_DIM}f", *vec.tolist())


def _unpack(blob: bytes) -> np.ndarray:
    """Deserialize a stored blob back into an embedding."""
    return np.array(struct.unpack(f"<{config.EMBEDDING_DIM}f", blob), dtype=np.float32)


class VisitorStore:
    """Thread-safe persistence for anonymous-visitor re-identification."""

    def __init__(self, db_path: str = config.DATABASE_PATH) -> None:
        """
        Open (creating if needed) the unknown-visitor tables in the shared
        identity database file.

        Args:
            db_path: Same file EmbeddingDatabase uses; its parent directory
                is created if missing.
        """
        self.db_path = db_path
        ensure_parent_dir(self.db_path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        # WAL mode lets readers (the UI thread) and the writer (the
        # inference thread) proceed without blocking each other, and avoids
        # a full fsync-style commit on every single insert -- this store is
        # written to from the inference hot path, where that cost is felt
        # as frame lag. synchronous=NORMAL is the standard safe pairing with
        # WAL (still durable against an app crash; only an OS-level power
        # loss could lose the last commit, an acceptable trade for a local
        # desktop app).
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self) -> None:
        """Create the unknown-visitor tables if this is a fresh database file."""
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS unknown_visitors (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT UNIQUE NOT NULL,
                    first_seen_at REAL NOT NULL,
                    last_seen_at REAL NOT NULL,
                    sighting_count INTEGER NOT NULL DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'active',
                    merged_into_id TEXT,
                    thumbnail_path TEXT
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS unknown_embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    visitor_id TEXT NOT NULL REFERENCES unknown_visitors(id),
                    embedding BLOB NOT NULL,
                    quality_score REAL,
                    captured_at REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sightings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    visitor_id TEXT,
                    subject_type TEXT NOT NULL,
                    similarity_score REAL,
                    camera_id TEXT,
                    timestamp REAL NOT NULL,
                    thumbnail_path TEXT,
                    embedding BLOB,
                    review_status TEXT NOT NULL DEFAULT 'pending'
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_unknown_embeddings_visitor "
                "ON unknown_embeddings(visitor_id)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sightings_visitor_camera "
                "ON sightings(visitor_id, camera_id)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sightings_review "
                "ON sightings(subject_type, review_status)"
            )

    # ------------------------------------------------------------------
    # Visitor lifecycle
    # ------------------------------------------------------------------
    def create_visitor(
        self,
        embedding: np.ndarray,
        quality_score: Optional[float],
        thumbnail_path: Optional[str],
        timestamp: float,
    ) -> str:
        """
        Persist a brand-new visitor with its first template embedding.

        Args:
            embedding: L2-normalized (EMBEDDING_DIM,) vector.
            quality_score: Blur-variance (or other) score at capture time.
            thumbnail_path: Path to the saved face-crop thumbnail, if any.
            timestamp: Capture time (time.time()-style float).

        Returns:
            The new visitor id, formatted "UNK-0001"-style.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO unknown_visitors "
                "(id, first_seen_at, last_seen_at, sighting_count, status, thumbnail_path) "
                "VALUES ('', ?, ?, 1, 'active', ?)",
                (timestamp, timestamp, thumbnail_path),
            )
            seq = cur.lastrowid
            visitor_id = f"UNK-{seq:04d}"
            self._conn.execute(
                "UPDATE unknown_visitors SET id = ? WHERE seq = ?", (visitor_id, seq)
            )
            self._conn.execute(
                "INSERT INTO unknown_embeddings (visitor_id, embedding, quality_score, captured_at) "
                "VALUES (?, ?, ?, ?)",
                (visitor_id, _pack(embedding), quality_score, timestamp),
            )
        logger.info("New unknown visitor enrolled: %s", visitor_id)
        return visitor_id

    def add_embedding(
        self,
        visitor_id: str,
        embedding: np.ndarray,
        quality_score: Optional[float],
        timestamp: float,
    ) -> None:
        """Append one more template embedding for an existing visitor."""
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO unknown_embeddings (visitor_id, embedding, quality_score, captured_at) "
                "VALUES (?, ?, ?, ?)",
                (visitor_id, _pack(embedding), quality_score, timestamp),
            )

    def count_embeddings(self, visitor_id: str) -> int:
        """Return how many template embeddings a visitor currently has."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM unknown_embeddings WHERE visitor_id = ?", (visitor_id,)
            ).fetchone()
        return int(row[0]) if row else 0

    def get_all_embeddings(self) -> List[Tuple[str, np.ndarray]]:
        """
        Load every template embedding for every active visitor.

        Returns:
            (visitor_id, embedding) pairs, unpacked and ready to stack into
            visitor_matcher's in-memory match matrix. Only 'active' visitors
            are included -- merged/promoted visitors' embeddings stay in the
            table for history but should no longer be matchable directly.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT e.visitor_id, e.embedding FROM unknown_embeddings e "
                "JOIN unknown_visitors v ON v.id = e.visitor_id "
                "WHERE v.status = 'active'"
            ).fetchall()
        return [(r[0], _unpack(r[1])) for r in rows]

    def get_visitor(self, visitor_id: str) -> Optional[VisitorRecord]:
        """Load one visitor record by id, or None if it doesn't exist."""
        with self._lock:
            row = self._conn.execute(
                "SELECT id, first_seen_at, last_seen_at, sighting_count, status, "
                "merged_into_id, thumbnail_path FROM unknown_visitors WHERE id = ?",
                (visitor_id,),
            ).fetchone()
        return VisitorRecord(*row) if row else None

    def list_visitors(self, status: str = "active") -> List[VisitorRecord]:
        """List visitors with the given status, most recently seen first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, first_seen_at, last_seen_at, sighting_count, status, "
                "merged_into_id, thumbnail_path FROM unknown_visitors "
                "WHERE status = ? ORDER BY last_seen_at DESC",
                (status,),
            ).fetchall()
        return [VisitorRecord(*r) for r in rows]

    # ------------------------------------------------------------------
    # Sightings / visits
    # ------------------------------------------------------------------
    def get_last_session_start(self, visitor_id: str, camera_id: Optional[str]) -> Optional[float]:
        """
        Return the timestamp of the visitor's most recent *logged* sighting
        on this camera, or None if there isn't one.

        Used by visitor_matcher to decide whether a new detection starts a
        new session (a "visit") or is a repeat within the same one. Reads
        against `sightings` rather than `unknown_visitors.last_seen_at`
        because the latter is updated on every single matching frame while
        sightings rows are only written at session boundaries (see
        touch_visitor) -- exactly the "was the last *session* recent" signal
        the dedupe guard needs.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT MAX(timestamp) FROM sightings "
                "WHERE visitor_id = ? AND camera_id IS ? AND subject_type = 'unknown'",
                (visitor_id, camera_id),
            ).fetchone()
        return row[0] if row and row[0] is not None else None

    def touch_visitor(self, visitor_id: str, timestamp: float, increment: bool) -> int:
        """
        Update a visitor's last_seen_at, optionally counting a new visit.

        Args:
            visitor_id: Visitor to update.
            timestamp: New last_seen_at value.
            increment: True to count this as a new session (visit); False to
                only refresh last_seen_at (a repeat sighting within the same
                session window).

        Returns:
            The visitor's sighting_count after this update.
        """
        with self._lock, self._conn:
            if increment:
                self._conn.execute(
                    "UPDATE unknown_visitors SET last_seen_at = ?, sighting_count = sighting_count + 1 "
                    "WHERE id = ?",
                    (timestamp, visitor_id),
                )
            else:
                self._conn.execute(
                    "UPDATE unknown_visitors SET last_seen_at = ? WHERE id = ?",
                    (timestamp, visitor_id),
                )
            row = self._conn.execute(
                "SELECT sighting_count FROM unknown_visitors WHERE id = ?", (visitor_id,)
            ).fetchone()
        return int(row[0]) if row else 0

    def log_sighting(
        self,
        visitor_id: Optional[str],
        subject_type: str,
        similarity_score: Optional[float],
        camera_id: Optional[str],
        timestamp: float,
        thumbnail_path: Optional[str] = None,
        embedding: Optional[np.ndarray] = None,
    ) -> int:
        """
        Record one sighting event.

        Args:
            visitor_id: Matched UNK id, or None for a known-identity sighting.
            subject_type: 'known' | 'unknown' | 'uncertain'.
            similarity_score: Cosine similarity at match time, if applicable.
            camera_id: Source identifier (camera index or video filename).
            timestamp: Event time.
            thumbnail_path: Optional face-crop thumbnail for this sighting.
            embedding: Only stored for subject_type='uncertain', so a later
                manual confirm can promote it without a fresh capture.

        Returns:
            The new sightings.id row id.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO sightings "
                "(visitor_id, subject_type, similarity_score, camera_id, timestamp, "
                " thumbnail_path, embedding, review_status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')",
                (
                    visitor_id,
                    subject_type,
                    similarity_score,
                    camera_id,
                    timestamp,
                    thumbnail_path,
                    _pack(embedding) if embedding is not None else None,
                ),
            )
            return cur.lastrowid

    def list_uncertain_sightings(self) -> List[UncertainSighting]:
        """List all 'uncertain' sightings still awaiting manual review."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, camera_id, similarity_score, timestamp, thumbnail_path, "
                "embedding, review_status FROM sightings "
                "WHERE subject_type = 'uncertain' AND review_status = 'pending' "
                "ORDER BY timestamp DESC"
            ).fetchall()
        return [
            UncertainSighting(
                sighting_id=r[0],
                camera_id=r[1],
                similarity_score=r[2],
                timestamp=r[3],
                thumbnail_path=r[4],
                embedding=_unpack(r[5]) if r[5] is not None else None,
                review_status=r[6],
            )
            for r in rows
        ]

    def resolve_uncertain_sighting(self, sighting_id: int, review_status: str) -> None:
        """Mark a reviewed 'uncertain' sighting as 'confirmed' or 'rejected'."""
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE sightings SET review_status = ? WHERE id = ?",
                (review_status, sighting_id),
            )

    # ------------------------------------------------------------------
    # Promote / merge
    # ------------------------------------------------------------------
    def promote_visitor(self, visitor_id: str, name: str, identity_db) -> int:
        """
        Turn a visitor into a named known identity, carrying its stored
        embeddings over instead of requiring a fresh live enrollment capture.

        Args:
            visitor_id: Visitor to promote.
            name: Identity label to enroll under.
            identity_db: The shared database.EmbeddingDatabase instance
                (existing known-identity store); this is the one place the
                two galleries touch, and only through its public
                add_identity API -- no known-identity table is written to
                directly from here.

        Returns:
            The new `identities.id` row id.

        Raises:
            ValueError: If the visitor doesn't exist or has no embeddings.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT embedding FROM unknown_embeddings WHERE visitor_id = ?", (visitor_id,)
            ).fetchall()
        if not rows:
            raise ValueError(f"Visitor '{visitor_id}' has no stored embeddings to promote")

        vectors = np.stack([_unpack(r[0]) for r in rows], axis=0)
        averaged = np.mean(vectors, axis=0)
        norm = np.linalg.norm(averaged)
        normalized = (averaged / norm if norm > 1e-8 else averaged).astype(np.float32)

        identity_id = identity_db.add_identity(name, normalized)

        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE unknown_visitors SET status = 'promoted' WHERE id = ?", (visitor_id,)
            )
        logger.info(
            "Promoted visitor %s to known identity '%s' (id=%s) from %d templates",
            visitor_id, name, identity_id, len(rows),
        )
        return identity_id

    def merge_visitors(self, from_id: str, into_id: str) -> None:
        """
        Fold `from_id` into `into_id`: move its embeddings and sightings,
        combine visit stats, and mark `from_id` as merged.

        Args:
            from_id: Visitor whose history is absorbed.
            into_id: Visitor that keeps its identity and gains the history.

        Raises:
            ValueError: If either visitor doesn't exist, or from_id == into_id.
        """
        if from_id == into_id:
            raise ValueError("Cannot merge a visitor into itself")

        with self._lock, self._conn:
            source = self._conn.execute(
                "SELECT first_seen_at, last_seen_at, sighting_count FROM unknown_visitors WHERE id = ?",
                (from_id,),
            ).fetchone()
            target = self._conn.execute(
                "SELECT first_seen_at, last_seen_at, sighting_count FROM unknown_visitors WHERE id = ?",
                (into_id,),
            ).fetchone()
            if source is None or target is None:
                raise ValueError(f"Both visitors must exist to merge ({from_id} -> {into_id})")

            # Move children first, so nothing is ever left pointing at a
            # visitor that no longer owns it -- the FK-shaped invariant the
            # merge-correctness tests check.
            self._conn.execute(
                "UPDATE unknown_embeddings SET visitor_id = ? WHERE visitor_id = ?",
                (into_id, from_id),
            )
            self._conn.execute(
                "UPDATE sightings SET visitor_id = ? WHERE visitor_id = ?",
                (into_id, from_id),
            )

            merged_first_seen = min(source[0], target[0])
            merged_last_seen = max(source[1], target[1])
            merged_count = source[2] + target[2]
            self._conn.execute(
                "UPDATE unknown_visitors SET first_seen_at = ?, last_seen_at = ?, sighting_count = ? "
                "WHERE id = ?",
                (merged_first_seen, merged_last_seen, merged_count, into_id),
            )
            self._conn.execute(
                "UPDATE unknown_visitors SET status = 'merged', merged_into_id = ? WHERE id = ?",
                (into_id, from_id),
            )
        logger.info("Merged visitor %s into %s", from_id, into_id)

    # ------------------------------------------------------------------
    # Retention
    # ------------------------------------------------------------------
    def purge_stale_visitors(self, retention_days: Optional[int] = None) -> int:
        """
        Delete visitors (and their embeddings/sightings/thumbnails) with no
        sighting in `retention_days`.

        This is a callable maintenance function only -- nothing in the app
        calls it automatically. Wire it to a menu action, a scheduled task,
        or run it manually.

        Args:
            retention_days: Overrides config.VISITOR_RETENTION_DAYS.

        Returns:
            The number of visitors purged.
        """
        cutoff = time.time() - (retention_days or config.VISITOR_RETENTION_DAYS) * 86400

        with self._lock:
            stale = self._conn.execute(
                "SELECT id, thumbnail_path FROM unknown_visitors "
                "WHERE last_seen_at < ? AND status = 'active'",
                (cutoff,),
            ).fetchall()

        for visitor_id, thumbnail_path in stale:
            if thumbnail_path and os.path.isfile(thumbnail_path):
                try:
                    os.remove(thumbnail_path)
                except OSError:
                    logger.warning("Could not remove thumbnail '%s' for %s", thumbnail_path, visitor_id)

        with self._lock, self._conn:
            for visitor_id, _ in stale:
                self._conn.execute("DELETE FROM unknown_embeddings WHERE visitor_id = ?", (visitor_id,))
                self._conn.execute("DELETE FROM sightings WHERE visitor_id = ?", (visitor_id,))
                self._conn.execute("DELETE FROM unknown_visitors WHERE id = ?", (visitor_id,))

        if stale:
            logger.info("Purged %d stale visitor(s) (no sighting in %s days)",
                        len(stale), retention_days or config.VISITOR_RETENTION_DAYS)
        return len(stale)

    def close(self) -> None:
        """Close the SQLite connection. Called from MainWindow.closeEvent."""
        with self._lock:
            self._conn.close()
