"""
Local identity store for enrolled 512-D face embeddings.

Uses SQLite (stdlib, no extra dependency, safe for a single-process desktop
app) instead of a flat embeddings.pkl so enrollment/deletion is transactional
and the file can't be silently corrupted by a partial write.
"""
import sqlite3
import struct
import threading
import time
from typing import List, NamedTuple, Optional

import numpy as np

from config import DATABASE_PATH, EMBEDDING_DIM
from utils import ensure_parent_dir, setup_logger

logger = setup_logger(__name__)


class Identity(NamedTuple):
    id: int
    name: str
    embedding: np.ndarray
    enrolled_at: float
    is_auto_registered: bool = False
    last_seen_at: Optional[float] = None


class EmbeddingDatabase:
    """
    Thread-safe wrapper around a SQLite table of (name, embedding) rows.

    Embeddings are stored as raw little-endian float32 blobs
    (EMBEDDING_DIM * 4 bytes) rather than pickle, so the file has no code
    execution surface and stays portable across Python versions.
    """

    def __init__(self, db_path: str = DATABASE_PATH) -> None:
        """
        Open (creating if needed) the SQLite identity store.

        Args:
            db_path: Resolved database file path; its parent directory is
                created if missing.

        Raises:
            sqlite3.Error: If the file cannot be opened or the schema created.
        """
        self.db_path = db_path
        ensure_parent_dir(self.db_path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        """Create the `identities` table if this is a fresh database file."""
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS identities (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    enrolled_at REAL NOT NULL
                )
                """
            )
        self._migrate_schema()

    def _migrate_schema(self) -> None:
        """
        Add columns introduced after the original schema, without disturbing
        a database file created before they existed.

        Migration-safe: checks PRAGMA table_info for each column before
        issuing its ALTER TABLE, so running this against an
        already-deployed embeddings.db just adds the missing columns (with
        their default values applied to existing rows) rather than failing
        on "duplicate column name". Backs AUTO_REGISTER_UNKNOWN_VISITORS
        (config.py) -- is_auto_registered/last_seen_at did not exist before
        that feature.
        """
        with self._lock, self._conn:
            existing_cols = {
                row[1] for row in self._conn.execute("PRAGMA table_info(identities)")
            }
            if "is_auto_registered" not in existing_cols:
                self._conn.execute(
                    "ALTER TABLE identities ADD COLUMN is_auto_registered INTEGER NOT NULL DEFAULT 0"
                )
                logger.info("Migrated identities table: added is_auto_registered column")
            if "last_seen_at" not in existing_cols:
                self._conn.execute("ALTER TABLE identities ADD COLUMN last_seen_at REAL")
                logger.info("Migrated identities table: added last_seen_at column")

    @staticmethod
    def _pack(embedding: np.ndarray) -> bytes:
        """
        Serialize an embedding to a little-endian float32 blob.

        Args:
            embedding: A vector of exactly EMBEDDING_DIM values.

        Returns:
            EMBEDDING_DIM * 4 raw bytes.

        Raises:
            ValueError: If the embedding has the wrong dimensionality.
        """
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vec.shape[0] != EMBEDDING_DIM:
            raise ValueError(f"Expected a {EMBEDDING_DIM}-D embedding, got {vec.shape[0]}")
        return struct.pack(f"<{EMBEDDING_DIM}f", *vec.tolist())

    @staticmethod
    def _unpack(blob: bytes) -> np.ndarray:
        """
        Deserialize a stored blob back into an embedding.

        Args:
            blob: EMBEDDING_DIM * 4 raw bytes as written by _pack.

        Returns:
            A float32 (EMBEDDING_DIM,) array.
        """
        return np.array(struct.unpack(f"<{EMBEDDING_DIM}f", blob), dtype=np.float32)

    def add_identity(
        self, name: str, embedding: np.ndarray, is_auto_registered: bool = False
    ) -> int:
        """
        Persist a new enrolled identity and return its row id.

        Args:
            name: Identity label.
            embedding: L2-normalized (EMBEDDING_DIM,) vector.
            is_auto_registered: True when this identity was created by the
                opt-in AUTO_REGISTER_UNKNOWN_VISITORS pipeline
                (camera_worker._process_auto_register) rather than manual
                enrollment or a Visitors-panel promotion. False (the
                default) covers every pre-existing call site unchanged.
        """
        blob = self._pack(embedding)
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO identities (name, embedding, enrolled_at, is_auto_registered) "
                "VALUES (?, ?, ?, ?)",
                (name, blob, time.time(), int(is_auto_registered)),
            )
            logger.info(
                "Enrolled identity '%s' (id=%s)%s",
                name,
                cur.lastrowid,
                " [auto-registered visitor]" if is_auto_registered else "",
            )
            return cur.lastrowid

    def rename_identity(self, identity_id: int, new_name: str) -> None:
        """
        Relabel an identity with a real name and clear its auto-registered
        flag, without touching its stored embedding.

        Lets a 'Visitor_xxxx' auto-registered entry be relabeled with a real
        name from the UI (see app.MainWindow.rename_selected_identity)
        without re-capturing/re-enrolling embeddings. Harmless no-op on the
        is_auto_registered flag for an already-manual identity.

        Args:
            identity_id: The `identities.id` to relabel. A missing id is a
                no-op, matching SQL UPDATE semantics.
            new_name: The new identity label.
        """
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE identities SET name = ?, is_auto_registered = 0 WHERE id = ?",
                (new_name, identity_id),
            )
        logger.info("Renamed identity id=%s to '%s' (cleared auto-registered flag)", identity_id, new_name)

    def touch_last_seen(self, identity_id: int, timestamp: float) -> None:
        """
        Update last_seen_at for one identity.

        Only meaningful for auto-registered identities today (see
        camera_worker._touch_auto_registered_last_seen, called only when
        AUTO_REGISTER_UNKNOWN_VISITORS is on and the match was auto-
        registered) -- it feeds list_stale_auto_registered's retention
        check. A missing id is a no-op, matching SQL UPDATE semantics.
        """
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE identities SET last_seen_at = ? WHERE id = ?", (timestamp, identity_id)
            )

    def list_stale_auto_registered(self, retention_days: float) -> List[Identity]:
        """
        List auto-registered identities not matched again within
        `retention_days`, most-stale first.

        Backs the manual, opt-in "Clean up stale visitors" review-and-delete
        action in app.py -- this method only reads; nothing in the app calls
        delete_identity() from its results without an explicit user
        confirmation per row.

        Args:
            retention_days: Cutoff window, typically
                config.AUTO_REGISTERED_VISITOR_RETENTION_DAYS.

        Returns:
            Identities where is_auto_registered is set and
            COALESCE(last_seen_at, enrolled_at) is older than the cutoff --
            an identity never matched again since enrollment is judged by
            its enrolled_at time.
        """
        cutoff = time.time() - retention_days * 86400
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, embedding, enrolled_at, is_auto_registered, last_seen_at "
                "FROM identities WHERE is_auto_registered = 1 "
                "AND COALESCE(last_seen_at, enrolled_at) < ? "
                "ORDER BY COALESCE(last_seen_at, enrolled_at) ASC",
                (cutoff,),
            ).fetchall()
        return [Identity(r[0], r[1], self._unpack(r[2]), r[3], bool(r[4]), r[5]) for r in rows]

    def delete_identity(self, identity_id: int) -> None:
        """
        Remove one enrolled identity by row id.

        Args:
            identity_id: The `identities.id` to delete. A missing id is a
                no-op, matching SQL DELETE semantics.
        """
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM identities WHERE id = ?", (identity_id,))

    def get_all(self) -> List[Identity]:
        """
        Load every enrolled identity.

        Returns:
            A list of Identity tuples with embeddings already unpacked.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, embedding, enrolled_at, is_auto_registered, last_seen_at "
                "FROM identities"
            ).fetchall()
        return [Identity(r[0], r[1], self._unpack(r[2]), r[3], bool(r[4]), r[5]) for r in rows]

    def find_best_match(self, embedding: np.ndarray, threshold: float) -> Optional[dict]:
        """
        Compare `embedding` against every enrolled identity via cosine
        similarity and return the closest one if it clears `threshold`.

        Deliberately identical for every identity regardless of
        is_auto_registered -- an auto-registered visitor identity (see
        AUTO_REGISTER_UNKNOWN_VISITORS in config.py) is matched by this
        exact same path as a manually-enrolled one, with no special-casing.

        Returns:
            {"name": str, "identity_id": int, "similarity": float,
             "is_auto_registered": bool} or None.
        """
        identities = self.get_all()
        if not identities:
            return None

        query = np.asarray(embedding, dtype=np.float32).reshape(-1)
        query_norm = query / (np.linalg.norm(query) + 1e-8)

        best_name, best_id, best_sim, best_auto = None, None, -1.0, False
        for identity in identities:
            gallery_norm = identity.embedding / (np.linalg.norm(identity.embedding) + 1e-8)
            sim = float(np.dot(query_norm, gallery_norm))
            if sim > best_sim:
                best_sim, best_name, best_id, best_auto = sim, identity.name, identity.id, identity.is_auto_registered

        if best_sim >= threshold:
            return {
                "name": best_name,
                "identity_id": best_id,
                "similarity": best_sim,
                "is_auto_registered": best_auto,
            }
        return None

    def close(self) -> None:
        """Close the SQLite connection. Called from MainWindow.closeEvent."""
        with self._lock:
            self._conn.close()
