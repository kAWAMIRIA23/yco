"""
Unit tests for AUTO_REGISTER_UNKNOWN_VISITORS: the opt-in, off-by-default
feature that promotes a persisting unmatched face straight into the known-
identity gallery (database.EmbeddingDatabase), as a distinct code path from
the always-on VisitorStore/VisitorMatcher re-identification feature covered
by test_visitor_reid.py.

Covers:
  * database.py migration safety (a pre-existing DB file without the new
    columns gets them added, not broken) and the new is_auto_registered /
    last_seen_at-aware methods.
  * camera_worker._AutoRegisterTracker's in-memory persistence/merge/prune
    logic in isolation.
  * CameraWorker-level integration: with the flag OFF (the default), the
    new pipeline is a complete no-op -- no gallery writes, no
    'visitor_registered' events, byte-for-byte the same as before this
    feature existed. With it ON, a face that persists for
    VISITOR_MIN_SIGHTING_SECONDS+ gets promoted, a single stray sighting
    does not, a returning auto-registered visitor matches through the
    unmodified find_best_match() path, and video sources are refused
    exactly like manual enrollment is (rules.md section 7: test footage
    never enters the identity gallery).

Run with:  python -m unittest tests.test_auto_register -v

Uses a temporary SQLite file per test, never the real data/embeddings.db.
"""
import os
import struct
import tempfile
import time
import unittest

import numpy as np

import config
from database import EmbeddingDatabase
from detector import Detection
from camera_worker import CameraWorker, _AutoRegisterTracker

EMBEDDING_DIM = config.EMBEDDING_DIM


def _unit_vector(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=EMBEDDING_DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def _make_detection() -> Detection:
    return Detection(
        box=np.array([10, 10, 150, 150], dtype=np.float32),
        confidence=0.95,
        class_id=0,
        class_name="face",
    )


def _blank_frame() -> np.ndarray:
    return np.zeros((300, 300, 3), dtype=np.uint8)


class DatabaseMigrationTests(unittest.TestCase):
    """A DB file created before this feature existed must upgrade cleanly."""

    def setUp(self) -> None:
        self.path = tempfile.mktemp(suffix=".db")

    def tearDown(self) -> None:
        if os.path.exists(self.path):
            os.remove(self.path)

    def _create_legacy_db(self) -> None:
        import sqlite3

        conn = sqlite3.connect(self.path)
        conn.execute(
            """
            CREATE TABLE identities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                embedding BLOB NOT NULL,
                enrolled_at REAL NOT NULL
            )
            """
        )
        vec = _unit_vector(0)
        blob = struct.pack(f"<{EMBEDDING_DIM}f", *vec.tolist())
        conn.execute(
            "INSERT INTO identities (name, embedding, enrolled_at) VALUES (?, ?, ?)",
            ("Alice", blob, time.time()),
        )
        conn.commit()
        conn.close()

    def test_legacy_db_gains_new_columns_without_losing_data(self) -> None:
        self._create_legacy_db()
        db = EmbeddingDatabase(db_path=self.path)
        try:
            rows = db.get_all()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].name, "Alice")
            self.assertFalse(rows[0].is_auto_registered)
            self.assertIsNone(rows[0].last_seen_at)
        finally:
            db.close()

    def test_migration_is_idempotent(self) -> None:
        self._create_legacy_db()
        db1 = EmbeddingDatabase(db_path=self.path)
        db1.close()
        # Re-opening an already-migrated file must not raise
        # "duplicate column name".
        db2 = EmbeddingDatabase(db_path=self.path)
        db2.close()


class DatabaseAutoRegisterMethodTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = tempfile.mktemp(suffix=".db")
        self.db = EmbeddingDatabase(db_path=self.path)

    def tearDown(self) -> None:
        self.db.close()
        if os.path.exists(self.path):
            os.remove(self.path)

    def test_add_identity_default_is_not_auto_registered(self) -> None:
        identity_id = self.db.add_identity("Bob", _unit_vector(1))
        row = [i for i in self.db.get_all() if i.id == identity_id][0]
        self.assertFalse(row.is_auto_registered)

    def test_add_identity_auto_registered_flag_round_trips(self) -> None:
        identity_id = self.db.add_identity("Visitor_abcd1234", _unit_vector(2), is_auto_registered=True)
        row = [i for i in self.db.get_all() if i.id == identity_id][0]
        self.assertTrue(row.is_auto_registered)

    def test_find_best_match_reports_auto_registered_without_special_casing(self) -> None:
        vec = _unit_vector(3)
        self.db.add_identity("Visitor_xyz", vec, is_auto_registered=True)
        match = self.db.find_best_match(vec, config.DEFAULT_MATCH_THRESHOLD)
        self.assertIsNotNone(match)
        self.assertTrue(match["is_auto_registered"])
        self.assertEqual(match["name"], "Visitor_xyz")

    def test_rename_identity_clears_auto_registered_flag(self) -> None:
        identity_id = self.db.add_identity("Visitor_will_rename", _unit_vector(4), is_auto_registered=True)
        self.db.rename_identity(identity_id, "Jane Doe")
        row = [i for i in self.db.get_all() if i.id == identity_id][0]
        self.assertEqual(row.name, "Jane Doe")
        self.assertFalse(row.is_auto_registered)

    def test_list_stale_auto_registered_filters_by_retention_and_flag(self) -> None:
        vec = _unit_vector(5)
        fresh_id = self.db.add_identity("Visitor_fresh", vec, is_auto_registered=True)
        stale_id = self.db.add_identity("Visitor_stale", _unit_vector(6), is_auto_registered=True)
        manual_id = self.db.add_identity("Manually Enrolled", _unit_vector(7), is_auto_registered=False)

        self.db.touch_last_seen(fresh_id, time.time())
        self.db.touch_last_seen(stale_id, time.time() - 40 * 86400)
        # manual_id: never touched, enrolled "now" -- must not appear even
        # though last_seen_at is NULL, because it isn't auto-registered.

        stale = self.db.list_stale_auto_registered(retention_days=30)
        stale_ids = {i.id for i in stale}
        self.assertIn(stale_id, stale_ids)
        self.assertNotIn(fresh_id, stale_ids)
        self.assertNotIn(manual_id, stale_ids)


class AutoRegisterTrackerTests(unittest.TestCase):
    """In-memory persistence tracking, independent of any DB/UI/thread state."""

    def test_first_sighting_creates_a_candidate_with_zero_persistence(self) -> None:
        tracker = _AutoRegisterTracker()
        _, persisted = tracker.observe(_unit_vector(1), timestamp=100.0)
        self.assertEqual(persisted, 0.0)

    def test_repeated_sightings_of_the_same_face_accumulate_persistence(self) -> None:
        # Gap must stay under _AutoRegisterTracker._STALE_TIMEOUT_S (2.0s),
        # same as a real camera re-observing the same face every inference
        # pass -- see test_stale_candidate_is_pruned_... for the gap-exceeds-
        # timeout case, which is intentionally different behavior.
        tracker = _AutoRegisterTracker()
        face = _unit_vector(1)
        cand1, _ = tracker.observe(face, timestamp=100.0)
        cand2, persisted = tracker.observe(face, timestamp=101.5)
        self.assertIs(cand1, cand2)
        self.assertAlmostEqual(persisted, 1.5)

    def test_different_faces_are_tracked_as_separate_candidates(self) -> None:
        tracker = _AutoRegisterTracker()
        cand_a, _ = tracker.observe(_unit_vector(1), timestamp=100.0)
        cand_b, persisted_b = tracker.observe(_unit_vector(999), timestamp=100.1)
        self.assertIsNot(cand_a, cand_b)
        self.assertEqual(persisted_b, 0.0)

    def test_stale_candidate_is_pruned_and_does_not_inherit_first_seen_at(self) -> None:
        tracker = _AutoRegisterTracker()
        face = _unit_vector(1)
        cand1, _ = tracker.observe(face, timestamp=200.0)
        gap = _AutoRegisterTracker._STALE_TIMEOUT_S + 1.0
        cand2, persisted = tracker.observe(face, timestamp=200.0 + gap)
        self.assertIsNot(cand1, cand2)
        self.assertEqual(persisted, 0.0)

    def test_discard_removes_only_the_given_candidate(self) -> None:
        tracker = _AutoRegisterTracker()
        cand_a, _ = tracker.observe(_unit_vector(1), timestamp=100.0)
        cand_b, _ = tracker.observe(_unit_vector(999), timestamp=100.1)
        tracker.discard(cand_a)
        self.assertEqual(len(tracker._candidates), 1)
        self.assertIs(tracker._candidates[0], cand_b)


class CameraWorkerAutoRegisterIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = tempfile.mktemp(suffix=".db")
        self.db = EmbeddingDatabase(db_path=self.path)
        self.det = _make_detection()

    def tearDown(self) -> None:
        self.db.close()
        if os.path.exists(self.path):
            os.remove(self.path)

    def _persist_face(self, worker: CameraWorker, face: np.ndarray, start: float, frames: int = 30, step: float = 0.15):
        """Feed the same face through _handle_unmatched across simulated frames."""
        events = []
        worker.detection_event.connect(lambda e: events.append(e))
        for i in range(frames):
            worker._handle_unmatched(_blank_frame(), self.det, face, "cam0", timestamp=start + i * step)
        return events

    def test_default_off_is_a_complete_no_op(self) -> None:
        worker = CameraWorker(db=self.db, video_path=None)
        self.assertFalse(worker.get_auto_register(), "AUTO_REGISTER_UNKNOWN_VISITORS must default to OFF")

        before = len(self.db.get_all())
        events = self._persist_face(worker, _unit_vector(1), start=1000.0)
        after = len(self.db.get_all())

        self.assertEqual(before, after, "identities table must be untouched when the flag is off")
        self.assertFalse(any(e.event_type == "visitor_registered" for e in events))

    def test_persisting_face_is_promoted_once_enabled(self) -> None:
        worker = CameraWorker(db=self.db, video_path=None)
        worker.set_auto_register(True)

        face = _unit_vector(2)
        events = self._persist_face(worker, face, start=2000.0)

        registered = [e for e in events if e.event_type == "visitor_registered"]
        self.assertEqual(len(registered), 1)
        self.assertTrue(registered[0].name.startswith(f"Visitor auto-registered: {config.VISITOR_ID_PREFIX}"))
        # Must not reuse the manual-enrollment string.
        self.assertNotIn("Enrolled:", registered[0].name)

        auto_rows = [i for i in self.db.get_all() if i.is_auto_registered]
        self.assertEqual(len(auto_rows), 1)

    def test_single_stray_sighting_is_not_promoted(self) -> None:
        worker = CameraWorker(db=self.db, video_path=None)
        worker.set_auto_register(True)
        events = []
        worker.detection_event.connect(lambda e: events.append(e))

        worker._handle_unmatched(_blank_frame(), self.det, _unit_vector(3), "cam0", timestamp=3000.0)

        self.assertFalse(any(e.event_type == "visitor_registered" for e in events))
        self.assertEqual(len([i for i in self.db.get_all() if i.is_auto_registered]), 0)

    def test_video_source_never_writes_to_the_gallery(self) -> None:
        worker = CameraWorker(db=self.db, video_path="fake_test_video.mp4")
        worker.set_auto_register(True)
        self.assertTrue(worker.is_video_source)

        before = len(self.db.get_all())
        events = self._persist_face(worker, _unit_vector(4), start=4000.0)
        after = len(self.db.get_all())

        self.assertEqual(before, after, "video sources must never enter the identity gallery (rules.md #7)")
        self.assertFalse(any(e.event_type == "visitor_registered" for e in events))

    def test_returning_auto_registered_visitor_matches_via_unmodified_find_best_match(self) -> None:
        face = _unit_vector(5)
        identity_id = self.db.add_identity(f"{config.VISITOR_ID_PREFIX}deadbeef", face, is_auto_registered=True)

        match = self.db.find_best_match(face, config.DEFAULT_MATCH_THRESHOLD)
        self.assertIsNotNone(match)
        self.assertEqual(match["identity_id"], identity_id)
        self.assertTrue(match["is_auto_registered"])

    def test_last_seen_touch_is_throttled(self) -> None:
        worker = CameraWorker(db=self.db, video_path=None)
        worker.set_auto_register(True)
        identity_id = self.db.add_identity(f"{config.VISITOR_ID_PREFIX}deadbeef", _unit_vector(6), is_auto_registered=True)

        t0 = time.time()
        worker._touch_auto_registered_last_seen(identity_id, t0)
        touched_once = [i for i in self.db.get_all() if i.id == identity_id][0].last_seen_at
        self.assertIsNotNone(touched_once)

        worker._touch_auto_registered_last_seen(identity_id, t0 + 0.1)
        touched_twice = [i for i in self.db.get_all() if i.id == identity_id][0].last_seen_at
        self.assertEqual(touched_once, touched_twice, "a second touch inside the throttle window must be a no-op")


if __name__ == "__main__":
    unittest.main()
