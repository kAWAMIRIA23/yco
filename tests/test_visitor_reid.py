"""
Unit tests for unknown-visitor re-identification: the quality gate, the
three matching threshold branches, the session-window dedupe guard, and
merge correctness (no orphaned embeddings/sightings).

Run with:  python -m unittest tests.test_visitor_reid -v

Uses a temporary SQLite file per test (VisitorStore accepts db_path
explicitly) so nothing here touches the real data/embeddings.db, and patches
config.VISITOR_THUMBNAIL_DIR to a temp directory so no thumbnail files leak
into the project's data/ folder.
"""
import os
import shutil
import tempfile
import unittest

import numpy as np

import config
from detector import Detection
from visitor_matcher import VisitorMatcher
from visitor_quality import check_quality
from visitor_store import VisitorStore

EMBEDDING_DIM = config.EMBEDDING_DIM


def _unit_vector(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=EMBEDDING_DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def _with_similarity(base: np.ndarray, target_sim: float, seed: int) -> np.ndarray:
    """Construct a unit vector whose cosine similarity to `base` is exactly `target_sim`."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=base.shape[0]).astype(np.float32)
    v -= np.dot(v, base) * base
    v /= np.linalg.norm(v)
    theta = np.arccos(np.clip(target_sim, -1.0, 1.0))
    out = np.cos(theta) * base + np.sin(theta) * v
    return (out / np.linalg.norm(out)).astype(np.float32)


def _make_detection(box=(50, 50, 200, 200), confidence=0.9) -> Detection:
    return Detection(
        box=np.array(box, dtype=np.float32),
        confidence=confidence,
        class_id=0,
        class_name="face",
    )


def _sharp_frame(size=(300, 300)) -> np.ndarray:
    """Random noise reads as 'sharp' to a Laplacian-variance blur check."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 255, size=(size[0], size[1], 3), dtype=np.uint8)


def _flat_frame(size=(300, 300)) -> np.ndarray:
    """A uniform frame has ~zero Laplacian variance -- reads as maximally blurry."""
    return np.full((size[0], size[1], 3), 128, dtype=np.uint8)


class QualityGateTests(unittest.TestCase):
    def test_low_confidence_rejected(self):
        result = check_quality(_sharp_frame(), np.array([50, 50, 200, 200], dtype=np.float32), 0.5)
        self.assertFalse(result.passed)
        self.assertEqual(result.reason, "confidence")

    def test_box_too_small_rejected(self):
        result = check_quality(_sharp_frame(), np.array([50, 50, 100, 100], dtype=np.float32), 0.9)
        self.assertFalse(result.passed)
        self.assertEqual(result.reason, "box_too_small")

    def test_box_touching_edge_rejected(self):
        result = check_quality(_sharp_frame(), np.array([0, 50, 150, 200], dtype=np.float32), 0.9)
        self.assertFalse(result.passed)
        self.assertEqual(result.reason, "touches_edge")

    def test_blurry_crop_rejected(self):
        result = check_quality(_flat_frame(), np.array([50, 50, 200, 200], dtype=np.float32), 0.9)
        self.assertFalse(result.passed)
        self.assertEqual(result.reason, "blurry")

    def test_sharp_in_bounds_crop_passes(self):
        result = check_quality(_sharp_frame(), np.array([50, 50, 200, 200], dtype=np.float32), 0.9)
        self.assertTrue(result.passed)
        self.assertIsNone(result.reason)


class VisitorMatchingTests(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.mkdtemp()
        self._db_path = os.path.join(self._tmpdir, "visitors.db")
        self._thumb_dir = os.path.join(self._tmpdir, "thumbs")
        self._orig_thumbnail_dir = config.VISITOR_THUMBNAIL_DIR
        config.VISITOR_THUMBNAIL_DIR = self._thumb_dir

        self.store = VisitorStore(db_path=self._db_path)
        self.matcher = VisitorMatcher(self.store)
        self.frame = _sharp_frame()
        self.detection = _make_detection()

    def tearDown(self):
        self.store.close()
        config.VISITOR_THUMBNAIL_DIR = self._orig_thumbnail_dir
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_new_visitor_created_when_gallery_empty_and_quality_passes(self):
        embedding = _unit_vector(1)
        outcome = self.matcher.process(embedding, self.detection, self.frame, "cam0", 1_000.0)

        self.assertEqual(outcome.kind, "new")
        self.assertIsNotNone(outcome.visitor_id)
        self.assertTrue(outcome.visitor_id.startswith("UNK-"))
        visitors = self.store.list_visitors()
        self.assertEqual(len(visitors), 1)
        self.assertEqual(visitors[0].sighting_count, 1)
        self.assertEqual(self.store.count_embeddings(outcome.visitor_id), 1)

    def test_low_quality_detection_with_no_gallery_match_is_rejected(self):
        embedding = _unit_vector(2)
        low_conf_detection = _make_detection(confidence=0.3)
        outcome = self.matcher.process(embedding, low_conf_detection, self.frame, "cam0", 1_000.0)

        self.assertEqual(outcome.kind, "rejected")
        self.assertEqual(outcome.reason, "confidence")
        self.assertEqual(len(self.store.list_visitors()), 0)

    def test_grey_band_logs_uncertain_without_touching_gallery(self):
        base = _unit_vector(3)
        create_outcome = self.matcher.process(base, self.detection, self.frame, "cam0", 1_000.0)
        visitor_id = create_outcome.visitor_id
        embeddings_before = self.store.count_embeddings(visitor_id)
        sighting_count_before = self.store.get_visitor(visitor_id).sighting_count

        grey_query = _with_similarity(base, 0.55, seed=100)  # inside [0.50, 0.62)
        outcome = self.matcher.process(grey_query, self.detection, self.frame, "cam0", 1_010.0)

        self.assertEqual(outcome.kind, "uncertain")
        self.assertEqual(self.store.count_embeddings(visitor_id), embeddings_before)
        self.assertEqual(self.store.get_visitor(visitor_id).sighting_count, sighting_count_before)
        uncertain = self.store.list_uncertain_sightings()
        self.assertEqual(len(uncertain), 1)
        self.assertIsNotNone(uncertain[0].embedding)

    def test_returning_visitor_match_above_threshold(self):
        base = _unit_vector(4)
        create_outcome = self.matcher.process(base, self.detection, self.frame, "cam0", 1_000.0)
        visitor_id = create_outcome.visitor_id

        close_query = _with_similarity(base, 0.90, seed=200)  # well above VISITOR_MATCH_THRESHOLD
        outcome = self.matcher.process(close_query, self.detection, self.frame, "cam0", 10_000.0)

        self.assertEqual(outcome.kind, "returning")
        self.assertEqual(outcome.visitor_id, visitor_id)
        self.assertIn("RETURNING VISITOR", outcome.alert_text)
        self.assertIn(visitor_id, outcome.alert_text)

    def test_session_window_dedupe_does_not_double_count_a_visit(self):
        base = _unit_vector(5)
        t0 = 1_000.0
        create_outcome = self.matcher.process(base, self.detection, self.frame, "cam0", t0)
        visitor_id = create_outcome.visitor_id
        self.assertEqual(self.store.get_visitor(visitor_id).sighting_count, 1)

        # Repeat sighting well inside the session window: last_seen_at moves,
        # sighting_count must NOT increment.
        t1 = t0 + 10.0
        close_query = _with_similarity(base, 0.90, seed=201)
        self.matcher.process(close_query, self.detection, self.frame, "cam0", t1)
        visitor = self.store.get_visitor(visitor_id)
        self.assertEqual(visitor.sighting_count, 1, "repeat sighting inside the session window must not count as a new visit")
        self.assertEqual(visitor.last_seen_at, t1)

        # A sighting well outside the session window is a new visit.
        t2 = t0 + config.VISITOR_SESSION_WINDOW_S + 5.0
        far_query = _with_similarity(base, 0.90, seed=202)
        self.matcher.process(far_query, self.detection, self.frame, "cam0", t2)
        visitor = self.store.get_visitor(visitor_id)
        self.assertEqual(visitor.sighting_count, 2, "a sighting outside the session window must count as a new visit")
        self.assertEqual(visitor.last_seen_at, t2)

    def test_touch_throttle_skips_db_write_within_cooldown(self):
        """
        A visitor re-matched a moment later (well inside both the session
        window and the touch-write throttle) must not cost a SQLite write --
        this is the fix for inference-thread lag on a steady returning face.
        """
        base = _unit_vector(7)
        t0 = 1_000.0
        create_outcome = self.matcher.process(base, self.detection, self.frame, "cam0", t0)
        visitor_id = create_outcome.visitor_id

        t1 = t0 + 1.0  # inside VISITOR_TOUCH_THROTTLE_S (5.0s default)
        close_query = _with_similarity(base, 0.90, seed=400)
        outcome = self.matcher.process(close_query, self.detection, self.frame, "cam0", t1)

        self.assertFalse(outcome.logged, "a throttled touch must not be reported as logged")
        self.assertEqual(outcome.visit_count, 1, "cached visit count must still be correct")
        # The DB row itself must be untouched -- proves no write happened.
        self.assertEqual(self.store.get_visitor(visitor_id).last_seen_at, t0)

    def test_uncertain_cooldown_suppresses_repeat_logging(self):
        """
        A borderline face sitting in the grey band across consecutive passes
        must only write one review-queue row per cooldown window, not one
        per pass -- this is the fix for the thumbnail-write storm.
        """
        base = _unit_vector(8)
        self.matcher.process(base, self.detection, self.frame, "cam0", 1_000.0)  # seed the gallery
        grey_query = _with_similarity(base, 0.55, seed=500)

        first = self.matcher.process(grey_query, self.detection, self.frame, "cam0", 2_000.0)
        second = self.matcher.process(grey_query, self.detection, self.frame, "cam0", 2_005.0)  # 5s later, inside cooldown

        self.assertTrue(first.logged)
        self.assertFalse(second.logged, "a repeat uncertain hit inside the cooldown must not log again")
        self.assertEqual(len(self.store.list_uncertain_sightings()), 1)

    def test_template_strengthened_up_to_cap_on_returning_visit(self):
        base = _unit_vector(6)
        create_outcome = self.matcher.process(base, self.detection, self.frame, "cam0", 1_000.0)
        visitor_id = create_outcome.visitor_id

        # Each call is a new session (>window apart) with a high-quality,
        # close-but-not-identical embedding, so every one should append a
        # template up to the configured cap.
        t = 1_000.0
        for i in range(config.VISITOR_MAX_EMBEDDINGS_PER_VISITOR + 3):
            t += config.VISITOR_SESSION_WINDOW_S + 1.0
            query = _with_similarity(base, 0.90, seed=300 + i)
            self.matcher.process(query, self.detection, self.frame, "cam0", t)

        self.assertEqual(
            self.store.count_embeddings(visitor_id), config.VISITOR_MAX_EMBEDDINGS_PER_VISITOR
        )


class MergeCorrectnessTests(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.mkdtemp()
        self._db_path = os.path.join(self._tmpdir, "visitors.db")
        self.store = VisitorStore(db_path=self._db_path)

    def tearDown(self):
        self.store.close()
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_merge_moves_embeddings_and_sightings_without_orphans(self):
        emb_a = _unit_vector(10)
        emb_b = _unit_vector(11)
        visitor_a = self.store.create_visitor(emb_a, 80.0, None, 1_000.0)
        visitor_b = self.store.create_visitor(emb_b, 80.0, None, 2_000.0)
        self.store.add_embedding(visitor_a, _unit_vector(12), 80.0, 1_100.0)
        self.store.log_sighting(visitor_a, "unknown", 0.9, "cam0", 1_100.0)
        self.store.touch_visitor(visitor_a, 1_100.0, increment=True)

        self.store.merge_visitors(visitor_a, visitor_b)

        # No embeddings or sightings left referencing the absorbed visitor.
        remaining_embeddings_a = [
            vid for vid, _ in self.store.get_all_embeddings() if vid == visitor_a
        ]
        self.assertEqual(remaining_embeddings_a, [])

        with self.store._lock:
            orphan_sightings = self.store._conn.execute(
                "SELECT COUNT(*) FROM sightings WHERE visitor_id = ?", (visitor_a,)
            ).fetchone()[0]
            orphan_embeddings = self.store._conn.execute(
                "SELECT COUNT(*) FROM unknown_embeddings WHERE visitor_id = ?", (visitor_a,)
            ).fetchone()[0]
        self.assertEqual(orphan_sightings, 0)
        self.assertEqual(orphan_embeddings, 0)

        # Everything now lives under visitor_b: b's own 1 + a's 2 (create + add_embedding).
        moved_embeddings = [vid for vid, _ in self.store.get_all_embeddings() if vid == visitor_b]
        self.assertEqual(len(moved_embeddings), 3)

        source = self.store.get_visitor(visitor_a)
        target = self.store.get_visitor(visitor_b)
        self.assertEqual(source.status, "merged")
        self.assertEqual(source.merged_into_id, visitor_b)
        self.assertEqual(target.sighting_count, 3)  # 1 (a's touch) + 1 (a init) + 1 (b init)
        self.assertEqual(target.first_seen_at, 1_000.0)
        self.assertEqual(target.last_seen_at, 2_000.0)

    def test_merge_into_self_raises(self):
        visitor_a = self.store.create_visitor(_unit_vector(20), 80.0, None, 1_000.0)
        with self.assertRaises(ValueError):
            self.store.merge_visitors(visitor_a, visitor_a)

    def test_merge_with_missing_visitor_raises(self):
        visitor_a = self.store.create_visitor(_unit_vector(21), 80.0, None, 1_000.0)
        with self.assertRaises(ValueError):
            self.store.merge_visitors(visitor_a, "UNK-9999")


if __name__ == "__main__":
    unittest.main()
