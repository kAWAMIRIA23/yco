"""
Unit tests for matcher.FaceMatcher -- the ONNX-pipeline matching policy
(crop-size gate, strict-Unknown match contract, enrollment averaging).

Deliberately does not re-test EmbeddingDatabase.find_best_match's gallery
scan itself (already covered indirectly by tests/test_auto_register.py and
tests/test_visitor_reid.py) -- only the policy matcher.py adds on top of it.

Run with:  python -m unittest tests.test_matcher -v
"""
import os
import tempfile
import unittest

import numpy as np

from database import EmbeddingDatabase
from matcher import FaceMatcher


class TestCropSizeGate(unittest.TestCase):
    def test_small_crop_rejected(self) -> None:
        box = np.array([0.0, 0.0, 63.0, 63.0], dtype=np.float32)
        self.assertTrue(FaceMatcher.is_crop_too_small(box))

    def test_crop_at_exactly_min_size_accepted(self) -> None:
        box = np.array([0.0, 0.0, 64.0, 64.0], dtype=np.float32)
        self.assertFalse(FaceMatcher.is_crop_too_small(box))

    def test_narrow_crop_rejected_even_if_tall(self) -> None:
        # Width alone below the gate must reject, regardless of height.
        box = np.array([0.0, 0.0, 40.0, 200.0], dtype=np.float32)
        self.assertTrue(FaceMatcher.is_crop_too_small(box))

    def test_custom_min_size(self) -> None:
        box = np.array([0.0, 0.0, 50.0, 50.0], dtype=np.float32)
        self.assertFalse(FaceMatcher.is_crop_too_small(box, min_size=32))


class TestAverageEmbeddings(unittest.TestCase):
    def test_result_is_unit_norm(self) -> None:
        rng = np.random.default_rng(0)
        embeddings = [rng.normal(size=512).astype(np.float32) for _ in range(5)]
        averaged = FaceMatcher.average_embeddings(embeddings)
        self.assertAlmostEqual(float(np.linalg.norm(averaged)), 1.0, places=5)

    def test_identical_embeddings_average_to_themselves(self) -> None:
        rng = np.random.default_rng(1)
        base = rng.normal(size=512).astype(np.float32)
        base /= np.linalg.norm(base)
        averaged = FaceMatcher.average_embeddings([base, base, base])
        np.testing.assert_allclose(averaged, base, atol=1e-5)

    def test_pre_normalizes_each_input_before_averaging(self) -> None:
        # A vector with a much larger raw magnitude must not dominate the
        # average just because it wasn't L2-normalized before averaging.
        rng = np.random.default_rng(2)
        unit_a = rng.normal(size=512).astype(np.float32)
        unit_a /= np.linalg.norm(unit_a)
        scaled_a = unit_a * 100.0  # same direction, huge magnitude
        unit_b = rng.normal(size=512).astype(np.float32)
        unit_b /= np.linalg.norm(unit_b)

        averaged = FaceMatcher.average_embeddings([scaled_a, unit_b])
        expected = FaceMatcher.average_embeddings([unit_a, unit_b])
        np.testing.assert_allclose(averaged, expected, atol=1e-5)

    def test_empty_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            FaceMatcher.average_embeddings([])


class TestMatch(unittest.TestCase):
    def setUp(self) -> None:
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        os.remove(self.db_path)  # EmbeddingDatabase creates it fresh
        self.db = EmbeddingDatabase(db_path=self.db_path)

    def tearDown(self) -> None:
        self.db.close()
        for suffix in ("", "-wal", "-shm"):
            path = self.db_path + suffix
            if os.path.exists(path):
                os.remove(path)

    def test_none_embedding_is_unknown(self) -> None:
        matcher = FaceMatcher(self.db, threshold=0.5)
        self.assertIsNone(matcher.match(None))

    def test_empty_gallery_is_unknown(self) -> None:
        matcher = FaceMatcher(self.db, threshold=0.5)
        query = np.ones(512, dtype=np.float32) / np.sqrt(512)
        self.assertIsNone(matcher.match(query))

    def test_below_threshold_is_strictly_unknown_no_fallback(self) -> None:
        rng = np.random.default_rng(3)
        enrolled = rng.normal(size=512).astype(np.float32)
        enrolled /= np.linalg.norm(enrolled)
        self.db.add_identity("Alice", enrolled)

        # Nearly orthogonal query -- similarity close to 0, well under any
        # sane threshold, so this must come back None, not "best effort".
        orthogonal = rng.normal(size=512).astype(np.float32)
        orthogonal -= np.dot(orthogonal, enrolled) * enrolled
        orthogonal /= np.linalg.norm(orthogonal)

        matcher = FaceMatcher(self.db, threshold=0.5)
        self.assertIsNone(matcher.match(orthogonal))

    def test_above_threshold_matches(self) -> None:
        rng = np.random.default_rng(4)
        enrolled = rng.normal(size=512).astype(np.float32)
        enrolled /= np.linalg.norm(enrolled)
        self.db.add_identity("Bob", enrolled)

        matcher = FaceMatcher(self.db, threshold=0.5)
        result = matcher.match(enrolled)  # identical vector -> similarity 1.0
        self.assertIsNotNone(result)
        self.assertEqual(result["name"], "Bob")


if __name__ == "__main__":
    unittest.main()
