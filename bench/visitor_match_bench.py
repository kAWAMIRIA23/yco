"""
Benchmark: VisitorMatcher._best_match must stay under 50ms for a 2000-
embedding gallery on CPU-only hardware (config.VISITOR_MATCH_THRESHOLD /
REVIEW_THRESHOLD are cosine similarities against exactly this matrix).

Run with:  python bench/visitor_match_bench.py

Uses a duck-typed fake store instead of real SQLite so the benchmark
measures only the matmul + reduction path (get_all_embeddings() is a plain
in-memory list, matching what VisitorStore.get_all_embeddings() returns).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from visitor_matcher import VisitorMatcher  # noqa: E402

GALLERY_SIZE = 2000
EMBEDDING_DIM = 512
ITERATIONS = 200
BUDGET_MS = 50.0


class _FakeStore:
    """Duck-typed stand-in for VisitorStore -- only get_all_embeddings is used."""

    def __init__(self, rows):
        self._rows = rows

    def get_all_embeddings(self):
        return self._rows


def _random_gallery(n: int, dim: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        vec = rng.normal(size=dim).astype(np.float32)
        vec /= np.linalg.norm(vec)
        # A handful of visitors with multiple templates, like real usage.
        visitor_id = f"UNK-{(i // 3) + 1:04d}"
        rows.append((visitor_id, vec))
    return rows


def main() -> int:
    rows = _random_gallery(GALLERY_SIZE, EMBEDDING_DIM)
    matcher = VisitorMatcher(_FakeStore(rows))

    rng = np.random.default_rng(1)
    queries = []
    for _ in range(ITERATIONS):
        q = rng.normal(size=EMBEDDING_DIM).astype(np.float32)
        q /= np.linalg.norm(q)
        queries.append(q)

    # Warm-up: force the initial matrix build outside the timed loop, since
    # "reload only when the gallery changes" means steady-state matches
    # never pay this cost.
    matcher._best_match(queries[0])

    timings_ms = []
    for q in queries:
        start = time.perf_counter()
        matcher._best_match(q)
        timings_ms.append((time.perf_counter() - start) * 1000.0)

    timings_ms.sort()
    p50 = timings_ms[len(timings_ms) // 2]
    p99 = timings_ms[int(len(timings_ms) * 0.99)]
    worst = timings_ms[-1]

    print(f"Gallery: {GALLERY_SIZE} embeddings ({len(matcher._unique_ids)} visitors), "
          f"{EMBEDDING_DIM}-D, {ITERATIONS} queries")
    print(f"p50={p50:.3f}ms  p99={p99:.3f}ms  worst={worst:.3f}ms  budget={BUDGET_MS:.0f}ms")

    if worst >= BUDGET_MS:
        print(f"FAIL: worst-case match time {worst:.3f}ms exceeds the {BUDGET_MS:.0f}ms budget")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
