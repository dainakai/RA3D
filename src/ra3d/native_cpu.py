"""Optional CPU execution of the packed tree walk and frame-local triplet search."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import _native


def _blocks(rows, workers, operation):
    """Concatenate contiguous row ranges in input order, including partial final blocks."""
    count = max(1, min(32, workers, rows // 8192))
    if count == 1:
        return operation(0, rows)

    def run(part):
        return operation(rows * part // count, rows * (part + 1) // count)

    with ThreadPoolExecutor(max_workers=count) as pool:
        return b"".join(pool.map(run, range(count)))


def score(packed, matrix, device):
    """Compare in double precision and accumulate in fitted order, like the CUDA path."""
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

    words, cuts, leaves, depths, baseline = packed
    data = np.require(matrix.T, requirements=["C", "A"])

    def evaluate(start, stop):
        return _native.score(data, words, cuts, leaves, depths, float(baseline[0, 0]), start, stop)

    raw = _blocks(len(matrix), _openmp_effective_n_threads(), evaluate)
    return np.frombuffer(raw, dtype=np.float64).reshape(-1, 1)


def build_grid(points):
    """Use SciPy instead when the frame/depth range is too sparse for a direct index."""
    return _native.build_grid(np.require(points, dtype=np.float64, requirements=["C", "A"]))


def neighbors(grid, queries, bound, workers):
    data = np.require(queries, dtype=np.float64, requirements=["C", "A"])

    def query(start, stop):
        return _native.query_grid(grid, data, bound, start, stop)

    raw = _blocks(len(data), workers, query)
    return np.frombuffer(raw, dtype=np.int32).reshape(-1, 2).T
