"""Synthetic identity assignment microbenchmark, run from the repository root."""

import argparse
from collections import Counter
from statistics import median
from time import perf_counter
import tracemalloc

import numpy as np
from scipy.optimize import linear_sum_assignment

from match_analysis import evaluation


def dense(pairs):
    ids = sorted({a for a, b in pairs})
    tracks = sorted({b for a, b in pairs})
    if not ids:
        return 0
    counts = np.array([[pairs[(a, b)] for b in tracks] for a in ids])
    rows, cols = linear_sum_assignment(-counts)
    return int(counts[rows, cols].sum())


def benchmark(fn, pairs):
    expected = fn(pairs)
    times = []
    for _ in range(5):
        start = perf_counter()
        result = fn(pairs)
        times.append(perf_counter() - start)
        if result != expected:
            raise RuntimeError("Inconsistent assignment")
    tracemalloc.start()
    fn(pairs)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(f"{fn.__name__}: IDTP={expected}, median={median(times):.6f}s, traced peak={peak} bytes")
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=600)
    n = parser.parse_args().size
    if not 2 <= n <= 2000:
        parser.error("choose 2 to 2000 identities")
    edges = Counter({(i, i): 10 for i in range(n)})
    edges.update({(i, (i + 1) % n): 1 for i in range(n)})
    baseline = benchmark(dense, edges)
    if benchmark(evaluation.identity_matches, edges) != baseline:
        raise RuntimeError("Sparse assignment differs from reference")
