"""Weighted graph levels must return their measured cut and the requested counts, including remainders."""
import time

import numpy as np
from scipy.sparse import csr_matrix

import uhps
from uhps._anneal.bindings import _lib
from uhps._anneal.levels import _mesh


# A chain of cliques with varying sizes. Adjacent cliques are joined by all their edges,
# so a first contraction can keep whole cliques and exact balance can require splitting one.
sizes = np.r_[np.tile([3, 2, 5, 4], 80), 3]
clique = np.repeat(np.arange(len(sizes)), sizes)
A = csr_matrix((abs(clique[:, None] - clique) <= 1) & ~np.eye(len(clique), dtype=bool))
assert _mesh(A)
n = len(clique)
for k in (4, 8, 16):
    x = np.empty(n, dtype=np.int32)
    count = np.bincount(np.arange(n) % k)
    cut = _lib.uhps_partition(n, k, A.indptr, A.indices, np.ones(A.nnz, dtype=np.int32),
                             x, 42, time.process_time() + 5, 4)
    assert cut >= 0
    assert np.array_equal(np.sort(np.bincount(x)), np.sort(count))
    u, v = A.nonzero()
    assert np.count_nonzero(x[u] != x[v]) == 2 * cut

    count = np.roll(count, k // 2)
    y = uhps.anneal.run(A, counts=count, table=1. - np.eye(k), cpu_limit=.2, seed=5)
    assert np.array_equal(np.bincount(y), count)
    print(k, cut, count)
