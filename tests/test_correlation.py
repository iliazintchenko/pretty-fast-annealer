"""run() with labels on signed couplings (correlation clustering, any number of labels): the pair chains', the plateau
walk's and the joins' energy against a recount, the exact optimum on small random signed graphs against every set
partition, and the split on small levels. No data.
Usage: PYTHONPATH=. python tests/test_correlation.py"""
import ctypes

import numpy as np
from scipy.sparse import csr_matrix

import uhps
from oracles import growth_strings
from uhps import anneal
from uhps._anneal.bindings import _lib
from uhps._anneal.labels import _Labels


def signed(n, p, rng):
    """A random signed graph: each pair coupled with probability p, weight normal; symmetric CSR couplings."""
    i, j = np.triu_indices(n, 1)
    keep = rng.random(len(i)) < p
    i, j, w = i[keep], j[keep], rng.normal(size=keep.sum())
    return csr_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n))


def energy(J, x):
    J = J.tocoo()
    return 0.5 * float(J.data[x[J.row] == x[J.col]].sum())


rng = np.random.default_rng(5)

# the pair chains' energy against a recount
for t in range(20):
    J = signed(40, 0.2, rng)
    level = _Labels(J.tocsr(), np.zeros((40, 0)), 40)
    x = rng.integers(0, 6, 40).astype(np.int32)
    e0 = energy(J, x)
    cnt = np.bincount(x, minlength=40).astype(np.int32)
    e = ctypes.c_double(e0)
    _lib.uhps_labels_pairs(40, level.ptr, level.idx, level.w, 40, x, cnt, 4, 64, ctypes.byref(e), 0, 0.0)
    assert abs(e.value - energy(J, x)) < 1e-9 and e.value <= e0 + 1e-12, (e.value, energy(J, x), e0)
    assert np.array_equal(cnt, np.bincount(x, minlength=40))
print("pair chains: energy and counts ok")

# the plateau walk on +-1 edges with one unit factor (cluster editing's form): never above its start, and no single
# move lowers the state it ends in
for t in range(20):
    J = signed(40, 0.3, rng)
    J.data = np.where(J.data > 0, -2.0, 0.0)
    J.eliminate_zeros()
    level = _Labels(J.tocsr(), np.ones((40, 1)), 40)
    x = np.arange(40, dtype=np.int32)
    e0 = level.energy(x)
    level.plateau(x, rng, lambda s: False)
    e = level.energy(x)
    assert e <= e0 + 1e-12, (e, e0)
    for r in range(40):
        for v in set(x.tolist()) | set(np.setdiff1d(np.arange(40), x)[:1].tolist()):
            y = x.copy(); y[r] = v
            assert level.energy(y) >= e - 1e-9, (r, v)
print("plateau walk: ends at a local minimum of single moves")

# joins: the energy updated exactly, never above the start, no two values left with a negative coupling sum between
# them
for t in range(40):
    J = signed(40, 0.2, rng)
    level = _Labels(J.tocsr(), np.zeros((40, 0)), 40)
    x = (np.arange(40) if t % 2 else rng.integers(0, 12, 40)).astype(np.int32)
    e0 = energy(J, x)
    e = ctypes.c_double(e0)
    _lib.uhps_labels_joins(40, level.ptr, level.idx, level.w, 40, x, 0.3 * (t % 3), t + 1, ctypes.byref(e))
    v, xi = np.unique(x, return_inverse=True)
    C = J.tocoo()
    M = np.zeros((len(v), len(v)))
    np.add.at(M, (xi[C.row], xi[C.col]), C.data)
    np.fill_diagonal(M, 0.0)
    assert abs(e.value - energy(J, x)) < 1e-9 and e.value <= e0 + 1e-12 and M.min() >= -1e-12, \
        (e.value, energy(J, x), e0, M.min())
print("joins: energy and no negative pair left ok")

# exact optima: n = 9 (21147 partitions), 12 graphs x 4 seeds
P = np.array(list(growth_strings(9)))
for t in range(12):
    J = signed(9, 0.6, rng)
    C = J.tocoo()
    same = P[:, C.row] == P[:, C.col]
    best = 0.5 * (same * C.data).sum(axis=1).min()
    for seed in range(4):
        x = uhps.anneal.run(J, labels=10**9, num_steps=20_000, seed=seed)
        assert abs(energy(J, x) - best) < 1e-9, (t, seed, energy(J, x), best)
print("exact optima: 12 graphs x 4 seeds on n = 9")

# the split on levels of at most LABEL_ALL variables (every value a candidate there): its clusters stay inside the
# values, and runs with labels above n and factors of either sign return a state of values 0 .. labels - 1
for t in range(60):
    n = int(rng.integers(3, anneal.LABEL_ALL + 1))
    J = signed(n, 0.6, rng)
    U = rng.normal(0, 0.5, (n, 1))
    x = rng.integers(0, int(rng.integers(1, n + 1)), n).astype(np.int32)
    y = _Labels(J, U, n).split(x, rng)
    assert all(len(np.unique(x[y == c])) == 1 for c in np.unique(y)), (t, x, y)
    x = uhps.anneal.run(J, labels=10 * n, factors=U, num_steps=50 * n, seed=t)
    assert len(x) == n and x.min() >= 0 and x.max() < 10 * n, (t, n, x)
print("split inside values on small levels: ok")
