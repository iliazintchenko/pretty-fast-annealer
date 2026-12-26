"""run() with labels: the kernel's running energy against a recount, modularity on Zachary's karate club (its optimum,
0.4198), a proper 3-colouring of an odd cycle with every value a candidate, input refusals and determinism; factors
of both signs with no couplings at their optimum. No data.
Usage: PYTHONPATH=. python tests/test_labels.py"""
import ctypes
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix

import uhps
from uhps import anneal
from uhps._anneal import labels as label_search
from uhps._anneal.bindings import _lib
from uhps._anneal.labels import _Labels

KARATE = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8), (0, 10), (0, 11), (0, 12), (0, 13), (0, 17),
          (0, 19), (0, 21), (0, 31), (1, 2), (1, 3), (1, 7), (1, 13), (1, 17), (1, 19), (1, 21), (1, 30), (2, 3), (2, 7),
          (2, 8), (2, 9), (2, 13), (2, 27), (2, 28), (2, 32), (3, 7), (3, 12), (3, 13), (4, 6), (4, 10), (5, 6), (5, 10),
          (5, 16), (6, 16), (8, 30), (8, 32), (8, 33), (9, 33), (13, 33), (14, 32), (14, 33), (15, 32), (15, 33),
          (18, 32), (18, 33), (19, 33), (20, 32), (20, 33), (22, 32), (22, 33), (23, 25), (23, 27), (23, 29), (23, 32),
          (23, 33), (24, 25), (24, 27), (24, 31), (25, 31), (26, 29), (26, 33), (27, 33), (28, 31), (28, 33), (29, 32),
          (29, 33), (30, 32), (30, 33), (31, 32), (31, 33), (32, 33)]


def graph(edges, n):
    e = np.array(edges)
    A = csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n))
    return A


def modularity(A, x):
    k = np.asarray(A.sum(axis=1)).ravel()
    m2 = k.sum()
    row, col = A.nonzero()
    return (A.data[x[row] == x[col]].sum() - (np.bincount(x, weights=k) ** 2).sum() / m2) / m2


A = graph(KARATE, 34)
k = np.asarray(A.sum(axis=1)).ravel()
U = (k / np.sqrt(k.sum()))[:, None]

# the kernel's energy against a recount, hot sweeps and a queue
level = _Labels(-A.tocsr(), U, 34)
rng = np.random.default_rng(3)
for sweeps in (5, 0):
    x = rng.integers(0, 6, 34).astype(np.int32)
    sig = np.zeros(34)
    sig[:] = np.bincount(x, weights=U[:, 0], minlength=34)
    cnt = np.bincount(x, minlength=34).astype(np.int32)
    e0 = level.energy(x)
    energy, low, best = ctypes.c_double(e0), ctypes.c_double(np.inf), x.copy()
    _lib.uhps_labels(34, level.ptr, level.idx, level.w, 1, U.reshape(-1), 34, x, sig, cnt, sweeps, 0.5, 0.5, 7, 0,
                           None, 10**6, ctypes.byref(energy), best, ctypes.byref(low), 0.0)
    assert abs(energy.value - level.energy(x)) < 1e-9, (sweeps, energy.value, level.energy(x))
    assert np.allclose(sig, np.bincount(x, weights=U[:, 0], minlength=34)) and np.array_equal(cnt, np.bincount(x, minlength=34))
    if sweeps:
        assert abs(low.value - level.energy(best)) < 1e-9
print("kernel energy: ok")

for seed in range(4):
    x = uhps.anneal.run(-A, labels=34, factors=U, num_steps=20_000, seed=seed)
    assert abs(modularity(A, x) - 0.4197896) < 1e-6, modularity(A, x)
assert np.array_equal(uhps.anneal.run(-A, labels=34, factors=U, num_steps=20_000, seed=5),
                      uhps.anneal.run(-A, labels=34, factors=U, num_steps=20_000, seed=5))
print("karate: 0.4198 on 4 of 4 seeds; deterministic")

C = graph([(i, (i + 1) % 9) for i in range(9)], 9)
x = uhps.anneal.run(C, labels=3, num_steps=10_000, seed=1)
assert all(x[i] != x[(i + 1) % 9] for i in range(9)), x
print("odd cycle: proper 3-colouring")

for bad in (dict(labels=0), dict(labels=3, fields=np.zeros(34)), dict(labels=3, sizes=np.full(34, 2))):
    try:
        uhps.anneal.run(-A, num_steps=20_000, **bad)
        raise AssertionError(bad)
    except ValueError:
        pass
for bad in (np.inf, np.nan):   # non-finite couplings or factors
    B = A.tocsr(copy=True)
    B.data[:2] = bad   # one coupling, both its entries
    for kw in (dict(couplings=-B), dict(couplings=-A, factors=np.where(np.arange(34) == 3, bad, 1.0)[:, None])):
        try:
            uhps.anneal.run(kw.pop("couplings"), labels=34, num_steps=20_000, **kw)
            raise AssertionError(bad)
        except ValueError:
            pass
print("refusals: ok")

# a finite factor whose energy overflows: the run ends (every state's energy is infinite) with a state
x = uhps.anneal.run(-A, labels=34, factors=1e200 * U, num_steps=20_000, seed=1)
assert len(x) == 34 and x.min() >= 0
print("overflowing energy: ends")

# the energy's coupling sum read from the rows is numpy's sum of the same couplings in CSR order, to the bit
rng = np.random.default_rng(9)
for n in (1, 5, 40, 300, 3000):
    M = csr_matrix(np.triu(rng.random((n, n)) < min(1.0, 20 / n), 1) * rng.normal(0, 1, (n, n)) * 10.0 ** rng.integers(-8, 9, (n, n)))
    M = (M + M.T).tocsr()
    M.sort_indices()
    level = _Labels(M, np.zeros((n, 0)), n)
    for q in (1, 2, 7, n):
        x = rng.integers(0, q, n).astype(np.int32)
        r = np.repeat(np.arange(n), np.diff(level.ptr))
        want = float(level.w[x[r] == x[level.idx]].sum())
        assert _lib.uhps_labels_same_sum(n, level.ptr, level.idx, level.w, x) == want, (n, q)
print("energy's coupling sum: numpy's, bit for bit")

# at num_steps alone the tail's moves are chosen by counted work: the same run under any process clock
real = time
timed = [mod for name, mod in sys.modules.items() if name.startswith("uhps._anneal.") and getattr(mod, "time", None) is time]


class Clock:   # the time module with a process clock that runs at a random pace
    def __init__(self, seed):
        self.t, self.rng = 0.0, np.random.default_rng(seed)

    def process_time(self):
        self.t += self.rng.exponential(0.05)
        return self.t

    def __getattr__(self, name):
        return getattr(real, name)


rng = np.random.default_rng(4)   # a geometric graph of 3000 vertices with random chords: the tail's moves keep falling
n = 3000
p = rng.random((n, 2))
D = ((p[:, None] - p[None]) ** 2).sum(-1)
e = np.array(np.triu((D < 8.0 / (np.pi * n)) | (rng.random((n, n)) < 2.0 / n), 1).nonzero()).T
G = graph(e, n)
d = np.asarray(G.sum(axis=1)).ravel()
runs, slice0 = [], anneal.LABEL_TAIL_STEPS
anneal.LABEL_TAIL_STEPS = 200   # several slices a tail
for seed in (1, 2):
    for mod in timed:
        mod.time = Clock(seed)
    runs.append((uhps.anneal.run(-G, labels=n, factors=(d / np.sqrt(d.sum()))[:, None], num_steps=200 * n, seed=3),
                 uhps.cluster_edit(e, n, num_steps=200 * n, seed=3)[1]))
for mod in timed:
    mod.time = real
anneal.LABEL_TAIL_STEPS = slice0
assert all(np.array_equal(a, b) for a, b in zip(*runs))
print("num_steps alone: the same run under two process clocks")

# num_steps: once a first state is held, a cycle runs within the steps it leaves (its last anneal or queue cut there,
# no level formed past it): no couplings, two labels, two zero factor columns (or none)
spent, f0 = [], label_search._label_cycle
label_search._label_cycle = lambda *a, **kw: (lambda r: (spent.append(r[1]), r)[1])(f0(*a, **kw))
for f, steps in ((2, 201), (2, 1000), (2, 5000), (1, 201), (1, 1000), (0, 201)):
    del spent[:]
    x = uhps.anneal.run(np.zeros((100, 100)), labels=2, factors=np.zeros((100, f)) if f else None, num_steps=steps,
                seed=1)
    assert len(x) == 100 and sum(spent) <= max(steps, spent[0]), (f, steps, spent)
label_search._label_cycle = f0
print("num_steps: no cycle past it once a first state is held: ok")

# correlation clustering (signed couplings, any number of labels)

import ctypes

import numpy as np
from scipy.sparse import csr_matrix

import uhps
from uhps import anneal


def partitions(n):
    """Every partition of n items, as restricted growth strings (rows)."""
    rows = [[0]]
    for i in range(1, n):
        rows = [r + [v] for r in rows for v in range(max(r) + 2)]
    return np.array(rows)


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
    _lib.uhps_labels_pairs(40, level.ptr, level.idx, level.w, None, 40, x, cnt, None, 4, 64, ctypes.byref(e), 0,
                                 0.0)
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

# joins: the energy updated exactly, never above the start, no two values left with a negative coupling sum between them
for t in range(40):
    J = signed(40, 0.2, rng)
    level = _Labels(J.tocsr(), np.zeros((40, 0)), 40)
    x = (np.arange(40) if t % 2 else rng.integers(0, 12, 40)).astype(np.int32)
    e0 = energy(J, x)
    e = ctypes.c_double(e0)
    _lib.uhps_labels_joins(40, level.ptr, level.idx, level.w, None, 40, x, 0.3 * (t % 3), t + 1, ctypes.byref(e))
    v, xi = np.unique(x, return_inverse=True)
    C = J.tocoo()
    M = np.zeros((len(v), len(v)))
    np.add.at(M, (xi[C.row], xi[C.col]), C.data)
    np.fill_diagonal(M, 0.0)
    assert abs(e.value - energy(J, x)) < 1e-9 and e.value <= e0 + 1e-12 and M.min() >= -1e-12, (e.value, energy(J, x), e0, M.min())
print("joins: energy and no negative pair left ok")

# exact optima: n = 9 (21147 partitions), 12 graphs x 4 seeds
P = partitions(9)
for t in range(12):
    J = signed(9, 0.6, rng)
    C = J.tocoo()
    same = P[:, C.row] == P[:, C.col]
    best = 0.5 * (same * C.data).sum(axis=1).min()
    for seed in range(4):
        x = uhps.anneal.run(J, labels=10**9, num_steps=20_000, seed=seed)
        assert abs(energy(J, x) - best) < 1e-9, (t, seed, energy(J, x), best)
print("exact optima: 12 graphs x 4 seeds on n = 9")

# the split on levels of at most LABEL_ALL variables (every value a candidate there): its clusters stay inside the values,
# and runs with labels above n and factors of either sign keep every coarse state below its level's q
for t in range(60):
    n = int(rng.integers(3, anneal.LABEL_ALL + 1))
    J = signed(n, 0.6, rng)
    U = rng.normal(0, 0.5, (n, 1))
    x = rng.integers(0, int(rng.integers(1, n + 1)), n).astype(np.int32)
    y = _Labels(J, U, n).split(x, rng)
    assert all(len(np.unique(x[y == c])) == 1 for c in np.unique(y)), (t, x, y)
    x = uhps.anneal.run(J, labels=10 * n, factors=U, num_steps=50 * n, seed=t)
    assert len(x) == n and x.min() >= 0
print("split inside values on small levels: ok")

# the budget gate: a level takes the wide rules where a lane's first cycle without them, at LABEL_CYCLE_VAR a variable
# and LABEL_CYCLE_CPU a coupling or LABEL_CYCLE_STEPS a variable, reaches the run's cpu_limit or num_steps; its coarse
# levels read the same budget
A = graph(KARATE, 34)
k = np.asarray(A.sum(axis=1)).ravel()
U = (k / np.sqrt(k.sum()))[:, None]
J, m = -A.tocsr(), A.nnz
assert not _Labels(J, U, 34).wide   # no budget
cost = anneal.LABEL_CYCLE_VAR * 34 + anneal.LABEL_CYCLE_CPU * m
assert _Labels(J, U, 34, 0.0, (cost, np.inf)).wide
assert not _Labels(J, U, 34, 0.0, (1.01 * cost, np.inf)).wide
assert _Labels(J, U, 34, 0.0, (0.0, anneal.LABEL_CYCLE_STEPS * 34)).wide
assert not _Labels(J, U, 34, 0.0, (0.0, anneal.LABEL_CYCLE_STEPS * 34 + 1)).wide
c, _ = _Labels(J, U, 34, 0.0, (2.5, 10**9)).coarse(np.arange(34, dtype=np.int32) // 2)
assert c.budget == (2.5, 10**9)
tops = []
f0 = label_search._label_cycle
label_search._label_cycle = lambda top, *a, **kw: (tops.append(top.wide), f0(top, *a, **kw))[1]
for steps, wide in ((20 * 34, True), (400 * 34, False)):
    del tops[:]
    x1 = uhps.anneal.run(-A, labels=34, factors=U, num_steps=steps, seed=5)
    x2 = uhps.anneal.run(-A, labels=34, factors=U, num_steps=steps, seed=5)
    assert tops and set(tops) == {wide} and np.array_equal(x1, x2) and modularity(A, x1) > 0.3, (steps, tops)
label_search._label_cycle = f0
print("budget gate: wide where the first cycle reaches the budget, coarse levels on the same budget: ok")

# factors of both signs with no couplings: 17 variables and values, four factor rows (1, 0), (-1, 0), (0, 1), (0, -1),
# the rest zero; every variable alone has energy 2, the opposite pairs together 0. A variable alone at its value joins a
# value no neighbour holds (it has none), so every seed reaches 0
U2 = np.zeros((17, 2))
U2[:4] = [(1, 0), (-1, 0), (0, 1), (0, -1)]
for s in (1, 2, 3):
    x = uhps.anneal.run(np.zeros((17, 17)), labels=17, factors=U2, num_steps=200_000, seed=s)
    sig = np.stack([np.bincount(x, weights=U2[:, j], minlength=17) for j in range(2)], axis=1)
    assert 0.5 * float((sig * sig).sum()) == 0.0, (s, x)
print("factors of both signs, no couplings: the optimum 0 on seeds 1-3: ok")
