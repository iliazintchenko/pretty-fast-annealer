"""uhps_tour_kicks (iterated Lin-Kernighan: double-bridge kicks, chains from the kick's cities, kept when not longer):
from a descended tour it returns a permutation whose length is the length it reports and never above the start; on
atsp()'s asymmetric transform (twins i and i + n) every twin pair stays adjacent and the order's length on the matrix
falls with it; no kick or chain past the run's end (uhps_cap: zero work left leaves the tour as it was); atsp() pulls
the kick move above ATSP_SCHEDULE cities and not at ATSP_SCHEDULE; where the CPU splits the runs, the plan is the one
without the kick move and with one restart a pull (the same order under a counter clock).
No data. Usage: PYTHONPATH=. python tests/test_tour_kicks.py"""
import ctypes
import os
import sys
import time

import numpy as np

import uhps
from uhps._anneal import tours
from uhps._anneal.bindings import _lib

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


def length(D, t):
    return D[t, np.roll(t, -1)].sum()


def kicks(problem, t, k, span, pairs, seed):
    chains = ctypes.c_long(0)
    e = _lib.uhps_tour_kicks(problem.n, problem.x, problem.y, 4, problem.K, problem.nn, problem.pi, t,
                                   tours.BASIS, k, span, pairs, seed, ctypes.byref(chains))
    return e, chains.value


for seed in range(4):   # a symmetric matrix, toured on its own cities
    rng = np.random.default_rng(seed)
    P = rng.uniform(0, 1000, (120, 2))
    D = np.rint(np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)))
    problem = tours._Tour(D, 4, tours.CANDIDATES)
    t = problem.walk(rng)
    L0, _ = problem.descend(t)
    e, c = kicks(problem, t, 300, 30, 0, seed + 1)
    assert sorted(t) == list(range(120)), f"seed {seed}: not a permutation"
    assert e == length(D, t) and e <= L0, f"seed {seed}: kicks returned {e}, tour {length(D, t)}, start {L0}"
    assert c >= 300, f"seed {seed}: {c} chains for 300 kicks"
    print(f"symmetric seed {seed}: {L0:.0f} -> {e:.0f}, {c} chains")

for seed in range(4):   # the asymmetric transform as atsp() builds it
    rng = np.random.default_rng(seed)
    n = 90
    C = rng.integers(0, 1000, (n, n)).astype(float)
    np.fill_diagonal(C, 0.0)
    M = float(np.ceil(C.max(axis=1).sum())) + 1.0
    D = np.full((2 * n, 2 * n), M)
    D[n:, :n] = C
    D[:n, n:] = C.T
    D[np.arange(n), n + np.arange(n)] = D[n + np.arange(n), np.arange(n)] = -M
    D[np.arange(2 * n), np.arange(2 * n)] = 0.0
    problem = tours._Tour(D, 4, tours.CANDIDATES, 2, n)
    t = problem.walk(rng)
    L0, _ = problem.descend(t)
    before = t.copy()
    outer = _lib.uhps_cap_get(), _lib.uhps_cap_bare()
    _lib.uhps_cap(0, 0)   # no work left: nothing runs
    try:
        e0, c0 = kicks(problem, t, 50, 40, n, seed + 1)
    finally:
        _lib.uhps_cap(*outer)
    assert c0 == 0 and np.array_equal(t, before) and e0 == L0, f"seed {seed}: work past the run's end"
    e, c = kicks(problem, t, 500, 40, n, seed + 1)
    pos = np.empty(2 * n, dtype=int)
    pos[t] = np.arange(2 * n)
    gap = (pos[np.arange(n)] - pos[np.arange(n) + n]) % (2 * n)
    assert sorted(t) == list(range(2 * n)) and np.isin(gap, (1, 2 * n - 1)).all(), f"seed {seed}: twins split"
    o = tours._atsp_order(t, n)
    assert e == length(D, t) and e <= L0, f"seed {seed}: kicks returned {e}, tour {length(D, t)}, start {L0}"
    assert length(C, o) == e + n * M, f"seed {seed}: the order's length {length(C, o)} is not the transform's"
    print(f"asymmetric seed {seed}: {L0 + n * M:.0f} -> {e + n * M:.0f}, {c} chains")
# atsp() kicks above ATSP_SCHEDULE cities only
calls = [0]
real = tours._lib.uhps_tour_kicks


def counted(*a):
    calls[0] += 1
    return real(*a)


tours._lib.uhps_tour_kicks = counted
try:
    for n in (tours.ATSP_SCHEDULE, tours.ATSP_SCHEDULE + 1):
        rng = np.random.default_rng(n)
        C = rng.integers(0, 1000, (n, n)).astype(float)
        calls[0] = 0
        o = uhps.atsp(C, num_steps=40000, seed=1)
        assert sorted(o) == list(range(n)), f"{n} cities: not a permutation"
        assert (calls[0] > 0) == (n > tours.ATSP_SCHEDULE), f"{n} cities: {calls[0]} kick pulls"
        print(f"atsp() on {n} cities: {calls[0]} kick pulls")
finally:
    tours._lib.uhps_tour_kicks = real
# where the CPU splits the runs (ATSP_RUNS), the plan is the one without the kick move and with one restart a pull: under
# a counter clock (every reading 1 ms later) the same order as _atsp with kicks 0 and one restart
clock = time
timed = [mod for name, mod in sys.modules.items() if name.startswith("uhps._anneal.") and getattr(mod, "time", None) is time]


class Ticks:
    def __init__(self): self.t = 0.0
    def process_time(self): self.t += 1e-3; return self.t
    def __getattr__(self, k): return getattr(clock, k)


n = tours.ATSP_SCHEDULE + 20
C = np.random.default_rng(5).integers(0, 1000, (n, n)).astype(float)
runs, orders = [], []
init = tours._Cycle.__init__


def counted(self, m, *a, **k):   # a run of the whole instance (its 2n transform), not a region's sub-solve
    runs.extend([1] if m == 2 * n else [])
    return init(self, m, *a, **k)


tours._Cycle.__init__ = counted
try:
    for kicks, restarts in ((tours.ATSP_KICKS, tours.ATSP_RESTARTS), (0, 1)):
        for mod in timed:
            mod.time = Ticks()
        try:
            orders.append(tours._atsp(C, 6000, 1, 1e5, tours.ATSP_REGION, tours.ATSP_SCHEDULE, kicks=kicks,
                                      restarts=restarts))
        finally:
            for mod in timed:
                mod.time = clock
finally:
    tours._Cycle.__init__ = init
assert len(runs) >= 2 * tours.ATSP_RUNS, f"{len(runs)} runs for two calls: the runs were not split"
assert np.array_equal(orders[0], orders[1]), "split runs: the kick move or the restarts a pull ran"
print(f"{n} cities, runs split: the same order as without the kick move and with one restart a pull")
print("ok")
