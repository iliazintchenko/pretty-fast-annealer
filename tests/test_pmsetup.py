"""pmsetup()'s tests: optima by exact enumeration on small random instances (with and without first setups), determinism
for a seed and a budget, the target, validation. Every returned schedule's makespan is recomputed here.
Usage: PYTHONPATH=. python tests/test_pmsetup.py"""
import itertools
import time

import numpy as np

import uhps
from uhps._anneal.bindings import _lib


def load(p, s, f, i, seq):
    c, prev = 0, None
    for j in seq:
        c += p[j, i] + (f[i, j] if prev is None else s[i, prev, j])
        prev = j
    return int(c)


def check(p, s, f, mk, machines):
    n, m = p.shape
    assert len(machines) == m and sorted(int(j) for q in machines for j in q) == list(range(n)), "not a partition of the jobs"
    assert max(load(p, s, f, i, q) for i, q in enumerate(machines)) == mk, "the makespan returned is not the schedule's"


def optimum(p, s, f):
    """Each machine's least load of every job set (a shortest path over subsets and last jobs), then every assignment."""
    n, m = p.shape
    best = np.zeros((m, 1 << n), dtype=np.int64)
    for i in range(m):
        d = np.full((1 << n, n), 1 << 40, dtype=np.int64)
        for j in range(n):
            d[1 << j, j] = f[i, j] + p[j, i]
        for S in range(1, 1 << n):
            for j in range(n):
                if d[S, j] >= 1 << 40:
                    continue
                for k in range(n):
                    if not S >> k & 1:
                        v = d[S, j] + s[i, j, k] + p[k, i]
                        if v < d[S | 1 << k, k]:
                            d[S | 1 << k, k] = v
        best[i] = d.min(axis=1)
        best[i, 0] = 0
    out = 1 << 40
    for a in itertools.product(range(m), repeat=n):
        sets = [0] * m
        for j, i in enumerate(a):
            sets[i] |= 1 << j
        out = min(out, max(best[i, sets[i]] for i in range(m)))
    return int(out)


def expired_fold():
    lib = _lib
    p = np.ones(40, dtype=np.int32)
    s = np.zeros(800, dtype=np.int32)
    seq = np.empty(21, dtype=np.int32)
    h = lib.uhps_pms_new(20, 2, p, s, p, 1, 2, 1., 0)
    try:
        lib.uhps_pms_best(h, seq)
        start = lib.uhps_pms_work(h)
        lib.uhps_perm_deadline(time.process_time())
        assert lib.uhps_pms_fold(h, seq) == 0
        assert lib.uhps_pms_work(h) == start, (lib.uhps_pms_work(h), start)
    finally:
        lib.uhps_perm_deadline(0.)
        lib.uhps_pms_free(h)


expired_fold()
rng = np.random.default_rng(5)
for n, m in ((4, 2), (6, 2), (7, 2), (6, 3), (7, 3), (5, 4)):
    for k in range(3):
        p = rng.integers(1, 100, size=(n, m))
        s = rng.integers(1, 50, size=(m, n, n))
        f = rng.integers(0, 30, size=(m, n)) if k == 2 else np.zeros((m, n), dtype=np.int64)
        opt = optimum(p, s, f)
        mk, machines = uhps.pmsetup(p, s, first=f if k == 2 else None, num_steps=3_000_000, seed=k)
        check(p, s, f, mk, machines)
        assert mk == opt, f"n {n} m {m}: {mk}, the optimum {opt}"
    print(f"n {n} m {m}: the optimum on 3 of 3")

# one machine: the shortest path over the jobs; zero setups: the makespan is the assignment's
p = rng.integers(1, 100, size=(7, 1)); s = rng.integers(1, 50, size=(1, 7, 7)); f = np.zeros((1, 7), dtype=np.int64)
mk, machines = uhps.pmsetup(p, s, num_steps=3_000_000, seed=1)
check(p, s, f, mk, machines)
assert mk == optimum(p, s, f), "one machine"
print("one machine: the optimum")

# the same seed and budget twice; the target
p = rng.integers(1, 100, size=(60, 8)); s = rng.integers(1, 50, size=(8, 60, 60)); f = np.zeros((8, 60), dtype=np.int64)
x, y = uhps.pmsetup(p, s, num_steps=20_000_000, seed=3), uhps.pmsetup(p, s, num_steps=20_000_000, seed=3)
assert x[0] == y[0] and all((a == b).all() for a, b in zip(x[1], y[1])), "the same seed twice"
check(p, s, f, *x)
books = {}
z = uhps.pmsetup(p, s, num_steps=10**12, seed=3, target=x[0] + 50, books=books)
check(p, s, f, *z)
assert z[0] <= x[0] + 50
assert books["record"]["why"] == "target" and books["spent"] < 10**12, books["record"]
for bad in ((np.zeros((3, 2), dtype=int), np.zeros((2, 3, 4), dtype=int)), (np.ones((3, 2)), np.zeros((2, 3, 3), dtype=int)),
            (-np.ones((3, 2), dtype=int), np.zeros((2, 3, 3), dtype=int))):
    try:
        uhps.pmsetup(*bad, num_steps=100)
        raise AssertionError("accepted an invalid instance")
    except ValueError:
        pass
print("determinism, target, validation: ok")
