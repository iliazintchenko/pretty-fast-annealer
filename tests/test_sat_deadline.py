"""MaxSAT charges DIMACS conversion and native setup to process CPU."""
import ctypes
import time

import numpy as np

import uhps
from uhps._anneal.bindings import _lib

from budgets import cpu_within


n, m = 120_000, 1_000_000
rng = np.random.default_rng(1)
off = np.arange(0, 3 * m + 1, 3, dtype=np.int32)
lits = rng.integers(2 * n // 3, size=(m, 3), dtype=np.int32)
lits += np.arange(3, dtype=np.int32) * (2 * n // 3)
weights = rng.integers(1, 100, m, dtype=np.int64)
elapsed = {}
limit = 0.04
for name, nh, sw in (("hard", m, None), ("weighted", 0, weights.ctypes.data_as(ctypes.c_void_p)), ("soft", 0, None)):
    x, stats = np.zeros(n, dtype=np.uint8), np.zeros(20)
    t = time.process_time()
    cost = _lib.uhps_maxsat_solve(n, m, nh, off, lits.ravel(), sw, 10**10, limit, 0, 1, 0, x, None, 0, stats)
    elapsed[name] = time.process_time() - t
    print(name, "cpu", elapsed[name], "limit", limit, "cost", cost, flush=True)
    if cost >= 0:
        sat = (x[lits >> 1] != (lits & 1)).any(axis=1)
        assert sat[:nh].all()
        assert cost == (weights[~sat].sum() if sw else (~sat).sum())
    else:
        assert not stats[3], (name, cost, stats)

tautologies = [list(range(1, 4001)) + [-1]] * 1024
t = time.process_time()
cost, x = uhps.maxsat(tautologies, [], variables=4000, cpu_limit=.01)
cpu = time.process_time() - t
print("tautologies cpu", cpu, "limit", .01, flush=True)
assert cost == -1 and len(x) == 4000
cpu_within(cpu, .01, full=False)

hard = [[1, 2, -3]] * m
books = {}
t = time.process_time()
cost, x = uhps.maxsat(hard, [], variables=3, cpu_limit=1, books=books)
cpu = time.process_time() - t
print("public cpu", cpu, "limit", 1, "cost", cost, flush=True)
assert cost == -1 and x.shape == (3,) and books["record"]["why"] == "cpu_limit", books
cpu_within(cpu, 1, full=False)
for spent in elapsed.values():
    cpu_within(spent, limit, full=False)

# Eliminating 1 gives (2 or 3), so each copy of the last clause loses -3 from the same long list.
hard = [[1, 2], [-1, 3], [-2, 3, -4]] + [[2, -3, 4]] * 70_000
t = time.process_time()
cost, x = uhps.maxsat(hard, [], cpu_limit=.25)
cpu = time.process_time() - t
print("subsumption cpu", cpu, "limit", .25, "cost", cost, flush=True)
cpu_within(cpu, .25, full=False)
if cost >= 0:
    assert cost == 0 and all(any(x[abs(v) - 1] == (v > 0) for v in c) for c in hard[:4])

# Two interruptions inside the prefix charge, then the whole search.
for budget, want, spent in ((100_000, -1, 99_998), (1_000_000, -1, 999_998), (10_000_000, 0, 4_144_354)):
    books = {}
    cost, x = uhps.maxsat(hard[:2003], [], num_steps=budget, books=books)
    assert cost == want and books["record"]["spent"] == spent, (cost, books)
print("ok")
