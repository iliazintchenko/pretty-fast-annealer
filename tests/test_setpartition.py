"""setpartition(): against brute force on small random instances with a planted partition, determinism, refusals.
Sections:
- dive_cost: the dive incumbent retains every bit of an integer partition cost.
- infeasible: a root infeasibility certificate ends set partitioning before any walk opens or walk weights are
  computed; a deadline or a numerical failure at the root supplies no proof.
- large_incumbent: a visited partition is recorded even when its scaled cost exceeds a signed word.
- true_cost: an integral optimum with perturbed prices need not minimise the partition cost.
Usage: PYTHONPATH=. python tests/test_setpartition.py"""
import itertools
import os
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

import uhps
import uhps.anneal as A
from uhps._anneal.bindings import _lib
from uhps._anneal.programs import _sp_duals

from budgets import cpu_within

rng = np.random.default_rng(3)


def inst(m, n):   # a planted partition of the m rows among n random columns: (rows, costs, columns as sets)
    cols, r, perm = [], 0, rng.permutation(m)
    while r < m:
        s = int(rng.integers(1, 4)); cols.append(set(perm[r:r + s].tolist())); r += s
    while len(cols) < n:
        cols.append(set(rng.choice(m, int(rng.integers(1, 4)), replace=False).tolist()))
    rows = [[j for j, c in enumerate(cols) if i in c] for i in range(m)]
    return rows, rng.integers(1, 30, n), cols


def brute(m, cost, cols):
    best = None
    for k in range(1, m + 1):
        for S in itertools.combinations(range(len(cols)), k):
            if sum(len(cols[j]) for j in S) == m and len(set().union(*(cols[j] for j in S))) == m:
                c = int(cost[list(S)].sum())
                best = c if best is None else min(best, c)
    return best


cases = 0
for t in range(20):
    m, n = int(rng.integers(5, 9)), int(rng.integers(8, 15))
    rows, cost, cols = inst(m, n)
    c, x = uhps.setpartition(rows, costs=cost, num_steps=2_000_000, seed=t)
    cov = np.zeros(m, dtype=int)
    for j in np.flatnonzero(x):
        cov[list(cols[j])] += 1
    assert (cov == 1).all() and c == int(cost[x != 0].sum()), t
    assert c == brute(m, cost, cols), (t, c, brute(m, cost, cols))
    cases += 1
print(f"{cases} random instances (5-8 rows, 8-14 columns): the brute-force optimum, checked partitions")
rows, cost, _ = inst(200, 3000)
a = uhps.setpartition(rows, costs=cost, num_steps=20_000_000, seed=9)
b = uhps.setpartition(rows, costs=cost, num_steps=20_000_000, seed=9)
assert a[0] > 0 and a[0] == b[0] and np.array_equal(a[1], b[1])
print("200 rows: a partition; a run is a function of the seed and the budget")
# the same run whatever the C heap held: fresh processes with malloc's memory filled (glibc MALLOC_PERTURB_, macOS
# MallocScribble), on an instance whose LP takes cuts; the result and the books compared
run = """
import numpy as np, uhps
r = np.random.default_rng(3); m = 60; perm = r.permutation(m); cols, i = [], 0
while i < m:
    s = int(r.integers(1, 5)); cols.append(perm[i:i + s]); i += s
cols += [r.choice(m, int(r.integers(1, 6)), replace=False) for _ in range(600 - len(cols))]
rows = [[j for j, c in enumerate(cols) if q in c] for q in range(m)]
b = {}; c, x = uhps.setpartition(rows, costs=r.integers(1, 100, len(cols)), num_steps=2_000_000, seed=60, books=b)
assert b["lp"][2] > 0
print(c, x.tolist(), b["lp"], b["dive"], b["spent"], b["log"], b["lanes"], b["proven"])
"""
root = os.path.dirname(os.path.dirname(os.path.abspath(uhps.__file__)))
outs = {subprocess.run([sys.executable, "-c", run], env=dict(os.environ, PYTHONPATH=root, **e), cwd=root, check=True,
                       capture_output=True, text=True).stdout
        for e in [{}] + [{"MALLOC_PERTURB_": str(p), "MallocScribble": "1"} for p in (1, 3, 5, 7)]}
assert len(outs) == 1, outs
print("60 rows with cuts: the same run and books with the heap filled")
# under cpu_limit the first dive runs even when the LP leaves none of its share (SETPART_LP_CPU of the limit): the root
# here is followed by CPU spun past that share; its dive is the walks' first best (books "dive"), the later ones skipped
rows, cost, _ = inst(60, 600)
lp_root = _lib.uhps_splp_root


def late_root(*a):
    v, t = lp_root(*a), time.process_time()
    while time.process_time() - t < 0.6:
        pass
    return v


_lib.uhps_splp_root = late_root
try:
    b = {}
    c, x = uhps.setpartition(rows, costs=cost, seed=5, cpu_limit=1.0, books=b)
finally:
    _lib.uhps_splp_root = lp_root
assert b["dive"] is not None and c > 0 and c <= b["dive"], (b["dive"], c)
print(f"the first dive past the LP's share: {b['dive']}, the run {c}")

# Advance the process clock past the whole budget as the root or a fractional tree node returns.
# Neither the first dive nor the strong-branching children may start after that point.
def end_after(phase):
    solve = getattr(_lib, phase)
    now = time.process_time
    calls = []

    def last(*args):
        v = solve(*args)
        calls.append(v)
        return v

    with patch.object(A, "SETPART_CUT_ROUNDS", 0), patch.object(_lib, phase, last), \
            patch.object(time, "process_time", lambda: now() + (3 if calls else 0)), \
            patch.object(_lib, "uhps_splp_dive", wraps=_lib.uhps_splp_dive) as dives:
        b = {}
        assert uhps.setpartition([[0, 2], [0, 1], [1, 2]], cpu_limit=2, books=b) == (-1, None)
    assert len(calls) == 1 and np.isfinite(calls[0]) and not b["proven"], (phase, calls, b)
    if phase == "uhps_splp_root":
        assert not dives.called and b["spent"] == 0, (dives.call_count, b)
    print(phase, "stopped without another solve")


end_after("uhps_splp_root")
end_after("uhps_splp_node")

# Subgradient iterations alone can consume the entire budget before the LP opens.
g = np.random.default_rng(12)
rows = [g.choice(10000, size=100, replace=False).tolist() for _ in range(800)]
cost = g.integers(1, 500, 10000)
t = time.process_time()
c, x = uhps.setpartition(rows, costs=cost, cpu_limit=.05, seed=1)
elapsed = time.process_time() - t
print("setpartition limit 0.05 cpu", elapsed)
cpu_within(elapsed, .05, full=False)
assert x is None or all(x[r].sum() == 1 for r in rows), c

c, x = uhps.setpartition([[0], [0, 1], [2]], costs=[4, 1, 2], num_steps=100_000)
assert c == 6 and x.tolist() == [1, 0, 1]
print("a forced partition")
assert uhps.setpartition([[0, 1], [0]], costs=[3, 2], num_steps=100_000)[0] == 3
c, _ = uhps.setpartition([[1], [0]], costs=[3, 2], num_steps=100_000)
assert c == 5
for label, args in (("empty row", ([[0], []], None)), ("negative cost", ([[0]], [-1])), ("negative id", ([[-1]], None))):
    with np.testing.assert_raises(ValueError, msg=("not refused", label)):
        uhps.setpartition(args[0], costs=args[1], num_steps=1000)
print("refusals: an empty row, a negative cost, a negative id")
# the setup within cpu_limit: 60 rows, 200,000 columns of 10 rows each (2M row-column pairs, sorted and deduplicated
# by the setup) at 1 s
g = np.random.default_rng(11)
cr = np.argsort(g.random((200_000, 60)), axis=1)[:, :10]
rows = [np.flatnonzero((cr == r).any(axis=1)).tolist() for r in range(60)]
t = time.process_time()
c, x = uhps.setpartition(rows, costs=g.integers(1, 101, 200_000), seed=1, cpu_limit=1.0)
spent = time.process_time() - t
assert x is None or all(x[r].sum() == 1 for r in rows), c
assert spent < 1.0 + 0.6, spent
print(f"200,000 columns at cpu_limit 1: {spent:.2f} s")


def dive_cost():
    """The dive incumbent retains every bit of an integer partition cost."""
    price = 2**53 + 1
    books = {}
    cost, x = uhps.setpartition([[0]], costs=[price], num_steps=1, books=books)
    assert books["dive"] == cost == price and x.tolist() == [1], (cost, x, books)
    print("partition cost", cost)


def infeasible():
    """A root infeasibility certificate ends set partitioning before any walk opens. Walk weights are unnecessary
    when the root settles the partition."""
    forced = [[0], [0, 1], [1]]
    triangle = [[0, 2], [0, 1], [1, 2]]   # x = (1/2, 1/2, 1/2) violates the clique cut
    with patch.object(_lib, "uhps_sp_open", side_effect=AssertionError("walk after infeasibility proof")), \
            patch("uhps._anneal.programs._sp_duals", wraps=_sp_duals) as duals:
        for rows, cuts in ((forced, 0), (triangle, 1)):
            books = {}
            assert uhps.setpartition(rows, books=books, num_steps=10**14) == (-1, None)
            assert books["proven"] and books["spent"] == 0 and books["dive"] is None, books
            assert books["lp"][0] == np.inf and books["lp"][2] == cuts, books
            print("infeasible at root", books["lp"], "walk work", books["spent"])
        duals.assert_not_called()

    # A deadline or a numerical failure at the root supplies no proof.
    for failed in (-np.inf, np.nan):
        with patch.object(_lib, "uhps_splp_root", return_value=failed):
            books = {}
            assert uhps.setpartition(forced, num_steps=64, books=books) == (-1, None)
            assert not books["proven"] and books["spent"] > 0, books


def large_incumbent():
    """Record a visited partition even when its scaled cost exceeds a signed word."""
    for price in (2**55, 2**57, 2**63 - 1):
        cost, x = uhps.setpartition([[0]] * 2001, costs=[price], num_steps=20_000)
        assert cost == price and x.tolist() == [1], (cost, x)

    cost, x = uhps.setpartition([[0], [1]] * 1001, costs=[2**62, 2**62 + 1], num_steps=20_000)
    assert cost == 2**63 + 1 and x.tolist() == [1, 1], (cost, x)
    print("large partition cost", cost)


def true_cost():
    """An integral optimum with perturbed prices need not minimise the partition cost."""
    books = {}
    cost, x = uhps.setpartition([[0, 2], [1, 2]], costs=[100_000_000, 100_000_000, 200_000_001],
                               seed=0, num_steps=64, books=books)
    assert cost == 200_000_000 and x.tolist() == [1, 1, 0], (cost, x, books)
    assert books["proven"], books
    print("set partitioning proved the cheaper of two partitions", cost, x)


dive_cost()
infeasible()
large_incumbent()
true_cost()
print("ok: every test passed")
