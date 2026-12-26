"""binpack()'s tests: optima by dynamic programming over subsets on small random instances, the lower bound, perfect
packings, determinism for a seed and a budget, the target, the relax-and-fix within a CPU end, validation. Every
returned packing is checked here.
Usage: PYTHONPATH=. python tests/test_binpack.py"""
import time
import tracemalloc
from unittest.mock import patch

import numpy as np

import uhps
from uhps._anneal.bindings import _lib
from uhps._anneal.packing import _BinRF, _bin_bound, _bin_triples, _ffd_types


def optimum(w, C):
    """The fewest bins: over subsets, the least (bins, load of the open bin) when the subset's items go in some order."""
    n = len(w)
    dp = [(0, C)] + [None] * ((1 << n) - 1)
    for mask in range(1, 1 << n):
        best = None
        for i in range(n):
            if mask >> i & 1:
                b, l = dp[mask ^ (1 << i)]
                c = (b, l + w[i]) if l + w[i] <= C else (b + 1, w[i])
                if best is None or c < best:
                    best = c
        dp[mask] = best
    return dp[-1][0]


def check(w, C, k, x):
    assert x.shape == (len(w),) and x.min() == 0 and x.max() == k - 1, "bins not numbered 0 .. k - 1"
    loads = np.bincount(x, weights=w, minlength=k)
    assert (loads <= C).all() and (loads > 0).all(), "a bin overflows or is empty"


# One distinct size per bin. A dense pattern per bin would ask for 32 MiB here.
w = np.arange(2049, 4097)
d = np.ones(len(w), dtype=np.int64)
tracemalloc.start()
groups = _ffd_types(w, d, 4096)
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
assert len(groups) == len(w) and peak < 8 << 20, peak
print(f"{len(groups)} singleton patterns, {peak} bytes peak")

for capacity in (2**32 + 1, 2**31, 2**65):
    k, x = uhps.binpack([1, 1], capacity, num_steps=1)
    assert k == 1 and x.tolist() == [0, 0], (capacity, k, x)
print("large capacities hold all items in one bin")

# Both the first fit of distinct sizes and that of repeated copies must avoid scanning full bins.
for w, C in ((np.arange(36001, 72001), 72000), (np.ones(100000, dtype=int), 1)):
    t = time.process_time()
    k, x = uhps.binpack(w, C, num_steps=1)
    elapsed = time.process_time() - t
    check(w, C, k, x)
    assert k == len(w) and elapsed < 1.0, (k, elapsed)
    print(f"{k} singleton bins in {elapsed:.6f} CPU s")

# First fit meets L2 even though some items share bins. The last case exceeds the relax-and-fix pricing cap.
with patch("uhps._anneal.packing._bin_lp", side_effect=AssertionError("LP after optimal first fit")):
    for w, C, expected in ((np.r_[np.full(100000, 2000), np.arange(1001, 2000), 1], 2000, 100999),
                           (np.r_[np.full(35000, 2200), np.arange(1101, 2200), 1], 2200, 36099),
                           (np.r_[np.full(60000, 10000), np.arange(9001, 10000), np.ones(8000, dtype=int)], 10000, 60999)):
        k, x = uhps.binpack(w, C, num_steps=1)
        check(w, C, k, x)
        assert k == expected
        print(f"{k} bins at the bound without an LP")
    # Under an unbounded budget first fit at the bound ends the run by the target within 2 n work, also when its
    # dictionary fits. The second case exceeds the relax-and-fix pricing limit. The last needs L2 beyond the volume
    # bound.
    for w, C, expected in (([5_000_000] * 8, 10_000_000, 4), ([9_999_999, 10_000_001] * 4, 20_000_000, 4),
                           ([6, 6, 6, 1, 1], 10, 3)):
        books = {}
        k, x = uhps.binpack(w, C, books=books, num_steps=10**13)
        check(w, C, k, x)
        assert k == expected == books["bound"] and books["record"]["why"] == "target", books
        assert books["spent"] <= 2 * len(w), books
    print("first fit at the bound: the target ends the run")

# Five small items need three bins above the large ones, one more than L2 allows. Keep the repeated
# full bins compressed. In the second case a mixed pattern must fit alongside two first-fit patterns.
for w, C, cells, expected in ((np.r_[np.full(5000, 20), np.arange(16, 20), np.full(5, 8)], 20, 10000, 5007),
                              (np.repeat([4, 3], [8, 12]), 10, 30, 7)):
    A = uhps.anneal
    with patch.object(A, "BIN_LP_CELLS", cells), patch.object(A, "BIN_RF_CELLS", cells), \
            patch.object(_lib, "uhps_lp_primal", wraps=_lib.uhps_lp_primal) as primal:
        k, x = uhps.binpack(w, C, num_steps=1)
        check(w, C, k, x)
        assert k == expected, (k, expected)
        peak = max(2 * args[0].size for args, _ in primal.call_args_list)
        assert peak <= cells, (peak, cells)
        print(f"{k} bins, dictionary and root at most {peak} of {cells} cells")


rng = np.random.default_rng(7)
hits = runs = 0
for n in (6, 8, 10, 12):
    for C, lo, hi in ((100, 20, 70), (100, 10, 60), (150, 30, 100)):
        for s in range(5):
            w = rng.integers(lo, hi, size=n)
            best = optimum(w.tolist(), C)
            k, x = uhps.binpack(w, C, num_steps=20_000_000, seed=s)
            check(w, C, k, x)
            assert k >= best, "fewer bins than the optimum"
            assert _bin_bound(w, C) <= best, "the bound above the optimum"
            hits += k == best; runs += 1
assert hits == runs, f"the optimum on {hits} of {runs}"
print(f"small instances: the optimum on {hits} of {runs}")

# perfect packings: 40 bins each cut into 3 to 5 items, shuffled
for s in range(3):
    C, w = 1000, []
    for _ in range(40):
        cuts = np.sort(rng.choice(np.arange(1, C), size=rng.integers(2, 5), replace=False))
        w += np.diff(np.concatenate(([0], cuts, [C]))).tolist()
    w = rng.permutation(np.array(w))
    k, x = uhps.binpack(w, C, num_steps=10**10, seed=s, cpu_limit=20)
    check(w, C, k, x)
    assert k == 40, f"a perfect packing of 40 bins: {k}"
print("perfect packings: 40 bins on 3 of 3")

# First fit leaves the twos in a seventh bin. Pair the odd items, then split the remaining even items.
w = np.array([13, 5, 2, 11, 3, 6, 12, 8] * 2)
with patch("uhps._anneal.packing._BinRF", side_effect=AssertionError("LP after perfect packing")):
    k, x = uhps.binpack(w, 20, num_steps=1_000_000)
    check(w, 20, k, x)
    assert k == 6
    s, d = np.unique(w, return_counts=True)
    k, p, c = uhps.cutstock(s, d, 20, num_steps=1_000_000)
    assert k == c.sum() == 6 and (p @ s == 20).all() and (c @ p == d).all()
assert _bin_triples(w, 20, 6, 0, None) is None

# The first packing uses three bins. Dropping one scans the three items and tries both remaining bins.
for steps, target, spent, why in ((1, 1, 0, "num_steps"), (10, 3, 5, "target")):
    books = {}
    k, x = uhps.binpack([6, 6, 6], 10, num_steps=steps, target=target, books=books)
    check([6, 6, 6], 10, k, x)
    assert spent == books["spent"] == books["record"]["spent"] == books["walks"][0]["work"], books
    assert books["record"]["why"] == why, books

# A short initial walk can end just before the tree, leaving too little work for one LP pivot.
w = np.random.default_rng(44).integers(10, 60, 40)
opening = int(uhps.anneal.BIN_UNIT * uhps.anneal.BIN_WALK_FIRST)
for steps in (200_003, opening + 500):
    books = {}
    k, x = uhps.binpack(w, 100, num_steps=steps, seed=1, target=1, books=books)
    check(w, 100, k, x)
    assert 0 < books["spent"] == books["record"]["spent"] <= steps, books
    assert books["record"]["why"] == "num_steps", books

# num_steps: no tabu iteration, fold or drop past it once a first packing is held (first fit decreasing's 14 units
# of work here, a full iteration 68)
for steps in (15, 100, 1000):
    books = {}
    k, x = uhps.binpack(np.arange(3_500_001, 3_500_009), 10_000_000, num_steps=steps, seed=1, books=books)
    check(np.arange(3_500_001, 3_500_009), 10_000_000, k, x)
    assert books["spent"] <= steps, (steps, books["spent"])
print("num_steps: none past it: ok")

# the same seed and budget twice; the target
w = rng.integers(100, 500, size=120)
a, b = uhps.binpack(w, 1000, num_steps=50_000_000, seed=3), uhps.binpack(w, 1000, num_steps=50_000_000, seed=3)
assert a[0] == b[0] and (a[1] == b[1]).all(), "the same seed twice"
check(w, 1000, *a)
books = {}
k, x = uhps.binpack(w, 1000, num_steps=10**12, seed=3, target=10**6, books=books)
check(w, 1000, k, x)
assert books["record"]["why"] == "target" and books["spent"] < 10**12, books["record"]
print("determinism, target: ok")

# the relax-and-fix under a CPU end: no LP begun with no time left (the first packing back, no work); an LP given the
# time left and stopped by it ends the search at its best packing so far, near the end
w = np.random.default_rng(7).integers(3000, 15000, 1000)
sz, d = np.unique(w.astype(np.int64), return_counts=True)
start = _ffd_types(sz, d, 30000)
bound = _bin_bound(w, 30000)
assert sum(c for _, c in start) > bound   # the relax-and-fix's case
best, work = _BinRF(sz, d, 30000, start, bound, 1e12, time.process_time() - 1.0).search()
assert work == 0 and sum(c for _, c in best) == sum(c for _, c in start), ("relax-and-fix past its end", work)
for limit in (0.02, 0.05, 0.2):
    t = time.process_time()
    best, work = _BinRF(sz, d, 30000, start, bound, 1e12, t + limit).search()
    over = time.process_time() - (t + limit)
    k = sum(c for _, c in best)
    assert sum(c * a for a, c in best).tolist() == d.tolist(), "a packing of the sizes"
    assert k <= sum(c for _, c in start), "more bins than the first packing"
    assert over < 0.05, ("relax-and-fix past its end", limit, over)
print("relax-and-fix within its end: ok")

for bad in ((np.array([1.5, 2.0]), 10), (np.array([0, 3]), 10), (np.array([11, 3]), 10), (np.array([], dtype=int), 10)):
    try:
        uhps.binpack(*bad, num_steps=10)
    except ValueError:
        continue
    raise AssertionError("bad input accepted")
print("validation: ok")
