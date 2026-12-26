"""shop(): the job shop's optimum by enumeration of every machine's job order on small random instances; Fisher and
Thompson's 6 x 6 (ft06) at its optimum 55; a seed gives the same schedule; refusals; the time-window search ends at
the lower bound. Every returned schedule's makespan is recomputed here from its machine orders. No data.
Usage: PYTHONPATH=. python tests/test_shop.py"""
import itertools
import os
import subprocess
import sys

import numpy as np

import uhps

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


def span(mach, dur, orders):   # the semi-active makespan of machine orders, None when they deadlock
    n, m = mach.shape
    nxt, jend, mt, ptr = [0] * n, [0] * n, [0] * m, [0] * m
    left = n * m
    while left:
        moved = False
        for k in range(m):
            while ptr[k] < n and mach[orders[k][ptr[k]], nxt[orders[k][ptr[k]]]] == k:
                j = orders[k][ptr[k]]
                jend[j] = mt[k] = max(jend[j], mt[k]) + int(dur[j, nxt[j]])
                nxt[j] += 1; ptr[k] += 1; left -= 1; moved = True
        if not moved:
            return None
    return max(jend)


def optimum(mach, dur):
    n, m = mach.shape
    spans = (span(mach, dur, o) for o in itertools.product(itertools.permutations(range(n)), repeat=m))
    return min(s for s in spans if s is not None)


def check(mach, dur, seed, budget):
    ms, orders = uhps.shop(mach, dur, num_steps=budget, seed=seed)
    n, m = mach.shape
    assert len(orders) == m and all(sorted(o) == list(range(n)) for o in orders), "not every job once per machine"
    assert span(mach, dur, orders) == ms, "the makespan returned is not the schedule's"
    return ms


def test_waiting_keys():
    # The first 16 conflict draws still pick unit jobs when the other 48 take longer.
    # Each draw leaves those 48 jobs' stale keys above the next minimum.
    mach = np.tile(np.array([0, 1], dtype=np.int32), (64, 1))
    dur = np.tile(np.array([1, 10**6], dtype=np.int32), (64, 1))
    seq = np.empty(128, dtype=np.int32)
    start = uhps.anneal._lib.uhps_shop_start
    start(64, 2, mach.ravel(), dur.ravel(), 1, 1, seq)
    first = seq[:16].copy()
    dur[seq[16:64], 0] = 10000
    ms = start(64, 2, mach.ravel(), dur.ravel(), 1, 1, seq)
    assert np.array_equal(seq[:16], first)
    assert ms == span(mach, dur, seq.reshape(2, 64)) == 64 * 10**6 + 1


def test_singleton_pool():
    # A single schedule can seed another restart but cannot supply two distinct parents. The optimum, 3, lies above
    # the lower bound, 2, so the run does not end at it.
    subprocess.run([sys.executable, "-c", """
import uhps
uhps.anneal.SHOP_POOL = 1
books = {}
ms, _ = uhps.shop([[0, 1], [0, 1]], [[1, 1], [1, 1]], num_steps=2, books=books)
assert ms == 3 and books["record"]["spent"] == 2
"""], check=True, timeout=10)


def test_shop_budget():
    with np.testing.assert_raises_regex(ValueError, "num_steps"):
        uhps.shop([[0, 1], [1, 0]], [[1, 1], [1, 1]], num_steps=0)


def test_cyclic_parent():
    # Both machines put a job's second operation before the other job's first.
    # End the slice immediately after path setup. An invalid parent must surface at once.
    lib = uhps.anneal._lib
    mach = np.array([0, 1, 1, 0], dtype=np.int32)
    dur = np.ones(4, dtype=np.int32)
    pool = np.tile(np.array([1, 0, 0, 1], dtype=np.int32), 2)
    costs = np.array([2, 2], dtype=np.int32)
    h = lib.uhps_shop_relink_new(2, 2, mach, dur, 10, 2, pool, costs)
    try:
        lib.uhps_shop_relink_seed(h, 1)
        assert lib.uhps_shop_relink_run(h, 1, 1) == -1   # _Relink.advance raises on it
    finally:
        lib.uhps_shop_relink_free(h)
    print("cyclic restart parent rejected at path setup")


def test_durations():
    with np.testing.assert_raises_regex(ValueError, "durations"):
        uhps.shop([[0, 1], [1, 0]], [[1.5, 1], [1, 1]], num_steps=1)


def test_pool_renewal():
    # Three distinct optimal orders cannot admit a strict improvement.
    lib = uhps.anneal._lib
    mach = np.tile(np.arange(3, dtype=np.int32), 6)
    dur = np.ones_like(mach)
    pool = np.array([np.tile(np.roll(np.arange(6), k), 3) for k in range(3)], dtype=np.int32)
    costs = np.full(3, 8, dtype=np.int32)
    h = lib.uhps_shop_relink_new(6, 3, mach, dur, 20, 3, pool.ravel(), costs)
    try:
        lib.uhps_shop_relink_seed(h, 9)
        assert lib.uhps_shop_relink_run(h, 3, 2**62) == 3
        # Cut just as the pool starts refilling. No stale price can survive.
        assert lib.uhps_shop_relink_run(h, 1, lib.uhps_shop_relink_work(h) + 1) == 0
        assert costs.tolist() == [8, 2**31 - 1, 2**31 - 1]
        lib.uhps_shop_relink_flush(h)
        for c, order in zip(costs, pool):
            if c < 2**31 - 1:
                assert c == span(mach.reshape(6, 3), dur.reshape(6, 3), order.reshape(3, 6))
    finally:
        lib.uhps_shop_relink_free(h)


def test_path_cuts():
    # Stop copies of the same path at successive work limits. A later cut cannot lose an earlier best.
    lib = uhps.anneal._lib
    rng = np.random.default_rng(11)
    n, m = 8, 5
    mach = np.array([rng.permutation(m) for _ in range(n)], dtype=np.int32)
    dur = rng.integers(1, 50, (n, m), dtype=np.int32)
    parents = np.array([np.tile(order, (m, 1)) for order in (np.arange(n), np.arange(n)[::-1])], dtype=np.int32)

    def cut(limit, piece):
        pool = parents.copy()
        costs = np.array([span(mach, dur, order) for order in pool], dtype=np.int32)
        h = lib.uhps_shop_relink_new(n, m, mach.ravel(), dur.ravel(), 100, 2, pool.ravel(), costs)
        try:
            lib.uhps_shop_relink_seed(h, 17)
            while lib.uhps_shop_relink_work(h) < limit:
                until = min(limit, lib.uhps_shop_relink_work(h) + piece)
                if lib.uhps_shop_relink_run(h, 1, until):
                    break
            lib.uhps_shop_relink_flush(h)
            assert costs.tolist() == [span(mach, dur, order) for order in pool]
            return min(costs), pool.tolist(), lib.uhps_shop_relink_work(h)
        finally:
            lib.uhps_shop_relink_free(h)

    full = cut(2**62, 2**62)
    assert full == cut(2**62, 1)
    scores = [cut(t, t)[0] for t in range(1, full[2], max(1, full[2] // 50))] + [full[0]]
    assert scores == sorted(scores, reverse=True)


def test_fjsp_budget():
    with np.testing.assert_raises_regex(ValueError, "num_steps"):
        uhps.fjsp([[[(0, 1)]]], num_steps=0)


def test_window_queue():
    # Changing time units must preserve both the trajectory and the processing order of tied heads and tails.
    rng = np.random.default_rng(7)
    n, m = 8, 7
    mach = np.array([rng.permutation(m) for _ in range(n)], dtype=np.int32)
    dur = rng.choice([1, 17], (n, m)).astype(np.int32)

    def search(unit):
        seq = np.tile(np.arange(n, dtype=np.int32), m)
        best, st = np.empty_like(seq), np.zeros(17, dtype=np.int64)
        ms = uhps.anneal._lib.uhps_shop_tabu_win(n, m, mach.ravel(), (dur * unit).ravel(), seq, 0., 500, 17,
                                                best, 64 * unit, 25, 10, np.zeros(1), st)
        assert st[0] > 0 and st[3] == 0 and st[15] > 0
        assert ms == unit * span(mach, dur, best.reshape(m, n))
        return seq.tolist(), best.tolist(), st[[0, 8, 9, 15]].tolist()

    assert search(1) == search(2**15)


test_cyclic_parent()
test_pool_renewal()
test_path_cuts()
test_waiting_keys()
test_singleton_pool()
test_shop_budget()
test_durations()
test_fjsp_budget()
test_window_queue()
print("waiting keys, singleton pool, restart budgets and window queue passed")

rng = np.random.default_rng(13)
for n, m in ((2, 4), (3, 3), (4, 2), (3, 4), (4, 3)):
    for s in range(4):
        mach = np.array([rng.permutation(m) for _ in range(n)])
        dur = rng.integers(1, 10, (n, m))
        best = optimum(mach, dur)
        assert check(mach, dur, s, 50) == best, (n, m, s, best)
    print(f"{n} jobs x {m} machines: the optimum on 4 of 4")

# ft06: (machine, time) per operation, job by job
ft06 = np.array([[2, 1, 0, 3, 1, 6, 3, 7, 5, 3, 4, 6], [1, 8, 2, 5, 4, 10, 5, 10, 0, 10, 3, 4],
                 [2, 5, 3, 4, 5, 8, 0, 9, 1, 1, 4, 7], [1, 5, 0, 5, 2, 5, 3, 3, 4, 8, 5, 9],
                 [2, 9, 1, 3, 4, 5, 5, 4, 0, 3, 3, 1], [1, 3, 3, 3, 5, 9, 0, 10, 4, 4, 2, 1]])
mach, dur = ft06[:, 0::2], ft06[:, 1::2]
assert check(mach, dur, 1, 100) == 55
print("ft06: 55, its optimum")

mach = np.array([rng.permutation(5) for _ in range(8)]); dur = rng.integers(1, 50, (8, 5))
a, b = uhps.shop(mach, dur, num_steps=20, seed=4), uhps.shop(mach, dur, num_steps=20, seed=4)
assert a == b, "a seed gives different schedules"
check(mach, dur, 4, 20)
print("a run is a function of the seed and the budget")

for label, m_, d_ in (("one job", mach[:1], dur[:1]), ("shapes differ", mach, dur[:, :4]),
                      ("a machine twice", np.where(mach == 1, 0, mach), dur), ("a zero duration", mach, dur * 0),
                      ("one dimension", mach[0], dur[0])):
    try:
        uhps.shop(m_, d_, num_steps=5)
        raise AssertionError(("not refused", label))
    except ValueError:
        pass
print("refusals: one job, shapes that differ, a machine twice in a job, a zero duration, not n x m")

# the time-window search (from SHOP_WINDOWS operations) ends when nothing is left to search: 50 jobs on 100 machines,
# unit durations, job j's operation i on machine (2j + i) mod 100; every non-delay start is at the longest job's 100,
# the lower bound, and the critical path holds no machine arc, so no window has a move
import time
mach = np.array([[(2 * j + i) % 100 for i in range(100)] for j in range(50)]); dur = np.ones((50, 100), dtype=int)
t = time.process_time()
books = {}
assert uhps.shop(mach, dur, num_steps=10**6, seed=1, cpu_limit=30.0, books=books)[0] == 100
assert books["record"]["spent"] == 0, books["record"]
assert time.process_time() - t < 10, "the time-window search ran on at the lower bound"
assert check(mach, dur, 1, 10**6) == 100   # a budget no search could spend in this test's time
print("time windows: a schedule at the lower bound ends the run (num_steps 10^6, and cpu_limit 30 s)")
print("ok: every test passed")
