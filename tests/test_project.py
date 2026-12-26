"""project()'s tests without data: a budget spent exactly when the critical path is unreachable; the moves that reach
the bound on a blocked chain; backtracking around the budget and load thresholds; the smallest projects; validation.
Every schedule is rechecked. The tests on PSPLIB's instances are in test_project_psplib.py.
Usage: PYTHONPATH=. python tests/test_project.py"""
import numpy as np

import psplib
import uhps
from uhps._anneal.bindings import _lib
from uhps._anneal.scheduling import _Project

L = _lib


def ok(label, d, r, c, s, mk, st):
    assert psplib.check(d, r, c, s, st) == mk, label
    print(f"{label}: makespan {mk}, checked")


# The two parallel activities use the whole resource. The critical path is unreachable,
# so even a budget ending halfway through a justification must be spent exactly.
fork = ([1, 2, 3, 2], [[0], [1], [1], [1]], [1], [[1, 2], [3], [3], []])
Q = _Project(*fork)
for budget in (*range(1, 32), 5001, 20_000, 20_001):
    m, y, info = Q.run(budget, 7, Q.cp)
    assert m == 8 and psplib.check(*fork, Q.starts(y)) == m
    assert info["schedules"] == budget == 1 + sum(ln["schedules"] for ln in info["lanes"])

# The last resource blocks the start of a long chain. Moving the short branch
# past it reaches the bound, including a nonempty source and sink and a zero-time join.
req8 = np.zeros((6, 8), dtype=int)
req8[1, 7], req8[2, 7] = 127, 1
branches = ([1, 3, 1, 6, 0, 2], req8, [127] * 8, [[1, 2], [4], [3], [4], [5], []])
B = _Project(*branches)
h = L.uhps_project_new(B.n, B.K, B.dur, B.req, B.cap, B.ps, B.pl, B.ss, B.sl, 7, 2, 0., 0, 0., 0., 0.,
                      None, None, None, None, None, 0, None, None, None, None)
try:
    order, start = np.arange(B.n, dtype=np.int32), np.empty(B.n, dtype=np.int32)
    assert L.uhps_project_blocks(h, 100, 7, B.cp, order) == B.cp == 10
    assert 2 < L.uhps_project_count(h) <= 100
    assert L.uhps_project_decode(B.n, B.K, B.dur, B.req, B.cap, B.ps, B.pl, None, None, None, order, start, None) == B.cp
    assert psplib.check(*branches, start) == B.cp
finally:
    L.uhps_project_free(h)

# Several jobs must share each resource. Exercise backtracking with nonempty
# compulsory parts and zero-duration joins, including a cut during a repair
# and both sides of the budget and load thresholds for displacements.
parallel = ([1, 3, 5, 4, 6, 2, 0, 0, 4, 5, 3, 1],
            [[0, 0], [3, 1], [1, 4], [2, 2], [4, 1], [1, 3], [0, 0], [0, 0],
             [2, 3], [3, 2], [1, 2], [0, 0]], [4, 4],
            [[1, 2, 3, 4, 5], [6], [6], [7], [7], [10], [8], [9], [11], [11], [11], []])
Pj = _Project(*parallel)
wide = 200 * Pj.n
work = (Pj.dur @ Pj.req.reshape(Pj.n, Pj.K) / Pj.cap).mean()
bound = int(work / 1.25)
assert Pj.cp <= bound < work / 1.25 < bound + 1 < work
for count, target in [(3, Pj.cp), (17, Pj.cp), (501, Pj.cp), (wide - 1, bound), (wide, bound), (wide, bound + 1)]:
    h = L.uhps_project_new(Pj.n, Pj.K, Pj.dur, Pj.req, Pj.cap, Pj.ps, Pj.pl, Pj.ss, Pj.sl, 9, 2, 0., 0, 0., 0., 0.,
                          None, None, None, None, None, 0, None, None, None, None)
    try:
        order, start = np.arange(Pj.n, dtype=np.int32), np.empty(Pj.n, dtype=np.int32)
        v = L.uhps_project_blocks(h, count, 9, target, order)
        assert L.uhps_project_count(h) == count
        assert L.uhps_project_decode(Pj.n, Pj.K, Pj.dur, Pj.req, Pj.cap, Pj.ps, Pj.pl, None, None, None, order, start, None) == v
        assert psplib.check(*parallel, start) == v
    finally:
        L.uhps_project_free(h)

# the smallest projects
for label, d, r, c, s in (("one activity", [3], [[1]], [1], [[]]),
                          ("two in a chain", [2, 4], [[1], [1]], [1], [[1], []]),
                          ("two apart, one unit", [2, 4], [[1], [1]], [1], [[], []]),
                          ("all zero durations", [0, 0, 0], [[1], [1], [1]], [1], [[1], [2], []])):
    m, st_ = uhps.project(d, r, c, s, num_steps=200, seed=1)
    ok(label, np.array(d), np.array(r), np.array(c), s, m, st_)
assert uhps.project([2, 4], [[1], [1]], [1], [[], []], num_steps=200)[0] == 6
assert uhps.project([5], [[1]], [1], [[]], num_steps=1)[0] == 5

# validation
bad = (("a cycle", ([1, 1], [[1], [1]], [1], [[1], [0]])),
       ("a request above capacity", ([1], [[2]], [1], [[]])),
       ("requests of the wrong shape", ([1, 1], [[1]], [1], [[], []])),
       ("successors of the wrong length", ([1, 1], [[1], [1]], [1], [[]])),
       ("a successor out of range", ([1], [[1]], [1], [[5]])),
       ("a self-arc", ([1], [[1]], [1], [[0]])),
       ("a negative duration", ([-1], [[1]], [1], [[]])),
       ("a fractional duration", ([1.5], [[1]], [1], [[]])),
       ("a zero capacity", ([1], [[0]], [0], [[]])))
for label, args in bad:
    try:
        uhps.project(*args, num_steps=10)
    except ValueError as e:
        print(f"ValueError on {label}: {e}")
    else:
        raise AssertionError(f"no ValueError on {label}")
try:
    uhps.project([1], [[1]], [1], [[]], num_steps=0)
except ValueError as e:
    print(f"ValueError on num_steps 0: {e}")
else:
    raise AssertionError("no ValueError on num_steps 0")
print("ok: every test passed")
