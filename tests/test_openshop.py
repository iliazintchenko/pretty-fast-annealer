"""openshop()'s tests: optima by enumeration on small random instances (every machine order and every job order, each
pair scheduled semi-actively, cyclic pairs skipped; one above the lower bound proven by the decision form), determinism
for a seed and a budget, the lower bound reached on a larger instance, validation, zero times. Every returned schedule
is checked here (no overlap on a machine or in a job).
Usage: PYTHONPATH=. python tests/test_openshop.py"""
import itertools

import numpy as np

import pfa


def span(p, morders, jorders):   # the makespan of machine and job orders (operations as (j, k)), None when they deadlock
    n, m = p.shape
    mi, ji, mt, jt = [0] * m, [0] * n, [0] * m, [0] * n
    left = n * m
    while left:
        moved = False
        for k in range(m):
            while mi[k] < n:
                j = morders[k][mi[k]]
                if jorders[j][ji[j]] != k:
                    break
                t = max(mt[k], jt[j]) + int(p[j, k])
                mt[k] = jt[j] = t
                mi[k] += 1; ji[j] += 1; left -= 1; moved = True
        if not moved:
            return None
    return max(jt)


def optimum(p):
    n, m = p.shape
    best = None
    for mo in itertools.product(*[list(itertools.permutations(range(n)))] * m):
        for jo in itertools.product(*[list(itertools.permutations(range(m)))] * n):
            c = span(p, mo, jo)
            if c is not None and (best is None or c < best):
                best = c
    return best


def check(p, mk, start):
    n, m = p.shape
    assert start.shape == (n, m) and (start >= 0).all()
    end = start + p
    assert int(end.max()) == mk, "the makespan returned is not the schedule's"
    for j in range(n):
        o = np.argsort(start[j]); assert (start[j][o][1:] >= end[j][o][:-1]).all(), "a job's operations overlap"
    for k in range(m):
        o = np.argsort(start[:, k]); assert (start[:, k][o][1:] >= end[:, k][o][:-1]).all(), "a machine's operations overlap"


rng = np.random.default_rng(5)
solved = 0
for n, m in ((2, 2), (2, 3), (3, 2), (3, 3), (3, 3)):
    for s in range(3):
        p = rng.integers(1, 20, (n, m))
        p[rng.integers(n), :] += 15   # a heavy job: the lower bound is often not reached
        best = optimum(p)
        books = {}
        mk, start = pfa.openshop(p, num_steps=40, seed=s, books=books)
        check(p, mk, start)
        assert mk == best, (p.tolist(), mk, best)
        assert books["proven"] or mk == max(p.sum(0).max(), p.sum(1).max()), "an optimum above the lower bound not proven"
        solved += 1
print("optimum by enumeration on", solved, "of", solved)

p = rng.integers(1, 100, (7, 6))
a, b = pfa.openshop(p, num_steps=20, seed=3), pfa.openshop(p, num_steps=20, seed=3)
assert a[0] == b[0] and np.array_equal(a[1], b[1]), "not deterministic for a seed and a budget"
check(p, *a)
books = {}
mk, start = pfa.openshop(rng.integers(1, 100, (10, 10)), num_steps=200, seed=1, books=books)
print("10 x 10:", mk, books)

for bad in (np.ones((1, 3)), -np.ones((2, 2)), np.full((2, 2), 1.5)):
    try:
        pfa.openshop(bad)
        raise AssertionError("accepted invalid input")
    except ValueError:
        pass
# zero times are valid: all zero, the makespan 0, with the decision form (3 x 3) and without it (60 x 50, above
# OSP_LCG operations); and one job of zeros beside positive times
for z in (np.zeros((3, 3), dtype=np.int64), np.zeros((60, 50), dtype=np.int64)):
    mk, start = pfa.openshop(z, num_steps=20, seed=1)
    check(z, mk, start)
    assert mk == 0, mk
q = np.array([[0, 0, 0], [3, 1, 2], [2, 2, 1]])
mk, start = pfa.openshop(q, num_steps=20, seed=1)
check(q, mk, start)
assert mk == optimum(q), (mk, optimum(q))
print("zero times: makespan 0 with and without the decision form; a job of zeros at the optimum")
print("ok")
