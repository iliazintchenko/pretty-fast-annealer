"""lop()'s tests: optima by enumeration on small random instances (non-negative and signed weights), a hidden order
recovered when every weight agrees with it, determinism for a seed and a budget, the target, validation; a hidden
order and determinism on the memetic pool's path (LOP_POOL_N items), also with a pool sized above LOP_POP by the
budget. Every returned order's score is recomputed here.
Usage: PYTHONPATH=. python tests/test_lop.py"""
import functools
import itertools

import numpy as np

import uhps
from uhps._anneal.ordering import _LopOrder
from oracles import check_order


def score(a, order):
    return int(sum(a[order[i], order[j]] for i in range(len(order)) for j in range(i + 1, len(order))))


check = functools.partial(check_order, score)   # check(a, score, order)


def test_weight_range():
    for dtype in (np.int32, np.int64):
        a = np.zeros((3, 3), dtype=dtype)
        a[0, 1] = np.iinfo(dtype).min
        with np.testing.assert_raises(ValueError):
            uhps.lop(a, num_steps=100)
        with np.testing.assert_raises(ValueError):
            uhps.anneal.run(order=3, cost=a.T, num_steps=100)


if __name__ == "__main__":
    test_weight_range()
    print("both order interfaces reject signed minima outside the weight range")
rng = np.random.default_rng(7)
# optimum by enumeration: n = 4 .. 8
for n in (4, 5, 6, 7, 8):
    for k in range(3):
        a = rng.integers(0, 100, size=(n, n)) if k < 2 else rng.integers(-50, 50, size=(n, n))
        best = max(score(a, o) for o in itertools.permutations(range(n)))
        s, order = uhps.lop(a, num_steps=2_000_000, seed=k)
        check(a, s, order)
        assert s == best, f"n {n}: {s}, the optimum {best}"
    print(f"n {n}: the optimum on 3 of 3")

# every weight agrees with a hidden order: the score is the sum of all weights, the order the hidden one
for k in range(4):
    n = 60
    hidden = rng.permutation(n)
    rank = np.empty(n, dtype=int); rank[hidden] = np.arange(n)
    a = rng.integers(1, 1000, size=(n, n)) * (rank[:, None] < rank[None, :])
    s, order = uhps.lop(a, num_steps=50_000_000, seed=k)
    check(a, s, order)
    assert s == int(a.sum()) and (order == hidden).all(), "the hidden order not recovered"
print("hidden order: recovered on 4 of 4")

# the same seed and budget twice; the target; the diagonal is not read
a = rng.integers(0, 100, size=(50, 50))
x, y = uhps.lop(a, num_steps=30_000_000, seed=3), uhps.lop(a, num_steps=30_000_000, seed=3)
assert x[0] == y[0] and (x[1] == y[1]).all(), "the same seed twice"
check(a, *x)
books = {}
s, order = uhps.lop(a, num_steps=10**12, seed=3, target=0, books=books)
check(a, s, order)
assert books["record"]["why"] == "target" and books["spent"] < 10**12, books["record"]
b = a.copy(); np.fill_diagonal(b, 10**6)
z = uhps.lop(b, num_steps=30_000_000, seed=3)
assert z[0] == x[0] and (z[1] == x[1]).all(), "the diagonal changed the run"
for bad in (np.zeros((3, 4), dtype=int), np.zeros((1, 1), dtype=int), np.ones((3, 3)), np.full((3, 3), 2**30)):
    try:
        uhps.lop(bad, num_steps=100)
        raise AssertionError("accepted an invalid a")
    except ValueError:
        pass
print("determinism, target, diagonal, validation: ok")

# Check both sides of the documented switch independently of the setting.
n = 370
assert not _LopOrder(np.zeros((n - 1, n - 1), dtype=int)).pool
assert _LopOrder(np.zeros((n, n), dtype=int)).pool
hidden = rng.permutation(n)
rank = np.empty(n, dtype=int); rank[hidden] = np.arange(n)
a = rng.integers(1, 1000, size=(n, n)) * (rank[:, None] < rank[None, :])
s, order = uhps.lop(a, num_steps=200_000_000, seed=1)
check(a, s, order)
assert s == int(a.sum()) and (order == hidden).all(), "the pool: the hidden order not recovered"
a = rng.integers(0, 100, size=(n, n))
x, y = uhps.lop(a, num_steps=200_000_000, seed=2), uhps.lop(a, num_steps=200_000_000, seed=2)
assert x[0] == y[0] and (x[1] == y[1]).all(), "the pool: the same seed twice"
check(a, *x)
print(f"the pool (n {n}): hidden order recovered, deterministic")

# the pool sized by the budget (LOP_POP_WORK lowered: 73 orders at this budget): the hidden order, the same seed twice
keep, uhps.anneal.LOP_POP_WORK = uhps.anneal.LOP_POP_WORK, 20
try:
    a = rng.integers(1, 1000, size=(n, n)) * (rank[:, None] < rank[None, :])
    s, order = uhps.lop(a, num_steps=200_000_000, seed=3)
    check(a, s, order)
    assert s == int(a.sum()) and (order == hidden).all(), "the sized pool: the hidden order not recovered"
    a = rng.integers(0, 100, size=(n, n))
    x, y = uhps.lop(a, num_steps=200_000_000, seed=4), uhps.lop(a, num_steps=200_000_000, seed=4)
    assert x[0] == y[0] and (x[1] == y[1]).all(), "the sized pool: the same seed twice"
    check(a, *x)
finally:
    uhps.anneal.LOP_POP_WORK = keep
print(f"the pool sized by the budget (n {n}): hidden order recovered, deterministic")
