"""flowshop()'s tests: optima by enumeration on small random instances, Johnson's rule on two machines, determinism for
a seed and a budget, the target, one machine, validation. Every returned order's makespan is recomputed here.
Usage: PYTHONPATH=. python tests/test_flowshop.py"""
import functools
import itertools

import numpy as np

import uhps
from oracles import check_order


def span(p, order):
    c = np.zeros(p.shape[1], dtype=np.int64)
    for j in order:
        t = 0
        for i in range(p.shape[1]):
            t = max(t, c[i]) + p[j, i]
            c[i] = t
    return int(c[-1])


check = functools.partial(check_order, span)   # check(p, makespan, order)


rng = np.random.default_rng(5)
# optimum by enumeration: n = 5 .. 8 jobs, 2 .. 6 machines
for n, m in ((5, 3), (6, 4), (7, 5), (8, 3), (8, 6)):
    for k in range(3):
        p = rng.integers(1, 100, size=(n, m))
        best = min(span(p, o) for o in itertools.permutations(range(n)))
        mk, order = uhps.flowshop(p, num_steps=3_000_000, seed=k)
        check(p, mk, order)
        assert mk == best, f"{n} x {m}: {mk}, the optimum {best}"
    print(f"{n} jobs x {m} machines: the optimum on 3 of 3")

# two machines: Johnson's rule is optimal
for k in range(5):
    p = rng.integers(1, 50, size=(30, 2))
    first = sorted((j for j in range(30) if p[j, 0] <= p[j, 1]), key=lambda j: p[j, 0])
    last = sorted((j for j in range(30) if p[j, 0] > p[j, 1]), key=lambda j: -p[j, 1])
    mk, order = uhps.flowshop(p, num_steps=5_000_000, seed=k)
    check(p, mk, order)
    assert mk == span(p, first + last), "Johnson's makespan not reached"
print("two machines: Johnson's makespan on 5 of 5")

# the same seed and budget twice
p = rng.integers(1, 100, size=(40, 8))
a, b = uhps.flowshop(p, num_steps=20_000_000, seed=3), uhps.flowshop(p, num_steps=20_000_000, seed=3)
assert a[0] == b[0] and (a[1] == b[1]).all(), "the same seed twice"
check(p, *a)
# the target ends the run at once when the first walk's makespan is at or below it
books = {}
mk, order = uhps.flowshop(p, num_steps=10**12, seed=3, target=10**6, books=books)
check(p, mk, order)
assert books["record"]["why"] == "target" and books["spent"] < 10**12, books["record"]
# one machine: the makespan is the sum
q = rng.integers(0, 9, size=(6, 1))
mk, order = uhps.flowshop(q, num_steps=10_000, seed=1)
assert mk == int(q.sum()), "one machine"
print("determinism, target, one machine: ok")

for bad in (np.zeros((1, 3), dtype=int), np.ones((3, 3)) * 1.5, -np.ones((3, 3), dtype=int), np.ones(4, dtype=int)):
    try:
        uhps.flowshop(bad, num_steps=10)
    except ValueError:
        continue
    raise AssertionError("bad input accepted")
print("validation: ok")
