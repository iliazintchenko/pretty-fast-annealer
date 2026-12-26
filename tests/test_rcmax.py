"""rcmax()'s tests: optima by enumeration of the assignments on small random instances, the bound ending the run,
determinism for a seed and a budget, validation. Every makespan is recomputed here.
Usage: PYTHONPATH=. python tests/test_rcmax.py"""
import itertools

import numpy as np

import uhps


def check(p, mk, machines):
    n, m = p.shape
    assert len(machines) == m and sorted(int(j) for q in machines for j in q) == list(range(n)), "not a partition"
    assert max(int(p[q, i].sum()) for i, q in enumerate(machines)) == mk, "the makespan is not the assignment's"


def optimum(p):
    n, m = p.shape
    return min(max(sum(int(p[j, i]) for j in range(n) if a[j] == i) for i in range(m))
               for a in itertools.product(range(m), repeat=n))


rng = np.random.default_rng(7)
for n, m in ((5, 2), (8, 2), (7, 3), (8, 3), (6, 4)):
    for k in range(3):
        p = rng.integers(1, 100, size=(n, m))
        mk, machines = uhps.rcmax(p, num_steps=2_000_000, seed=k)
        check(p, mk, machines)
        assert mk == optimum(p), f"n {n} m {m}: {mk}, the optimum {optimum(p)}"
print("small instances: the optimum on 15 of 15")

# the same seed and budget twice
p = rng.integers(1, 100, size=(60, 7))
a, b = uhps.rcmax(p, num_steps=5_000_000, seed=3), uhps.rcmax(p, num_steps=5_000_000, seed=3)
check(p, *a)
assert a[0] == b[0] and all((x == y).all() for x, y in zip(a[1], b[1])), "the same seed twice"
print("determinism: ok")

# identical machines and 12 jobs of 5 on 4: the bound 15 is reached and ends the run long before the budget
books = {}
mk, machines = uhps.rcmax(np.full((12, 4), 5), num_steps=10**12, seed=1, books=books)
check(np.full((12, 4), 5), mk, machines)
assert mk == books["bound"] == 15 and books["spent"] < 10**9
# one machine: the sum
p = rng.integers(1, 100, size=(9, 1))
assert uhps.rcmax(p, num_steps=10_000)[0] == int(p.sum())
for bad in (np.zeros((1, 3), dtype=int), np.ones((3, 2)), -np.ones((3, 2), dtype=int), np.ones(3, dtype=int)):
    try:
        uhps.rcmax(bad, num_steps=100)
        raise AssertionError("accepted an invalid instance")
    except ValueError:
        pass
print("the bound, one machine, validation: ok")
print("ok: every test passed")
