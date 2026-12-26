"""colour(): on small random graphs the chromatic number by enumeration gives a legal colouring and one colour fewer the
least conflicts by enumeration; complete graphs reach the balanced partition's conflicts; a planted 4-colourable graph
is coloured legally; a seed gives the same colouring; refusals. Every returned colouring's conflicts are recounted.
No data. Usage: PYTHONPATH=. python tests/test_colour.py"""
import itertools
import os

import numpy as np

import uhps

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))

with np.testing.assert_raises_regex(ValueError, "num_steps"):
    uhps.colour([[0, 1]], 1, num_steps=0)

# With one colour each generation takes two thousand iterations and every fresh start another thousand.
books = {}
assert uhps.colour([[0, 1]], 1, num_steps=12000, books=books)[0] == 1
assert books["record"]["spent"] == 12000, books["record"]
print("four generations and kicks charged once")


def conflicts(e, x):
    return int((x[e[:, 0]] == x[e[:, 1]]).sum())


def least(e, n, k):   # the fewest conflicts over all colourings, vertex 0 at colour 0 (colours are interchangeable)
    X = np.array([(0,) + c for c in itertools.product(range(k), repeat=n - 1)], dtype=np.int8)
    return int((X[:, e[:, 0]] == X[:, e[:, 1]]).sum(1).min())


def check(e, n, k, seed, budget):
    c, x = uhps.colour(e, k, num_steps=budget, seed=seed, vertices=n)
    x = np.asarray(x)
    assert len(x) == n and x.min() >= 0 and x.max() < k, "a colour outside 0 .. k - 1"
    assert c == conflicts(e, x), "the conflicts returned are not the colouring's"
    return c


path = np.array([(i, i + 1) for i in range(99)])
assert check(path, 100, 2, 42, 1000) == 0

rng = np.random.default_rng(5)
cases = 0
for t in range(30):
    n, p = int(rng.integers(5, 9)), float(rng.uniform(0.3, 0.8))
    A = np.triu(rng.random((n, n)) < p, 1)
    e = np.argwhere(A)
    if len(e) == 0:
        continue
    chi = next(k for k in range(1, n + 1) if least(e, n, k) == 0)
    assert check(e, n, chi, t, 200_000) == 0, (t, n, chi)
    if chi > 1:
        assert check(e, n, chi - 1, t, 200_000) == least(e, n, chi - 1), (t, n, chi)
    cases += 1
print(f"{cases} random graphs (n 5-8): legal at the chromatic number, the least conflicts one colour below it")

for n, k in ((8, 7), (12, 5), (15, 4)):
    e = np.array(list(itertools.combinations(range(n), 2)))
    sizes = [n // k + (i < n % k) for i in range(k)]
    assert check(e, n, k, 1, 200_000) == sum(s * (s - 1) // 2 for s in sizes), (n, k)
print("complete graphs: the balanced partition's conflicts")

n, k = 300, 4
planted = rng.integers(0, k, n)
A = np.triu(rng.random((n, n)) < 0.15, 1) & (planted[:, None] != planted[None, :])
e = np.argwhere(A)
assert check(e, n, k, 3, 5_000_000) == 0
print(f"a planted {k}-colourable graph ({n} vertices, {len(e)} edges): legal")

a = uhps.colour(e, 3, num_steps=300_000, seed=9, vertices=n)
b = uhps.colour(e, 3, num_steps=300_000, seed=9, vertices=n)
assert a[0] == b[0] and np.array_equal(a[1], b[1]), "a seed gives different colourings"
print("a run is a function of the seed and the budget")

for label, args, kw in (("k 0", (e, 0), {}), ("negative index", (np.array([[0, -1]]), 2), {}),
                        ("vertices too few", (e, 3), {"vertices": n - 1}), ("one column", (e[:, :1], 3), {}),
                        ("no edges", (np.zeros((0, 2), dtype=int), 3), {})):
    try:
        uhps.colour(*args, num_steps=1000, **kw)
        raise AssertionError(("not refused", label))
    except ValueError:
        pass
print("refusals: k below 1, a negative index, vertices not above every index, not E x 2, no edges")
print("ok: every test passed")
