"""wtardiness(release=)'s tests: optima by enumeration on small random instances (weighted completion with d = 0, weighted
tardiness, with setups), the cost recomputed here, determinism for a seed and a budget, the target, validation.
Usage: PYTHONPATH=. python tests/test_wt_release.py"""
import numpy as np

import uhps
from oracles import wt_brute, wt_cost

rng = np.random.default_rng(5)
cases = 0
for n in (4, 6, 8):
    for k in range(6):
        p, w = rng.integers(1, 30, n), rng.integers(1, 10, n)
        r = rng.integers(0, int(p.sum() * (0.3 + 0.3 * k)), n)
        d = np.zeros(n, dtype=np.int64) if k % 3 == 0 else rng.integers(0, int(p.sum()), n)
        s = rng.integers(0, 15, (n, n)) if k % 3 == 2 else None
        c, order = uhps.wtardiness(p, w, d, setups=s, release=r, num_steps=2_000_000, seed=k)
        assert sorted(order.tolist()) == list(range(n))
        assert c == wt_cost(p, w, d, order, r=r, s=s), (n, k)
        opt = wt_brute(p, w, d, r=r, s=s)
        assert c == opt, (n, k, c, opt)
        cases += 1

# a release date of 0 everywhere is the plain problem: the release-date search's order costs what the order costs
# without release dates, and that search reaches the plain search's cost on this instance
p, w, d = rng.integers(1, 50, 30), rng.integers(1, 10, 30), rng.integers(0, 600, 30)
c0, _ = uhps.wtardiness(p, w, d, num_steps=3_000_000, seed=1)
c1, o1 = uhps.wtardiness(p, w, d, release=np.zeros(30, dtype=np.int64), num_steps=3_000_000, seed=1)
assert c1 == wt_cost(p, w, d, o1) and c1 == c0, (c0, c1)

# determinism, the target, books
n = 60
p, w, r = rng.integers(1, 100, n), rng.integers(1, 10, n), rng.integers(0, 50 * n, n)
d = np.zeros(n, dtype=np.int64)
a = uhps.wtardiness(p, w, d, release=r, num_steps=500_000, seed=3)
b = uhps.wtardiness(p, w, d, release=r, num_steps=500_000, seed=3)
assert a[0] == b[0] and np.array_equal(a[1], b[1])
bk = {}
t = uhps.wtardiness(p, w, d, release=r, target=a[0] * 2, seed=3, books=bk, num_steps=10**12)
assert t[0] <= a[0] * 2 and bk["spent"] < 10**9 and bk["record"]["why"] == "target", bk["record"]
assert wt_cost(p, w, d, t[1], r=r) == t[0]

for bad in (dict(release=np.full(n, -1)), dict(release=np.zeros(n - 1, dtype=np.int64)), dict(release=np.zeros(n))):
    try:
        uhps.wtardiness(p, w, d, num_steps=1000, **bad)
    except ValueError:
        continue
    raise AssertionError(bad)
print(cases, "optima by enumeration")
print("ok: every test passed")
