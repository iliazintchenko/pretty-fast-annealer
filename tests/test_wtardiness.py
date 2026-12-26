"""wtardiness()'s tests: optima on small random instances (by a shortest path over job subsets without setups, by
enumeration with setups and first setups), determinism for a seed and a budget, the target, with setups a run the
strictest move filter does not trap, validation, a cost above
2^53 exact. Every returned order's cost is recomputed here.
Usage: PYTHONPATH=. python tests/test_wtardiness.py"""
from unittest.mock import patch

import numpy as np

import uhps
import uhps._anneal.scheduling as sch
from uhps._anneal.run import _run


def cost(p, w, d, s, f, order):
    C, c, prev = 0, 0, None
    for j in order:
        C += int(p[j]) + (0 if s is None else int(f[j]) if prev is None else int(s[prev, j]))
        c += int(w[j]) * max(0, C - int(d[j]))
        prev = j
    return c


def optimum(p, w, d):
    """Without setups: the least cost over orders by a shortest path over job subsets (a set's jobs end at its time sum)."""
    n = len(p)
    g = np.full(1 << n, 1 << 60, dtype=np.int64)
    g[0] = 0
    for S in range(1 << n):
        T = sum(int(p[k]) for k in range(n) if S >> k & 1)
        for k in range(n):
            if not S >> k & 1:
                v = int(g[S]) + int(w[k]) * max(0, T + int(p[k]) - int(d[k]))
                g[S | 1 << k] = min(g[S | 1 << k], v)
    return int(g[-1])


def brute(p, w, d, s, f):
    import itertools
    return min(cost(p, w, d, s, f, o) for o in itertools.permutations(range(len(p))))


rng = np.random.default_rng(3)
cases = 0
for n in (4, 6, 8):
    for k in range(4):
        p = rng.integers(1, 30, n)
        w = rng.integers(1, 10, n)
        d = rng.integers(0, int(p.sum()), n)
        s = rng.integers(0, 15, (n, n)) if k >= 2 else None
        f = rng.integers(0, 15, n) if k == 3 else (np.zeros(n, dtype=np.int64) if s is not None else None)
        opt = brute(p, w, d, s, f) if s is not None else optimum(p, w, d)
        c, order = uhps.wtardiness(p, w, d, setups=s, first=f if k == 3 else None, num_steps=2_000_000, seed=k)
        assert sorted(order.tolist()) == list(range(n))
        assert c == cost(p, w, d, s, f, order), "the cost returned is not the order's"
        assert c == opt, (n, k, c, opt)
        cases += 1
print(f"optimum on {cases} of {cases} small instances")

# larger instances: the returned cost is the order's, determinism for a seed and a budget, the target
p = rng.integers(1, 100, 40); w = rng.integers(1, 10, 40); d = rng.integers(0, int(p.sum()) // 2, 40)
s = rng.integers(0, 30, (40, 40))
for st in (None, s):
    b = {}
    c1, o1 = uhps.wtardiness(p, w, d, setups=st, num_steps=3_000_000, seed=5, books=b)
    c2, o2 = uhps.wtardiness(p, w, d, setups=st, num_steps=3_000_000, seed=5)
    assert c1 == c2 and (o1 == o2).all(), "not deterministic"
    assert c1 == cost(p, w, d, st, np.zeros(40, dtype=np.int64), o1)
    assert st is not None or b["walks"][0]["dynas"] > 0, "the dynasearch never lowered the cost"   # setups: the RVND
    c3, _ = uhps.wtardiness(p, w, d, setups=st, num_steps=10**12, seed=5, target=c1 + 10**6)
    assert c3 <= c1 + 10**6
print("determinism, books and the target")

# with setups the descent's learned filter cannot trap the run: thresholds at the least learned setup change
# (WT_QUANT 0: nearly every move filtered out) on an instance of n 60, tau 0.3, R 0.25, eta 0.75; a filtered
# descent below the walk's best goes on with every move priced and loosens the filter where it hid a gain, so the run
# still falls after the learning kicks (a filter that is never checked ends at 684 and 770, the default filter 170-180)
r = np.random.default_rng(228003)
n = 60
p = r.integers(50, 151, n); w = r.integers(0, 11, n)
d = np.where(r.random(n) < 0.3, r.integers(3858, 5146, n), r.integers(5145, 5697, n))
S = r.integers(0, 151, (n + 1, n))
with patch.object(sch, "WT_QUANT", 0.0):
    for seed in (2, 3):
        c, o = uhps.wtardiness(p, w, d, setups=S[:n], first=S[n], num_steps=300_000_000, seed=seed)
        assert c == cost(p, w, d, S[:n], S[n], o)
        assert c < 400, f"seed {seed}: {c} under the strictest filter"
print("with setups, the strictest filter does not trap the run")

for bad in (dict(p=[1], w=[1], d=[1]), dict(p=[1, -1], w=[1, 1], d=[1, 1]), dict(p=[1, 2], w=[1], d=[1, 1]),
            dict(p=[1.5, 2], w=[1, 1], d=[1, 1])):
    try:
        uhps.wtardiness(bad["p"], np.array(bad["w"]), np.array(bad["d"]), num_steps=10)
    except ValueError:
        continue
    raise AssertionError(f"accepted {bad}")
try:
    uhps.wtardiness([1, 2], [1, 1], [1, 1], first=[0, 0], num_steps=10)
    raise AssertionError("accepted first without setups")
except ValueError:
    pass
print("validation")

# A problem without setups needs only per-job data at the kernel boundary.
n = 256
p = np.ones(n, dtype=np.int32)
with patch.object(sch, "_run", wraps=_run) as run:
    c, order = uhps.wtardiness(p, p, np.full(n, n), num_steps=10**6, target=0)
    sizes = [a.size for a in run.call_args.kwargs["cost"].arrays]
    assert max(sizes) <= n, sizes
assert c == 0 and np.array_equal(np.sort(order), np.arange(n))
print("linear storage for jobs without setups")

# costs past float64's exact integers: two jobs of processing time and weight 100000001, due at 0; every order costs
# 3 x 100000001^2, an odd integer above 2^53, returned exactly
p = np.array([100000001, 100000001])
cost, order = uhps.wtardiness(p, p, np.zeros(2, dtype=np.int64), num_steps=10**5, seed=1)
assert cost == 3 * 100000001**2 and sorted(order.tolist()) == [0, 1], (cost, order)
print("a cost above 2^53: exact")
