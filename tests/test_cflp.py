"""cflp(): on small random instances the single-source cost is the optimum found by enumerating every assignment, the
multi-source cost the optimum over every open set of its transportation problem (scipy's linprog); loads are within
the capacities and a seed gives the same result; on tight random instances (total capacity a few per cent above the
demand) the single-source cost is the optimum too, and the LP's dives enter their repair (a rounded state that reaches
no feasible state) on some. No data. Usage: PYTHONPATH=. python tests/test_cflp.py"""
import itertools
import os

import numpy as np
from scipy.optimize import linprog

import uhps
from uhps._anneal.bindings import _lib
from uhps._anneal.location import _cflp_arrays, _cflp_cover, _cflp_lp

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


def single(f, s, d, c):
    """the least cost over every assignment within the capacities"""
    n, m = c.shape
    A = np.array(list(itertools.product(range(n), repeat=m)))
    load = np.zeros((len(A), n), dtype=np.int64)
    for j in range(m):
        load[np.arange(len(A)), A[:, j]] += d[j]
    ok = (load <= s).all(axis=1)
    cost = c[A, np.arange(m)].sum(axis=1) + ((load > 0) * f).sum(axis=1)
    return int(cost[ok].min())


def multi(f, s, d, c):
    """the least cost over every open set of its opening cost plus its transportation optimum"""
    n, m = c.shape
    best = np.inf
    for o in itertools.product((0, 1), repeat=n):
        idx = [i for i in range(n) if o[i]]
        if s[idx].sum() < d.sum():
            continue
        k = len(idx)
        A_eq = np.zeros((m, k * m)); A_ub = np.zeros((k, k * m))
        for a, i in enumerate(idx):
            A_ub[a, a * m:(a + 1) * m] = 1
            for j in range(m):
                A_eq[j, a * m + j] = 1
        r = linprog((c[idx] / d[None, :]).ravel(), A_ub=A_ub, b_ub=s[idx], A_eq=A_eq, b_eq=d, bounds=(0, None), method="highs")
        best = min(best, f[idx].sum() + r.fun)
    return best


rng = np.random.default_rng(5)
for t in range(40):
    n, m = int(rng.integers(2, 5)), int(rng.integers(3, 8))
    d = rng.integers(1, 20, m)
    s = rng.integers(5, 40, n)
    while s.sum() < 1.3 * d.sum() or s.max() < d.max():
        s = s + 3
    f = rng.integers(0, 60, n)
    c = rng.integers(0, 40, (n, m))
    cost, a = uhps.cflp(f, s, d, c, num_steps=200_000, seed=t)
    assert cost == single(f, s, d, c), (t, cost, single(f, s, d, c))
    assert (np.bincount(a, weights=d, minlength=n) <= s).all()
    assert uhps.cflp(f, s, d, c, num_steps=200_000, seed=t)[0] == cost
    mc, op, X = uhps.cflp(f, s, d, c, single_source=False, num_steps=200_000, seed=t)
    opt = multi(f, s, d, c)
    assert abs(mc - opt) <= 1e-6 * max(1.0, opt), (t, mc, opt)
    assert (X.sum(axis=0) == d).all() and (X.sum(axis=1) <= s).all()
tight = 0
for t in range(30):   # tight capacities: the dives' repair and the second kick lane
    n, m = int(rng.integers(3, 5)), int(rng.integers(5, 8))
    d = rng.integers(5, 20, m)
    s = np.maximum(d.max(), rng.multinomial(int(d.sum() * 1.06) + n, np.ones(n) / n))
    f = rng.integers(20, 60, n)
    c = rng.integers(0, 40, (n, m))
    A = np.array(list(itertools.product(range(n), repeat=m)))
    load = np.zeros((len(A), n), dtype=np.int64)
    for j in range(m):
        load[np.arange(len(A)), A[:, j]] += d[j]
    if not (load <= s).all(axis=1).any():   # no single-source assignment fits
        continue
    cost, a = uhps.cflp(f, s, d, c, num_steps=200_000, seed=t)
    assert cost == single(f, s, d, c), (t, cost, single(f, s, d, c))
    assert (np.bincount(a, weights=d, minlength=n) <= s).all()
    assert uhps.cflp(f, s, d, c, num_steps=200_000, seed=t)[0] == cost
    hit = [False]
    _cflp_lp(*(np.ascontiguousarray(v, dtype=np.int64) for v in (f, s, d, c)), True, t, None, hit)
    tight += hit[0]
assert tight > 0, "no tight instance entered the dives' repair"

# The cheapest split fills the small facility with parts of two customers. The only
# whole packing must move a different customer. An unused site pays no opening fee.
for s, d, c in [([6, 4], [4, 3, 3], [[100, 100, 100], [108, 103, 103]]),
                ([1, 1], [1], [[10], [100]])]:
    f, s, d, c = (np.array(x, np.int64) for x in ([10, 20], s, d, c))
    n, m = c.shape
    lib = _lib
    byf = _cflp_arrays(f, s, d, c, False)[-1]
    h = lib.uhps_cflms_new(n, m, f, s, d, c.ravel(), byf, 1, 5, 15, 4)
    try:
        fl, a = np.empty(n * m, np.int64), np.full(m, -1, np.int32)
        lib.uhps_cflms_flows(h, np.ones(n, np.uint8), fl)
        cost = lib.uhps_cflms_pack(h, 1000, 200_000, a)
        assert (a >= 0).all() and (np.bincount(a, weights=d, minlength=n) <= s).all()
        assert cost == single(f, s, d, c) == f[np.unique(a)].sum() + c[a, np.arange(m)].sum()
    finally:
        lib.uhps_cflms_free(h)

# The cheapest cover must move the largest customer with no slack.
# One extra unit lets it move a cheaper, smaller customer instead.
f, s, d, c = (np.array(v, np.int64) for v in
              ([300, 200, 550], [6, 4, 10], [4, 3, 3], [[0, 0, 0], [2, 1, 1], [0, 0, 0]]))
for spare in (0, 1):
    s[0] = 6 + spare
    byf = _cflp_arrays(f, s, d, c, False)[-1]
    h = lib.uhps_cflms_new(3, 3, f, s, d, c.ravel(), byf, 1, 5, 15, 4)
    try:
        fl, a = np.empty(9, np.int64), np.full(3, -1, np.int32)
        covers = _cflp_cover(h, f, s, d, c, d * 50., fl, 20, 0.)
        op = np.array([1, 1, 0], np.uint8)
        assert len(covers) == 5 and min(covers, key=covers.get) == op.tobytes()
        lib.uhps_cflms_flows(h, op, fl)
        cost = lib.uhps_cflms_fill(h, 550, 10_000_000, a)
        assert cost == single(f, s, d, c) == f[np.unique(a)].sum() + c[a, np.arange(3)].sum()
        assert (a >= 0).all() and (np.bincount(a, weights=d, minlength=3) <= s).all()
    finally:
        lib.uhps_cflms_free(h)
# Many service ties, both sites essential. Price all possible loads at the
# first site independently, including the case of a single spare unit.
d = np.tile(np.array([2, 3, 5, 7], np.int64), 5)
c = np.array([[0, 1, 1, 0, 0] * 4, [0, 1, 0, 1, 0] * 4], np.int64)
f = np.array([400, 500], np.int64)
dp = {0: 0}
for w, (u, v) in zip(d, c.T):
    nxt = {r: z + v for r, z in dp.items()}
    for r, z in dp.items():
        nxt[r+w] = min(nxt.get(r+w, np.inf), z+u)
    dp = nxt
for spare in (0, 1):
    s = np.array([42, 43 + spare], np.int64)
    byf = _cflp_arrays(f, s, d, c, False)[-1]
    h = lib.uhps_cflms_new(2, len(d), f, s, d, c.ravel(), byf, 1, 5, 15, 4)
    try:
        lib.uhps_cflms_flows(h, np.ones(2, np.uint8), np.empty(c.size, np.int64))
        a = np.full(len(d), -1, np.int32)
        cost = lib.uhps_cflms_fill(h, 1000, 1 << 35, a)
        assert (a >= 0).all() and (np.bincount(a, weights=d, minlength=2) <= s).all()
        assert cost == f.sum() + min(dp[r] for r in range(42-spare, 43)) == f.sum() + c[a, np.arange(len(d))].sum()
    finally:
        lib.uhps_cflms_free(h)
print("ok", tight, "tight")
