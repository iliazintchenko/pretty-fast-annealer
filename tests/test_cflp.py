"""cflp(): on small random instances the single-source cost is the optimum found by enumerating every assignment, the
multi-source cost the optimum over every open set of its transportation problem (scipy's linprog); loads are within
the capacities and a seed gives the same result; on tight random instances (total capacity a few per cent above the
demand) the single-source cost is the optimum too, and the LP's dives enter their repair (a rounded state that reaches
no feasible state) on some. No data. Usage: PYTHONPATH=. python tests/test_cflp.py"""
import itertools
import os

import numpy as np
from scipy.optimize import linprog

import pfa

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))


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
    cost, a = pfa.cflp(f, s, d, c, num_steps=200_000, seed=t)
    assert cost == single(f, s, d, c), (t, cost, single(f, s, d, c))
    assert (np.bincount(a, weights=d, minlength=n) <= s).all()
    assert pfa.cflp(f, s, d, c, num_steps=200_000, seed=t)[0] == cost
    mc, op, X = pfa.cflp(f, s, d, c, single_source=False, num_steps=200_000, seed=t)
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
    cost, a = pfa.cflp(f, s, d, c, num_steps=200_000, seed=t)
    assert cost == single(f, s, d, c), (t, cost, single(f, s, d, c))
    assert (np.bincount(a, weights=d, minlength=n) <= s).all()
    assert pfa.cflp(f, s, d, c, num_steps=200_000, seed=t)[0] == cost
    hit = [False]
    pfa.anneal._cflp_lp(*(np.ascontiguousarray(v, dtype=np.int64) for v in (f, s, d, c)), True, t, None, hit)
    tight += hit[0]
assert tight > 0, "no tight instance entered the dives' repair"
print("ok", tight, "tight")
