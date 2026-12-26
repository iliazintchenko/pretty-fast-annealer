"""locate()'s tests: the kernel's cost, gains and swap changes against a recount after random flips, loads and walk steps;
the optimum on small instances by enumeration; the kick; the sparse swap scan; the fold; the smallest problems;
validation. No data (the UflLib instance, num_steps, cpu_limit, target and determinism: test_locate_ufllib.py).
Usage: PYTHONPATH=. python tests/test_locate.py"""
import ctypes
import itertools
from unittest.mock import patch

import numpy as np

import uhps
from uhps import anneal
from uhps._anneal.bindings import _lib
from uhps._anneal.location import _Locate

L = _lib


def scratch(f, c, op):
    """cost and gains/losses from scratch, ties broken by a stable sort as in the kernel"""
    n, m = c.shape
    o = np.argsort(c, axis=0, kind="stable")
    S = np.zeros(n, dtype=np.int64); cost = int(f[op == 1].sum())
    for j in range(m):
        on = [i for i in o[:, j] if op[i]]
        d1 = int(c[on[0], j]); d2 = int(c[on[1], j]) if len(on) > 1 else 1 << 40
        cost += d1; S[on[0]] += d2 - d1
        S += np.where(op == 0, np.maximum(0, d1 - c[:, j]), 0)
    return cost, S


def checked(f, c, cost, x):
    assert x.dtype == np.int64 and set(np.unique(x)) <= {0, 1} and x.sum() >= 1
    idx = np.flatnonzero(x)
    assert cost == int(f[idx].sum() + c[idx].min(axis=0).sum()), "the open set's cost"
    return cost


with patch.object(L, "uhps_uflp_swapon", return_value=0), np.testing.assert_raises(MemoryError):
    uhps.locate(np.ones(4, dtype=int), np.zeros((4, 1), dtype=int), num_steps=1)
print("a failed swap allocation raised MemoryError")


# the kernel's exactness: random flips; asymmetric, n != m, many tied costs
rng = np.random.default_rng(5)
for n, m, flips in ((23, 31, 3000), (40, 17, 2000)):
    f, c = rng.integers(0, 6, n), rng.integers(0, 9, (n, m))
    P = _Locate(f, c)
    h = L.uhps_uflp_new(n, m, P.f, P.c, P.ord, P.cs, 3, anneal.UFLP_TMIN, anneal.UFLP_TMAX)
    op, S = np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.int64)
    refused = 0
    for t in range(flips):
        refused += L.uhps_uflp_flip(h, int(rng.integers(n))) == 0
        L.uhps_uflp_state(h, op, S)
        cb, Sb = scratch(f, c, op)
        assert L.uhps_uflp_cost(h) == cb and (S == Sb).all(), f"flip {t}: the kernel's cost or gains differ from scratch"
    L.uhps_uflp_free(h)
    print(f"exactness, {n} x {m}: {flips} random flips, the cost and all {n} gains or losses equal to scratch after each ({refused} refused: the last open one)")

# the swap: every closed x open swap's change of cost against scratch on random open sets, then the walk
# with swaps step by step
for n, m, sets, steps in ((23, 31, 6, 2000), (40, 17, 6, 2000)):
    f, c = rng.integers(0, 6, n), rng.integers(0, 9, (n, m))
    P = _Locate(f, c)
    h = L.uhps_uflp_new(n, m, P.f, P.c, P.ord, P.cs, 4, anneal.UFLP_TMIN, anneal.UFLP_TMAX)
    assert L.uhps_uflp_swapon(h)
    pairs = swaps = 0
    for t in range(sets):
        o = (rng.random(n) < 0.5).astype(np.uint8); o[rng.integers(n)] = 1
        L.uhps_uflp_load(h, o); k0 = scratch(f, c, o)[0]
        assert L.uhps_uflp_cost(h) == k0, f"set {t}: the loaded cost differs from scratch"
        for fi in np.flatnonzero(o == 0):
            for fr in np.flatnonzero(o == 1):
                y = o.copy(); y[fi] = 1; y[fr] = 0; pairs += 1
                assert L.uhps_uflp_sdelta(h, int(fi), int(fr)) == scratch(f, c, y)[0] - k0, f"set {t}: swap {fi} in, {fr} out"
    op, S = np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.int64)
    upkeep = 0
    for t in range(steps):
        L.uhps_uflp_state(h, op, S); before = op.copy()
        L.uhps_uflp_slice(h, 1)
        L.uhps_uflp_state(h, op, S)
        swaps += int(before.sum() == op.sum() and (before != op).sum() == 2)
        cb, Sb = scratch(f, c, op)
        assert L.uhps_uflp_cost(h) == cb and (S == Sb).all(), f"step {t}: the walk's cost or gains differ from scratch"
        if t % 100 == 99 or t == steps - 1:   # every pair again, under the walk's own moves
            for fi in np.flatnonzero(op == 0):
                for fr in np.flatnonzero(op == 1):
                    y = op.copy(); y[fi] = 1; y[fr] = 0; upkeep += 1
                    assert L.uhps_uflp_sdelta(h, int(fi), int(fr)) == scratch(f, c, y)[0] - cb, f"step {t}: swap {fi} in, {fr} out"
    L.uhps_uflp_free(h)
    assert swaps > 0, "the walk took no swap"
    print(f"the swap, {n} x {m}: {pairs} swaps' changes of cost equal to scratch after loads, {upkeep} more every 100th walk step; "
          f"{steps} walk steps ({swaps} of them swaps), the cost and all {n} gains or losses equal to scratch after each")

# the optimum on small instances, by enumeration
for t in range(6):
    n, m = 12, 20
    f, c = rng.integers(0, 3000, n), rng.integers(0, 1000, (n, m))
    opt = min(int(f[list(s)].sum() + c[list(s)].min(axis=0).sum()) for k in range(1, n + 1) for s in itertools.combinations(range(n), k))
    cost, x = uhps.locate(f, c, num_steps=2_000_000, seed=t)
    assert checked(f, c, cost, x) == opt, f"instance {t}: {cost} against the optimum {opt}"
print("the optimum by enumeration (4,095 open sets), 6 instances of 12 x 20: reached by every run at 2,000,000 counted work")

# the kick: the kick and its descent against scratch; then a run with the kick twice equal, its books; the kick's
# length 0; pmedian has no kick
r = np.random.default_rng(3); fk, ck = r.integers(50, 400, 90), r.integers(0, 1000, (90, 110))
P = _Locate(fk, ck)
for s in range(5):
    h = L.uhps_uflp_new(P.n, P.m, P.f, P.c, P.ord, P.cs, s, anneal.UFLP_TMIN, anneal.UFLP_TMAX)
    assert L.uhps_uflp_swapon(h)
    o0 = np.zeros(P.n, np.uint8); S = np.zeros(P.n, np.int64); L.uhps_uflp_state(h, o0, S)
    for kmin, kmax in ((7, 13), (0, 0), (1, 3)):
        L.uhps_uflp_load(h, o0); w0 = L.uhps_uflp_work(h)
        k = L.uhps_uflp_kick(h, kmin, kmax)
        o = np.zeros(P.n, np.uint8); L.uhps_uflp_state(h, o, S)
        y = np.zeros(P.n, np.uint8)
        assert kmin <= k <= kmax and L.uhps_uflp_cost(h) == P.cost(o) == L.uhps_uflp_best(h, y.ctypes.data) and (y == o).all()
        assert (o != o0).sum() <= 2 * k and (k > 0 or (o == o0).all())
        d = L.uhps_uflp_descend(h, anneal.UFLP_STALL, anneal.UFLP_CAP)
        assert d == L.uhps_uflp_best(h, y.ctypes.data) <= P.cost(o), "the descent ends at or below the kicked state"
        assert P.cost(y) == d and L.uhps_uflp_work(h) > w0, "a kick and its descent spend counted work"
    L.uhps_uflp_free(h)
print("the kick: 15 kicks (7-13, 0, 1-3 moves) and their descents equal to scratch, each spending counted work")
f2, c2 = r.integers(50, 400, 150), r.integers(0, 1000, (150, 200)); W = 40_000_000   # long enough that lane 1 opens
b1, b2 = {}, {}
k1, k2 = uhps.locate(f2, c2, num_steps=W, seed=11, books=b1), uhps.locate(f2, c2, num_steps=W, seed=11, books=b2)
assert k1[0] == k2[0] and (k1[1] == k2[1]).all() and b1["log"] == b2["log"] and (b1["kicks"], b1["kept"]) == (b2["kicks"], b2["kept"])
checked(f2, c2, *k1)
assert len(b1["lanes"]) >= 2 and b1["kicks"] > 0 and 0 <= b1["kept"] <= b1["kicks"]
print(f"the kick in a run: lane 1 opened at {b1['lanes'][1]['opened']:,.0f}; {b1['kicks']} kicks, {b1['kept']} kept; determinism")
b = {}
with patch.multiple(anneal, UFLP_KMIN=0, UFLP_KMAX=0):
    checked(f2, c2, *uhps.locate(f2, c2, num_steps=W, seed=11, books=b))
assert b["kicks"] > 0
b = {}; uhps.pmedian(c2, 5, num_steps=2_000_000, seed=3, books=b); assert "kicks" not in b
print("the kick's length 0 runs; pmedian has no kick")

# the smallest problems, at 1000 counted work and at a budget long enough that lane 1 (the kick) opens
for label, f_, c_, want in (("one facility, one city", [5], [[7]], 12),
                            ("one facility, three cities", [5], [[1, 2, 3]], 11),
                            ("two facilities, one city", [9, 1], [[0], [5]], 6),
                            ("three facilities, one city", [9, 1, 4], [[0], [5], [2]], 6),
                            ("all zero", [0, 0], [[0, 0, 0], [0, 0, 0]], 0)):
    for budget in (1000, 2_000_000):
        b = {}
        cost, x = uhps.locate(np.array(f_), np.array(c_), num_steps=budget, seed=1, books=b)
        assert checked(np.array(f_), np.array(c_), cost, x) == want, (label, budget, cost)
        k, l = np.shape(c_)   # within one step's bound of the budget (above), never past it
        assert budget - (2 * k + k * k + 2 * l + 6 * k * l) < b["spent"] <= max(budget, b["log"][0][0]), (label, budget, b["spent"])
        print(f"{label}, num_steps {budget:,}: cost {cost}, {len(b['lanes'])} lanes, {b['kicks']} kicks")

# the sparse swap scan: from a loaded open set, one step reaches the cost of the best of every flip and every closed x
# open swap (many open, so the gate admits it); a default run's cost recounted
def sparse_step(P, o):
    """one step's cost from o, and the cost of the best move by every flip's and every swap's change"""
    h = L.uhps_uflp_new(P.n, P.m, P.f, P.c, P.ord, P.cs, 7, 5, 15)
    assert L.uhps_uflp_swapon(h)
    L.uhps_uflp_load(h, o)
    op, S = np.zeros(P.n, dtype=np.uint8), np.zeros(P.n, dtype=np.int64)
    L.uhps_uflp_state(h, op, S)
    f = P.f.astype(np.int64)
    d = [int(S[i] - f[i]) if op[i] else int(f[i] - S[i]) for i in range(P.n) if not (op[i] and op.sum() == 1)]
    d += [int(L.uhps_uflp_sdelta(h, int(fi), int(fr))) for fi in np.flatnonzero(op == 0) for fr in np.flatnonzero(op == 1)]
    want = L.uhps_uflp_cost(h) + min(d)
    L.uhps_uflp_slice(h, 1)
    cost = L.uhps_uflp_cost(h)
    L.uhps_uflp_free(h)
    return cost, want


rng = np.random.default_rng(83)
for t in range(60):
    n_, m_ = int(rng.integers(20, 70)), int(rng.integers(20, 90))
    P = _Locate(rng.integers(0, 30, n_), rng.integers(0, 1000, (n_, m_)))
    for q in (0.5, 0.7, 0.9):
        o = (rng.random(n_) < q).astype(np.uint8)
        o[rng.integers(n_)] = 1
        got, want = sparse_step(P, o)
        assert got == want, (t, q, got, want)
rng = np.random.default_rng(85)
f_, c_ = rng.integers(0, 40, 50), rng.integers(0, 1000, (50, 70))
cost, x = uhps.locate(f_, c_, num_steps=2_000_000, seed=3)
idx = np.flatnonzero(x)
assert cost == int(f_[idx].sum() + c_[idx].min(axis=0).sum())
print("sparse swap scan: one step to the best move by every flip and swap on 60 instances x 3 open shares; the default run recounted")

# validation
bad =(("no facilities", ([], np.zeros((0, 3), dtype=int)), {}),
       ("no cities", ([1, 2], np.zeros((2, 0), dtype=int)), {}),
       ("costs of the wrong shape", ([1, 2], [[1, 2, 3]]), {}),
       ("fractional costs", ([1.5], [[1]]), {}),
       ("a negative opening cost", ([-1], [[1]]), {}),
       ("a negative serving cost", ([1], [[-1]]), {}),
       ("a cost of 2^31", ([1], [[2**31]]), {}),
       ("num_steps 0", ([1], [[1]]), dict(num_steps=0)),
       ("seed -1", ([1], [[1]]), dict(seed=-1)),
       ("seed 2^32", ([1], [[1]]), dict(seed=2**32)),
       ("cpu_limit -1", ([1], [[1]]), dict(cpu_limit=-1)),
       ("cpu_limit inf", ([1], [[1]]), dict(cpu_limit=float("inf"))))
for label, args, kw in bad:
    try:
        uhps.locate(*args, **{"num_steps": 1000, **kw})
    except ValueError as e:
        print(f"ValueError on {label}: {e}")
    else:
        raise AssertionError(f"no ValueError on {label}")
# the fold move: the fold against a recount, then runs
rng = np.random.default_rng(84)
ng, nt = ctypes.c_int(), ctypes.c_int()
for t in range(200):   # the fold: a takes b's lower groups; exact, so never above a, nor above b
    n, m = int(rng.integers(2, 40)), int(rng.integers(1, 60))
    f, c = rng.integers(0, 3000, n), rng.integers(0, 1000, (n, m))
    P = _Locate(f, c); h = L.uhps_uflp_new(n, m, P.f, P.c, P.ord, P.cs, t, anneal.UFLP_TMIN, anneal.UFLP_TMAX)
    assert L.uhps_uflp_swapon(h)
    a, g = (rng.random((2, n)) < rng.uniform(0.1, 0.9)).astype(np.uint8); a[rng.integers(n)] = g[rng.integers(n)] = 1
    L.uhps_uflp_load(h, a); x = np.zeros(n, dtype=np.uint8)
    d = L.uhps_uflp_fold(h, g.ctypes.data, ctypes.byref(ng), ctypes.byref(nt))
    v = L.uhps_uflp_best(h, x.ctypes.data)
    assert v == L.uhps_uflp_cost(h) == P.cost(x) == P.cost(a) + d and d <= 0 and v <= P.cost(g), t
    assert ((x == a) | (x == g)).all() and 0 <= nt.value <= ng.value <= int((a != g).sum()), t
    L.uhps_uflp_free(h)
print("the fold: 200 pairs, costs recounted, never above either state")

f, c = rng.integers(0, 3000, 60), rng.integers(0, 1000, (60, 80))
b = {}; a1 =uhps.locate(f, c, num_steps=30_000_000, seed=5, books=b); a2 = uhps.locate(f, c, num_steps=30_000_000, seed=5)
assert a1[0] == a2[0] and (a1[1] == a2[1]).all() and len(b["lanes"]) >= 3, len(b["lanes"])
assert b["folds"] > 0 and 0 <= b["hybrids"] <= b["folds"], (b["folds"], b["hybrids"])
q = {}; pm = uhps.pmedian(c, 7, num_steps=30_000_000, seed=5, books=q)
assert pm[1].sum() == 7 and len(q["lanes"]) >= 3 and "folds" not in q
print(f"runs: locate {a1[0]} with {len(b['lanes'])} lanes, twice equal; pmedian p = 7 {pm[0]}")

# the kick lane's weighted walk: from a loaded set one fewer open, then swaps only; its unweighted cost recounted after each step
for t in range(100):
    n, m = int(rng.integers(2, 30)), int(rng.integers(1, 50))
    f, c = rng.integers(0, 3000, n), rng.integers(0, 1000, (n, m))
    P = _Locate(f, c); h = L.uhps_uflp_new(n, m, P.f, P.c, P.ord, P.cs, t, anneal.UFLP_TMIN, anneal.UFLP_TMAX)
    assert L.uhps_uflp_swapon(h)
    a = (rng.random(n) < rng.uniform(0.1, 0.9)).astype(np.uint8); a[rng.integers(n)] = 1; k = int(a.sum())
    v = low = L.uhps_uflp_wstart(h, a.ctypes.data, -1, int(rng.integers(-1, n)))   # target -1: the slices never end early
    x, S = np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.int64)
    for step in range(30 if k > 1 else 0):
        L.uhps_uflp_state(h, x, S)
        assert L.uhps_uflp_cost(h) == P.cost(x) and v == low and int(x.sum()) == k - 1, (t, step)
        v = L.uhps_uflp_slice(h, 1); L.uhps_uflp_state(h, x, S); low = min(low, P.cost(x))
    assert k > 1 or v == -1, t
    L.uhps_uflp_free(h)
print("the weighted walk: 100 sets, one fewer open, 30 swap steps each, the unweighted cost and its least recounted")
print("ok: every test passed")
