"""locate()'s tests: the kernel's cost, gains and swap changes against a recount after random flips, loads and walk steps;
the optimum on small instances by enumeration and on a UflLib instance; num_steps, cpu_limit and target; determinism in
one process and across two threads; the swap off; the kick (UFLP_KICK); the sparse swap scan; the fold (UFLP_FOLD); the
smallest problems; validation.
Usage: PFA_LOCATE_DATA=<folder holding UflLib's gs250a-1 and gs250a-1.opt> PYTHONPATH=. python tests/test_locate.py"""
import itertools
import os
import threading
import time

import numpy as np

import pfa
from pfa import anneal

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))
D = os.environ.get("PFA_LOCATE_DATA")
if not D:
    raise SystemExit("PFA_LOCATE_DATA is not set: it names the folder holding UflLib's gs250a-1 and gs250a-1.opt")
L = anneal._lib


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


# the kernel's exactness: random flips; asymmetric, n != m, many tied costs
rng = np.random.default_rng(5)
for n, m, flips in ((23, 31, 3000), (40, 17, 2000)):
    f, c = rng.integers(0, 6, n), rng.integers(0, 9, (n, m))
    P = anneal._Locate(f, c)
    h = L.pfa_uflp_new(n, m, P.f, P.c, P.ord, 3, anneal.UFLP_TMIN, anneal.UFLP_TMAX)
    op, S = np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.int64)
    refused = 0
    for t in range(flips):
        refused += L.pfa_uflp_flip(h, int(rng.integers(n))) == 0
        L.pfa_uflp_state(h, op, S)
        cb, Sb = scratch(f, c, op)
        assert L.pfa_uflp_cost(h) == cb and (S == Sb).all(), f"flip {t}: the kernel's cost or gains differ from scratch"
    L.pfa_uflp_free(h)
    print(f"exactness, {n} x {m}: {flips} random flips, the cost and all {n} gains or losses equal to scratch after each ({refused} refused: the last open one)")

# the swap (UFLP_SWAP): every closed x open swap's change of cost against scratch on random open sets, then the walk
# with swaps step by step
for n, m, sets, steps in ((23, 31, 6, 2000), (40, 17, 6, 2000)):
    f, c = rng.integers(0, 6, n), rng.integers(0, 9, (n, m))
    P = anneal._Locate(f, c)
    h = L.pfa_uflp_new(n, m, P.f, P.c, P.ord, 4, anneal.UFLP_TMIN, anneal.UFLP_TMAX)
    L.pfa_uflp_swapon(h)
    pairs = swaps = 0
    for t in range(sets):
        o = (rng.random(n) < 0.5).astype(np.uint8); o[rng.integers(n)] = 1
        L.pfa_uflp_load(h, o); k0 = scratch(f, c, o)[0]
        assert L.pfa_uflp_cost(h) == k0, f"set {t}: the loaded cost differs from scratch"
        for fi in np.flatnonzero(o == 0):
            for fr in np.flatnonzero(o == 1):
                y = o.copy(); y[fi] = 1; y[fr] = 0; pairs += 1
                assert L.pfa_uflp_sdelta(h, int(fi), int(fr)) == scratch(f, c, y)[0] - k0, f"set {t}: swap {fi} in, {fr} out"
    op, S = np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.int64)
    upkeep = 0
    for t in range(steps):
        L.pfa_uflp_state(h, op, S); before = op.copy()
        L.pfa_uflp_slice(h, 1)
        L.pfa_uflp_state(h, op, S)
        swaps += int(before.sum() == op.sum() and (before != op).sum() == 2)
        cb, Sb = scratch(f, c, op)
        assert L.pfa_uflp_cost(h) == cb and (S == Sb).all(), f"step {t}: the walk's cost or gains differ from scratch"
        if t % 100 == 99 or t == steps - 1:   # every pair again, under the walk's own moves
            for fi in np.flatnonzero(op == 0):
                for fr in np.flatnonzero(op == 1):
                    y = op.copy(); y[fi] = 1; y[fr] = 0; upkeep += 1
                    assert L.pfa_uflp_sdelta(h, int(fi), int(fr)) == scratch(f, c, y)[0] - cb, f"step {t}: swap {fi} in, {fr} out"
    L.pfa_uflp_free(h)
    assert swaps > 0, "the walk took no swap"
    print(f"the swap, {n} x {m}: {pairs} swaps' changes of cost equal to scratch after loads, {upkeep} more every 100th walk step; "
          f"{steps} walk steps ({swaps} of them swaps), the cost and all {n} gains or losses equal to scratch after each")

# the optimum on small instances, by enumeration
for t in range(6):
    n, m = 12, 20
    f, c = rng.integers(0, 3000, n), rng.integers(0, 1000, (n, m))
    opt = min(int(f[list(s)].sum() + c[list(s)].min(axis=0).sum()) for k in range(1, n + 1) for s in itertools.combinations(range(n), k))
    cost, x = pfa.locate(f, c, num_steps=2_000_000, seed=t)
    assert checked(f, c, cost, x) == opt, f"instance {t}: {cost} against the optimum {opt}"
print("the optimum by enumeration (4,095 open sets), 6 instances of 12 x 20: reached by every run at 2,000,000 counted work")

# a UflLib instance's proven optimum (the .opt file ends with the cost)
T = open(os.path.join(D, "gs250a-1")).read().split("\n")
n, m = (int(v) for v in T[1].split()[:2])
M = np.array([T[2 + i].split() for i in range(n)], dtype=np.int64)
f, c = M[:, 1].copy(), M[:, 2:].copy()
opt = int(open(os.path.join(D, "gs250a-1.opt")).read().split()[-1])
books = {}
cost, x = pfa.locate(f, c, num_steps=200_000_000, seed=1, books=books)
assert checked(f, c, cost, x) == opt, f"gs250a-1: {cost} against the optimum {opt}"
print(f"gs250a-1 (UflLib, proven optimum {opt}): reached at 200,000,000 counted work, seed 1; {len(books['walks'])} lanes, "
      f"{len(books['log'])} falls")

# num_steps alone ends at the budget, short of it by less than one step's work, past it only by the first state's (a
# step: a flip, n scanned, m cities with up to three list walks of n each; with the swap: n x n pairs, the lists and
# two flips)
step = 2 * n + n * n + 2 * m + 6 * n * m if anneal.UFLP_SWAP else n + 4 * n * m
# seed 3: a run that falls at least twice by 30,000,000
for budget in (1, 50_000, 30_000_000):
    b = books = {}
    cost, x = pfa.locate(f, c, num_steps=budget, seed=3, books=b)
    checked(f, c, cost, x)
    assert budget - step < b["spent"] <= max(budget, b["log"][0][0]), (budget, b["spent"])
    print(f"num_steps {budget:,} alone: spent {b['spent']:,} (short of the budget by {budget - b['spent']:,} (< 0: the first state), under one step's bound "
          f"{step:,}), cost {cost}")
# target: the run without one, ended at the slice where the best reaches it; None or an unreached target changes nothing
full = cost, x, books["spent"], books["log"]
first = int(full[3][0][1])
assert len(full[3]) >= 2 and full[3][-1][0] < 30_000_000, full[3]
for label, t in (("None", None), ("-1, never reached", -1), ("the first fall's cost", first), ("one below the first fall's cost", first - 1)):
    b = {}
    cost, x = pfa.locate(f, c, num_steps=30_000_000, seed=3, target=t, books=b)
    checked(f, c, cost, x)
    k = None if t is None or t < full[0] else min(i for i, (_, e) in enumerate(full[3]) if e <= t)
    if k is None:
        assert (cost, x.tobytes(), b["spent"], b["log"]) == (full[0], full[1].tobytes(), full[2], full[3]), label
        print(f"target {label}: the run without a target, bit for bit (cost {cost}, spent {b['spent']:,})")
    else:
        assert b["log"] == full[3][:k + 1] and b["spent"] == full[3][k][0] and cost == int(full[3][k][1]) <= t, label
        print(f"target {label} ({t}): the run without a target to its fall {k + 1} of {len(full[3])}, ended there at "
              f"{b['spent']:,} of 30,000,000, cost {cost}")
# cpu_limit ends a run whose num_steps would not
t0 = time.process_time()
cost, x = pfa.locate(f, c, num_steps=10**15, seed=2, cpu_limit=0.3)
dt = time.process_time() - t0
checked(f, c, cost, x)
assert 0.3 <= dt < 2.0, dt
print(f"cpu_limit 0.3 s with num_steps 10^15: returned after {dt:.3f} s of process CPU, cost {cost}")

# determinism: the same seed twice; two threads, each equal to its sequential run
a, b = pfa.locate(f, c, num_steps=5_000_000, seed=9), pfa.locate(f, c, num_steps=5_000_000, seed=9)
assert a[0] == b[0] and (a[1] == b[1]).all(), "the same seed twice"
seq = {s: pfa.locate(f, c, num_steps=20_000_000, seed=s) for s in (4, 5)}
par = {}
th = [threading.Thread(target=lambda s=s: par.__setitem__(s, pfa.locate(f, c, num_steps=20_000_000, seed=s))) for s in (4, 5)]
[t.start() for t in th]; [t.join() for t in th]
assert all(par[s][0] == seq[s][0] and (par[s][1] == seq[s][1]).all() for s in (4, 5)), "two threads"
print("determinism: the same seed twice equal; two threads equal to their sequential runs (costs", [seq[s][0] for s in (4, 5)], ")")

# the swap off: each step evaluates the n flips only, within the flip step's bound
anneal.UFLP_SWAP = 0
for budget in (1, 50_000, 3_000_000):
    b = {}
    cost, x = pfa.locate(f, c, num_steps=budget, seed=2, books=b)
    checked(f, c, cost, x)
    assert budget - n - 4 * n * m < b["spent"] <= max(budget, b["log"][0][0]), (budget, b["spent"])
    # n evaluations a step (and a last step's scan whose move the budget's end refused)
    assert all(n * w["steps"] <= w["evals"] <= n * (w["steps"] + 1) and w["evals"] % n == 0 for w in b["walks"]), "a swap was scanned with the swap off"
    print(f"the swap off, num_steps {budget:,}: spent {b['spent']:,} (under the flip step's bound {n + 4 * n * m:,}), "
          f"{sum(w['steps'] for w in b['walks']):,} steps of n evaluations each, cost {cost}")
anneal.UFLP_SWAP = 1

# the kick (UFLP_KICK): the kick and its descent against scratch; then a run with the kick equals the run without it
# until lane 1 opens; the kick's length 0; pmedian has no kick
assert anneal.UFLP_KICK == 1 and anneal.UFLP_SWAP == 1
r = np.random.default_rng(3); fk, ck = r.integers(50, 400, 90), r.integers(0, 1000, (90, 110))
P = anneal._Locate(fk, ck)
for s in range(5):
    h = L.pfa_uflp_new(P.n, P.m, P.f, P.c, P.ord, s, anneal.UFLP_TMIN, anneal.UFLP_TMAX); L.pfa_uflp_swapon(h)
    o0 = np.zeros(P.n, np.uint8); S = np.zeros(P.n, np.int64); L.pfa_uflp_state(h, o0, S)
    for kmin, kmax in ((7, 13), (0, 0), (1, 3)):
        L.pfa_uflp_load(h, o0); w0 = L.pfa_uflp_work(h)
        k = L.pfa_uflp_kick(h, kmin, kmax)
        o = np.zeros(P.n, np.uint8); L.pfa_uflp_state(h, o, S)
        y = np.zeros(P.n, np.uint8)
        assert kmin <= k <= kmax and L.pfa_uflp_cost(h) == P.cost(o) == L.pfa_uflp_best(h, y.ctypes.data) and (y == o).all()
        assert (o != o0).sum() <= 2 * k and (k > 0 or (o == o0).all())
        d = L.pfa_uflp_descend(h, anneal.UFLP_STALL, anneal.UFLP_CAP)
        assert d == L.pfa_uflp_best(h, y.ctypes.data) <= P.cost(o), "the descent ends at or below the kicked state"
        assert P.cost(y) == d and L.pfa_uflp_work(h) > w0, "a kick and its descent spend counted work"
    L.pfa_uflp_free(h)
print("the kick: 15 kicks (7-13, 0, 1-3 moves) and their descents equal to scratch, each spending counted work")
f2, c2 = r.integers(50, 400, 150), r.integers(0, 1000, (150, 200)); W = 40_000_000   # long enough that lane 1 opens
b1, b2, b0 = {}, {}, {}
k1, k2 = pfa.locate(f2, c2, num_steps=W, seed=11, books=b1), pfa.locate(f2, c2, num_steps=W, seed=11, books=b2)
assert k1[0] == k2[0] and (k1[1] == k2[1]).all() and b1["log"] == b2["log"] and (b1["kicks"], b1["kept"]) == (b2["kicks"], b2["kept"])
checked(f2, c2, *k1)
anneal.UFLP_KICK = 0
k0 = pfa.locate(f2, c2, num_steps=W, seed=11, books=b0)
anneal.UFLP_KICK = 1
assert len(b1["lanes"]) >= 2 and b1["kicks"] > 0 and 0 <= b1["kept"] <= b1["kicks"] and "kicks" not in b0
op = b1["lanes"][1]["opened"]
assert [q for q in b1["log"] if q[0] <= op] == [q for q in b0["log"] if q[0] <= op] and b0["lanes"][1]["opened"] == op
print(f"the kick in a run: lane 1 opened at {op:,.0f} as the run without the kick opens its second walk, the two runs equal "
      f"to there; {b1['kicks']} kicks, {b1['kept']} kept; determinism; the kick off has no kick books")
anneal.UFLP_KMIN = anneal.UFLP_KMAX = 0
b = {}; checked(f2, c2, *pfa.locate(f2, c2, num_steps=W, seed=11, books=b)); assert b["kicks"] > 0
anneal.UFLP_KMIN, anneal.UFLP_KMAX = 10, 20
b = {}; pfa.pmedian(c2, 5, num_steps=2_000_000, seed=3, books=b); assert "kicks" not in b
print("the kick's length 0 runs; pmedian has no kick")

# the smallest problems, at 1000 counted work and at a budget long enough that lane 1 (the kick) opens
for label, f_, c_, want in (("one facility, one city", [5], [[7]], 12),
                            ("one facility, three cities", [5], [[1, 2, 3]], 11),
                            ("two facilities, one city", [9, 1], [[0], [5]], 6),
                            ("three facilities, one city", [9, 1, 4], [[0], [5], [2]], 6),
                            ("all zero", [0, 0], [[0, 0, 0], [0, 0, 0]], 0)):
    for budget in (1000, 2_000_000):
        b = {}
        cost, x = pfa.locate(np.array(f_), np.array(c_), num_steps=budget, seed=1, books=b)
        assert checked(np.array(f_), np.array(c_), cost, x) == want, (label, budget, cost)
        k, l = np.shape(c_)   # within one step's bound of the budget (above), never past it
        assert budget - (2 * k + k * k + 2 * l + 6 * k * l) < b["spent"] <= max(budget, b["log"][0][0]), (label, budget, b["spent"])
        print(f"{label}, num_steps {budget:,}: cost {cost}, {len(b['lanes'])} lanes, {b['kicks']} kicks")

# the sparse swap scan (UFLP_SPARSE): from the same loaded open set, one step reaches the same cost as the scan of every
# pair (many open, so the gate admits it); a default run's cost recounted
def sparse_step(P, o, sparse):
    h = L.pfa_uflp_new(P.n, P.m, P.f, P.c, P.ord, 7, 5, 15)
    L.pfa_uflp_swapon(h)
    L.pfa_uflp_sparse(h, sparse)
    L.pfa_uflp_load(h, o)
    L.pfa_uflp_slice(h, 1)
    cost = L.pfa_uflp_cost(h)
    L.pfa_uflp_free(h)
    return cost


rng = np.random.default_rng(83)
for t in range(60):
    n_, m_ = int(rng.integers(20, 70)), int(rng.integers(20, 90))
    P = anneal._Locate(rng.integers(0, 30, n_), rng.integers(0, 1000, (n_, m_)))
    for q in (0.5, 0.7, 0.9):
        o = (rng.random(n_) < q).astype(np.uint8)
        o[rng.integers(n_)] = 1
        assert sparse_step(P, o, 0) == sparse_step(P, o, 1), (t, q)
rng = np.random.default_rng(85)
f_, c_ = rng.integers(0, 40, 50), rng.integers(0, 1000, (50, 70))
assert anneal.UFLP_SPARSE == 1
cost, x = pfa.locate(f_, c_, num_steps=2_000_000, seed=3)
idx = np.flatnonzero(x)
assert cost == int(f_[idx].sum() + c_[idx].min(axis=0).sum())
print("sparse swap scan: one step equal to the full scan on 60 instances x 3 open shares; the default run recounted")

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
        pfa.locate(*args, **kw)
    except ValueError as e:
        print(f"ValueError on {label}: {e}")
    else:
        raise AssertionError(f"no ValueError on {label}")
# the fold move (UFLP_FOLD): the fold against a recount, then runs on and off
from pfa import anneal as A
L, rng = A._lib, np.random.default_rng(84)
assert A.UFLP_FOLD == 1

import ctypes
ng, nt = ctypes.c_int(), ctypes.c_int()
for t in range(200):   # the fold: a takes b's lower groups; exact, so never above a, nor above b
    n, m = int(rng.integers(2, 40)), int(rng.integers(1, 60))
    f, c = rng.integers(0, 3000, n), rng.integers(0, 1000, (n, m))
    P = A._Locate(f, c); h = L.pfa_uflp_new(n, m, P.f, P.c, P.ord, t, A.UFLP_TMIN, A.UFLP_TMAX); L.pfa_uflp_swapon(h)
    a, g = (rng.random((2, n)) < rng.uniform(0.1, 0.9)).astype(np.uint8); a[rng.integers(n)] = g[rng.integers(n)] = 1
    L.pfa_uflp_load(h, a); x = np.zeros(n, dtype=np.uint8)
    d = L.pfa_uflp_fold(h, g.ctypes.data, ctypes.byref(ng), ctypes.byref(nt))
    v = L.pfa_uflp_best(h, x.ctypes.data)
    assert v == L.pfa_uflp_cost(h) == P.cost(x) == P.cost(a) + d and d <= 0 and v <= P.cost(g), t
    assert ((x == a) | (x == g)).all() and 0 <= nt.value <= ng.value <= int((a != g).sum()), t
    L.pfa_uflp_free(h)
print("the fold: 200 pairs, costs recounted, never above either state")

f, c = rng.integers(0, 3000, 60), rng.integers(0, 1000, (60, 80))
b = {}; a1 =pfa.locate(f, c, num_steps=30_000_000, seed=5, books=b); a2 = pfa.locate(f, c, num_steps=30_000_000, seed=5)
assert a1[0] == a2[0] and (a1[1] == a2[1]).all() and len(b["lanes"]) >= 3, len(b["lanes"])
assert b["folds"] > 0 and 0 <= b["hybrids"] <= b["folds"], (b["folds"], b["hybrids"])
q = {}; pm = pfa.pmedian(c, 7, num_steps=30_000_000, seed=5, books=q)
assert pm[1].sum() == 7 and len(q["lanes"]) >= 3 and "folds" not in q
A.UFLP_FOLD = 0
b0 = {}; pfa.locate(f, c, num_steps=30_000_000, seed=5, books=b0)
assert "folds" not in b0
A.UFLP_FOLD = 1
print(f"runs: locate {a1[0]} with {len(b['lanes'])} lanes, twice equal; pmedian p = 7 {pm[0]}; off: {len(b0['lanes'])} lanes")

# the kick lane's weighted walk: from a loaded set one fewer open, then swaps only; its unweighted cost recounted after each step
for t in range(100):
    n, m = int(rng.integers(2, 30)), int(rng.integers(1, 50))
    f, c = rng.integers(0, 3000, n), rng.integers(0, 1000, (n, m))
    P = A._Locate(f, c); h = L.pfa_uflp_new(n, m, P.f, P.c, P.ord, t, A.UFLP_TMIN, A.UFLP_TMAX); L.pfa_uflp_swapon(h)
    L.pfa_uflp_sparse(h, t % 2)
    a = (rng.random(n) < rng.uniform(0.1, 0.9)).astype(np.uint8); a[rng.integers(n)] = 1; k = int(a.sum())
    v = low = L.pfa_uflp_wstart(h, a.ctypes.data, -1, int(rng.integers(-1, n)))   # target -1: the slices never end early
    x, S = np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.int64)
    for step in range(30 if k > 1 else 0):
        L.pfa_uflp_state(h, x, S)
        assert L.pfa_uflp_cost(h) == P.cost(x) and v == low and int(x.sum()) == k - 1, (t, step)
        v = L.pfa_uflp_slice(h, 1); L.pfa_uflp_state(h, x, S); low = min(low, P.cost(x))
    assert k > 1 or v == -1, t
    L.pfa_uflp_free(h)
print("the weighted walk: 100 sets, one fewer open, 30 swap steps each, the unweighted cost and its least recounted")
print("ok: every test passed")
