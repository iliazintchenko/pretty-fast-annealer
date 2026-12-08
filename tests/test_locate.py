"""locate()'s tests: the kernel's exactness (after every random flip, its cost and every facility's gain or loss against a
recomputation from scratch, on an asymmetric instance with tied costs and n != m); the swap's exactness (every closed x
open swap's change of cost against scratch after loads and every 100th step of the walk with swaps, and that walk, step
by step, against scratch; the swap off, the flip walk alone, within its one-step bound); the optimum on small instances by
enumeration; a short run at the proven optimum of a UflLib instance; the ends of a run (num_steps alone, cpu_limit
0; cpu_limit; a caller's target, None and a target never reached ending nothing); determinism in one process and across
two threads; the kick (UFLP_KICK: the kick and the descent against scratch, the run equal to the run without the kick
until lane 1 opens, lane 1's kicks, the kick's length 0, the kick off, pmedian untouched); the smallest problems, each
also with a budget long enough that lane 1 opens (one facility: no kick move exists, so the kick moves nothing);
validation. Its first line names the pfa package it imported (keep it in the log).
Usage: PFA_LOCATE_DATA=<folder> PYTHONPATH=. python tests/test_locate.py   (from the repository root; the folder holds
gs250a-1 and gs250a-1.opt from UflLib's Koerkel-Ghosh symmetric package)"""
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
    """cost and gains/losses from scratch, ties as the kernel takes them (a city's facilities in a stable sort by cost)"""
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


# the kernel's exactness: random flips on an asymmetric instance, n != m, costs from a narrow range (many ties)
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

# the swap (UFLP_SWAP, locate's default): every closed x open swap's change of cost as the kernel reads it against
# scratch on random open sets, then the walk with swaps one step at a time, its cost and every gain or loss against
# scratch after each step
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
        if t % 100 == 99 or t == steps - 1:   # the extra's upkeep under the walk's own flips and swaps: every pair again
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

# a short run at the proven optimum of a UflLib instance (its .opt file: an assignment, then the cost)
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

# the two ends: num_steps alone (cpu_limit 0, the default) ends at the budget, past it by less than one step's work (a flip:
# n facilities scanned, then the flip's m cities and at most three list walks of n each for each; with the swap on, the
# n x n pairs, the lists, and two flips)
step = 2 * n + n * n + 2 * m + 6 * n * m if anneal.UFLP_SWAP else n + 4 * n * m
# seed 3: the target's test needs a run that falls at least twice by 30,000,000 (with the sparse swap scan, seed 2's
# first slice already ends at gs250a-1's optimum)
for budget in (1, 50_000, 30_000_000):
    b = books = {}
    cost, x = pfa.locate(f, c, num_steps=budget, seed=3, books=b)
    checked(f, c, cost, x)
    assert budget <= b["spent"] < budget + step, (budget, b["spent"])
    print(f"num_steps {budget:,} alone: spent {b['spent']:,} (past the budget by {b['spent'] - budget:,}, under one step's bound "
          f"{step:,}), cost {cost}")
# a caller's target: the run is the run without one until the end of the slice in which the best reaches the target,
# and ends there; None, and a target never reached, end nothing (the run without a target, bit for bit)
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
# ... and cpu_limit ends a run whose num_steps would not
t0 = time.process_time()
cost, x = pfa.locate(f, c, num_steps=10**15, seed=2, cpu_limit=0.3)
dt = time.process_time() - t0
checked(f, c, cost, x)
assert 0.3 <= dt < 2.0, dt
print(f"cpu_limit 0.3 s with num_steps 10^15: returned after {dt:.3f} s of process CPU, cost {cost}")

# determinism: the same seed and budget twice; two threads, each equal to its sequential run
a, b = pfa.locate(f, c, num_steps=5_000_000, seed=9), pfa.locate(f, c, num_steps=5_000_000, seed=9)
assert a[0] == b[0] and (a[1] == b[1]).all(), "the same seed twice"
seq = {s: pfa.locate(f, c, num_steps=20_000_000, seed=s) for s in (4, 5)}
par = {}
th = [threading.Thread(target=lambda s=s: par.__setitem__(s, pfa.locate(f, c, num_steps=20_000_000, seed=s))) for s in (4, 5)]
[t.start() for t in th]; [t.join() for t in th]
assert all(par[s][0] == seq[s][0] and (par[s][1] == seq[s][1]).all() for s in (4, 5)), "two threads"
print("determinism: the same seed twice equal; two threads equal to their sequential runs (costs", [seq[s][0] for s in (4, 5)], ")")

# the swap off (UFLP_SWAP = 0): the flip walk alone, every step evaluating the n flips only (no pair), within its one-step bound
anneal.UFLP_SWAP = 0
for budget in (1, 50_000, 3_000_000):
    b = {}
    cost, x = pfa.locate(f, c, num_steps=budget, seed=2, books=b)
    checked(f, c, cost, x)
    assert budget <= b["spent"] < budget + n + 4 * n * m, (budget, b["spent"])
    assert all(w["evals"] == n * w["steps"] for w in b["walks"]), "a swap was scanned with the swap off"
    print(f"the swap off, num_steps {budget:,}: spent {b['spent']:,} (under the flip step's bound {n + 4 * n * m:,}), "
          f"{sum(w['steps'] for w in b['walks']):,} steps of n evaluations each, cost {cost}")
anneal.UFLP_SWAP = 1

# the kick (UFLP_KICK, locate's default with the swap): the kick and the descent on the kernel against scratch, then runs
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
f2, c2 = r.integers(50, 400, 150), r.integers(0, 1000, (150, 200)); W = 40_000_000   # slices of about 1.2e6: lane 1 opens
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
anneal.UFLP_KMIN, anneal.UFLP_KMAX = 7, 13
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
        assert budget <= b["spent"], (label, budget)
        print(f"{label}, num_steps {budget:,}: cost {cost}, {len(b['lanes'])} lanes, {b['kicks']} kicks")

# validation
bad = (("no facilities", ([], np.zeros((0, 3), dtype=int)), {}),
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
print("ok: every test passed")
