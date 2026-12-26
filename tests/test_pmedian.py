"""pmedian()'s tests: the kernel's cost, gains and swap terms against a recount after random swaps and walk slices; the
optimum on small instances by enumeration; the orientation (row i is facility i); num_steps, cpu_limit and target;
determinism in one process and across two threads; the smallest problems; validation. No data.
Usage: PYTHONPATH=. python tests/test_pmedian.py"""
import ctypes
import itertools
import os
import resource
import sys
import threading
import time

import numpy as np

import uhps
from uhps import anneal
from uhps._anneal.bindings import _lib
from uhps._anneal.location import _Locate

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))
L = _lib
BIG = 1 << 40   # uflp.c's d2 with one facility open


def scratch(c, op):
    """cost, gains/losses S and swap terms X from their definitions, ties broken by a stable sort as in the kernel.
    S[i]: closed i, sum over users of max(0, d1 - c_ij); open i, sum over its users of d2 - d1.
    X[i, a]: sum over users j nearest to a with c_ij < d2 of d2 - max(c_ij, d1)."""
    n, m = c.shape
    o = np.argsort(c, axis=0, kind="stable")
    S = np.zeros(n, dtype=np.int64); X = np.zeros((n, n), dtype=np.int64); cost = 0
    for j in range(m):
        on = [i for i in o[:, j] if op[i]]
        a = on[0]; d1 = int(c[a, j]); d2 = int(c[on[1], j]) if len(on) > 1 else BIG
        cost += d1; S[a] += d2 - d1
        S += np.where(op == 0, np.maximum(0, d1 - c[:, j]), 0)
        X[:, a] += np.where(c[:, j] < d2, d2 - np.maximum(c[:, j], d1), 0)
    return cost, S, X


def checked(c, p, cost, x):
    assert x.dtype == np.int64 and set(np.unique(x)) <= {0, 1} and x.sum() == p, "p open"
    assert cost == int(c[np.flatnonzero(x)].min(axis=0).sum()), "the open set's cost"
    return cost


def optimum(c, p):
    return min(int(c[list(s)].min(axis=0).sum()) for s in itertools.combinations(range(c.shape[0]), p))


def test_swap_storage():
    # With one user the swap row follows its sole serving facility through thousands of tied swaps.
    n = 3072
    c = np.zeros((n, 1), np.int32)
    uhps.pmedian(c, 1, num_steps=1)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    cost, x = uhps.pmedian(c, 1, num_steps=7 * n * n)
    growth = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) * (1 if sys.platform == "darwin" else 1024)
    assert checked(c, 1, cost, x) == 0
    assert growth < 32 << 20, f"one user raised peak resident storage by {growth} bytes"
    print(f"{n} facilities, one user, peak resident growth {growth} bytes")


test_swap_storage()

# the kernel's exactness: random swaps, then walk slices; asymmetric, n != m, many tied costs
rng = np.random.default_rng(5)
for n, m, p, swaps in ((23, 31, 6, 1500), (40, 17, 13, 1500)):
    c = rng.integers(0, 9, (n, m))
    P = _Locate(np.zeros(n, dtype=np.int64), c)
    h = L.uhps_pmed_new(n, m, P.f, P.c, P.ord, P.cs, 3, p, anneal.PMED_TMIN, anneal.PMED_TMAX)
    op, S, X, dl = np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.int64), np.zeros(n * n, dtype=np.int64), ctypes.c_long(0)

    def same():
        L.uhps_pmed_state(h, op, S, X)
        cb, Sb, Xb = scratch(c, op)
        return op.sum() == p and L.uhps_uflp_cost(h) == cb and (S == Sb).all() and (X.reshape(n, n) == Xb).all()

    assert same(), "the first state"
    refused = 0
    for t in range(swaps):
        if t % 5:   # closed in, open out; one try in five, any two facilities
            fi, fr = int(rng.choice(np.flatnonzero(op == 0))), int(rng.choice(np.flatnonzero(op == 1)))
        else:
            fi, fr = int(rng.integers(n)), int(rng.integers(n))
        c0, was = L.uhps_uflp_cost(h), op.copy()
        if not L.uhps_pmed_swap(h, fi, fr, ctypes.byref(dl)):
            refused += 1
            assert was[fi] or not was[fr], f"swap {t}: refused, yet {fi} is closed and {fr} open"
            continue
        assert not was[fi] and was[fr], f"swap {t}: made, yet {fi} was open or {fr} closed"
        assert L.uhps_uflp_cost(h) - c0 == dl.value, f"swap {t}: the predicted change differs from the cost's"
        assert same(), f"swap {t}: the kernel's cost, gains or extra differ from scratch"
    for s in range(20):
        b = L.uhps_pmed_slice(h, 20 * n * n)
        bo = np.zeros(n, dtype=np.uint8)
        assert same() and b == L.uhps_uflp_best(h, bo.ctypes.data) and bo.sum() == p and b == int(c[np.flatnonzero(bo)].min(axis=0).sum()), f"slice {s}"
    b4 = np.zeros(4, dtype=np.int64); L.uhps_uflp_books(h, b4); L.uhps_uflp_free(h)
    print(f"exactness, {n} x {m}, p {p}: {swaps - refused} random swaps ({refused} refused: in not closed or out not open), the "
          f"predicted change equal to the cost's and the cost, all {n} gains or losses and all {n * n} extra entries equal to scratch "
          f"after each; then 20 slices of the walk ({b4[0]} steps), the same after each and the best equal to its set's recount")

# the optimum on small instances, by enumeration, p = 1 and p = n - 1 included
for t, p in enumerate((1, 2, 4, 6, 9, 11)):
    n, m = 12, 20
    c = rng.integers(0, 1000, (n, m))
    opt = optimum(c, p)
    cost, x = uhps.pmedian(c, p, num_steps=2_000_000, seed=t)
    assert checked(c, p, cost, x) == opt, f"instance {t}, p {p}: {cost} against the optimum {opt}"
print("the optimum by enumeration, 6 instances of 12 x 20 at p = 1, 2, 4, 6, 9, 11: reached by every run at 2,000,000 counted work")

# the orientation: row i is facility i; a matrix and its transpose are different problems, each run reaches its own optimum
c = rng.integers(0, 1000, (9, 25))
cost, x = uhps.pmedian(c, 3, num_steps=2_000_000, seed=1)
assert len(x) == 9 and checked(c, 3, cost, x) == optimum(c, 3)
costT, xT = uhps.pmedian(c.T.copy(), 3, num_steps=2_000_000, seed=1)
assert len(xT) == 25 and checked(c.T, 3, costT, xT) == optimum(c.T, 3)
print(f"orientation, 9 facilities x 25 users at p 3: the optimum {cost}, 9 places in the open set; its transpose (25 x 9): its own optimum {costT}, 25 places")
for t in range(20):
    c = rng.integers(0, 1000, (14, 14))
    o, oT = optimum(c, 4), optimum(c.T, 4)
    if o != oT:
        break
assert o != oT
cost, x = uhps.pmedian(c, 4, num_steps=2_000_000, seed=1)
costT, xT = uhps.pmedian(c.T.copy(), 4, num_steps=2_000_000, seed=1)
assert checked(c, 4, cost, x) == o and checked(c.T, 4, costT, xT) == oT
print(f"orientation, 14 x 14 asymmetric at p 4: the optimum {o} with rows as facilities, {oT} with columns; each run reached its own")

# num_steps alone ends at the budget, short of it by less than one step's work, past it only by the first state's
n, m, p = 150, 400, 12
c = np.random.default_rng(21).integers(0, 10_000, (n, m))
step = n + 2 * (n - p) * p + 8 * n * m   # a step's bound: the lists, every pair twice, two flips' users and lists
for budget in (1, 50_000, 30_000_000):
    b = books = {}
    cost, x = uhps.pmedian(c, p, num_steps=budget, seed=2, books=b)
    checked(c, p, cost, x)
    assert budget - step < b["spent"] <= max(budget, b["log"][0][0]), (budget, b["spent"])
    print(f"num_steps {budget:,} alone: spent {b['spent']:,} (short of the budget by {budget - b['spent']:,} (< 0: the first state), under one step's bound "
          f"{step:,}), cost {cost}")
# target: the run without one, ended at the slice where the best reaches it; None or an unreached target changes nothing
full = cost, x, books["spent"], books["log"]
first = int(full[3][0][1])
assert len(full[3]) >= 2 and full[3][-1][0] < 30_000_000, full[3]
for label, t in (("None", None), ("-1, never reached", -1), ("the first fall's cost", first), ("one below the first fall's cost", first - 1)):
    b = {}
    cost, x = uhps.pmedian(c, p, num_steps=30_000_000, seed=2, target=t, books=b)
    checked(c, p, cost, x)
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
cost, x = uhps.pmedian(c, p, num_steps=10**15, seed=2, cpu_limit=0.3)
dt = time.process_time() - t0
checked(c, p, cost, x)
assert 0.3 <= dt < 2.0, dt
print(f"cpu_limit 0.3 s with num_steps 10^15: returned after {dt:.3f} s of process CPU, cost {cost}")

# determinism: the same seed twice; two threads, each equal to its sequential run
a, b = uhps.pmedian(c, p, num_steps=3_000_000, seed=9), uhps.pmedian(c, p, num_steps=3_000_000, seed=9)
assert a[0] == b[0] and (a[1] == b[1]).all(), "the same seed twice"
seq = {s: uhps.pmedian(c, p, num_steps=10_000_000, seed=s) for s in (4, 5)}
par = {}
th = [threading.Thread(target=lambda s=s: par.__setitem__(s, uhps.pmedian(c, p, num_steps=10_000_000, seed=s))) for s in (4, 5)]
[t.start() for t in th]; [t.join() for t in th]
assert all(par[s][0] == seq[s][0] and (par[s][1] == seq[s][1]).all() for s in (4, 5)), "two threads"
print("determinism: the same seed twice equal; two threads equal to their sequential runs (costs", [seq[s][0] for s in (4, 5)], ")")

# the smallest problems
for label, c_, p_, want in (("two facilities, one user", [[3], [5]], 1, 3),
                            ("two facilities, two users", [[3, 9], [5, 1]], 1, 6),
                            ("all zero", [[0, 0, 0], [0, 0, 0], [0, 0, 0]], 2, 0)):
    cost, x = uhps.pmedian(np.array(c_), p_, num_steps=1000, seed=1)
    assert checked(np.array(c_), p_, cost, x) == want, (label, cost)
    print(f"{label}: cost {cost}")

# validation
ok = np.ones((3, 4), dtype=np.int64)
bad = (("one facility", (np.ones((1, 4), dtype=int), 1), {}),
       ("no users", (np.zeros((3, 0), dtype=int), 1), {}),
       ("costs of one dimension", (np.ones(3, dtype=int), 1), {}),
       ("fractional costs", (ok + 0.5, 1), {}),
       ("a negative cost", (-ok, 1), {}),
       ("a cost of 2^31", (ok * 2**31, 1), {}),
       ("p 0", (ok, 0), {}),
       ("p n", (ok, 3), {}),
       ("p 1.5", (ok, 1.5), {}),
       ("p True", (ok, True), {}),
       ("num_steps 0", (ok, 1), dict(num_steps=0)),
       ("seed -1", (ok, 1), dict(seed=-1)),
       ("seed 2^32", (ok, 1), dict(seed=2**32)),
       ("cpu_limit -1", (ok, 1), dict(cpu_limit=-1)))
for label, args, kw in bad:
    try:
        uhps.pmedian(*args, **{"num_steps": 1000, **kw})
    except ValueError as e:
        print(f"ValueError on {label}: {e}")
    else:
        raise AssertionError(f"no ValueError on {label}")
print("ok: every test passed")
