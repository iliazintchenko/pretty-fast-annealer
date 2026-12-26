"""binary_program(): the bound against brute force on tiny GAPs, the scope test, input refusals, determinism, target,
non-assignment models and the MPS reader; then one section per check:
- independent: zero-profit variables drop out before weighted independent set reduction.
- pairs: unequal coefficients still encode edges if either endpoint suffices.
- row_feasibility: a small positive row violation cannot supply an incumbent or a cutoff.
- signs: sign-equivalent rows give the assignment walk the same start.
- sparse_assignment: missing pairs can never be selected in a shift, exchange or restart.
- sparse_path: vertex cover can reduce a long path without building its complement.
No data. Usage: PYTHONPATH=. python tests/test_binary_program.py"""
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np

import uhps
from uhps import anneal
from uhps._anneal.bindings import _lib
from uhps._anneal.programs import _Binary, _LpTree, _binary_params

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models   # noqa: E402
from budgets import check_thread_determinism   # noqa: E402


def feasible(c, rows, x):
    for cols, a, s, b in rows:
        v = float(np.dot(np.asarray(a, dtype=float), x[np.asarray(cols)]))
        assert (s == "<=" and v <= b + 1e-6) or (s == ">=" and v >= b - 1e-6) or (s == "=" and abs(v - b) <= 1e-6), (cols, s, b, v)
    return float(np.dot(c, x))


def brute(c, rows, n, m):   # the GAP optimum over all m^n assignments
    a = np.array([r[1] for r in rows[n:]]); b = np.array([r[3] for r in rows[n:]]); C = c.reshape(n, m)
    best = np.inf
    for asg in itertools.product(range(m), repeat=n):
        load = np.zeros(m)
        for j, i in enumerate(asg):
            load[i] += a[i][j]
        if (load <= b).all():
            best = min(best, sum(C[j, i] for j, i in enumerate(asg)))
    return best


# the bound against brute force, and target=None's stop at it
rng = np.random.default_rng(5)
proved = 0
for t in range(12):
    n, m = int(rng.integers(5, 9)), int(rng.integers(2, 4))
    c, rows = models.gap(rng, n, m, "DE"[t % 2])
    opt = brute(c, rows, n, m)
    if opt == np.inf:
        continue
    assert _Binary(c, rows).scope
    cost, x, bound, info = _Binary(c, rows).run(2_000_000, 1, None)
    assert bound is not None and bound <= opt and cost >= opt and feasible(c, rows, x) == cost, (t, bound, opt, cost)
    if cost == bound:
        assert info["over"], (t, info)   # proven optimal: the run ended at the bound (the search's stop), not the budget
        proved += 1
print(f"the bound never above the optimum on 12 tiny GAP instances; the best at the bound on {proved}, each run ended there")

# an exhausted tree on fractional costs proves only that no point lies below its best less its improvement threshold:
# min 1.0000005 x + y, x + y >= 1 finds x = 1 first; its bound is at most the optimum 1, not the cost
cost, x, bound = uhps.binary_program([1.0000005, 1.0], [([0, 1], [1, 1], ">=", 1)], num_steps=1000, seed=1)
assert bound is not None and bound <= 1.0 <= cost, (cost, x, bound)
print(f"the tree's bound on fractional costs: {bound} at or below the optimum 1 (cost {cost})")

# The LP tree must distinguish costs a unit apart even when its initial tie breaking reverses them.
for seed in range(5):
    books = {}
    c = [-10_000_001, -10_000_000] + [0] * 255
    cost, x, bound = uhps.binary_program(c, [([0, 1], [1, 1], "=", 1)], num_steps=2_000_000, seed=seed, books=books)
    assert books["lproot"]["exhausted"] and cost == bound == c[0] and x[0] == 1, (seed, cost, bound)
print("LP tree proves the cheaper choice on all five seeds")

# A reduced cost of -1 / 15,000,000 on each real variable can still buy a whole unit.
books = {}
cost, x, bound = uhps.binary_program([-1, 0, 0], [([0, 1, 2], [15_000_000, -1, -1], "=", 0)],
                                    bounds=([0, 0, 0], [1, 7_500_000, 7_500_000]), continuous=[False, True, True],
                                    num_steps=2_000_000, seed=0, books=books)
assert books["lptree"]["exhausted"] and cost == bound == -1 and x[0] == 1, (cost, x, bound)
print("LP tree prices small reduced costs over the full range")

# the scope test: a GAP accepted; each change that leaves the assignment structure refused and run on the general path, with no bound
c, rows = models.gap(np.random.default_rng(2), 12, 3, "D")
n, m = 12, 3


def changed(f):
    cc, rr = c.astype(float).copy(), [(list(r[0]), list(r[1]), r[2], r[3]) for r in rows]
    f(cc, rr)
    return cc, rr


def negate(cc, rr):
    for i in range(n, n + m):
        rr[i] = (rr[i][0], [-v for v in rr[i][1]], ">=", -rr[i][3])


def drop_pair(cc, rr):   # job 0 on agent 0 removed from both its rows
    for i in (0, n):
        k = rr[i][0].index(0); del rr[i][0][k]; del rr[i][1][k]


cases = {
    "a cost 12.5": lambda cc, rr: cc.__setitem__(0, 12.5),
    "an agent coefficient 2.5": lambda cc, rr: rr[n][1].__setitem__(1, 2.5),
    "an agent coefficient -1": lambda cc, rr: rr[n][1].__setitem__(1, -1),
    "an agent's right-hand side 7.5": lambda cc, rr: rr.__setitem__(n, (rr[n][0], rr[n][1], "<=", 7.5)),
    "an agent row as =": lambda cc, rr: rr.__setitem__(n, (rr[n][0], rr[n][1], "=", rr[n][3])),
    "a variable without a job or agent": drop_pair,
}
assert _Binary(*changed(lambda cc, rr: cc.__setitem__(0, 12.0))).scope, "a cost written 12.0 is inside the scope"
assert _Binary(c, rows).scope
assert _Binary(*changed(negate)).scope
for label, f in cases.items():
    cc, rr = changed(f)
    assert not _Binary(cc, rr).scope, label
    cost, x, bound = uhps.binary_program(cc, rr, num_steps=3_000_000, seed=1)
    # the tree's optimum its own bound (on fractional costs the bound its cost less the tree's improvement threshold)
    assert bound is None or bound == (cost if isinstance(cost, int) else cost - anneal.BINARY_TREE_DELTA), (label, cost, bound)
    assert cost is None or abs(feasible(cc, rr, x) - cost) < 1e-9, label
print(f"scope: the GAP and its cost written 12.0 accepted; refused and run with no Lagrangian bound: {', '.join(cases)}")

# the refusals of the input
bad = {
    "a one-term row": [([0], [1], "<=", 1)],
    "an empty row": [([], [], "<=", 1)],
    "a term of 1e-10 leaves one": [([0, 1], [1, 1e-10], "<=", 1)],
    "an unknown sense": [([0, 1], [1, 1], "<", 1)],
    "an index outside": [([0, 3], [1, 1], "<=", 1)],
    "a variable named twice": [([0, 0], [1, 1], "<=", 1)],
    "lengths that differ": [([0, 1], [1], "<=", 1)],
    "a coefficient nan": [([0, 1], [1, np.nan], "<=", 1)],
}
for label, r in bad.items():
    try:
        uhps.binary_program([1, 2, 3], r, num_steps=1000)
    except ValueError as e:
        print(f"refused, {label}: {e}")
    else:
        raise AssertionError(label)
for label, kw in {"seed -1": dict(seed=-1), "seed 2^32": dict(seed=2**32), "num_steps 0": dict(num_steps=0)}.items():
    try:
        uhps.binary_program([1, 2], [([0, 1], [1, 1], ">=", 1)], **{"num_steps": 1000, **kw})
    except ValueError:
        print(f"refused, {label}")
    else:
        raise AssertionError(label)

# determinism: the same seed twice in one process; two runs at once in two threads, each its sequential result
c, rows = models.gap(np.random.default_rng(3), 60, 5, "E")
seq = check_thread_determinism(lambda **kw: uhps.binary_program(c, rows, **kw), 50_000_000, 50_000_000, seed=3)
assert feasible(c, rows, seq[4][1]) == seq[4][0]
print("determinism: the same seed twice equal; two threads equal to their sequential runs (costs", [seq[s][0] for s in (4, 5)], ")")

# a caller's target: a value above the best at the budget stops there; the run is then shorter
cost, x, bound, info = _Binary(c, rows).run(50_000_000, 3, None)
c2, x2, b2, i2 = _Binary(c, rows).run(50_000_000, 3, cost + 40)
assert c2 <= cost + 40 and i2["over"] and i2["work"] < info["work"] and feasible(c, rows, x2) == c2
print(f"target: {cost + 40} stops at {c2} after {i2['work']} counts (the budget 50000000, its best {cost})")

# outside the assignment structure: covering (>=), a knapsack with a cardinality row, set partitioning (= rows)
r = np.random.default_rng(9)
cover = [(sorted(r.choice(40, 6, replace=False).tolist()), [1] * 6, ">=", 1) for _ in range(60)]
cc = r.integers(1, 20, 40)
k1, x1, b1 = uhps.binary_program(cc, cover, num_steps=20_000_000, seed=1)
w = r.integers(5, 50, 30); v = r.integers(5, 60, 30)
knap = [(list(range(30)), w.tolist(), "<=", int(w.sum() // 3)), (list(range(30)), [1] * 30, "<=", 12)]
k2, x2, b2 = uhps.binary_program(-v, knap, num_steps=20_000_000, seed=1)
cols = [sorted(r.choice(15, int(r.integers(2, 5)), replace=False).tolist()) for _ in range(80)] + [[i] for i in range(15)]
part = [([j for j, s in enumerate(cols) if i in s], [1] * sum(i in s for s in cols), "=", 1) for i in range(15)]
cp = np.array([len(s) * 10 + int(r.integers(0, 9)) for s in cols])
bk = {}
k3, x3, b3 = uhps.binary_program(cp, part, num_steps=20_000_000, seed=1, books=bk)
assert bk["path"] == "partition" and _Binary(cp, part).partition() and not _Binary(cc, cover).partition()
for lab, (cst, xx, bb, C, R) in {"cover": (k1, x1, b1, cc, cover), "knapsack": (k2, x2, b2, -v, knap), "set partitioning": (k3, x3, b3, cp, part)}.items():
    assert xx is not None and feasible(C, R, xx) == cst, lab
    assert (bb == cst) if lab == "knapsack" else bb is None, lab   # the knapsack's LP tree (packing structure) proves it
    assert not _Binary(C, R).scope, lab
assert _Binary(-v, knap).packing and not _Binary(cc, cover).packing
print(f"outside the structure, every point checked: cover {k1}, set partitioning {k3} (no bound), knapsack {k2} (the LP tree's optimum)")

# set partitioning with costs of up to 6 decimals goes to setpartition() on the costs scaled by a power of ten: the same
# point as the integer costs times 1e-3 (the scale keeps the order), the cost in the caller's units; thirds stay out
bk = {}
k5, x5, _ = uhps.binary_program(cp / 1000, part, num_steps=20_000_000, seed=1, books=bk)
assert bk["path"] == "partition" and _Binary(cp / 1000, part).partition() == 1000 and np.array_equal(x5, x3) and abs(k5 - k3 / 1000) < 1e-9
assert not _Binary(cp + 1 / 3, part).partition()
print(f"set partitioning with decimal costs: {k5} (integer costs / 1000)")

# set covering goes to setcover(): the optimum by brute force on small covers, with a negated row, a row always met and
# a variable of negative cost; cpu_limit kept
met = lambda R, y: all((s == ">=" and np.dot(a, y[cols]) >= b) or (s == "<=" and np.dot(a, y[cols]) <= b) for cols, a, s, b in R)
for t in range(20):
    g = np.random.default_rng(100 + t); n = 10
    R = [(sorted(g.choice(n, 3, replace=False).tolist()), [1] * 3, ">=", 1) for _ in range(8)]
    R += [(sorted(g.choice(n, 2, replace=False).tolist()), [-1, -1], "<=", -1), ([0, 1], [1, 1], ">=", 0)]
    C = g.integers(1, 9, n); C[t % n] = -2
    bk = {}
    k, xx, _ = uhps.binary_program(C, R, num_steps=2_000_000, seed=t, books=bk)
    opt = min(C @ y for y in map(np.array, itertools.product((0, 1), repeat=n)) if met(R, y))
    assert bk["path"] == "cover" and k == opt and feasible(C, R, xx) == k, (t, k, opt)
assert _Binary(cc, cover).cover() is not None and _Binary(-v, knap).cover() is None and _Binary(cp, part).cover() is None
big = [(sorted(r.choice(3000, 8, replace=False).tolist()), [1] * 8, ">=", 1) for _ in range(4000)]
t0 = time.process_time()
k4, x4, _ = uhps.binary_program(r.integers(1, 50, 3000), big, seed=1, cpu_limit=1.0)
assert k4 is not None and time.process_time() - t0 < 1.3
print(f"set covering by setcover(): the optimum on 20 small covers; 3000 x 4000 at cpu_limit 1 in {time.process_time() - t0:.2f} s")

# a cover with variables fixed by their bounds (at 1: its rows met; at 0: never chosen) still goes to setcover()
for t in range(10):
    g = np.random.default_rng(200 + t); n = 10
    R = [(sorted(g.choice(n, 3, replace=False).tolist()), [1] * 3, ">=", 1) for _ in range(8)]
    C = g.integers(1, 9, n); lo, up = np.zeros(n), np.ones(n); lo[0] = 1; up[1] = 0
    bk = {}
    k, xx, _ = uhps.binary_program(C, R, bounds=(lo, up), num_steps=2_000_000, seed=t, books=bk)
    ok = [y for y in map(np.array, itertools.product((0, 1), repeat=n)) if met(R, y) and y[0] == 1 and y[1] == 0]
    opt = min(C @ y for y in ok) if ok else None
    assert bk["path"] == "cover" and k == opt and (k is None or (feasible(C, R, xx) == k and xx[0] == 1 and xx[1] == 0)), (t, k, opt)
assert uhps.binary_program([1, 1, 1], [([0, 1], [1, 1], ">=", 1)], bounds=([0] * 3, [0, 0, 1]), num_steps=10_000) == (None, None, None)
print("covers with fixed variables by setcover(): the optimum on 10; a row of variables fixed at 0, no point")

# parity rows (each "=" with one slack of coefficient +-2) solved by elimination mod 2: lights out on 3 x 3 and 4 x 4
# grids (nullity 0 and 4) against brute force, costs drawn, a bound on one slack that cuts the cheapest; an
# inconsistent system has no point; with BINARY_PARITY 0 the search finds the same optimum on the small grid
for k_, (w, t) in enumerate(((3, 0), (4, 1), (4, 2))):
    g = np.random.default_rng(300 + k_); n = w * w
    nb = lambda i: [i] + [j for j in range(n) if abs(j // w - i // w) + abs(j % w - i % w) == 1]
    press = g.integers(0, 2, n); on = np.array([press[nb(i)].sum() % 2 for i in range(n)])   # a pattern some presses solve
    R = [(nb(i) + [n + i], [1] * len(nb(i)) + [-2], "=", int(on[i])) for i in range(n)]
    C = np.concatenate([g.integers(1, 9, n), np.zeros(n, dtype=np.int64)])
    lo, up = np.zeros(2 * n), np.concatenate([np.ones(n), np.full(n, np.inf)])
    if t == 2:
        up[n] = 0
    bk = {}
    k, xx, _ = uhps.binary_program(C, R, bounds=(lo, up), num_steps=2_000_000, seed=1, books=bk)
    best = None
    for y in itertools.product((0, 1), repeat=n):
        y = np.array(y); s_ = [(sum(y[nb(i)]) - on[i]) / 2 for i in range(n)]
        if all(v == int(v) and lo[n + i] <= v <= up[n + i] for i, v in enumerate(s_)) and (best is None or C[:n] @ y < best):
            best = C[:n] @ y
    assert bk["path"] == "parity" and k == best and feasible(C, R, xx) == k and np.all(xx >= lo) and np.all(xx <= up), (w, t, k, best)
    if w == 3:
        with patch.object(anneal, "BINARY_PARITY", 0):
            assert uhps.binary_program(C, R, bounds=(lo, up), num_steps=2_000_000, seed=1)[0] == best
R = [([0, 1, 2], [1, 1, -2], "=", 0), ([0, 1, 3], [1, 1, -2], "=", 1)]
bk = {}
assert uhps.binary_program([1, 1, 0, 0], R, bounds=([0] * 4, [1, 1, 5, 5]), num_steps=10_000, books=bk) == (None, None, None) and bk["path"] == "parity"
print("parity rows by elimination: the optimum on lights out 3 x 3 and 4 x 4 (one with a slack's bound); inconsistent rows: none")

# the MPS reader: a GAP written as MPS reads back as read_gap's layout; a RANGES entry and a general integer refused
G = models.gap(np.random.default_rng(4), 6, 3, "D")
m_, n_ = 3, 6
C = np.array(G[0]).reshape(n_, m_).T; A = np.array([G[1][n_ + i][1] for i in range(m_)]); B = [G[1][n_ + i][3] for i in range(m_)]
with tempfile.TemporaryDirectory() as d:
    gp, mp = os.path.join(d, "g.txt"), os.path.join(d, "g.mps")
    open(gp, "w").write(f"{m_} {n_}\n" + " ".join(map(str, C.ravel())) + "\n" + " ".join(map(str, A.ravel())) + "\n" + " ".join(map(str, B)) + "\n")
    lines = ["NAME g", "ROWS", " N COST"] + [f" E J{j}" for j in range(n_)] + [f" L A{i}" for i in range(m_)] + ["COLUMNS", "    MARKER 'MARKER' 'INTORG'"]
    for j in range(n_):
        for i in range(m_):
            lines += [f"    x{i}_{j} COST {C[i, j]} J{j} 1", f"    x{i}_{j} A{i} {A[i, j]}"]
    lines += ["    MARKER 'MARKER' 'INTEND'", "RHS"] + [f"    RHS J{j} 1" for j in range(n_)] + [f"    RHS A{i} {B[i]}" for i in range(m_)] + ["BOUNDS"]
    lines += [f" BV BND x{i}_{j}" for j in range(n_) for i in range(m_)] + ["ENDATA"]
    open(mp, "w").write("\n".join(lines) + "\n")
    c1, r1 = models.read_mps(mp); c2, r2 = models.read_gap(gp)
    assert np.array_equal(c1, c2) and len(r1) == len(r2) and all(list(a[0]) == list(b[0]) and list(map(float, a[1])) == list(map(float, b[1])) and a[2:] == b[2:]
                                                                 for a, b in zip(r1, r2))
    assert uhps.binary_program(c1, r1, num_steps=5_000_000, seed=2)[0] == uhps.binary_program(c2, r2, num_steps=5_000_000, seed=2)[0]
    for label, text in {"a RANGES entry": "\n".join(lines[:-1] + ["RANGES", "    RNG A0 5", "ENDATA"]),
                        "a general integer": "\n".join(lines[:-1] + [" UP BND x0_0 3", "ENDATA"]).replace(" BV BND x0_0\n", "")}.items():
        open(mp, "w").write(text + "\n")
        try:
            models.read_mps(mp)
        except ValueError as e:
            print(f"read_mps refuses {label}: {e}")
        else:
            raise AssertionError(label)
print("read_mps: a GAP's MPS reads as read_gap's layout, and solves alike")

# slices: the native slice driven 1e6 counts at a time to 2e8, against one call to the same end and
# against binary_program()'s own path (the loop's slices of 4 nominal seconds): the same best, point, bound and books
c, rows = models.gap(np.random.default_rng(6), 60, 5, "E")
P = _Binary(c, rows)


def native(step, end):
    h = _lib.uhps_mip01_new(P.n, P.m, P.rb, P.rc, P.rv, P.sense, P.rhs, P.cost, P.lo, P.up, P.cont, 7, 1, end, -np.inf, _binary_params(), *P.quad)
    w, k, out, x = _lib.uhps_mip01_first(h), 0, np.zeros(7 + 3 * 32), np.zeros(P.n)
    while w < end and not _lib.uhps_mip01_info(h, None):
        w = _lib.uhps_mip01_slice(h, min(end, w + step)); k += 1
    best = _lib.uhps_mip01_best(h, x.ctypes.data); raw = _lib.uhps_mip01_bound(h); _lib.uhps_mip01_info(h, out.ctypes.data)
    _lib.uhps_mip01_free(h)
    return (best, raw, x.tobytes(), out.tobytes()), k, out


a, ka, oa = native(1_000_000, 200_000_000)
b, kb, ob = native(200_000_000, 200_000_000)
cost, x, bound, info = P.run(200_000_000, 7, None)
assert a == b and ka >= 100 and kb == 1 and oa[3] >= 2, (ka, kb, oa[3])
assert cost == a[0] and info["bound_raw"] == a[1] and x.astype(np.float64).tobytes() == a[2] and info["dives"] == [(int(oa[7 + 3 * k]), int(oa[8 + 3 * k]), int(oa[9 + 3 * k])) for k in range(int(oa[3]))]
print(f"slices: {ka} native slices of 1e6 counts, one of 2e8 and binary_program()'s own loop give the same best {cost}, point, bound and {int(oa[3])} dives' books")

# chains: on the same handle, a quarter of each 4e6 counts to the walk and the rest to the ejection chains; they
# start once the walk holds a point, and the walk's dives wait for a tenth of the walk's own work (the chains' left out)
end = 400_000_000
h = _lib.uhps_mip01_new(P.n, P.m, P.rb, P.rc, P.rv, P.sense, P.rhs, P.cost, P.lo, P.up, P.cont, 7, 1, end, -np.inf, _binary_params(), *P.quad)
w, on, out = _lib.uhps_mip01_first(h), [], np.zeros(7 + 3 * 32)
_lib.uhps_mip01_ec_new(h)
while w < end and not _lib.uhps_mip01_info(h, None):
    w = _lib.uhps_mip01_slice(h, w + 1_000_000)
    on.append((_lib.uhps_mip01_best(h, None) < np.inf, _lib.uhps_mip01_ec_on(h)))
    if on[-1][1]:
        w = _lib.uhps_mip01_ec(h, w + 3_000_000)
_lib.uhps_mip01_info(h, out.ctypes.data)
_lib.uhps_mip01_free(h)
first = next(k for k, (found, _) in enumerate(on) if found)
assert on[first][1] and out[3] >= 1 and out[7] > 0.3 * end, (on[:first + 1], out[3], out[7])
print(f"chains: on at the walk's first point (slice {first}); its dives at {int(out[7])} of {end} counts, past a tenth of its own")

# prices: the chains in slices of 2e5 counts, far shorter than a pricing phase; a phase a slice cuts goes on at the next
# round, so the run's bound (no dives: the walk's work stays under a tenth of the end) is a whole phase's L
c, rows = models.gap(np.random.default_rng(9), 200, 10, "E")
Q = _Binary(c, rows)
end = 40_000_000_000
h = _lib.uhps_mip01_new(Q.n, Q.m, Q.rb, Q.rc, Q.rv, Q.sense, Q.rhs, Q.cost, Q.lo, Q.up, Q.cont, 7, 1, end, -np.inf, _binary_params(), *Q.quad)
w, out = _lib.uhps_mip01_first(h), np.zeros(7 + 3 * 32)
_lib.uhps_mip01_ec_new(h)
while w < 2_000_000_000 and not _lib.uhps_mip01_info(h, None):
    w = _lib.uhps_mip01_slice(h, w + 1_000_000)
    if _lib.uhps_mip01_ec_on(h):
        w = _lib.uhps_mip01_ec(h, w + 200_000)
lb, best = _lib.uhps_mip01_bound(h), _lib.uhps_mip01_best(h, None)
_lib.uhps_mip01_info(h, out.ctypes.data)
_lib.uhps_mip01_free(h)
assert out[3] == 0 and lb >= 0.995 * best, (out[3], lb, best)
print(f"prices: phases resumed across slices of 2e5 counts: bound {lb:.1f} for a best of {best:.0f}, no dives")

# state: a run after every run above in this process equal to the same run in a fresh process; the
# threads above ran dives
c, rows = models.gap(np.random.default_rng(8), 30, 4, "D")
bk = {}
here = uhps.binary_program(c, rows, num_steps=30_000_000, seed=2, books=bk)
code = ("import sys, json; sys.path.insert(0, %r); import models, numpy as np, uhps; c, r = models.gap(np.random.default_rng(8), 30, 4, 'D'); "
        "k, x, b = uhps.binary_program(c, r, num_steps=30_000_000, seed=2); print(json.dumps([k, x.tolist(), b]))") % os.path.dirname(os.path.abspath(__file__))
fresh = json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout)
assert fresh == [here[0], here[1].tolist(), here[2]] and bk["dives"], "a run after others in one process against a fresh process"
d1 = len(bk["dives"])
c, rows = models.gap(np.random.default_rng(3), 60, 5, "E")
bk = {}
uhps.binary_program(c, rows, num_steps=50_000_000, seed=4, books=bk)
assert len(bk["dives"]) >= 1 and bk["path"] == "assignment"
print(f"state: a run after the others equal to a fresh process's (cost {here[0]}, {d1} dives); the threads' runs dived ({len(bk['dives'])})")

# nothing feasible: (None, None, None); the tree proves it at once, without it the LP tree, without both the
# pseudo-Boolean search spends the budget
bk, bk1, bk0 = {}, {}, {}
rows = [([0, 1], [1, 1], "=", 1), ([0, 1], [1, 1], ">=", 2)]
r = uhps.binary_program([1, 1, 1], rows, num_steps=2_000_000, seed=1, books=bk1)
assert r == (None, None, None) and bk1["path"] == "tree" and bk1["tree"][0] and bk1["work"] < 2_000_000
with patch.object(anneal, "BINARY_TREE", 0):
    r0 = uhps.binary_program([1, 1, 1], rows, num_steps=2_000_000, seed=1, books=bk0)
    with patch.object(anneal, "BINARY_LPTREE", 0.0):
        r = uhps.binary_program([1, 1, 1], rows, num_steps=2_000_000, seed=1, books=bk)
assert r0 == (None, None, None) and bk0["path"] == "lptree" and bk0["lproot"]["exhausted"]
assert r == (None, None, None) and bk["work"] >= 2_000_000 and bk["path"] == "clauses"
pool = [[0, 1], [1, 2], [0, 2, 3], [1, 3]]   # elements 0-3: no exact cover
part = [([j for j, s_ in enumerate(pool) if i in s_], [1] * sum(i in s_ for s_ in pool), "=", 1) for i in range(4)]
bk2 = {}
with patch.object(anneal, "SETPART_CUT_ROUNDS", 0):   # otherwise one clique cut already proves infeasibility
    r2 = uhps.binary_program([3, 3, 4, 2], part, num_steps=2_000_000, seed=1, books=bk2)
# the LP is feasible (5 1/3) but the tree over it, searched whole, proves no partition: the run ends there
assert r2 == (None, None, None) and bk2["proven"] and 0 < bk2["work"] < 2_000_000 and bk2["path"] == "partition", bk2["work"]
print(f"nothing feasible: (None, None, None), proven by the depth-first tree in {bk1['work']} counts, without it by the LP tree's root probe, the clause search's work spent without both, {bk['work']}; a pool with no exact cover proven by the tree "
      f"in {bk2['work']} counts")

# an independent set (x_u + x_v <= 1 rows, one negative cost, a variable of cost 0) goes to cover() on its conflict graph;
# a 0-1 program of more rows than variables, past the tree, to the pseudo-Boolean search: each the optimum by brute force
for t in range(10):
    g = np.random.default_rng(200 + t); n = 14
    E = [(u, v) for u in range(n) for v in range(u + 1, n) if g.random() < 0.3]
    R = [([u, v], [1, 1], "<=", 1) if k % 2 else ([u, v], [-1, -1], ">=", -1) for k, (u, v) in enumerate(E)]
    C = np.full(n, -3); C[t % n] = 0
    bk = {}
    k, xx, _ = uhps.binary_program(C, R, num_steps=2_000_000, seed=t, books=bk)
    opt = min(C @ y for y in map(np.array, itertools.product((0, 1), repeat=n)) if met(R, y))
    assert bk["path"] == "independent" and k == opt and feasible(C, R, xx) == k, (t, k, opt)
    R = [(sorted(g.choice(n, 4, replace=False).tolist()), g.choice([-5, -3, -1, 1, 2, 4, 7], 4).tolist(), ">=<="[2 * (k % 2):2 * (k % 2) + 2], int(g.integers(-2, 6)))
         for k in range(n + 2)]
    C = g.integers(-6, 9, n)
    opt = min((C @ y for y in map(np.array, itertools.product((0, 1), repeat=n)) if met(R, y)), default=None)
    with patch.object(anneal, "BINARY_TREE", 0):
        k, xx, _ = uhps.binary_program(C, R, num_steps=2_000_000, seed=t, books=bk)
    assert bk["path"] == "clauses" and k == opt and (k is None or feasible(C, R, xx) == k), (t, k, opt)
print("independent sets by cover() and 0-1 programs of more rows than variables by the clause search: the optimum on 10 each")

# small budgets: the dives fitted to the room left to half the run, so the run ends within 1 % of its budget (a step
# ends past it); the cost at or below every feasible dive's point
for t, (n, m, kind, budget) in enumerate([(40, 4, "D", 2_000_000), (40, 4, "D", 5_000_000), (60, 5, "E", 3_000_000), (60, 5, "D", 10_000_000)]):
    c, rows = models.gap(np.random.default_rng(30 + t), n, m, kind)
    P = _Binary(c, rows)
    cost, x, bound, info = P.run(budget, 1, None)
    pts = [p for _, _, p in info["dives"] if p >= 0]
    assert info["dives"] and cost is not None and cost <= min(pts, default=cost) and feasible(c, rows, x) == cost, (t, cost, pts)
    assert info["work"] <= 1.01 * budget, (t, info["work"], budget)
print("the dives on 4 small budgets: each run within 1 % of its budget, the cost at or below every feasible dive's point")

# the LP tree's bound flips and merged rows: on 0-1 programs off packing structure (rows of both signs) and on programs
# of implication rows x_c <= x_p beside at-most-one rows, the LP tree searched through proves the brute-force optimum
# with and without each; merged makes one row sum_S x_c - x_p <= 0 per parent and at-most-one row
for t in range(12):
    g = np.random.default_rng(400 + t); n = 14
    if t % 2:
        R = [(sorted(g.choice(n, 5, replace=False).tolist()), g.choice([-4, -2, -1, 1, 3, 5], 5).tolist(), ">=<="[2 * (k % 2):2 * (k % 2) + 2], int(g.integers(-2, 5)))
             for k in range(6)]
    else:   # parents 0-2, children 3-13 (each one parent), three at-most-one rows over the children
        R = [([c, int(g.integers(0, 3))], [1, -1], "<=", 0) if c % 3 else ([c, int(g.integers(0, 3))], [-1, 1], ">=", 0) for c in range(3, n)]
        R += [(sorted(g.choice(np.arange(3, n), 6, replace=False).tolist()), [1] * 6, "<=", 1) for _ in range(3)]
    C = g.integers(-9, 4, n)
    opt = min((C @ y for y in map(np.array, itertools.product((0, 1), repeat=n)) if met(R, y)), default=None)
    got = []
    for flips, merge in ((0, 0), (1, 0), (0, 1), (1, 1)):
        with patch.multiple(anneal, BINARY_FLIPS=flips, BINARY_MERGE=merge):
            P = _Binary(C, R)
            lp = P.lptree(10**12, 0, 0.0, 0.0, t)
            assert lp[2]["exhausted"] and lp[0] == opt and (opt is None or feasible(C, R, lp[1]) == opt), \
                (t, flips, merge, lp[0], opt)
            got.append(len(P.merged[0]) - 1)
    assert got[0] == got[1] == len(R) and got[2] == got[3] and (t % 2 == 0 or got[2] == len(R)), (t, got)
    shrunk = shrunk + (got[2] < len(R)) if t else int(got[2] < len(R))
assert shrunk >= 3, shrunk
print("the LP tree with and without bound flips and merged rows: the optimum proven on 12 small 0-1 programs")

# The triangles give a fractional root. One further clique offers 160 children of a common parent.
rows = [([i + a, i + b], [1, 1], "<=", 1) for i in range(0, 96, 3) for a, b in ((0, 1), (1, 2), (0, 2))]
rows += [([j, 256], [1, -1], "<=", 0) for j in range(96, 256)]
rows.append((list(range(96, 256)) + [257], [1] * 161, "<=", 1))
c, books = [-1] * 256 + [0, 1], {}
cost, x, _ = uhps.binary_program(c, rows, num_steps=10_000_000, seed=1, books=books)
assert feasible(c, rows, x) == cost == -33
assert books["lptree"]["cuts"] and books["lptree"]["root"] > books["lproot"]["root"]
assert books["rins"] and all(fixed <= len(c) - 160 for fixed, *_ in books["rins"])
print("merged implications tighten the root and leave child choices open in RINS")

# a budget too small for the LP tree's root probe (a unit of its work or less) skips the pipeline: on 257 binaries (85
# disjoint triangles, 2 x_i + 2 x_j >= 2, unit costs; a fractional LP optimum) num_steps 1-12 return within 5 s of
# CPU, with no root probe in the books; and lptree() refuses work below one unit
code = ("import numpy as np, uhps, time; rows = [([3 * t + i, 3 * t + j], [2, 2], '>=', 2) for t in range(85) for i, j in ((0, 1), (1, 2), (0, 2))]\n"
        "rows[0] = ([0, 1, 255], [2, 2, -1], '>=', 2)\n"   # Keep the probe eligible outside pair cover.
        "for s in (1, 6, 12):\n"
        "    b = {}; t0 = time.process_time(); uhps.binary_program(np.ones(257), rows, num_steps=s, seed=1, books=b)\n"
        "    assert 'lproot' not in b and time.process_time() - t0 < 5, (s, b)\n")
subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
try:
    _Binary(np.ones(257), [([3 * t + i, 3 * t + j], [2, 2], ">=", 2) for t in range(85) for i, j in ((0, 1), (1, 2), (0, 2))]).lptree(0.9, 0, 0.0, 0.0, 1)
    raise AssertionError("lptree() ran with no unit of work")
except ValueError:
    pass
print("no unit of work for the LP tree: the pipeline skipped at num_steps 1-12 (257 binaries), lptree() refuses it")

# An absolute deadline in the past cannot admit presolve, a root solve or a restricted child.
P = _Binary([-4, -3] + [0] * 255, [([0, 1], [1, 1], "=", 1)])
for rens in (False, True):
    cost, x, info, work, root, *_ = P.lptree(10**12, 0, 1e-9, 0, 0, rens=rens)
    assert cost is x is root is None and work == info["nodes"] == info["pivots"] == 0 and not info["exhausted"], info
print("expired LP and RENS do no work")

# The fixing LP consumes the patience. Its integral coordinates leave one variable that presolve fixes.
P = _Binary([1, 2, 3], [([0, 1, 2], [2, 2, 1], ">=", 2.4)])
cost, x, info, _, root, *_ = P.lptree(10**9, 0, time.process_time() + 1, 1e-9, 1, rens=True)
assert np.allclose(root, [1, .2, 0]) and cost == 3 and x.tolist() == [1, 1, 0], (cost, info, root)
assert not info["exhausted"]
print("RENS found a point in the first restriction after the fixing LP used its patience")

# Work runs out after the fixing or cut LP. Rounding 1/2 up satisfies the row before any child runs.
P = _Binary([1, 2, 3], [([0, 1, 2], [2, 2, 1], ">=", 3)])
for cuts, limit in ((0, 176), (1, 175)):
    cost, x, info, work, root, *_ = P.lptree(limit, 0, 0, 0, 1, rens=True, cuts=cuts)
    assert info["nodes"] == 0 and not info["exhausted"]
    assert cost == 3 and x.tolist() == [1, 1, 0], (cost, x)
print("RENS kept the feasible point from the fixing and cut LPs without a child")

# The short probe has a point, the main LP and the walk stop without one.
c = [-4, -3] + [0] * 255
rows = [([0, 1], [1, 1], "=", 1)]
point = np.r_[1, np.zeros(256, dtype=int)]
probe = _LpTree(-4, point, dict(exhausted=False, nodes=1), 1, point.astype(float), np.zeros(257))
stopped = _LpTree(None, None, dict(exhausted=False, nodes=0), 0, None, None)
with patch.object(_Binary, "lptree", side_effect=[probe, stopped]), \
        patch.object(_Binary, "pbw", return_value=(None, None, {})):
    cost, x, bound = uhps.binary_program(c, rows, num_steps=1000, seed=1)
    assert cost == -4 and feasible(c, rows, x) == cost and bound is None, cost
print("the probe's feasible point survives an interrupted main LP and walk")
# cpu_limit read by the parity path: 1000 parity rows in echelon form over 1016 0-1 variables (2^16 points, about a
# second of elimination and enumeration) at 0.05 s: its best point so far, or the search without one
g = np.random.default_rng(77); m_ = 1000
R = [(sorted({i, min(i + 1, m_ - 1)} | set((m_ + g.choice(16, 2, replace=False)).tolist())) + [m_ + 16 + i], None, "=",
      int(g.integers(0, 2))) for i in range(m_)]
R = [(v, [1] * (len(v) - 1) + [-2], s, b) for v, _, s, b in R]
C = np.concatenate([g.integers(1, 9, m_ + 16), np.zeros(m_, dtype=np.int64)])
lo, up = np.zeros(2 * m_ + 16), np.concatenate([np.ones(m_ + 16), np.full(m_, np.inf)])
t = time.process_time()
k, xx, _ = uhps.binary_program(C, R, bounds=(lo, up), seed=1, cpu_limit=0.05)
spent = time.process_time() - t
assert k is None or feasible(C, R, xx) == k, k
assert spent < 0.05 + 0.3, spent
print(f"parity rows at cpu_limit 0.05: {k} in {spent:.2f} s")


def independent():
    """Zero-profit variables drop out before weighted independent set reduction."""
    rows = [([i, i + 1], [1, 1], "<=", 1) for i in range(4)]
    books = {}
    cost, x, _ = uhps.binary_program([-4, -7, -4, 0, -3], rows, books=books, num_steps=1)
    print(cost, x, books)
    assert cost == -11 and x.tolist() == [1, 0, 1, 0, 1]
    assert books["path"] == "independent" and books["work"] == 0


def pairs():
    """Unequal coefficients still encode edges if either endpoint suffices."""
    books = {}
    for a, rhs in (([1, 1], 1), ([2, 7], 2)):
        rows = [([i, i + 1], a, ">=", rhs) for i in range(4)]
        rows[1] = ([1, 2], [-v for v in a], "<=", -rhs)
        cost, x, bound = uhps.binary_program([4, 7, 4, 8, 6], rows, books=books, num_steps=1)
        print(cost, x, books)
        assert cost == bound == 14 and x.tolist() == [1, 0, 1, 0, 1] and books["work"] == 0
    assert uhps.binary_program([1, 7], [([0, 1], [1, 2], ">=", 2)], num_steps=10000)[0] == 7


def row_feasibility():
    """A small positive row violation cannot supply an incumbent or a cutoff."""
    u = 2**-20
    for sense, price in ((">=", 1), ("<=", -1), ("=", 1)):
        rows = [([0, 1], [u, u], sense, u)]
        books = {}
        cost, x, bound = uhps.binary_program([price, price], rows, books=books, num_steps=10000000000)
        print(sense, cost, x, bound, books["record"]["feasible"])
        assert cost == price and x.sum() == 1 and books["record"]["feasible"]
        assert bound is None or bound <= price

    # The cheaper branch misses the second row by u. Its cost would prune the only feasible branch.
    rows = [([0, 1], [1, 1], "=", 1), ([0, 1], [u, 2*u], ">=", 2*u)]
    cost, x, _ = uhps.binary_program([1, 2], rows, num_steps=10000000000)
    assert cost == 2 and np.array_equal(x, [0, 1])

    # An equality strictly between attainable activities has no binary solution.
    rows = [([0, 1], [u, u], "=", u / 2)]
    assert uhps.binary_program([1, 1], rows, books=books, num_steps=10000000000) == (None, None, None)
    assert not books["record"]["feasible"]

    # A candidate from a heuristic must pass the same test, even through cancellation.
    model = _Binary([1, 1], [([0, 1], [1, 1], ">=", u)])
    assert not model.check(np.zeros(2, dtype=int), candidate=True)
    rows = [([0, 1, 2], [2**54, u, -2**54], "<=", 0)]
    model = _Binary([0, 0, 0], rows)
    assert not model.check(np.array([1, 1, 1]), candidate=True)
    assert model.check(np.array([1, 0, 1]), candidate=True)
    print("ok: exact binary feasibility")


def signs():
    """Sign-equivalent rows give the assignment walk the same start."""
    c = [1, 2, 4, 3]*7 + [1, 2]
    for s in (-1, 1):
        jobs = [([i, i+1], [s, s], "=", s) for i in range(0, 30, 2)]
        agents = [(range(i, 30, 2), [s]*15, ">=" if s < 0 else "<=", 14*s) for i in (0, 1)]
        books = {}
        cost, x, _ = uhps.binary_program(c, jobs + agents, num_steps=450, books=books)
        print(cost, books["path"], books["work"])
        assert cost == 29 and books["path"] == "assignment"


def sparse_assignment():
    """Missing pairs can never be selected in a shift, exchange or restart."""
    n = 12
    jobs = [([2*j, 2*j+1], [1, 1], "=", 1) for j in range(n)]
    agents = [([2*j + k for j in range(n) for k in range(2) if (j+k)%3 == i], [1]*8, "<=", 4) for i in range(3)]
    for limit in (360, 2500):
        books = {}
        cost, x, _ = uhps.binary_program([1, 9]*n, jobs + agents, num_steps=limit, books=books)
        print(cost, books["path"], books["work"])
        assert cost == n and x.tolist() == [1, 0]*n and books["path"] == "assignment"


def sparse_path():
    """Vertex cover can reduce a long path without building its complement."""
    n = 6000
    rows = [([i, i + 1], [1, 1], "<=", 1) for i in range(n - 1)]
    books = {}
    cost, x, _ = uhps.binary_program([-1] * n, rows, num_steps=8000, books=books)
    assert cost == -n // 2 and (x[1:] + x[:-1] <= 1).all(), cost
    assert books["path"] == "independent" and books["work"] == 0, books


independent()
pairs()
row_feasibility()
signs()
sparse_assignment()
sparse_path()
print("ok: every test passed")
