"""binary_program() with bounds (general integers) and continuous variables: the optimum against enumeration on small integer programs, 0-1
bounds identical to none, an infinite bound, refusals, determinism, cpu_limit; the LP tree's proofs, with and without root cuts.
No data. Usage: PYTHONPATH=. python tests/test_integer_program.py"""
import itertools
import os
import subprocess
import sys
import time

import numpy as np

import uhps
from uhps._anneal.programs import _Binary, _aggregate

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


def value(c, rows, x):   # the cost, or None where a row is violated
    for cols, a, s, b in rows:
        v = float(np.dot(a, x[cols]))
        if (s == "<=" and v > b + 1e-6) or (s == ">=" and v < b - 1e-6) or (s == "=" and abs(v - b) > 1e-6):
            return None
    return float(np.dot(c, x))


def model(rng, n):   # a covering-and-packing integer program over bounds [lo, up], some lo below 0
    lo = rng.integers(-2, 1, n); up = lo + rng.integers(1, 5, n)
    c = rng.integers(-5, 10, n).astype(float)
    rows = []
    for _ in range(int(rng.integers(2, 5))):
        cols = np.sort(rng.choice(n, int(rng.integers(2, n + 1)), replace=False))
        a = rng.integers(-3, 6, len(cols)).astype(float); a[a == 0] = 1
        mid = float(np.dot(a, (lo[cols] + up[cols]) / 2))
        rows.append((cols, a, ["<=", ">="][int(rng.integers(2))], float(np.round(mid))))
    if rng.random() < 0.5:   # an equality on two variables of unit coefficients
        i, j = rng.choice(n, 2, replace=False); rows.append((np.array(sorted([i, j])), np.ones(2), "=", float(lo[i] + up[j])))
    return c, rows, (lo, up)


rng = np.random.default_rng(3)
hit = tried = cuts = 0
for t in range(40):
    n = int(rng.integers(3, 6))
    c, rows, (lo, up) = model(rng, n)
    opt = min((v for p in itertools.product(*[range(int(a), int(b) + 1) for a, b in zip(lo, up)])
               if (v := value(c, rows, np.array(p))) is not None), default=None)
    books = {}
    cost, x, bound = uhps.binary_program(c, rows, bounds=(lo, up), num_steps=3_000_000, seed=t, books=books)
    assert books["path"] == "lptree" and bound == opt, (t, books, bound, opt)   # the LP tree exhausted: the optimum proven
    lp = _Binary(c, rows, (lo, up)).lptree(10**12, 0, 0.0, 0.0, t, cuts=5)   # with cuts at its root: the same optimum
    assert lp[2]["exhausted"] and (lp[0] == opt if opt is not None else lp[0] is None), (t, lp[0], lp[2], opt)
    cuts += lp[2]["cuts"] > 0
    if opt is None:
        assert cost is None, (t, cost)
        continue
    tried += 1
    assert cost is not None and np.all(x >= lo) and np.all(x <= up) and value(c, rows, x) == cost and cost >= opt, (t, cost, opt)
    hit += cost == opt
assert hit == tried, (hit, tried)
print(f"the optimum on {hit} of {tried} feasible small integer programs (bounds -2..6), proven by the LP tree (also with cuts at its root, "
      f"{cuts} of 40 cut); none found where none exists")

# 0-1 bounds are the 0-1 program itself, bit for bit
c, rows, _ = model(np.random.default_rng(9), 8)
rows = [(cols, a, s, b) for cols, a, s, b in rows]
r0 = uhps.binary_program(c, rows, num_steps=500_000, seed=4)
r1 = uhps.binary_program(c, rows, bounds=(np.zeros(8), np.ones(8)), num_steps=500_000, seed=4)
assert r0[0] == r1[0] and (r0[1] is None or np.array_equal(r0[1], r1[1]))
print("bounds (0, 1) return what no bounds return")

# an infinite upper bound: min x0 + x1 with 2 x0 - x1 >= 3, x0 + 3 x1 >= 7 over the nonnegative integers
c = np.array([1.0, 1.0]); rows = [(np.array([0, 1]), np.array([2.0, -1.0]), ">=", 3.0), (np.array([0, 1]), np.array([1.0, 3.0]), ">=", 7.0)]
cost, x, _ = uhps.binary_program(c, rows, bounds=(np.zeros(2), np.full(2, np.inf)), num_steps=1_000_000, seed=1)
opt = min(a + b for a in range(20) for b in range(20) if 2 * a - b >= 3 and a + 3 * b >= 7)
assert cost == opt, (cost, x, opt)
print(f"unbounded above: the optimum {opt} at {x.tolist()}")

for bad in [(np.zeros(2), np.full(2, -1.0)), (np.zeros(3), np.ones(3)), (np.full(2, np.inf), np.full(2, np.inf))]:
    try:
        uhps.binary_program(c, rows, bounds=bad, num_steps=10000000000)
        raise AssertionError(f"bounds {bad} accepted")
    except ValueError as e:
        print("refused:", e)

# a run is a function of the seed and the budget: fresh processes with malloc's memory filled (glibc MALLOC_PERTURB_,
# macOS MallocScribble), an integer program through the LP tree, the walk and the RINS rounds and a mixed program; the
# results and the books compared
run = """
import numpy as np, uhps
r = np.random.default_rng(5); n = 60; lo = r.integers(-2, 1, n); up = lo + r.integers(1, 5, n); rows = []
for _ in range(30):
    cols = np.sort(r.choice(n, int(r.integers(2, 9)), replace=False)); a = r.integers(-3, 6, len(cols)).astype(float); a[a == 0] = 1
    rows.append((cols, a, ["<=", ">="][int(r.integers(2))], float(np.round(a @ (lo[cols] + up[cols]) / 2))))
b = {}; c, x, _ = uhps.binary_program(r.integers(-5, 10, n).astype(float), rows, bounds=(lo, up), num_steps=300_000, seed=1, books=b)
assert b["rins"], b
b.pop("record"); print(c, x.tolist(), b)   # the record holds CPU seconds
k = 6; A = np.round(r.uniform(0.3, 2.5, (k, 16)), 2); B = np.round(r.uniform(1, 4, k), 2)
rows = [(np.r_[np.arange(16), 16 + q], np.r_[A[q], -1.0], "<=", float(B[q])) for q in range(k)]
b = {}; c, x, _ = uhps.binary_program(np.r_[r.integers(-6, 3, 16), np.ones(k)].astype(float), rows, bounds=(np.zeros(16 + k), np.r_[r.integers(1, 4, 16), np.full(k, np.inf)]),
                                     continuous=np.r_[np.zeros(16, bool), np.ones(k, bool)], num_steps=300_000, seed=2, books=b)
b.pop("record"); print(c, x.tolist(), b)
"""
root = os.path.dirname(os.path.dirname(os.path.abspath(uhps.__file__)))
outs = {subprocess.run([sys.executable, "-c", run], env=dict(os.environ, PYTHONPATH=root, **e), cwd=root, check=True,
                       capture_output=True, text=True).stdout
        for e in [{}] + [{"MALLOC_PERTURB_": str(p), "MallocScribble": "1"} for p in (1, 3, 5, 7)]}
assert len(outs) == 1, outs
print("an integer program through the RINS rounds and a mixed program: the same run and books with the heap filled")

t0 = time.process_time()
uhps.binary_program(*model(np.random.default_rng(5), 5)[:2], bounds=model(np.random.default_rng(5), 5)[2], num_steps=10**18, cpu_limit=0.5, seed=1)
spent = time.process_time() - t0
assert spent < 1.5, spent
print(f"cpu_limit 0.5 s: {spent:.2f} s")
# continuous variables: min c x + s0 + s1, s_k >= a_k x - b_k, s_k >= 0 real, x integer in bounds; for fixed x each s_k is
# max(0, a_k x - b_k), so the optimum is enumerated over x alone
rng = np.random.default_rng(8)
hit = 0
for t in range(20):
    n = 4
    lo, up = np.zeros(n + 2), np.r_[rng.integers(1, 4, n), np.full(2, np.inf)]
    c = np.r_[rng.integers(-6, 3, n).astype(float), 1.0, 1.0]
    A = np.round(rng.uniform(0.3, 2.5, (2, n)), 2); b = np.round(rng.uniform(1, 4, 2), 2)
    rows = [(np.r_[np.arange(n), n + k], np.r_[A[k], -1.0], "<=", float(b[k])) for k in range(2)]
    opt = min(float(c[:n] @ p + np.maximum(0, A @ p - b).sum()) for p in map(np.array, itertools.product(*[range(int(u) + 1) for u in up[:n]])))
    cont = np.r_[np.zeros(n, bool), True, True]
    cost, x, _ = uhps.binary_program(c, rows, bounds=(lo, up), continuous=cont, num_steps=2_000_000, seed=t)
    assert cost is not None and abs(cost - float(c @ x)) < 1e-6 and np.all(x[:n] == np.rint(x[:n])), (t, cost, x)
    for k in range(2):
        assert x[n + k] >= -1e-6 and x[n + k] >= A[k] @ x[:n] - b[k] - 1e-6, (t, k, x)
    assert cost >= opt - 1e-6, (t, cost, opt)
    hit += abs(cost - opt) < 1e-6
assert hit >= 18, hit
print(f"continuous slacks: the optimum on {hit} of 20 mixed programs (18 required), none below it")

# defined integers: z_k = sum a y (some z_k's bounds tighter than the sum's range), an objective integer o = sum w z + sum d y
# carrying the only cost besides some y's, side rows; o and the priced z_k are substituted out, the optimum unchanged
rng = np.random.default_rng(12)
hit = tried = 0
for t in range(30):
    nb, nz = int(rng.integers(3, 6)), int(rng.integers(1, 3))
    n, o = nb + nz + 1, nb + nz
    lo, up, c, rows = np.zeros(n), np.ones(n), np.zeros(n), []
    for k in range(nz):
        ys = rng.choice(nb, int(rng.integers(2, 4)), replace=False); a = rng.integers(1, 4, len(ys)) * rng.choice([1, -1], len(ys))
        lo[nb + k], up[nb + k] = a[a < 0].sum() + rng.integers(0, 2), a[a > 0].sum()
        q = int(rng.choice([1, 2]))
        rows.append((np.r_[ys, nb + k], np.r_[a * q, -q].astype(float), "=", 0.0))
    w, d = rng.integers(1, 4, nz), rng.integers(-2, 3, nb)
    rows.append((np.r_[np.flatnonzero(d), nb + np.arange(nz), o], np.r_[-d[d != 0], -w, 1].astype(float), "=", 0.0))
    lo[o], up[o], c[o], c[:nb] = -40, 40, 1.0, rng.integers(-2, 3, nb) * (rng.random() < 0.5)
    cols = np.sort(rng.choice(nb + nz, 3, replace=False)); a = rng.integers(1, 4, 3).astype(float)
    rows.append((cols, a, ">=", float(rng.integers(1, 4))))
    pts = []   # every point: the y's enumerated, the z's and o as they define them, kept within their bounds
    for y in itertools.product((0, 1), repeat=nb):
        p = np.zeros(n); p[:nb] = y
        for k in range(nz):
            p[nb + k] = -(rows[k][1][:-1] @ p[rows[k][0][:-1]]) / rows[k][1][-1]
        p[o] = -(rows[nz][1][:-1] @ p[rows[nz][0][:-1]])
        if np.all(p >= lo) and np.all(p <= up):
            pts.append(p)
    opt = min((v for p in pts if (v := value(c, rows, p)) is not None), default=None)
    assert opt is None or _aggregate(c, rows, lo, up, np.zeros(n, np.uint8)) is not None, t
    cost, x, _ = uhps.binary_program(c, rows, bounds=(lo, up), num_steps=1_000_000, seed=t)
    if opt is None:
        assert cost is None, (t, cost)
        continue
    tried += 1
    assert cost is not None and np.all(x >= lo) and np.all(x <= up) and value(c, rows, x) == cost and cost >= opt, (t, cost, opt)
    hit += cost == opt
assert hit == tried, (hit, tried)
print(f"defined integers substituted out: the optimum on {hit} of {tried} feasible programs")
print("test_integer_program: all passed")
