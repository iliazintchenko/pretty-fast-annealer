"""setcover()'s no-loop band (round 82; the society's Tour seat; S/tour/r91/PRE_lds83.txt, READ_dsr82.txt; R81.51): on a kernel whose
columns all cost the same and whose entries per row lie above SETCOVER_SWAP_RHO (2.75) and at most SETCOVER_LOOPLESS_RHO (4.0), no loop
runs; setcover_swap.c gets no start, builds its own greedy and is given the whole budget, num_steps * SETCOVER_RATE[0] //
SETCOVER_RATE[1] of its own counted units; the gate's floor is asked of that whole budget.
(L1) the band's edges, from the kernel alone: 11 entries on 4 rows (2.75) out, 12 (3.0) in, 16 (4.0) in, 17 out; unequal costs out;
SETCOVER_SWAP = 0 out; no rows out; with SETCOVER_LOOPLESS_RHO = SETCOVER_SWAP_RHO the band is empty;
(L2) on the band, the defaults in force: setcover() equals the composition (pfa_setcover_swap on the kernel with no start, at
N x 130 // 10), cover for cover, its 13 stats setcover()'s own, stats[9] -1 (no start), the swap's counted units at least the budget,
and the native loop never called;
(L3) the switch-off: with SETCOVER_LOOPLESS_RHO = 2.75 a band kernel runs the loop alone on the whole budget (5e65181's composition),
as edf464b refuses it; and on kernels at or under 2.75 the run is the same at 4.0 and at 2.75;
(L4) the floor on the band: a budget under SETCOVER_SWAP_FLOOR times the exchange's set-up is refused (FLOORED + 1) and runs the loop
alone, as edf464b does;
(L5) a run on the band is a function of the seed and the budget.
No data. Its first line names the pfa package it imported.
Usage: test_setcover_loopless.py (the library on PYTHONPATH)."""
import ctypes
import os

import numpy as np

import pfa
from pfa import anneal
anneal.SETCOVER_PRESOLVE_FOLD = 0   # this file's compositions build the kernel with _setcover_presolve (no set folding), so it reads
                                    # setcover() with folding off; folding's own path is tests/test_setcover_fold83.py's

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))
rng = np.random.default_rng(8201)


def near_graph(n, m2, m3):
    """tests/test_setcover_split.py's, unit costs: m2 rows of two columns and m3 of three over n columns, every column in some row"""
    rows = [sorted(rng.choice(n, 2, replace=False).tolist()) for _ in range(m2)]
    rows += [sorted(rng.choice(n, 3, replace=False).tolist()) for _ in range(m3)]
    hit = np.zeros(n, dtype=bool)
    for r in rows:
        hit[r] = True
    for j in np.flatnonzero(~hit):
        rows.append(sorted({int(j), int(rng.integers(n))}))
    A = np.zeros((len(rows), n), dtype=bool)
    for i, r in enumerate(rows):
        A[i, r] = True
    return rows, A, np.ones(n, dtype=np.int64)


def dense(m, n, dens):
    """tests/test_setcover_split.py's, unit costs: each row at least one column, each column in some row"""
    A = rng.random((m, n)) < dens
    for i in range(m):
        if not A[i].any():
            A[i, rng.integers(n)] = True
    for j in range(n):
        if not A[:, j].any():
            A[rng.integers(m), j] = True
    return [list(np.flatnonzero(A[i])) for i in range(m)], A, np.ones(n, dtype=np.int64)


def planted(m, n, seed):
    """dsr82's fx kernel when (3000, 800, 81): m rows of 3 or 4 columns drawn from n, unit costs, from its own generator"""
    g = np.random.default_rng(seed)
    rows = [sorted(g.choice(n, size=int(g.integers(3, 5)), replace=False).tolist()) for _ in range(m)]
    A = np.zeros((m, n), dtype=bool)
    for i, r in enumerate(rows):
        A[i, r] = True
    return rows, A, np.ones(n, dtype=np.int64)


def kernel(rows, n, c):
    m = len(rows)
    ln = np.array([len(r) for r in rows])
    pairs = np.unique(np.repeat(np.arange(m), ln) * n + np.concatenate([np.asarray(r, dtype=np.int64) for r in rows]))
    return anneal._setcover_presolve(m, n, c, pairs // n, pairs % n)


def band(rows, n, c):
    K = kernel(rows, n, c)
    return K[0] > 0 and anneal._setcover_loopless(K[0], len(K[2]), c[K[4]])


def rho_of(rows, n, c):
    K = kernel(rows, n, c)
    return len(K[2]) / K[0] if K[0] else float("nan")


def first_half(rows, n, c, N, seed):
    """5e65181's setcover() lines at N units, unit costs, target 0: (cost, x as bool)"""
    km, kn, kri, kcj, cols, fixed = kernel(rows, n, c)
    x = fixed.copy()
    if km == 0:
        return int(c[x].sum()), x
    off, lits, w, nv = anneal._setcover_clauses(km, kn, kri, kcj, c[cols])
    best, st = np.zeros(max(nv, 1), dtype=np.uint8), np.zeros(20)
    r = int(np.random.default_rng(seed).integers(1, 2**63))
    cost = anneal._lib.pfa_maxsat_solve(nv, len(w), km, off, lits, None, int(N), 0.0, 0, r, 0, best, None, 0, st)
    if cost < 0:
        return -1, x
    x[cols[best[:kn].astype(bool)]] = True
    return int(c[x].sum()), x


def noloop(rows, n, c, N, seed):
    """the band's composition: pfa_setcover_swap on the kernel with no start, at N x RATE, target 0: (cost, x as bool, 13 stats)"""
    km, kn, kri, kcj, cols, fixed = kernel(rows, n, c)
    r = int(np.random.default_rng(seed).integers(1, 2**63))
    hx = int(N) * anneal.SETCOVER_RATE[0] // anneal.SETCOVER_RATE[1]
    kb, st = np.zeros(kn, dtype=np.int32), np.zeros(13)
    size = anneal._lib.pfa_setcover_swap(km, kn, len(kri), np.ascontiguousarray(kri, dtype=np.int32), np.ascontiguousarray(kcj, dtype=np.int32),
                                         r, hx, 0, None, kb, st)
    assert size >= 0, "a kernel row with no column"
    x = fixed.copy()
    x[cols[kb.astype(bool)]] = True
    return int(c[x].sum()), x, st


def same(got, cost, x):
    return got[0] == cost and np.array_equal(np.asarray(got[1]).astype(bool), np.asarray(x).astype(bool))


def covers(A, x):
    return bool(A[:, np.asarray(x).astype(bool)].any(axis=1).all())


class Counted:
    """anneal._lib with its loop counted: the native loop's calls, every other name the library's own"""
    def __init__(self, real):
        self.real, self.loops = real, 0

    def __getattr__(self, name):
        return getattr(self.real, name)

    def pfa_maxsat_solve(self, *a):
        self.loops += 1
        return self.real.pfa_maxsat_solve(*a)


def counted(f):
    """f() with anneal._lib counted: (its result, the native loop's calls)"""
    real = anneal._lib
    anneal._lib = Counted(real)
    try:
        out = f()
        return out, anneal._lib.loops
    finally:
        anneal._lib = real


# the defaults
assert anneal.SETCOVER_SWAP == 1 and anneal.SETCOVER_SWAP_RHO == 2.75 and anneal.SETCOVER_SWAP_FLOOR == 2
assert anneal.SETCOVER_LOOPLESS_RHO == 4.0, f"SETCOVER_LOOPLESS_RHO is {anneal.SETCOVER_LOOPLESS_RHO}, not 4.0"
assert tuple(anneal.SETCOVER_SPLIT) == (1, 4) and tuple(anneal.SETCOVER_RATE) == (130, 10)

# (L1) the band's edges, from the kernel alone
u = np.ones(4, dtype=np.int64)
assert not anneal._setcover_loopless(4, 11, u), "(L1) 2.75 entries a row in the band"
assert anneal._setcover_loopless(4, 12, u) and anneal._setcover_loopless(4, 16, u), "(L1) 3.0 or 4.0 entries a row not in the band"
assert not anneal._setcover_loopless(4, 17, u), "(L1) 4.25 entries a row in the band"
assert not anneal._setcover_loopless(4, 12, np.array([1, 1, 2, 1])), "(L1) unequal costs in the band"
assert anneal._setcover_loopless(4, 12, 3 * u), "(L1) equal costs other than 1 not in the band"
assert not anneal._setcover_loopless(0, 0, u[:0]), "(L1) no rows in the band"
anneal.SETCOVER_SWAP = 0
assert not anneal._setcover_loopless(4, 12, u), "(L1) the band with SETCOVER_SWAP = 0"
anneal.SETCOVER_SWAP = 1
anneal.SETCOVER_LOOPLESS_RHO = anneal.SETCOVER_SWAP_RHO
assert not any(anneal._setcover_loopless(4, k, u) for k in range(0, 40)), "(L1) the band not empty at SETCOVER_LOOPLESS_RHO = 2.75"
anneal.SETCOVER_LOOPLESS_RHO = 4.0
assert not anneal._setcover_gate(4, 4, 12, u, 1 << 62) and not anneal._setcover_gate(4, 4, 16, u, 1 << 62), \
    "(L1) the gate admits a band kernel: the gate must stay edf464b's"
b = anneal._setcover_swap_setup(4, 4, 12)
f0 = anneal.SETCOVER_SWAP_FLOORED[0]
assert anneal._setcover_floor(4, 4, 12, 2 * b) and anneal.SETCOVER_SWAP_FLOORED[0] == f0, "(L1) the band's floor refused its own threshold"
assert not anneal._setcover_floor(4, 4, 12, 2 * b - 1) and anneal.SETCOVER_SWAP_FLOORED[0] == f0 + 1, "(L1) the band's floor admitted under it"
print("(L1) the band: (2.75, 4.0] entries a row on an equal-cost kernel; empty at SETCOVER_LOOPLESS_RHO = 2.75")

# instances in the band, and at or under 2.75, chosen by their kernels
cands = [planted(3000, 800, 81), planted(2000, 600, 82), near_graph(300, 100, 400), near_graph(500, 60, 700), dense(400, 300, 0.012),
         dense(600, 400, 0.009)]
inb = [(r, A, c) for r, A, c in cands if band(r, A.shape[1], c)]
assert len(inb) >= 2, f"(L2) only {len(inb)} band instances; their kernels' entries a row {[round(rho_of(r, A.shape[1], c), 3) for r, A, c in cands]}"
low = [near_graph(600, 900, 100), near_graph(400, 500, 150), near_graph(800, 1300, 60)]
low = [(r, A, c) for r, A, c in low if not band(r, A.shape[1], c) and rho_of(r, A.shape[1], c) <= 2.75]
assert len(low) >= 2, f"(L3) only {len(low)} instances at or under 2.75"
print(f"the band instances' kernels: {[round(rho_of(r, A.shape[1], c), 3) for r, A, c in inb]} entries a row; at or under 2.75: "
      f"{[round(rho_of(r, A.shape[1], c), 3) for r, A, c in low]}")

# (L2) on the band, the defaults in force: the composition, no loop called
N = 9_000_001
for t, (rows, A, c) in enumerate(inb):
    n = A.shape[1]
    K = kernel(rows, n, c)
    assert N >= anneal.SETCOVER_SWAP_FLOOR * anneal._setcover_swap_setup(K[0], K[1], len(K[2])), f"(L2) case {t}: floored at {N}"
    anneal.SETCOVER_SWAP_LAST[0] = None
    f0 = anneal.SETCOVER_SWAP_FLOORED[0]
    got, loops = counted(lambda: pfa.setcover(rows, c, num_steps=N, seed=70 + t, columns=n))
    assert loops == 0, f"(L2) case {t}: the native loop was called {loops} times on the band"
    assert anneal.SETCOVER_SWAP_FLOORED[0] == f0, f"(L2) case {t}: floored"
    assert covers(A, got[1]) and got[0] == int(c[np.asarray(got[1]).astype(bool)].sum()), f"(L2) case {t}: not a cover at its cost"
    cost, x, st = noloop(rows, n, c, N, 70 + t)
    assert same(got, cost, x), f"(L2) case {t}: not the composition (no start, N x 130 // 10)"
    assert anneal.SETCOVER_SWAP_LAST[0] == [float(v) for v in st], f"(L2) case {t}: setcover()'s stats are not the swap's"
    assert st[9] == -1 and st[3] > 0, f"(L2) case {t}: a start was given (stats[9] {st[9]}) or no greedy built (stats[3] {st[3]})"
    assert st[8] >= N * 130 // 10, f"(L2) case {t}: the swap counted {st[8]} units, under {N * 130 // 10}"
print(f"(L2) the band at the defaults: the swap alone from its own greedy at N x 130 // 10, cover for cover, no loop called, on {len(inb)} "
      f"instances")

# (L3) the switch-off: 2.75 gives edf464b's run; the loop band is untouched by the band
for t, (rows, A, c) in enumerate(inb):
    n = A.shape[1]
    anneal.SETCOVER_LOOPLESS_RHO = 2.75
    got, loops = counted(lambda: pfa.setcover(rows, c, num_steps=6_000_000, seed=40 + t, columns=n))
    anneal.SETCOVER_LOOPLESS_RHO = 4.0
    cost, x = first_half(rows, n, c, 6_000_000, 40 + t)
    assert loops == 1 and same(got, cost, x), f"(L3) case {t}: at 2.75 a band kernel did not run the loop alone"
for t, (rows, A, c) in enumerate(low):
    n = A.shape[1]
    a = pfa.setcover(rows, c, num_steps=9_000_001, seed=50 + t, columns=n)
    anneal.SETCOVER_LOOPLESS_RHO = 2.75
    b = pfa.setcover(rows, c, num_steps=9_000_001, seed=50 + t, columns=n)
    anneal.SETCOVER_LOOPLESS_RHO = 4.0
    assert same(a, b[0], b[1]), f"(L3) case {t}: a kernel at or under 2.75 changed with the band"
print(f"(L3) the switch-off: at 2.75 the band's {len(inb)} instances run the loop alone; {len(low)} instances at or under 2.75 the same "
      f"either way")

# (L4) the floor on the band: under it, refused and the loop alone
rows, A, c = inb[0]
n = A.shape[1]
K = kernel(rows, n, c)
F = anneal.SETCOVER_SWAP_FLOOR * anneal._setcover_swap_setup(K[0], K[1], len(K[2]))
f0 = anneal.SETCOVER_SWAP_FLOORED[0]
got, loops = counted(lambda: pfa.setcover(rows, c, num_steps=F - 1, seed=9, columns=n))
cost, x = first_half(rows, n, c, F - 1, 9)
assert anneal.SETCOVER_SWAP_FLOORED[0] == f0 + 1 and loops == 1 and same(got, cost, x), \
    f"(L4) under the floor ({F - 1} < {F}): FLOORED {anneal.SETCOVER_SWAP_FLOORED[0] - f0}, loops {loops}, or not the loop alone"
f0 = anneal.SETCOVER_SWAP_FLOORED[0]
got, loops = counted(lambda: pfa.setcover(rows, c, num_steps=F, seed=9, columns=n))
assert anneal.SETCOVER_SWAP_FLOORED[0] == f0 and loops == 0, f"(L4) at the floor ({F}): refused, or the loop called"
print(f"(L4) the floor on the band: refused at {F - 1}, admitted at {F} with no loop")

# (L5) a function of the seed and the budget
r1 = pfa.setcover(rows, c, num_steps=4_000_000, seed=5, columns=n)
r2 = pfa.setcover(rows, c, num_steps=4_000_000, seed=5, columns=n)
assert r1[0] == r2[0] and np.array_equal(r1[1], r2[1]), "(L5) the same seed and budget gave different covers"
print("(L5) the same seed and budget, the same cover")
print("ok: every test passed")
