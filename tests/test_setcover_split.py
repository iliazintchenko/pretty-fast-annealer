"""setcover()'s split and rate (round 81; the society's Loop seat; S/loop/r95/DESIGN_rate82s2.txt; cal82b, seat82, R81.38): with the
library's defaults SETCOVER_SPLIT (1, 4) and SETCOVER_RATE (130, 10), on a kernel _setcover_gate() admits the loop takes
num_steps * 1 // 4 and setcover_swap.c the rest, converted: hx = (num_steps - num_steps // 4) x 130 // 10 of its own counted units; the
gate's floor is asked of the exchange's own share, num_steps - num_steps // 4.
(T2) the defaults in force, gated on: setcover() equals the composition (5e65181's first half at N // 4, then pfa_setcover_swap from its
kernel cover with hx), cover for cover, its 13 stats setcover()'s own, and the swap's counted units (stats[8]) at least hx;
(T3) the floor window: an instance whose exchange share N - N // 4 reaches the floor while N - N // 2 does not is admitted at the
defaults (FLOORED unchanged) and refused at SETCOVER_SPLIT (1, 2) (FLOORED + 1, 5e65181's composition at the whole budget);
(T4) gated off (unequal costs; rows too long): the loop alone on the whole budget, cover for cover the same at the defaults and at
(1, 2) / (16, 10), and 5e65181's composition;
(T5) a run is a function of the seed and the budget.
(T1, the switch off, is tests/test_setcover.py and tests/test_setcover_swap.py, which set (1, 2) and (16, 10) first.)
No data. Its first line names the pfa package it imported.
Usage: test_setcover_split.py (the library on PYTHONPATH)."""
import ctypes
import os

import numpy as np

import pfa
from pfa import anneal
anneal.SETCOVER_PRESOLVE_FOLD = 0   # this file's compositions build the kernel with _setcover_presolve (no set folding), so it reads
                                    # setcover() with folding off; folding's own path is tests/test_setcover_fold83.py's

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))
rng = np.random.default_rng(8101)


def near_graph(n, m2, m3, wmax=1):
    """tests/test_setcover_swap.py's: m2 rows of two columns and m3 of three over n columns, every column in some row; costs 1..wmax"""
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
    return rows, A, rng.integers(1, wmax + 1, n).astype(np.int64)


def dense(m, n, dens, wmax=1):
    """tests/test_setcover_swap.py's: each row at least one column, each column in some row"""
    A = rng.random((m, n)) < dens
    for i in range(m):
        if not A[i].any():
            A[i, rng.integers(n)] = True
    for j in range(n):
        if not A[:, j].any():
            A[rng.integers(m), j] = True
    return [list(np.flatnonzero(A[i])) for i in range(m)], A, rng.integers(1, wmax + 1, n).astype(np.int64)


def incidence(rows, n):
    m = len(rows)
    ln = np.array([len(r) for r in rows])
    pairs = np.unique(np.repeat(np.arange(m), ln) * n + np.concatenate([np.asarray(r, dtype=np.int64) for r in rows]))
    return m, pairs // n, pairs % n


def kernel(rows, n, c):
    m, ri, cj = incidence(rows, n)
    return anneal._setcover_presolve(m, n, c, ri, cj)


def gated(rows, n, c):
    """the gate's first conditions (unit costs, short rows), at a share no floor refuses"""
    km, kn, kri, kcj, cols, fixed = kernel(rows, n, c)
    return km > 0 and anneal._setcover_gate(km, kn, len(kri), c[cols], 1 << 62)


def bound_of(K):
    return anneal._setcover_swap_setup(K[0], K[1], len(K[2]))


def nl_of(N):
    """the loop's share at num_steps N (anneal.py setcover(): nl)"""
    return int(N) * anneal.SETCOVER_SPLIT[0] // anneal.SETCOVER_SPLIT[1]


def hx_of(N):
    """the exchange's budget at num_steps N, in its own units (anneal.py setcover(): hx)"""
    return (int(N) - nl_of(N)) * anneal.SETCOVER_RATE[0] // anneal.SETCOVER_RATE[1]


def first_half(rows, n, c, N, seed, proof=None):
    """5e65181's setcover() lines at N units (tests/test_setcover_swap.py's, target 0): (cost, x as bool, the kernel, the kernel cover
    or None, the seed's draw); proof, a list when given, gets the loop's "proven optimal" flag (its stats[3])"""
    km, kn, kri, kcj, cols, fixed = kernel(rows, n, c)
    x = fixed.copy()
    K = (km, kn, kri, kcj, cols, fixed)
    if km == 0:
        return int(c[x].sum()), x, K, None, None
    kc = c[cols]
    off, lits, w, nv = anneal._setcover_clauses(km, kn, kri, kcj, kc)
    best, st = np.zeros(max(nv, 1), dtype=np.uint8), np.zeros(20)
    r = int(np.random.default_rng(seed).integers(1, 2**63))
    unit = int(kc[0])
    if np.all(kc == unit):
        cost = anneal._lib.pfa_maxsat_solve(nv, len(w), km, off, lits, None, int(N), 0.0, 0, r, 0, best, None, 0, st)
    else:
        sw = np.ascontiguousarray(kc, dtype=np.int64)
        cost = anneal._lib.pfa_maxsat_solve(nv, len(w), km, off, lits, sw.ctypes.data_as(ctypes.c_void_p), int(N), 0.0, 0, r, 0, best, None, 0, st)
    if proof is not None:
        proof.append(bool(st[3]))
    if cost < 0:
        return -1, x, K, None, r
    kx = best[:kn].astype(bool)
    x[cols[kx]] = True
    return int(c[x].sum()), x, K, kx, r


def swap(K, start, r, budget):
    """pfa_setcover_swap on the kernel K from start (bool over the kernel's columns, or None), target 0: (size, kernel cover, 13 stats)"""
    km, kn, kri, kcj, cols, fixed = K
    kb, st = np.zeros(kn, dtype=np.int32), np.zeros(13)
    s = None if start is None else np.ascontiguousarray(start, dtype=np.int32)
    size = anneal._lib.pfa_setcover_swap(km, kn, len(kri), np.ascontiguousarray(kri, dtype=np.int32), np.ascontiguousarray(kcj, dtype=np.int32),
                                         r, int(budget), 0, None if s is None else s.ctypes.data_as(ctypes.c_void_p), kb, st)
    return int(size), kb.astype(bool), st


def covers(A, x):
    return bool(A[:, np.asarray(x).astype(bool)].any(axis=1).all())


def same(got, cost, x):
    return got[0] == cost and np.array_equal(np.asarray(got[1]).astype(bool), np.asarray(x).astype(bool))


# the defaults
assert anneal.SETCOVER_SWAP == 1 and anneal.SETCOVER_SWAP_RHO == 2.75 and anneal.SETCOVER_SWAP_FLOOR == 2
assert tuple(anneal.SETCOVER_SPLIT) == (1, 4), f"SETCOVER_SPLIT is {anneal.SETCOVER_SPLIT}, not (1, 4)"
assert tuple(anneal.SETCOVER_RATE) == (130, 10), f"SETCOVER_RATE is {anneal.SETCOVER_RATE}, not (130, 10)"
anneal.SETCOVER_LOOPLESS_RHO = anneal.SETCOVER_SWAP_RHO   # round 82: these tests read edf464b's split and rate with no loopless band;
                                                          # tests/test_setcover_loopless.py reads the band
assert nl_of(10) == 2 and hx_of(10) == 104 and nl_of(2_000_000) == 500_000 and hx_of(2_000_000) == 19_500_000, \
    f"the shares: nl_of(10) {nl_of(10)}, hx_of(10) {hx_of(10)}, nl_of(2,000,000) {nl_of(2_000_000)}, hx_of(2,000,000) {hx_of(2_000_000)}"
print(f"the defaults: SETCOVER_SPLIT {tuple(anneal.SETCOVER_SPLIT)}, SETCOVER_RATE {tuple(anneal.SETCOVER_RATE)}; at 2,000,000 the loop "
      f"{nl_of(2_000_000)} and the exchange {hx_of(2_000_000)}")

# (T2) gated on, the defaults in force: the composition at N // 4 and hx, cover for cover
ond = [near_graph(600, 900, 100), near_graph(400, 500, 150), near_graph(2000, 2600, 300), near_graph(800, 1300, 60)]
ond = [(r, A, c) for r, A, c in ond if gated(r, A.shape[1], c)]
assert len(ond) >= 3, f"(T2) only {len(ond)} gated-on cases"
N = 9_000_001
t2_swapped, t2_proven = 0, 0
for t, (rows, A, c) in enumerate(ond):
    n = A.shape[1]
    assert N - nl_of(N) >= anneal.SETCOVER_SWAP_FLOOR * bound_of(kernel(rows, n, c)), f"(T2) case {t}: floored at {N}"
    s0, f0 = anneal.SETCOVER_SWAP_SKIPPED[0], anneal.SETCOVER_SWAP_FLOORED[0]
    anneal.SETCOVER_SWAP_LAST[0] = None
    got = pfa.setcover(rows, c, num_steps=N, seed=60 + t, columns=n)
    assert covers(A, got[1]) and got[0] == int(c[np.asarray(got[1]).astype(bool)].sum()), f"(T2) case {t}: not a cover at its cost"
    assert anneal.SETCOVER_SWAP_FLOORED[0] == f0, f"(T2) case {t}: floored"
    proof = []
    cost, x, K, kx, r = first_half(rows, n, c, nl_of(N), 60 + t, proof=proof)
    assert anneal.SETCOVER_SWAP_SKIPPED[0] - s0 == int(proof[0]), f"(T2) case {t}: the skip count is not the first half's proof"
    if proof[0]:
        t2_proven += 1
        assert same(got, cost, x), f"(T2) case {t}: proven optimal at N // 4 and not the first half's cover"
        continue
    size, kb, st = swap(K, kx if cost >= 0 else None, r, hx_of(N))
    y = K[5].copy()
    y[K[4][kb]] = True
    assert same(got, int(c[y].sum()), y), f"(T2) case {t}: not the composition at N // 4 and hx"
    assert anneal.SETCOVER_SWAP_LAST[0] == [float(v) for v in st], f"(T2) case {t}: setcover()'s stats are not the swap's"
    assert st[8] >= hx_of(N), f"(T2) case {t}: the swap counted {st[8]} units, under hx {hx_of(N)}"
    t2_swapped += 1
assert t2_swapped >= 1, f"(T2) no case reached the swap ({t2_proven} proven at N // 4)"
print(f"(T2) the defaults in force: the composition at N // 4 = {nl_of(N)} and hx = {hx_of(N)}, cover for cover, on {len(ond)} gated-on "
      f"instances; the swap ran on {t2_swapped} (its counted units at least hx), {t2_proven} proven at N // 4")

# (T3) the floor window: admitted at the defaults, refused at the old split
t3 = 0
for t, (rows, A, c) in enumerate(ond[:3]):
    n = A.shape[1]
    F = anneal.SETCOVER_SWAP_FLOOR * bound_of(kernel(rows, n, c))
    N3 = 2 * F - 2
    assert N3 - N3 // 2 < F <= N3 - nl_of(N3), f"(T3) case {t}: not a window case (F {F}, N {N3})"
    f0 = anneal.SETCOVER_SWAP_FLOORED[0]
    pfa.setcover(rows, c, num_steps=N3, seed=100 + t, columns=n)
    assert anneal.SETCOVER_SWAP_FLOORED[0] == f0, f"(T3) case {t}: refused at the defaults (share {N3 - nl_of(N3)}, floor {F})"
    anneal.SETCOVER_SPLIT = (1, 2)
    f0 = anneal.SETCOVER_SWAP_FLOORED[0]
    old = pfa.setcover(rows, c, num_steps=N3, seed=100 + t, columns=n)
    anneal.SETCOVER_SPLIT = (1, 4)
    assert anneal.SETCOVER_SWAP_FLOORED[0] == f0 + 1, f"(T3) case {t}: admitted at (1, 2) (half {N3 - N3 // 2}, floor {F})"
    cost, x = first_half(rows, n, c, N3, 100 + t)[:2]
    assert same(old, cost, x), f"(T3) case {t}: refused at (1, 2) and not 5e65181's composition at the whole budget"
    t3 += 1
print(f"(T3) the floor window: {t3} instances at N = 2 x floor - 2 admitted at the defaults and refused at (1, 2)")

# (T4) gated off: the defaults never reach the loop-only path
offc = [near_graph(600, 900, 100, 5), dense(300, 600, 0.01), dense(2000, 3000, 0.002), near_graph(300, 100, 400), dense(400, 300, 0.012)]
offc = [(r, A, c) for r, A, c in offc if not gated(r, A.shape[1], c)]
assert len(offc) >= 3, f"(T4) only {len(offc)} gated-off cases"
for t, (rows, A, c) in enumerate(offc):
    n = A.shape[1]
    got = pfa.setcover(rows, c, num_steps=6_000_000, seed=40 + t, columns=n)
    anneal.SETCOVER_SPLIT, anneal.SETCOVER_RATE = (1, 2), (16, 10)
    old = pfa.setcover(rows, c, num_steps=6_000_000, seed=40 + t, columns=n)
    anneal.SETCOVER_SPLIT, anneal.SETCOVER_RATE = (1, 4), (130, 10)
    cost, x = first_half(rows, n, c, 6_000_000, 40 + t)[:2]
    assert same(got, cost, x) and same(old, cost, x), f"(T4) case {t}: gated off and not the same loop-only run"
print(f"(T4) gated off (unequal costs; rows too long): the same loop-only run at the defaults and at (1, 2) / (16, 10), 5e65181's "
      f"composition, on {len(offc)} instances")

# (T5) a function of the seed and the budget
rows, A, c = ond[0]
r1 = pfa.setcover(rows, c, num_steps=4_000_000, seed=5, columns=A.shape[1])
r2 = pfa.setcover(rows, c, num_steps=4_000_000, seed=5, columns=A.shape[1])
assert r1[0] == r2[0] and np.array_equal(r1[1], r2[1]), "(T5) the same seed and budget gave different covers"
print("(T5) the same seed and budget, the same cover")
print("ok: every test passed")
