"""setcover()'s second half (rounds 76-80; the society's Loop seat; S/loop/r89/DESIGN_frz76.txt, S/loop/r92/DESIGN_commit79.txt,
S/loop/r92/PRE_floor79.txt; round 80: S/loop/r93/PRE_line80c.txt, lib80c; S/loop/r94/DESIGN_cand80b.txt, R80.8): on a kernel
_setcover_gate() admits (every column's cost equal, at most SETCOVER_SWAP_RHO entries per row, and a second half num_steps -
num_steps // 2 of at least SETCOVER_SWAP_FLOOR times the exchange's set-up, _setcover_swap_setup: the admission of 2786199b), the loop
takes num_steps // 2 and setcover_swap.c (Root's joint pair move) the rest, converted: hx = (num_steps - num_steps // 2) x
SETCOVER_RATE[0] // SETCOVER_RATE[1] of its own counted units (16 / 10, a ratio of two constants of the code), from the loop's
cover, with weights on rows bumped as Root's hitting-set search bumps them.
(A) the gate: at and around the entries threshold, on costs, at and around the floor (FLOORED moves only when the floor refuses), and
SETCOVER_SWAP = 0; SETCOVER_RATE is (16, 10);
(B) SETCOVER_SWAP = 0: setcover() equal to the composition of 5e65181's setcover() (the presolve, _setcover_clauses,
pfa_maxsat_solve at num_steps), cover for cover, on gated-on and gated-off instances;
(C) SETCOVER_SWAP = 1 on gated-off instances (rows too long; costs unequal): the same composition, cover for cover;
(D) gated on: a cover at its own cost, never above the first half's cover, and equal to the composition with the swap (the first half
at num_steps // 2, then pfa_setcover_swap from its kernel cover with hx), cover for cover, its 13 stats setcover()'s own; where the
floor refuses, 5e65181's composition at the whole budget; the bump ran on some run;
(E) gated on, small instances: a cover, never below the optimum by enumeration;
(F) a run is a function of the seed and the budget;
(G) target: a cover within it; when the first half meets it, the first half's cover;
(H) pfa_setcover_swap alone: budget 0 returns the completed start; never above its start; always a cover; the count reaches the budget
unless the run stopped at a cover of the target's size or of one column; its set-up stat (stats[12]) at least _setcover_swap_setup's
bound, and from a covering start at most SETCOVER_SWAP_FLOOR times it;
(I) the floor: a second half one unit under the floor is refused (FLOORED moves) and the run is 5e65181's composition at the whole
budget, cover for cover; at one and a half floors it is admitted and takes a step (or the first half proved its cover); THE CONTROL:
with SETCOVER_SWAP_FLOOR = 1 a half between one and two times the bound is admitted, and the run differs from 5e65181's on at least
one instance;
(J) THE FLOOR-ONLY BAND REFUSED (round 80, R80.8): a loop half under the floor whose converted half hx would reach it (the band cand80
admitted and eqlib80c read dearer on 6 of 6) is refused (FLOORED moves) and the run is 5e65181's composition at the whole budget, cover
for cover: admission is 2786199b's, and only an admitted exchange gets hx.
No data. Its first line names the pfa package it imported.
Usage: test_setcover_swap.py (the library on PYTHONPATH)."""
import ctypes
import os

import numpy as np

import pfa
from pfa import anneal
anneal.SETCOVER_PRESOLVE_FOLD = 0   # this file's compositions build the kernel with _setcover_presolve (no set folding), so it reads
                                    # setcover() with folding off; folding's own path is tests/test_setcover_fold83.py's

anneal.SETCOVER_SPLIT, anneal.SETCOVER_RATE = (1, 2), (16, 10)   # round 81: these tests read setcover() with 6951fa0's split and rate
                                                                 # (the switch off); tests/test_setcover_split.py reads the defaults
anneal.SETCOVER_LOOPLESS_RHO = anneal.SETCOVER_SWAP_RHO   # round 82: and no loopless band (tests/test_setcover_loopless.py reads it)

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))
rng = np.random.default_rng(7601)
BIG = 1 << 62   # a second half no floor refuses


def near_graph(n, m2, m3, wmax=1):
    """m2 rows of two columns and m3 of three over n columns (random, distinct within a row), every column in some row; costs
    1..wmax. Returns (rows, the 0/1 incidence, costs)."""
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
    """test_setcover.py's instance(): each row at least one column, each column in some row"""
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
    """the gate's first conditions (unit costs, short rows), at a budget no floor refuses"""
    km, kn, kri, kcj, cols, fixed = kernel(rows, n, c)
    return km > 0 and anneal._setcover_gate(km, kn, len(kri), c[cols], BIG)


def bound_of(K):
    return anneal._setcover_swap_setup(K[0], K[1], len(K[2]))


def hx_of(N):
    """round 80: the second half setcover() gives an admitted swap at num_steps N, in the exchange's units (anneal.py 2578); the gate is
    asked with N - N // 2 (R80.8)"""
    return (int(N) - int(N) // 2) * anneal.SETCOVER_RATE[0] // anneal.SETCOVER_RATE[1]


def optimum(A, c):
    m, n = A.shape
    masks = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(np.int64)
    ok = (masks @ A.T.astype(np.int64) > 0).all(axis=1)
    return int((masks[ok] @ c).min()) if ok.any() else None


def first_half(rows, n, c, N, seed, target=0, proof=None):
    """5e65181's setcover() lines at N units: (cost, x as bool, the kernel, the kernel cover or None, the seed's draw, kt, unit);
    proof, a list when given, gets the loop's "proven optimal" flag (its stats[3])"""
    km, kn, kri, kcj, cols, fixed = kernel(rows, n, c)
    x = fixed.copy()
    K = (km, kn, kri, kcj, cols, fixed)
    if km == 0:
        return int(c[x].sum()), x, K, None, None, 0, 1
    kc = c[cols]
    off, lits, w, nv = anneal._setcover_clauses(km, kn, kri, kcj, kc)
    best, st = np.zeros(max(nv, 1), dtype=np.uint8), np.zeros(20)
    r = int(np.random.default_rng(seed).integers(1, 2**63))
    kt = max(int(target) - int(c[fixed].sum()), 0)
    unit = int(kc[0])
    if np.all(kc == unit):
        cost = anneal._lib.pfa_maxsat_solve(nv, len(w), km, off, lits, None, int(N), 0.0, kt // unit, r, 0, best, None, 0, st)
    else:
        sw = np.ascontiguousarray(kc, dtype=np.int64)
        cost = anneal._lib.pfa_maxsat_solve(nv, len(w), km, off, lits, sw.ctypes.data_as(ctypes.c_void_p), int(N), 0.0, kt, r, 0, best, None, 0, st)
    if proof is not None:
        proof.append(bool(st[3]))
    if cost < 0:
        return -1, x, K, None, r, kt, unit
    kx = best[:kn].astype(bool)
    x[cols[kx]] = True
    return int(c[x].sum()), x, K, kx, r, kt, unit


def swap(K, start, r, budget, target=0):
    """pfa_setcover_swap on the kernel K from start (bool over the kernel's columns, or None): (size, kernel cover, its 13 stats)"""
    km, kn, kri, kcj, cols, fixed = K
    kb, st = np.zeros(kn, dtype=np.int32), np.zeros(13)
    s = None if start is None else np.ascontiguousarray(start, dtype=np.int32)
    size = anneal._lib.pfa_setcover_swap(km, kn, len(kri), np.ascontiguousarray(kri, dtype=np.int32), np.ascontiguousarray(kcj, dtype=np.int32),
                                         r, int(budget), int(target), None if s is None else s.ctypes.data_as(ctypes.c_void_p), kb, st)
    return int(size), kb.astype(bool), st


def covers(A, x):
    return bool(A[:, np.asarray(x).astype(bool)].any(axis=1).all())


def same(got, cost, x):
    return got[0] == cost and np.array_equal(np.asarray(got[1]).astype(bool), np.asarray(x).astype(bool))


# (A) the gate
assert anneal.SETCOVER_SWAP == 1 and anneal.SETCOVER_SWAP_RHO == 2.75 and anneal.SETCOVER_SWAP_FLOOR == 2
assert not hasattr(anneal, "SETCOVER_SWAP_UNIT"), "(A) a fitted unit in the library"
assert tuple(anneal.SETCOVER_RATE) == (16, 10), f"(A) SETCOVER_RATE is {anneal.SETCOVER_RATE}, not (16, 10)"
assert hx_of(10) == 8 and hx_of(11) == 9 and hx_of(2_000_000) == 1_600_000, \
    f"(A) the converted half: hx_of(10) {hx_of(10)}, hx_of(11) {hx_of(11)}, hx_of(2,000,000) {hx_of(2_000_000)}"
u = np.ones(4, dtype=np.int64)
assert anneal._setcover_gate(4, 4, 11, u, BIG) and not anneal._setcover_gate(4, 4, 12, u, BIG)        # 11 / 4 = 2.75 on; 12 / 4 = 3 off
assert anneal._setcover_gate(400, 4, 1100, u, BIG) and not anneal._setcover_gate(400, 4, 1101, u, BIG)
assert not anneal._setcover_gate(4, 4, 8, np.array([1, 1, 2, 1]), BIG) and anneal._setcover_gate(4, 4, 8, 3 * u, BIG)
assert not anneal._setcover_gate(0, 0, 0, u, BIG)
b = anneal._setcover_swap_setup(4, 4, 8)
assert b == 101 * 8 + 11 * 4 + 28 * 4
f0 = anneal.SETCOVER_SWAP_FLOORED[0]
assert anneal._setcover_gate(4, 4, 8, u, 2 * b) and anneal.SETCOVER_SWAP_FLOORED[0] == f0, "(A) the floor refused its own threshold"
assert not anneal._setcover_gate(4, 4, 8, u, 2 * b - 1) and anneal.SETCOVER_SWAP_FLOORED[0] == f0 + 1, "(A) the floor admitted under it"
assert not anneal._setcover_gate(4, 4, 12, u, 1) and anneal.SETCOVER_SWAP_FLOORED[0] == f0 + 1, "(A) FLOORED moved on a kernel the rows refuse"
anneal.SETCOVER_SWAP = 0
assert not anneal._setcover_gate(4, 4, 8, u, BIG)
anneal.SETCOVER_SWAP = 1
print("(A) the gate: on at 2.75 entries a row, off above it, off on unequal costs, on at the floor and off one unit under it "
      f"(FLOORED counts that alone), off with SETCOVER_SWAP = 0; SETCOVER_RATE {tuple(anneal.SETCOVER_RATE)}, hx_of(2,000,000) "
      f"{hx_of(2_000_000)}")

# (B) SETCOVER_SWAP = 0: 5e65181's setcover() everywhere
cases = [near_graph(600, 900, 100), near_graph(400, 500, 150), near_graph(600, 900, 100, 5), dense(300, 600, 0.01), dense(200, 300, 0.02, 9)]
on = sum(gated(r, A.shape[1], c) for r, A, c in cases)
assert on >= 2, f"(B) only {on} of the cases are gated on: the comparison is vacuous"
anneal.SETCOVER_SWAP = 0
for t, (rows, A, c) in enumerate(cases):
    n = A.shape[1]
    got = pfa.setcover(rows, c, num_steps=6_000_000, seed=20 + t, columns=n)
    cost, x = first_half(rows, n, c, 6_000_000, 20 + t)[:2]
    assert same(got, cost, x), f"(B) case {t}: not 5e65181's setcover()"
anneal.SETCOVER_SWAP = 1
print(f"(B) SETCOVER_SWAP = 0: 5e65181's composition, cover for cover, on {len(cases)} instances ({on} of them gated on)")

# (C) gated off: 5e65181's setcover()
offc = [near_graph(600, 900, 100, 5), dense(300, 600, 0.01), dense(2000, 3000, 0.002), near_graph(300, 100, 400), dense(400, 300, 0.012)]
offc = [(r, A, c) for r, A, c in offc if not gated(r, A.shape[1], c)]
assert len(offc) >= 3, f"(C) only {len(offc)} gated-off cases"
for t, (rows, A, c) in enumerate(offc):
    n = A.shape[1]
    got = pfa.setcover(rows, c, num_steps=6_000_000, seed=40 + t, columns=n)
    cost, x = first_half(rows, n, c, 6_000_000, 40 + t)[:2]
    assert same(got, cost, x), f"(C) case {t}: gated off and not 5e65181's setcover()"
print(f"(C) gated off (unequal costs; rows too long): 5e65181's composition, cover for cover, on {len(offc)} instances")

# (D) gated on: a cover, never above the first half, equal to the composition with the swap; under the floor, 5e65181's run
ond = [near_graph(600, 900, 100), near_graph(400, 500, 150), near_graph(2000, 2600, 300), near_graph(150, 200, 40), near_graph(800, 1300, 60)]
ond = [(r, A, c) for r, A, c in ond if gated(r, A.shape[1], c)]
assert len(ond) >= 3, f"(D) only {len(ond)} gated-on cases"
d_runs, d_skips, d_floor, d_bumped = 0, 0, 0, 0
for t, (rows, A, c) in enumerate(ond):
    n = A.shape[1]
    for N in (2_000_000, 9_000_001):
        admitted = N - N // 2 >= anneal.SETCOVER_SWAP_FLOOR * bound_of(kernel(rows, n, c))   # R80.8: admission on the unconverted half
        s0, f0 = anneal.SETCOVER_SWAP_SKIPPED[0], anneal.SETCOVER_SWAP_FLOORED[0]
        anneal.SETCOVER_SWAP_LAST[0] = None
        got = pfa.setcover(rows, c, num_steps=N, seed=60 + t, columns=n)
        assert covers(A, got[1]) and got[0] == int(c[np.asarray(got[1]).astype(bool)].sum()), f"(D) case {t}: not a cover at its cost"
        assert anneal.SETCOVER_SWAP_FLOORED[0] - f0 == int(not admitted), f"(D) case {t}: FLOORED is not the floor's answer"
        if not admitted:   # the floor refused: the loop took the whole budget
            d_floor += 1
            cost, x = first_half(rows, n, c, N, 60 + t)[:2]
            assert same(got, cost, x), f"(D) case {t}: floored and not 5e65181's setcover()"
            continue
        proof = []
        cost, x, K, kx, r, kt, unit = first_half(rows, n, c, N // 2, 60 + t, proof=proof)
        d_runs += 1
        d_skips += anneal.SETCOVER_SWAP_SKIPPED[0] - s0
        assert anneal.SETCOVER_SWAP_SKIPPED[0] - s0 == int(proof[0]), f"(D) case {t}: the skip count is not the first half's proof"
        assert cost < 0 or got[0] <= cost, f"(D) case {t}: {got[0]} above the first half's {cost}"
        if proof[0]:   # the first half proved its cover optimal: no second half, the first half's cover
            assert same(got, cost, x), f"(D) case {t}: proven optimal at the half and not the first half's cover"
            continue
        size, kb, st = swap(K, kx if cost >= 0 else None, r, hx_of(N))   # round 80: the swap's budget is hx, as setcover() gives it
        y = K[5].copy(); y[K[4][kb]] = True
        assert same(got, int(c[y].sum()), y), f"(D) case {t}: not the composition with the swap"
        assert anneal.SETCOVER_SWAP_LAST[0] == [float(v) for v in st], f"(D) case {t}: setcover()'s stats are not the swap's"
        d_bumped += st[11] > 0
assert d_bumped >= 1, "(D) no second half bumped a row's weight"
print(f"(D) gated on: a cover at its cost, never above the first half, the composition with the swap (or the first half's cover where it "
      f"was proven optimal), on {len(ond)} instances x 2 budgets; SKIPPED (proven at the half) {d_skips} of {d_runs} runs; floored {d_floor} "
      f"(5e65181's run); the bump ran in {d_bumped}")

# (E) small gated-on instances: never below the optimum
seen = 0
e_s0 = anneal.SETCOVER_SWAP_SKIPPED[0]
for t in range(3000):
    if seen >= 60:
        break
    n = int(rng.integers(4, 13))
    rows, A, c = near_graph(n, int(rng.integers(n // 2, 2 * n)), int(rng.integers(0, n // 2 + 1)))
    if not gated(rows, n, c):
        continue
    seen += 1
    cost, x = pfa.setcover(rows, c, num_steps=400_000, seed=t, columns=n)
    assert covers(A, x) and cost == int(c[np.asarray(x).astype(bool)].sum()), f"(E) case {t}: not a cover at its cost"
    assert cost >= optimum(A, c), f"(E) case {t}: {cost} below the optimum {optimum(A, c)}"
assert seen >= 30, f"(E) only {seen} small instances gated on"
print(f"(E) {seen} small gated-on instances: covers, never below the optimum; SKIPPED (proven at the half) "
      f"{anneal.SETCOVER_SWAP_SKIPPED[0] - e_s0} of {seen} runs")

# (F) a function of the seed and the budget
rows, A, c = ond[0]
r1 = pfa.setcover(rows, c, num_steps=4_000_000, seed=5, columns=A.shape[1])
r2 = pfa.setcover(rows, c, num_steps=4_000_000, seed=5, columns=A.shape[1])
assert r1[0] == r2[0] and np.array_equal(r1[1], r2[1]), "(F) the same seed and budget gave different covers"
print("(F) the same seed and budget, the same cover")

# (G) target
rows, A, c = ond[-1]
n = A.shape[1]
assert 4_000_000 - 2_000_000 >= anneal.SETCOVER_SWAP_FLOOR * bound_of(kernel(rows, n, c)), \
    f"(G) the instance is floored at 4,000,000 (half 2,000,000 against the floor {anneal.SETCOVER_SWAP_FLOOR * bound_of(kernel(rows, n, c))})"
full = pfa.setcover(rows, c, num_steps=4_000_000, seed=1, columns=n)[0]
for tg in (full + 40, full, max(full - 3, 1)):
    cost, x = pfa.setcover(rows, c, num_steps=4_000_000, seed=1, columns=n, target=tg)
    assert covers(A, x), f"(G) target {tg}: not a cover"
    h = first_half(rows, n, c, 2_000_000, 1, target=tg)
    if 0 <= h[0] <= tg:
        assert same((cost, x), h[0], h[1]), f"(G) target {tg}: the first half met it and was not returned"
    else:
        assert h[0] < 0 or cost <= h[0], f"(G) target {tg}: above the first half"
print("(G) target: a cover; the first half's cover when it meets the target")

# (H) the swap alone
rows, A, c = ond[1]
n = A.shape[1]
K = kernel(rows, n, c)
km, kn = K[0], K[1]
bnd = bound_of(K)
KA = np.zeros((km, kn), dtype=bool); KA[K[2], K[3]] = True
r = int(np.random.default_rng(9).integers(1, 2**63))
full_start = np.ones(kn, dtype=bool)
size, kb, st = swap(K, full_start, r, 0)
assert KA[:, kb].any(axis=1).all() and size == int(kb.sum()) <= kn and st[0] == 0 and st[3] == st[9] == kn and st[10] == 1, \
    "(H) budget 0 from a covering start: no step, the start's level drops only"
assert bnd <= st[12] <= anneal.SETCOVER_SWAP_FLOOR * bnd, f"(H) the set-up {st[12]} outside [{bnd}, {anneal.SETCOVER_SWAP_FLOOR} x {bnd}]"
size, kb, st = swap(K, None, r, 0)
assert KA[:, kb].any(axis=1).all() and size == int(kb.sum()) <= st[3] and st[0] == 0 and st[9] == -1, "(H) budget 0 from no start: the greedy"
assert st[12] >= bnd, "(H) the set-up under its bound from no start"
for t in range(30):
    s = rng.random(kn) < rng.random()
    for b in (0, 50_000, 3_000_000):
        size, kb, st = swap(K, s, r + t, b, target=0)
        assert KA[:, kb].any(axis=1).all() and size == int(kb.sum()), f"(H) case {t}: not a cover"
        assert st[12] >= bnd, f"(H) case {t}: the set-up {st[12]} under its bound {bnd}"
        if KA[:, s].any(axis=1).all():
            assert size <= int(s.sum()) and st[10] == 1, f"(H) case {t}: above its covering start"
            assert st[12] <= anneal.SETCOVER_SWAP_FLOOR * bnd, f"(H) case {t}: the set-up {st[12]} over the floor from a covering start"
        assert size <= st[3], f"(H) case {t}: above the completed start"
        assert st[8] >= b or st[7] <= 1, f"(H) case {t}: stopped at work {st[8]} under the budget {b}"
print("(H) the swap alone: budget 0 the completed start; never above it; always a cover; the count reaches the budget; the set-up at "
      "least its bound, and from a covering start at most the floor")

# (I) the floor
i_floor, i_ran, caught = 0, 0, 0
for t, (rows, A, c) in enumerate(ond):
    n = A.shape[1]
    bnd = bound_of(kernel(rows, n, c))
    F = anneal.SETCOVER_SWAP_FLOOR * bnd
    N = 2 * (F - 1)   # a second half of F - 1: one unit under the floor (R80.8: admission on the unconverted half, as 2786199b)
    f0 = anneal.SETCOVER_SWAP_FLOORED[0]
    got = pfa.setcover(rows, c, num_steps=N, seed=80 + t, columns=n)
    assert anneal.SETCOVER_SWAP_FLOORED[0] == f0 + 1, f"(I) case {t}: half {N - N // 2} under the floor {F} and not refused"
    cost, x = first_half(rows, n, c, N, 80 + t)[:2]
    assert same(got, cost, x), f"(I) case {t}: refused by the floor and not 5e65181's run at the whole budget"
    i_floor += 1
    N = 3 * F   # a second half of one and a half floors
    f0, s0 = anneal.SETCOVER_SWAP_FLOORED[0], anneal.SETCOVER_SWAP_SKIPPED[0]
    anneal.SETCOVER_SWAP_LAST[0] = None
    got = pfa.setcover(rows, c, num_steps=N, seed=80 + t, columns=n)
    assert anneal.SETCOVER_SWAP_FLOORED[0] == f0, f"(I) case {t}: refused at a half of {N - N // 2} (floor {F})"
    if anneal.SETCOVER_SWAP_SKIPPED[0] == s0:
        assert anneal.SETCOVER_SWAP_LAST[0] is not None and anneal.SETCOVER_SWAP_LAST[0][0] >= 1, f"(I) case {t}: a stepless second half"
        i_ran += 1
    h = (3 * bnd) // 2   # THE CONTROL: a half between one and two bounds, under the floor of 2 and over a floor of 1
    want = first_half(rows, n, c, 2 * h, 90 + t)[:2]
    anneal.SETCOVER_SWAP_FLOOR = 1
    got = pfa.setcover(rows, c, num_steps=2 * h, seed=90 + t, columns=n)
    anneal.SETCOVER_SWAP_FLOOR = 2
    caught += not same(got, *want)
assert i_floor >= 3 and i_ran >= 1, f"(I) refused {i_floor}, ran {i_ran}"
assert caught >= 1, "(I) THE CONTROL: with the floor at 1, no run differed from 5e65181's: the floor's test is blind"
print(f"(I) the floor: refused one unit under it and 5e65181's run on {i_floor} instances; admitted at one and a half floors, a step "
      f"taken on {i_ran}; the control (floor 1) differs from 5e65181's on {caught} of {len(ond)}")

# (J) THE FLOOR-ONLY BAND REFUSED (round 80, R80.8; S/loop/r94/DESIGN_cand80b.txt): the smallest loop half ha whose converted half hx
# would reach the floor, with ha itself under it (the band cand80 admitted, read dearer on 6 of 6 in eqlib80c). Refused: FLOORED moves,
# and the run is 5e65181's composition at the whole budget, cover for cover.
j_ref = 0
for t, (rows, A, c) in enumerate(ond):
    n = A.shape[1]
    F = anneal.SETCOVER_SWAP_FLOOR * bound_of(kernel(rows, n, c))
    ha = (anneal.SETCOVER_RATE[1] * F - 1) // anneal.SETCOVER_RATE[0] + 1
    N = 2 * ha
    assert N - N // 2 < F <= hx_of(N), f"(J) case {t}: not a band case (half {N - N // 2}, hx {hx_of(N)}, floor {F})"
    f0 = anneal.SETCOVER_SWAP_FLOORED[0]
    anneal.SETCOVER_SWAP_LAST[0] = None
    got = pfa.setcover(rows, c, num_steps=N, seed=100 + t, columns=n)
    assert anneal.SETCOVER_SWAP_FLOORED[0] == f0 + 1 and anneal.SETCOVER_SWAP_LAST[0] is None, \
        f"(J) case {t}: half {N - N // 2} under the floor {F} (hx {hx_of(N)}) and not refused"
    cost, x = first_half(rows, n, c, N, 100 + t)[:2]
    assert same(got, cost, x), f"(J) case {t}: refused and not 5e65181's run at the whole budget"
    print(f"  (J) case {t}: floor {F}, half {N - N // 2}, hx {hx_of(N)}: refused; cost {got[0]} = 5e65181's composition {cost}", flush=True)
    j_ref += 1
assert j_ref >= 3, f"(J) refused {j_ref}"
print(f"(J) the floor-only band refused: {j_ref} instances whose half was under the floor and whose hx would reach it, each refused "
      f"and 5e65181's run at the whole budget")
print("ok: every test passed")
