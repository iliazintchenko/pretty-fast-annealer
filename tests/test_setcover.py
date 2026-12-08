"""setcover() (round 68; the society's Loop seat; S/loop/r82/READ_sc68.txt: the exact presolve, then maxsat()'s loop on the
kernel, then the lift, as the line sc68 ran it as arm S2):
(A) the kernel's clauses built without a loop (_setcover_clauses) equal to _clauses(hard + soft, ...) array for array, on
random kernels, unit and weighted;
(B) the presolve is exact: on small random instances the optimum by enumeration equals the fixed columns' cost plus the
kernel's optimum by enumeration, and the kernel's optimal cover lifted is a cover of the instance; THE CONTROL: the presolve's
mutant (row domination removing the dominating row) must break that on at least one instance;
(C) setcover() returns a cover, its cost equal to its columns' costs, and on small instances the optimum, through the
exchange second half where the gate admits it (round 78: the count of those runs is printed);
(D) a run is a function of the seed and the budget;
(E) setcover() equals the composition the line ran (the presolve, anneal._clauses on the kernel's lists, pfa_maxsat_solve)
at the same seed and budget, cover for cover: with SETCOVER_SWAP = 0 on every instance, and with the exchange on where the gate
refuses (round 78; where it admits, the composition with the exchange is test_setcover_swap.py's (D));
(F) with SETCOVER_PRESOLVE = 0, setcover() equals maxsat() on the same hard and soft clauses, cover for cover;
(G) degenerate inputs and the errors; (H) target.
No data. Its first line names the pfa package it imported.
Usage: test_setcover.py (the library on PYTHONPATH)."""
import ctypes
import itertools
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
rng = np.random.default_rng(6801)


def instance(m, n, dens, wmax):
    """m rows over n columns, each row at least one column, each column in some row; costs 1..wmax"""
    A = rng.random((m, n)) < dens
    for i in range(m):
        if not A[i].any():
            A[i, rng.integers(n)] = True
    for j in range(n):
        if not A[:, j].any():
            A[rng.integers(m), j] = True
    rows = [list(np.flatnonzero(A[i])) for i in range(m)]
    return rows, A, rng.integers(1, wmax + 1, n).astype(np.int64)


def optimum(A, c):
    """least cost cover by enumeration (n <= 12), None if none"""
    m, n = A.shape
    if n == 0:
        return 0 if m == 0 else None
    masks = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(np.int64)
    ok = (masks @ A.T.astype(np.int64) > 0).all(axis=1)
    return int((masks[ok] @ c).min()) if ok.any() else None


def incidence(rows, n):
    m = len(rows)
    ln = np.array([len(r) for r in rows])
    pairs = np.unique(np.repeat(np.arange(m), ln) * n + np.concatenate([np.asarray(r, dtype=np.int64) for r in rows]))
    return m, pairs // n, pairs % n


# (A) the clauses
for t in range(200):
    km, kn = int(rng.integers(1, 40)), int(rng.integers(1, 40))
    rows, A, kc = instance(km, kn, 0.15, 1 if t % 2 else 9)
    _, kri, kcj = incidence(rows, kn)
    got = anneal._setcover_clauses(km, kn, kri, kcj, kc)
    hard = [[j + 1 for j in r] for r in rows]
    soft = [[-(j + 1)] for j in range(kn)]
    want = anneal._clauses(hard + soft, [0] * km + kc.tolist())
    for g, w, name in zip(got[:3], want[:3], ("off", "lits", "weights")):
        assert g.dtype == w.dtype and np.array_equal(g, w), f"(A) case {t}: {name} differs"
    assert got[3] == want[3], f"(A) case {t}: the variable count differs"
print("(A) the kernel's clauses equal to _clauses on 200 random kernels, unit and weighted")

# (B) the presolve is exact, and its mutant is caught
caught, fired = 0, 0
for t in range(300):
    m, n = int(rng.integers(1, 11)), int(rng.integers(1, 11))
    rows, A, c = instance(m, n, 0.3, 1 if t % 3 == 0 else 5)
    _, ri, cj = incidence(rows, n)
    opt = optimum(A, c)
    for mutant in (0, 1):
        km, kn, kri, kcj, cols, fixed = anneal._setcover_presolve(m, n, c, ri, cj, mutant=mutant)
        K = np.zeros((km, kn), dtype=bool); K[kri, kcj] = True
        kopt = optimum(K, c[cols])
        exact = kopt is not None and int(c[fixed].sum()) + kopt == opt
        if kopt is not None:   # the kernel's optimal cover, lifted, must cover the instance
            masks = ((np.arange(2 ** kn)[:, None] >> np.arange(kn)) & 1).astype(bool) if kn else np.zeros((1, 0), dtype=bool)
            okk = [mk for mk in masks if (K[:, mk].any(axis=1)).all() and int(c[cols][mk].sum()) == kopt] if km else [masks[0]]
            x = fixed.copy(); x[cols[okk[0]]] = True
            exact = exact and bool(A[:, x].any(axis=1).all())
        if mutant == 0:
            assert exact, f"(B) case {t}: the presolve is not exact (opt {opt}, fixed {int(c[fixed].sum())}, kernel {kopt})"
        else:
            fired += 1
            caught += not exact
assert caught > 0, "(B) THE CONTROL: the presolve's mutant was never caught: the exactness test is blind"
print(f"(B) the presolve exact on 300 small instances; its mutant caught on {caught} of {fired}")

# (C) covers, their costs, the optimum on small instances (round 78: through the exchange where the gate admits it)
c_swap = 0
for t in range(200):
    m, n = int(rng.integers(1, 13)), int(rng.integers(1, 13))
    rows, A, c = instance(m, n, 0.3, 1 if t % 2 else 7)
    anneal.SETCOVER_SWAP_LAST[0] = None
    cost, x = pfa.setcover(rows, c, num_steps=20_000_000, seed=t, columns=n)
    c_swap += anneal.SETCOVER_SWAP_LAST[0] is not None
    x = np.asarray(x).astype(bool)
    assert A[:, x].any(axis=1).all(), f"(C) case {t}: not a cover"
    assert cost == int(c[x].sum()), f"(C) case {t}: the cost is not the cover's"
    assert cost == optimum(A, c), f"(C) case {t}: {cost} against the optimum {optimum(A, c)}"
print(f"(C) setcover() a cover at its own cost, and the optimum, on 200 small instances ({c_swap} of them through the exchange "
      f"second half)")

# (D) a function of the seed and the budget
rows, A, c = instance(300, 600, 0.01, 9)
r1 = pfa.setcover(rows, c, num_steps=50_000_000, seed=5, columns=600)
r2 = pfa.setcover(rows, c, num_steps=50_000_000, seed=5, columns=600)
assert r1[0] == r2[0] and np.array_equal(r1[1], r2[1]), "(D) the same seed and budget gave different covers"
print("(D) the same seed and budget, the same cover")


# (E) the composition the line ran (sc68's arm S2, without its CPU deadline)
def composed(rows, n, c, num_steps, seed):
    m, ri, cj = incidence(rows, n)
    km, kn, kri, kcj, cols, fixed = anneal._setcover_presolve(m, n, c, ri, cj)
    x = fixed.copy()
    if km == 0:
        return int(c[x].sum()), x
    kc = c[cols]
    order = np.argsort(kri, kind="stable"); starts = np.searchsorted(kri[order], np.arange(km + 1))
    hard = [(kcj[order][starts[i]:starts[i + 1]] + 1).tolist() for i in range(km)]
    soft = [[-(j + 1)] for j in range(kn)]
    off, lits, w, nv = anneal._clauses(hard + soft, [0] * len(hard) + kc.tolist())
    nv = kn
    nh = int(np.count_nonzero(w == 0))
    best, st = np.zeros(max(nv, 1), dtype=np.uint8), np.zeros(20)
    r = int(np.random.default_rng(seed).integers(1, 2**63))
    unit = int(w[nh])
    if np.all(w[nh:] == unit):
        ret = anneal._lib.pfa_maxsat_solve(nv, len(w), nh, off, lits, None, num_steps, 0.0, 0, r, 0, best, None, 0, st)
    else:
        sw = np.ascontiguousarray(w[nh:], dtype=np.int64)
        ret = anneal._lib.pfa_maxsat_solve(nv, len(w), nh, off, lits, sw.ctypes.data_as(ctypes.c_void_p), num_steps, 0.0, 0, r, 0, best, None, 0, st)
    assert ret >= 0
    x[cols[best[:kn].astype(bool)]] = True
    return int(c[x].sum()), x


e_on = 0
for t, (m, n, d, wmax) in enumerate([(300, 600, 0.01, 1), (300, 600, 0.01, 9), (2000, 3000, 0.002, 1), (1000, 400, 0.01, 20)]):
    rows, A, c = instance(m, n, d, wmax)
    want = composed(rows, n, c, 30_000_000, 11 + t)
    _, ri, cj = incidence(rows, n)
    km, kn, kri, kcj, cols, fixed = anneal._setcover_presolve(m, n, c, ri, cj)
    on = km > 0 and anneal._setcover_gate(km, kn, len(kri), c[cols], 30_000_000 - 30_000_000 // 2)   # the gate setcover() will ask
    e_on += int(bool(on))
    for sw in (0, 1):
        anneal.SETCOVER_SWAP = sw
        got = pfa.setcover(rows, c, num_steps=30_000_000, seed=11 + t, columns=n)
        if sw == 0 or not on:
            assert got[0] == want[0] and np.array_equal(np.asarray(got[1]).astype(bool), want[1]), \
                f"(E) case {t}, SETCOVER_SWAP = {sw}: not the line's composition"
    anneal.SETCOVER_SWAP = 1
print(f"(E) setcover() equal to the line's composition (presolve, _clauses, pfa_maxsat_solve) on 4 instances, cover for cover, with "
      f"SETCOVER_SWAP = 0 on all and with the exchange on where the gate refuses ({4 - e_on} of 4; the {e_on} it admits are "
      f"test_setcover_swap.py's (D))")

# (F) the presolve off: maxsat() on the same clauses
anneal.SETCOVER_PRESOLVE = 0
for t, (m, n, d, wmax) in enumerate([(200, 300, 0.02, 1), (200, 300, 0.02, 9)]):
    rows, A, c = instance(m, n, d, wmax)
    got = pfa.setcover(rows, c, num_steps=20_000_000, seed=3 + t, columns=n)
    hard = [[j + 1 for j in sorted(set(r))] for r in rows]
    soft = [[-(j + 1)] for j in range(n)]
    want = pfa.maxsat(hard, soft, weights=c.tolist(), num_steps=20_000_000, seed=3 + t, variables=n)
    assert got[0] == want[0] and np.array_equal(np.asarray(got[1]), np.asarray(want[1][:n]).astype(np.int32)), f"(F) case {t}"
anneal.SETCOVER_PRESOLVE = 1
print("(F) SETCOVER_PRESOLVE = 0: setcover() equal to maxsat() on the same clauses, cover for cover")

# (G) degenerate inputs and the errors
assert pfa.setcover([[0]])[0] == 1
cost, x = pfa.setcover([[0, 1], [1]], [5, 2])
assert cost == 2 and list(x) == [0, 1]
cost, x = pfa.setcover([[0], [0]], [3, 1], columns=2)        # column 1 covers nothing
assert cost == 3 and list(x) == [1, 0]
cost, x = pfa.setcover([[2, 0], [1, 2], [0, 1]])
assert cost == 2 and int(np.asarray(x).sum()) == 2
for bad, kw in (([[0], []], {}), ([[-1]], {}), ([[3]], {"columns": 2}), ([[0, 1]], {"costs": [1, 0]}), ([[0, 1]], {"costs": [1]}), ([], {})):
    try:
        pfa.setcover(bad, **kw)
    except ValueError:
        continue
    raise AssertionError(f"(G) no error on {bad} {kw}")
print("(G) degenerate inputs right, bad ones refused")

# (H) target: a cover at most the target's cost, returned
rows, A, c = instance(300, 600, 0.01, 1)
full = pfa.setcover(rows, c, num_steps=50_000_000, seed=1, columns=600)[0]
cost, x = pfa.setcover(rows, c, num_steps=50_000_000, seed=1, columns=600, target=full + 20)
assert cost <= full + 20 and A[:, np.asarray(x).astype(bool)].any(axis=1).all(), "(H) target"
print("(H) target: a cover within it")
print("ok: every test passed")
