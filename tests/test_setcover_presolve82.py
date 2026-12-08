"""setcover()'s pre-search without its idle work (round 82; the society's Loop seat; S/loop/r96/PRE_ps82.txt; S/loop/r95/DESK_brief82.txt
§5 (A), (B); S/loop/r96/DESK_after_xo82b.txt A2; R82.12): three changes, each giving the same kernel, clauses and cover.
(P1) the presolve's incremental scan (SETCOVER_PRESOLVE_INCREMENTAL 1) against its full scan (0): on 300 small instances (5-39 rows,
5-29 columns, unit costs on even cases and 1-3 on odd ones) and ten planted ones, _setcover_presolve's six returns equal array for array
(dtype included) and the C presolve's stats equal but the work (stats[5], never more at 1) and the seconds (stats[6]); setcover()'s
(cost, cover) equal at 1 and 0 on 60 of the small instances and the ten planted ones;
(P2) the pairs: rows whose ids are strictly ascending skip np.unique (SETCOVER_PAIRS_UNIQUE unmoved); the same rows given descending, or
with an id repeated, take np.unique (SETCOVER_PAIRS_UNIQUE + 1); all three give the presolve the same (ri, cj), dtype included, and the
same (cost, cover);
(P3) the band builds no clauses: on a no-loop band kernel the floor admits, _setcover_clauses is not called and no loop runs; under the
floor (the loop alone) and on a kernel the gate admits, it is called once.
No data. Its first line names the pfa package it imported.
Usage: test_setcover_presolve82.py (the library on PYTHONPATH)."""
import os

import numpy as np

import pfa
from pfa import anneal
anneal.SETCOVER_PRESOLVE_FOLD = 0   # this file's compositions build the kernel with _setcover_presolve (no set folding), so it reads
                                    # setcover() with folding off; folding's own path is tests/test_setcover_fold83.py's

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))
rng = np.random.default_rng(8204)


def near_graph(g, n, m2, m3, wmax=1):
    """tests/test_setcover_swap.py's near_graph() on generator g: rows of two and three columns, every column in some row"""
    rows = [sorted(g.choice(n, 2, replace=False).tolist()) for _ in range(m2)]
    rows += [sorted(g.choice(n, 3, replace=False).tolist()) for _ in range(m3)]
    hit = np.zeros(n, dtype=bool)
    for r in rows:
        hit[r] = True
    for j in np.flatnonzero(~hit):
        rows.append(sorted({int(j), int(g.integers(n))}))
    return rows, n, g.integers(1, wmax + 1, n).astype(np.int64)


def dense(g, m, n, dens, wmax=1):
    """tests/test_setcover_swap.py's dense() on generator g: each row at least one column, each column in some row"""
    A = g.random((m, n)) < dens
    for i in range(m):
        if not A[i].any():
            A[i, g.integers(n)] = True
    for j in range(n):
        if not A[:, j].any():
            A[g.integers(m), j] = True
    return [list(np.flatnonzero(A[i])) for i in range(m)], n, g.integers(1, wmax + 1, n).astype(np.int64)


def planted(m, n, seed):
    """tests/test_setcover_loopless.py's: m rows of 3 or 4 columns drawn from n, unit costs, from its own generator"""
    g = np.random.default_rng(seed)
    rows = [sorted(g.choice(n, size=int(g.integers(3, 5)), replace=False).tolist()) for _ in range(m)]
    return rows, n, np.ones(n, dtype=np.int64)


def pairs_of(rows, n):
    m = len(rows)
    ln = np.array([len(r) for r in rows])
    pairs = np.unique(np.repeat(np.arange(m), ln) * n + np.concatenate([np.asarray(r, dtype=np.int64) for r in rows]))
    return m, pairs // n, pairs % n


class Stats:
    """anneal._lib with the C presolve's stats kept: every other name the library's own"""
    def __init__(self, real):
        self.real, self.st = real, None

    def __getattr__(self, name):
        return getattr(self.real, name)

    def pfa_scp_presolve(self, *a):
        r = self.real.pfa_scp_presolve(*a)
        self.st = [float(v) for v in a[-1]]
        return r


def presolved(rows, n, c, inc):
    """(_setcover_presolve's six returns, the C stats) at SETCOVER_PRESOLVE_INCREMENTAL inc"""
    m, ri, cj = pairs_of(rows, n)
    real, was = anneal._lib, anneal.SETCOVER_PRESOLVE_INCREMENTAL
    anneal._lib, anneal.SETCOVER_PRESOLVE_INCREMENTAL = Stats(real), inc
    try:
        K = anneal._setcover_presolve(m, n, c, ri, cj)
        return K, anneal._lib.st
    finally:
        anneal._lib, anneal.SETCOVER_PRESOLVE_INCREMENTAL = real, was


def arrays_same(a, b):
    return all(np.asarray(x).dtype == np.asarray(y).dtype and np.array_equal(x, y) for x, y in zip(a, b)) and len(a) == len(b)


def run_at(rows, n, c, N, seed, inc):
    was = anneal.SETCOVER_PRESOLVE_INCREMENTAL
    anneal.SETCOVER_PRESOLVE_INCREMENTAL = inc
    try:
        return pfa.setcover(rows, c, num_steps=N, seed=seed, columns=n)
    finally:
        anneal.SETCOVER_PRESOLVE_INCREMENTAL = was


def same(a, b):
    return a[0] == b[0] and np.array_equal(np.asarray(a[1]), np.asarray(b[1]))


class Counted:
    """anneal._setcover_clauses and the native loop counted"""
    def __init__(self):
        self.clauses = self.loops = 0

    def __enter__(self):
        self.c0, self.real = anneal._setcover_clauses, anneal._lib
        me, real = self, self.real

        class L:
            def __getattr__(self, name):
                return getattr(real, name)

            def pfa_maxsat_solve(self, *a):
                me.loops += 1
                return real.pfa_maxsat_solve(*a)

        def cl(*a, **k):
            me.clauses += 1
            return me.c0(*a, **k)
        anneal._setcover_clauses, anneal._lib = cl, L()
        return self

    def __exit__(self, *e):
        anneal._setcover_clauses, anneal._lib = self.c0, self.real
        return False


# the defaults
assert anneal.SETCOVER_PRESOLVE == 1 and anneal.SETCOVER_PRESOLVE_INCREMENTAL == 1
assert anneal.SETCOVER_SWAP == 1 and anneal.SETCOVER_SWAP_RHO == 2.75 and anneal.SETCOVER_LOOPLESS_RHO == 4.0
assert tuple(anneal.SETCOVER_SPLIT) == (1, 4) and tuple(anneal.SETCOVER_RATE) == (130, 10)

# (P1) the incremental scan against the full scan
sr = np.random.default_rng(8203)
small = []
for t in range(300):
    m, n = int(sr.integers(5, 40)), int(sr.integers(5, 30))
    small.append(dense(sr, m, n, float(sr.uniform(0.1, 0.5)), 1 if t % 2 == 0 else 3))
pg = np.random.default_rng(8202)
plant = [near_graph(pg, 600, 900, 100), near_graph(pg, 400, 500, 150), near_graph(pg, 2000, 2600, 300), near_graph(pg, 150, 200, 40),
         near_graph(pg, 800, 1300, 60), near_graph(pg, 600, 900, 100, 5), dense(pg, 300, 600, 0.01), dense(pg, 2000, 3000, 0.002),
         near_graph(pg, 300, 100, 400), dense(pg, 200, 300, 0.02, 9)]
reduced = 0
for t, (rows, n, c) in enumerate(small + plant):
    K1, s1 = presolved(rows, n, c, 1)
    K0, s0 = presolved(rows, n, c, 0)
    assert arrays_same(K1, K0), f"(P1) case {t}: the kernel at 1 is not the kernel at 0"
    assert len(s1) == len(s0) == 10 and all(s1[i] == s0[i] for i in (0, 1, 2, 3, 4, 7, 8, 9)), f"(P1) case {t}: stats {s1} at 1, {s0} at 0"
    assert s1[5] <= s0[5] and s1[8] == 0, f"(P1) case {t}: the work {s1[5]} at 1 over {s0[5]} at 0, or a bare row"
    reduced += s1[1] + s1[2] > 0
assert reduced >= 10, f"(P1) only {reduced} cases had a domination removal: the scan's marks were hardly read"
for t, (rows, n, c) in enumerate(small[:60] + plant):
    a = run_at(rows, n, c, 2_000_000, 400 + t, 1)
    b = run_at(rows, n, c, 2_000_000, 400 + t, 0)
    assert same(a, b), f"(P1) case {t}: setcover() differs at 1 and 0"
print(f"(P1) the incremental scan: the full scan's kernel and stats on {len(small) + len(plant)} instances ({reduced} with a domination "
      f"removal), its cover on {60 + len(plant)}")

# (P2) the pairs without np.unique when already strictly ascending
seen = {}
real_pre = anneal._setcover_presolve


def caught(*a, **k):
    seen["ri"], seen["cj"] = a[3].copy(), a[4].copy()
    return real_pre(*a, **k)


cases = [near_graph(rng, 600, 900, 100), dense(rng, 300, 600, 0.01), dense(rng, 200, 300, 0.02, 9)]
anneal._setcover_presolve = caught
try:
    for t, (rows, n, c) in enumerate(cases):
        assert all(all(r[i] < r[i + 1] for i in range(len(r) - 1)) for r in rows), f"(P2) case {t}: a row not strictly ascending"
        u0 = anneal.SETCOVER_PAIRS_UNIQUE[0]
        a = pfa.setcover(rows, c, num_steps=3_000_000, seed=60 + t, columns=n)
        pa = (seen["ri"], seen["cj"])
        assert anneal.SETCOVER_PAIRS_UNIQUE[0] == u0, f"(P2) case {t}: ascending rows took np.unique"
        assert pa[0].dtype == np.int64 and pa[1].dtype == np.int64, f"(P2) case {t}: the pairs' dtype {pa[0].dtype}"
        desc = [list(reversed(r)) for r in rows]
        assert any(len(r) > 1 for r in desc), f"(P2) case {t}: no row of two ids to reverse"
        dup = [list(r) for r in rows]
        dup[0] = dup[0] + [dup[0][0]]
        for form, rr in (("descending", desc), ("an id repeated", dup)):
            u0 = anneal.SETCOVER_PAIRS_UNIQUE[0]
            b = pfa.setcover(rr, c, num_steps=3_000_000, seed=60 + t, columns=n)
            assert anneal.SETCOVER_PAIRS_UNIQUE[0] == u0 + 1, f"(P2) case {t}, {form}: np.unique not taken"
            assert arrays_same(pa, (seen["ri"], seen["cj"])), f"(P2) case {t}, {form}: other pairs"
            assert same(a, b), f"(P2) case {t}, {form}: another (cost, cover)"
finally:
    anneal._setcover_presolve = real_pre
print(f"(P2) the pairs: ascending rows skip np.unique; descending rows and a repeated id take it; the same pairs and cover on {len(cases)} "
      f"instances")

# (P3) the band builds no clauses
band = []
bg = np.random.default_rng(8205)
for rows, n, c in (planted(3000, 800, 81), planted(2000, 600, 82), near_graph(bg, 300, 100, 400), near_graph(bg, 500, 60, 700)):
    m, ri, cj = pairs_of(rows, n)
    K = anneal._setcover_presolve(m, n, c, ri, cj)
    if K[0] > 0 and anneal._setcover_loopless(K[0], len(K[2]), c[K[4]]):
        band.append((rows, n, c, anneal.SETCOVER_SWAP_FLOOR * anneal._setcover_swap_setup(K[0], K[1], len(K[2]))))
assert band, "(P3) no band instance"
for t, (rows, n, c, F) in enumerate(band):
    N = max(9_000_001, F)
    with Counted() as k:
        pfa.setcover(rows, c, num_steps=N, seed=80 + t, columns=n)
    assert k.clauses == 0 and k.loops == 0, f"(P3) case {t}: on the band {k.clauses} clause builds and {k.loops} loops"
    with Counted() as k:
        pfa.setcover(rows, c, num_steps=F - 1, seed=80 + t, columns=n)
    assert k.clauses == 1 and k.loops == 1, f"(P3) case {t}: under the floor {k.clauses} clause builds and {k.loops} loops"
rows, n, c = near_graph(rng, 600, 900, 100)
m, ri, cj = pairs_of(rows, n)
K = anneal._setcover_presolve(m, n, c, ri, cj)
assert K[0] > 0 and anneal._setcover_gate(K[0], K[1], len(K[2]), c[K[4]], 1 << 62), "(P3) the gate refuses the near-graph kernel"
with Counted() as k:
    pfa.setcover(rows, c, num_steps=9_000_001, seed=90, columns=n)
assert k.clauses == 1 and k.loops == 1, f"(P3) where the gate admits: {k.clauses} clause builds and {k.loops} loops"
print(f"(P3) the band builds no clauses ({len(band)} instances); under its floor and where the gate admits, one build and one loop")
print("ok: every test passed")
