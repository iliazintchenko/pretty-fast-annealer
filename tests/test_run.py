"""run()'s tests: the partial restarts and their gate. The table of moves _solve hands the loop (its length and carry),
read by wrapping _drive, on each path of run(): spins on the sparse kernel (the scan and restarts, the cold move and the
two partial restarts, carry 1), spins on the array kernel (the first two, carry 1), several values and exchanges (one
move, carry 0); with PARTIAL = () every path has the table without the partial restarts. The partial restarts' edges,
read by wrapping _restart. On the array kernel, several values and exchanges the run with the partial restarts
available equals the run with PARTIAL = (), bit for bit (within this tree; equality with the library before them is
equal.py's). Each result valid; a seed and budget give the same state twice. Seconds, no data. Its first line names
the pfa package it imported (keep it in the log).
Usage: PYTHONPATH=. python tests/test_run.py   (from the repository root)"""
import os

import numpy as np
import scipy.sparse as sp

import pfa
from pfa import anneal

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))
rng = np.random.default_rng(5)
L = 20   # a 20 x 20 torus, +-1 couplings, degree 4: the sparse kernel (degree under n / 30 - 7)
idx = lambda r, c: (r % L) * L + c % L
i = np.array([idx(r, c) for r in range(L) for c in range(L)] * 2)
j = np.array([idx(r, c + 1) for r in range(L) for c in range(L)] + [idx(r + 1, c) for r in range(L) for c in range(L)])
w = rng.choice([-1.0, 1.0], len(i))
torus = sp.coo_matrix((np.concatenate((w, w)), (np.concatenate((i, j)), np.concatenate((j, i)))), shape=(L * L, L * L)).tocsr()
Jd = rng.normal(size=(60, 60)); Jd = np.triu(Jd, 1); Jd = Jd + Jd.T   # dense spins with fields: the array kernel
C = rng.normal(size=(24, 24)); C = np.triu(C, 1); C = C + C.T          # 12 variables with three values
for v in range(12):
    C[2 * v:2 * v + 2, 2 * v:2 * v + 2] = 0.0
F = rng.integers(0, 10, (8, 8)); F = np.triu(F, 1); F = F + F.T       # a permutation of 8 (counts all 1)
D = rng.integers(1, 20, (8, 8)); D = np.triu(D, 1); D = D + D.T
CASES = {
    "spins, sparse kernel": (dict(couplings=torus, fields=np.zeros(L * L), num_steps=600_000), (4, 1)),
    "spins, array kernel": (dict(couplings=Jd, fields=rng.normal(size=60), num_steps=200_000), (2, 1)),
    "several values": (dict(couplings=C, fields=rng.normal(size=24), sizes=np.full(12, 3), num_steps=200_000), (1, 0)),
    "exchanges": (dict(couplings=F.astype(float), counts=np.ones(8, dtype=np.int64), table=D.astype(float), num_steps=100_000), (1, 0)),
}
HEAD_TABLE = {"spins, sparse kernel": (2, 1), "spins, array kernel": (2, 1), "several values": (1, 0), "exchanges": (1, 0)}


def traced(kw, seed, partial):
    """run() with PARTIAL set as given; the tables _drive got and the edges _restart got, and the state"""
    tables, edges, grids = [], set(), set()
    d0, r0, p0 = anneal._drive, anneal._restart, anneal.PARTIAL

    def d(first, moves, budget, rng_, **k):
        tables.append((len(moves), k.get("carry", 0)))
        return d0(first, moves, budget, rng_, **k)

    def r(walk_from, x, grid, edge=None):
        grids.add(len(grid))
        if edge is not None:
            edges.add(edge)
        return r0(walk_from, x, grid, edge)
    anneal._drive, anneal._restart, anneal.PARTIAL = d, r, partial
    try:
        x = np.asarray(pfa.run(seed=seed, **kw))
    finally:
        anneal._drive, anneal._restart, anneal.PARTIAL = d0, r0, p0
    return x, tables, edges, grids


assert anneal.PARTIAL == ((1, 3), (2, 3)), anneal.PARTIAL
for name, (kw, table) in CASES.items():
    x, tables, edges, grids = traced(kw, 1, anneal.PARTIAL)
    x0, tables0, edges0, _ = traced(kw, 1, ())
    assert tables == [table], (name, tables)
    assert tables0 == [HEAD_TABLE[name]], (name, tables0)
    assert not edges0, (name, edges0)
    if table[0] > HEAD_TABLE[name][0]:   # the sparse kernel: the partial restarts ran, each at its own edge
        assert edges and len(grids) == 1, (name, edges, grids)
        g = grids.pop()
        assert edges <= {k * g // dd for k, dd in anneal.PARTIAL}, (name, edges, g)
    else:   # the array kernel, several values, exchanges: no partial restart, and the run is PARTIAL = ()'s bit for bit
        assert not edges, (name, edges)
        assert np.array_equal(x, x0), name
    if "spins" in name:
        assert set(np.unique(x)) <= {-1, 1}, name
    elif name == "several values":
        assert x.min() >= 0 and x.max() <= 2, name
    else:
        assert sorted(x.tolist()) == list(range(8)), name
    assert np.array_equal(x, traced(kw, 1, anneal.PARTIAL)[0]), name   # a seed and budget give the same state
    print(f"{name}: table {tables} (PARTIAL = (): {tables0}); partial edges {sorted(edges) or 'none'}: ok")
print("ok: every test passed")
