"""run()'s tests: the partial restarts and their gate. The table of moves _solve hands the loop (its length and carry),
read by wrapping _drive, on each path of run(): spins on the sparse kernel (the scan and restarts, the cold move and the
two partial restarts, carry 1), spins on the array kernel (the first two, carry 1), several values and exchanges (one
move, carry 0); and two doors into the sparse spin kernel: variables with two values (sizes all 2, a sparse torus), and
spins the presolve reduces to a sparse kernel (a torus with leaves; the kept count read by wrapping _presolve), each with
the four moves and carry 1, each leaf at its best side; with PARTIAL = () every path has the table without the partial
restarts. The partial restarts' edges,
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
# Two cases the gate reaches through other doors (drawn after the four above, so their draws are unchanged):
# two values on a sparse torus: a 24 x 24 torus of 0/1 variables (sizes all 2), +-1 couplings between the value-1 rows and
# small fields; run() takes it as categorical and hands it on as spins, which run on the sparse kernel;
# a presolve case: the 20 x 20 torus with 100 leaves, each a spin coupled to one torus spin only; the presolve eliminates
# the leaves and the kept spins, the torus, run on the sparse kernel.
M = 24
i2 = np.array([(r % M) * M + c % M for r in range(M) for c in range(M)] * 2)
j2 = np.array([(r % M) * M + (c + 1) % M for r in range(M) for c in range(M)] + [((r + 1) % M) * M + c % M for r in range(M) for c in range(M)])
w2 = rng.choice([-1.0, 1.0], len(i2))
tor2 = sp.coo_matrix((np.concatenate((w2, w2)), (np.concatenate((i2, j2)), np.concatenate((j2, i2)))), shape=(M * M, M * M)).tocsr()
LEAVES = 100
at = rng.choice(L * L, LEAVES, replace=False)                              # the torus spin each leaf hangs from
wl = rng.choice([-1.0, 1.0], LEAVES)
leaf = np.arange(L * L, L * L + LEAVES)
tl = torus.tocoo()
leafy = sp.coo_matrix((np.concatenate((tl.data, wl, wl)), (np.concatenate((tl.row, leaf, at)), np.concatenate((tl.col, at, leaf)))),
                      shape=(L * L + LEAVES, L * L + LEAVES)).tocsr()
CASES["two values, sparse kernel"] = (dict(couplings=tor2, fields=0.1 * rng.normal(size=M * M), sizes=np.full(M * M, 2), num_steps=600_000), (4, 1))
CASES["spins, presolved to the sparse kernel"] = (dict(couplings=leafy, fields=np.zeros(L * L + LEAVES), num_steps=600_000), (4, 1))
HEAD_TABLE["two values, sparse kernel"] = (2, 1)
HEAD_TABLE["spins, presolved to the sparse kernel"] = (2, 1)


def kept():
    """run() on the presolve case with _presolve wrapped: the number of spins the outer presolve kept"""
    got, p0 = [], anneal._presolve

    def p(couplings, fields):
        out = p0(couplings, fields)
        got.append(None if out is None else len(out[0]))
        return out
    anneal._presolve = p
    try:
        pfa.run(seed=1, **CASES["spins, presolved to the sparse kernel"][0])
    finally:
        anneal._presolve = p0
    return got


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
    elif name == "two values, sparse kernel":
        assert len(x) == M * M and set(np.unique(x)) <= {0, 1}, name
    else:
        assert sorted(x.tolist()) == list(range(8)), name
    assert np.array_equal(x, traced(kw, 1, anneal.PARTIAL)[0]), name   # a seed and budget give the same state
    if name == "spins, presolved to the sparse kernel":   # each leaf at its best side given its torus spin
        assert np.all(wl * x[leaf] * x[at] < 0), name
    print(f"{name}: table {tables} (PARTIAL = (): {tables0}); partial edges {sorted(edges) or 'none'}: ok")
got = kept()   # the presolve ran once, outside, and kept the torus: the sparse kernel's 400 spins (the table above)
assert got == [L * L, None], got
print(f"presolve: kept {got[0]} of {L * L + LEAVES} spins, then none to eliminate in the kept spins: ok")
print("ok: every test passed")
