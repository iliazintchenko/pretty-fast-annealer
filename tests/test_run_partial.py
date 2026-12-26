"""run()'s partial restarts (PARTIAL): the shipped PARTIAL; the table of moves _solve hands _drive on each path of
run() (sparse and array spin kernels, several values, exchanges, two values on the sparse kernel, spins presolved to
it), with PARTIAL and without; the partial restarts only on the sparse kernel, each at its own grid edge, elsewhere
the run bit for bit PARTIAL = ()'s; the states valid and reproducible; the presolve run once, outside. All on the
plain run (RUN_LEVELS 0). Usage: PYTHONPATH=. python3 tests/test_run_partial.py (from the repository root); no
data."""
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import uhps
import uhps._anneal.core
import uhps._anneal.loop
import uhps._anneal.spins
from probes import replaced
from uhps import anneal

LIBRARY = uhps._anneal

assert anneal.PARTIAL == ((1, 3), (2, 3)), anneal.PARTIAL   # the shipped switch

rng = np.random.default_rng(5)
L = 20   # a 20 x 20 torus, +-1 couplings, degree 4: the sparse kernel
idx = lambda r, c: (r % L) * L + c % L
i = np.array([idx(r, c) for r in range(L) for c in range(L)] * 2)
j = np.array([idx(r, c + 1) for r in range(L) for c in range(L)]
             + [idx(r + 1, c) for r in range(L) for c in range(L)])
w = rng.choice([-1.0, 1.0], len(i))
torus = sp.coo_matrix((np.concatenate((w, w)), (np.concatenate((i, j)), np.concatenate((j, i)))),
                      shape=(L * L, L * L)).tocsr()
Jd = rng.normal(size=(60, 60)); Jd = np.triu(Jd, 1); Jd = Jd + Jd.T   # dense spins with fields: the array kernel
C = rng.normal(size=(24, 24)); C = np.triu(C, 1); C = C + C.T          # 12 variables with three values
for v in range(12):
    C[2 * v:2 * v + 2, 2 * v:2 * v + 2] = 0.0
F = rng.integers(0, 10, (8, 8)); F = np.triu(F, 1); F = F + F.T       # a permutation of 8 (counts all 1)
D = rng.integers(1, 20, (8, 8)); D = np.triu(D, 1); D = D + D.T
CASES = {
    "spins, sparse kernel": (dict(couplings=torus, fields=np.zeros(L * L), num_steps=600_000), (5, 1)),
    # the array kernel's table: the cold move and the region move
    "spins, array kernel": (dict(couplings=Jd, fields=rng.normal(size=60), num_steps=200_000), (2, 1)),
    "several values": (dict(couplings=C, fields=rng.normal(size=24), sizes=np.full(12, 3), num_steps=200_000),
                       (1, 0)),
    "exchanges": (dict(couplings=F.astype(float), counts=np.ones(8, dtype=np.int64), table=D.astype(float),
                       num_steps=100_000), (1, 0)),
}
HEAD_TABLE = {"spins, sparse kernel": (3, 1), "spins, array kernel": (2, 1), "several values": (1, 0),
              "exchanges": (1, 0)}
# two more doors to the sparse kernel: 0/1 variables on a 24 x 24 torus (sizes all 2), and the torus with 100 leaves
# the presolve eliminates
M = 24
i2 = np.array([(r % M) * M + c % M for r in range(M) for c in range(M)] * 2)
j2 = np.array([(r % M) * M + (c + 1) % M for r in range(M) for c in range(M)]
              + [((r + 1) % M) * M + c % M for r in range(M) for c in range(M)])
w2 = rng.choice([-1.0, 1.0], len(i2))
tor2 = sp.coo_matrix((np.concatenate((w2, w2)), (np.concatenate((i2, j2)), np.concatenate((j2, i2)))),
                     shape=(M * M, M * M)).tocsr()
LEAVES = 100
at = rng.choice(L * L, LEAVES, replace=False)                              # the torus spin each leaf hangs from
wl = rng.choice([-1.0, 1.0], LEAVES)
leaf = np.arange(L * L, L * L + LEAVES)
tl = torus.tocoo()
leafy = sp.coo_matrix((np.concatenate((tl.data, wl, wl)),
                       (np.concatenate((tl.row, leaf, at)), np.concatenate((tl.col, at, leaf)))),
                      shape=(L * L + LEAVES, L * L + LEAVES)).tocsr()
CASES["two values, sparse kernel"] = (dict(couplings=tor2, fields=0.1 * rng.normal(size=M * M),
                                           sizes=np.full(M * M, 2), num_steps=600_000), (5, 1))
CASES["spins, presolved to the sparse kernel"] = (dict(couplings=leafy, fields=np.zeros(L * L + LEAVES),
                                                       num_steps=600_000), (5, 1))
HEAD_TABLE["two values, sparse kernel"] = (3, 1)
HEAD_TABLE["spins, presolved to the sparse kernel"] = (3, 1)


def kept():
    """run() on the presolve case with _presolve wrapped: the number of spins the outer presolve kept"""
    got, p0 = [], LIBRARY.spins._presolve

    def p(couplings, fields):
        out = p0(couplings, fields)
        got.append(None if out is None else len(out[0]))
        return out
    with patch.object(LIBRARY.spins, "_presolve", p):
        uhps.anneal.run(seed=1, **CASES["spins, presolved to the sparse kernel"][0])
    return got


def traced(kw, seed, partial):
    """run() with PARTIAL set as given; the tables _drive got and the edges _restart got, and the state"""
    tables, edges, grids = [], set(), set()
    d0, r0 = LIBRARY.loop._drive, LIBRARY.core._restart

    def d(first, moves, budget, rng_, **k):
        tables.append((len(moves), k.get("carry", 0)))
        return d0(first, moves, budget, rng_, **k)

    def r(walk_from, x, grid, edge=None, end=None):
        grids.add(len(grid))
        if edge is not None:
            edges.add(edge)
        return r0(walk_from, x, grid, edge, end)
    with replaced("_drive", d0, d), patch.object(LIBRARY.core, "_restart", r), \
            patch.object(anneal, "PARTIAL", partial):
        x = np.asarray(uhps.anneal.run(seed=seed, **kw))
    return x, tables, edges, grids


with patch.object(anneal, "RUN_LEVELS", 0):   # the plain run, not by levels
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
        else:   # the array kernel, several values, exchanges: no partial restart, the run PARTIAL = ()'s bit for bit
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
        print(f"{name}: table {tables} (PARTIAL = (): {tables0}); partial edges {sorted(edges) or 'none'}: ok",
              flush=True)
    got = kept()   # the presolve ran once, outside, and kept the torus; none to eliminate in the kept spins
    assert got == [L * L, None], got
    print(f"presolve: kept {got[0]} of {L * L + LEAVES} spins, then none to eliminate in the kept spins: ok",
          flush=True)
print("ok: every test passed")
