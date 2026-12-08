"""locate()'s sparse swap scan (UFLP_SPARSE) against the scan of every pair: from the same loaded open set, with the
tabu clear, one step under each scan must reach the same cost (the best change of cost is the same; ties may pick another
move). The loaded sets open many facilities, so the sparse scan's gate (2 m n < closed x open^2) admits it at most of them.
Then a run with the default (UFLP_SPARSE 1) returns a set whose cost is recounted. Its first line names the pfa package.
Usage: PYTHONPATH=. python tests/test_locate_sparse83.py   (from the repository root)"""
import os

import numpy as np

import pfa
from pfa import anneal as A

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))
L = A._lib


def _step(P, o, sparse):
    h = L.pfa_uflp_new(P.n, P.m, P.f, P.c, P.ord, 7, 5, 15)
    L.pfa_uflp_swapon(h)
    L.pfa_uflp_sparse(h, sparse)
    L.pfa_uflp_load(h, o)
    L.pfa_uflp_slice(h, 1)
    c = L.pfa_uflp_cost(h)
    L.pfa_uflp_free(h)
    return c


rng = np.random.default_rng(83)
for t in range(60):
    n, m = int(rng.integers(20, 70)), int(rng.integers(20, 90))
    P = A._Locate(rng.integers(0, 30, n), rng.integers(0, 1000, (n, m)))
    for q in (0.5, 0.7, 0.9):
        o = (rng.random(n) < q).astype(np.uint8)
        o[rng.integers(n)] = 1
        assert _step(P, o, 0) == _step(P, o, 1), (t, q)
rng = np.random.default_rng(85)
f, c = rng.integers(0, 40, 50), rng.integers(0, 1000, (50, 70))
assert A.UFLP_SPARSE == 1
cost, x = pfa.locate(f, c, num_steps=2_000_000, seed=3)
idx = np.flatnonzero(x)
assert cost == int(f[idx].sum() + c[idx].min(axis=0).sum())
print("one step equal under both scans: 60 instances x 3 open shares; the default run recounted")
print("ok: every test passed")
