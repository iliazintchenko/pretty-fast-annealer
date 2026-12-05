"""run(start=...): a start state for the scan (the society's Graph seat, round 72: graph/r71/DESIGN_start72, from
READ_ml71_dry2: multilevel refinement needs the band to begin at its projection, and a field bias could not stand in).
With start=None every path is the old one bit for bit (equal.py, T1, and the dump below compared across trees in the test
job). With a start:
(T2) the run reproduces exactly: the same problem, seed and start give the same state, on spins (the dense and the sparse
     kernels) and with counts (a full and a sparse problem);
(T3) the start reaches the search: from a good state s (run without start at 256 steps a variable), run(start=s) at the
     floor (16 steps a variable) is never above s, on 20 of 20 problems a kind; and run without start at the floor is above
     s on at least 15 of 20, so this test tells a start that is used from one that is ignored (a run that ignores the start
     fails it at T3);
(T4) a bad start raises ValueError: a wrong length, a spin not +-1, a value out of range, a value not an integer, a count
     that does not match counts, and any start with sizes;
(T5) through the exact elimination of spins (_presolve): on graphs with many spins of two neighbours or fewer, the result is
     never above the start, 20 of 20.
No data. Its first line names the pfa package it imported.
Usage: test_run_start.py (the library on PYTHONPATH); test_run_start.py --dump FILE writes the sha256 of run() without start
on twelve problems, for the cross-tree comparison (it runs on a tree without start, too)."""
import hashlib
import os
import sys

import numpy as np
import scipy.sparse as sp

import pfa
from pfa import anneal

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))


def sym_dense(rng, n, density, lo, hi):
    J = np.triu(rng.integers(lo, hi + 1, size=(n, n)) * (rng.random((n, n)) < density), 1).astype(np.float64)
    return J + J.T


def sym_sparse(n, edges, w):
    r = np.concatenate([edges[:, 0], edges[:, 1]])
    c = np.concatenate([edges[:, 1], edges[:, 0]])
    A = sp.coo_matrix((np.concatenate([w, w]).astype(np.float64), (r, c)), shape=(n, n)).tocsr()
    A.sum_duplicates()
    A.eliminate_zeros()
    return A


def rand_edges(rng, n, m):
    e = rng.integers(0, n, size=(m, 2))
    e = e[e[:, 0] != e[:, 1]]
    e = np.sort(e, axis=1)
    return np.unique(e, axis=0)


def problem(kind, seed):
    """(couplings, fields, counts, table): spins when counts is None"""
    rng = np.random.default_rng(seed)
    if kind == "spin_dense":       # 200 spins, half the pairs coupled by -1, 0 or +1: the array kernel
        n = 200
        return sym_dense(rng, n, 0.5, -1, 1), rng.integers(-1, 2, n).astype(np.float64), None, None
    if kind == "spin_sparse":      # 2,000 spins, about 3,000 edges of weight +-1: the sparse kernel
        n = 2000
        e = rand_edges(rng, n, 3000)
        return sym_sparse(n, e, rng.choice([-1.0, 1.0], len(e))), np.zeros(n), None, None
    if kind == "spin_pre":         # 400 spins: a random tree and 40 more edges (many spins of two neighbours or fewer)
        n = 400
        tree = np.array([(int(rng.integers(0, i)), i) for i in range(1, n)])
        e = np.unique(np.sort(np.concatenate([tree, rand_edges(rng, n, 40)]), axis=1), axis=0)
        return sym_sparse(n, e, rng.choice([-1.0, 1.0], len(e))), rng.choice([-1.0, 1.0], n), None, None
    if kind == "swap_dense":       # 120 variables, 4 values of 30 each, full integer couplings and fields
        n, q = 120, 4
        return (sym_dense(rng, n, 1.0, 0, 3), rng.integers(0, 3, size=(n, q)).astype(np.float64), np.full(q, n // q),
                1.0 - np.eye(q))
    if kind == "swap_sparse":      # 1,500 variables, 2 values of 750: a bisection of a sparse random graph
        n = 1500
        e = rand_edges(rng, n, 4500)
        return sym_sparse(n, e, np.ones(len(e))), None, np.array([750, 750]), 1.0 - np.eye(2)
    raise ValueError(kind)


def energy(P, x):
    J, h, counts, table = P
    x = np.asarray(x)
    if counts is None:
        s = x.astype(np.float64)
        return float(0.5 * s @ (J @ s) + h @ s)
    n, q = J.shape[0], len(counts)
    f = 0.0 if h is None else float(h[np.arange(n), x].sum())
    T = table[x]                                           # n x q: table[x_r, v]
    return f + 0.5 * float(np.sum((J @ np.eye(q)[x]) * T))   # sum over r, s of J_rs table[x_r, x_s], halved


def solve(P, steps_a_var, seed, start=None):
    J, h, counts, table = P
    n = J.shape[0]
    kw = dict(fields=h, num_steps=steps_a_var * n, seed=seed)
    if counts is not None:
        kw.update(counts=counts, table=table)
    if start is not None:
        kw["start"] = start
    return np.asarray(pfa.run(J, **kw))


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.int64)).tobytes()).hexdigest()


KINDS = ("spin_dense", "spin_sparse", "swap_dense", "swap_sparse")

if len(sys.argv) == 3 and sys.argv[1] == "--dump":
    rows = []
    for kind in KINDS + ("spin_pre",):
        for seed in (1, 2) if kind != "spin_pre" else (1, 2, 3, 4):
            rows.append(f"{kind} {seed} {sha(solve(problem(kind, seed), 32, 5))}")
    with open(sys.argv[2], "w") as f:
        f.write("\n".join(rows) + "\n")
    print(f"dump: {len(rows)} rows to {sys.argv[2]}")
    sys.exit(0)

print("kernels: spin_dense", "sparse" if isinstance(anneal._spin_form(problem("spin_dense", 1)[0], 200), tuple) else "array",
      "; spin_sparse", "sparse" if isinstance(anneal._spin_form(problem("spin_sparse", 1)[0], 2000), tuple) else "array")

# (T2) a start reproduces exactly
for kind in KINDS:
    P = problem(kind, 11)
    s = solve(P, 32, 5)
    a, b = solve(P, 32, 7, start=s), solve(P, 32, 7, start=s)
    assert np.array_equal(a, b), f"(T2) {kind}: the same start and seed gave two states"
print("(T2) the same problem, seed and start give the same state, on all four kinds")

# (T3) the start reaches the search
for kind in KINDS:
    kept, above = 0, 0
    for i in range(20):
        P = problem(kind, 100 + i)
        good = solve(P, 256, 3)
        eg = energy(P, good)
        warm = solve(P, 16, 9, start=good)
        cold = solve(P, 16, 9)
        kept += energy(P, warm) <= eg + 1e-9
        above += energy(P, cold) > eg + 1e-9
    assert kept == 20, f"(T3) {kind}: the start was not kept: run(start=s) above s on {20 - kept} of 20"
    assert above >= 15, f"(T3) {kind}: the floor run without start was above s on only {above} of 20 (the test cannot tell)"
    print(f"(T3) {kind}: run(start=s) at the floor never above s (20 of 20); without start above s on {above} of 20")

# (T4) a bad start raises ValueError
P2 = problem("spin_dense", 1)
P4 = problem("swap_dense", 1)
bad = [("a wrong length", P2, np.ones(199)), ("a spin not +-1", P2, np.r_[np.ones(199), 0.0]),
       ("a value out of range", P4, np.r_[np.repeat(np.arange(4), 30)[:-1], 4]),
       ("a value not an integer", P4, np.r_[np.repeat(np.arange(4), 30)[:-1], 2.5]),
       ("a count that does not match", P4, np.r_[np.repeat(np.arange(4), 30)[:-1], 0])]
for what, P, st in bad:
    try:
        solve(P, 16, 1, start=st)
    except ValueError:
        continue
    raise AssertionError(f"(T4) {what}: no ValueError")
try:
    pfa.run(np.zeros((3, 3)), fields=np.zeros(3), sizes=np.array([2, 2, 2]), num_steps=64, start=np.zeros(3))
except ValueError as e:
    assert "start" in str(e), f"(T4) sizes: a ValueError, but not about start: {e}"
else:
    raise AssertionError("(T4) a start with sizes: no ValueError")
print("(T4) six bad starts each raised ValueError")

# (T5) through _presolve
elim = 0
for i in range(20):
    P = problem("spin_pre", 200 + i)
    J, h = P[0], P[1]
    pre = anneal._presolve(anneal._spin_form(J, len(h)), h)
    elim += 0 if pre is None else len(h) - len(pre[0])
    st = np.random.default_rng(i).choice([-1, 1], len(h))
    for s0 in (st, solve(P, 64, 3)):
        r = solve(P, 16, 9, start=s0)
        assert energy(P, r) <= energy(P, s0) + 1e-9, f"(T5) spin_pre {200 + i}: the result is above its start"
assert elim > 0, "(T5) _presolve eliminated nothing: the test does not reach it"
print(f"(T5) through _presolve ({elim} spins eliminated over 20 graphs): never above the start, 40 of 40")
print("ok: every test passed")
