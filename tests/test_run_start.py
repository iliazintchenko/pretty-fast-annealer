"""run(start=...): the same problem, seed and start give the same state; from a good state s, run(start=s) at the
floor is never above s while the run without start is above s often enough to tell; six bad starts raise ValueError;
through _presolve the result is never above the start. On dense and sparse spins and dense and sparse exchanges, all
on the plain run (RUN_LEVELS 0). Usage: PYTHONPATH=. python3 tests/test_run_start.py (from the repository root); no
data."""
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import uhps
import uhps._anneal.spins
from probes import sym_dense
from uhps import anneal
from uhps._anneal.run import _spin_form

LIBRARY = uhps._anneal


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


def start_problem(kind, seed):
    """(couplings, fields, counts, table): spins when counts is None"""
    rng = np.random.default_rng(seed)
    if kind == "spin_dense":       # 600 spins, half the pairs coupled by -1, 0 or +1: the array kernel (at 200 a run
        n = 600                    # at the floor, 16 steps a spin, reaches a 256-step run's state too often to tell)
        return sym_dense(rng, n, 0.5, -1, 1), rng.integers(-1, 2, n).astype(np.float64), None, None
    if kind == "spin_sparse":      # 2,000 spins, about 3,000 edges of weight +-1: the sparse kernel
        n = 2000
        e = rand_edges(rng, n, 3000)
        return sym_sparse(n, e, rng.choice([-1.0, 1.0], len(e))), np.zeros(n), None, None
    if kind == "spin_pre":         # 400 spins: a random tree and 40 more edges (many spins of at most two neighbours)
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


def start_energy(P, x):
    J, h, counts, table = P
    x = np.asarray(x)
    if counts is None:
        s = x.astype(np.float64)
        return float(0.5 * s @ (J @ s) + h @ s)
    n, q = J.shape[0], len(counts)
    f = 0.0 if h is None else float(h[np.arange(n), x].sum())
    T = table[x]                                           # n x q: table[x_r, v]
    return f + 0.5 * float(np.sum((J @ np.eye(q)[x]) * T))   # sum over r, s of J_rs table[x_r, x_s], halved


def start_solve(P, steps_a_var, seed, start=None):
    J, h, counts, table = P
    n = J.shape[0]
    kw = dict(fields=h, num_steps=steps_a_var * n, seed=seed)
    if counts is not None:
        kw.update(counts=counts, table=table)
    if start is not None:
        kw["start"] = start
    return np.asarray(uhps.anneal.run(J, **kw))


with patch.object(anneal, "RUN_LEVELS", 0):   # the plain run, not by levels
    form = lambda kind, n: "sparse" if isinstance(_spin_form(start_problem(kind, 1)[0], n), tuple) else "array"
    print("kernels: spin_dense", form("spin_dense", 600), "; spin_sparse", form("spin_sparse", 2000), flush=True)
    KINDS = ("spin_dense", "spin_sparse", "swap_dense", "swap_sparse")
    # the same problem, seed and start give the same state
    for kind in KINDS:
        P = start_problem(kind, 11)
        s = start_solve(P, 32, 5)
        a, b = start_solve(P, 32, 7, start=s), start_solve(P, 32, 7, start=s)
        assert np.array_equal(a, b), f"start {kind}: the same start and seed gave two states"
    print("start: the same problem, seed and start give the same state, on all four kinds: ok", flush=True)
    # from a good state s, run(start=s) at the floor is never above s, and without start it is above s often enough to
    # tell
    for kind in KINDS:
        kept_, above = 0, 0
        for i in range(20):
            P = start_problem(kind, 100 + i)
            good = start_solve(P, 256, 3)
            eg = start_energy(P, good)
            warm = start_solve(P, 16, 9, start=good)
            cold = start_solve(P, 16, 9)
            kept_ += start_energy(P, warm) <= eg + 1e-9
            above += start_energy(P, cold) > eg + 1e-9
        assert kept_ == 20, f"start {kind}: run(start=s) above s on {20 - kept_} of 20"
        assert above >= 15, (f"start {kind}: the floor run without start was above s on only {above} of 20 "
                             "(the test cannot tell)")
        print(f"start {kind}: run(start=s) at the floor never above s (20 of 20); without start above s on {above} "
              "of 20: ok", flush=True)
    # a bad start raises ValueError
    P2 = start_problem("spin_dense", 1)
    P4 = start_problem("swap_dense", 1)
    bad = [("a wrong length", P2, np.ones(599)), ("a spin not +-1", P2, np.r_[np.ones(599), 0.0]),
           ("a value out of range", P4, np.r_[np.repeat(np.arange(4), 30)[:-1], 4]),
           ("a value not an integer", P4, np.r_[np.repeat(np.arange(4), 30)[:-1], 2.5]),
           ("a count that does not match", P4, np.r_[np.repeat(np.arange(4), 30)[:-1], 0])]
    for what, P, st in bad:
        try:
            start_solve(P, 16, 1, start=st)
        except ValueError:
            continue
        raise AssertionError(f"start {what}: no ValueError")
    try:
        uhps.anneal.run(np.zeros((3, 3)), fields=np.zeros(3), sizes=np.array([2, 2, 2]), num_steps=64,
                        start=np.zeros(3))
    except ValueError as e:
        assert "start" in str(e), f"start with sizes: a ValueError, but not about start: {e}"
    else:
        raise AssertionError("start with sizes: no ValueError")
    print("start: six bad starts each raised ValueError: ok", flush=True)
    # through _presolve: the result is never above the start
    elim = 0
    for i in range(20):
        P = start_problem("spin_pre", 200 + i)
        J, h = P[0], P[1]
        pre = LIBRARY.spins._presolve(_spin_form(J, len(h)), h)
        elim += 0 if pre is None else len(h) - len(pre[0])
        st = np.random.default_rng(i).choice([-1, 1], len(h))
        for s0 in (st, start_solve(P, 64, 3)):
            r = start_solve(P, 16, 9, start=s0)
            assert start_energy(P, r) <= start_energy(P, s0) + 1e-9, \
                f"start spin_pre {200 + i}: the result is above its start"
    assert elim > 0, "start: _presolve eliminated nothing: the test does not reach it"
    print(f"start: through _presolve ({elim} spins eliminated over 20 graphs): never above the start, 40 of 40: ok",
          flush=True)
print("ok: every test passed")
