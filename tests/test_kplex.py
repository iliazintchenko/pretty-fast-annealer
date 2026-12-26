"""kplex(): maximum k-plex against brute force on small random graphs, k = 1 against clique(), refusals."""
import time
from unittest.mock import patch

import numpy as np

import uhps
from uhps._anneal.bindings import _lib
from budgets import cpu_within
from oracles import largest


def is_kplex(A, S, k):
    return all(len(S) - 1 - int(A[v, S].sum()) <= k - 1 for v in S)


def brute(A, k):
    return largest(len(A), lambda S: is_kplex(A, list(S), k))


def test_unpeeled_graph():
    # In a cycle each vertex has the two neighbours needed to improve on an edge.
    # The walk and the reductions can share the original adjacency lists.
    edges = np.array([(i, (i + 1) % 6) for i in range(6)])
    lib = _lib
    for solve, limit in ((uhps.kplex, 1), (uhps.kdc, 0), (uhps.qclique, 1.0)):
        books = {}
        with patch.object(lib, "uhps_clique_csr", wraps=lib.uhps_clique_csr) as build:
            size, x = solve(edges, limit, num_steps=10_000, books=books)
        assert books[solve.__name__] == (6, 6, 2)
        assert size == x.sum() == 2 and any(x[u] and x[v] for u, v in edges)
        assert build.call_count == 1, (solve.__name__, build.call_count)
    print("kplex, kdc and qclique each built the unpeeled graph once")


def test_long_slice():   # a nominal work slice can last longer than the remaining process time
    A = np.triu(np.random.default_rng(37).random((60, 60)) < 0.5, 1)
    edges = np.argwhere(A)
    with patch.object(uhps.anneal, "KPLEX_UNIT", 5e11):
        start = time.process_time()
        size, x = uhps.kplex(edges, 2, vertices=60, seed=1, cpu_limit=.05)
        elapsed = time.process_time() - start
    print("kplex long slice limit 0.05 cpu", elapsed)
    cpu_within(elapsed, .05, full=False)
    assert size == x.sum() and is_kplex(A | A.T, np.flatnonzero(x), 2)


def test_brute_force():
    rng = np.random.default_rng(5)
    cases = 0
    for t in range(24):
        n, p, k = int(rng.integers(8, 15)), float(rng.uniform(0.3, 0.8)), int(rng.integers(1, 5))
        A = np.triu(rng.random((n, n)) < p, 1)
        A = A | A.T
        e = np.argwhere(np.triu(A, 1))
        if len(e) == 0:
            continue
        size, x = uhps.kplex(e, k, vertices=n, num_steps=3_000_000, seed=t)
        S = np.flatnonzero(x).tolist()
        assert len(S) == size and is_kplex(A, S, k), (t, size)
        assert size == brute(A, k), (t, n, k, size, brute(A, k))
        cases += 1
    print(f"{cases} random graphs (n 8-14, k 1-4): the brute-force maximum, checked k-plexes")


def test_clique_seed_refusals():
    e = np.argwhere(np.triu(np.random.default_rng(2).random((60, 60)) < 0.5, 1))
    assert uhps.kplex(e, 1, num_steps=20_000_000)[0] == uhps.clique(e, num_steps=2_000_000)[0]
    print("k = 1: the clique() size")
    a = uhps.kplex(e, 3, num_steps=5_000_000, seed=9)
    b = uhps.kplex(e, 3, num_steps=5_000_000, seed=9)
    assert a[0] == b[0] and np.array_equal(a[1], b[1])
    print("a run is a function of the seed and the budget")
    for label, args in (("k 0", (e, 0)), ("negative index", (np.array([[0, -1]]), 2)),
                        ("floats", (e.astype(float), 2))):
        try:
            uhps.kplex(*args, num_steps=1000)
            raise AssertionError(("not refused", label))
        except ValueError:
            pass
    print("refusals: k below 1, a negative index, float indices")


if __name__ == "__main__":
    test_unpeeled_graph()
    test_long_slice()
    test_brute_force()
    test_clique_seed_refusals()
    print("ok: every test passed")
