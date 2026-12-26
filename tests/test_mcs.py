"""mcs()'s tests: optima by enumeration of injective maps on small random graphs (unlabelled and labelled, either
graph the larger), a graph hidden in a larger one under a permutation (found whole), a complete graph against an
empty one, an edge and a vertex in a path of a million vertices, determinism for a seed and a budget, validation.
Every returned map is checked here to be a common induced subgraph of the size returned.
Usage: PYTHONPATH=. python tests/test_mcs.py"""
import itertools
import time
from unittest.mock import patch

import numpy as np

import uhps


def rand_graph(n, p, r):
    A = np.triu(r.random((n, n)) < p, 1)
    return np.argwhere(A)


def adj(n, E):
    A = np.zeros((n, n), dtype=bool)
    if len(E):
        A[E[:, 0], E[:, 1]] = A[E[:, 1], E[:, 0]] = True
    return A


def valid(n1, E1, n2, E2, f, l1=None, l2=None):
    u = np.flatnonzero(f >= 0); v = f[u]
    A1, A2 = adj(n1, E1), adj(n2, E2)
    ok = len(set(v.tolist())) == len(v) and (v < n2).all() and np.array_equal(A1[np.ix_(u, u)], A2[np.ix_(v, v)])
    return ok and (l1 is None or (np.asarray(l1)[u] == np.asarray(l2)[v]).all())


def optimum(n1, E1, n2, E2, l1=None, l2=None):
    A1, A2 = adj(n1, E1), adj(n2, E2)
    l1 = np.zeros(n1, int) if l1 is None else np.asarray(l1); l2 = np.zeros(n2, int) if l2 is None else np.asarray(l2)
    for k in range(min(n1, n2), 0, -1):
        for S in itertools.combinations(range(n1), k):
            for T in itertools.permutations(range(n2), k):
                if (l1[list(S)] == l2[list(T)]).all() and np.array_equal(A1[np.ix_(S, S)], A2[np.ix_(T, T)]):
                    return k
    return 0


def solve(n1, E1, n2, E2, **kw):
    kw.setdefault("num_steps", 30_000_000)
    s, f = uhps.mcs(n1, E1, n2, E2, **kw)
    assert f.shape == (n1,) and int((f >= 0).sum()) == s, (s, f)
    assert valid(n1, E1, n2, E2, f, kw.get("labels1"), kw.get("labels2")), f
    return s, f


# Keep the deadline inside a single native slice.
g = rand_graph(20, .3, np.random.default_rng(42))
h = rand_graph(25, .3, np.random.default_rng(43))
with patch.object(uhps.anneal, "MCS_UNIT", 1e12):
    t = time.process_time()
    size, f = uhps.mcs(20, g, 25, h, seed=1, cpu_limit=.05)
    elapsed = time.process_time() - t
print("mcs long slice limit 0.05 cpu", elapsed)
assert elapsed <= .1005 and size == (f >= 0).sum() and valid(20, g, 25, h, f)

r = np.random.default_rng(5)
for t in range(12):   # optima by enumeration
    n1, n2 = int(r.integers(3, 6)), int(r.integers(3, 7))
    E1, E2 = rand_graph(n1, 0.5, r), rand_graph(n2, 0.4, r)
    lab = t % 3 == 2
    l1 = r.integers(0, 2, n1) if lab else None
    l2 = r.integers(0, 2, n2) if lab else None
    kw = dict(labels1=l1, labels2=l2) if lab else {}
    s, _ = solve(n1, E1, n2, E2, seed=t, **kw)
    assert s == optimum(n1, E1, n2, E2, l1, l2), (t, s)

n2 = 60   # a graph hidden in a larger one: found whole
E2 = rand_graph(n2, 0.3, r)
sub = r.permutation(n2)[:25]
A2 = adj(n2, E2)
E1 = np.argwhere(np.triu(A2[np.ix_(sub, sub)], 1))
s, f = solve(25, E1, n2, E2, seed=1)
assert s == 25, s

s, _ = solve(8, rand_graph(8, 1.1, r), 6, np.zeros((0, 2), int), seed=2)   # complete against empty: one vertex
assert s == 1, s

n1, n2 = 30, 25   # the larger graph first, labels
E1, E2 = rand_graph(n1, 0.2, r), rand_graph(n2, 0.2, r)
l1, l2 = r.integers(0, 3, n1), r.integers(0, 3, n2)
a = solve(n1, E1, n2, E2, labels1=l1, labels2=l2, num_steps=20_000_000, seed=3)
b = solve(n1, E1, n2, E2, labels1=l1, labels2=l2, num_steps=20_000_000, seed=3)
assert a[0] == b[0] and np.array_equal(a[1], b[1])   # determinism
bk = {}
solve(n1, E1, n2, E2, num_steps=20_000_000, seed=4, books=bk)
assert bk["walks"] and bk["spent"] > 0

# The closing edge rules out keeping both endpoints. No walk fits the budget.
n = 4096
path = [(i, i + 1) for i in range(n - 1)]
s, f = uhps.mcs(n, path, n, path + [(0, n - 1)], labels1=range(n), labels2=range(n), num_steps=1_000_000, books=bk)
assert s == n - 1 and (f >= 0).sum() == s and (f[0] == -1 or f[-1] == -1), s
assert np.all((f == -1) | (f == np.arange(n))) and bk["record"]["status"] == "proven_optimal"

# Without labels the identity is just one injection. Its cover cannot certify the full search.
s, f = uhps.mcs(n, path, n, path + [(0, n - 1)], num_steps=1_000_000, books=bk)
assert s == n - 1 and (f >= 0).sum() == s and (f[0] == -1 or f[-1] == -1), s
assert np.all((f == -1) | (f == np.arange(n))) and bk["record"]["status"] == "feasible"

# Only shared labels need to be unique. Compare edges after aligning the vertices.
s, f = uhps.mcs(5, [(0, 2), (2, 0), (1, 3)], 4, [(0, 2), (2, 3)],
               labels1=[7, 2, 4, 2, 5], labels2=[4, 5, 7, 6], num_steps=1)
assert s == 3 and f.tolist() == [2, -1, 0, -1, 1], (s, f)

n2 = 1_000_000   # an edge and a vertex into a path of a million: the larger graph by its neighbour lists, no n2 x n2 matrix
P2 = np.stack([np.arange(n2 - 1), np.arange(1, n2)], axis=1)
s, f = uhps.mcs(3, [[0, 1]], n2, P2, num_steps=10**9, seed=1)
assert s == 3 and abs(f[0] - f[1]) == 1 and min(abs(f[2] - f[0]), abs(f[2] - f[1])) > 1, (s, f)

for bad in (lambda: uhps.mcs(0, [], 3, [], num_steps=10**14), lambda: uhps.mcs(3, [[0, 0]], 3, [], num_steps=10**14), lambda: uhps.mcs(3, [[0, 3]], 3, [], num_steps=10**14),
            lambda: uhps.mcs(3, [], 3, [], labels1=[0, 1, 2], num_steps=10**14),
            lambda: uhps.mcs(3, [], 3, [], labels1=[0], labels2=[0], num_steps=10**14)):
    try:
        bad()
    except ValueError:
        pass
    else:
        raise AssertionError("no ValueError")
print("ok: every test passed")
