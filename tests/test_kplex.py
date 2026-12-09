"""kplex(): maximum k-plex against brute force on small random graphs, k = 1 against clique(), refusals."""
import itertools

import numpy as np

import pfa


def is_kplex(A, S, k):
    return all(len(S) - 1 - int(A[v, S].sum()) <= k - 1 for v in S)


def brute(A, k):
    n = len(A)
    for s in range(n, 0, -1):
        for S in itertools.combinations(range(n), s):
            if is_kplex(A, list(S), k):
                return s
    return 0


rng = np.random.default_rng(5)
cases = 0
for t in range(24):
    n, p, k = int(rng.integers(8, 15)), float(rng.uniform(0.3, 0.8)), int(rng.integers(1, 5))
    A = np.triu(rng.random((n, n)) < p, 1)
    A = A | A.T
    e = np.argwhere(np.triu(A, 1))
    if len(e) == 0:
        continue
    size, x = pfa.kplex(e, k, vertices=n, num_steps=3_000_000, seed=t)
    S = np.flatnonzero(x).tolist()
    assert len(S) == size and is_kplex(A, S, k), (t, size)
    assert size == brute(A, k), (t, n, k, size, brute(A, k))
    cases += 1
print(f"{cases} random graphs (n 8-14, k 1-4): the brute-force maximum, checked k-plexes")
e = np.argwhere(np.triu(np.random.default_rng(2).random((60, 60)) < 0.5, 1))
assert pfa.kplex(e, 1, num_steps=20_000_000)[0] == pfa.clique(e, num_steps=2_000_000)[0]
print("k = 1: the clique() size")
a = pfa.kplex(e, 3, num_steps=5_000_000, seed=9)
b = pfa.kplex(e, 3, num_steps=5_000_000, seed=9)
assert a[0] == b[0] and np.array_equal(a[1], b[1])
print("a run is a function of the seed and the budget")
for label, args in (("k 0", (e, 0)), ("negative index", (np.array([[0, -1]]), 2)), ("floats", (e.astype(float), 2))):
    try:
        pfa.kplex(*args, num_steps=1000)
        raise AssertionError(("not refused", label))
    except ValueError:
        pass
print("refusals: k below 1, a negative index, float indices")
print("ok: every test passed")
