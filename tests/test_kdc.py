"""kdc(): maximum k-defective clique against brute force on small random graphs, k = 0 against clique(), refusals."""
import itertools

import numpy as np

import uhps


def missing(A, S):
    return len(S) * (len(S) - 1) // 2 - int(A[np.ix_(S, S)].sum()) // 2


def brute(A, k):
    n = len(A)
    for s in range(n, 0, -1):
        for S in itertools.combinations(range(n), s):
            if missing(A, list(S)) <= k:
                return s
    return 0


rng = np.random.default_rng(7)
cases = 0
for t in range(24):
    n, p, k = int(rng.integers(8, 15)), float(rng.uniform(0.3, 0.8)), int(rng.integers(0, 6))
    A = np.triu(rng.random((n, n)) < p, 1)
    A = A | A.T
    e = np.argwhere(np.triu(A, 1))
    if len(e) == 0:
        continue
    size, x = uhps.kdc(e, k, vertices=n, num_steps=3_000_000, seed=t)
    S = np.flatnonzero(x).tolist()
    assert len(S) == size and missing(A, S) <= k, (t, size)
    assert size == brute(A, k), (t, n, k, size, brute(A, k))
    cases += 1
print(f"{cases} random graphs (n 8-14, k 0-5): the brute-force maximum, checked sets")
e = np.argwhere(np.triu(np.random.default_rng(2).random((60, 60)) < 0.5, 1))
assert uhps.kdc(e, 0, num_steps=20_000_000)[0] == uhps.clique(e, num_steps=2_000_000)[0]
print("k = 0: the clique() size")
a = uhps.kdc(e, 3, num_steps=5_000_000, seed=9)
b = uhps.kdc(e, 3, num_steps=5_000_000, seed=9)
assert a[0] == b[0] and np.array_equal(a[1], b[1])
print("a run is a function of the seed and the budget")
for label, args in (("k -1", (e, -1)), ("negative index", (np.array([[0, -1]]), 2)), ("floats", (e.astype(float), 2))):
    try:
        uhps.kdc(*args, num_steps=1000)
        raise AssertionError(("not refused", label))
    except ValueError:
        pass
print("refusals: k below 0, a negative index, float indices")
print("ok: every test passed")
