"""qclique(): maximum gamma-quasi-clique against brute force on small random graphs, gamma 1 against clique(), refusals."""
import itertools
import math

import numpy as np

import pfa


def dense(A, S, gamma):
    s = len(S)
    return int(A[np.ix_(S, S)].sum()) // 2 >= math.ceil(gamma * s * (s - 1) / 2 - 1e-9)


def brute(A, gamma):
    n = len(A)
    for s in range(n, 0, -1):
        if any(dense(A, list(S), gamma) for S in itertools.combinations(range(n), s)):
            return s
    return 0


rng = np.random.default_rng(11)
cases = 0
for t in range(24):
    n, p = int(rng.integers(8, 15)), float(rng.uniform(0.2, 0.7))
    gamma = float(rng.choice([0.5, 0.6, 0.75, 0.85, 0.9, 1.0]))
    A = np.triu(rng.random((n, n)) < p, 1)
    A = A | A.T
    e = np.argwhere(np.triu(A, 1))
    if len(e) == 0:
        continue
    size, x = pfa.qclique(e, gamma, vertices=n, num_steps=3_000_000, seed=t)
    S = np.flatnonzero(x).tolist()
    assert len(S) == size and dense(A, S, gamma), (t, size)
    assert size == brute(A, gamma), (t, n, gamma, size, brute(A, gamma))
    cases += 1
print(f"{cases} random graphs (n 8-14, gamma 0.5-1): the brute-force maximum, checked sets")
e = np.argwhere(np.triu(np.random.default_rng(2).random((60, 60)) < 0.5, 1))
assert pfa.qclique(e, 1.0, num_steps=20_000_000)[0] == pfa.clique(e, num_steps=2_000_000)[0]
print("gamma 1: the clique() size")
a = pfa.qclique(e, 0.8, num_steps=5_000_000, seed=9)
b = pfa.qclique(e, 0.8, num_steps=5_000_000, seed=9)
assert a[0] == b[0] and np.array_equal(a[1], b[1])
print("a run is a function of the seed and the budget")
for label, args in (("gamma 0", (e, 0.0)), ("gamma above 1", (e, 1.5)),
                    ("negative index", (np.array([[0, -1]]), 0.9)), ("floats", (e.astype(float), 0.9))):
    try:
        pfa.qclique(*args, num_steps=1000)
        raise AssertionError(("not refused", label))
    except ValueError:
        pass
print("refusals: gamma outside (0, 1], a negative index, float indices")
print("ok: every test passed")
