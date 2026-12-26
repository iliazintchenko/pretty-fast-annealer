"""cds(): minimum (weighted) connected dominating set against brute force on small graphs, known families."""
import itertools

import numpy as np

import uhps


def is_cds(A, S):
    n = len(A)
    if not S:
        return False
    if not all(v in S or A[v, S].any() for v in range(n)):
        return False
    seen, todo = {S[0]}, [S[0]]
    while todo:
        v = todo.pop()
        for u in S:
            if A[v, u] and u not in seen:
                seen.add(u); todo.append(u)
    return len(seen) == len(S)


def brute(A, w):
    n, best = len(A), np.inf
    for s in range(1, n + 1):
        for S in itertools.combinations(range(n), s):
            if w[list(S)].sum() < best and is_cds(A, list(S)):
                best = w[list(S)].sum()
    return best


def connected(A):
    return is_cds(A, list(range(len(A))))


rng = np.random.default_rng(12)
cases = 0
while cases < 30:
    n, p = int(rng.integers(5, 12)), float(rng.uniform(0.15, 0.6))
    A = np.triu(rng.random((n, n)) < p, 1)
    A = A | A.T
    if not connected(A):
        continue
    e = np.argwhere(np.triu(A, 1))
    w = np.ones(n) if cases % 2 == 0 else rng.integers(1, 20, n).astype(float)
    W, x = uhps.cds(e, weights=None if cases % 2 == 0 else w, vertices=n, num_steps=2_000_000, seed=cases)
    S = np.flatnonzero(x).tolist()
    assert is_cds(A, S) and abs(W - w[S].sum()) < 1e-9, (cases, W)
    assert abs(W - brute(A, w)) < 1e-9, (cases, n, W, brute(A, w))
    cases += 1
print(f"{cases} random connected graphs (n 5-11, unit and integer weights): the brute-force minimum, checked sets")

path = np.array([(i, i + 1) for i in range(29)])
assert uhps.cds(path, num_steps=1_000_000)[0] == 28   # the inner vertices: all cut vertices
cycle = np.vstack([path, [(29, 0)]])
assert uhps.cds(cycle, num_steps=1_000_000)[0] == 28
star = np.array([(0, i) for i in range(1, 20)])
assert uhps.cds(star, num_steps=1_000_000)[0] == 1
K = np.argwhere(np.triu(np.ones((8, 8)), 1))
wk = np.arange(8, 0, -1).astype(float)
W, x = uhps.cds(K, weights=wk, num_steps=1_000_000)
assert W == 1.0 and x[7] == 1   # one vertex, the lightest
W, x = uhps.cds(np.zeros((0, 2), dtype=np.int64), vertices=1, num_steps=1000)
assert W == 1.0 and x.tolist() == [1]
print("path, cycle, star, complete and one-vertex graphs: known minima")

e = np.argwhere(np.triu(np.random.default_rng(3).random((300, 300)) < 0.03, 1))
a, b = uhps.cds(e, vertices=300, num_steps=5_000_000, seed=4), uhps.cds(e, vertices=300, num_steps=5_000_000, seed=4)
assert a[0] == b[0] and (a[1] == b[1]).all()
print("the same seed, the same set")

for bad in (lambda: uhps.cds(np.array([(0, 1), (2, 3)]), num_steps=10**14),                    # disconnected
            lambda: uhps.cds(path, weights=np.ones(29), num_steps=10**14),                              # weights' length
            lambda: uhps.cds(path, weights=np.r_[np.ones(29), 0.0], num_steps=10**14),                  # a zero weight
            lambda: uhps.cds(path, vertices=10, num_steps=10**14),                              # an index past vertices
            lambda: uhps.cds(np.array([(0.5, 1.0)]), num_steps=10**14)):                        # non-integer edges
    try:
        bad()
    except ValueError:
        continue
    raise AssertionError("not refused")
print("refusals: disconnected graphs, bad weights, bad indices")
print("ok: every test passed")
