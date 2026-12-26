"""sop(): on small random instances (9 cities, random precedences in TSPLIB's form: matrix[i, j] = -1 when j must come
before i; one with none but the ends', toured by atsp()) the path runs from city 0 to city 8, keeps every precedence, and its length is the optimum found by
enumeration of the feasible orders; a seed gives the same path.
Usage: PYTHONPATH=. python tests/test_sop.py"""
import itertools
import os

import numpy as np

import uhps

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))
n = 9
for seed in range(6):
    rng = np.random.default_rng(seed)
    C = rng.integers(1, 100, (n, n)).astype(float)
    np.fill_diagonal(C, 0)
    C[1:, 0] = -1; C[n - 1, :n - 1] = -1
    for _ in range(4 + seed if seed < 5 else 0):   # j before i, a random pair i > j in the middle (seed 5: none)
        i, j = sorted(rng.choice(np.arange(1, n - 1), 2, replace=False))[::-1]
        C[i, j] = -1
    before = [(i, j) for i in range(n) for j in range(n) if C[i, j] == -1]
    def ok(o):
        pos = {v: k for k, v in enumerate(o)}
        return all(pos[j] < pos[i] for i, j in before)
    def length(o):
        return sum(C[o[k], o[k + 1]] for k in range(n - 1))
    opt = min(length((0,) + p + (n - 1,)) for p in itertools.permutations(range(1, n - 1)) if ok((0,) + p + (n - 1,)))
    o = uhps.sop(C, num_steps=200, seed=seed)
    assert sorted(o) == list(range(n)) and o[0] == 0 and o[-1] == n - 1, f"seed {seed}: not a path from 0 to {n - 1}: {o}"
    assert ok(list(o)), f"seed {seed}: a precedence is broken: {o}"
    assert length(o) == opt, f"seed {seed}: length {length(o)}, optimum {opt}"
    assert np.array_equal(o, uhps.sop(C, num_steps=200, seed=seed)), f"seed {seed}: not reproducible"
    print(f"seed {seed}: {len(before) - 2 * n + 3} precedences in the middle, length {length(o):.0f} = optimum")
print("ok")
