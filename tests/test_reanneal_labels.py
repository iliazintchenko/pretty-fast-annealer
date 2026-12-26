"""Partial exchanges need only the labels held at the disputed positions."""
from unittest.mock import patch

import numpy as np

from uhps._anneal.counts import _Swap, _swap_kernel


class Table(np.ndarray):
    def __getitem__(self, key):
        result = super().__getitem__(key)
        if result.ndim == 2:
            shapes.append(result.shape)
        return result


for copies in (1, 2):
    rng = np.random.default_rng(8)
    n, q = 2000, 2000 // copies
    counts = np.full(q, copies)
    x = np.repeat(np.arange(q, dtype=np.int32), copies)
    S = np.arange(3, n, 200)
    if copies == 2:
        S[1::2] = S[::2] - 1
        S.sort()
    k = len(np.unique(x[S]))
    a = np.zeros((n, n))
    a[S] = rng.integers(0, 4, (len(S), n))
    a = a + a.T
    np.fill_diagonal(a, 0)
    t = rng.integers(0, 10, (q, q)).astype(float)
    t = t + t.T
    f = np.zeros((n, q))
    f[S] = rng.integers(-10, 10, (len(S), q))
    shapes = []
    problem = _Swap(a, t.view(Table), f, counts, 0., 0.)
    energy = problem.fields_of(x)[1]
    shapes.clear()
    with patch("uhps._anneal.counts._swap_kernel", wraps=_swap_kernel) as kernel:
        states = problem.reanneal(S, x, energy, None, 1., 100, rng)
    assert (n - len(S), k) in shapes and (n - len(S), q) not in shapes, shapes
    args = kernel.call_args.args
    assert args[1].shape == (k, k) and args[4].shape == (len(S), k)
    fixed = np.ones(n, bool)
    fixed[S] = False
    for value, y in states:
        assert np.array_equal(x[fixed], y[fixed]) and np.array_equal(np.bincount(y), counts)
        assert value == problem.fields_of(y)[1]
    print("fixed and local shapes", (n - len(S), k), args[4].shape)
