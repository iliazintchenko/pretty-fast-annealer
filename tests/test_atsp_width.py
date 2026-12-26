"""Candidate widths on small transforms and tours whose directed costs admit reversal."""
from unittest.mock import patch

import numpy as np

import uhps
from uhps._anneal.tours import _Tour, _atsp_adjust


for n, width in ((8, 8), (32, 17), (8, 0)):
    with np.testing.assert_raises_regex(ValueError, "CANDIDATES"):
        _Tour(np.zeros((n, n)), 4, width)

for seed in range(1, 5):
    for steps in (1, 100):
        tour = uhps.atsp(np.triu(np.ones((4, 4))), num_steps=steps, seed=seed)
        assert sorted(tour) == list(range(4))
        b = {}
        path = uhps.sop(np.ones((5, 5)), num_steps=steps, seed=seed, books=b)
        assert b["record"]["unit"] == "chains" and b["record"]["spent"] == steps, b
        assert path[0] == 0 and path[-1] == 4 and sorted(path) == list(range(5))
        span, order = uhps.nwfsp(np.ones((3, 2), int), num_steps=steps, seed=seed)
        assert span == 4 and sorted(order) == list(range(3))
print("four-city transform, 24 valid results")

# A potential cancels on every closed tour. A single inconsistent arc needs the full transform.
n = 48
rng = np.random.default_rng(13)
D = rng.integers(10, 100, (n, n))
p = rng.integers(-100, 100, n)
C = D + D.T + p[None, :] - p[:, None]
np.fill_diagonal(C, -900)
seen = []
tour = _Tour


def record(matrix, *args, **kwargs):
    seen.append(matrix)
    return tour(matrix, *args, **kwargs)


with patch.object(uhps.anneal, "ATSP_SCHEDULE", n - 1), patch("uhps._anneal.tours._Tour", record):
    order = uhps.atsp(C, num_steps=1000, seed=4)
    assert sorted(order) == list(range(n)) and seen[0].shape == (n, n)
    least = C[~np.eye(n, dtype=bool)].min()
    edges = order, np.roll(order, -1)
    assert seen[0][edges].sum() == 2 * (C[edges] - least).sum()
    C[2, 3] += 1
    assert sorted(uhps.atsp(C, num_steps=1000, seed=4)) == list(range(n))
assert seen[1].shape == (2 * n, 2 * n)

# The two orders share only 0 -> 1. Promote it at both ends, keeping every twin and the base rows.
twin = (np.arange(10) + 5) % 10
alpha = np.column_stack((twin, (twin + 2) % 5 + (twin // 5) * 5)).astype(np.int32)
_, previous = _atsp_adjust(alpha, np.arange(5), None)
order = np.array([0, 1, 4, 3, 2])
rows, edge = _atsp_adjust(alpha, order, previous)
rows = rows.reshape(10, 2)
assert np.array_equal(edge[order + 5], np.roll(order, -1))
assert np.array_equal(edge[edge], np.arange(10))
assert np.array_equal(rows[:, 0], np.where(np.isin(np.arange(10), [5, 1]), edge, twin))
assert np.array_equal(rows.sum(axis=1), twin + edge) and np.array_equal(alpha[:, 0], twin)
