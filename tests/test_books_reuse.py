"""A reused diagnostics dictionary describes only the current solver call. (Every entry point given num_steps 0
empties it: tests/test_budget.py.)"""
import numpy as np

import uhps


points = [(0, 0), (1, 0), (1, 1), (0, 1)]
demands = [0, 1, 1, 1]
books = {}
uhps.route(points, demands, 3, num_steps=1, books=books)
assert books["record"]["feasible"]
with np.testing.assert_raises(ValueError):
    uhps.route(points[:3], demands[:3], 3, num_steps=1, books=books)
assert not books, books

# Solver-specific fields must disappear even when the next call succeeds.
uhps.clique([(0, 1)], num_steps=1, books=books)
assert "clique" in books
uhps.route(points, demands, 3, num_steps=1, books=books)
assert set(books) == {"record"} and books["record"]["feasible"], books

# Binding and budget checks can fail before the solver sees its inputs.
with np.testing.assert_raises(TypeError):
    uhps.clique([], weights=None, num_steps=1, seed=42, vertices=None, books=books, unexpected=True)
assert not books, books
