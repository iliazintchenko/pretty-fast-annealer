"""A reused diagnostics dictionary describes only the current solver call."""
import inspect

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

for name, solve in inspect.getmembers(uhps, inspect.isfunction):
    params = inspect.signature(solve).parameters
    if "books" not in params:
        continue
    books.update(record={"feasible": True}, log=[1])
    required = {k: None for k, p in params.items() if p.default is p.empty}
    with np.testing.assert_raises_regex(ValueError, "num_steps"):
        solve(**required, num_steps=0, books=books)
    assert not books, (name, books)
