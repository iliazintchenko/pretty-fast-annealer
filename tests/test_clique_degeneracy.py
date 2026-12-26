"""The best suffix of a star meets the degeneracy bound for both missing-edge budgets."""
import uhps


edges = [(0, i) for i in range(1, 100)]
for solve, limit, expected in ((uhps.kdc, 3, 4), (uhps.qclique, 0.75, 2)):
    b = {}
    size, x = solve(edges, limit, num_steps=1_000, books=b)
    assert size == x.sum() == expected
    assert b[solve.__name__] == (100, 0, expected)
    assert b["record"]["status"] == "proven_optimal"
    print(solve.__name__, "proved by peeling", size)
