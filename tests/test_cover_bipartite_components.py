"""Unweighted cover settles bipartite components before the search, including mixed kernels."""
import uhps


def solve(edges, want, presolve):
    books = {}
    size, x = uhps.cover(edges, num_steps=1, books=books)
    assert size == int(x.sum()) == want, (size, want)
    assert all(x[u] or x[v] for u, v in edges)
    assert books["presolve"] == presolve, books["presolve"]
    if not presolve[1]:
        assert books["record"]["spent"] == 0


# A perfect matching pairs each even vertex to the next odd vertex cyclically.
crown = [(2*i, 2*j+1) for i in range(34) for j in range(34) if i != j]
solve(crown, 34, (0, 0, 34))

# Two complete bipartite graphs joined by an edge between their smaller sides.
# Both colour classes have eight vertices. Matching three disjoint pairs in
# each half attains the cover consisting of the two smaller sides.
bridge = [(i, j) for i in range(5) for j in range(5, 8)]
bridge += [(i, j) for i in range(8, 11) for j in range(11, 16)] + [(5, 8)]
solve(bridge, 6, (0, 0, 6))

# The Petersen graph is the only component left for search.
petersen = [(i, (i + 1) % 5) for i in range(5)] + [(i, 5 + i) for i in range(5)]
petersen += [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
mixed = petersen + [(10 + i, 10 + j) for i, j in crown] + [(78 + i, 78 + j) for i, j in bridge]
books = {}
size, x = uhps.cover(mixed, num_steps=1, books=books)
assert all(x[u] or x[v] for u, v in mixed)
assert size == int(x.sum()) and int(x[10:].sum()) == 40
assert books["presolve"] == (10, 15, 40)
print("ok: minimum covers of the crown and the joined graph, alone and beside an odd component")
