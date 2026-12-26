"""A minimum-degree witness must survive peeling the original graph or a verified minor."""
from itertools import combinations
from unittest.mock import patch

import uhps
from uhps._anneal.bindings import _lib


edges = [(0, 1), (1, 2), (2, 0), (2, 3)]
books = {}
read = _lib.uhps_tw_books


def inflated(h, out):
    read(h, out)
    out[4] = 3


with patch.object(_lib, "uhps_tw_books", inflated):
    w, order = uhps.treewidth(4, edges, num_steps=1000, books=books)
assert w == 2 and books["lower"] is None and all(t["lower"] is None for t in books["walks"])

# Subdivide each edge of a four-clique. Its minimum degree drops to two.
edges = [(i, v) for i, pair in enumerate(combinations(range(4), 2), 4) for v in pair]
d, parent = uhps.treedepth(10, edges, num_steps=10000, books=books)
assert d >= books["lower"] == 4

for work in (1, 1000):
    b, order = uhps.bandwidth([(0, 1), (1, 0), (1, 2), (2, 2)], n=3, num_steps=work, books=books)
    assert b == 1 and books["optimal"]
print("degree certificates checked")
