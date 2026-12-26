"""A missing-edge budget can admit a vertex with no neighbours in the clique."""
from itertools import combinations, product

import uhps

edges = list(combinations(range(64), 2)) + list(product(range(64, 128), range(128, 192)))
size, x = uhps.kdc(edges, 64, vertices=10000, num_steps=100000, seed=1)
assert size == 65 and x[:64].all(), size
