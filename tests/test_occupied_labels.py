"""Zero-count values must disappear before building exchange workspaces, and reappear in the output numbering."""
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import uhps
from uhps import anneal


sizes = []
init = anneal._Swap.__init__


def measured(self, *args, **kwargs):
    init(self, *args, **kwargs)
    sizes.append((self.n, self.q, self.kappa.size, self.fields.size))


c = np.zeros(2000, dtype=np.int64)
c[:2] = 64
with patch.object(anneal._Swap, "__init__", measured):
    edges = sp.diags([np.ones(127)] * 2, [-1, 1], format="csr")
    x = uhps.anneal.run(edges, counts=c, table=1.0 - np.eye(2000), num_steps=128 * 64, seed=1)
assert np.array_equal(np.bincount(x, minlength=len(c)), c)
assert sizes and all((q, k, f) == (2, 4, 2 * n) for n, q, k, f in sizes), sizes

# Gaps at the front and inside the domain, including a supplied start and label-specific fields.
held = np.array([1, 4, 5])
counts = np.array([0, 3, 0, 0, 2, 3])
start = np.repeat(np.arange(3), counts[held])
rng = np.random.default_rng(7)
A = np.triu(rng.integers(-5, 6, (8, 8)), 1)
T = rng.integers(-9, 10, (6, 6))
T = T + T.T
F = rng.integers(-20, 20, (8, 6))
for seed in range(1, 5):
    small = uhps.anneal.run(A + A.T, F[:, held], counts=counts[held], table=T[np.ix_(held, held)], start=start, seed=seed, num_steps=1000)
    full = uhps.anneal.run(A + A.T, F, counts=counts, table=T, start=held[start], seed=seed, num_steps=1000)
    assert np.array_equal(full, held[small]), (full, small)
print("exchange workspaces", sizes, "and supplied starts agree with the compact problem")
