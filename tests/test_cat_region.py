"""Sparse categorical re-anneals gather only the selected rows and preserve the energy of the whole state."""
import tracemalloc
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

from pfa import anneal


sizes = np.tile([2, 3, 4, 3], 1024)
m = int((sizes - 1).sum())
C = sp.diags(np.arange(1., 13.), np.arange(3, 15), shape=(m, m))
C = (C + C.T).tocsr()
with patch.object(anneal, "_entries", wraps=anneal._entries) as entries:
    problem = anneal._Cats(anneal._Form(C, sizes), np.arange(m) % 17 - 50.0, 3.0, 0.25)
assert problem.form.sparse
x = problem.start(np.random.default_rng(42))
energy = problem.fields_of(x)[1]


def search(S):
    return problem.reanneal(S, x, energy, None, 1.0, 8 * len(S), np.random.default_rng(7))


# Overlapping regions, both local kernels, and an isolated variable in the region.
small = np.array([0, 2, 5, 7, 9, 2048])
for S in (small, np.arange(4, 516), np.array([2, 3, 6, 9, 10]), small):
    fixed = np.ones(len(x), dtype=bool)
    fixed[S] = False
    for e, y in search(S):
        assert np.array_equal(y[fixed], x[fixed])
        assert e == problem.fields_of(y)[1]

# After indexing, a small region needs less scratch than even one mask over all couplings.
tracemalloc.start()
search(small)
_, peak = tracemalloc.get_traced_memory()
tracemalloc.stop()
print(f"{len(small)} of {len(x)} variables, {C.nnz} couplings, peak {peak} bytes, {entries.call_count} CSR expansions")
assert peak < C.nnz and entries.call_count == 1
