"""Fragment search skips empty graphs and does not rescan the block for each component."""
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph

from uhps._anneal.counts import _Swap
from uhps._anneal.levels import _mended


n = 512
i = np.arange(n)
x = (i % 2).astype(np.int32)
components = csgraph.connected_components
scans = []


class Labels(np.ndarray):
    def __eq__(self, other):
        scans.append(len(self))
        return np.asarray(self) == other


def counted(*args, **kwargs):
    k, labels = components(*args, **kwargs)
    return k, labels.view(Labels)


for positive in (False, True):
    # A negative cycle, then a single positive edge across the cut. Every block is still all singletons.
    w = -np.ones(n)
    if positive:
        w[0] = 1
    A = sp.csr_matrix((w, (i, (i + 1) % n)), shape=(n, n))
    problem = _Swap(A + A.T, 1.0 - np.eye(2), np.zeros((n, 2)), np.bincount(x), 3.0, 0.25)
    with patch.object(csgraph, "connected_components", side_effect=counted) as calls:
        assert np.array_equal(_mended(problem, x), x)
        assert positive or not calls.called, "searched fragments without a positive edge"
    assert sum(scans) <= n, sum(scans)
print("no component search on the negative cycle, no repeated component masks on the mixed cycle")
