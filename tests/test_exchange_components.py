"""A binary fold can balance counts across independently improving components."""
import numpy as np
from scipy.sparse import csr_matrix

from uhps._anneal.counts import _Swap


for sizes, want in [([2]*4, "11001100"), ([2]*4 + [4], "111100110000")]:
    group = np.repeat(np.arange(len(sizes)), sizes)
    A = 10. * ((group[:, None] == group) - np.eye(len(group)))
    target = np.array(list(want), np.int32)
    f = (target[:, None] != np.arange(2)).astype(float)
    for coupling in (A, csr_matrix(A)):
        p = _Swap(coupling, 1. - np.eye(2), f, np.bincount(target), 3., .25)
        x = np.repeat(np.array([0, 1], np.int32), len(target) // 2)
        cost = np.count_nonzero(x != target)
        gain = p.fold(x, 1 - x)
        assert gain == -cost and np.array_equal(x, target), (gain, x)
    print("binary component fold lowered cost", cost, "to 0 with counts", np.bincount(x))
