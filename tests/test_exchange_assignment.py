"""Permutation fields alone determine the optimum when all pair costs are constant."""
from unittest.mock import patch

import numpy as np

import pfa


n = 64
i = np.arange(n)
table = 1 - np.eye(n)
fields = (i[:, None] - i) ** 2
with patch.object(pfa.anneal._Swap, "__init__", side_effect=AssertionError("quadratic exchange")):
    for cost in (1, -1):   # distinct minima, then two rows competing for column zero
        fields[1, 0] = cost
        x = pfa.run(table, fields, counts=np.ones(n, int), table=table, num_steps=1024)
        assert fields[i, x].sum() == 0 and np.array_equal(np.sort(x), i)
