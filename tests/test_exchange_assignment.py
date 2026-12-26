"""Permutation fields alone determine the optimum when all pair costs are constant."""
from unittest.mock import patch

import numpy as np

import uhps
from uhps._anneal.counts import _Swap


n = 64
i = np.arange(n)
table = 1 - np.eye(n)
fields = (i[:, None] - i) ** 2
with patch.object(_Swap, "__init__", side_effect=AssertionError("quadratic exchange")):
    for cost in (1, -1):   # distinct minima, then two rows competing for column zero
        fields[1, 0] = cost
        x = uhps.anneal.run(table, fields, counts=np.ones(n, int), table=table, num_steps=1024)
        assert fields[i, x].sum() == 0 and np.array_equal(np.sort(x), i)

    # The competing rows require an assignment even when several slots have the same value.
    for J, T in ((table, np.ones((2, 2))), (np.zeros_like(table), np.eye(2))):
        costs = np.column_stack((np.zeros(n), i + 1))
        x = uhps.anneal.run(J, costs, counts=[32, 32], table=T, num_steps=1024)
        assert x.tolist() == [1] * 32 + [0] * 32

    with patch("scipy.optimize.linear_sum_assignment", side_effect=AssertionError("expanded slots")):
        for limit in (0, 1):
            x = uhps.anneal.run(J, costs, counts=[60, 4], table=T, num_steps=1024, cpu_limit=limit)
            assert x.tolist() == [1] * 4 + [0] * 60
