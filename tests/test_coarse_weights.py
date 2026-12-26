"""Pair contraction must preserve a cut even if the sum of the four couplings exceeds the input dtype."""
from unittest.mock import patch

import numpy as np

import uhps
from uhps._anneal import levels

clique = np.arange(128) // 4
J = np.where(clique[:, None] == clique, 64, 0).astype(np.uint8)
np.fill_diagonal(J, 0)
coarse = levels._coarse
checked = []


def check(problem, *args, **kwargs):
    out = coarse(problem, *args, **kwargs)
    child, pairs, singles, values = out
    assert child.A.max() == 256 and np.count_nonzero(child.A) == 64
    # Split every clique into two pairs. The two slack vertices are the singles.
    x = np.tile(np.array([0, 1], dtype=np.int32), 32)
    y = problem.project(child, (pairs, singles, values), x)
    assert child.fields_of(x)[1] == problem.fields_of(y)[1] == 8192
    checked.append(True)
    return out


with patch.object(levels, "_coarse", check):
    uhps.anneal.run(J, counts=[64, 64], table=[[0, 1], [1, 0]], num_steps=2048)
assert checked
