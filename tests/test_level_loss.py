"""An additive constant cannot cause projection loss. Recursive splits share the remaining steps."""
from unittest.mock import patch

import numpy as np

import uhps
from uhps._anneal import levels

with patch.object(levels, "_halved", wraps=levels._halved) as halve:
    for n in (256, 512):   # no contraction, then one contraction
        J = 1 - np.eye(n)
        kw = dict(counts=[n // 4] * 4, num_steps=52 * n)
        x = uhps.anneal.run(J, table=-np.eye(4), **kw)
        assert not halve.called
        assert np.array_equal(x, uhps.anneal.run(J, table=1 - np.eye(4), **kw))

problem = levels._Swap(1 - np.eye(256), 1 - np.eye(4), np.zeros((256, 4)), np.full(4, 64), 0., 0)
with patch.object(levels, "_levels", wraps=levels._levels) as solve:
    y = levels._halved(problem, 9984, np.random.default_rng(42))
assert np.array_equal(np.bincount(y), problem.counts)
assert [(c.args[0].n, c.args[1]) for c in solve.call_args_list] == [(256, 4992), (128, 2496), (128, 2496)]
