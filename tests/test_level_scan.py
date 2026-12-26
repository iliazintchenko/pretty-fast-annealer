"""With only one level a cycle can afford a scan, even where its usual coarse share cannot."""
from unittest.mock import patch

import numpy as np

import uhps
from uhps._anneal import counts, levels

J = np.kron(np.eye(5), 1 - np.eye(64))
with patch.object(levels, "_solve", wraps=levels._solve) as solve, \
     patch.object(counts, "_swap_kernel", wraps=counts._swap_kernel) as kernel:
    uhps.anneal.run(J, counts=[64] * 5, table=1 - np.eye(5), num_steps=16640)
assert [(c.args[0].n, c.args[1]) for c in solve.call_args_list] == [(325, 4160)] * 3
# Three doublings per scan, each of two slices of two sweeps.
assert [c.args[5] for c in kernel.call_args_list] == [650] * 18
