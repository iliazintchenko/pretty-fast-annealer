"""Fixed-count exchanges must never return a state above the supplied start."""
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

import uhps


H = 2**55
A = np.array([[0., 1.], [1., 0.]])
x = uhps.anneal.run(A, fields=[[0, -3], [4, 0]], counts=[1, 1], table=[[H, 0], [0, 0]], start=[0, 1], num_steps=32)
assert x.tolist() == [0, 1], x

# The exchanged state gains 4 on an edge and loses 4 in fields. Only a tiny field
# distinguishes the states. Both energies round to H, including for a genuine improvement.
A = np.array([[0., 1., 1.], [1., 0., 0.], [1., 0., 0.]])
for couplings in (A, csr_matrix(A)):
    for gap in (2.**-54, 0., -2.**-54):
        options = dict(fields=[[0, gap], [4, 0], [2 * H, H]], counts=[1, 2], table=[[H, 0], [0, -4]],
                       start=[0, 1, 1], num_steps=48)
        # The cold walk retains its start on rounded ties. Supply the exchange to test the final guard separately.
        assert uhps.anneal.run(couplings, **options).tolist() == [0, 1, 1]
        with patch("uhps._anneal.counts._swap_search", return_value=np.array([1, 0, 1])):
            x = uhps.anneal.run(couplings, **options)
        assert x.tolist() == ([0, 1, 1] if gap > 0 else [1, 0, 1]), (gap, x)
print("fixed-count exchanges keep a better start and preserve ties and improvements")
