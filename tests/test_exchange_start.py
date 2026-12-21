"""Fixed-count exchanges must never return a state above the supplied start."""
import numpy as np
from scipy.sparse import csr_matrix

import pfa


H = 2**55
A = np.array([[0., 1.], [1., 0.]])
x = pfa.run(A, fields=[[0, -3], [4, 0]], counts=[1, 1], table=[[H, 0], [0, 0]], start=[0, 1], num_steps=32)
assert x.tolist() == [0, 1], x

# The exchanged state gains 4 on an edge and loses 4 in fields. Only a tiny field
# distinguishes the states. Both energies round to H, including for a genuine improvement.
A = np.array([[0., 1., 1.], [1., 0., 0.], [1., 0., 0.]])
for couplings in (A, csr_matrix(A)):
    for gap in (2.**-54, 0., -2.**-54):
        x = pfa.run(couplings, fields=[[0, gap], [4, 0], [2 * H, H]], counts=[1, 2], table=[[H, 0], [0, -4]],
                    start=[0, 1, 1], num_steps=48)
        assert x.tolist() == ([0, 1, 1] if gap > 0 else [1, 0, 1]), (gap, x)
print("fixed-count exchanges keep a better start and preserve ties and improvements")
