"""Integer objectives exceeding native ranges must never wrap during validation."""
import numpy as np

import uhps


cost, cover = uhps.setcover([[0], [1]], costs=[2**62, 2**62], num_steps=10000000000)
assert cost == 2**63 and list(cover) == [1, 1], (cost, cover)

for p in ([[2**62 + 2], [2**62 + 3]], np.array([[2**63 + 2], [2**63 + 3]], dtype=np.uint64)):
    with np.testing.assert_raises_regex(ValueError, r"2\^31",
                                        msg="out-of-range processing times reached the flow shop kernel"):
        uhps.flowshop(p, num_steps=1000)
print("setcover returned 2**63 and flowshop rejected both overflowing column sums")
