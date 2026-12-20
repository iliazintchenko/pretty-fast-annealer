"""cutstock(): few pieces of a total length of 2^31 or more (binpack()'s limit) are cut on types, not sent to binpack()."""
import numpy as np

import pfa

for sizes, demands, rolls in (([1000000], [3000], 3000), ([700000, 400000], [2500, 1500], 3250)):
    k, pats, cnt = pfa.cutstock(sizes, demands, 1000000, cpu_limit=10)
    print("cutstock", sizes, demands, k, pats.tolist(), cnt.tolist())
    assert k == rolls and (pats @ np.array(sizes) <= 1000000).all() and (cnt @ pats == demands).all(), (k, pats, cnt)

print("ok: every test passed")
