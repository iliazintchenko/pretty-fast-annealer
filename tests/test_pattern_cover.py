"""Full patterns with many ties. An exact cover needs only one live branch per level."""
import tracemalloc

import numpy as np

from uhps._anneal.packing import _bin_cover


sizes = np.arange(1, 6)
demand = np.full(5, 18)
tracemalloc.start()
pack = _bin_cover(sizes, demand, 45, sizes / 45., 6)
_, peak = tracemalloc.get_traced_memory()
tracemalloc.stop()
assert len(pack) == 6
patterns = np.stack([a for a, count in pack])
assert (patterns.sum(axis=0) == demand).all() and (patterns @ sizes == 45).all()
print(f"Exact cover, peak {peak} bytes, patterns {patterns.tolist()}")
assert peak < 2 << 20
