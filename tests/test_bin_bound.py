"""Check L2 and capacity bounds at all integer thresholds, including unsorted sizes, ties and multiplicities."""
import time

import numpy as np

from uhps._anneal.packing import _bin_bound


def bound(items, C):
    big = sum(w > C // 2 for w in items)
    best = 0
    for a in range(C // 2 + 1):
        free = sum(C - w for w in items if C // 2 < w <= C - a)
        need = sum(w for w in items if a <= w <= C // 2)
        best = max(best, big + max(0, (need - free + C - 1) // C))
        if a:
            best = max(best, -(-sum(w >= a for w in items) // (C // a)))
    return best


rng = np.random.default_rng(17)
for C in range(1, 49):
    w = rng.integers(1, C + 1, 31)
    d = rng.integers(1, 8, len(w))
    assert _bin_bound(w, C) == bound(w.tolist(), C)
    assert _bin_bound(w, C, d) == bound(np.repeat(w, d).tolist(), C)

# Cutting stock can have nearly 2**62 units in a few types.
assert _bin_bound([1, 3], 5, [2**62 - 4, 1]) == (2**62 + 3) // 5
assert _bin_bound([1, 2], 2**62, [2**62 - 3, 1]) == 1

# Every item fits in half a bin, so L2 reduces to the volume bound.
w = np.arange(1, 50_001)
t = time.process_time()
answer = _bin_bound(w, 100_000)
elapsed = time.process_time() - t
print(f"{len(w)} distinct sizes, L2 {answer}, {elapsed:.6f} CPU s")
assert answer == 12_501 and elapsed < 1.0
