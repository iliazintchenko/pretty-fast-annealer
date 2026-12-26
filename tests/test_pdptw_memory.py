"""All pickups need service at the same instant, so every pair needs its own route."""
import sys

import numpy as np

import uhps


def peak_kib():
    with open("/proc/self/status") as status:
        return next(int(line.split()[1]) for line in status if line.startswith("VmPeak:"))


k = 512
p = np.arange(1, k + 1)
points = np.zeros((2 * k + 1, 2))
points[p + k, 0] = 1
windows = np.zeros((len(points), 3))
windows[:, 1] = 1000
windows[p] = (0, 0, 100)
pairs = np.column_stack((p, p + k))
demands = np.r_[0, np.ones(k, int), -np.ones(k, int)]
if sys.platform == "linux":
    start = peak_kib()
routes = uhps.pdptw(points, demands, 1, pairs, windows=windows, num_steps=1, seed=1)
assert sorted(routes) == pairs.tolist()
if sys.platform == "linux":
    # Include the dense distance and candidate setup. Count reserved space even for untouched route slots.
    extra = peak_kib() - start
    print(f"{k} pairs, {len(routes)} routes, peak address space grew by {extra} KiB")
    assert extra < 72 * 1024, extra
