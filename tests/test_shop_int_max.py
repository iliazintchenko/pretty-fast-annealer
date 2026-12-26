"""A first complete job-shop schedule can have the largest native makespan."""
from unittest.mock import patch

import numpy as np

import uhps
from uhps._anneal.bindings import _lib
from uhps._anneal.scheduling import _Shop

limit = np.iinfo(np.int32).max
machines = np.array([[0, 1], [1, 0]], dtype=np.int32)
durations = np.array([[1, limit - 1]] * 2, dtype=np.int32)
shop = _Shop(machines, durations, 1)
lib = _lib
orders = np.zeros(4, dtype=np.int32)
assert lib.uhps_shop_start(2, 2, shop.mach, shop.dur, 42, 8, orders) == limit
assert orders.tolist() == [0, 1, 1, 0], orders

# Stop at the start on each call. The second call must resume the same window.
shop.cpu_end = 1e-15
with patch.object(lib, "uhps_shop_start", wraps=lib.uhps_shop_start) as draw:
    for _ in range(2):
        shop.window_step(np.inf, None, np.random.default_rng(42), 1)
    assert draw.call_count == 1, draw.call_count
assert shop.best() == (limit, [[0, 1], [1, 0]])
assert uhps.shop(machines, durations, num_steps=1) == shop.best()
print("shop start and resumed window", shop.best())
