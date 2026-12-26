"""The first facility dive and the route relocations share the caller's process CPU budget: cflp() on an instance
whose relaxed assignment is integral ends within its cpu_limit; lrp() on 1500 customers returns routes within every
capacity at num_steps 1, and under a cpu_limit returns routes (found in about a fifth of it) within that limit; a
cancelled transportation leaves its output untouched; a longer limit is handed down to the location calls, each
shorter."""
import time
from unittest.mock import patch

import numpy as np

import uhps
from budgets import cpu_within
from uhps._anneal.bindings import _lib


# The relaxed assignment is already integral. Its descent scans all pairs across the two depots.
n = 3000
cost = np.where(np.arange(2)[:, None] == np.arange(n) % 2, 0, 100)
t = time.process_time()
v, a = uhps.cflp(np.zeros(2, int), np.full(2, n), np.ones(n, int), cost, num_steps=20000, seed=1, cpu_limit=0.1)
cpu = time.process_time() - t
print("cflp limit 0.1 cpu", cpu, "cost", v, flush=True)
assert v == 0 and np.array_equal(a, np.arange(n) % 2)
cpu_within(cpu, 0.1, full=False)

rng = np.random.default_rng(7)
k, n = 10, 1500
points = rng.uniform(0, 100, (k + n, 2))
q = np.r_[np.zeros(k, int), rng.integers(1, 10, n)]
W = np.full(k, int(q.sum() * 0.6))
O = rng.uniform(20, 80, k)


def check(routes):   # every customer once, each route within the vehicle's and its depot's capacity
    assert sorted(i for _, route in routes for i in route) == list(range(k, n + k))
    loads = np.zeros(k, int)
    for d, route in routes:
        assert 0 <= d < k and q[route].sum() <= 40
        loads[d] += q[route].sum()
    assert (loads <= W).all()


check(uhps.lrp(points, q, 40, k, W, O, vehicle_cost=10., seed=1, num_steps=1))
t = time.process_time()
routes = uhps.lrp(points, q, 40, k, W, O, vehicle_cost=10., seed=1, cpu_limit=0.25)
elapsed = time.process_time() - t
print("lrp limit 0.25 cpu", elapsed, flush=True)
check(routes)
cpu_within(elapsed, 0.25)

# A cancelled transportation must leave the output untouched. Assigning everyone to the cheaper
# depot overloads it, so at least one augmenting path is needed.
lib = _lib
f, s = np.zeros(2, np.int64), np.ones(2, np.int64)
d, c = np.ones(2, np.int64), np.array([0, 0, 1, 1], np.int64)
order = np.array([0, 1, 0, 1], np.int32)
flows = np.full(4, -1, np.int64)
h = lib.uhps_cflms_new(2, 2, f, s, d, c, order, 1, 5, 15, 4)
try:
    lib.uhps_cflms_deadline(h, time.process_time(), 1)
    value = lib.uhps_cflms_flows(h, np.ones(2, np.uint8), flows)
finally:
    lib.uhps_cflms_free(h)
print("expired transportation", value, "flows", flows)
assert np.isnan(value) and (flows == -1).all()

# With time for several trials, check both the initial location and the reassignment of whole routes.
with patch.object(uhps.anneal, "cflp", wraps=uhps.cflp) as locate:
    uhps.lrp(points[:k + 20], q[:k + 20], 40, k, W, O, vehicle_cost=10., num_steps=100, seed=1, cpu_limit=5)
limits = [call.kwargs["cpu_limit"] for call in locate.call_args_list]
assert len(limits) > 1 and 5 > limits[0] > limits[-1] > 0, limits
print("ok")
