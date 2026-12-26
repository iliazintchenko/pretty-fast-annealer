"""atsp(): on small random asymmetric matrices (9 cities, with and without the triangle inequality, one with negative
lengths; two symmetric, toured on their own cities) the order visits every city once and its length is the optimum
found by enumeration (every order from city 0); a seed gives the same order, under any process clock; the
transform's tour reads the same length on the matrix as its own.
Usage: PYTHONPATH=. python tests/test_atsp.py"""
import itertools
import os
import sys
import time

import numpy as np

import uhps
from uhps._anneal.tours import _Cycle

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


def length(C, o):
    return C[o, np.roll(o, -1)].sum()


def optimum(C):
    n = len(C)
    return min(length(C, np.array((0,) + p)) for p in itertools.permutations(range(1, n)))


for seed in range(8):
    rng = np.random.default_rng(seed)
    n = 9
    C = rng.integers(0, 1000, (n, n)).astype(float)
    if seed % 3 == 1:   # closed under shortest paths
        for k in range(n):
            C = np.minimum(C, C[:, k:k + 1] + C[k:k + 1, :])
    if seed % 3 == 2:   # negative lengths
        C -= 500
    if seed >= 6:   # symmetric
        C = C + C.T
    o = uhps.atsp(C, num_steps=2000, seed=seed)
    assert sorted(o) == list(range(n)), f"seed {seed}: not a permutation: {o}"
    L, opt = length(C, o), optimum(C)
    assert L == opt, f"seed {seed}: length {L}, optimum {opt}"
    assert np.array_equal(o, uhps.atsp(C, num_steps=2000, seed=seed)), f"seed {seed}: not reproducible"
    print(f"seed {seed}: length {L:.0f} = optimum")
# an asymmetric instance where the reversed tour is much longer: the order's direction is read from the transform
C = np.full((12, 12), 100.0)
for i in range(12):
    C[i, (i + 1) % 12] = 1.0
o = uhps.atsp(C, num_steps=2000, seed=1)
assert length(C, o) == 12, f"the ring 0 -> 1 -> ... read as {o}"
print("ring: length 12 in the matrix's direction")
# A single chain can leave entries separated from their exits in the symmetric transform.
for seed in range(1, 5):
    order = uhps.atsp(np.triu(np.ones((64, 64))), num_steps=1, seed=seed)
    assert np.array_equal(np.sort(order), np.arange(64))
# a run is a function of the seed and num_steps: the same order under process clocks of uneven ticks
real = time
timed = [mod for name, mod in sys.modules.items() if name.startswith("uhps._anneal.") and getattr(mod, "time", None) is time]


class Ticks:   # the time module, its process clock advancing by uneven ticks drawn from a seed
    def __init__(self, seed): self.t, self.rng = 0.0, np.random.default_rng(seed)
    def process_time(self): self.t += self.rng.uniform(1e-4, 1e-2); return self.t
    def __getattr__(self, k): return getattr(real, k)


rng = np.random.default_rng(7)
P = rng.uniform(0, 1000, (80, 2))
C = np.floor(np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)) + rng.uniform(0, 300, (80, 80)))
np.fill_diagonal(C, 0)
orders = []
for clock in range(3):
    for mod in timed:
        mod.time = Ticks(clock)
    orders.append(uhps.atsp(C, num_steps=20000, seed=3))
for mod in timed:
    mod.time = real
assert all(np.array_equal(orders[0], o) for o in orders[1:]), [length(C, o) for o in orders]
print(f"80 cities: the same order (length {length(C, orders[0]):.0f}) under three clocks")
# the independent runs share num_steps, each run's first descent within its part: 401 cities of a zero matrix (every
# descent 802 chains, nothing to shorten), num_steps 802 and CPU for four runs: the runs' work at most num_steps
spent, init = [], _Cycle.__init__
def counted(self, n, d, *a, **k):
    spent.append(d["books"])
    return init(self, n, d, *a, **k)
_Cycle.__init__ = counted
o = uhps.atsp(np.zeros((401, 401)), num_steps=802, seed=1, cpu_limit=30.0)
_Cycle.__init__ = init
work = sum(b["spent"] for b in spent)
assert sorted(o.tolist()) == list(range(401)) and work <= 802, (len(spent), [b["spent"] for b in spent])
print(f"401 cities, num_steps 802 with CPU for four runs: {len(spent)} run(s), {work} chains")
print("ok")
