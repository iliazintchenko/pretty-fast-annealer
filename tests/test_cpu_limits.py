"""Children inherit the outer deadline and can shorten it for their own work."""
import numpy as np

import uhps
from uhps._anneal.loop import _clocked, _entry_t0


@_clocked
def child(num_steps=1, cpu_limit=0.):
    return _entry_t0() + cpu_limit


@_clocked
def parent(num_steps=1, cpu_limit=0.):
    end = _entry_t0() + cpu_limit
    return end, child(cpu_limit=1.), child(num_steps=1), child(cpu_limit=.02), _entry_t0() + cpu_limit


end, longer, inherited, shorter, restored = parent(cpu_limit=.2)
print("nested", end, longer, inherited, shorter, restored)
assert max(abs(t - end) for t in (longer, inherited, restored)) < 1e-9
assert end - .19 < shorter < end

# A stop poll can consume a single event. Neither an outer phase nor finalization may poll past it.
points = np.random.default_rng(1).random((9, 2))
d = np.r_[0, np.ones(8, dtype=int)]
polls, books = [], {}


def stop():
    polls.append(len(polls))
    return len(polls) == 4


uhps.irp(points, d, np.zeros(9), d, np.ones(9), 8, 8, 1, 3, num_steps=20000, seed=1, stop=stop, books=books)
print("polls", len(polls), books["record"]["why"])
assert len(polls) == 4 and books["record"]["why"] == "stop"
