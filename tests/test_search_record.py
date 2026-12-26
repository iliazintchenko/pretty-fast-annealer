"""Account for walks outside the scheduler and distinguish termination from cleanup."""
import time
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import uhps
from uhps._anneal.bindings import _lib
from uhps._anneal.loop import _clocked, _end, _report


# Six neighbours per spin, with an odd cycle to require a walk. Stop partway through a native batch.
n = 600
u = np.arange(n)
v = (u[:, None] + [1, 7, 30]) % n
J = sp.csr_matrix((np.ones(v.size), (u.repeat(3), v.ravel())), shape=(n, n))
books, flips = {}, []
advance = _lib.uhps_breakout


def counted(*args):
    flips.append(advance(*args))
    return flips[-1]


with patch.object(_lib, "uhps_breakout", counted):
    uhps.anneal.run(J + J.T, num_steps=12345, seed=1, books=books)
r = books["record"]
print("Native flips", sum(flips), "recorded", r["spent"], r["why"])


@_clocked(stop=True)
def route(num_steps=10, cpu_limit=0.):
    if not _end(cpu_limit, 1.)():
        _report(3, why="target")


reasons = []
for stop in (True, False):
    # The clock passes the limit between the final poll and the return.
    with patch.object(time, "process_time", side_effect=[1., 3.] if stop else [1., 1.1, 3.]):
        route(cpu_limit=1., stop=lambda: stop, books=books)
    reasons.append(books["record"]["why"])
print("Reasons after cleanup", reasons)
assert r["spent"] == sum(flips) == 12345 and r["why"] == "num_steps"
assert reasons == ["stop", "target"]
