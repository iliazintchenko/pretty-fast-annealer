"""A partial final region fits the run, and one with no room yields without ending the run."""
import numpy as np

import uhps
from uhps._anneal.drive import _opening
from uhps._anneal.spins import _Spins, _region_move

J = np.ones((64, 64)) - np.eye(64)
books = {}
uhps.anneal.run(J, num_steps=1024, books=books)
record = books["record"]
assert record["why"] == "num_steps" and record["spent"] == 1024, record
print("spin work", record["spent"])

# The loss calculation and region construction alone cost 64 + 4.
p = _Spins(J, np.zeros(64), 3., 0.25)
rng = np.random.default_rng(42)
x = np.ones(64, dtype=np.float32)
e = p.half_fields(x)[1]
with _opening(67) as refused:
    _, _, work = _region_move(p, rng).go(e, x, rng, 1)
    assert work == 0 and not refused()
