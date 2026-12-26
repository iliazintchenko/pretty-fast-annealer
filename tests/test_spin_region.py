"""The spin region move: once its region has grown past a quarter of the spins it is stalled, and a new best (found by
another move) brings back the smallest region, so the move works again from it."""
import numpy as np

from uhps._anneal.run import _spin_form
from uhps._anneal.spins import SPIN_REGION, _Spins, _region_move

n = 64   # every coupling -1, every field -2: all spins +1 is the lowest state
J = -np.ones((n, n))
np.fill_diagonal(J, 0.0)
p = _Spins(_spin_form(J, n), np.full(n, -2.0), 3.0, 0.25)
rng = np.random.default_rng(1)
move = _region_move(p, rng)

x = -np.ones(n, dtype=np.float32)   # no region of 16 or 32 spins lowers all -1: the move stalls
e = p.half_fields(x)[1]
e1, _, w1 = move.go(e, x, rng, 10**9)
assert e1 == e == -1888 and w1 > 0 and move.stalled(), (e, e1, w1)

x = np.ones(n, dtype=np.float32)   # a new best from elsewhere: one spin left to flip
x[5] = -1
e = p.half_fields(x)[1]
e2, s2, w2 = move.go(e, x, rng, 10**9)
print("region move", e, "->", e2, "work", w2)
assert e == -2014 and w2 > 0, (e, w2)
assert e2 == -2144 and (s2 == 1).all(), e2
assert 4 * SPIN_REGION <= n

print("ok: every test passed")
