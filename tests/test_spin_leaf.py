"""Spin elimination of a leaf is exact whatever the magnitudes: a coupling of 2^53 beside a field of 1 hands its
neighbour exactly -1 (|1 - 2^53| - |1 + 2^53| rounds to -1 as a whole, 2 halved), so the state built back is the
lowest and no worse than a start given."""
from fractions import Fraction

import numpy as np

import uhps
from uhps._anneal.spins import _presolve

J = np.zeros((3, 3))
J[0, 1] = J[1, 0] = 2.0**53
h = np.array([0.75, 1.0, 1.0])
keep, _, _, order = _presolve(J, h)
assert len(keep) == 0 and [v for v, _, _ in order] == [2, 1, 0]
assert order[2][1] == -0.25, order   # spin 0's field when it goes: 0.75 - 1


def energy(s):
    s = [int(x) for x in s]
    return Fraction(2**53) * s[0] * s[1] + sum(Fraction(f) * x for f, x in zip(h.tolist(), s))


start = np.array([1, -1, -1], dtype=np.int8)
s = uhps.anneal.run(J, h, start=start, num_steps=1000)
print("leaf", s, energy(s), energy(start))
assert energy(s) <= energy(start) and list(s) == [1, -1, -1], s

# A dominant field fixes the degree-two spin. Its two couplings each choose a leaf's sign
# even though adding either one to the field would round away the entire contribution.
J = np.array([[0, 0, -1], [0, 0, -1], [-1, -1, 0]])
for side in (-1, 1):
    start = [side] * 3
    s = uhps.anneal.run(J, fields=[0, 0, -side * 2**54], start=start, num_steps=1000)
    assert list(s) == start, s

print("ok: every test passed")
