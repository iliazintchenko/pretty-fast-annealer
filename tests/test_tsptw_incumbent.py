"""tsptw(): a tour without time warp met anywhere in a descent is kept, here the first tour itself: the descent's
first move (or-opt, 103 -> 4 in length) makes city 1 late, and the penalty taking it is too small to stop it."""
import numpy as np

import uhps

C = np.array([[0, 1, 1, 100], [100, 0, 100, 1], [100, 1, 0, 1], [1, 100, 100, 0]], dtype=float)
W = np.array([[0, 500], [0, 1], [0, 500], [0, 500]], dtype=float)


def priced(t):   # (length, lateness)
    now, late, length = 0.0, 0.0, 0.0
    for a, b in zip(t, list(t[1:]) + [0]):
        length += C[a, b]
        now = max(now + C[a, b], W[b, 0])
        late += max(now - W[b, 1], 0.0)
    return length, late


for steps in (1, 2, 50):
    t = uhps.tsptw(C, W, num_steps=steps)
    print("tsptw", steps, t, priced(t))
    assert priced(t) == (103.0, 0.0), (steps, t, priced(t))   # the shortest tour without warp (the other: 202)

# Two successive moves each shorten the tour at just 0.75e-9 more lateness.
C = np.array([[0, 1, 1, 100], [1, 0, 100, 10], [100, 1, 0, 1], [10, 7.5e-10, 7.5e-10, 0]])
W = np.array([[0, 500], [0, 1.99999999925], [0, 500], [0, 500]])
for steps in (1, 2, 50):
    books = {}
    t = uhps.tsptw(C, W, num_steps=steps, books=books)
    length, late = priced(t)
    assert late == 0 and length <= 112 and books["record"]["feasible"], (steps, t, length, late)

print("ok: every test passed")
