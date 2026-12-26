"""Categorical dominance keeps small differences between large energies."""
import numpy as np

import uhps


def check(J, h, sizes, expected):
    x = uhps.anneal.run(J, h, sizes=sizes, num_steps=1000)
    assert np.array_equal(x, expected), (x, expected)


M = 2**54
J = np.array([[0, 0, -1], [0, 0, -M], [-1, -M, 0]], dtype=float)
check(J, np.array([-1, -1, M], dtype=float), [2, 2, 2], [1, 1, 1])

# The true difference is -1 even though summing in neighbour order gives +2.
J = np.zeros((5, 5))
J[-1, :-1] = J[:-1, -1] = [-1, -1, -1, 2 - M]
check(J, [-1, -1, -1, -1, M], [2] * 5, [1] * 5)

# Two neighbour choices have differences -M and -M - 1, tied in double.
J = np.zeros((4, 4))
J[:2, 2:] = [[0, 1], [-M, -M]]
J[2:, :2] = J[:2, 2:].T
check(J, [-2 * M, -M, -1, -3], [3, 3], [2, 2])
print("categorical dominance preserved the unique minima")
