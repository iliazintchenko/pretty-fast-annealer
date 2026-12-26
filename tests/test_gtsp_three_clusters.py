"""The first slice solves the only three-cluster cycle, including the choice of representatives: the tour visits
each cluster once and its length is the least over every choice of one point a cluster."""
import itertools

import numpy as np

import uhps


def length(P, order):
    return sum(np.hypot(*(P[a] - P[b])) for a, b in zip(order, np.roll(order, -1)))


triangle = [[0, 0], [3, 0], [0, 4]]
for points in (triangle, [[-20, 0], [30, 0], [0, 30]] + triangle):
    P, clusters = np.array(points, dtype=float), np.array([0, 1, 2] * (len(points) // 3))
    books = {}
    order = uhps.gtsp(points, clusters, num_steps=100, seed=3, books=books)
    best = min(length(P, list(c)) for c in itertools.product(*(np.flatnonzero(clusters == k) for k in range(3))))
    assert order.dtype == np.int64 and sorted(clusters[order].tolist()) == [0, 1, 2], order
    assert abs(length(P, order) - best) < 1e-9 and best == 12.0, (order, length(P, order), best)
    assert books["record"]["spent"] == 1, books
