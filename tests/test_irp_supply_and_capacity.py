"""A cheap fill cannot exceed the supplier's stock or the vehicle's capacity, even before the first move."""
import numpy as np

import uhps


q = 2**-30
for supply, capacity in ((2*q, 1), (1, 2*q)):
    for interrupted in (True, False):
        b = {}
        plan = uhps.irp([[0, 0], [1, 0]], [0, 2*q], [0, 0], [0, 3*q], [1, 0],
                       supply, capacity, 1, 1, num_steps=1, books=b,
                       stop=iter([False, True]).__next__ if interrupted else None)
        print("supply", supply, "capacity", capacity, b["record"]["why"], plan)
        assert plan == [[[(1, 2*q)]]] and b["record"]["feasible"]
        assert b["record"]["spent"] == (0 if interrupted else 1)

# The first fill must leave enough stock for the second customer.
q = 2**-31
plan = uhps.irp([[0, 0], [1, 0], [2, 0]], [0, 3*q, 3*q], [0]*3, [0, 4*q, 4*q], [1, 0, 0],
               6*q, 1, 1, 1, num_steps=1, stop=iter([False, True]).__next__)
assert sorted(plan[0][0]) == [(1, 3*q), (2, 3*q)]
assert uhps.irp([[0, 0], [1, 0]], np.array([False, True]), [0, 0], [0, np.inf], [0, 1],
               1, 1, 1, 1, num_steps=1, stop=iter([False, True]).__next__) == [[[(1, 1.)]]]

# Let the final quantity LP run with an unbounded store, even when filling it would be cheaper.
for holding in ([0, 1], [1, 0]):
    plan = uhps.irp([[0, 0], [1, 0]], [0, 1], [0, 0], [0, np.inf], holding, 1, 1, 1, 1, num_steps=1)
    assert plan == [[[(1, 1.)]]]
