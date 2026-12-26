"""A positive shortfall requires a delivery, even below the LP feasibility tolerance."""
from unittest.mock import patch

import numpy as np

import uhps


q = 2**-30
args = [[0, 0], [1, 0]], [0, 1], [0, 1 - q], [0, 1], [0, 0]
plan = uhps.irp(*args, 1, 1, 1, 1, num_steps=1)
assert plan == [[[(1, q)]]], plan
print("IRP delivered", q, "ending stock", 1 - q + plan[0][0][0][1] - 1)
assert uhps.irp(*args, 1, 1, 1, 2, num_steps=1) == [[[(1, q)]], [[(1, 1.)]]]
# Filling to two would exceed the vehicle and the available supply.
assert uhps.irp(*args[:3], [0, 2], [0, 0], 1, 1, 1, 1, num_steps=1) == plan
with np.testing.assert_raises(RuntimeError):
    uhps.irp(*args, 0, 1, 1, 1, num_steps=1)
# Holding at the supplier costs more. The LP can ship its whole stock q, between need and maximum.
partial = args[0], [0, q / 2], [0, 0], [0, 2*q], [1, 0], q, q, 1, 1
with patch("uhps._anneal.routing._linprog") as lp:
    lp.return_value.configure_mock(status=0, success=True, x=np.array([q]))
    assert uhps.irp(*partial, num_steps=1) == plan
    lp.assert_called_once()
    lp.return_value.x[0] = 0
    fallback = uhps.irp(*partial, num_steps=1)
    assert fallback == [[[(1, q / 2)]]], fallback
print("IRP met both daily needs and kept the vehicle within capacity")

# Ordinary decimal loads keep the LP's rounding tolerance.
plan = uhps.irp(args[0], [0, 0.1], [0, 0], [0, 0.1], [0, 0], 1, 1, 1, 6, num_steps=1)
np.testing.assert_allclose([day[0][0][1] for day in plan], [0.1] * 6, rtol=0, atol=1e-15)

# The first day's stock covers consumption, but tomorrow's truck cannot supply ten.
plan = uhps.irp(args[0], [0, 10], [0, 10], [0, np.inf], [0, 0], 5, 5, 1, 2, num_steps=100)
assert plan == [[[(1, 5.)]], [[(1, 5.)]]], plan
