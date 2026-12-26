"""Empty enrolment needs no student conflict matrix in any phase."""
from unittest.mock import patch

import numpy as np

import uhps
from uhps._anneal import timetabling


n = 64
with patch.object(timetabling, "_cs_conflicts", wraps=timetabling._cs_conflicts) as conflicts:
    cost, t, r, secs = uhps.courses(1, 1, [1]*4, [[(1, 1, 0, 1, 0)]]*n, [[]]*n, np.empty((0, 0), int), [],
                                  [], [[[[i]]] for i in range(n)], [-1]*n, [1]*n, [], num_steps=3)
    assert cost == 0 and not secs and (t == 0).all() and (r == -1).all()
    conflicts.assert_not_called()
