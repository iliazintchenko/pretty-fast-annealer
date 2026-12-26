"""The native objective exceeds binary64's exact integer range by one."""
import numpy as np

import uhps


c = np.full((2, 2**22 + 1), 2**31 - 1, np.int32)
c[:, -1] = 2**22 + 1
b = {}
cost, x = uhps.pmedian(c, 1, num_steps=1, books=b)
assert cost == b["log"][-1][1] == 2**53 + 1 and x.sum() == 1
