"""An expired search can finish one unit above the exact load bound."""
import numpy as np

import uhps


books = {}
p = np.array([[1, 2050], [2050, 1]], dtype=np.float16)
mk, _ = uhps.openshop(p, cpu_limit=1e-15, books=books)
assert mk == 2052 and books["record"]["status"] == "feasible", (mk, books)
