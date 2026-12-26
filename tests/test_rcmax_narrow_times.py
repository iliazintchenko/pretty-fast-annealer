"""A machine's load can exceed the range of an individual processing time."""
import numpy as np

import uhps


mk, jobs = uhps.rcmax(np.full((3, 1), 50, dtype=np.int8), num_steps=1)
assert mk == 150 and jobs[0].tolist() == [0, 1, 2], (mk, jobs)
