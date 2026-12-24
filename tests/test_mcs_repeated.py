"""One repeated label leaves two possible matches for each end of the first edge."""
import numpy as np

import pfa


n = 2000
path = np.column_stack((np.arange(n - 1), np.arange(1, n)))
labels = np.arange(n)
labels[1] = 0
swap = np.arange(n)
swap[:2] = 1, 0
books = {}
size, f = pfa.mcs(n, path, n, swap[path], labels1=labels, labels2=labels, num_steps=1_000_000, books=books)
assert size == n and np.array_equal(f, swap), (size, f)
assert books["record"]["status"] == "proven_optimal", books
print("repeated label", size, books["record"]["status"])
