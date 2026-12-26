"""One repeated label leaves two possible matches for each end of the first edge."""
import numpy as np

import uhps


n = 2000
path = np.column_stack((np.arange(n - 1), np.arange(1, n)))
labels = np.arange(n)
labels[1] = 0
swap = np.arange(n)
swap[:2] = 1, 0
books = {}
size, f = uhps.mcs(n, path, n, swap[path], labels1=labels, labels2=labels, num_steps=1_000_000, books=books)
assert size == n and np.array_equal(f, swap), (size, f)
assert books["record"]["status"] == "proven_optimal", books
print("repeated label", size, books["record"]["status"])

# Three copies of one label add just a triangle to an otherwise empty conflict graph.
labels = np.r_[0, 0, np.arange(1024)]
size, f = uhps.mcs(1026, [], 1024, [], labels1=labels, labels2=range(1024), num_steps=1_000_000)
assert size == 1024 and np.array_equal(f[f >= 0], np.arange(1024)), size
