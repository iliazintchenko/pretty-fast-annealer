"""End a forecast, doubling, restart or sweep at the process CPU limit."""
from time import process_time

import numpy as np
from scipy import sparse

import uhps
from budgets import cpu_within


def check(name, limit, A, **kw):
    books = {}
    t = process_time()
    uhps.anneal.run(A, seed=2, cpu_limit=limit, books=books, **kw)
    cpu = process_time() - t
    print(name, cpu, books["record"]["why"])
    assert books["record"]["why"] == "cpu_limit", (name, books["record"])
    cpu_within(cpu, limit)


rng = np.random.default_rng(32)
for n, q in [(1000, 2), (5000, 20)]:
    r = np.arange(n)
    A = sum(sparse.csr_matrix((rng.random(n), (r, (r + i) % n)), shape=(n, n)) for i in range(1, 7))
    counts = np.bincount(r % q)
    check(("counts", n, q), .2, (A + A.T).tocsr(), counts=counts, table=1. - np.eye(q),
          start=np.repeat(np.arange(q), counts))
# Few held values in a wide table. Include building the trees and freeing the workspace.
n, q = 2400, 400
r = np.arange(n)
A = sparse.csr_matrix((np.ones(n), (r, r ^ 1)), shape=(n, n))
x = np.zeros(n, dtype=np.int32)
x[0], x[2] = 1, 2
B = np.zeros((q, q))
B[1, 1] = -1e9
check("wide counts", .2, A, counts=np.bincount(x, minlength=q), table=B, start=x)
n = 5000
spins = np.ones((n, n))
np.fill_diagonal(spins, 0.)
check("spins", .25, spins)
n = 60000
chain = sparse.diags([np.ones(n - 1)] * 2, [-1, 1], format="csr")
check("labels", .2, chain, labels=30, factors=rng.normal(size=(n, 2)))
print("ok: every run ended at its CPU limit")
