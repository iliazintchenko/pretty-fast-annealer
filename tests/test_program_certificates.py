"""Only a checked point and a proof on the original model may leave a bound."""
import itertools
from fractions import Fraction
from unittest.mock import patch

import numpy as np

import uhps
from uhps._anneal import certificates, programs
from uhps._anneal.bindings import _lib


def withdraw(c, rows, point, cost, bound, **kw):
    x = np.array(point)
    books = {}

    def offer(*args):
        books.update(tree=(True, 7), lptree=dict(exhausted=True), proven=True, bound_raw=bound)
        return cost, x, bound

    with patch.object(programs, "_solve_program", offer):
        got, y, b = uhps.binary_program(c, iter(rows), num_steps=10**10, books=books, **kw)
    assert got == cost and y is x and b is None, (got, y, b)
    assert books["tree"] == (False, 7) and not books["lptree"]["exhausted"]
    assert not books["proven"] and books["bound_raw"] == -np.inf


# Feasible points priced correctly, with a strictly cheaper point hidden by cancellation.
m = 65536
rows = [([0, 2], [1, -m], "=", 0), ([1, 2], [1, -m], "=", 0)]
withdraw([2**38, -2**38, -1], rows, [0]*3, 0, 0, bounds=([0]*3, [m, m, 1]))
m = 2**32
withdraw([1, 1-2**-31, 1], [([0, 1], [1, 1], "=", 0), ([1, 2], [1, 1], "<=", m)],
         [0]*3, 0, 0, bounds=([-m, 0, 0], [0, m, 1]))
m = 2**27
withdraw([0, 0, 0, -1], [([0, 1, 2, 3], [m, -1, -m, 1], "<=", 0)],
         [m, 1, m, 0], 0, 0, bounds=([m, 1, m, 0], [m, 1, m, 1]))
h = 2**55
withdraw([h, -1.5, 0, -h], [([0, 1, 2], [1, 2, -2], "=", 1)], [1, 0, 0, 1], 0, 0,
         bounds=([0]*4, [1, 1, 2, 1]))
withdraw([-h, -h, -1], [([0, 1], [1, 1], "<=", 1), ([0, 2], [-1, 1], "<=", 0)],
         [0, 1, 0], -h, -h, bounds=([0]*3, [1, 1, 2]))

# Exact input terms, including those smaller than search tolerances and low bits of integers.
withdraw([1, 100], [([0, 1], [2**53, 1], ">=", np.int64(2**53+1))], [1, 0], 1, 1)
withdraw([-2**27, -1], [], [2**26, 1], -2**53, -2**53, bounds=([0, 0], [2**26, 1]))
withdraw([2**49 + .5, 2**49], [([0, 1], [1, 1], "=", 1)], [1, 0], 2**49, 2**49)
withdraw([0, 0], [([0, 1], [1, 2**-40], "<=", 0)], [0, 1], 0, 0)
withdraw([0, -2**-40], [], [0, 0], 0, 0)
withdraw([1], [], [0.5], 0.5, 0)
withdraw([1], [], [1], 1, 0, bounds=([0], [1-2**-40]))
withdraw([1], [], [1], 1, 1, continuous=[True])
withdraw([1], [], [1], 1, 0)
withdraw([0, 0], [], [0, 0], 0, 0, Q=[[-1, 0], [0, 0]])
assert certificates.certify([0]*2000, [], 0, [0]*2000, 0)
assert certificates.certify([1, 1], [([0, 1], [1, 1], ">=", 1)]*3001, 1, [1, 0], 1)
with patch("uhps._anneal.loop._cpu_end", return_value=1e-10):
    assert not certificates.certify([0], [], 0, [0], 0)

books = {}
row = [([0, 1], [1, 1], ">=", 1)]
_, _, b = uhps.binary_program([1.0000005, 1.0], row, num_steps=1000, books=books)
assert books["tree"][0] and b is not None and b <= 1
cost, _, _ = uhps.binary_program([1., .5], [([0, 1], [1, 1], "=", 1)], books=books, num_steps=10000000000)
assert cost == .5 and books["lp"][0] is None, books

# The LP alone cannot close this gap. Fold identical columns, then check
# both complementary branches of the partition search.
triangle = [[6*q+j for q in range(301) for j in r] for r in [[0,2,3], [0,1,4], [1,2,5]]]
with patch.object(uhps.anneal, "SETPART_CUT_ROUNDS", 0):
    info = {}
    cost, x = uhps.setpartition(triangle, costs=[1,1,1,5,5,5]*301, num_steps=2_000_000, books=info)
    assert cost == 6 and info["lp"][0] < 2 and info["proven"]
    # The proof lifts through an exact decimal scale, but the scaled LP value does not.
    rows = [(r, [1]*len(r), "=", 1) for r in triangle]
    cost, _, _ = uhps.binary_program([.5,.5,.5,2.5,2.5,2.5]*301, rows, num_steps=2_000_000, books=books)
    assert cost == 3 and books["proven"] and books["lp"][0] is None, books

# A solver status or an arbitrary vector of prices is never a proof on its own.
books = {}
with patch.object(_lib, "uhps_splp_root", return_value=np.inf):
    assert uhps.setpartition([[0, 1]], costs=[3, 1], books=books, num_steps=10**14) == (-1, None)
assert not books["proven"] and books["lp"][0] is None
uhps.binary_program([1, 1], [([0, 1], [1, 1], ">=", 1)], books=books, num_steps=10000000000)
assert "proven" not in books and "lp" not in books
assert certificates.certify([1, 1], [], 1, [0, 1], 0)
assert certificates.certify([Fraction(1, 3)], [], 0, [0], 0)
assert not certificates.certify([-1, -1], [], 0, [0, 0], -1, dual=dict(prices=[-1], cuts=[[0, 1]]))

# Test both directions of the integer cutoff against complete enumeration.
rng = np.random.default_rng(57)
for _ in range(80):
    c = rng.integers(-8, 9, 5)
    x = rng.integers(0, 2, 5)
    A = rng.integers(-3, 4, (4, 5))
    rhs = A @ x + rng.integers(0, 3, 4)
    rows = [(range(5), a, "<=", b) for a, b in zip(A, rhs)]
    opt = min(int(c @ y) for y in itertools.product((0, 1), repeat=5) if (A @ y <= rhs).all())
    assert certificates.certify(c, rows, c @ x, x, opt)
    assert not certificates.certify(c, rows, c @ x, x, opt+1)
print("exact primal, price and tree checks")
