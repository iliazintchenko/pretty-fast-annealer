"""binary_program(Q=...): a quadratic objective under linear rows, against brute-force optima on small programs; then
one section per check:
- counts: exchanges keep an exact cardinality while growing a profitable interval.
- linear: the linear search can prove bounds after exact diagonal and pair cancellation.
- one_hot: favour the third choice throughout a chain of interleaved triples.
- spins: spin elimination solves a path of interactions before the first flip.
No data. Usage: PYTHONPATH=. python tests/test_binary_quadratic.py"""
import itertools
import time
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

import uhps
from uhps._anneal.bindings import _lib


# Below the counts scan budget, the pair lift must price the entering field without the departing bit.
cost, x, _ = uhps.binary_program([2, 3, 1], [([0, 1, 2], [1, 1, 1], "=", 1)],
                                Q=[[0, -100, 0], [0, 0, 0], [0, 0, 0]], num_steps=190)
assert cost == 1 and x.tolist() == [0, 0, 1], (cost, x)


def brute(c, rows, Q):
    best = None
    for bits in itertools.product((0, 1), repeat=len(c)):
        x = np.array(bits)
        ok = True
        for cols, coef, sense, rhs in rows:
            a = float(np.dot(coef, x[cols]))
            ok &= a <= rhs + 1e-9 if sense == "<=" else a >= rhs - 1e-9 if sense == ">=" else abs(a - rhs) <= 1e-9
        if ok:
            f = float(c @ x + x @ Q @ x)
            best = f if best is None or f < best else best
    return best


def qkp(n, seed, density=0.6):   # a quadratic knapsack: profits on the pairs, one capacity row
    rng = np.random.default_rng(seed)
    P = np.triu(rng.integers(1, 101, (n, n)) * (rng.random((n, n)) < density), 0)
    w = rng.integers(1, 51, n)
    return np.zeros(n), [(np.arange(n), w, "<=", int(rng.integers(50, w.sum())))], -P


def mixed(n, seed):   # couplings of both signs, an asymmetric Q, a packing row, a cover row and an equality
    rng = np.random.default_rng(seed)
    Q = rng.integers(-9, 10, (n, n)) * (rng.random((n, n)) < 0.4)
    c = rng.integers(-5, 6, n).astype(float)
    rows = [(np.arange(n), rng.integers(1, 10, n), "<=", 4 * n // 2), (np.arange(0, n, 2), np.ones(len(range(0, n, 2))), ">=", 2),
            (np.array([1, 3, 5]), np.ones(3), "=", 1)]
    return c, rows, Q


for n, seed in [(10, s) for s in range(6)] + [(14, 7)]:
    c, rows, Q = qkp(n, seed)
    cost, x, _ = uhps.binary_program(c, rows, Q=csr_matrix(Q), num_steps=3_000_000, seed=seed)
    assert cost == brute(c, rows, Q) and cost == float(c @ x + x @ Q @ x), ("qkp", n, seed, cost)
print("7 quadratic knapsacks (n 10-14) at the brute-force optimum")

# After the 13 expensive items, replacing three tens by the coupled triple gains six.
# Replacing only one or two loses even with the couplings to the remaining tens.
c = -np.array([100] * 13 + [10] * 3 + [0] * 3 + [5] * 13)
Q = np.zeros((32, 32))
Q[13:16, 16:19] = -1
Q[16, 17:19] = Q[17, 18] = -12
cost, x, _ = uhps.binary_program(c, [(np.arange(32), np.ones(32), "<=", 16)], Q=Q, num_steps=600_000, seed=1)
assert cost == -1336 and x.sum() == 16 and cost == c @ x + x @ Q @ x

for seed in range(5):
    c, rows, Q = mixed(10, seed)
    cost, x, _ = uhps.binary_program(c, rows, Q=Q, num_steps=3_000_000, seed=seed)
    assert cost == brute(c, rows, Q), ("mixed", seed, cost)
print("5 programs with couplings of both signs, cover rows and an equality at the brute-force optimum")
c, rows, _ = qkp(12, 3)
c = -np.arange(1, 13, dtype=float)
a = uhps.binary_program(c, rows, num_steps=200_000, seed=5)
b = uhps.binary_program(c, rows, Q=np.zeros((12, 12)), num_steps=200_000, seed=5)
assert a[0] == b[0] and np.array_equal(a[1], b[1]), "Q of zeros"
print("Q of zeros: the linear program's run, bit for bit")
c, rows, Q = qkp(6, 1)
for label, kw in (("shape", dict(Q=Q[:5, :5])), ("bounds", dict(Q=Q, bounds=(np.zeros(6), np.full(6, 3))))):
    try:
        uhps.binary_program(c, rows, num_steps=1000, **kw)
        raise AssertionError(("not refused", label))
    except ValueError:
        pass
print("refusals: Q of the wrong shape, Q with integer bounds")
Q = csr_matrix([[-1., -0.25], [-0.75, -1.]])
cost, x, _ = uhps.binary_program([0, 0], [([0, 1], [1, 1], "<=", 2)], Q=Q, num_steps=1000)
assert isinstance(cost, float) and cost == -3 and x.sum() == 2
print("fractional input with integral couplings retains the original objective type")

rng = np.random.default_rng(12)
n = 400
P = np.triu(rng.integers(1, 101, (n, n)) * (rng.random((n, n)) < 0.5))
w = rng.integers(1, 51, n)
rows = [(np.arange(n), w, "<=", int(w.sum() // 3))]
c, Q, b = np.zeros(n), -P, {}
lib = _lib
with patch.object(lib, "uhps_mip01_deadline", wraps=lib.uhps_mip01_deadline) as deadline:
    t0 = time.process_time()
    cost, x, _ = uhps.binary_program(c, rows, Q=Q, cpu_limit=5.0, num_steps=2_000_000, books=b)
assert "late_setup" not in b and cost == int(x @ Q @ x) and w @ x <= rows[0][3]
assert deadline.call_args_list and all(call.args[1] < t0 + 5.0 for call in deadline.call_args_list)
print("the native deadline leaves CPU for the independent objective check and cleanup")

linear = [(np.arange(30), np.ones(30), ">=", 5), (np.arange(30), rng.integers(1, 9, 30), "<=", 60)]
for c, rows, Q in [(c, rows, Q), (-rng.integers(1, 50, 30), linear, None)]:
    b = {}
    cost, x, _ = uhps.binary_program(c, rows, Q=Q, cpu_limit=1e-9, books=b)
    assert b["late_setup"] and b["work"] == b["steps"] == b["lanes"] == 0, b
    assert cost is None and x is None
print("setup expiry opens no lane, even when the zero start is infeasible")


def counts():
    """Exchanges keep an exact cardinality while growing a profitable interval."""
    n = 60
    books = {}
    rows = [(range(n), [1]*n, "=", n//2)]
    cost, x, _ = uhps.binary_program([1]*n, rows, Q=np.diag([-3]*(n-1), 1), num_steps=96*n, books=books)
    print(cost, x, books)
    assert cost == 3-n and x.sum() == n//2 and books["path"] == "counts"


def linear():
    """The linear search can prove bounds after exact diagonal and pair cancellation."""
    rows = [([0, 1, 2], [1, 2, 3], "<=", 3)]
    for q in (0, 7):
        Q = [[-4, q, 0], [-q, -6, 0], [0, 0, -8]]
        cost, x, bound = uhps.binary_program([0]*3, rows, Q=Q, num_steps=10000)
        print(cost, x, bound)
        assert cost == bound == -10 and x.tolist() == [1, 1, 0]

    # The unit on the diagonal would be lost by folding.
    h = 2**54
    cost, _, bound = uhps.binary_program([-h, -1], [], Q=[[-1, 0], [0, 0]], num_steps=10000)
    assert cost == -h-2 and bound is None

    # A small price on a variable with a large range can dominate the objective.
    cost, x, _ = uhps.binary_program([-2**-30], [], bounds=([2**30], [2**50]), num_steps=1000)
    assert cost == -2**20 and x[0] == 2**50, (cost, x)


def one_hot():
    """Favour the third choice throughout a chain of interleaved triples."""
    m = 20
    rows = [(range(i, 3*m, m), [1]*3, "=", 1) for i in range(m)]
    Q = np.zeros((3*m, 3*m))
    Q[2*m:, 2*m:] = np.diag([-3]*(m-1), 1)
    books = {}
    cost, x, _ = uhps.binary_program([0]*(2*m) + [1]*m, rows, Q=Q, num_steps=64*m, books=books)
    print(cost, books)
    assert cost == 3-2*m and x[2*m:].sum() == m and books["path"] == "one_hot"


def spins():
    """Spin elimination solves a path of interactions before the first flip."""
    n = 32
    books = {}
    cost, x, _ = uhps.binary_program([1]*n, [], Q=np.diag([-3]*(n-1), 1), num_steps=48*n, books=books)
    print(cost, books)
    assert cost == n-3*(n-1) and x.sum() == n
    assert books["path"] == "spins" and books["work"] == 0
    uhps.binary_program([1]*n, [], Q=np.diag([-3]*(n-1), 1), num_steps=48*n-1, books=books)
    assert books["path"] == "general"
    cost, _, _ = uhps.binary_program([.5]*n, [], Q=np.diag([-1.5]*(n-1), 1), num_steps=48*n, books=books)
    assert cost == -30.5 and books["path"] == "spins"


counts()
linear()
one_hot()
spins()
print("ok: every test passed")
