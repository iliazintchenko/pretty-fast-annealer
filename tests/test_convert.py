"""energy(), from_binary(), from_one_hot(), to_one_hot() and simd_path(): energy() against the double sum; from_binary()
and from_one_hot() keep every state's energy (all states of small random problems; from_binary() integer ones too)
and leave their inputs as given; to_one_hot() against the layout the docstring states (labels in sorted order, value
0 a variable's first slot); run() on the converted problems reaches the brute-force minimum, read back in the original
form; refusals; simd_path() names a built path; from_binary() cancels integer row sums and linear terms before
converting to float (a unit field and offset next to 2^54 terms). No data.
Usage: PYTHONPATH=. python tests/test_convert.py"""
import itertools
import platform

import numpy as np

import uhps
from uhps._anneal import bindings, convert
from uhps._anneal.bindings import _lib

assert _lib is convert._lib is bindings._lib
assert uhps.simd_path is bindings.simd_path
assert uhps.anneal.from_one_hot is convert.from_one_hot and uhps.anneal.to_one_hot is convert.to_one_hot
print("one-hot conversion and solvers share one native handle")


def symmetric(rng, n):
    J = np.triu(rng.normal(size=(n, n)), 1)
    return J + J.T


rng = np.random.default_rng(17)

# energy(): the double sum, for spins and 0/1, fields and offset optional
for t in range(10):
    n = int(rng.integers(2, 12))
    J, h, c = symmetric(rng, n), rng.normal(size=n), float(rng.normal())
    for s in (rng.choice([-1, 1], n), rng.integers(0, 2, n)):
        pairs = sum(J[i, j] * s[i] * s[j] for i in range(n) for j in range(i + 1, n))
        assert np.isclose(uhps.energy(s, J), pairs)
        assert np.isclose(uhps.energy(s, J, fields=h, offset=c), pairs + h @ s + c)
print("energy(): the double sum")

# from_binary(): every 0/1 state's energy kept by its spins; run() on the spins finds the 0/1 minimum
for t in range(10):
    n = int(rng.integers(2, 11))
    Q, f, c = symmetric(rng, n), rng.normal(size=n), float(rng.normal())
    Q0, f0 = Q.copy(), f.copy()
    J, h, off = uhps.from_binary(Q, fields=f, offset=c)
    assert np.array_equal(Q, Q0) and np.array_equal(f, f0), "from_binary() changed its input"
    X = np.array(list(itertools.product((0, 1), repeat=n)))
    E = np.array([uhps.energy(x, Q, fields=f, offset=c) for x in X])
    assert np.allclose(E, [uhps.energy(2 * x - 1, J, fields=h, offset=off) for x in X])
    s = uhps.anneal.run(J, h, num_steps=20_000, seed=t)
    assert np.isclose(uhps.energy((s + 1) // 2, Q, fields=f, offset=c), E.min()), t
J, h, off = uhps.from_binary(Q)
assert np.allclose([uhps.energy(x, Q) for x in X], [uhps.energy(2 * x - 1, J, fields=h, offset=off) for x in X])
Qi = np.round(4 * Q).astype(np.int64)   # integer couplings and fields
Q0, fi = Qi.copy(), np.arange(n)
J, h, off = uhps.from_binary(Qi, fields=fi)
assert np.array_equal(Qi, Q0)
assert np.allclose([uhps.energy(x, Qi, fields=fi) for x in X], [uhps.energy(2 * x - 1, J, fields=h, offset=off) for x in X])
print("from_binary(): every state's energy (integer input too), inputs unchanged; run() on the spins at the 0/1 min")

# Summing the first row in float16 loses the unit coupling, reversing the first flip's cost.
small = np.array([[0, 2048, 1], [2048, 0, 0], [1, 0, 0]], dtype=np.float16)
linear = np.array([0.25, 1., 1.])
J, h, off = uhps.from_binary(small, fields=linear)
assert h[0] == 512.375, h
for x in np.array(list(itertools.product((0, 1), repeat=3))):
    assert uhps.energy(2 * x - 1, J, fields=h, offset=off) == uhps.energy(x, small, fields=linear)

# Both totals in the offset exceed the signed int64 range.
large = 2**62
_, _, off = uhps.from_binary(np.array([[0, large], [large, 0]]), fields=np.array([large, large]))
assert off == large + large // 4, off

# Summing in float64 would lose the unit between the two large integers.
mixed = np.zeros((4, 4), dtype=np.int64)
mixed[0] = mixed[:, 0] = [0, large, 1, -large]
_, h, off = uhps.from_binary(mixed, fields=mixed[0])
assert h[0] == 0.25 and off == 0.75, (h, off)

# from_one_hot() and to_one_hot(): labels unsorted and sparse, slots shuffled, couplings within a variable ignored
for t in range(10):
    labels = rng.choice(np.arange(-5, 40), int(rng.integers(2, 6)), replace=False)
    per = rng.integers(2, 5, len(labels))
    groups = rng.permutation(np.repeat(labels, per))
    n = len(groups)
    C = symmetric(rng, n)
    np.fill_diagonal(C, 0)
    f = rng.normal(size=n)
    C0, f0, g0 = C.copy(), f.copy(), groups.copy()
    Cr, fr, sizes, off = uhps.anneal.from_one_hot(C, f, groups)
    assert np.array_equal(C, C0) and np.array_equal(f, f0) and np.array_equal(groups, g0), "from_one_hot() changed its input"
    ordered = np.sort(labels)
    slots = [np.flatnonzero(groups == g) for g in ordered]   # each variable's slots in input order
    assert list(sizes) == [len(s) for s in slots] and Cr.shape == (n - len(labels),) * 2
    base = np.concatenate(([0], np.cumsum(sizes - 1)[:-1]))
    E = {}
    for vals in itertools.product(*[range(z) for z in sizes]):
        x = np.zeros(n, dtype=np.int8)
        x[[s[v] for s, v in zip(slots, vals)]] = 1
        assert np.array_equal(uhps.anneal.to_one_hot(np.array(vals), groups), x)
        y = np.zeros(len(Cr))
        y[[b + v - 1 for b, v in zip(base, vals) if v]] = 1
        E[vals] = 0.5 * x @ C @ x + f @ x
        assert np.isclose(E[vals], 0.5 * y @ Cr @ y + fr @ y + off), (t, vals)
    v = uhps.anneal.run(Cr, fr, sizes=sizes, num_steps=20_000, seed=t)
    x = uhps.anneal.to_one_hot(v, groups)
    assert np.isclose(0.5 * x @ C @ x + f @ x, min(E.values())), t
print("from_one_hot(), to_one_hot(): every state's energy and slot, inputs unchanged; run() at the one-hot minimum")

for label, call in (("couplings not symmetric", lambda: uhps.from_binary(Q + np.triu(np.ones_like(Q), 1))),
                    ("a diagonal", lambda: uhps.from_binary(Q + np.eye(len(Q)))),
                    ("fields too short", lambda: uhps.from_binary(Q, fields=np.zeros(1))),
                    ("groups too short", lambda: uhps.anneal.from_one_hot(C, f, groups[:-1]))):
    try:
        call()
        raise AssertionError(("not refused", label))
    except ValueError:
        pass
print("refusals: couplings not symmetric or with a diagonal, fields too short, groups too short")

path = uhps.simd_path()
arm = platform.machine() in ("aarch64", "arm64")
assert path in (("sve", "sve-streaming", "neon", "scalar", "scalar-test") if arm else
                ("avx512", "avx2", "avx512-simde", "avx2-simde", "scalar", "scalar-test")), path
print(f"simd_path(): {path} on {platform.machine()}")


def field_cancellation():
    """Cancel integer row sums and linear terms before converting to float."""
    M = 2**54
    Q = np.zeros((5, 5), dtype=np.int64)
    Q[0, 1:] = Q[1:, 0] = [M, M, 1, 3]
    f = np.array([-M, -2*M, 2*M, -2, 2])
    J, h, off = uhps.from_binary(Q, fields=f)
    assert h[0] == off == 1, (h, off)
    # With the other variables fixed, the cost of switching the first bit on is +1.
    assert 2 * (h[0] + J[0, 3] - J[0, 4]) == 1
    print("binary conversion retained unit field and offset")


field_cancellation()
print("ok: every test passed")
