"""uhps.anneal.run() on spin problems (couplings J, fields h, spins +-1) and its spin internals (_presolve, the region
move of _Spins), one section per check:
- bond_field_tie: a bond tying the local field leaves the smaller bond to decide the optimal side.
- collective_flip: a region with zero single-flip costs can still improve by flipping a set.
- cut: a minimum cut can reverse a whole block against the bridge.
- degree_two: eliminating a zero-field spin preserves the weaker coupling and the energy of an optimal start.
- dominant_bond: eliminating a spin with a dominant bond preserves its field and the other coupling.
- field_cancellation: a leaf's field survives cancellation against its neighbour's much larger bond.
- field_sum: two comparable fields can add to an odd integer above binary64's exact range.
- integer_start: a rounded tie must not hide a worse spin state under the original integer costs.
- leaf: spin elimination of a leaf is exact whatever the magnitudes.
- levels: all interactions between coarse spins cancel when the two spins of each pair oppose.
- region: a stalled region move works again from the smallest region after a new best.
- region_budget: a partial final region fits the run, and one with no room yields without ending the run.
- star: a strong bond in a three-neighbour star must preserve both weaker couplings.
- tied_bonds: two equal strong bonds leave the weak bond to choose the third neighbour's side.
No data. Usage: PYTHONPATH=. python tests/test_spin.py"""
from fractions import Fraction

import numpy as np
from scipy.sparse import csr_matrix

import uhps
from uhps._anneal.drive import _opening
from uhps._anneal.run import _spin_form
from uhps._anneal.spins import SPIN_REGION, _Spins, _presolve, _region_move


def bond_field_tie():
    """A bond tying the local field leaves the smaller bond to decide the optimal side."""
    L = 2**54
    for n in (3, 256):
        for u, v in ((0, 1), (1, 0)):
            for a, b, h in ((L, 1, L), (-L, 1, L), (L, -1, -L)):
                J = np.zeros((n, n))
                J[2, u] = J[u, 2] = a
                J[2, v] = J[v, 2] = b
                fields = [0] * n
                fields[u], fields[v], fields[2] = a * h // L, 2 * b * h // L, h
                s = (uhps.anneal.run(J, fields=fields, num_steps=1000) if n == 3
                     else uhps.anneal.run(csr_matrix(J), fields=fields, num_steps=16*n))
                x, y, z = map(int, s[[u, v, 2]])
                energy = (h + a*x + b*y)*z + fields[u]*x + fields[v]*y
                assert energy == -L - 3, (a, b, h, s[:3], energy)
    print("field and bond tie retained the optimum", energy)

    # Two equal bonds induce -L + 2. Adding it to the third bond leaves a coupling of 2.
    L = 2**55
    J = L * (np.ones((3, 3)) - np.eye(3))
    x, y, z = map(int, uhps.anneal.run(J, fields=[3, 3, 4], num_steps=1000))
    assert x == -y and z == -1, (x, y, z)


def collective_flip():
    """A region with zero single-flip costs can still improve by flipping a set."""
    def check(J, h, change):
        p = _Spins(J, h, 3.0, 0.25)
        rng = np.random.default_rng(42)
        x = np.ones(p.n, dtype=np.float32)
        phi, e = p.half_fields(x)
        assert not phi[:16].any()
        f, y, work = _region_move(p, rng).go(e, x, rng, 10**9)
        assert (x == 1).all() and work > 0
        assert f == p.half_fields(y)[1] == e + change, (e, f, change)
        print("collective flip", e, "->", f)

    # Flipping the first sixteen together saves four for each of their 120 pairs.
    check(np.eye(64) - 1, np.r_[np.full(16, 63.), np.zeros(48)], -480)

    # At region size 256 only the pair (0, 130) helps. The full flip costs eight.
    i = np.array([0, 1, 130, 130])
    j = np.array([130, 130, 0, 1])
    w = np.array([-1., 3., -1., 3.])
    check((i, j, w), -np.bincount(i, weights=w, minlength=1024), -4)

    # Every interaction costs energy, so no set helps.
    check(1 - np.eye(64), np.full(64, -63.), 0)

    # A gain below the spacing of the total leaves the cached state untouched.
    h = np.r_[np.full(16, 63.), np.full(48, -2.**80)]
    p = _Spins(np.eye(64) - 1, h, 3.0, 0.25)
    rng = np.random.default_rng(42)
    x = np.ones(64, dtype=np.float32)
    e = p.half_fields(x)[1]
    f, y, _ = _region_move(p, rng).go(e, x, rng, 1)
    assert f == e and (y == 1).all()


def cut():
    """A minimum cut can reverse a whole block against the bridge."""
    J = np.kron(np.eye(2), -np.ones((50, 50))) + np.eye(100)
    J[0, 50] = J[50, 0] = -1
    h = np.repeat([1., -1.], 50)
    for g, scale in ((np.ones(100), 1), ((-1.)**np.arange(100), 0.125)):
        b = {}
        x = uhps.anneal.run(J * np.outer(g, g) * scale, h * g * scale, start=g, num_steps=10000, seed=1, books=b)
        assert np.array_equal(x * g, -h) and b["record"]["spent"] == 0, (x, b)


def degree_two():
    """Eliminating a zero-field spin preserves the weaker coupling and the energy of an optimal start."""
    L = 2**54
    for a, b in ((L, 1), (L, -1), (-L, 1), (-L, -1), (1, L)):
        J = np.array([[0, 0, a], [0, 0, b], [a, b, 0]])
        z = 1 if a > 0 else -1
        start = [-1, -z if b > 0 else z, z]
        x, y, z = map(int, uhps.anneal.run(J, fields=[2, 0, 0], start=start, num_steps=1000))
        # Reprice in Python integers so the difference of two is visible.
        energy = 2 * x + (a * x + b * y) * z
        assert energy == -L - 3, (a, b, energy, start, (x, y, z))

    print("zero-field elimination retained the optimum", -L - 3)


def dominant_bond():
    """Eliminating a spin with a dominant bond preserves its field and the other coupling."""
    L = 2**53 + 4
    for a, b in ((L, 1), (1, L), (-L, 1), (-1, -L)):
        J = np.array([[0, 0, a], [0, 0, b], [a, b, 0]])
        for h in (-1, 1):
            # Each term attains its own minimum in this start.
            start = [h if a > 0 else -h, h if b > 0 else -h, -h]
            x, y, z = map(int, uhps.anneal.run(J, fields=[0, 0, h], start=start, num_steps=1000))
            energy = (a*x + b*y + h)*z   # exact Python integer arithmetic
            assert energy == -L - 2, (a, b, h, energy, start, (x, y, z))
    print("dominant bond kept the optimal start", energy)


def field_cancellation():
    """A leaf's field survives cancellation against its neighbour's much larger bond."""
    L = 2**54
    J = np.array([[0, L, 1], [L, 0, 0], [1, 0, 0]])
    for n in (3, 256):   # dense and sparse kernels
        A = J if n == 3 else csr_matrix(np.pad(J, (0, n - 3)))
        for sign in (1, -1):
            h = [sign * L, sign * L, sign * 2] + [0] * (n - 3)
            start = [sign, -sign, -sign] + [1] * (n - 3)
            for initial in (start, None):
                s = uhps.anneal.run(A, fields=h, start=initial, num_steps=max(1000, 16 * n))
                x, y, z = map(int, s[:3])
                energy = L*x*y + x*z + sign * (L*(x + y) + 2*z)
                assert energy == -L - 3, (s[:3], energy)
    print("spin field cancellation retained the optimum", energy)

    # Every spin stays in the core. Rounding the initial and final energies separately hides a loss of two.
    J = np.ones((4, 4), dtype=np.int64) - np.eye(4, dtype=np.int64)
    J[0, 1] = J[1, 0] = L
    h = np.array([L, L, L, 2])
    start = [-1, 1, -1, -1]
    s = uhps.anneal.run(J, h, start=start, num_steps=1000)
    assert s @ J @ s // 2 + s @ h <= -2*L - 1, s

    # Only the sign of the change matters when its magnitude overflows.
    s = uhps.anneal.run(np.zeros((3, 3)), fields=[1e308]*3, start=[1]*3, num_steps=1000)
    assert np.all(s == -1), s


def field_sum():
    """Two comparable fields can add to an odd integer above binary64's exact range."""
    a = 2**52
    J = np.array([[0, -2*a, 0], [-2*a, 0, a], [0, a, 0]])
    for n in (3, 256):
        graph = J if n == 3 else csr_matrix(np.pad(J, (0, n - 3)))
        for sign in (1, -1):
            h = [-2*a-2, a+1, -a-1]
            s = uhps.anneal.run(graph, fields=[sign*b for b in h] + [0]*(n-3), num_steps=max(1000, 16*n))
            x, y, z = map(int, s[:3])
            energy = -2*a*x*y + a*y*z + sign*(h[0]*x + h[1]*y + h[2]*z)
            assert energy == -3*a - 4, (s[:3], energy)
    print("spin field sum preserved the optimum", energy)


def integer_start():
    """A rounded tie must not hide a worse spin state under the original integer costs."""
    A = 2**53
    for bond, fields, expected in (
        (A, [A + 1, A + 1], [-1, -1]),
        (A, [A + 1, float(A)], [-1, -1]),
        (2*A - 1, [2*A, 2*A], [-1, -1]),
        (A, [A, A], [1, -1]),
        (A + 1, [A, A], [1, -1]),
    ):
        J = np.array([[0, bond], [bond, 0]], dtype=np.int64)
        for matrix in (J, csr_matrix(J)):
            s = uhps.anneal.run(matrix, fields=fields, start=[-1, -1], num_steps=1000)
            assert s.tolist() == expected, (bond, fields, s)
    print("spin starts kept on exact losses, with ties and improvements accepted")


def leaf():
    """Spin elimination of a leaf is exact whatever the magnitudes: a coupling of 2^53 beside a field of 1 hands its
    neighbour exactly -1 (|1 - 2^53| - |1 + 2^53| rounds to -1 as a whole, 2 halved), so the state built back is the
    lowest and no worse than a start given."""
    J = np.zeros((3, 3))
    J[0, 1] = J[1, 0] = 2.0**53
    h = np.array([0.75, 1.0, 1.0])
    keep, _, _, order = _presolve(J, h)
    assert len(keep) == 0 and [v for v, _, _ in order] == [2, 1, 0]
    assert order[2][1] == -0.25, order   # spin 0's field when it goes: 0.75 - 1

    def energy(s):
        s = [int(x) for x in s]
        return Fraction(2**53) * s[0] * s[1] + sum(Fraction(f) * x for f, x in zip(h.tolist(), s))

    start = np.array([1, -1, -1], dtype=np.int8)
    s = uhps.anneal.run(J, h, start=start, num_steps=1000)
    print("leaf", s, energy(s), energy(start))
    assert energy(s) <= energy(start) and list(s) == [1, -1, -1], s

    # A dominant field fixes the degree-two spin. Its two couplings each choose a leaf's sign
    # even though adding either one to the field would round away the entire contribution.
    J = np.array([[0, 0, -1], [0, 0, -1], [-1, -1, 0]])
    for side in (-1, 1):
        start = [side] * 3
        s = uhps.anneal.run(J, fields=[0, 0, -side * 2**54], start=start, num_steps=1000)
        assert list(s) == start, s


def levels():
    """All interactions between coarse spins cancel when the two spins of each pair oppose."""
    J = np.zeros((512, 512))
    for i in range(0, len(J), 2):
        j = (i + 2) % len(J)
        J[i, i + 1] = J[i + 1, i] = 2
        J[i:i + 2, j:j + 2] = J[j:j + 2, i:i + 2] = 1

    # With pair sums b[i], energy is -512 + sum((b[i] + b[i+1])**2) / 2 cyclically.
    # Every projection from the edgeless level has all b[i] zero.
    s = uhps.anneal.run(J, num_steps=65536)
    assert np.all(np.abs(s) == 1)
    assert uhps.energy(s, J) == -512
    print("spin levels with cancelling interactions passed")


def region():
    """The spin region move: once its region has grown past a quarter of the spins it is stalled, and a new best
    (found by another move) brings back the smallest region, so the move works again from it."""
    n = 64   # every coupling -1, every field -2: all spins +1 is the lowest state
    J = -np.ones((n, n))
    np.fill_diagonal(J, 0.0)
    p = _Spins(_spin_form(J, n), np.full(n, -2.0), 3.0, 0.25)
    rng = np.random.default_rng(1)
    move = _region_move(p, rng)

    x = -np.ones(n, dtype=np.float32)   # no region of 16 or 32 spins lowers all -1: the move stalls
    e = p.half_fields(x)[1]
    e1, _, w1 = move.go(e, x, rng, 10**9)
    assert e1 == e == -1888 and w1 > 0 and move.stalled(), (e, e1, w1)

    x = np.ones(n, dtype=np.float32)   # a new best from elsewhere: one spin left to flip
    x[5] = -1
    e = p.half_fields(x)[1]
    e2, s2, w2 = move.go(e, x, rng, 10**9)
    print("region move", e, "->", e2, "work", w2)
    assert e == -2014 and w2 > 0, (e, w2)
    assert e2 == -2144 and (s2 == 1).all(), e2
    assert 4 * SPIN_REGION <= n


def region_budget():
    """A partial final region fits the run, and one with no room yields without ending the run."""
    J = np.ones((64, 64)) - np.eye(64)
    books = {}
    uhps.anneal.run(J, num_steps=1024, books=books)
    record = books["record"]
    assert record["why"] == "num_steps" and record["spent"] == 1024, record
    print("spin work", record["spent"])

    # The loss calculation and region construction alone cost 64 + 4.
    p = _Spins(J, np.zeros(64), 3., 0.25)
    rng = np.random.default_rng(42)
    x = np.ones(64, dtype=np.float32)
    e = p.half_fields(x)[1]
    with _opening(67) as refused:
        _, _, work = _region_move(p, rng).go(e, x, rng, 1)
        assert work == 0 and not refused()


def star():
    """A strong bond in a three-neighbour star must preserve both weaker couplings."""
    L = 2**54
    for d in (L, -L):
        for a, b, c in ((d, -1, -1), (-1, d, 1), (1, -1, d)):
            J = np.array([[0, 0, 0, a], [0, 0, 0, b], [0, 0, 0, c], [a, b, c, 0]])
            start = [1 if w > 0 else -1 for w in (a, b, c)] + [-1]
            x, y, z, t = map(int, uhps.anneal.run(J, start=start, num_steps=1000))
            energy = (a*x + b*y + c*z)*t   # exact integer energy, minimized on every edge at the start
            assert energy == -L - 2, (a, b, c, energy, start, (x, y, z, t))

    print("three-neighbour reduction retained the optimum", energy)


def tied_bonds():
    """Two equal strong bonds leave the weak bond to choose the third neighbour's side."""
    H = 2**54
    for n in (4, 256):
        for bonds in ((H, H, -1), (-H, 1, H), (1, -H, -H)):
            J = np.zeros((n, n), dtype=np.int64)
            J[:3, 3] = J[3, :3] = bonds
            s = uhps.anneal.run(J, num_steps=1000) if n == 4 else uhps.anneal.run(csr_matrix(J), num_steps=16*n)
            energy = int(s[3]) * sum(int(x) * w for x, w in zip(s, bonds))
            assert energy == -2*H - 1, (bonds, s[:4], energy)

    # Adding the induced -H + 1/2 to H leaves a bond of 1/2. Both other bonds cancel.
    J = np.array([[0, H, -.5, H], [H, 0, -.5, H], [-.5, -.5, 0, -1], [H, H, -1, 0]])
    x, y, z, t = uhps.anneal.run(J, num_steps=1000)
    assert x == -y and z == t, (x, y, z, t)
    print("tied bonds retained the weak interaction")


if __name__ == "__main__":
    bond_field_tie()
    collective_flip()
    cut()
    degree_two()
    dominant_bond()
    field_cancellation()
    field_sum()
    integer_start()
    leaf()
    levels()
    region()
    region_budget()
    star()
    tied_bonds()
    print("ok: every test passed")
