"""A region with zero single-flip costs can still improve by flipping a set."""
import numpy as np

from uhps._anneal.spins import _Spins, _region_move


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
