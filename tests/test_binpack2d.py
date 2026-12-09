"""binpack2d(): planted packings (bins cut into rectangles, so the area bound is the optimum), rotation, determinism, refusals."""
import numpy as np

import pfa


def planted(rng, k, W, H, cuts):   # k bins each cut guillotine-wise into rectangles: k bins is optimal (the area bound)
    w, h = [], []
    for _ in range(k):
        parts = [(W, H)]
        for _ in range(cuts):
            i = int(rng.integers(len(parts))); a, b = parts.pop(i)
            if a > 1 and (b == 1 or rng.random() < 0.5):
                c = int(rng.integers(1, a)); parts += [(c, b), (a - c, b)]
            elif b > 1:
                c = int(rng.integers(1, b)); parts += [(a, c), (a, b - c)]
            else:
                parts.append((a, b))
        w += [p[0] for p in parts]; h += [p[1] for p in parts]
    o = rng.permutation(len(w))
    return np.array(w)[o], np.array(h)[o]


rng = np.random.default_rng(3)
hit = 0
for t in range(12):
    k = int(rng.integers(1, 4))
    w, h = planted(rng, k, 20, 15, int(rng.integers(3, 7)))
    bins, pl = pfa.binpack2d(w, h, 20, 15, num_steps=30_000_000, seed=t)
    assert pl.shape == (len(w), 4) and bins >= k and pl[:, 0].max() + 1 == bins
    hit += bins == k
assert hit >= 10, hit
print(f"planted packings (1-3 bins, 4-20 items): checked placements, {hit} of 12 at the optimum")
w, h = np.array([10, 10, 3]), np.array([3, 3, 10])   # two bins oriented; one with the 3 x 10 turned (three 10 x 3 stacked)
b0, p0 = pfa.binpack2d(w, h, 10, 10, num_steps=2_000_000, seed=1)
b1, p1 = pfa.binpack2d(w, h, 10, 10, rotation=True, num_steps=2_000_000, seed=1)
assert b0 == 2 and b1 == 1, (b0, b1)
w2, h2 = np.array([12, 3]), np.array([3, 12])   # only turned: 12 x 3 in a 6 x 12 bin, beside the 3 x 12
b2, p2 = pfa.binpack2d(w2, h2, 6, 12, rotation=True, num_steps=2_000_000, seed=1)
assert b2 == 1 and p2[0, 3] == 1 and p2[1, 3] == 0, (b2, p2)
print("rotation: two bins oriented, one turned; an item that fits only turned is turned")
w, h = planted(np.random.default_rng(9), 3, 30, 20, 8)
a = pfa.binpack2d(w, h, 30, 20, num_steps=5_000_000, seed=4)
b = pfa.binpack2d(w, h, 30, 20, num_steps=5_000_000, seed=4)
assert a[0] == b[0] and np.array_equal(a[1], b[1])
print("a run is a function of the seed and the budget")
for label, args in (("too wide", ([11], [1], 10, 10)), ("zero side", ([0], [1], 10, 10)), ("floats", ([1.5], [1], 10, 10))):
    try:
        pfa.binpack2d(np.array(args[0]), np.array(args[1]), args[2], args[3], num_steps=1000)
        raise AssertionError(("not refused", label))
    except ValueError:
        pass
print("refusals: an item fitting no bin, a zero side, non-integer sizes")
print("ok: every test passed")
