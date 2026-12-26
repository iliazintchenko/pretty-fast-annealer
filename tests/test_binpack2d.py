"""binpack2d(): planted packings (bins cut into rectangles, so the area bound is the optimum), rotation, determinism, refusals."""
import subprocess
import sys

import numpy as np

import uhps
from uhps._anneal.packing import _bp2_check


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
    bins, pl = uhps.binpack2d(w, h, 20, 15, num_steps=30_000_000, seed=t)
    assert pl.shape == (len(w), 4) and bins >= k and pl[:, 0].max() + 1 == bins
    hit += bins == k
assert hit >= 10, hit
print(f"planted packings (1-3 bins, 4-20 items): checked placements, {hit} of 12 at the optimum")
# The largest piece blocks the one-bin skyline when placed first.
w, h = planted(np.random.default_rng(1220), 1, 20, 15, 15)
bins, pl = uhps.binpack2d(w, h, 20, 15, num_steps=1, seed=20)
assert bins == 1 and not pl[:, 3].any()
# The three-bin projection beats the area bound of two. A wide cap
# overhangs its column by one. Swapping both axes preserves the proof.
w, h = [6, 5, 5, 5, 5, 3, 7, 1], [51, 52, 52, 52, 52, 52, 49, 10]
for args in ((w, h, 10, 100), (h, w, 100, 10)):
    books = {}
    bins, pl = uhps.binpack2d(*args, num_steps=10**10, seed=1, books=books)
    assert bins == 3 and not pl[:, 3].any() and books["record"]["why"] == "target"
# A proof on the first packing can end the CPU budget test immediately.
w = np.random.default_rng(45).integers(1, 21, 25)
h = np.random.default_rng(45).integers(1, 16, 25)
books = {}
bins, pl = uhps.binpack2d(w, h, 20, 15, seed=1, books=books, cpu_limit=0.25)
assert bins == max((w @ h + 299) // 300, sum((w > 10) & (h > 7)))
assert books["record"]["why"] == "target" and books["spent"] == 0
# tighter planted packings (3-6 bins of 7-12 cuts) at a small fixed budget: GDA's skyline decode and its squeezes of
# bins with the items left out (with the bound as the first goal) reach the optimum on 13 of 16 (the maximal-rectangles
# walk alone on 7)
rng = np.random.default_rng(5)
hit = 0
for t in range(16):
    k = int(rng.integers(3, 7))
    w, h = planted(rng, k, 20, 15, int(rng.integers(6, 12)))
    bins, pl = uhps.binpack2d(w, h, 20, 15, num_steps=3_000_000, seed=t)
    assert bins >= k and pl[:, 0].max() + 1 == bins
    hit += bins == k
assert hit >= 12, hit
print(f"tight planted packings (3-6 bins) at 3e6 steps: {hit} of 16 at the optimum")
w, h = np.array([10, 10, 3]), np.array([3, 3, 10])   # two bins oriented; one with the 3 x 10 turned (three 10 x 3 stacked)
b0, p0 = uhps.binpack2d(w, h, 10, 10, num_steps=2_000_000, seed=1)
b1, p1 = uhps.binpack2d(w, h, 10, 10, rotation=True, num_steps=2_000_000, seed=1)
assert b0 == 2 and b1 == 1, (b0, b1)
w2, h2 = np.array([12, 3]), np.array([3, 12])   # only turned: 12 x 3 in a 6 x 12 bin, beside the 3 x 12
b2, p2 = uhps.binpack2d(w2, h2, 6, 12, rotation=True, num_steps=2_000_000, seed=1)
assert b2 == 1 and p2[0, 3] == 1 and p2[1, 3] == 0, (b2, p2)
print("rotation: two bins oriented, one turned; an item that fits only turned is turned")
for seed in range(1, 5):
    for w, h, W, H, axis in (([6, 6], [5, 4], 9, 6, 1), ([5, 4], [6, 6], 6, 9, 2)):
        k, pl = uhps.binpack2d(w, h, W, H, rotation=True, num_steps=100_000, seed=seed)
        assert k == 1 and pl[:, 3].all() and pl[:, axis].tolist() == [0, 5], (k, pl)
    k, pl = uhps.binpack2d([6, 6], [4, 4], 8, 6, rotation=True, num_steps=100_000, seed=seed)
    assert k == 1 and pl[:, 3].all() and sorted(pl[:, 1]) == [0, 4], (k, pl)
    k, pl = uhps.binpack2d([4, 6, 4, 5], [6, 4, 6, 4], 6, 8, rotation=True, num_steps=1, seed=seed)
    assert k == 2 and pl[:, 3].tolist() == [1, 0, 1, 0], (k, pl)
print("rotations reach the area bound even when the first item fits either way")
w, h = planted(np.random.default_rng(9), 3, 30, 20, 8)
a = uhps.binpack2d(w, h, 30, 20, num_steps=5_000_000, seed=4)
b = uhps.binpack2d(w, h, 30, 20, num_steps=5_000_000, seed=4)
assert a[0] == b[0] and np.array_equal(a[1], b[1])
print("a run is a function of the seed and the budget")
for label, args in (("too wide", ([11], [1], 10, 10)), ("zero side", ([0], [1], 10, 10)), ("floats", ([1.5], [1], 10, 10))):
    try:
        uhps.binpack2d(np.array(args[0]), np.array(args[1]), args[2], args[3], num_steps=1000)
        raise AssertionError(("not refused", label))
    except ValueError:
        pass
print("refusals: an item fitting no bin, a zero side, non-integer sizes")
# storage follows the free rectangles a bin holds, and the overlap check is a sweep: 30,000 unit squares in a
# 30,000 x 1 bin (one bin, the area bound) packed in a child process held to 3 GB of address space and 60 s (room
# for 4 n + 16 rectangles in each of n bins would take 57.6 GB, an n x n overlap matrix 0.9 GB at a byte an entry);
# and the check refuses two items that overlap, accepts two that touch
code = ("import resource, numpy as np, uhps; resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30)); n = 30000\n"
        "bins, pl = uhps.binpack2d(np.ones(n, dtype=np.int64), np.ones(n, dtype=np.int64), n, 1, num_steps=10**6, seed=1)\n"
        "assert bins == 1 and sorted(pl[:, 1].tolist()) == list(range(n)), bins\n")
subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
one = np.array([2, 2]); touch = np.array([[0, 0, 0, 0], [0, 2, 0, 0]]); over = np.array([[0, 0, 0, 0], [0, 1, 1, 0]])
_bp2_check(touch, one, one, 4, 4, False)
try:
    _bp2_check(over, one, one, 4, 4, False)
    raise AssertionError("an overlap passed the check")
except RuntimeError:
    pass
print("30,000 unit squares in one bin within 3 GB and 60 s; the sweep's check refuses an overlap, passes a touch")
# a put tests only the parts it cuts, against the free rectangles that stay and each other: 8,000 width-one items of
# heights 8,000 down to 1 in an 8,000 x 8,001 bin (one bin, the area bound, each item leaving one more free rectangle)
# packed in a child process held to 30 s (retesting every pair of free rectangles after each placement would take
# ~n^3 / 3 comparisons a decode)
code = ("import numpy as np, uhps; n = 8000\n"
        "bins, pl = uhps.binpack2d(np.ones(n, dtype=int), np.arange(n, 0, -1), n, n + 1, num_steps=10**6, seed=1)\n"
        "assert bins == 1 and pl[:, 1].tolist() == list(range(n)) and not pl[:, 2].any(), bins\n")
subprocess.run([sys.executable, "-c", code], check=True, timeout=30)
print("8,000 items leaving 8,000 free rectangles in one bin: placed within 30 s")
print("ok: every test passed")
