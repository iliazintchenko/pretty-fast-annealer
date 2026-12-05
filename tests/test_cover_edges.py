"""The edge normalisation cover() and colour() share (anneal._edges, rounds 66-67; the society's Graph seat): equal to the
row-wise unique it replaced, np.unique(np.sort(e, axis=1), axis=0) after the self-loops are dropped, in values, shape and
dtype, on
(A) random graphs with repeated edges in both orientations and self-loops, at several sizes and densities; (B) multigraphs
(every edge many times), lists already sorted and unique (the fast path), the same list reversed, a single edge, one edge
and its reverse, only self-loops, and sorted lists whose first 1,024 rows pass the fast path's first check and whose later
rows break it (a repeated row, a self-loop, a reversed edge, a row out of order); (C) every integer dtype numpy has, and float
and bool input (the row-wise path); (D) large indices, near and above 2^31, sorted and not; (E) cover() on the same graphs
given in three forms (as given, reversed and doubled, sorted and unique) returns the same cover; (F) colour() likewise, the
same conflicts and colours. No data. Its first line names the pfa package it imported.
Usage: test_cover_edges.py (the library on PYTHONPATH)."""
import os

import numpy as np

import pfa
from pfa import anneal

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))


def old_rows(edges):
    """the two lines 89adaae's cover() (2102-2103) and colour() (2035-2036) both ran, verbatim"""
    e = edges[edges[:, 0] != edges[:, 1]]
    return np.unique(np.sort(e, axis=1), axis=0)


def old(edges):
    """89adaae's cover() lines 2102-2104, verbatim"""
    e = old_rows(edges)
    return np.ascontiguousarray(e[:, 0], dtype=np.int32), np.ascontiguousarray(e[:, 1], dtype=np.int32)


def same(edges, label):
    """anneal._edges against the old rows: the same values, shape and dtype (colour() reads them as they are; cover() casts)"""
    a, b = old_rows(edges), anneal._edges(edges)
    assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), \
        f"{label}: the new normalisation differs from the old ({len(a)} against {len(b)} edges)"


rng = np.random.default_rng(66)
n = 0
# (A) random graphs: repeats, both orientations, self-loops
for V, E in ((5, 3), (10, 40), (100, 300), (1000, 5000), (5000, 40000), (200000, 300000)):
    for t in range(4):
        e = rng.integers(0, V, size=(E, 2))
        same(e, f"random V {V} E {E} #{t}")
        n += 1
# (B) structured cases
base = np.unique(np.sort(rng.integers(0, 3000, size=(20000, 2)), axis=1), axis=0)
base = base[base[:, 0] != base[:, 1]]
cases = {"sorted and unique": base, "reversed rows": base[::-1], "swapped columns": base[:, ::-1].copy(),
         "multigraph": np.repeat(base, 5, axis=0), "shuffled multigraph": rng.permutation(np.repeat(base, 3, axis=0)),
         "one edge": np.array([[3, 7]]), "one edge and its reverse": np.array([[3, 7], [7, 3]]),
         "one edge, a self-loop": np.array([[2, 2], [0, 1]]), "only self-loops": np.array([[0, 0], [4, 4]]),
         "a path given backwards": np.array([[k + 1, k] for k in range(50)][::-1])}
late = len(base) - 7   # past the first 1,024 rows: the fast path's full check must catch each break
for label, (r, row) in {"a repeated row late": (late, base[late - 1]), "a self-loop late": (late, [base[late, 0], base[late, 0]]),
                        "a reversed edge late": (late, base[late, ::-1]), "a row out of order late": (late, base[100])}.items():
    e = base.copy()
    e[r] = row
    cases[label] = e
for label, e in cases.items():
    same(e, label)
    n += 1
# (C) dtypes: every integer dtype, float and bool (the row-wise path only)
small = rng.integers(0, 120, size=(800, 2))
for dt in (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64, np.float32, np.float64, bool):
    same(small.astype(dt) if dt is not bool else (small % 2).astype(bool), f"dtype {np.dtype(dt).name}")
    n += 1
# (D) large indices, near and above 2^31, as given and sorted and unique (the old code casts them to int32 after its unique,
# so wraps them; the fast path must cast them the same way)
for top in (2**31 - 2, 2**31 - 1, 2**31 + 5):
    e = np.concatenate([rng.integers(0, 50, size=(200, 2)), rng.integers(top - 100, top + 1, size=(200, 2))]).astype(np.int64)
    same(e, f"indices up to {top}")
    s = np.unique(np.sort(e[e[:, 0] != e[:, 1]], axis=1), axis=0)
    same(s, f"indices up to {top}, sorted and unique")
    n += 2
print(f"(A)-(D) the new normalisation equal to the old on {n} edge lists, every array and dtype")
# (E) cover() itself: the same graph given as given, reversed and doubled, and sorted and unique: the same cover, bit for bit
for V, E, seed in ((60, 200, 1), (300, 1500, 2), (2000, 6000, 3)):
    e = rng.integers(0, V, size=(E, 2))
    su = np.stack(old(e), axis=1)
    forms = (e, np.concatenate([e[:, ::-1], e])[::-1].copy(), su)
    outs = [pfa.cover(f, num_steps=3000, seed=seed, vertices=V) for f in forms]
    for size, x in outs[1:]:
        assert size == outs[0][0] and np.array_equal(np.asarray(x), np.asarray(outs[0][1])), f"cover() on V {V}: the forms differ"
print("(E) cover() on three forms of the same graph: the same cover, bit for bit")
# (F) colour() likewise (round 67: the same helper serves it): the same graph in three forms, the same conflicts and colours
for V, E, k, seed in ((60, 200, 4, 1), (300, 1500, 6, 2), (2000, 6000, 5, 3)):
    e = rng.integers(0, V, size=(E, 2))
    su = old_rows(e)
    forms = (e, np.concatenate([e[:, ::-1], e])[::-1].copy(), su)
    outs = [pfa.colour(f, k, num_steps=20000, seed=seed, vertices=V) for f in forms]
    for c, x in outs[1:]:
        assert c == outs[0][0] and np.array_equal(np.asarray(x), np.asarray(outs[0][1])), f"colour() on V {V}: the forms differ"
print("(F) colour() on three forms of the same graph: the same conflicts and colours, bit for bit")
print("ok: every test passed")
