"""tour()'s alpha-nearness candidates and the Held-Karp ascent's rescue (penalties reset to the best when lambda halves,
if no step after the first raises the bound), and its sparse form against it: clustered and uniform cities.
No data. Usage: PYTHONPATH=. python tests/test_tour.py"""
import hashlib
import os

import numpy as np

import pfa
from pfa import anneal

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))


def points(kind, n, seed):
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        return np.floor(rng.uniform(0, 1e6, size=(n, 2)))
    c = rng.uniform(0, 1e6, size=(8, 2))   # eight tight clusters far apart
    return np.floor(c[rng.integers(0, 8, size=n)] + rng.normal(0, 2e3, size=(n, 2)))


def alpha(P, sparse=False):
    """pfa_tour_alpha (or its sparse form) as _Tour.__init__ calls it, with TSPLIB's nearest-integer rounding"""
    n = len(P)
    x, y = np.ascontiguousarray(P[:, 0]), np.ascontiguousarray(P[:, 1])
    nn, pi = np.empty(n * anneal.CANDIDATES, dtype=np.int32), np.empty(n)
    bound = (anneal._lib.pfa_tour_alpha_sparse(n, x, y, 1, anneal.CANDIDATES, nn, pi, 0) if sparse else
             anneal._lib.pfa_tour_alpha(n, x, y, 1, anneal.CANDIDATES, nn, pi, 0, 0.0))
    return nn.reshape(n, anneal.CANDIDATES), pi, bound


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def lists_ok(nn):
    n = len(nn)
    s = np.sort(nn, axis=1)
    return nn.min() >= 0 and nn.max() < n and not (nn == np.arange(n)[:, None]).any() and not (s[:, 1:] == s[:, :-1]).any()


# (A) the rescue: on clustered cities the penalties move and the bound rises above the unpenalised 1-tree's
nn, pi, bound = alpha(points("clustered", 1000, 7))
assert lists_ok(nn), "(A) the lists are not valid"
assert not (pi == 0).all(), "(A) the penalties came back all zero: the ascent stayed at its first 1-tree (no rescue)"
assert bound > 2417592.0, f"(A) the bound {bound} is not above the unpenalised 1-tree's 2417592"
print(f"(A) clustered, 1,000 cities: penalties moved (max |pi| {np.abs(pi).max():.1f}), bound {bound:.1f} above 2417592")
# (B) where the ascent keeps later steps, the reference outputs bit for bit
nn, pi, bound = alpha(points("uniform", 500, 7))
assert lists_ok(nn), "(B) the lists are not valid"
assert (sha(nn), sha(pi), bound) == ("2ee06a840e0248fa", "644f4850771dbb11", 16337873.42307239), \
    f"(B) the outputs differ from the expected: {sha(nn)}, {sha(pi)}, {bound!r}"
print("(B) uniform, 500 cities: the lists, penalties and bound are as expected, bit for bit")
# (C) the sparse ascent (TOUR_SPARSE): valid lists, a bound within 0.2 % of the dense ascent's, most candidates shared
for kind in ("uniform", "clustered"):
    P = points(kind, 3000, 7)
    nd, _, bd = alpha(P)
    ns, _, bs = alpha(P, sparse=True)
    shared = np.mean([len(set(a) & set(b)) for a, b in zip(nd, ns)]) / anneal.CANDIDATES
    assert lists_ok(ns), f"(C) {kind}: the sparse lists are not valid"
    assert abs(bs - bd) <= 2e-3 * abs(bd), f"(C) {kind}: the sparse bound {bs} is not within 0.2 % of the dense {bd}"
    assert shared >= 0.85, f"(C) {kind}: the sparse lists share {shared:.2f} of the dense ones' candidates"
    print(f"(C) {kind}, 3,000 cities: sparse bound {bs:.1f} against dense {bd:.1f}, {shared:.2f} of the candidates shared")
print("ok: every test passed")
