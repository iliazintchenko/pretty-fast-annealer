"""run() by levels (RUN_LEVELS): each coarse level exact up to a constant, the pairing a cover holding the counts
(also within a state); the runs at two LEVEL_CYCLE values hold their counts, are deterministic and lie below a random
state; the default run is unchanged by runs with other settings and runs by levels on cut tables only (elsewhere
RUN_LEVELS 0's result); fragments moved (_mended) mend to the clean split; recursive bisection where a fresh cycle's
levels lose the best's cut (LEVEL_LOSS); signed sparse couplings left as they were by the mend; the cyclic exchanges
over the values (_ring_search), and 2,000 values two held in a child of at most 6 GB of address space (RLIMIT_AS,
which macOS refuses).
Usage: PYTHONPATH=. python3 tests/test_run_levels.py (from the repository root); no data."""
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import uhps
import uhps._anneal.levels
from probes import TABLE, check, counted, grid_graph, sym_dense
from uhps import anneal
from uhps._anneal.counts import _Swap
from uhps._anneal.levels import _coarse, _cut_table, _levels, _mended, _ring_search

LIBRARY = uhps._anneal


def levels_problems():
    rng = np.random.default_rng(8401)
    n = 400
    T3 = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]])
    D = np.triu(rng.integers(0, 100, size=(n, n)), 1).astype(np.float64)
    return {"part2": (grid_graph(40, 50), None, np.array([1000, 1000]), 1.0 - np.eye(2), 70 * 2000, 1),
            "part8": (grid_graph(40, 50), None, np.full(8, 250), 1.0 - np.eye(8), 70 * 2000, 2),
            "part2_odd": (grid_graph(39, 51), None, np.array([995, 994]), 1.0 - np.eye(2), 70 * 1989, 3),
            "dense3": (sym_dense(rng, n, 1.0, -5, 5), rng.integers(-3, 4, size=(n, 3)).astype(np.float64),
                       np.array([141, 130, 129]), T3, 96 * n, 4),
            "mdp": (-(D + D.T), None, np.array([n - 40, 40]), TABLE, 96 * n, 5)}


def levels_energy(A, f, T, x):
    n = A.shape[0]
    f = np.zeros((n, T.shape[0])) if f is None else f
    return float(f[np.arange(n), x].sum() + 0.5 * np.sum((A @ T[x])[np.arange(n), x]))


LP = levels_problems()
with patch.object(anneal, "RUN_LEVELS", 0):   # the coarse levels built directly, beside the plain run
    for name in ("dense3", "part2_odd", "part8"):
        A, f, c, T, _, _ = LP[name]
        fine = _Swap(A, T, np.zeros((A.shape[0], T.shape[0])) if f is None else f, c, 3.0, 0.25)
        rng = np.random.default_rng(7)
        coarse, pairs, singles, values = _coarse(fine, rng)
        consts, held = [], True
        for _ in range(5):
            xc = coarse.start(rng)
            y = np.empty(fine.n, dtype=np.int32)
            y[pairs[:, 0]], y[pairs[:, 1]], y[singles] = xc, xc, values
            consts.append(fine.fields_of(y)[1] - coarse.fields_of(xc)[1])
            held = held and np.array_equal(np.bincount(y, minlength=len(c)), c)
        cover = np.sort(np.concatenate([pairs.ravel(), singles]))
        check(f"levels coarse {name}", {"one constant": np.ptp(consts) <= 1e-9 * (1 + np.abs(consts).max()),
                                        "counts halved": np.array_equal(coarse.counts, c // 2),
                                        "projection holds the counts": held,
                                        "every variable once": np.array_equal(cover, np.arange(fine.n)),
                                        "one single per odd count": len(singles) == np.count_nonzero(c % 2)},
              f"constants {np.round(consts, 9).tolist()}; {len(pairs)} pairs, {len(singles)} singles")
        x = fine.start(rng)
        coarse, pairs, singles, values = _coarse(fine, rng, x)
        cover = np.sort(np.concatenate([pairs.ravel(), singles]))
        check(f"levels coarse {name} within a state",
              {"pairs at one value": bool(np.all(x[pairs[:, 0]] == x[pairs[:, 1]])),
               "singles at their values": np.array_equal(x[singles], values),
               "every variable once": np.array_equal(cover, np.arange(fine.n))},
              f"{len(pairs)} pairs, {len(singles)} singles")


def solve(A, f, c, T, N, s):
    """run() on a problem of LP"""
    return uhps.anneal.run(A, fields=f, counts=c, table=T, num_steps=N, seed=s)


default = {name: solve(*P) for name, P in LP.items()}
with patch.object(anneal, "RUN_LEVELS", 1):
    for cycle in (140, 24):
        with patch.object(anneal, "LEVEL_CYCLE", cycle):
            for name, (A, f, c, T, N, s) in LP.items():
                with patch.object(anneal, "LEVEL_MIN", 32 if name.startswith("part") else 16):
                    if _cut_table(T):
                        x, y = (solve(A, f, c, T, N, s) for _ in range(2))
                    else:   # run() keeps the plain run off cut tables: the levels called directly
                        fz = np.zeros((A.shape[0], len(c))) if f is None else f
                        x, y = (_levels(_Swap(A, T, fz, c, 3.0, 0.25), N, np.random.default_rng(s)).astype(np.int64)
                                for _ in range(2))
                r = np.random.default_rng(1).permutation(np.repeat(np.arange(len(c)), c))
                e, er = levels_energy(A, f, T, x), levels_energy(A, f, T, r)
                check(f"levels run {name} cycle {cycle}",
                      {"counts held": np.array_equal(np.bincount(x, minlength=len(c)), c),
                       "deterministic": np.array_equal(x, y), "below a random state": e < er},
                      f"energy {e} (a random state {er})")
same = all(np.array_equal(default[name], solve(*P)) for name, P in LP.items())
check("levels default unchanged", {"the default run again after runs with other settings": same},
      f"RUN_LEVELS {anneal.RUN_LEVELS}")
# the default runs by levels on cut tables only: elsewhere RUN_LEVELS 0's result
with patch.object(anneal, "RUN_LEVELS", 0):
    off = {name: solve(*P) for name, P in LP.items()}
for name, P in LP.items():
    cut = bool(_cut_table(P[3]))
    eq = np.array_equal(default[name], off[name])
    with patch.object(LIBRARY.levels, "_pairing", counted(LIBRARY.levels._pairing)) as pairing:   # the levels pair
        solve(*P)
    by_levels = pairing.calls > 0
    check(f"levels gate {name}", {"cut table iff a partition": cut == name.startswith("part"),
                                  "RUN_LEVELS 1 is the default": anneal.RUN_LEVELS == 1,
                                  "by levels iff a cut table": by_levels == cut,
                                  "RUN_LEVELS 0's result off cut tables": cut or eq},
          f"cut table {cut}; by levels {by_levels}; equal to RUN_LEVELS 0 {eq}")
# fragments moved (_mended): a 20 x 20 grid split in halves, a 3 x 3 square of each half moved into the other, is
# mended to the clean split; a state without fragments is returned as it is
A = grid_graph(20, 20)
problem = _Swap(A, 1.0 - np.eye(2), np.zeros((400, 2)), np.array([200, 200]), 3.0, 0.25)
clean = (np.arange(400) % 20 >= 10).astype(np.int32)
x = clean.reshape(20, 20).copy()
x[8:11, 3:6], x[8:11, 14:17] = 1, 0
x = x.ravel()
y = _mended(problem, x)
check("levels mend", {"counts held": np.array_equal(np.bincount(y, minlength=2), [200, 200]),
                      "the clean split's energy": problem.fields_of(y)[1] == problem.fields_of(clean)[1],
                      "below the fragments' state": problem.fields_of(y)[1] < problem.fields_of(x)[1],
                      "no fragments: unchanged": np.array_equal(_mended(problem, clean), clean)},
      f"energy {problem.fields_of(x)[1]} -> {problem.fields_of(y)[1]} (clean split {problem.fields_of(clean)[1]})")
# recursive bisection where a fresh cycle's levels lose the best's cut (LEVEL_LOSS): at 0.5 (every hierarchy loses
# that much) a 4-way split of a 40 x 40 grid goes to _halved once: counts held, below a random state, deterministic;
# at the shipped threshold the grid's hierarchy keeps the cut and the run is LEVEL_LOSS 0's
A, c4, T4 = grid_graph(40, 40), np.full(4, 400), 1.0 - np.eye(4)
with patch.object(LIBRARY.levels, "_halved", counted(LIBRARY.levels._halved)) as halved:
    with patch.object(anneal, "LEVEL_LOSS", 0.5):
        x, y = (np.asarray(uhps.anneal.run(A, counts=c4, table=T4, num_steps=200 * 1600, seed=3)) for _ in range(2))
    fired = halved.calls
    with patch.object(anneal, "LEVEL_LOSS", 0.0):
        off = np.asarray(uhps.anneal.run(A, counts=c4, table=T4, num_steps=200 * 1600, seed=3))
    halved.calls = 0
    on = np.asarray(uhps.anneal.run(A, counts=c4, table=T4, num_steps=200 * 1600, seed=3))
r = np.random.default_rng(1).permutation(np.repeat(np.arange(4), 400))
e, er = levels_energy(A, None, T4, x), levels_energy(A, None, T4, r)
check("levels halved", {"one recursive bisection a run": fired == 2,
                        "counts held": np.array_equal(np.bincount(x, minlength=4), c4),
                        "deterministic": np.array_equal(x, y), "below a random state": e < er,
                        "shipped threshold silent on a grid": halved.calls == 0 and np.array_equal(on, off)},
      f"energy {e} (a random state {er}); LEVEL_LOSS 0 energy {levels_energy(A, None, T4, off)}")
# signed sparse couplings: the mend leaves the problem's couplings as they were, and a run of several cycles holds its
# counts
rng = np.random.default_rng(0)
A = sp.triu(sp.random(600, 600, density=0.01, random_state=0, data_rvs=lambda k: rng.normal(size=k)), 1)
A = (A + A.T).tocsr()
problem = _Swap(A, 1.0 - np.eye(4), np.zeros((600, 4)), np.full(4, 150), 3.0, 0.25)
before = (A.indptr.copy(), A.indices.copy(), A.data.copy())
_mended(problem, problem.start(rng))
x = uhps.anneal.run(A, counts=np.full(4, 150), table=1.0 - np.eye(4), num_steps=200 * 600, seed=0)
check("levels signed sparse",
      {"couplings unchanged by the mend":
           all(np.array_equal(a, b) for a, b in zip(before, (A.indptr, A.indices, A.data))),
       "counts held": np.array_equal(np.bincount(x, minlength=4), np.full(4, 150))}, f"nnz {A.nnz}")
# the cyclic exchanges read the values with a gain in and out alone: a negative 3-cycle among values 1, 3, 5 of 7 (the
# rest no gain) is found as it is; and 128 variables at two of 2,000 values, no couplings, a cut table, run in a child
# of at most 6 GB of address space within 120 s (a 2,000^3 min-plus product is 64 GB)
W = np.full((7, 7), np.inf)
W[1, 3], W[3, 5], W[5, 1], W[3, 1] = -1.0, 0.5, -0.2, 2.0
ring = _ring_search(W, 8)
code = """
import resource, numpy as np, scipy.sparse as sp, uhps
resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))
c = np.zeros(2000, dtype=np.int64); c[:2] = 64
x = uhps.anneal.run(sp.csr_matrix((128, 128)), counts=c, table=1.0 - np.eye(2000), num_steps=128 * 64, seed=1)
assert np.bincount(x, minlength=2000).tolist() == c.tolist()
print("held")
"""
try:
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    done, tail = out.returncode == 0, (out.stdout + out.stderr).strip()[-300:]
except subprocess.TimeoutExpired:
    done, tail = False, "timed out at 120 s"
check("levels exchanges over the values held", {"the 3-cycle": ring is not None and sorted(ring) == [1, 3, 5],
                                                "2,000 values, two held, within 6 GB and 120 s": done},
      f"{ring}; {tail}")
print("ok: every test passed")
