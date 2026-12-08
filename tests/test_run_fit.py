"""run()'s fit (RUN_FIT; the society's Graph seat, round 83: graph/r83/NOTES.md). Without a cold move (counts and categorical problems),
a budget under FIT_UNDER doublings of the scan (FIT_UNDER * K * W steps a variable) runs the scan at FIT_W sweeps a slice with no cold
tail, then restarts that share what is left of the budget, each from the best state at its grid's first edge; the re-anneals take only
what is left after their restart. Every other run is the old run bit for bit.
(F0) the shipped default is RUN_FIT = 1.
(F1) RUN_FIT = 0 is the old library: run()'s result on test_run_tail's six problems and a balanced partition has the same sha256 as the
     tree before the patch (--old FILE, written by --dump on that tree).
(F2) at the gate and above it (FIT_UNDER * K * W steps a variable, and a large budget), and on spins under it (a cold move beside the scan),
     RUN_FIT = 1 gives RUN_FIT = 0's result.
(F3) under the gate on counts (a partition at 70 steps a variable, a maximum-diversity problem at 96) and on a categorical problem: the fit
     runs (the scan's walks take FIT_W sweeps a slice, the restarts' W), no cold tail fires, the counts are held, the steps the walks took
     are at most the budget, and the result's energy is at most the scan's lowest.
Usage: test_run_fit.py --dump FILE (on any tree; the old one) | test_run_fit.py --old FILE (on the patched tree); the library on
PYTHONPATH. Its first line names the pfa package it imported. No data."""
import hashlib
import os
import sys

import numpy as np
import scipy.sparse as sp

import pfa
from pfa import anneal

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)), flush=True)
TABLE = np.array([[0.0, 0.0], [0.0, 1.0]])


def counts_problem(seed, n, m):
    rng = np.random.default_rng(seed)
    Q = np.triu(rng.integers(-100, 101, size=(n, n)), 1).astype(np.float64)
    return Q + Q.T, np.array([n - m, m], dtype=np.int64)


def grid_graph(r, c):
    """an r x c grid's adjacency, a mesh's form"""
    idx = np.arange(r * c).reshape(r, c)
    e = np.concatenate([np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1), np.stack([idx[:-1, :].ravel(), idx[1:, :].ravel()], 1)])
    n = r * c
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))), shape=(n, n))
    return A.tocsr()


def problems():
    rng = np.random.default_rng(8501)
    out = {}
    J = np.triu(rng.integers(-1, 2, size=(200, 200)) * (rng.random((200, 200)) < 0.5), 1).astype(np.float64)
    out["spin_dense"] = ("spin", J + J.T, None, 96 * 200, 5)
    e = rng.integers(0, 1000, size=(1500, 2))
    e = np.unique(np.sort(e[e[:, 0] != e[:, 1]], axis=1), axis=0)
    w = rng.choice([-1.0, 1.0], size=len(e))
    A = sp.coo_matrix((np.concatenate([w, w]), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))), shape=(1000, 1000)).tocsr()
    out["spin_sparse"] = ("spin", A, None, 96 * 1000, 6)
    D, c = counts_problem(8502, 300, 120)
    out["counts_cut"] = ("counts", -D, c, 96 * 300, 7)
    D, c = counts_problem(8503, 60, 20)
    out["counts_frozen"] = ("counts", -D, c, 2000 * 60, 8)
    D, c = counts_problem(8504, 300, 120)
    out["counts_floor"] = ("counts", -D, c, 16 * 300, 9)
    nv, q = 20, 3
    rows = nv * (q - 1)
    C = np.triu(rng.integers(-5, 6, size=(rows, rows)), 1).astype(np.float64)
    C = C + C.T
    for v in range(nv):
        C[2 * v:2 * v + 2, 2 * v:2 * v + 2] = 0.0
    out["categorical"] = ("sizes", C, np.full(nv, q, dtype=np.int64), 96 * nv, 10)
    G = grid_graph(40, 50)
    out["partition"] = ("part", G, np.array([1000, 1000], dtype=np.int64), 70 * 2000, 11)
    out["partition_gate"] = ("part", G, np.array([1000, 1000], dtype=np.int64), getattr(anneal, 'FIT_UNDER', 16) * anneal.K * anneal.W * 2000, 12)   # the gate (16 on the old tree, which has none)
    out["partition_large"] = ("part", G, np.array([1000, 1000], dtype=np.int64), 600 * 2000, 13)
    return out


def solve(kind, A, c, N, seed):
    if kind == "spin":
        x = pfa.run(A, num_steps=N, seed=seed)
    elif kind == "counts":
        x = pfa.run(A, counts=c, table=TABLE, num_steps=N, seed=seed)
    elif kind == "part":
        x = pfa.run(A, counts=c, table=1.0 - np.eye(2), num_steps=N, seed=seed)
    else:
        x = pfa.run(A, sizes=c, num_steps=N, seed=seed)
    return np.ascontiguousarray(np.asarray(x))


def sha(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


OLD = ("spin_dense", "spin_sparse", "counts_cut", "counts_frozen", "counts_floor", "categorical", "partition")


def dump(path):
    P = problems()
    with open(path, "w") as f:
        for name in OLD:
            x = solve(*P[name])
            f.write(f"{name} {x.dtype} {sha(x)}\n")
            print(f"DUMP {name}: {x.dtype} {sha(x)}", flush=True)


def energy(kind, A, c, x):
    if kind == "counts":   # table [[0, 0], [0, 1]]: the couplings among the variables at 1
        y = (x == 1).astype(np.float64)
        return float(0.5 * y @ A @ y)
    if kind == "part":     # the cut
        r, s = A.nonzero()
        return float(0.5 * np.sum(np.asarray(A[r, s]).ravel() * (x[r] != x[s])))
    raise ValueError(kind)


def watched(kind, A, c, N, seed):
    """the run with its walks recorded: (result, the sweeps of each walk's slice in order, the steps all walks took, the tails fired,
    the scan's lowest energy)"""
    sweeps, walks, lows = [], [], []
    orig_profile = anneal._profile

    def profile(*args, **kw):
        gen = orig_profile(*args, **kw)
        while True:
            try:
                v = next(gen)
            except StopIteration as end:
                lows.append(end.value[2][0])
                return end.value
            yield v
    classes = (anneal._Swap, anneal._Cats)
    origs = {cl: cl.walk for cl in classes}

    def wrap(cl):
        def walk(self, x, rng, *a):
            wk = origs[cl](self, x, rng, *a)
            sweeps.append(wk.w // self.n)
            walks.append(wk)
            return wk
        return walk
    anneal._profile = profile
    for cl in classes:
        cl.walk = wrap(cl)
    f0 = anneal.TAIL_FIRED[0]
    try:
        x = solve(kind, A, c, N, seed)
    finally:
        anneal._profile = orig_profile
        for cl in classes:
            cl.walk = origs[cl]
    return x, sweeps, sum(wk.spent() for wk in walks), anneal.TAIL_FIRED[0] - f0, lows[0] if lows else None


def main(argv):
    if len(argv) == 3 and argv[1] == "--dump":
        dump(argv[2])
        return 0
    if len(argv) != 3 or argv[1] != "--old":
        print(__doc__)
        return 2
    old = {}
    for line in open(argv[2]):
        name, dt, h = line.split()
        old[name] = f"{dt} {h}"
    res = []
    # (F0)
    res.append(("F0 default", {"RUN_FIT 1 by default": anneal.RUN_FIT == 1}, f"RUN_FIT as imported {anneal.RUN_FIT} (1)"))
    P = problems()
    # (F1)
    anneal.RUN_FIT = 0
    off = {}
    for name in list(P):
        off[name] = solve(*P[name])
        if name in OLD:
            got = f"{off[name].dtype} {sha(off[name])}"
            res.append((f"F1 {name}", {"the old tree's": got == old.get(name)}, f"RUN_FIT 0: {got}; the old tree: {old.get(name)}"))
    anneal.RUN_FIT = 1
    # (F2)
    for name in ("spin_dense", "spin_sparse", "counts_frozen", "partition_gate", "partition_large"):
        x = solve(*P[name])
        eq = np.array_equal(x, off[name])
        res.append((f"F2 {name}", {"equal to RUN_FIT 0": eq}, f"equal to RUN_FIT 0 {eq}"))
    # (F3)
    for name in ("partition", "counts_cut", "categorical"):
        kind, A, c, N, seed = P[name]
        x, sweeps, steps, fired, scan_low = watched(kind, A, c, N, seed)
        terms = {"the scan fitted": len(sweeps) >= 2 and sweeps[0] == anneal.FIT_W, "restarts at W": all(s == anneal.W for s in sweeps[1:]),
                 "no tail": fired == 0, "within the budget": steps <= N}
        text = f"walks' sweeps {sweeps[:6]}{'...' if len(sweeps) > 6 else ''}; steps {steps} of {N}; tails {fired}"
        if kind != "sizes":
            held = np.array_equal(np.bincount(x.astype(np.int64), minlength=len(c)), c)
            e = energy(kind, A, c, x)
            terms.update({"counts held": held, "not above the scan's lowest": scan_low is not None and e <= scan_low + 1e-6 * (1 + abs(scan_low))})
            text += f"; counts held {held}; energy {e} against the scan's lowest {scan_low}"
        res.append((f"F3 {name}", terms, text))
    ok = all(all(r[1].values()) for r in res)
    for name, terms, text in res:
        bad = [k for k, v in terms.items() if not v]
        print(f"PASS {name}: {text}" if not bad else f"FAIL {name} [failed: {'; '.join(bad)}]: {text}", flush=True)
    print("ok: every test passed" if ok else "FAIL: see above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
