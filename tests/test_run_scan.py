"""The scan of run()'s plain solve (_solve, _profile), all on the plain run (RUN_LEVELS 0): the budget-fitted scan
(RUN_FIT) equal to RUN_FIT 0 at and above its gate and on spins, and under it a scan at FIT_W, restarts at W,
within the budget and not above the scan's lowest; the thin scan beside other moves (SCAN_THIN) on dense spins from
a start; the cold tail (RUN_TAIL, TAIL_HEAT) on the unfitted run: none on a frozen scan, one where the budget cuts
the scan (counts held, energy recounted, work RUN_TAIL 0's), firing iff c is at most TAIL_HEAT, its rule on _profile
with planted walks, and RUN_TAIL 0's result where it does not fire. Usage: PYTHONPATH=. python3
tests/test_run_scan.py (from the repository root); no data."""
import math
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import uhps
import uhps._anneal.core
from probes import TABLE, check, grid_graph
from uhps import anneal
from uhps._anneal.cats import _Cats
from uhps._anneal.core import _solve
from uhps._anneal.counts import _Swap
from uhps._anneal.spins import _Spins

LIBRARY = uhps._anneal

assert anneal.RUN_FIT == 1 and anneal.RUN_TAIL == 1, (anneal.RUN_FIT, anneal.RUN_TAIL)   # the shipped switches


def counts_problem(seed, n, m):
    """maximum diversity's form: D dense integers in [-100, 100], zero diagonal; counts (n - m, m)"""
    rng = np.random.default_rng(seed)
    Q = np.triu(rng.integers(-100, 101, size=(n, n)), 1).astype(np.float64)
    return Q + Q.T, np.array([n - m, m], dtype=np.int64)


def budget_problems():
    """name: (kind, couplings, counts or sizes, budget, seed), for the fit and tail sections"""
    rng = np.random.default_rng(8501)
    out = {}
    J = np.triu(rng.integers(-1, 2, size=(200, 200)) * (rng.random((200, 200)) < 0.5), 1).astype(np.float64)
    out["spin_dense"] = ("spin", J + J.T, None, 96 * 200, 5)
    e = rng.integers(0, 1000, size=(1500, 2))
    e = np.unique(np.sort(e[e[:, 0] != e[:, 1]], axis=1), axis=0)
    w = rng.choice([-1.0, 1.0], size=len(e))
    A = sp.coo_matrix((np.concatenate([w, w]),
                       (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))),
                      shape=(1000, 1000)).tocsr()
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
    out["partition_gate"] = ("part", G, np.array([1000, 1000], dtype=np.int64),
                             anneal.FIT_UNDER * anneal.K * anneal.W * 2000, 12)
    out["partition_large"] = ("part", G, np.array([1000, 1000], dtype=np.int64), 600 * 2000, 13)
    return out


def budget_solve(kind, A, c, N, seed):
    if kind == "spin":
        x = uhps.anneal.run(A, num_steps=N, seed=seed)
    elif kind == "counts":   # the scan's own run (_solve), as run() makes it where the cold move's gate is shut
        problem = _Swap(A, np.ascontiguousarray(TABLE, dtype=np.float64), np.zeros((A.shape[0], 2)),
                        np.asarray(c, dtype=np.int64), 3.0, 0.25)
        x = _solve(problem, N, np.random.default_rng(seed)).astype(np.int64)
    elif kind == "part":
        x = uhps.anneal.run(A, counts=c, table=1.0 - np.eye(2), num_steps=N, seed=seed)
    else:
        x = uhps.anneal.run(A, sizes=c, num_steps=N, seed=seed)
    return np.ascontiguousarray(np.asarray(x))


def budget_energy(kind, A, c, x):
    if kind == "counts":   # TABLE: the couplings among the variables at 1
        y = (x == 1).astype(np.float64)
        return float(0.5 * y @ A @ y)
    if kind == "part":     # the cut
        r, s = A.nonzero()
        return float(0.5 * np.sum(np.asarray(A[r, s]).ravel() * (x[r] != x[s])))
    raise ValueError(kind)


SCANS = []   # one record a _profile call: its generator, its yields (work, lowest), its return


def recording(orig):
    """a stand-in for core.py's _profile: each scan's record lands in SCANS"""
    def profile(*args, **kw):
        gen = orig(*args, **kw)
        rec = {"gen": gen, "yields": [], "end": None}
        SCANS.append(rec)
        while True:
            try:
                v = next(gen)
            except StopIteration as end:
                rec["end"] = end.value
                return end.value
            rec["yields"].append((float(v[0]), float(v[1])))
            yield v
    return profile


def ended(rec):
    """the scan's record (edges, mobility, lowest, steps): its return if run() drew it; else the scan is drawn once
    more here, after run() has returned, and must return at once (a cut scan's loop has no room left). Returns (record
    or None, how it was got)."""
    if rec.get("end") is not None:
        return rec["end"], "returned inside run()"
    if rec.get("gen") is None:
        return None, "no scan ran"
    n0 = len(rec["yields"])
    try:
        next(rec["gen"])
    except StopIteration as end:
        return end.value, f"drawn after run(): returned at once after {n0} yields"
    return None, f"drawn after run(): it YIELDED again after {n0} yields (not a cut scan)"


def watched(kind, A, c, N, seed):
    """the run with its walks recorded: (result, the sweeps of each walk's slice in order, the steps all walks took,
    the tails fired, the scan's lowest energy); needs _profile recording"""
    sweeps, walks = [], []
    classes = (_Swap, _Cats)
    origs = {cl: cl.walk for cl in classes}

    def wrap(cl):
        def walk(self, x, rng, *a):
            wk = origs[cl](self, x, rng, *a)
            sweeps.append(wk.w // self.n)
            walks.append(wk)
            return wk
        return walk
    SCANS.clear()
    f0 = anneal.TAIL_FIRED[0]
    with patch.object(_Swap, "walk", wrap(_Swap)), patch.object(_Cats, "walk", wrap(_Cats)):
        x = budget_solve(kind, A, c, N, seed)
    lows = [r["end"][2][0] for r in SCANS if r["end"] is not None]
    return x, sweeps, sum(wk.spent() for wk in walks), anneal.TAIL_FIRED[0] - f0, lows[0] if lows else None


class Planted:
    """a planted walk for _profile: w steps a slice; the states it returns cycle through `states`, energies through
    `energies`"""

    def __init__(self, states, energies, log):
        self.w, self.n, self.states, self.energies, self.log = 10, 0, states, energies, log

    def spent(self):
        return self.n

    def energy(self):
        return 0.0

    def step(self, b0, b1):
        i = len(self.log["steps"])
        self.log["steps"].append((b0, b1))
        self.n += self.w
        return self.energies[i % len(self.energies)], np.array(self.states[i % len(self.states)])


def run_profile(states_per_walk, energies, budget=60):
    """drive _profile with planted walks: (yields, its return, the walks made, the steps' beta ranges, TAIL_FIRED's
    rise)"""
    log, walks = {"steps": []}, []

    def walk_from(x):
        walks.append(np.array(x))
        return Planted(states_per_walk[len(walks) - 1], energies[len(walks) - 1], log)
    f0 = anneal.TAIL_FIRED[0]
    gen = LIBRARY.core._profile(walk_from, np.zeros(4), 10.0, np.ones(4), budget, [0], tail=True)
    ys = []
    while True:
        try:
            ys.append(next(gen))
        except StopIteration as end:
            ret = end.value
            break
    return ys, ret, walks, log["steps"], anneal.TAIL_FIRED[0] - f0


def spin_walks(A, N, seed):
    """run() from START with _Spins.walk recorded: (result, the sweeps a slice of each walk)"""
    swept, orig = [], _Spins.walk

    def walk(self, x, rng, sweeps=anneal.W, counted=False):
        swept.append(sweeps)
        return orig(self, x, rng, sweeps, counted)
    with patch.object(_Spins, "walk", walk):
        return np.asarray(uhps.anneal.run(A, num_steps=N, seed=seed, start=START)), swept


def on(name):
    f0 = anneal.TAIL_FIRED[0]
    SCANS.clear()
    anneal.TAIL_HEAT_SEEN[0] = None
    x = budget_solve(*P[name])
    return x, anneal.TAIL_FIRED[0] - f0, SCANS[-1] if SCANS else {}, anneal.TAIL_HEAT_SEEN[0]


P = budget_problems()
with patch.object(anneal, "RUN_LEVELS", 0), patch.object(LIBRARY.core, "_profile", recording(LIBRARY.core._profile)):
    # ---- the budget-fitted scan (RUN_FIT): equal to RUN_FIT 0 at and above its gate and on spins; under it, the fit
    # runs within budget; read on the scan's own run (budget_solve)
    FIT_SAME = ("spin_dense", "spin_sparse", "counts_frozen", "partition_gate", "partition_large")
    with patch.object(anneal, "RUN_FIT", 0):
        off = {name: budget_solve(*P[name]) for name in FIT_SAME}
    for name in FIT_SAME:
        eq = np.array_equal(budget_solve(*P[name]), off[name])
        check(f"fit {name}", {"equal to RUN_FIT 0": eq}, f"equal to RUN_FIT 0 {eq}")
    for name in ("partition", "counts_cut", "categorical"):
        kind, A, c, N, seed = P[name]
        x, sweeps, steps, fired, scan_low = watched(kind, A, c, N, seed)
        terms = {"the scan fitted": len(sweeps) >= 2 and sweeps[0] == anneal.FIT_W,
                 "restarts at W": all(s == anneal.W for s in sweeps[1:]), "no tail": fired == 0,
                 "within the budget": steps <= N}
        text = f"walks' sweeps {sweeps[:6]}{'...' if len(sweeps) > 6 else ''}; steps {steps} of {N}; tails {fired}"
        if kind != "sizes":
            held = np.array_equal(np.bincount(x.astype(np.int64), minlength=len(c)), c)
            e = budget_energy(kind, A, c, x)
            terms.update({"counts held": held, "not above the scan's lowest":
                          scan_low is not None and e <= scan_low + 1e-6 * (1 + abs(scan_low))})
            text += f"; counts held {held}; energy {e} against the scan's lowest {scan_low}"
        check(f"fit {name}", terms, text)

    # ---- the thin scan beside other moves (SCAN_THIN): spins under its gate scan at FIT_W sweeps a slice; at the
    # gate and above, and with SCAN_THIN 0, the scan's walks are at W and the run is SCAN_THIN 0's (dense spins from a
    # start: without one the array kernel runs no scan)
    _, J, _, _, seed = P["spin_dense"]
    n = J.shape[0]
    START = 2.0 * np.random.default_rng(4).integers(0, 2, n) - 1.0
    for per in (96, anneal.SCAN_THIN * anneal.K * anneal.W):
        x_on, sw_on = spin_walks(J, per * n, seed)
        with patch.object(anneal, "SCAN_THIN", 0):
            x_off, sw_off = spin_walks(J, per * n, seed)
        under = per < anneal.SCAN_THIN * anneal.K * anneal.W
        terms = {"walks at W with SCAN_THIN 0": set(sw_off) == {anneal.W}}
        if under:
            terms["the scan at FIT_W"] = anneal.FIT_W in sw_on
        else:
            terms.update({"no walk at FIT_W": anneal.FIT_W not in sw_on,
                          "equal to SCAN_THIN 0": np.array_equal(x_on, x_off)})
        check(f"thin spin_dense {per} a spin", terms,
              f"walks' sweeps on {sorted(set(sw_on))}, off {sorted(set(sw_off))}")

    # ---- the cold tail (RUN_TAIL), read on the unfitted run: when it fires, what it does, and RUN_TAIL 0's result
    # where it does not
    with patch.object(anneal, "RUN_FIT", 0):
        SHIPPED = anneal.TAIL_HEAT
        with patch.object(anneal, "RUN_TAIL", 0):
            off = {name: budget_solve(*P[name])
                   for name in ("counts_frozen", "spin_dense", "spin_sparse", "counts_floor")}
        # a scan that freezes (ends by STILL): no tail, RUN_TAIL 0's result
        x, fired, rec, _ = on("counts_frozen")
        end, how = ended(rec)
        mob = list(end[1]) if end else []
        check("tail counts_frozen", {"no tail": fired == 0,
                                     "equal to RUN_TAIL 0": np.array_equal(x, off["counts_frozen"]),
                                     "ended by STILL": len(mob) >= 2 and mob[-1] * 10 <= 1 and mob[-2] * 10 <= 1},
              f"tails fired {fired} (0); the scan's record {how}; its doublings {len(mob)}, its last two mobilities "
              f"{mob[-2:]} (both at most 0.1)")
        # a scan the budget cuts, the c gate opened: one tail, the counts held, the energy recounted, the scan's work
        # RUN_TAIL 0's
        kind, A, c, N, seed = P["counts_cut"]
        with patch.object(anneal, "RUN_TAIL", 0):
            SCANS.clear()
            anneal.TAIL_HEAT_SEEN[0] = None
            x_off = budget_solve(*P["counts_cut"])
            rec0 = SCANS[-1] if SCANS else {}
            heat_off = anneal.TAIL_HEAT_SEEN[0]
            end0, how0 = ended(rec0)
            mob0 = list(end0[1]) if end0 else []
        with patch.object(anneal, "TAIL_HEAT", float("inf")):
            x, fired, rec, heat_on = on("counts_cut")
        x_mech = x
        e = budget_energy(kind, A, c, x)
        counts = np.bincount(x.astype(np.int64), minlength=2)
        last_low = rec["yields"][-1][1] if rec.get("yields") else None
        w_on, w_off = sum(v[0] for v in rec["yields"]), sum(v[0] for v in rec0["yields"])
        check("tail counts_cut, gate open", {
            "one tail": fired == 1, "counts held": np.array_equal(counts, c),
            "energy recounts": last_low is not None and abs(e - last_low) <= 1e-6 * (1 + abs(e)),
            "work RUN_TAIL 0's": w_on == w_off, "RUN_TAIL 0's scan record read": end0 is not None,
            "precondition (second-last mobility over 0.1)": len(mob0) >= 2 and mob0[-2] * 10 > 1},
            f"tails fired {fired} (1); counts {counts.tolist()} against {c.tolist()}; energy {e} against the scan's "
            f"last lowest {last_low}; the scan's work {w_on} against RUN_TAIL 0's {w_off}; RUN_TAIL 0's scan record "
            f"{how0}; its mobility by doubling {[round(v, 4) for v in mob0]}; c at the decision {heat_off}")
        # the same problem at the shipped TAIL_HEAT: fires iff the c read is at most TAIL_HEAT; the same c on and off
        x, fired, rec, heat_on = on("counts_cut")
        want = heat_off is not None and heat_off <= SHIPPED
        same = np.array_equal(x, x_mech) if want else np.array_equal(x, x_off)
        check("tail counts_cut, shipped gate", {
            "c read": heat_off is not None, "the same c on and off": heat_on == heat_off,
            "fires iff c <= TAIL_HEAT": fired == (1 if want else 0),
            "result as the gate-open run if fired, as RUN_TAIL 0 if not": same},
            f"TAIL_HEAT {SHIPPED}; c read off {heat_off}, on {heat_on}; tails fired {fired} ({1 if want else 0}); "
            f"result {'equal to the gate-open run' if want else 'equal to RUN_TAIL 0'} {same}")
        # the rule on _profile with planted walks (gate opened; budget 60, K 2, w 10: doublings at work 0, 20, 40): a
        # tail after a moving doubling
        A0, B0 = [0, 0, 0, 0], [1, 1, 1, 1]
        with patch.object(anneal, "TAIL_HEAT", float("inf")):
            ys, ret, walks, steps, fired = run_profile([[A0, B0, A0, B0, A0, B0], [B0, B0]],
                                                       [[0.0, -1.0, -2.0, -3.0, -4.0, -4.0], [-3.0, -5.0]])
            b = steps[-2][0] if len(steps) >= 2 else None   # the scan's edge after two doublings: 4 up to rounding
            check("tail planted, moving", {
                "one tail": fired == 1, "two walks": len(walks) == 2, "three yields": len(ys) == 3,
                "edge 4": b is not None and abs(b - 4.0) <= 1e-9 * 4.0,
                "tail betas": b is not None and steps[-2:] == [(b, 16.0 * b), (16.0 * b, 256.0 * b)],
                "the tail's lowest taken": ret[2][0] == -5.0,
                "edges and mobility without it": len(ret[0]) == 2 and len(ret[1]) == 2, "work 60": ret[3] == 60},
                f"tails {fired} (1); walks {len(walks)} (2); yields {len(ys)} (3); the tail's beta ranges "
                f"{steps[-2:]} (b about 4.0, then 16 b and 256 b); lowest {ret[2][0]} (-5.0); edges {len(ret[0])}, "
                f"mobility {len(ret[1])} (2 each); work {ret[3]} (60)")
            # ... and none after a still doubling
            ys, ret, walks, steps, fired = run_profile([[A0, B0, B0, B0, B0, B0]],
                                                       [[0.0, -1.0, -2.0, -2.0, -2.0, -2.0]])
        check("tail planted, still", {
            "no tail": fired == 0, "one walk": len(walks) == 1, "three yields": len(ys) == 3,
            "three doublings, the second still": len(ret[1]) == 3 and ret[1][1] * 10 <= 1},
            f"tails {fired} (0); walks {len(walks)} (1); yields {len(ys)} (3); mobility by doubling {ret[1]}")
        # spins at a cutting budget (a cold move beside the scan) and counts at one doubling: no tail, RUN_TAIL 0's
        # result
        for name in ("spin_dense", "spin_sparse", "counts_floor"):
            x, fired, rec, _ = on(name)
            eq = np.array_equal(x, off[name])
            check(f"tail {name}", {"no tail": fired == 0, "equal to RUN_TAIL 0": eq},
                  f"tails fired {fired} (0); equal to RUN_TAIL 0 {eq}")
        # the c gate at the shipped TAIL_HEAT, both sides: c = b dE / (n ln 2), b 4.0, n 4 (the planted weight's
        # length)
        for dE, fire in ((0.415, True), (0.417, False)):
            anneal.TAIL_HEAT_SEEN[0] = None
            e1 = -1.0 - dE
            ys, ret, walks, steps, fired = run_profile([[A0, B0, A0, B0, A0, B0], [B0, B0]],
                                                       [[0.0, -1.0, -1.0, e1, e1, e1], [e1 - 0.1, e1 - 0.2]])
            seen = anneal.TAIL_HEAT_SEEN[0]
            b = steps[3][1] if len(steps) >= 4 else None   # the edge after two doublings
            want_c = b * (-1.0 - e1) / (4 * math.log(2.0)) if b is not None else None
            side = "below" if fire else "above"
            check(f"tail c {side}", {
                f"c {side} {SHIPPED}": seen is not None and ((seen <= SHIPPED) if fire else (seen > SHIPPED)),
                "c as the formula's": seen is not None and want_c is not None and abs(seen - want_c) <= 1e-9,
                "a tail iff below": fired == (1 if fire else 0), "walks": len(walks) == (2 if fire else 1),
                "lowest": ret[2][0] == ((e1 - 0.2) if fire else e1), "work 60": ret[3] == 60},
                f"dE {dE}; c recorded {seen}, by the formula {want_c}; tails {fired} ({1 if fire else 0}); walks "
                f"{len(walks)}; lowest {ret[2][0]}; work {ret[3]} (60); mobility {ret[1]}")
print("ok: every test passed")
