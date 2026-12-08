"""run()'s cold tail (RUN_TAIL; the society's Schedule seat, round 80: schedule/r80/DESIGN_tail82.txt, DESK_tail82.txt; READ_tail80b,
READ_tail81b, READ_tailp81; R80.39). When the budget cuts run()'s scan (the last doubling that fits, the doubling before it moving more than a
tenth of the weight), the scan's heat capacity a variable over that doubling, c = b dE / (n ln 2), is at most TAIL_HEAT, and the entry has no
cold move beside it, that last doubling is spent instead on a cold tail from the scan's lowest state, beta from the scan's edge to
2^TAIL_SPAN times it. Every other run is the old run bit for bit.
(T0) the shipped default is RUN_TAIL = 1 (restored in round 82, R82.14), read before any test here sets the switch.
(T1) RUN_TAIL = 0 is the old library: run()'s result on six problems (spins on the array and the sparse kernels, counts cut and not cut, counts
     at the 16 n floor, a categorical problem) has the same sha256 as the tree before the patch (--old FILE, written by --dump on that tree).
(T2) a counts problem whose scan freezes (ends by STILL long before its budget): RUN_TAIL = 1 gives RUN_TAIL = 0's result and no tail fires;
     the scan is shown to end by STILL (its last two mobilities at most a tenth), so the case is not vacuous.
(T3) the tail's mechanics on a counts problem whose scan the budget cuts (96 steps a variable, as maximum diversity's P10 lines), with the
     c gate opened (TAIL_HEAT = inf, for this test only): one tail fires; the result holds the counts; its energy recounts to the scan's last
     lowest; the scan's charged work equals the old run's; the old run's mobility at its second-last doubling is above a tenth (the rule's
     own precondition). A scan the budget cuts is left suspended inside run() after its last yield (_solve's go() draws no more once the
     budget is spent), so the test draws it once more after run() returns: it must return at once, with no further yield, and that return
     is the scan's record (tailpatch82's T3 read no record there and failed: READ_tailpatch82).
(T3c) the same problem at the shipped TAIL_HEAT: the c the old run's scan read is printed; the tail fires iff that c is at most TAIL_HEAT;
     the switch-on run reads the same c (its scan is the old scan up to the decision); unfired, the result is RUN_TAIL = 0's bit for bit;
     fired, it is (T3)'s.
(T4) the rule itself, on _profile with a planted walk (the c gate opened): the last doubling that fits after a doubling that moved more than a
     tenth is a tail (a second walk from the lowest state, beta from b to 16 b and 16 b to 256 b, its work counted, its lower state taken, the
     edges and mobility returned without it); after a doubling that moved at most a tenth it is the old doubling and no tail fires.
(T5) spins at a budget that cuts the scan: no tail (the cold move runs beside the scan), the result equal to RUN_TAIL = 0's.
(T6) counts at 16 steps a variable (one doubling): no tail, the result equal to RUN_TAIL = 0's.
(T7) the c gate on both sides of TAIL_HEAT = 0.6, on _profile with planted walks that move (mobility 1): the last doubling's fall planted so
     that c = 4 dE / (1.25 ln 2) is 0.5955 (dE 0.129: a tail fires) and 0.6048 (dE 0.131: no tail, the old third doubling); the c the scan
     records equals the formula's to 1e-9 in both.
Every check prints the terms it tests and names the failed ones first. Usage: test_run_tail.py --dump FILE (on any tree; the old one) |
test_run_tail.py --old FILE (on the patched tree); the library on PYTHONPATH. Its first line names the pfa package it imported. No data."""
import hashlib
import math
import os
import sys

import numpy as np
import scipy.sparse as sp

import pfa
from pfa import anneal

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)), flush=True)
if hasattr(anneal, "RUN_FIT"):   # the tail is read on the unfitted run (the fit, RUN_FIT, runs no tail: tests/test_run_fit.py)
    anneal.RUN_FIT = 0
TABLE = np.array([[0.0, 0.0], [0.0, 1.0]])


def counts_problem(seed, n, m):
    """maximum diversity's form: couplings -D, D dense integers in [-100, 100], zero diagonal; counts (n - m, m)"""
    rng = np.random.default_rng(seed)
    Q = np.triu(rng.integers(-100, 101, size=(n, n)), 1).astype(np.float64)
    D = Q + Q.T
    return D, np.array([n - m, m], dtype=np.int64)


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
    out["counts_cut"] = ("counts", D, c, 96 * 300, 7)
    D, c = counts_problem(8503, 60, 20)
    out["counts_frozen"] = ("counts", D, c, 2000 * 60, 8)
    D, c = counts_problem(8504, 300, 120)
    out["counts_floor"] = ("counts", D, c, 16 * 300, 9)
    nv, q = 20, 3
    rows = nv * (q - 1)
    C = np.triu(rng.integers(-5, 6, size=(rows, rows)), 1).astype(np.float64)
    C = C + C.T
    for v in range(nv):
        C[2 * v:2 * v + 2, 2 * v:2 * v + 2] = 0.0
    out["categorical"] = ("sizes", C, np.full(nv, q, dtype=np.int64), 96 * nv, 10)
    return out


def solve(kind, A, c, N, seed):
    if kind == "spin":
        x = pfa.run(A, num_steps=N, seed=seed)
    elif kind == "counts":
        x = pfa.run(-A, counts=c, table=TABLE, num_steps=N, seed=seed)
    else:
        x = pfa.run(A, sizes=c, num_steps=N, seed=seed)
    return np.ascontiguousarray(np.asarray(x))


def sha(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def dump(path):
    with open(path, "w") as f:
        for name, (kind, A, c, N, seed) in problems().items():
            x = solve(kind, A, c, N, seed)
            f.write(f"{name} {x.dtype} {sha(x)}\n")
            print(f"DUMP {name}: {x.dtype} {sha(x)}", flush=True)


REC = {}


def install():
    orig = anneal._profile

    def profile(*args, **kw):
        gen = orig(*args, **kw)
        REC["gen"] = gen
        REC["yields"] = []
        while True:
            try:
                v = next(gen)
            except StopIteration as end:
                REC["end"] = end.value
                return end.value
            REC["yields"].append((float(v[0]), float(v[1])))
            yield v
    anneal._profile = profile


def ended(rec):
    """the scan's record (edges, mobility, lowest, steps): its return if run() drew it; else the scan is drawn once more here, after
    run() has returned, and must return at once (a cut scan's loop has no room left). Returns (record or None, how it was got)."""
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


class Planted:
    """a planted walk for (T4), (T7): w steps a slice; the states it returns cycle through `states`, energies through `energies`"""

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
    """drive _profile with planted walks; returns (yields, its return, the walks made, the steps' beta ranges, TAIL_FIRED's rise)"""
    log, walks = {"steps": []}, []

    def walk_from(x):
        walks.append(np.array(x))
        return Planted(states_per_walk[len(walks) - 1], energies[len(walks) - 1], log)
    f0 = anneal.TAIL_FIRED[0]
    gen = anneal._profile(walk_from, np.zeros(4), 10.0, np.ones(4), budget, [0], tail=True)
    ys = []
    while True:
        try:
            ys.append(next(gen))
        except StopIteration as end:
            ret = end.value
            break
    return ys, ret, walks, log["steps"], anneal.TAIL_FIRED[0] - f0


def main(a):
    if len(a) == 3 and a[1] == "--dump":
        dump(a[2])
        return 0
    if not (len(a) == 3 and a[1] == "--old"):
        print("usage: see the docstring")
        return 2
    old = {ln.split()[0]: ln.split()[1:] for ln in open(a[2]) if ln.strip()}
    install()
    P = problems()
    SHIPPED = anneal.TAIL_HEAT
    res = []   # (name, {term: bool}, text)
    # (T0) the shipped default (the society's R82.14): RUN_TAIL 1, read before any test here sets it
    res.append(("T0 default", {"RUN_TAIL 1 by default": anneal.RUN_TAIL == 1}, f"RUN_TAIL as imported {anneal.RUN_TAIL} (1)"))
    # (T1) the switch off is the old library
    anneal.RUN_TAIL = 0
    off = {}
    for name, (kind, A, c, N, seed) in P.items():
        x = solve(kind, A, c, N, seed)
        off[name] = x
        res.append((f"T1 {name}", {"sha equal to the old tree's": old.get(name) == [str(x.dtype), sha(x)]},
                    f"RUN_TAIL 0: {x.dtype} {sha(x)}; the old tree: {old.get(name)}"))
    anneal.RUN_TAIL = 1

    def on(name):
        kind, A, c, N, seed = P[name]
        f0 = anneal.TAIL_FIRED[0]
        REC.clear()
        anneal.TAIL_HEAT_SEEN[0] = None
        x = solve(kind, A, c, N, seed)
        return x, anneal.TAIL_FIRED[0] - f0, dict(REC), anneal.TAIL_HEAT_SEEN[0]
    # (T2) a freezing scan: no tail, the old result, and the scan shown to end by STILL
    x, fired, rec, _ = on("counts_frozen")
    end, how = ended(rec)
    mob = list(end[1]) if end else []
    res.append(("T2 counts_frozen", {"no tail": fired == 0, "equal to RUN_TAIL 0": np.array_equal(x, off["counts_frozen"]),
                                     "ended by STILL": len(mob) >= 2 and mob[-1] * 10 <= 1 and mob[-2] * 10 <= 1},
                f"tails fired {fired} (0); equal to RUN_TAIL 0 {np.array_equal(x, off['counts_frozen'])}; the scan's record {how}; its "
                f"doublings {len(mob)}, its last two mobilities {mob[-2:]} (both at most 0.1: it ended by STILL)"))
    # (T3) the mechanics with the c gate opened: one tail, the counts held, the energy recounted, the work the old run's
    kind, D, c, N, seed = P["counts_cut"]
    anneal.RUN_TAIL = 0
    REC.clear()
    anneal.TAIL_HEAT_SEEN[0] = None
    x_off = solve(*P["counts_cut"])
    rec0 = dict(REC)
    heat_off = anneal.TAIL_HEAT_SEEN[0]
    end0, how0 = ended(rec0)
    mob0 = list(end0[1]) if end0 else []
    anneal.RUN_TAIL = 1
    anneal.TAIL_HEAT = float("inf")
    x, fired, rec, heat_on = on("counts_cut")
    anneal.TAIL_HEAT = SHIPPED
    x_mech = x
    S = np.flatnonzero(x == 1)
    f = float(D[np.ix_(S, S)].sum() / 2.0)
    counts = np.bincount(x.astype(np.int64), minlength=2)
    last_low = rec["yields"][-1][1] if rec.get("yields") else None
    w_on, w_off = sum(v[0] for v in rec["yields"]), sum(v[0] for v in rec0["yields"])
    res.append(("T3 counts_cut", {"one tail": fired == 1, "counts held": np.array_equal(counts, c),
                                  "energy recounts": last_low is not None and abs(-f - last_low) <= 1e-6 * (1 + abs(f)),
                                  "work the old run's": w_on == w_off, "the old scan's record read": end0 is not None,
                                  "precondition (second-last mobility over 0.1)": len(mob0) >= 2 and mob0[-2] * 10 > 1},
                f"TAIL_HEAT inf for this test; tails fired {fired} (1); counts {counts.tolist()} against {c.tolist()}; -f {-f} against the "
                f"scan's last lowest {last_low}; the scan's work {w_on} against the old run's {w_off}; the old scan's record {how0}; its "
                f"doublings {len(mob0)}, its mobility by doubling {[round(v, 4) for v in mob0]}, at the second-last "
                f"{mob0[-2] if len(mob0) >= 2 else None} (above 0.1: the rule's precondition); c at the decision {heat_off}"))
    # (T3c) the same problem at the shipped gate: fires iff the c read is at most TAIL_HEAT; the same c on and off
    x, fired, rec, heat_on = on("counts_cut")
    want = heat_off is not None and heat_off <= SHIPPED
    same = np.array_equal(x, x_mech) if want else np.array_equal(x, x_off)
    res.append(("T3c counts_cut", {"c read": heat_off is not None, "the same c on and off": heat_on == heat_off,
                                   "fires iff c <= TAIL_HEAT": fired == (1 if want else 0),
                                   "result as (T3) if fired, as RUN_TAIL 0 if not": same},
                f"TAIL_HEAT {SHIPPED}; c read by the old scan {heat_off}, by the switch-on scan {heat_on}; tails fired {fired} "
                f"({1 if want else 0}); result {'equal to (T3)' if want else 'equal to RUN_TAIL 0'} {same}"))
    # (T4) the rule on _profile with planted walks (gate opened): budget 60, K 2, w 10: doublings at work 0, 20, 40, the third the last
    A0, B0 = [0, 0, 0, 0], [1, 1, 1, 1]
    anneal.TAIL_HEAT = float("inf")
    ys, ret, walks, steps, fired = run_profile([[A0, B0, A0, B0, A0, B0], [B0, B0]], [[0.0, -1.0, -2.0, -3.0, -4.0, -4.0], [-3.0, -5.0]])
    b = steps[-2][0] if len(steps) >= 2 else None   # the scan's edge after two doublings: 1.0 x sqrt(2)^4, 4 up to rounding
    res.append(("T4 tail", {"one tail": fired == 1, "two walks": len(walks) == 2, "three yields": len(ys) == 3,
                            "edge 4": b is not None and abs(b - 4.0) <= 1e-9 * 4.0,
                            "tail betas": b is not None and steps[-2:] == [(b, 16.0 * b), (16.0 * b, 256.0 * b)],
                            "the tail's lowest taken": ret[2][0] == -5.0, "edges and mobility without it": len(ret[0]) == 2 and len(ret[1]) == 2,
                            "work 60": ret[3] == 60},
                f"TAIL_HEAT inf for this test; after a moving doubling: tails {fired} (1); walks {len(walks)} (2); yields {len(ys)} (3); the "
                f"tail's beta ranges {steps[-2:]} (b about 4.0, then 16 b and 256 b); lowest {ret[2][0]} (-5.0, the tail's); edges "
                f"{len(ret[0])}, mobility {len(ret[1])} (2 each, without the tail); work {ret[3]} (60)"))
    ys, ret, walks, steps, fired = run_profile([[A0, B0, B0, B0, B0, B0]], [[0.0, -1.0, -2.0, -2.0, -2.0, -2.0]])
    anneal.TAIL_HEAT = SHIPPED
    res.append(("T4 no tail", {"no tail": fired == 0, "one walk": len(walks) == 1, "three yields": len(ys) == 3,
                               "three doublings, the second still": len(ret[1]) == 3 and ret[1][1] * 10 <= 1},
                f"after a doubling that moved {ret[1][1] if len(ret[1]) > 1 else None} (at most 0.1): tails {fired} (0); walks {len(walks)} "
                f"(1); yields {len(ys)} (3); mobility by doubling {ret[1]}"))
    # (T5) spins at a cutting budget: no tail; (T6) counts at the floor: no tail
    for name in ("spin_dense", "spin_sparse", "counts_floor"):
        x, fired, rec, _ = on(name)
        eq = np.array_equal(x, off[name])
        res.append((f"{'T5' if name.startswith('spin') else 'T6'} {name}", {"no tail": fired == 0, "equal to RUN_TAIL 0": eq},
                    f"tails fired {fired} (0); equal to RUN_TAIL 0 {eq}"))
    # (T7) the c gate at the shipped TAIL_HEAT, both sides: c = b dE / (n ln 2), b 4.0, n = w / W = 1.25
    for dE, fire in ((0.129, True), (0.131, False)):
        anneal.TAIL_HEAT_SEEN[0] = None
        e1 = -1.0 - dE
        ys, ret, walks, steps, fired = run_profile([[A0, B0, A0, B0, A0, B0], [B0, B0]], [[0.0, -1.0, -1.0, e1, e1, e1], [e1 - 0.1, e1 - 0.2]])
        seen = anneal.TAIL_HEAT_SEEN[0]
        b = steps[3][1] if len(steps) >= 4 else None   # the edge after two doublings
        want_c = b * (-1.0 - e1) / (10 / anneal.W * math.log(2.0)) if b is not None else None
        side = "below" if fire else "above"
        terms = {f"c {side} {SHIPPED}": seen is not None and ((seen <= SHIPPED) if fire else (seen > SHIPPED)),
                 "c as the formula's": seen is not None and want_c is not None and abs(seen - want_c) <= 1e-9,
                 "a tail iff below": fired == (1 if fire else 0), "walks": len(walks) == (2 if fire else 1),
                 "lowest": ret[2][0] == ((e1 - 0.2) if fire else e1), "work 60": ret[3] == 60}
        res.append((f"T7 c {side}", terms,
                    f"dE {dE}; c recorded {seen}, by the formula {want_c} (TAIL_HEAT {SHIPPED}); tails {fired} ({1 if fire else 0}); walks "
                    f"{len(walks)} ({2 if fire else 1}); lowest {ret[2][0]} ({(e1 - 0.2) if fire else e1}); work {ret[3]} (60); mobility "
                    f"{ret[1]}"))
    ok = all(all(r[1].values()) for r in res)
    for name, terms, text in res:
        bad = [k for k, v in terms.items() if not v]
        print(f"PASS {name}: {text}" if not bad else f"FAIL {name} [failed: {'; '.join(bad)}]: {text}", flush=True)
    print("ok: every test passed" if ok else "FAIL: see above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
