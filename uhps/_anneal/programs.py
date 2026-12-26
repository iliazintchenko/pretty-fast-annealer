"""Set partitioning and integer programming."""
import ctypes
import functools
import time
from sys import float_info as _float_info
from typing import NamedTuple

import numpy as np

from .bindings import _BranchPair, _lib
from .certificates import certify as _certify, exact as _exact_number
from .graphs import _cover_weight, cover
from .loop import _Split, _check_budget, _clock, _clocked, _cpu_end, _end, _entry_t0, _report, _resume, _tree_move
from .reduction import _kernel_index, _lift_vertices, _reduce_vertices, _spans, _twins
from .run import _Subset, _memory, _planned, _run
from .sat import setcover

SETPART_DUALS = 300   # > 0: the rows' starting weights are Lagrangian multipliers from this many subgradient steps (at least 1); 0: SETPART_W0
SETPART_GRAIN = 64     # the kernel counts costs and weights in 1 / this of a cost unit
SETPART_DUAL_WORK = 3e7   # the subgradient steps at most this many matrix entries read in all
SETPART_DUAL_GAP = 1.0   # the subgradient's target, this share above the best bound
SETPART_W0 = 1.0       # each row's starting weight, in units of the mean cost per row of a column (c_j / |j|)
SETPART_INC = 0.002     # a row's weight rise for each step it is left out, in the same units
SETPART_SMOOTH = 5     # > 0: every this many steps times the rows, all weights scaled by SETPART_RHO; 0: never
SETPART_RHO = 0.8
SETPART_TARGET = 0.05   # the scaling only when at least this share of the period's steps ended with no row left out
SETPART_STALL = 10     # steps without a new best, times the rows, before the walk restarts from its best
SETPART_TABU = (10, 10)   # an ejected column may not re-enter for the first plus a draw below the second steps
SETPART_DIVES = 100    # the most dives from the LP's optimum: the first fixes its largest column, the later draw one
SETPART_DIVE_TOP = 3   # among this many largest
SETPART_LP_CPU = 0.5   # with cpu_limit: the LP and its dives but the first end by this share of it (the first by cpu_limit)
SETPART_LP_ROWS = 2000   # the LP up to this many rows
SETPART_SB = 8         # the tree branches on the best of at most this many fractional columns, by pseudocost score,
SETPART_SB_LOOK = 4    # strong branching on those of fewer than SETPART_SB_REL pseudocost samples a side, until this many
SETPART_SB_REL = 2     # in a row do not beat the best
SETPART_CUTS = 0.5     # the LP's clique cut rows at most, a share of the rows
SETPART_CUT_ROUNDS = 20   # rounds of clique cuts at the root
SETPART_CUT_PER = 0.1  # cuts a round at most, a share of the rows (at least 1)
SETPART_LP_UNIT = 1.2e10  # the LP's counted work (mipt.c) in a nominal second: about ten CPU seconds, so the
                        # tree's slices run ten times their nominal length
SETPART_UNIT = 1.5e8   # counted work (column and row entries read) in the loop's nominal second, about one CPU second


@_clocked(meaning="one row or column entry read", feasible=lambda r, b, a: r[1] is not None)
def setpartition(rows, *, costs=None, columns: int | None = None, num_steps: int | None = None, seed: int = 42,
                 cpu_limit: float = 0.0, books: dict | None = None) -> tuple[int, np.ndarray | None]:
    """
    Set partitioning: rows a sequence of rows, each a non-empty sequence of column ids from 0 (columns defaults to the
    largest named plus one); costs one non-negative int per column, all ones if None. Minimises the total cost of a set
    of columns covering every row exactly once.
    Columns with the same rows are folded to the cheapest. The walk (setpart.c) runs the partial form: the chosen
    columns are always disjoint, a row left out costs its weight, a step inserts the column of least change through a
    row left out and ejects the columns it meets, and the rows left out rise in weight each step (SETPART_W0,
    SETPART_INC, SETPART_SMOOTH); an ejected column is tabu for a while (SETPART_TABU); a walk restarts from its best
    after SETPART_STALL steps a row without a new one. Fresh walks open as lanes of the loop, until num_steps of
    counted work or cpu_limit seconds of process CPU. Before the walks (up to SETPART_LP_ROWS rows), the LP by a
    revised simplex on a sparse LU of the basis (mipt.c, the dual simplex from logicals fixed at 0, then the primal
    over a working set a scan of all columns grows; clique cuts, the clique of columns meeting pairwise of largest LP
    value around each fractional column, as "<= 1" rows, up to SETPART_CUT_ROUNDS rounds) and up to SETPART_DIVES
    dives from its optimum (columns at 1 fixed, else one of the SETPART_DIVE_TOP largest; the LP solved again from its
    basis), within SETPART_LP_CPU of cpu_limit but the first dive, which runs (to its end, within cpu_limit) once the
    LP is solved: the best dive is the first best, the walks keep only the columns whose
    reduced cost leaves room below it, and the run ends at the LP's Lagrangian bound rounded up. The
    first lane also holds a tree over the dives (_lp_tree): a fractional column fixed at 1, then banned, the column
    chosen by strong branching (the children's LPs solved, the product of their bound gains; at most SETPART_SB
    columns by pseudocost score, until SETPART_SB_LOOK in a row do not beat the best; pseudocosts alone once a column
    has SETPART_SB_REL samples a side), the child of the lower bound first; each node's LP solved again from its
    parent's basis, nodes pruned by their Lagrangian bound rounded up against the run's best b, columns whose bound
    plus reduced cost exceeds b - 1 banned; a tree searched whole ends the run (the best is optimal).
    Returns (cost, x), x one 0/1 per column, checked to partition the rows; (-1, None) if no partition was found.
    books gets "setpart" (rows, columns, columns kept), "lp" (bound, pivots, cuts, columns kept), "dive" (the best
    dive's cost), "spent", "log", "lanes", "proven" (optimality or infeasibility verified on the original columns).
    The LP bound on an integer partition is None if the verifier cannot establish it.
    """
    rows = [r if isinstance(r, (list, tuple, range, np.ndarray)) else list(r) for r in rows]
    dual = {"direct": True}
    cost, x = _solve_partition(rows, costs, columns, num_steps, seed, cpu_limit, books, dual)
    if books is not None:
        c = costs if costs is not None else np.ones(books["setpart"][1], np.int64)
        _certify_program(c, rows, (cost if x is not None else None, x, None), books, None, None, None, dual)
    return cost, x


def _solve_partition(rows, costs, columns, num_steps, seed, cpu_limit, books, dual):
    t0 = _entry_t0()
    ln = np.fromiter(map(len, rows), dtype=np.int64, count=len(rows))
    if not rows or (ln == 0).any():
        raise ValueError("every row needs at least one column")
    cj = np.concatenate(rows)
    exact = cj.dtype.kind in "iu" and (costs is None or np.asarray(costs).dtype.kind in "iu")
    cj = np.asarray(cj, dtype=np.int64)
    if cj.min() < 0:
        raise ValueError("column ids start at 0")
    n = int(cj.max()) + 1 if columns is None else int(columns)
    if n <= int(cj.max()):
        raise ValueError("columns must cover every id")
    c = np.ones(n, dtype=np.int64) if costs is None else np.asarray(costs, dtype=np.int64)
    if c.shape != (n,) or (c < 0).any():
        raise ValueError("costs must give one non-negative int per column")
    _check_budget(num_steps, seed, cpu_limit)
    # Leave time to lift the point, check it and release the column arrays.
    cpu_limit -= min(0.1 * cpu_limit, 0.01 + 2e-7 * n)
    end = t0 + cpu_limit if cpu_limit else 0.0
    expired = _end(cpu_limit, t0)
    m = len(rows)
    del rows
    ri = np.repeat(np.arange(m, dtype=np.int64), ln)
    pairs = np.sort(cj * m + ri)
    if (pairs[1:] == pairs[:-1]).any():
        raise ValueError("a column named twice in one row")
    pc, pr = divmod(pairs, m)
    cnt = np.bincount(pc, minlength=n)
    used = np.flatnonzero(cnt)
    cls, K, _ = _twins(np.r_[0, np.cumsum(cnt)], pr)
    if len(K) < len(used):   # equal columns can exchange for the cheapest one, ties by original id
        best = c[K]
        np.minimum.at(best, cls[used], c[used])
        cheap = used[c[used] == best[cls[used]]]
        K.fill(n)
        np.minimum.at(K, cls[cheap], cheap)
        K.sort()

    def csr(K):   # the columns K: (column offsets, their rows, row offsets, their columns, costs)
        pos = _kernel_index(n, K)
        keep = pos[pc] >= 0
        kc_, kr = pos[pc[keep]], pr[keep]
        coff = np.concatenate([[0], np.cumsum(np.bincount(kc_, minlength=len(K)))]).astype(np.int64)
        o = np.argsort(kr, kind="stable")   # already in column order
        roff = np.concatenate([[0], np.cumsum(np.bincount(kr, minlength=m))]).astype(np.int64)
        return coff, np.ascontiguousarray(kr, dtype=np.int32), roff, np.ascontiguousarray(kc_[o], dtype=np.int32), np.ascontiguousarray(c[K], dtype=np.int64)

    coff, crow, roff, rcol, kc = csr(K)
    kn = len(K)
    if books is not None:
        books["setpart"] = (m, n, kn)
    if (np.diff(roff) == 0).any():
        return -1, None
    unit = max(float(np.mean(kc / np.diff(coff))), 1.0)
    # Keep each scaled column representable on entry. The walk sums in wider arithmetic.
    S = min(SETPART_GRAIN, (2**63 - 1) // max(1, int(kc.max())))
    inc = max(int(round(SETPART_INC * unit * S)), 1)
    goal, dive, lpv, hl, rc = None, None, None, None, None
    K0, kc0, coff0, crow0, roff0, rcol0 = K, kc, coff, crow, roff, rcol   # the LP reads its arrays in place
    priced = {}

    def certify(path, bans):
        # Only two complementary branches can lift a parent's bound, even during strong branching.
        if books is None or not exact or dual.get("scaled") or expired():
            return
        b = _lib.uhps_splp_check(hl, kc0, len(bans), bans, end)
        v = np.inf if b < 0 else b
        while v > priced.get(path, -1):
            priced[path] = v
            if not path:
                dual["partition"] = v
                break
            drop, fix = path[-1]
            other = ((), drop[0]) if drop else ((fix,), -1)
            path = path[:-1]
            v = min(v, priced.get(path + (other,), -1))

    keep = np.ones(kn, dtype=bool)
    stop = t0 + SETPART_LP_CPU * cpu_limit if end else 0.0
    if m <= SETPART_LP_ROWS and (not stop or time.process_time() < stop):
        hl = _lib.uhps_splp_open(m, kn, roff, rcol, coff, crow, kc, int(seed), int(SETPART_CUTS * m), SETPART_CUT_ROUNDS,
                                max(1, int(SETPART_CUT_PER * m)))
        out, xd = np.zeros(2), np.empty(kn, dtype=np.int32)
        rc = np.empty(kn)
        lb = _lib.uhps_splp_root(hl, kc, stop, out, rc)
        lpv = (float(lb), int(out[0]), int(out[1]))
        if lb > -np.inf:
            certify((), np.empty(0, np.int32))
        if lb == np.inf:   # the LP, possibly strengthened by clique cuts, proves no partition exists
            _lib.uhps_splp_close(hl)
            if books is not None:
                books.update(lp=lpv, dive=None, spent=0, log=[], lanes=None, proven=True)
            return -1, None
        if np.isfinite(lb): goal = float(np.ceil(lb - 1e-6 * max(1.0, abs(lb))))
        for q in range(SETPART_DIVES if goal is not None else 0):
            until = stop if q else end   # the first dive may use the rest of the run
            if until and time.process_time() >= until: break
            status = _lib.uhps_splp_dive(hl, SETPART_DIVE_TOP if q else 1, int(seed) * 7919 + q, until, xd)
            if status:
                e = _cover_weight(kc[xd != 0])
                if dive is None or e < dive[0]: dive = (e, xd.copy())
                if e == dual.get("partition"):
                    goal = e
                if e <= goal or status == 2: break
        if goal is None:
            _lib.uhps_splp_close(hl); hl = None
    if dive is not None and dive[0] > goal and not expired():
        # A partition holding j costs at least the bound plus j's reduced cost.
        keep = (rc <= dive[0] - lb + 1e-6 * max(1.0, abs(lb))) | (dive[1] != 0)
        K, dive = K[keep], (dive[0], np.ascontiguousarray(dive[1][keep]))
        coff, crow, roff, rcol, kc = csr(K)
        kn = len(K)
        lpv += (kn,)
    proven, tree_own = [dive is not None and dive[0] == dual.get("partition")], [np.inf]

    def tree():   # the LP-guided tree over the dives (_lp_tree): column dichotomies chosen by strong branching
        ban, cut, ids, pre, par = [np.zeros(0, dtype=np.int32)], [np.inf], {}, {}, {}
        tol = 1e-6 * max(1.0, abs(lb))
        ps, pn = np.zeros((2, len(K0))), np.zeros((2, len(K0)), dtype=np.int64)   # pseudocosts (fix, ban): gain a unit

        def lp(path):   # the LP of path's node from its parent's basis: (bound, its nonzero columns, their values)
            fx = np.array([f for _, f in path if f >= 0], dtype=np.int32)
            bn = np.concatenate([ban[0]] + [np.asarray(b, dtype=np.int32) for b, _ in path])
            x = np.zeros(len(K0))
            v = _lib.uhps_splp_node(hl, kc0, len(fx), fx, len(bn), np.ascontiguousarray(bn, dtype=np.int32), end,
                                   max(lpv[1], m), ids.setdefault(path, len(ids)), ids[path[:-1]] if path else -1, x)
            if v > -np.inf:
                certify(path, ban[0])
            nz = np.flatnonzero(x > 1e-6)
            return v, nz, x[nz]

        def learn(s, j, v, w, d):   # pseudocost of column j's side s from its parent's v, the child's w, distance d
            if np.isfinite(v) and np.isfinite(w):
                ps[s, j] += max(w - v, 0.0) / d; pn[s, j] += 1

        def node(path):
            if expired():
                return None
            v, nz, xz = pre.pop(path) if path in pre else lp(path)
            if path in par:
                s, j, pv, d = par.pop(path); learn(s, j, pv, v, d)
            if v == -np.inf:
                return None
            bound = float(np.ceil(v - tol))
            fr = (xz < 1 - 1e-6)
            if not fr.any():
                # A cached leaf can use columns removed since the probe. Prune
                # before lifting it, retaining fractional probes for learning.
                if bound >= cut[0]:
                    return bound, [], None
                on = np.zeros(len(K0), dtype=bool); on[nz] = True
                if (np.bincount(crow0[np.repeat(on, np.diff(coff0))], minlength=m) != 1).any() or (on & ~keep).any():
                    return None
                return bound, None, (_cover_weight(kc0[on]), np.ascontiguousarray(on[keep], dtype=np.int32))
            frac, f = nz[fr], xz[fr]
            avg = [ps[s].sum() / pn[s].sum() if pn[s].sum() else 1.0 for s in (0, 1)]
            g = [np.where(pn[s, frac] > 0, ps[s, frac] / np.maximum(pn[s, frac], 1), avg[s]) * d
                 for s, d in ((0, 1 - f), (1, f))]
            score = np.maximum(g[0], 1e-6) * np.maximum(g[1], 1e-6)
            unreliable = (pn[:, frac].min(axis=0) < SETPART_SB_REL).astype(np.int32)
            probes, errors = {}, []

            def children(j):
                return [path + (((), j),), path + (((j,), -1),)]

            @_BranchPair
            def pair(i, gain):
                nonlocal bound
                try:
                    j = int(frac[i])
                    results = []
                    for s, kp in enumerate(children(j)):
                        if expired():
                            return -2
                        w, nz, x = lp(kp)
                        results.append((w, nz, x))
                        gain[s] = w - v
                        learn(s, j, v, w, f[i] if s else 1 - f[i])
                    probes[i] = results
                    low, high = sorted(r[0] for r in results)
                    bound = max(bound, float(np.ceil(low - tol)))
                    if bound >= cut[0]:
                        return -1
                    return int(np.ceil(high - tol) >= cut[0] or
                               any(np.isfinite(w) and not (x < 1 - 1e-6).any() for w, _, x in results))
                except BaseException as exc:   # propagate across the native callback boundary
                    errors.append(exc)
                    return -2

            pick = _lib.uhps_mipt_branch(len(f), score, unreliable, SETPART_SB, SETPART_SB_LOOK, pair)
            if errors:
                raise errors[0]
            if pick < 0:
                return None if pick == -2 else (bound, [], None)
            j = int(frac[pick])
            kids = children(j)
            if pick in probes:
                pre.update(zip(kids, probes[pick]))
                if pre[kids[1]][0] < pre[kids[0]][0]:
                    kids.reverse()
            else:
                for s, kp in enumerate(kids):
                    par[kp] = (s, j, v, f[pick] if s else 1 - f[pick])
            return bound, [k[-1] for k in kids], None

        def ub(b):   # a partition below the best b costs at most b - 1: columns whose bound + reduced cost exceed it out
            if b < cut[0]:
                cut[0] = b
                ban[0] = np.flatnonzero(rc > b - 1 - lb + tol).astype(np.int32)
            return b
        return _tree_move(node, ub, lambda: _lib.uhps_splp_work(hl), SETPART_UNIT / SETPART_LP_UNIT, tree_own,
                          done=lambda: proven.__setitem__(0, True), end=expired)

    if SETPART_DUALS and (dive is None or dive[0] > goal) and not expired():
        # Price the full columns, including those fixed out by the dive.
        iters = max(1, min(int(SETPART_DUALS), int(SETPART_DUAL_WORK // len(crow0))))
        u = _sp_duals(coff0, crow0, roff0, rcol0, kc0, iters, end)
        w0 = np.clip(np.round(u * S), 1, np.nextafter(float(2**63), 0)).astype(np.int64)
    else:
        w0 = np.full(m, max(int(round(SETPART_W0 * unit * S)), 1), dtype=np.int64)
    walk = (m, kn, roff, rcol, coff, crow, kc * S, w0, inc, int(SETPART_SMOOTH * m), int(SETPART_RHO * 1024),
            int(SETPART_TARGET * 1024), int(SETPART_STALL * m), int(SETPART_TABU[0]), int(SETPART_TABU[1]), end)
    eb, xb = dive if dive is not None else (np.inf, None)
    if expired():
        if hl is not None:
            _lib.uhps_splp_close(hl)
        log = dict(spent=0, log=[], lanes=None)
    else:
        cp = _SetpartSubset(walk, kc, np.random.default_rng(seed), None if hl is None else tree, hl, proven)
        if cpu_limit > 2 and dive is not None:   # more than the walk's opening two-second slice
            cp.unit *= 0.5   # give the tree a chance to improve the dive sooner
        cp.first = (eb, xb, 0)
        log = {}
        xb = _run(subset=kn, cost=cp, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit, target=goal, books=log)
        eb = cp.result
    if books is not None:
        books.update(lp=lpv, dive=None if dive is None else dive[0], spent=log["spent"], log=log["log"],
                     lanes=log["lanes"], proven=proven[0])
    if xb is None:
        return -1, None
    x = _lift_vertices(np.zeros(n, np.int32), K, np.asarray(xb) != 0)
    cov = np.bincount(pr[x[pc] != 0], minlength=m)   # the check: every row covered once
    if (cov != 1).any() or _cover_weight(c[x != 0]) != int(eb):
        raise RuntimeError("the best set is not a partition of its cost")
    return int(eb), x


class _SetpartSubset(_Subset):
    """setpartition()'s pricer (run()'s subset form): setpart.c's walk (uhps_sp_open, _close) on the kept columns, each
    lane's seed drawn from g, lane 0 taking the run's best; with the LP (hl) its tree beside lane 0's walk (tree: the
    move's maker) and an idle move beside the others', the run ending once the tree proves its best (proven); the cost
    the chosen columns' (inf for none); the LP closed after the walks."""
    pre, settle, fallback, tree_slot = "sp", True, False, 1

    def __init__(self, walk, kc, g, tree, hl, proven):
        self.walk, self.kc, self.g, self.tree, self.hl, self.proven = walk, kc, g, tree, hl, proven
        self.n, self.unit = walk[1], SETPART_UNIT
        self.take = "replay"
        self.done = lambda: proven[0]

    def new(self, k, seed, num_steps, cpu_limit):   # a walk of its own seed
        return _lib.uhps_sp_open(*self.walk, int(self.g.integers(1, 2**63)))

    def best(self, h):
        bx = np.empty(self.n, dtype=np.int32)
        _lib.uhps_sp_best(h, bx)
        return _cover_weight(self.kc[bx != 0]) if bx.any() else np.inf, bx

    def free(self, h):
        _lib.uhps_sp_close(h)

    def close(self):
        if self.hl is not None:
            _lib.uhps_splp_close(self.hl)

    def check(self, x, e):
        self.result = _cover_weight(self.kc[x != 0])
        if self.result != int(e):
            raise RuntimeError(f"the best set costs {self.result}, the search's best {e}")



def _sp_duals(coff, crow, roff, rcol, c, iters, end):
    """Lagrangian multipliers of the rows of a set partitioning (each row = 1): subgradient steps on
    L(u) = sum u + sum_j min(0, c_j - u(rows of j)), from u_r the least c_j / |j| through r, the step toward 2 per cent
    above the best L, halved after 20 steps without a higher L. Returns the best u found."""
    from scipy.sparse import csr_matrix
    # The gradient counts selected columns per row. Keep the column sums in their original reduction order.
    rows = csr_matrix((np.ones(len(rcol)), rcol, roff), shape=(len(roff) - 1, len(c)))
    ratio = c / np.diff(coff)
    u = np.minimum.reduceat(ratio[rcol], roff[:-1])
    best, ub, lam, idle = -np.inf, u.copy(), 2.0, 0
    for _ in range(iters):
        if end and time.process_time() >= end:
            break
        rc = c - np.add.reduceat(u.take(crow), coff[:-1])
        L = float(u.sum() + np.minimum(rc, 0).sum())
        if L > best + 1e-9:
            best, ub, idle = L, u.copy(), 0
        else:
            idle += 1
            if idle >= 20:
                lam, idle = lam / 2, 0
        gr = 1.0 - rows @ (rc < 0)
        nn = float(gr @ gr)
        if nn == 0 or lam < 1e-4:
            break
        u = u + lam * (abs(best) * SETPART_DUAL_GAP + 1e-9 + best - L) / nn * gr
    return ub


BINARY_UNIT = 2.814e8   # counted work in the loop's nominal second (about one CPU second of the kernel)
BINARY_SENSES = {"<=": 0, ">=": 1, "=": 2}
BINARY_TARGET = 0.2     # > 0: on assignment structure the kick is a descent under an excess-load penalty adapted towards this share of feasible results
                        # (gap.c's mp_pkick), on packing structure the same over flips and swaps (mp_gkick); 0: KICK, and the base moves alone
BINARY_INFEASIBLE = 25  # the infeasible pool's size: results over a capacity kept as starts
BINARY_REPAIRED = 0.5   # the share of the results over a capacity that are repaired
BINARY_CROSS = 0.5      # the share of the starts drawn from the infeasible pool that are children of it and the best (each job's agent from one)
BINARY_KICK = 0.5       # with BINARY_TARGET, the share of the kicks on assignment structure that stay KICK's (from the best, within capacity)
BINARY_RATE = 0.2       # the penalty's step after each descent, in e-folds per unit of the target's error (0: the penalty fixed)
BINARY_STALL = 2        # once feasible: the walk restarts from the best after this times the steps the last restart took
                        # to its last best (at least 1000) without a new best; before, after 1e6
BINARY_KICKS = 3        # at such a restart, this many ejections (a variable of the objective one unit cheaper, its rows
                        # left to the walk)
BINARY_DEPEND = 4       # > 0: a continuous variable in at most this many of the kernel's rows (an equality counts twice) is re-set to its
                        # best response after every move of a variable sharing a row with it, the move scored with the responses; 0: off
BINARY_CARRY = 2        # > 0: on 0-1 programs off assignment structure a flip may carry the literals its new value forces through single rows
                        # of both signs (a term larger than the row's slack), closed up to this many, scored as one move beside the plain flip,
                        # and a feasible point's objective variable moved to its cheaper value with them when every row holds; 0: off


BINARY_TREE = 256       # > 0: a 0-1 program of at most this many variables is first searched depth first with bound propagation
BINARY_TREE_SHARE = 0.125   # for this share of the run (num_steps, cpu_limit); an exhausted search ends the run with its optimum
BINARY_TREE_DELTA = 2e-6    # on fractional costs the tree's improvement threshold: an exhausted search proves no point below its best less this
BINARY_LPTREE = 0.05    # > 0: a program off assignment structure (no Q; a 0-1 program off packing structure past BINARY_TREE variables and with fewer
                        # rows than variables, so its LP's basic points hold at most m of the n fractional) first runs the LP tree
                        # (mipt.c) past this share of the run while its last point came in the first half of its time (half that given none), at most
                        # BINARY_LPTREE_CAP of the run; the search follows from the zero start, the better point kept
BINARY_LPTREE_CAP = 0.5
BINARY_FLIPS = 1       # > 0: on 0-1 programs off packing structure the LP tree's dual simplex flips bounds in its ratio test; 0: off
BINARY_MERGE = 1        # > 0: the LP tree's rows of a 0-1 program with implication rows merged into at-most-one rows (_Binary.merged); 0: off
BINARY_LPTREE_ROOT = 0.02   # a 0-1 program off packing structure takes the LP tree only when its root LP solves within this share of the run
BINARY_RINS = 0.1       # > 0: with the LP tree, this share of the run (once the walk holds a point) goes to the tree below the best,
BINARY_RINS_ROUNDS = 8  # in rounds of at most 1/BINARY_RINS_ROUNDS of it, each with the integers the best shares with the root LP fixed
                        # (packing structure: the share of them farthest from the root LP's threshold by |reduced cost|, the core)
BINARY_RINS_FREE = 0.8  # with a probability scaled by this after a round that searches its neighbourhood through (by its inverse after one that runs out),
                        # or set halfway to the last of the other kind since the last point when that lies on the way
BINARY_RENS = 0.1       # > 0: this share of what the LP tree leaves goes to RENS (mipt.c), below its point (given none, the tree's patience)
BINARY_PROBE = 0.1      # > 0: with a point from the LP tree, the walk ends past this share of the run (from its start) while it
                        # holds no point below the tree's; the rest of the run goes to the rounds below the best
BINARY_INDEP_STEPS = 1.7e6   # an independent-set program: cover()'s num_steps (exchange steps, about a CPU second's) per BINARY_UNIT
BINARY_RINS_CUTS = 20   # rounds of cuts at the root of each round's tree (mipt.c: Gomory's from the tableau, c-MIR and flow
                        # covers on the rows and their aggregates, lifted knapsack covers, implied bounds from probing)
BINARY_LPTREE_UNIT = 4.0   # the tree's counted work per unit of the search's
BINARY_AGGREGATE = 8    # >= 0: an integer program with a variable outside 0-1 of nonzero cost in an "=" row of integers has its defined
                        # integers (outside 0-1, fixed by an "=" row of integers whose other coefficients and side their coefficient
                        # divides) substituted out first, each while the terms added exceed those removed by at most this
                        # (multi-aggregation; the walk, the LP tree and RENS see the program without them); < 0: off
BINARY_PARITY = 16      # > 0: a program of parity rows (every row "=", one term +-2 x a slack, the rest on 0-1 variables) is solved
                        # by elimination mod 2, every point of the solution space enumerated when its dimension is at most this; 0: off


BINARY_EC = 0.9        # > 0: on assignment structure of two agents or more, this share of the search's work goes to path relinking
                        # with ejection chains (gap.c's ec_*) beside the walk, on its handle and best, from the
                        # walk's first point (the walk's overrun of its share taken from its next); 0: off
BINARY_TABU = 200       # > 0: with a quadratic objective on packing structure, the descent of the steered penalty is a tabu walk over
                        # flips and swaps of candidates, ended this many steps after its last new best (mip01.c's pg_tabu); 0: the descent


def _binary_params():
    """the kernel's parameters, in mip01.c's order"""
    return np.array([BINARY_TARGET, BINARY_INFEASIBLE, BINARY_REPAIRED, BINARY_CROSS, BINARY_RATE, BINARY_KICK, BINARY_STALL, BINARY_KICKS,
                     BINARY_DEPEND, BINARY_TABU, BINARY_CARRY], dtype=np.float64)


@_clocked(meaning="kernel work on a row, column term or knapsack cell", feasible=lambda r, b, a: r[0] is not None)
def binary_program(c, rows, *, num_steps: int | None = None, seed: int = 42, target: int | None = None,
                   books: dict | None = None, bounds=None, cpu_limit: float = 0.0, continuous=None, Q=None) -> tuple[int | float | None, np.ndarray | None, int | None]:
    """
    Minimise c x with one cost per variable. Variables are binary by default. Use bounds for integer
    ranges and continuous flags for real variables. Q adds a quadratic term for binary variables.
    Returns (cost, x, bound). If no feasible point was found, cost and x are None. A missing lower
    bound is None. A feasible point with cost equal to the returned lower bound is optimal.

    Each row is (zero-based columns, coefficients, sense, rhs) with sense "<=", ">=" or "=".
    The input threshold drops row coefficients below 1e-9 in magnitude. Linear 0-1 programs keep
    all terms of a row if dropping a term could relax it. A row left with fewer than two terms at the threshold
    is refused (ValueError). The caller must fix its variable. A variable named twice in one row is refused.
    The search starts from all zeros.
    bounds, (lower, upper) one integer each per variable (+-inf allowed), makes the program an integer one: a variable
    outside 0-1 also moves one unit either way, to its bounds, and by the jump (the value leaving
    the least row weight violated), and starts at 0 or its nearer bound; the assignment and packing moves need every
    variable 0-1. With BINARY_AGGREGATE, when an "=" row of integers holds a variable outside 0-1 of nonzero cost, the
    program's defined integers (a variable outside 0-1 fixed by an "=" row of integers whose other coefficients and side
    its coefficient divides) are first substituted out of the cost and the other rows, their costs moved onto the
    variables defining them (multi-aggregation), and every search below runs on that
    program; the point is carried back exactly. Integer bounds, costs, coefficients and sides must be exactly
    representable as doubles. A substitution that would violate this condition is skipped.
    Once a feasible point is known (BINARY_STALL, BINARY_KICKS) the walk restarts from the best after twice
    the steps the last restart took to its best, its row weights kept, and three variables of the objective
    are first made one unit cheaper (ejected), the rows they break left to the walk. With BINARY_DEPEND a continuous variable
    in few rows (as one defined by an equality) follows every move that touches it to its best response, so a move is scored
    with the objective it reaches through such variables.
    continuous, one flag per variable, marks variables real in their bounds: their moves are exact (a row made tight,
    a bound, the jump's threshold, no rounding), and their values in the point are returned as they are.
    The search is a local search with the pair lift; on assignment structure (every variable in one "=" row with
    coefficient and rhs 1, its job, and in exactly one other row, a "<=" row of nonnegative integer coefficients and
    rhs, its agent, either row optionally negated; at most one variable per pair; integer costs) also the exchange of two jobs'
    agents and the kick from the best. Complete job-agent tables also have pool dives with their Lagrangian bound (see the README); with BINARY_EC, of two
    agents or more, path relinking with ejection chains (gap.c's ec_*)
    takes that share of the search's work on the same best (the walk first in each slice, a step that outruns its share
    paid from its next shares; from the walk's first point on, else its dives or half the run; its own generator;
    the walk's dives at a tenth of its own work),
    until one of its probes takes more than a tenth of the run (EC_PROBE), or its reference set is not full by a fifth
    (EC_FILL). Once a probe has found a feasible point, the chains price jobs at their second-lowest costs until
    the reference set fills, then resume Lagrangian pricing across slices. In the last tenth of the run, even if
    the chains have retired, the walk can spend up to a twentieth of the work searching for cheaper assignments
    of the incumbent's jobs between pairs of agents, pricing the sum of their capacities to bound the search.
    With BINARY_TARGET
    half the kicks are instead a descent over shifts and exchanges under a penalty on excess load that the run adapts towards
    a target share of feasible results, from the best or a member of a pool of infeasible results, and the start is
    the cheapest agents descended under that penalty; on packing structure (every row "<=" with nonnegative
    coefficients, every cost at most 0) the same descent over flips and swaps follows the lifts once feasible. A "<="
    or ">=" row of negative coefficients counts as its negation in that test.
    Off assignment structure, the loop opens lanes, each a fresh search of its own seed from the zero
    start, when the newest has gone as long without a fall of its own as it took to reach its last; the best of all is returned.
    Off assignment structure, the objective's term in the score is the cost change in units of the mean
    |cost|. A program whose every row is "=" 1 over unit coefficients,
    costs non-negative with at most 6 decimals (scaled by a power of ten to integers), is solved by setpartition() (books "path"
    "partition", "work" its counted work; no bound).
    A program whose every row is ">=" 1 over unit coefficients (">=" 0 or less: always met; a row of -1s
    under "<=" read negated), integer costs, is set covering: variables of cost at most 0 at 1 and their rows met, the rest
    solved by setcover() (books "path" "cover"; no bound). Two-column rows where either term suffices
    go directly to vertex cover when the weights fit.
    An independent set (every variable 0-1, every row x_u + x_v <= 1 or its negation, nonpositive integer costs or one profit)
    is the complement of a minimum cover of the conflict graph (books "path" "independent", "work" cover()'s
    counted work). Within BINARY_TREE, the original program verifies a bound when graph reductions settle it.
    With BINARY_PARITY a program of parity rows (every row "=" over integers, one term +-2 times a slack: a variable outside 0-1
    of cost 0 in no other row; the rest on 0-1 variables) is solved exactly: its rows mod 2 by Gauss-Jordan elimination, every
    point of a solution space of dimension at most BINARY_PARITY tried, the cheapest whose slacks are in their bounds kept
    (books "path" "parity"); a larger space goes to the search.
    With BINARY_TREE a 0-1 program of at most that many variables is first searched depth first with bound propagation
    (a row's activity range fixes the free variables it allows one value; the objective a row below the best) for
    BINARY_TREE_SHARE of the run; an exhausted search returns its optimum (books "path" "tree", the bound the cost; on
    fractional costs the bound the cost less BINARY_TREE_DELTA, the search's improvement threshold) or no point, else
    the search follows and the better point is returned (books "tree": (exhausted, counted work)).
    With BINARY_LPTREE a program off assignment structure (no Q; a 0-1 program off packing structure only past BINARY_TREE
    variables and with fewer rows than variables, once its root LP solves within BINARY_LPTREE_ROOT of the run: books
    "lproot" includes the continued tree when the rows need no cuts), while the setup has not spent cpu_limit,
    first runs the LP tree (mipt.c: the program presolved (activity
    bounds, with a row's terms on the members of an exactly-one
    or at-most-one row of binaries as one group, redundant sides and rows, singleton rows, coefficient tightening, fixed
    and dual-fixed columns, parallel rows; on a 0-1 program first, with BINARY_MERGE, each
    implication row x_c <= x_p merged with the at-most-one rows holding other children of p into sum_S x_c <= x_p),
    one round of root cuts after the probe on programs with merged rows, a bounded dual simplex on a sparse LU
    of the basis (with BINARY_FLIPS, on 0-1 programs off packing structure, its ratio test passing the breakpoints whose
    variables' bound flips leave the leaving row infeasible: the bound-flipping ratio test), each node warm from the last basis (a node off the heap, in a tree given a point, from its parent's),
    bound propagation over the rows (the same groups) and the cutoff, on packing structure reduced-cost fixing (the root
    LP's for the whole tree at each new point, a node's for its plunge),
    pseudocost branching (in a tree given no point, reliability branching from its first point on: strong branching by
    a few dual simplex pivots until the pseudocosts hold enough samples), plunges, the other child on
    a best-bound heap) past
    BINARY_LPTREE of the run while its last point came in the first half of its time (given no point, half that), at
    most BINARY_LPTREE_CAP (its root's LP at most BINARY_LPTREE, on packing structure at most the cap and the tree then
    at least as long again; unsolved by then, the walk takes the run); exhausted,
    it ends the run (books "path" "lptree", the bound the optimum for integer costs unless a cutoff can lose a unit),
    else BINARY_RENS of what it leaves goes to RENS, below its point (given none, under the tree's patience; the integers integral at the root
    LP's point fixed with propagation, the presolved program searched under them, then under half of them each time it
    is searched through;
    books "rens": nodes, its point's cost or None), then the walk follows and the better point is kept
    (books "lptree": exhausted, nodes, pivots, the root LP's value, the CPU at its last point). After a tree that branched
    past its root, the walk ends at 1 - BINARY_RINS of the run once it holds a point, or, given the tree's point, past
    BINARY_PROBE of the run from its start while it holds none below it (books "probed"; the rest of the run then goes
    to the rounds); the rest goes to
    rounds of the tree below the best with each integer the best shares with the root LP fixed with probability f (on
    packing structure the share f of them farthest from the root LP's threshold by |reduced cost| times a factor drawn
    in 0.5-1.5: the core) (1 at first; after a round that searches its neighbourhood through, halfway to the f of the last round since the last
    point that ran out when that is lower, else times BINARY_RINS_FREE; after one that runs out, halfway to the f of the
    last searched through when higher, else divided by it), each at most 1/BINARY_RINS_ROUNDS of that share, its root
    first cut by BINARY_RINS_CUTS rounds of Gomory mixed-integer cuts from the tableau, c-MIR and flow cover cuts on
    the rows and their aggregates, lifted knapsack covers and implied-bound cuts from probing (kept when they close a
    tenth of the gap to the best) (books "rins": per round the integers fixed, nodes, exhausted, the better point's cost or None).
    With merged rows, RINS leaves implication children to propagation and search.
    On 0-1 programs off assignment structure, a row's term is also times the violation the move ends,
    makes or moves, in units of the row's mean |coefficient|.
    With BINARY_CARRY, there a flip is also scored with the values its new value forces through single rows of both signs
    (a variable with its switch), moved together; on a feasible point an objective variable may move with them too.
    There, where the lifts find nothing on a feasible point, an objective variable may move to its cheaper
    value that breaks one row together with a variable of that row moved to repair it, when every row of the two holds.
    A 0-1 program off packing and assignment structure, of integer coefficients, right-hand sides and costs, that the LP
    tree does not run on (at most BINARY_TREE variables, no fewer rows than variables, or a root LP its probe leaves
    unsolved) is searched instead by a pseudo-Boolean local search (pbw.c: the rows as pseudo-Boolean
    clauses, every variable's score kept as moves apply, clause weights; one search, no lanes; books "path" "clauses",
    "steps", "work" in literals touched).
    num_steps is the budget in counted work (row and column terms touched, knapsack cells); a run is a function of the
    seed and the budget; cpu_limit > 0 also ends it after that many seconds of process CPU, counted from the call and read inside the kernel's slices. The dives run between a tenth and a half of the run (num_steps, or cpu_limit's CPU when it ends the run first): the first at the first descent's end
    past a tenth, none past half, each one's subgradients fitted to the room left to half. seed: 0 to 2^32 - 1.
    target: None stops at the bound rounded up (assignment structure only); an integer lower bound the caller
    guarantees stops there (or at the bound, if higher). A target that is not a lower bound stops the run early.
    Q, an n x n array or scipy.sparse matrix, makes the objective quadratic: c x + x Q x (0-1 variables only; Q's diagonal is
    read as costs, Q + Q' off it as the couplings). Integer Q entries must be exactly representable as doubles.
    Supply canonical sparse format when their absolute sum exceeds 2^53.
    Every move then reads its change of objective from a field kept per
    variable, its cost plus its couplings to the variables at 1, moved along a variable's couplings when it moves (a
    coupling touched is counted work); the assignment moves are off. Unconstrained objectives use spins
    and a prescribed cardinality uses exchanges. Disjoint one-hot rows use categorical moves.
    These routes require exact fields, room for the representation and a budget for one scan.
    On packing structure the greedy by gain per unit of
    weight is built first (from zero, the variable that fits and lowers the objective most per unit of its weight, its
    coefficients over the rows' right-hand sides summed, until none does), its point the
    answer while the walk's best is above it, and with BINARY_TABU the steered descent is a tabu walk over flips and
    candidate swaps, its penalty steered by the walk's last states, its best kept. On packing structure of one row
    holding every variable and some coupling (the quadratic knapsack), the search is instead an iterated
    hyperplane exploration: a greedy randomized construction and a descent, then
    per iteration tabu searches over swaps in the hyperplane of one more item with the densest selected items fixed,
    and a perturbation of the least dense; each lane its own such search.
    The point x has one value per variable, in input order, checked against every row. Integer-only rows are
    checked exactly on the original input, including terms dropped for search; bounds and proofs also require
    exact verification.
    If a proof cannot be checked within the verification budget, the point and cost are still returned.
    books, a dict when given, gets "work" (counted work spent, may pass num_steps), "steps", "over" (ended at target
    or bound), "path" ("assignment" or "general"), "dives" ((clock at start, count, point or -1) each), "bound_raw",
    "lanes" (searches opened), and "late_setup" True when setup leaves no time for the search. The best point
    already available is returned. "steps", "over" and "dives" are the best lane's.
    """
    if iter(rows) is rows:
        rows = list(rows)
    dual = {}
    result = _solve_program(c, rows, num_steps, seed, target, books, bounds, cpu_limit, continuous, Q, dual)
    return _certify_program(c, rows, result, books, bounds, continuous, Q, dual)


def _certify_program(c, rows, result, books, bounds, continuous, Q, dual):
    """The outermost call owns the original model. Its claims include the
    proof flags and bounds copied into books by specialized searches."""
    cost, x, bound = result
    b = books if books is not None else {}
    p = dual.get("original", dual.get("model"))
    rejected = x is not None and p is not None and not p.recheck(x, rows, bounds)
    lp = b.get("lp")
    if lp and x is not None and lp[0] > cost:
        b["lp"] = lp = (None, *lp[1:])
    claims = [v for v in (bound, b.get("bound_raw"), lp[0] if lp else None) if v is not None and v != -np.inf]
    # Fractional DFS exhaustion promises only the reported improvement threshold.
    tree = b.get("tree", (False,))[0] and (bound is None or isinstance(cost, int))
    if tree or b.get("proven") or any(b.get(k, {}).get("exhausted") for k in ("lptree", "lproot")):
        claims.append(cost if x is not None else np.inf)
    if "original" in dual:
        c, Q = dual["model"].cost, None
    if not rejected and (not claims or Q is None and (x is not None or bound is None)
                         and _certify(c, rows, cost, x, claims, bounds, continuous, dual)):
        if books is not None and claims:
            proof = np.inf in claims if x is None else _exact_number(cost) in map(_exact_number, claims)
            _report(proven=proof)
        return result
    if "bound_raw" in b:
        b["bound_raw"] = -np.inf
    if "tree" in b:
        b["tree"] = False, b["tree"][1]
    for key in ("lproot", "lptree"):
        if key in b:
            b[key]["exhausted"] = False
    if "proven" in b:
        b["proven"] = False
    if lp:
        b["lp"] = (None, *lp[1:])
    return (None, None, None) if rejected else (cost, x, None)


class _LpTree(NamedTuple):
    """_Binary.lptree()'s result. cost, x: its point (None: no point, or none below its start); books: "exhausted",
    "nodes", "pivots", "root" (the root LP's value, its cuts in), "last" (the counted work at its last point), "cuts"
    (the cuts kept); work: its counted work; xlp, dlp: the root LP's point and reduced costs (inf: fixed by the
    presolve; None: the root unsolved); trace: the tree's branches, which a certificate's replay of the tree follows
    (None: not recorded)."""
    cost: object
    x: object
    books: dict
    work: float
    xlp: object
    dlp: object
    trace: object = None


class _Run(NamedTuple):
    """What the stages of one _solve_program run read: the program, the seed and target, cpu_limit and its clock (t0
    the call's start, end its absolute deadline or 0, expired()), the books the stages collect (out), whether the
    caller keeps books (keep) and the certificate's data (dual)."""
    problem: object
    seed: int
    target: object
    cpu_limit: float
    t0: float
    end: float
    expired: object
    out: dict
    keep: bool
    dual: dict


def _solve_program(c, rows, num_steps, seed, target, books, bounds, cpu_limit, continuous, Q, dual):
    """binary_program's search, its stages' books collected in one dict and copied into books (when given) as it ends"""
    out = {}
    try:
        return _solve_stages(c, rows, num_steps, seed, target, out, books is not None, bounds, cpu_limit, continuous, Q, dual)
    finally:
        if books is not None:
            books.update(out)


def _solve_stages(c, rows, num_steps, seed, target, out, keep, bounds, cpu_limit, continuous, Q, dual):
    """the structure routes in turn, the first that applies ending the run; then the depth-first tree, the LP tree and
    the search (_solve_search)"""
    _check_budget(num_steps, seed, cpu_limit)
    t0, end = _entry_t0(), _cpu_end()
    expired = _end(cpu_limit, t0)
    problem = _Binary(c, rows, bounds, continuous, Q)
    if problem.low:
        raise ValueError("integer terms in this program must be exactly representable as doubles")
    dual["model"] = problem
    if expired():
        return _late_setup(problem, out)
    problem, result = _fold_couplings(problem, c, rows, bounds, continuous, Q, dual, out)
    if result is not None:
        return result
    if problem.Q is not None and np.all(problem.sense == 2) and (
            not problem.m or sum(np.count_nonzero(a) for _, a, _, _ in rows) == problem.n):
        result = problem.anneal(num_steps, seed, cpu_limit, out if keep else None)
        if result is not None:
            return result
    run = _Run(problem, seed, target, cpu_limit, t0, end, expired, out, keep, dual)
    agg = _aggregate(problem.cost, rows, problem.lo, problem.up, problem.cont) if BINARY_AGGREGATE >= 0 and bounds is not None and Q is None else None
    if agg is not None:
        return _solve_aggregated(run, agg, num_steps)
    result = _solve_parity(run)
    if result is not None:
        return result
    if expired():
        return _late_setup(problem, out)
    result = _solve_partitioned(run, num_steps)
    if result is None:
        result = _solve_covering(run, num_steps)
    if result is not None:
        return result
    if expired():
        return _late_setup(problem, out)
    tree, result, num_steps = _solve_tree(run, num_steps)
    if result is not None:
        return result
    return _solve_search(run, num_steps, tree)


def _late_setup(problem, out):
    """no point: the setup has spent cpu_limit"""
    out.update(path="assignment" if problem.scope else "general", late_setup=True, work=0, steps=0, lanes=0)
    return None, None, None


def _fold_couplings(problem, c, rows, bounds, continuous, Q, dual, out):
    """A Q whose couplings all cancel (antisymmetric terms) and whose diagonal folds into the costs exactly makes the
    program linear (dual "original" the program with Q, "model" the linear one). Returns (the program to solve, the
    result when the unconstrained minimum is feasible, else None)."""
    if not (Q is not None and not len(problem.quad[3]) and problem.Q.has_canonical_format and (
            getattr(Q, "has_canonical_format", True) or Q.dtype.kind in "iu")):
        return problem, None
    # Fold the diagonal only if the sum loses no low bits.
    a, d, lin = problem.cost, problem.Q.diagonal(), problem.lin
    exact = np.where(abs(a) >= abs(d), lin - a == d, lin - d == a)
    if not (np.array_equal(a, c) and np.all(exact)):
        return problem, None
    dual["original"] = problem
    problem = dual["model"] = _Binary(lin, rows, bounds, continuous)
    # The unconstrained minimum can settle even a packing before the first search step.
    x = (lin < 0).astype(np.int64)
    if not problem.check(x, candidate=True):
        return problem, None
    out.update(path="linear", work=0)
    cost = problem.integer_cost(x) if problem.integer_objective else float(lin @ x)
    return problem, (cost, x, cost)


def _solve_aggregated(run, agg, num_steps):
    """the search on the program without its defined integers (agg: _aggregate()'s), its point carried back"""
    problem, target = run.problem, run.target
    c2, rows2, bounds2, cont2, off, post = agg
    if run.expired():
        return _late_setup(problem, run.out)
    if len(c2):
        if target is not None:
            target = int(target) - off if isinstance(off, int) else int(np.ceil(target - off - 1e-9))
        _, x, bound = _solve_program(c2, rows2, num_steps, run.seed, target, run.out if run.keep else None, bounds2, run.cpu_limit,
                                     cont2, None, {})
        if x is None:
            return None, None, None
    else:   # all variables defined, the residual problem has exactly one point
        x = np.empty(0)
        run.out.update(path="aggregate", work=0)
    x = post(x)
    if not problem.check(x, candidate=True):
        return None, None, None
    prices = problem.cost
    if problem.integer_objective:
        cost = problem.integer_cost(x)
    elif np.max(np.abs(prices * x)) >= 2**53 / len(x):
        from fractions import Fraction
        cost = float(sum(Fraction(a) * Fraction(v) for a, v in zip(prices.tolist(), x.tolist())))
    else:
        cost = float(prices @ x)
    if not len(c2):
        return cost, x, cost
    return cost, x, None if bound is None else bound + off


def _solve_parity(run):
    """with BINARY_PARITY, a program of parity rows solved by elimination mod 2 (_parity_solve); None off that structure"""
    problem = run.problem
    par = _parity_solve(problem, run.expired) if BINARY_PARITY else None
    if par is None:
        return None
    run.out.update(path="parity")
    if par is False:
        return None, None, None
    if np.all(problem.cost == np.floor(problem.cost)):
        return problem.integer_cost(par), par, None
    # Include prices of columns absent from the rows before rounding the sum.
    from fractions import Fraction
    return float(sum(map(Fraction, problem.cost[par != 0]))), par, None


def _solve_partitioned(run, num_steps):
    """set partitioning (_Binary.partition()) by setpartition(); None off that structure"""
    problem, dual = run.problem, run.dual
    scale = problem.partition()
    if not scale:
        return None
    b = {}
    parts = [problem.rc[problem.rb[r]:problem.rb[r + 1]] for r in range(problem.m)]
    if run.expired():
        return _late_setup(problem, run.out)
    scaled = np.rint(problem.cost * scale).astype(np.int64)
    # Division by the decimal scale is exact only if its odd part cancels.
    dual["scaled"] = scale != 1 and np.any(scaled % (scale // (scale & -scale)))
    dual["scale"] = scale
    _, x = _solve_partition(parts, scaled, problem.n, int(num_steps), run.seed, run.cpu_limit, b if run.keep else None, dual)
    run.out.update(b, path="partition", work=b.get("spent", 0))   # no spent when a row has no column
    if x is None:
        return None, None, None
    problem.check(x)
    return (problem.integer_cost(x) if scale == 1 else float(problem.cost @ x)), x.astype(np.int64), None


def _solve_covering(run, num_steps):
    """set covering (_Binary.cover()) by cover() on rows of two terms, else setcover(); an independent set
    (_Binary.independent()) as the complement of cover()'s least vertex cover of its conflict graph; None off both"""
    problem, seed, cpu_limit, out = run.problem, run.seed, run.cpu_limit, run.out
    graph = {}

    def pairs(edges, n, weights):
        steps = max(1, int(num_steps * BINARY_INDEP_STEPS / BINARY_UNIT))
        _, y = cover(edges, num_steps=steps, seed=seed, vertices=n, cpu_limit=cpu_limit, books=graph, weights=weights)
        out.update(work=int(graph.get("spent", 0)))
        return y

    def lifted(x):
        problem.check(x)
        cost = problem.integer_cost(x) if problem.integer_objective else float(problem.cost @ x)
        proven = problem.n <= BINARY_TREE and graph.get("record", {}).get("status") == "proven_optimal"
        return cost, x, cost if proven else None

    covers = problem.cover()
    if covers is not None:
        x, rows = covers
        out.update(path="cover")
        if any(len(r) == 0 for r in rows):   # a row whose every variable is fixed at 0
            return None, None, None
        if rows:
            free = np.flatnonzero((x == 0) & (problem.lo < problem.up))   # every unfixed variable of positive cost
            at = np.full(problem.n, -1); at[free] = np.arange(len(free))
            parts = [at[r] for r in rows]
            if run.expired():
                return _late_setup(problem, out)
            w = problem.cost[free].astype(np.int64)
            if all(len(r) == 2 for r in parts) and _cover_weight(w) < (2**63 - 1) // 4:
                x[free] = pairs(np.asarray(parts), len(free), None if np.all(w == w[0]) else w)
            else:
                c, y = setcover(parts, costs=w, num_steps=int(num_steps), seed=seed, columns=len(free), cpu_limit=cpu_limit)
                if c < 0:
                    return None, None, None
                x[free] = y
        return lifted(x)
    ind = problem.independent()
    if ind is None:
        return None
    weights, on, e = ind
    x = np.zeros(problem.n, dtype=np.int64)
    x[on] = 1
    out.update(path="independent", work=0)
    if len(e):
        if run.expired():
            return _late_setup(problem, out)
        x[on] = 1 - pairs(e, len(on), weights)
    return lifted(x)


def _solve_tree(run, num_steps):
    """with BINARY_TREE, a 0-1 program of at most that many variables searched depth first (_Binary.tree()) on
    BINARY_TREE_SHARE of the run. Returns (its point (cost, x) or None, the result when it ends the run (searched
    through, or at the target) else None, the budget left)."""
    problem, target, out = run.problem, run.target, run.out
    if not (BINARY_TREE and problem.binary and problem.Q is None and problem.n <= BINARY_TREE):
        return None, None, num_steps
    done, tree, work = problem.tree(int(BINARY_TREE_SHARE * num_steps),
                                    run.t0 + BINARY_TREE_SHARE * run.cpu_limit if run.cpu_limit > 0 else 0.0)
    if done:
        run.dual["tree"] = problem.tree_bound
    out.update(tree=(done, work))
    if not (done or (tree is not None and target is not None and tree[0] <= int(target))):
        return tree, None, max(1, num_steps - work)
    out.update(path="tree", work=work)
    # exhausted: the optimum on integer costs; on fractional ones only that no point lies below the best less the threshold
    if tree is None:
        return None, (None, None, None), num_steps
    return tree, (*tree, None if not done else tree[0] if isinstance(tree[0], int) else tree[0] - BINARY_TREE_DELTA), num_steps


def _solve_search(run, num_steps, tree):
    """the LP tree (with BINARY_LPTREE, its root probed first off packing structure), RENS, the walk or the
    pseudo-Boolean search, and the RINS rounds; the best point of these and the depth-first tree's (tree)"""
    problem, out, expired = run.problem, run.out, run.expired
    share = BINARY_LPTREE if BINARY_LPTREE > 0 and (not problem.binary or problem.packing or problem.n > max(BINARY_TREE, problem.m)) \
        and not problem.scope and problem.Q is None and problem.m > 0 and not expired() else 0.0
    pr = None
    if share and problem.binary and not problem.packing:   # off packing: the pipeline only when its root LP solves within BINARY_LPTREE_ROOT
        pr = _lp_probe(run, num_steps, share)
        if pr is None:   # no unit of work for it: no pipeline
            share = 0.0
        else:
            out.update(lproot=pr.books)
            if pr.books["exhausted"]:
                return _lp_exhausted(run, pr)
            num_steps = max(1, int(num_steps - pr.work / BINARY_LPTREE_UNIT))
            share = share if pr.xlp is not None else 0.0
    lp = None
    if share and not expired():
        if pr is not None and problem.rins_children is None:
            lp = pr   # already charged for the whole tree
        else:
            lp = _lp_main(run, num_steps, share)
            num_steps = max(1, int(num_steps - lp.work / BINARY_LPTREE_UNIT))
        out.update(lptree=lp.books)
        if lp.books["exhausted"]:
            return _lp_exhausted(run, lp)
        if lp.xlp is not None and int(BINARY_RENS * num_steps * BINARY_LPTREE_UNIT) >= 1 and not expired():
            ren = _rens(run, num_steps, share, lp)
            out.update(rens=(ren.books["nodes"], ren.cost))
            num_steps = max(1, int(num_steps - ren.work / BINARY_LPTREE_UNIT))
            if ren.cost is not None:
                lp = lp._replace(cost=ren.cost, x=ren.x)
    rins = BINARY_RINS if lp is not None and lp.xlp is not None and lp.books["nodes"] > 1 else 0.0   # the rounds follow a tree that branched
    probe = None   # the walk's probation against the tree's point: (its value, counted work, CPU second)
    if rins and lp.cost is not None and BINARY_PROBE > 0:
        probe = (lp.cost, BINARY_PROBE * num_steps if run.cpu_limit == 0 else 0,
                 time.process_time() - run.t0 + BINARY_PROBE * run.cpu_limit if run.cpu_limit > 0 else 0)
    pb = problem.clauses() if problem.binary and not problem.packing and not problem.scope and problem.m and not expired() else None
    if expired():
        points = [p[:2] for p in (tree, pr, lp) if p is not None and p[0] is not None]
        out.update(path="lptree" if pr is not None or lp is not None else "tree", lanes=0, steps=0)
        return (*min(points, key=lambda p: p[0]), None) if points else (None, None, None)
    cost, x, bound, info = _walk(run, num_steps, rins, probe, pb)
    out.update(info, path="assignment" if problem.scope else "clauses" if pb is not None else "general")
    if lp is not None and lp.cost is not None and (cost is None or lp.cost < cost):
        cost, x = lp.cost, lp.x
    if rins and cost is not None:
        cost, x = _rins(run, num_steps, rins, info, lp, cost, x)
    for point in (tree, pr):
        if point is not None and point[0] is not None and (cost is None or point[0] < cost):
            cost, x = point[:2]
    return cost, x, bound


def _lp_probe(run, num_steps, share):
    """the LP tree's root probe (a 0-1 program off packing structure) on BINARY_LPTREE_ROOT of the run, its tree
    continued to `share` of the run (at most BINARY_LPTREE_CAP) when no rows were merged; None when its share holds no
    unit of the tree's work"""
    problem, end = run.problem, run.end
    unit = int(BINARY_LPTREE_ROOT * num_steps * BINARY_LPTREE_UNIT)
    if unit < 1:
        return None
    now = time.process_time() if end else 0.0
    span = BINARY_LPTREE_ROOT * (end - now)
    # With no new cuts the probe can branch from its own basis under the full tree limits.
    problem.merged   # the LP tree's rows, made here: they set rins_children
    extend = None if problem.rins_children is not None else (
        BINARY_LPTREE_CAP * num_steps * BINARY_LPTREE_UNIT, share * num_steps * BINARY_LPTREE_UNIT,
        now + BINARY_LPTREE_CAP * (end - now), share * (end - now))
    return problem.lptree(unit, unit, now + span, span, run.seed, extend=extend)


def _lp_main(run, num_steps, share):
    """the LP tree past `share` of the run, at most BINARY_LPTREE_CAP of it; with one round of root cuts on merged rows"""
    problem, end = run.problem, run.end
    now = time.process_time() if end else 0.0
    left = end - now
    # After the probe merges cliques, tighten the root used by branching and RINS.
    cuts = int(problem.rins_children is not None)
    return problem.lptree(BINARY_LPTREE_CAP * num_steps * BINARY_LPTREE_UNIT, share * num_steps * BINARY_LPTREE_UNIT,
                          now + BINARY_LPTREE_CAP * left, share * left, run.seed, cuts=cuts)


def _lp_exhausted(run, lp):
    """the result of an LP tree searched through, which ends the run: its point and, on integer costs, the optimum as
    the bound; its trace kept for the certificate's replay (dual "trace")"""
    run.out.update(path="lptree", work=int(lp.work))
    run.dual["trace"] = lp.trace
    return lp.cost, lp.x, lp.cost if isinstance(lp.cost, int) else None


def _rens(run, num_steps, share, lp):
    """RENS on BINARY_RENS of what the LP tree lp leaves, below its point (given none, under `share` of the run as
    patience)"""
    end = run.end
    now = time.process_time() if end else 0.0
    left = end - now
    found = lp.cost is not None
    return run.problem.lptree(BINARY_RENS * num_steps * BINARY_LPTREE_UNIT, 0 if found else share * num_steps * BINARY_LPTREE_UNIT,
                              now + BINARY_RENS * left, 0.0 if found else share * left, run.seed,
                              start=(lp.cost, lp.x) if found else None, cuts=BINARY_RINS_CUTS, rens=True)


def _walk(run, num_steps, rins, probe, pb):
    """the search: pbw.c's over the clauses pb (_Binary.clauses()) when given, else the walk (_Binary.run()), on 1 - rins
    of the run; probe: its probation against the LP tree's point. Returns (cost, x, bound, books)."""
    problem, t0, cpu_limit, end = run.problem, run.t0, run.cpu_limit, run.end
    if pb is not None:   # the pseudo-Boolean search over the clauses (in the pipeline, the walk's share)
        cost, x, info = problem.pbw(pb, int((1 - rins) * num_steps) if rins and cpu_limit == 0 else num_steps, run.seed,
                                    end, run.target, t0 + (1 - rins) * cpu_limit if rins and end else 0.0,
                                    None if probe is None else (probe[0], probe[1], t0 + probe[2] if probe[2] else 0.0))
        return cost, x, None, info
    return problem.run(int((1 - rins) * num_steps) if cpu_limit == 0 else int(num_steps), run.seed, run.target, cpu_limit, t0,
                       (1 - rins) * cpu_limit, probe, run.dual)


def _rins(run, num_steps, rins, info, lp, cost, x):
    """rounds of the LP tree below the best (cost, x) with a share of the integers it shares with the root LP of lp
    fixed, on rins of the run (what the walk leaves, books info, when it ended on its probation); books "rins". Returns
    the best (cost, x)."""
    problem, cpu_limit, t0, end, seed = run.problem, run.cpu_limit, run.t0, run.end, run.seed
    if info.get("probed"):   # the walk ended on its probation: the rounds take what it leaves
        rins = max(rins, 1 - info["work"] / num_steps if cpu_limit == 0 else (cpu_limit - (time.process_time() - t0)) / cpu_limit)
    work, rounds, frac, rng = rins * num_steps * BINARY_LPTREE_UNIT, [], 1.0, np.random.default_rng(seed)
    wide, narrow = 0.0, 2.0   # since the last point: the share fixed in the last round that ran out, in the last searched through
    while int(min(work, rins * num_steps * BINARY_LPTREE_UNIT / BINARY_RINS_ROUNDS)) >= 1 and not run.expired():
        fix = (problem.cont == 0) & (np.abs(x - lp.xlp) < 1e-6)
        if problem.packing:   # the core: the shared integers farthest from the root LP's threshold (|reduced cost|, jittered) fixed
            far = np.where(fix, np.abs(lp.dlp) * (0.5 + rng.random(problem.n)), -1.0)
            fix = np.zeros(problem.n, dtype=bool); fix[np.argsort(-far, kind="stable")[:int(frac * (far >= 0).sum())]] = True
        else:
            fix &= rng.random(problem.n) < frac
            if problem.rins_children is not None:
                # A zero parent forces all its children off. Otherwise keep their alternatives open.
                fix[problem.rins_children] = False
        stop = min(end, time.process_time() + rins * cpu_limit / BINARY_RINS_ROUNDS) if end else 0.0
        sub = problem.lptree(min(work, rins * num_steps * BINARY_LPTREE_UNIT / BINARY_RINS_ROUNDS), 0,
                             stop, 0.0, seed + len(rounds), start=(cost, x), bounds=(np.where(fix, x, problem.lo), np.where(fix, x, problem.up)),
                             cuts=BINARY_RINS_CUTS)
        work -= sub.work
        rounds.append((int(fix.sum()), sub.books["nodes"], sub.books["exhausted"], sub.cost))
        if sub.cost is not None:
            cost, x = sub.cost, sub.x
            wide, narrow = 0.0, 2.0
        if sub.books["exhausted"]:   # searched through: a wider neighbourhood, halfway to the last that ran out when below
            narrow, frac = frac, (frac + wide) / 2 if 0 < wide < frac else frac * BINARY_RINS_FREE
        else:
            wide, frac = frac, (frac + narrow) / 2 if frac < narrow <= 1 else min(1.0, frac / BINARY_RINS_FREE)
    run.out.update(rins=rounds)
    return cost, x


def _lossy_integer(v):
    return isinstance(v, (int, np.integer)) and (abs(int(v)) > _float_info.max or int(v) != float(v))


class _AggregateRows(list):
    """Rows of an already normalized program. Small residuals in its rows and costs can multiply large bounds."""


def _aggregate(c, rows, lo, up, cont):
    """multi-aggregation of defined integers, on a program where one of
    nonzero cost may be: on an "=" row of integers, a variable outside 0-1 whose coefficient divides the others' and the
    side is substituted out of the cost and its other rows, its cost landing on the variables that define it (the one
    in fewest rows; only while the terms added exceed those removed by at most BINARY_AGGREGATE); the row goes when the
    rest implies its bounds, else stays as the rest's range. Rows in order, one pass (binary_program repeats it on the
    result). None when no "=" row of integers holds a variable outside 0-1 of nonzero cost, nothing is substituted, or
    the result has no point, else (c, rows, (lo, up), continuous, offset, post): the program over the columns kept (a row
    left with one term a bound), post(x) the point of the program as given (exact: every substituted
    variable is the side less an integer combination of the rest)."""
    n, gen = len(c), (cont == 0) & ((lo != 0) | (up != 1))
    paid = gen & (c != 0)
    if not any(r[2] == "=" and paid[np.asarray(r[0])].any() and not cont[np.asarray(r[0])].any() for r in rows):
        return None

    def number(v):
        if isinstance(v, (int, np.integer)):
            return int(v)
        v = float(v)
        return int(v) if v.is_integer() else v

    def finite(v):
        return -np.inf < v < np.inf

    reduced = isinstance(rows, _AggregateRows)
    R = [{j: number(v) for j, v in zip(np.asarray(cols).tolist(), coef) if reduced or abs(float(v)) >= 1e-9} for cols, coef, _, _ in rows]
    side = [[number(b) if sn != "<=" else -np.inf, number(b) if sn != ">=" else np.inf] for _, _, sn, b in rows]
    lo, up = (np.fromiter(map(number, ends), dtype=object) for ends in (lo, up))
    at = [set() for _ in range(n)]
    for r, d in enumerate(R):
        for j in d:
            at[j].add(r)
    # Opposite contributions can cancel long after they exceed binary64 precision.
    cost = np.fromiter(map(number, c), dtype=object)
    off, subs, dead = 0, [], np.zeros(n, dtype=bool)
    split = False
    for r in range(len(R)):   # leave any new remainder rows for the pass over the reduced problem
        d = R[r]
        if not d or side[r][0] != side[r][1] or any(cont[j] for j in d):   # gone, or emptied by a substitution: the
            continue                                                       # rows' pass below reads its side
        b, amin, amax = side[r][0], min(abs(v) for v in d.values()), max(abs(v) for v in d.values())
        # A divisor of every coefficient and the side has the least magnitude.
        if amax > 1e6 * amin or not np.isfinite(b / amin):
            continue
        if b % amin or any(v % amin for v in d.values()):
            # On nearly divisible integer rows keep the remainder as a second equality when its absolute
            # residual is always < amin. At an integer solution it is a multiple
            # of amin, hence zero. Only the resulting unit row is substituted.
            if max(amax, abs(b)) > 2**53 or any(int(v) != v or abs(v / amin - round(v / amin)) > 1e-9 * (1 + abs(v / amin))
                                              for v in (*d.values(), b)):
                continue
            unit = {k: round(v / amin) for k, v in d.items()}
            rem = {k: int(v) - int(amin) * unit[k] for k, v in d.items() if v % amin}
            rhs = int(b) - int(amin) * round(b / amin)
            if not rem or any(not finite(lo[k]) or not finite(up[k]) for k in rem) \
                    or abs(rhs) + sum(abs(v) * max(abs(int(lo[k])), abs(int(up[k]))) for k, v in rem.items()) >= amin:
                continue
            for k in rem:
                at[k].add(len(R))
            R.append(rem)
            side.append([rhs, rhs])
            split = True
            R[r] = d = unit
            b, amin = round(b / amin), 1
            side[r] = [b, b]
        lw = [v * (lo[k] if v > 0 else up[k]) for k, v in d.items()]   # each term's least and greatest value
        hi = [v * (up[k] if v > 0 else lo[k]) for k, v in d.items()]
        mn, nmn = sum(t for t in lw if finite(t)), sum(1 for t in lw if not finite(t))
        mx, nmx = sum(t for t in hi if finite(t)), sum(1 for t in hi if not finite(t))
        best = None
        for (j, a), tl, th in zip(d.items(), lw, hi):
            if not gen[j] or abs(a) != amin:
                continue
            rmn = -np.inf if nmn - (not finite(tl)) else mn - (tl if finite(tl) else 0)
            rmx = np.inf if nmx - (not finite(th)) else mx - (th if finite(th) else 0)
            if isinstance(a, int):
                left, right = sorted([b - a * lo[j], b - a * up[j]])
                imp = left <= rmn and rmx <= right
            else:
                xl, xu = ((b - rmx) / a, (b - rmn) / a) if a > 0 else ((b - rmn) / a, (b - rmx) / a)
                imp = np.rint(xl) >= lo[j] and np.rint(xu) <= up[j]
            k = len(at[j]) - 1
            if k * (len(d) - 1) - k - (len(d) if imp else 1) <= BINARY_AGGREGATE and (best is None or k < best[2]):
                best = (j, a, k, imp)
        if best is None:
            continue
        j, a, _, imp = best
        bj = b // a if isinstance(a, int) and isinstance(b, int) else round(b / a)
        rest = [(k, round(v / a)) for k, v in d.items() if k != j]
        subs.append((j, bj, rest))
        off += cost[j] * bj
        for k, q in rest:
            cost[k] -= cost[j] * q
        cost[j], dead[j] = 0.0, True
        del d[j]
        at[j].discard(r)
        if imp:
            R[r] = None
            for k in d:
                at[k].discard(r)
        else:   # j's bounds on the rest: lo <= (b - rest) / a <= up
            side[r] = sorted([b - a * lo[j], b - a * up[j]])
        for i in at[j]:   # row i: e x_j replaced by e (bj - sum q x_k)
            e = R[i].pop(j)
            side[i] = [side[i][0] - e * bj, side[i][1] - e * bj]
            for k, q in rest:
                v = R[i].get(k, 0) - e * q
                if v == 0:
                    R[i].pop(k, None); at[k].discard(i)
                else:
                    R[i][k] = v; at[k].add(i)
        at[j] = set()
    if not subs:
        return None
    keep = np.flatnonzero(~dead)
    pos = np.full(n, -1); pos[keep] = np.arange(len(keep))
    lo2, up2, out = lo[keep].copy(), up[keep].copy(), _AggregateRows()
    for r, d in enumerate(R):
        if d is None:
            continue
        L, U = side[r]
        if not d:
            if L > 1e-6 or U < -1e-6:   # no point: the program as given proves it
                return None
            continue
        if len(d) == 1:   # a bound
            (k, v), = d.items()
            low, high = (L, U) if v > 0 else (U, L)
            if cont[k]:
                lb, ub = low / v, high / v
            else:
                lb = -(-low // v) if isinstance(low, int) and isinstance(v, int) else np.ceil(low / v - 1e-9)
                ub = high // v if isinstance(high, int) and isinstance(v, int) else np.floor(high / v + 1e-9)
            lo2[pos[k]], up2[pos[k]] = max(lo2[pos[k]], lb), min(up2[pos[k]], ub)
            continue
        cols = np.array(sorted(d)); coef = [d[k] for k in cols]
        if L == U:
            out.append((pos[cols], coef, "=", L))
            continue
        if finite(L):
            out.append((pos[cols], coef, ">=", L))
        if finite(U):
            out.append((pos[cols], coef, "<=", U))
    if (lo2 > up2).any():
        return None
    if split and not out and np.array_equal(lo2, up2):
        # The remainder fixed the whole reduced problem. Move the constant cost
        # to the offset so the walk stops at the only point.
        off += sum(a * number(v) for a, v in zip(cost[keep], lo2))
        cost[keep] = 0.0
    # Check only the surviving terms. Intermediate integer products can cancel exactly.
    if (any(_lossy_integer(v) for a in (cost[keep], lo2, up2) for v in a)
            or any(_lossy_integer(b) or any(map(_lossy_integer, a)) for _, a, _, b in out)):
        return None

    def post(x):
        full = np.zeros(n, dtype=object if not cont.any() else np.float64); full[keep] = x
        for j, bj, rest in reversed(subs):
            full[j] = bj - sum(q * int(full[k]) for k, q in rest)
        if cont.any() or np.any(full < -2**63) or np.any(full >= 2**63):
            return full
        return full.astype(np.int64)

    return cost[keep], out, (lo2, up2), cont[keep], off, post


def _parity_solve(problem, late):
    """a program of parity rows (_Binary.parity) solved exactly: the rows mod 2 by Gauss-Jordan elimination over bit sets,
    then every point of the solution space (Gray code order, one basis vector a step) priced; the cheapest whose slacks
    are in their bounds. None: not such a program, or the space above 2^BINARY_PARITY points; False: no point. late()
    (the CPU limit passed) is read at each row and every 256 points: then the cheapest point so far, None without one
    (the search takes the program, as after any setup past the limit)."""
    par = problem.parity()
    if par is None:
        return None
    xs, ys, rows = par
    pos = np.full(problem.n, -1); pos[xs] = np.arange(len(xs))
    piv, mask = {}, 0   # pivot column -> its row, a bit set over the 0-1 variables, the right-hand side's parity at bit len(xs)
    for (v, a), b in zip(rows, problem.rhs):
        if late():
            return None
        r = sum(1 << int(pos[u]) for u, q in zip(v, a) if int(q) % 2) | ((int(b) % 2) << len(xs))
        t = r & mask   # reduced rows hold no other pivot column, so each pivot of r is cleared once
        while t:
            r ^= piv[(t & -t).bit_length() - 1]; t &= t - 1
        low = r & ((1 << len(xs)) - 1)
        if not low:
            if r:
                return False   # 0 = 1 mod 2
            continue
        p = (low & -low).bit_length() - 1
        piv = {q: qr ^ r if qr >> p & 1 else qr for q, qr in piv.items()}
        piv[p] = r; mask |= 1 << p
    free = [j for j in range(len(xs)) if j not in piv]
    if len(free) > BINARY_PARITY:
        return None
    x0 = np.zeros(len(xs), dtype=np.int64)
    for p, pr in piv.items():
        x0[p] = pr >> len(xs) & 1
    basis = np.zeros((len(free), len(xs)), dtype=np.int64)
    for k, f in enumerate(free):
        basis[k, f] = 1
        for p, pr in piv.items():
            basis[k, p] = pr >> f & 1
    cx = problem.cost[xs]
    if np.all(cx == np.floor(cx)):
        prices = list(map(int, cx))
    else:
        # Binary64 denominators are powers of two. Scale once so every flip is exact.
        ratios = [v.as_integer_ratio() for v in cx]
        scale = max(d for _, d in ratios)
        prices = [n * (scale // d) for n, d in ratios]
    # The absolute prices bound every partial sum and flip delta.
    cx = np.array(prices, dtype=np.int64 if sum(map(abs, prices)) < 2**63 else object)
    # Even binary activities can exceed int64. Keep the residual and the division
    # by the row's unique slack coefficient in Python integers through verification.
    rv = np.fromiter(map(int, problem.rv), dtype=object)
    rhs = np.fromiter(map(int, problem.rhs), dtype=object)
    yco = rv[pos[problem.rc] < 0]
    lo, up = problem.lo[ys].astype(object), problem.up[ys].astype(object)
    full = np.zeros(problem.n, dtype=np.int64)

    def residual(point):
        return rhs - np.add.reduceat(rv * point[problem.rc], problem.rb[:-1])

    best, bx, x, cost = np.inf, None, x0.copy(), cx @ x0
    for g in range(1 << len(free)):
        if g & 255 == 0 and g and late():
            if bx is None:
                return None
            break
        if g:
            k = (g & -g).bit_length() - 1   # Gray code: basis vector k flips
            m = basis[k] == 1
            cost += cx[m] @ (1 - 2 * x[m]); x[m] ^= 1
        if cost < best:
            full[xs] = x
            y = residual(full) // yco   # even by construction
            if np.all(y >= lo) and np.all(y <= up):
                best, bx = cost, (x.copy(), y)
    if bx is None:
        return False
    out = np.where(problem.cost < 0, 1, 0).astype(np.int64) * (problem.up > 0)   # 0-1 variables in no row: their cheaper value
    if np.any(bx[1] < -2**63) or np.any(bx[1] >= 2**63):
        out = out.astype(object)
    out[xs], out[ys] = bx
    if np.any(residual(out)):
        raise RuntimeError("the best point violates a parity row")
    return out


class _Binary:
    """A 0-1 linear program as the kernel takes it: the rows in the caller's order, each row's terms by variable.
    The scope test determines whether the assignment moves apply."""

    def __init__(self, c, rows, bounds=None, continuous=None, Q=None):
        cost = np.asarray(c, dtype=np.float64, order="C")
        if cost.ndim != 1 or len(cost) == 0 or not np.isfinite(cost).all():
            raise ValueError("c must be one finite number per variable, at least one")
        n = len(cost)
        lo, up = (np.zeros(n), np.ones(n)) if bounds is None else (np.asarray(bounds[0], dtype=np.float64), np.asarray(bounds[1], dtype=np.float64))
        if lo.shape != (n,) or up.shape != (n,) or np.isnan(lo).any() or np.isnan(up).any() or (lo == np.inf).any() or (up == -np.inf).any():
            raise ValueError("bounds must be (lower, upper), one number each per variable")
        if bounds is not None and any(np.any(np.isfinite(v) & (np.abs(v) >= 2**53)) for v in (lo, up)):
            if any(_lossy_integer(v) for ends in bounds for v in ends):
                raise ValueError("integer bounds must be exactly representable as doubles")
        cont = np.zeros(n, dtype=np.uint8) if continuous is None else np.asarray(continuous, dtype=bool).astype(np.uint8)
        if cont.shape != (n,):
            raise ValueError("continuous must be one flag per variable")
        lo, up = np.where(cont, lo, np.ceil(lo - 1e-9)), np.where(cont, up, np.floor(up + 1e-9))
        if (lo > up).any():
            raise ValueError("a variable's lower bound above its upper")
        self.lo, self.up, self.cont = lo, up, cont
        self.binary = bool(np.all(lo == 0) and np.all(up == 1) and not cont.any())
        reduced = isinstance(rows, _AggregateRows)
        source = rows
        rows = [(np.asarray(cols), np.asarray(coef, dtype=np.float64), sn, float(b)) for cols, coef, sn, b in rows]   # every row's checks at once
        m = len(rows)
        shaped = np.array([cols.ndim == 1 and coef.shape == cols.shape and (not len(cols) or cols.dtype.kind in "iu") for cols, coef, _, _ in rows], dtype=bool)
        sensed = np.array([sn in BINARY_SENSES for _, _, sn, _ in rows], dtype=bool)
        lens = np.array([len(cols) if ok else 0 for (cols, _, _, _), ok in zip(rows, shaped)], dtype=np.int64)
        terms = [(cols, coef) for (cols, coef, _, _), ok in zip(rows, shaped) if ok and len(cols)]
        cc = np.concatenate([t[0] for t in terms], dtype=np.int64) if terms else np.zeros(0, dtype=np.int64)
        cv = np.concatenate([t[1] for t in terms]) if terms else np.zeros(0)
        rid = np.repeat(np.arange(m), lens)
        o = np.lexsort((cc, rid))
        same = (rid[o][1:] == rid[o][:-1]) & (cc[o][1:] == cc[o][:-1])
        keep = cv != 0 if reduced else np.abs(cv) >= 1e-9
        nkeep = np.bincount(rid, weights=keep, minlength=m).astype(np.int64)
        fails = [~shaped, np.bincount(rid, weights=(cc < 0) | (cc >= n), minlength=m) > 0, np.bincount(rid[o][1:][same], minlength=m) > 0,
                 ~sensed | (np.bincount(rid, weights=~np.isfinite(cv), minlength=m) > 0) | ~np.isfinite(np.array([r[3] for r in rows], dtype=np.float64)),
                 nkeep < 2]
        bad = np.flatnonzero(np.any(fails, axis=0))
        if len(bad):
            r = int(bad[0])
            raise ValueError([f"row {r}: columns must be variable indices and coefficients one number each", f"row {r}: a variable index outside 0..{n - 1}",
                              f"row {r}: a variable named twice", f"row {r}: sense must be '<=', '>=' or '=', and the coefficients and right-hand side finite",
                              f"row {r} has {nkeep[r]} terms: a row needs at least two"][next(k for k, f in enumerate(fails) if f[r])])
        sense, rhs = [BINARY_SENSES[sn] for _, _, sn, _ in rows], [b for _, _, _, b in rows]
        # A positive term can tighten <=, a negative one >=, either sign an equality.
        # Restore the whole row so terms of opposite signs can still cancel.
        if self.binary and Q is None and np.count_nonzero(cv) > nkeep.sum():
            sn = np.asarray(sense)[rid]
            tight = ~keep & (((cv > 0) & (sn != 1)) | ((cv < 0) & (sn != 0)))
            keep |= (cv != 0) & (np.bincount(rid[tight], minlength=m)[rid] > 0)
            nkeep = np.bincount(rid[keep], minlength=m)
        o = o[keep[o]]   # the kept terms, each row's by variable
        rc, rv, rb = cc[o], cv[o], np.concatenate([[0], np.cumsum(nkeep)])
        if len(rc) + n >= 2**31:
            raise ValueError("more than 2^31 terms")
        self.n, self.m, self.cost = n, m, cost
        self.rins_children = None
        self.lin, self.Q, self.qwhole = cost, None, True
        if Q is not None:   # x Q x on 0-1 variables: the diagonal joins the costs
            from scipy.sparse import csr_matrix, issparse
            sparse = issparse(Q)
            a = Q if sparse or isinstance(Q, np.ndarray) else np.asarray(Q, object)
            if sparse and Q.dtype.kind in "iu":
                a = Q.tocoo(copy=False).data
                if not getattr(Q, "has_canonical_format", False):
                    if sum(abs(int(v)) for v in a) > 2**53:
                        raise ValueError("canonicalize sparse integer Q before combining large duplicate entries")
                    Q = Q.astype(np.float64)   # sum duplicates outside the original integer width
            if a.dtype.kind == "O" or a.dtype.kind in "iu" and max(-int(a.min(initial=0)), int(a.max(initial=0))) > 2**53:
                if any(map(_lossy_integer, a.flat)):
                    raise ValueError("integer terms in Q must be exactly representable as doubles")
            q = csr_matrix(Q, dtype=np.float64)
            self.qwhole = _lib.uhps_mip01_whole(q.nnz, np.ascontiguousarray(q.data))
            if q.shape != (n, n) or self.qwhole < 0:
                raise ValueError("Q must be an n x n matrix of finite numbers")
            if not self.binary:
                raise ValueError("Q needs every variable 0-1 (no bounds, no continuous variables)")
            self.lin, self.Q = cost + q.diagonal(), q
        self.rb, self.rc = np.array(rb, dtype=np.int32), np.array(rc, dtype=np.int32)
        self.rv, self.sense, self.rhs = np.array(rv, dtype=np.float64), np.array(sense, dtype=np.int32), np.array(rhs, dtype=np.float64)
        # Keep integer residuals that the conversion to the kernel's doubles would drop.
        self.low = {}
        if any(np.max(np.abs(v), initial=0) >= 2**53 for v in (cost, self.rv, self.rhs)):
            def retain(r, j, a):
                if _lossy_integer(a):
                    self.low[r, j] = int(a) - int(float(a))

            for j, a in enumerate(c):
                retain(m, j, a)
            for r, (cols, coef, _, b) in enumerate(source):
                retain(r, None, b)
                for j, a in zip(cols, coef):
                    retain(r, j, a)
        self.agents = 0   # the agents on assignment structure
        row = np.repeat(np.arange(self.m), np.diff(self.rb))
        neg = np.bincount(row, weights=self.rv > 0, minlength=self.m) == 0
        ks = np.where(neg & (self.sense != 2), 1 - self.sense, self.sense).astype(np.int32)
        kv, kr = np.where(neg[row], -self.rv, self.rv), np.where(neg, -self.rhs, self.rhs)
        self.scope = self.Q is None and self._assignment(row, kv, ks, kr)
        if not self.scope:   # Keep the general walk's order of the two sides of each equality.
            flip = neg & (ks == 2)
            if flip.any():
                kv[flip[row]] *= -1
                kr[flip] *= -1
        self.kernel = kv, ks, kr, self.lin
        self.packing = bool(self.binary and self.Q is None and self.m and np.all(ks == 0) and np.all(kv > 0) and np.all(self.lin <= 0))

    @functools.cached_property
    def integer_objective(self):
        return bool(self.qwhole and np.all(self.cost == np.floor(self.cost)) and not np.any(self.cost[self.cont == 1]))

    def integer_cost(self, x):
        """Price the selected terms in integer arithmetic."""
        if self.binary:
            value = sum(map(int, self.cost[x != 0]))
        else:
            value = sum(int(a) * int(v) for a, v in zip(self.cost, x) if a)
        if self.Q is not None:
            # The sparse product is exact when every partial sum fits in the significand.
            if np.abs(self.Q.data).sum() < 2**53:
                value += int(x @ (self.Q @ x))
            else:
                on = x != 0
                value += sum(map(int, self.Q[on][:, on].data))
        return value

    @functools.cached_property
    def quad(self):
        """Symmetric off-diagonal couplings and their statistics, shared read-only by all lanes of a run."""
        if self.Q is None:
            return 0, np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0), np.empty(0)
        p = self.Q + self.Q.T
        p.setdiag(0)
        p.eliminate_zeros()
        p.sort_indices()
        if p.nnz >= 2**31:
            raise ValueError("more than 2^31 - 1 couplings")
        stats = np.empty(3)
        _lib.uhps_mip01_stats(self.n, self.lin, p.nnz, p.data, stats)
        return 1, np.ascontiguousarray(p.indptr, np.int32), np.ascontiguousarray(p.indices, np.int32), p.data, stats

    def anneal(self, num_steps, seed, cpu_limit, books):
        """Charge each move for the mean number of incident couplings plus its field."""
        from scipy.sparse import csr_matrix
        from .run import K, W, run
        _, ptr, col, data, _ = self.quad
        n = self.n
        unit = 1 + (len(data) + n - 1) // n
        if self.m == 1:
            k = self.rhs[0] * self.rv[0]
            if not (len(self.rc) == n and abs(self.rv[0]) == 1 and np.all(self.rv == self.rv[0]) and
                    0 <= k <= n and k == np.floor(k)):
                return None
            unit *= 2
        elif self.m:
            # The one-hot converter holds dense input and output matrices.
            if (64 * n * n > _memory() or n * n >= 2**31 or not np.all(abs(self.rhs) == 1)
                    or not np.all(self.rv == np.repeat(self.rhs, np.diff(self.rb)))
                    or not np.all(np.bincount(self.rc, minlength=n) == 1)):
                return None
            unit *= 2
        steps = int(num_steps) // unit
        variables = self.m if self.m > 1 else n
        if not len(data) or steps < K * W * variables:
            return None
        # Leave five significand bits for changes of basis. Fractional terms must
        # share the same binary grid through every partial sum.
        mass = abs(self.cost).sum() + abs(self.Q.data).sum()
        if mass >= 2**48 or not self.integer_objective and any(
                np.any(a % (32 * np.spacing(mass))) for a in (self.cost, self.Q.data)):
            return None
        A = csr_matrix((data, col, ptr), shape=(n, n))
        b = {}
        options = dict(num_steps=steps, seed=seed, cpu_limit=cpu_limit, books=b)
        if not self.m:
            # x = (s+1)/2. Multiplying the objective by four keeps every coupling integral.
            h = 2 * self.lin + A.sum(axis=1).A1
            x = (run(A, fields=h, **options) > 0).astype(np.int64)
        elif self.m == 1:
            fields = np.column_stack((np.zeros(n), self.lin))
            x = run(A, fields=fields, counts=[n-k, k], table=[[0, 0], [0, 1]], **options)
        else:
            from .convert import from_one_hot, to_one_hot
            groups = np.empty(n, dtype=np.int32)
            groups[self.rc] = np.repeat(np.arange(self.m), np.diff(self.rb))
            J, h, sizes, _ = from_one_hot(A.toarray(), self.lin, groups)
            x = to_one_hot(run(J, fields=h, sizes=sizes, **options), groups).astype(np.int64)
        self.check(x)
        if books is not None:
            used = b["record"]["spent"] or 0
            path = "one_hot" if self.m > 1 else "counts" if self.m else "spins"
            books.update(path=path, steps=used, work=unit * used)
            _report(unit * used)
        cost = self.integer_cost(x) if self.integer_objective else float(self.cost @ x + x @ (self.Q @ x))
        return cost, x, None

    def parity(self):
        """parity rows: no Q, no continuous variable, every row "=" over integer coefficients and right-hand side, one term of
        coefficient +-2 on a variable outside 0-1 of cost 0 named in no other row (the row's slack), the others on 0-1
        variables, and every variable 0-1 or such a slack. Returns (xs, ys, rows): the 0-1 variables in some row, each
        row's slack, each row's (variables, coefficients); None off that structure."""
        if self.Q is not None or self.cont.any() or not self.m or np.any(self.sense != 2) or np.any(self.rhs != np.floor(self.rhs)) \
                or np.any(self.rv != np.floor(self.rv)):
            return None
        bin01 = (self.lo == 0) & (self.up == 1)
        rows, ys = [], []
        for r in range(self.m):
            v, a = self.rc[self.rb[r]:self.rb[r + 1]], self.rv[self.rb[r]:self.rb[r + 1]]
            y = v[~bin01[v]]
            if len(y) != 1 or abs(a[~bin01[v]][0]) != 2 or self.cost[y[0]] != 0:
                return None
            rows.append((v, a)); ys.append(int(y[0]))
        ys = np.array(ys)
        if len(np.unique(ys)) != len(ys) or np.bincount(self.rc, minlength=self.n)[ys].max() != 1 \
                or np.count_nonzero(~bin01) != len(ys):
            return None
        xs = np.flatnonzero(bin01 & (np.bincount(self.rc, minlength=self.n) > 0))
        return xs, ys, rows

    def partition(self):
        """set partitioning: every variable 0-1, no Q, every row "=" 1 over unit coefficients, every cost non-negative with at
        most 6 decimals. Returns the least power of ten making integer prices below 2^53 that round-trip to the
        original prices, else 0."""
        if not (self.binary and self.Q is None and self.m and np.all(self.sense == 2) and np.all(self.rhs == 1) and np.all(self.rv == 1)
                and np.all(self.cost >= 0)):
            return 0
        for k in range(7):
            scale = 10**k
            c = np.rint(self.cost * scale)
            if np.all(c < 2**53) and np.array_equal(c / scale, self.cost):
                return scale
        return 0

    def cover(self):
        """set covering: every variable 0-1 or fixed at 0 or 1, no Q, unit rows or equivalent pairs,
        integer costs under 2^53. Returns (x, rows): x the fixed variables' values,
        1 on the others of cost at most 0, else 0; rows, the rows of rhs 1 none of them meets, each its variables free
        (x 0, not fixed; ascending); None off that structure."""
        flat = not self.cont.any() and np.all(self.lo >= 0) and np.all(self.up <= 1)
        if not (flat and self.Q is None and self.m and np.all(self.cost == np.floor(self.cost)) and np.all(np.abs(self.cost) < 2**53)):
            return None
        row = np.repeat(np.arange(self.m), np.diff(self.rb))
        a, sense, rhs, _ = self.kernel
        # Each positive RHS forces a hit and either endpoint alone meets it.
        if not np.all(sense == 1) or not (np.all(a == 1) and np.all(rhs <= 1) or
                np.all(np.diff(self.rb) == 2) and np.all(a > 0) and a.max() < 2**53 and np.all(a >= rhs[row])):
            return None
        fixed = self.lo == self.up
        x = np.where(fixed, self.lo, self.cost <= 0).astype(np.int64)
        met = np.bincount(row, weights=x[self.rc], minlength=self.m) > 0
        free = (x == 0) & ~fixed
        return x, [r[free[r]] for r in (self.rc[self.rb[r]:self.rb[r + 1]] for r in np.flatnonzero((rhs > 0) & ~met))]

    def clauses(self):
        """the program as pseudo-Boolean clauses: each ">=" row, each "<=" row negated, an "=" row as both, as
        sum w l >= d over literals of positive weights (a negative coefficient a on x read as |a| on not x, d raised by
        |a|), rows of d <= 0 dropped, each row's literals heaviest first; then one unit soft clause per variable of
        nonzero cost (x for a negative cost, not x for a positive one, weight |cost|). Returns (nh, cb, cv, cw, cs, deg),
        or None when a coefficient, right-hand side or cost is not an integer or the program has a Q."""
        if self.Q is not None or np.any(self.rv != np.floor(self.rv)) or np.any(self.rhs != np.floor(self.rhs)) \
                or np.any(self.cost != np.floor(self.cost)):
            return None
        row = np.repeat(np.arange(self.m), np.diff(self.rb))
        ids, a, terms = [], [], []
        for keep, sg in ((self.sense != 0, 1.0), (self.sense != 1, -1.0)):   # ">=" and "=" as they are, "<=" and "=" negated
            t = keep[row]
            ids.append(row[t] + (0 if sg > 0 else self.m)); a.append(sg * self.rv[t]); terms.append(self.rc[t])
        ids, a, terms = np.concatenate(ids), np.concatenate(a), np.concatenate(terms)
        deg = np.concatenate([self.rhs, -self.rhs]) + np.bincount(ids, weights=np.maximum(-a, 0), minlength=2 * self.m)
        live = np.concatenate([self.sense != 0, self.sense != 1]) & (deg > 0)
        t = live[ids]
        ids, a, terms = ids[t], a[t], terms[t]
        o = np.lexsort((-np.abs(a), ids))
        ids, a, terms = ids[o], a[o], terms[o]
        kept = np.flatnonzero(live)
        nh = len(kept)
        sv = np.flatnonzero(self.cost != 0)
        cb = np.concatenate([[0], np.cumsum(np.bincount(np.searchsorted(kept, ids), minlength=nh)), len(ids) + np.arange(1, len(sv) + 1)])
        return (nh, cb.astype(np.int32), np.concatenate([terms, sv]).astype(np.int32), np.concatenate([np.abs(a), np.abs(self.cost[sv])]).astype(np.int64),
                np.concatenate([a > 0, self.cost[sv] < 0]).astype(np.uint8), np.concatenate([deg[kept], np.ones(len(sv))]).astype(np.int64))

    def pbw(self, pb, num_steps, seed, cpu_end, target=None, soft_end=0.0, probe=None):
        """the pseudo-Boolean search (pbw.c) over the clauses pb (clauses()) until num_steps of counted work, the process CPU reads
        cpu_end (0: none) or, once a point is known, soft_end (0: none), or the cost reaches target (None: the least the
        costs allow); probe (value, counted work, CPU second): also ends past that work or second (0: none) while no point
        is below value (books "probed"). Returns (cost, x, books), cost and x None when no point was found"""
        nh, cb, cv, cw, cs, deg = pb
        best, out, neg = np.zeros(self.n, dtype=np.uint8), np.zeros(4), int(self.cost[self.cost < 0].sum())
        stop = 0 if target is None else max(0, int(target) - neg)   # the soft weight unmet at target
        pv, pw, pt = (-1, 0, 0.0) if probe is None else (max(0, int(np.ceil(probe[0])) - neg), int(probe[1]), float(probe[2]))
        found = _lib.uhps_pbw_run(self.n, len(cb) - 1, nh, cb, cv, cw, cs, deg, stop, int(seed), int(min(num_steps, 2**63)), cpu_end, soft_end,
                                 pv, pw, pt, best, out)
        info = dict(steps=int(out[0]), work=int(out[1]), lanes=1, over=bool(found and out[2] <= stop))
        if out[3]:
            info["probed"] = True
        if not found:
            return None, None, info
        x = best.astype(np.int64)
        self.check(x)
        return self.integer_cost(x), x, info

    def independent(self):
        """Return cover weights, profitable variables and their induced conflict graph, or None."""
        if not (self.binary and self.Q is None and self.m and np.all(np.diff(self.rb) == 2) and np.all(self.cost <= 0)):
            return None
        neg = self.sense == 1
        if not (np.all(self.sense != 2) and np.all(np.where(neg, -self.rhs, self.rhs) == 1)
                and np.all(self.rv == np.repeat(np.where(neg, -1.0, 1.0), 2))):
            return None
        on = np.flatnonzero(self.cost < 0)
        if len(on) < 2:
            return None
        w = -self.cost[on]
        if np.all(w == w[0]):
            w = None
        elif not self.integer_objective or w.max() >= 2**61 or _cover_weight(w.astype(np.int64)) >= (2**63 - 1) // 4:
            return None
        at = np.full(self.n, -1); at[on] = np.arange(len(on))
        u, v = at[self.rc[0::2]], at[self.rc[1::2]]
        return w, on, np.stack([u[(u >= 0) & (v >= 0)], v[(u >= 0) & (v >= 0)]], 1)

    def _assignment(self, row, rv, sense, rhs):
        """the scope test on sign-normalized rows: every variable in one "=" row with coefficient and right-hand side 1
        (its job) and in exactly one other row, a "<=" row of nonnegative integer coefficients and right-hand side under
        2^31, its coefficients' sum under 2^31 (its agent); at most one variable per (job, agent) pair; integer costs
        under 2^31; every variable 0-1"""
        if not self.binary or not (np.all(self.cost == np.floor(self.cost)) and np.all(np.abs(self.cost) < 2**31)):
            return False
        eq = sense[row] == 2
        job, agent = np.full(self.n, -1), np.full(self.n, -1)
        if np.bincount(self.rc[eq], minlength=self.n).max(initial=0) != 1 or np.bincount(self.rc[~eq], minlength=self.n).max(initial=0) != 1 \
                or len(self.rc[eq]) != self.n or len(self.rc[~eq]) != self.n:
            return False
        if not (np.all(rv[eq] == 1) and np.all(rhs[row[eq]] == 1)):
            return False
        v, r, a = self.rc[~eq], row[~eq], rv[~eq]
        if not (np.all(sense[r] == 0) and np.all(a == np.floor(a)) and np.all(a >= 0)):
            return False
        ag = np.unique(r)
        b = rhs[ag]
        if not (np.all(b == np.floor(b)) and np.all(b >= 0) and np.all(b < 2**31) and np.all(np.bincount(r, weights=a)[ag] < 2**31)):
            return False
        job[self.rc[eq]] = row[eq]; agent[v] = r
        pairs = {(int(j), int(g)) for j, g in zip(job, agent)}
        self.agents = len(ag)
        cells = len(np.unique(job)) * len(ag)
        self.complete = cells == self.n
        # Missing pairs also take a variable index, a cost and a weight in the walk's tables.
        return len(pairs) == self.n and (self.complete or 32 * cells <= _memory())

    def tree(self, budget, cpu_end):
        """the depth-first search with bound propagation (tree01.c) on a 0-1 program, the objective its last row, each row's
        terms by |coefficient| descending: (exhausted, (cost, x) of the best point or None, counted work)"""
        obj = np.flatnonzero(self.cost)
        rb = np.append(self.rb, self.rb[-1] + len(obj)).astype(np.int32)
        rc, rv = np.concatenate([self.rc, obj]), np.concatenate([self.rv, self.cost[obj]])
        o = np.lexsort((-np.abs(rv), np.repeat(np.arange(self.m + 1), np.diff(rb))))
        lo = np.append(np.where(self.sense == 0, -np.inf, self.rhs), -np.inf)
        hi = np.append(np.where(self.sense == 1, np.inf, self.rhs), np.inf)
        whole = bool(np.all(self.cost == np.floor(self.cost)))
        best, work, x = ctypes.c_double(), ctypes.c_uint64(), np.full(self.n, -1.0)
        done = _lib.uhps_tree01(self.n, self.m, rb, np.ascontiguousarray(rc[o], dtype=np.int32), np.ascontiguousarray(rv[o]), lo, hi,
                               self.cost, 1.0 if whole else BINARY_TREE_DELTA, max(1, budget), cpu_end, ctypes.byref(best), x, ctypes.byref(work)) == 2
        # On an integer model tz_crosses checks every pruned branch by exact
        # activity, including the incumbent cutoff. Preserve its actual value.
        self.tree_bound = (np.inf if x[0] < 0 else self.integer_cost(x)) if done and whole else -np.inf
        if x[0] < 0:   # even a valid integer objective may overflow double
            return done, None, work.value
        x = np.rint(x).astype(np.int64)
        self.check(x, tree=True)
        if whole:
            cost = self.integer_cost(x)
        elif np.max(np.abs(self.cost)) >= 1e-6 * 2**52 / self.n**2:   # summation error can exceed the tolerance
            from fractions import Fraction
            cost = float(sum(map(Fraction, self.cost[x != 0])))
        else:
            cost = float(self.cost @ x)
        return done, (cost, x), work.value

    @functools.cached_property
    def merged(self):
        """the LP tree's rows: on a 0-1 program, each implication row (two terms a x_c - a x_p, "<=" 0, or its negation)
        whose child x_c shares an at-most-one row (every coefficient a > 0, "<=" a, or "=" a; or the negation) with
        another child of the same parent becomes part of sum_S x_c - x_p <= 0 over the children S of p in that row, and
        the implication rows so covered are dropped (the same 0-1 points, a tighter LP); when such a row is made,
        rins_children holds every implication row's child. (rb, rc, rv, rlo, rup), the program's own rows when no such row is made (BINARY_MERGE 0: always)"""
        rlo, rup = np.where(self.sense == 0, -np.inf, self.rhs), np.where(self.sense == 1, np.inf, self.rhs)
        own = (self.rb, self.rc, self.rv, rlo, rup)
        if not (BINARY_MERGE and self.binary and self.m):
            return own
        size, first = np.diff(self.rb), self.rb[:-1]
        a, ge = self.rv[first], self.sense == 1
        two = np.flatnonzero((size == 2) & (self.sense != 2) & (self.rhs == 0) & (a == -self.rv[first + 1]))
        if not len(two):
            return own
        # The positive term after orienting the inequality towards <= is the child.
        second = (a < 0) != ge
        child, parent = self.rc[first + second], self.rc[first + ~second]
        par = {}   # child -> {parent: row}
        for r in two:
            par.setdefault(child[r], {})[parent[r]] = r
        live, lengths, start = np.ones(self.m, bool), [], 0

        def fold(r):
            nonlocal start
            s = slice(self.rb[r], self.rb[r + 1])
            if not np.all(self.rv[s] == a[r]):
                return
            # A covered implication can still participate in another at-most-one row.
            g = {}
            for c in self.rc[s]:
                for q, k in par.get(c, {}).items():
                    g.setdefault(q, []).append(k)
            groups = [(q, ids) for q, ids in g.items() if len(ids) > 1]
            if not groups:
                return
            # Allocate from the end while the number of surviving rows is unknown.
            end = start
            for _, ids in reversed(groups):
                live[ids] = False
                lengths.append(len(ids) + 1)
                start -= len(ids) + 1
            return slice(start, end or None), groups

        def expand(_, groups):
            return [v for q, ids in groups for v in (*child[ids], q)]

        candidates = np.flatnonzero((a == self.rhs) & ((a < 0) == ge))
        undo = _reduce_vertices(candidates.tolist(), fold)
        if not undo:
            return own
        # Lift the grouped implications in input order. Primal columns retain their original IDs.
        self.rins_children = np.fromiter(par, dtype=np.int32)
        keep, k = np.flatnonzero(live), len(lengths)
        rb = np.cumsum(np.r_[0, size[keep], lengths[::-1]], dtype=np.int32)
        rc = _lift_vertices(np.empty(rb[-1], np.int32), slice(start), _spans(self.rb, self.rc, keep), undo, expand)
        rv = np.ones(len(rc))
        rv[:start] = _spans(self.rb, self.rv, keep)
        rv[rb[-k:] - 1] = -1
        return rb, rc, rv, np.r_[rlo[keep], np.full(k, -np.inf)], np.r_[rup[keep], np.zeros(k)]

    def _point(self, x):
        """Round the native point before checking it. Exact double bounds can exceed int64."""
        if self.cont.any():
            return np.where(self.cont, x, np.rint(x))
        x = np.rint(x)
        if not self.binary and (np.any(x < -2**63) or np.any(x >= 2**63)):
            return np.fromiter(map(int, x), dtype=object, count=self.n)
        return x.astype(np.int64)

    def lptree(self, work, patience, end, spat, seed, start=None, bounds=None, cuts=0, rens=False, extend=None):
        """the LP tree (mipt.c) for at most `work` (>= 1) or until absolute process CPU `end` (0: no limit), stopped past
        `patience` of work (`spat` of CPU, when > 0; half of it given no point) once that is twice the work (CPU) at its last point; start (cost, x)
        a known point, its cutoff and guide; extend: total (work, patience, end, spat) once the root solves;
        bounds (lo, up) in place of the program's; cuts: rounds of cuts at the root
        (Gomory's from the tableau, c-MIR and flow covers on the rows and their aggregates, lifted knapsack covers,
        implied bounds from probing); rens: RENS's neighbourhood of the root LP's point alone (no proof follows but the
        presolve's). Returns an _LpTree."""
        rb, rc, rv, rlo, rup = self.merged
        whole = self.integer_objective
        lo, up = (self.lo, self.up) if bounds is None else (np.ascontiguousarray(bounds[0], dtype=np.float64), np.ascontiguousarray(bounds[1], dtype=np.float64))
        best = np.inf if start is None else float(start[0])
        x0 = None if start is None else np.ascontiguousarray(start[1], dtype=np.float64)
        if int(work) < 1:   # no "unlimited": a search with no unit of work is the caller's to skip
            raise ValueError(f"lptree: work {work} is below one unit")
        x, xlp, out = np.zeros(self.n), np.full(2 * self.n, np.nan), np.zeros(7)
        if extend is not None:
            w, p, t, s = extend
            extend = np.array([min(w, 2**62), min(p, 2**62), t, s], dtype=np.float64)
        trace = None
        if whole and not self.cont.any() and not rens and start is None:
            trace = np.zeros((min(262144, 2 + int(work) // self.n), 4), np.int32)
            trace[0, 0] = len(trace)
        st = _lib.uhps_mipt(self.n, len(rb) - 1, rb, rc, rv, rlo, rup, self.cost, lo, up, (1 - self.cont).astype(np.uint8),
                           best, None if x0 is None else x0.ctypes.data, 1 - 1e-6 if whole else 1e-6, int(min(work, 2**62)), int(min(patience, 2**62)),
                           end, spat, int(cuts), int(rens), seed, x, xlp, out, int(BINARY_FLIPS > 0 and self.binary and not self.packing),
                           None if extend is None else extend.ctypes.data, None if trace is None else trace.ctypes.data)
        books = dict(exhausted=st >= 2, nodes=int(out[1]), pivots=int(out[2]), root=float(out[3]), last=int(out[5]), cuts=int(out[6]))
        xlp, dlp = (None, None) if np.isnan(xlp[0]) else (xlp[:self.n], xlp[self.n:])
        if out[0] >= best:
            return _LpTree(None, None, books, out[4], xlp, dlp, trace)
        x = self._point(x)
        if not self.check(x, candidate=True):
            if self.binary:
                books["exhausted"] = False   # a rejected point may have cut off feasible branches
            return _LpTree(None, None, books, out[4], xlp, dlp, trace)
        cost = self.integer_cost(x) if whole else float(self.cost @ x)
        return _LpTree(cost, x, books, out[4], xlp, dlp, trace)

    def run(self, num_steps, seed, target, cpu_limit=0.0, t0=None, soft=0.0, probe=None, dual=None):
        """the search under the one loop until num_steps of counted work, cpu_limit, or the stop: (cost, x, bound, books);
        soft > 0: also ends past soft seconds of CPU once a point is known; probe (value, work, second): also ends past
        that counted work (or CPU second, from t0) while no point is below value (books "probed")"""
        _check_budget(num_steps, seed, cpu_limit)
        t0 = time.process_time() if t0 is None else t0
        quad = self.quad
        if cpu_limit > 0:
            if self.scope and dual is not None:
                # Reserve time for lifting the dual and repricing the knapsacks.
                cpu_limit -= min(0.08 * cpu_limit, 0.02 + self.n * (5e-7 + 8e-10 * self.kernel[2].max()))
            if self.Q is not None:
                # Reserve the original CSR product for verification and the release of both matrices.
                cpu_limit -= 1.5e-9 * self.Q.nnz + 3e-10 * len(quad[3])
            if time.process_time() >= t0 + cpu_limit:
                return None, None, None, dict(late_setup=True, steps=0, lanes=0, work=0)
        kv, ks, kr, kc = self.kernel
        stop, sw = -np.inf if target is None else float(int(target)), _binary_params()
        hs, clocks = [], []   # the lanes' searches and their clocks
        x, out = np.zeros(self.n), np.zeros(7 + 3 * 32)
        split = None

        def lane(k):   # lane k: a fresh search of seed + k 0x9E3779B1 (mod 2^32), from the zero start
            sd = (int(seed) + k * 0x9E3779B1) % 2**32
            hs.append(_lib.uhps_mip01_new(self.n, self.m, self.rb, self.rc, kv, ks, kr, kc, self.lo, self.up, self.cont, sd,
                                         int(self.scope), num_steps, stop, sw, *quad))
            if cpu_limit > 0:   # the kernel reads the limit inside its slices and long moves
                _lib.uhps_mip01_deadline(hs[-1], t0 + cpu_limit)
            clocks.append(int(_lib.uhps_mip01_first(hs[-1])))
            i, h = len(hs) - 1, hs[-1]

            def advance(kernel, left):
                start = clocks[i]
                clocks[i] = kernel(h, start + left)
                return clocks[i] - start

            walk = functools.partial(advance, _lib.uhps_mip01_slice)
            chains = functools.partial(advance, _lib.uhps_mip01_ec)

            def step(rng, left):
                return split.run(left, walk, chains, carry=True) if split and _lib.uhps_mip01_ec_on(h) else walk(left)

            return _resume(step, lambda: _lib.uhps_mip01_best(h, None), state=lambda: i, cut=True)

        def probed():   # the probation passed with no point below its value
            if probe is None or (probe[1] and sum(clocks) <= probe[1]) or (probe[2] and time.process_time() - t0 <= probe[2]) \
                    or any(_lib.uhps_mip01_best(g, None) < probe[0] for g in hs):
                return False
            books["probed"] = True
            return True

        try:
            first = lane(0)
            books, lanes = {}, not self.scope
            clk = _clock(BINARY_UNIT, cpu_limit, t0); cpu = clk.pop("end")
            late = cpu()
            if late:
                books["log"], j = [], 0
            else:
                if self.scope and self.complete and BINARY_EC > 0 and self.agents > 1:
                    _lib.uhps_mip01_ec_new(hs[0])
                    split = _Split(BINARY_EC)
                _, j = _planned((np.inf, 0, clocks[0]), [first], num_steps, None, books=books, **clk,
                              end=lambda: cpu() or any(_lib.uhps_mip01_info(g, None) != 0 for g in hs)
                              or (soft > 0 and time.process_time() - t0 > soft and any(_lib.uhps_mip01_best(g, None) < np.inf for g in hs))
                              or probed(),
                              lanes=(lambda k: [lane(k)]) if lanes else None)
            h = hs[j]
            best = _lib.uhps_mip01_best(h, x.ctypes.data)
            raw = _lib.uhps_mip01_bound(h)
            if self.scope and dual is not None and np.isfinite(raw):
                dual["assignment"] = _lib.uhps_mip01_prices(h, _cpu_end())
            _lib.uhps_mip01_info(h, out.ctypes.data)
        finally:
            for g in hs:
                _lib.uhps_mip01_free(g)
        dives = int(out[3])
        info = dict(over=bool(out[0]), steps=int(out[1]), work=int(out[2]) if len(hs) == 1 else sum(clocks), falls=len(books["log"]),
                    lanes=len(hs), bound_raw=raw, dive_used=bool(out[4]),
                    dives=[(int(out[7 + 3 * k]), int(out[8 + 3 * k]), int(out[9 + 3 * k])) for k in range(dives)])
        if late:
            info["late_setup"] = True
        if books.get("probed"):
            info["probed"] = True
        bound = None if raw == -np.inf else int(np.ceil(raw - 1e-6))
        if best == np.inf:
            return None, None, bound, info
        x = self._point(x)
        if not self.check(x, candidate=True):
            return None, None, None, info
        if self.Q is not None and not self.integer_objective:
            # Both diagonal folding and separate subtotals can lose the same fraction.
            from itertools import chain
            from math import fsum
            on = x != 0
            price = fsum(chain(self.cost[on], self.Q[on][:, on].data))
            if price > stop:
                info["over"] = False
            return price, x, bound, info
        price = self.integer_cost(x) if self.integer_objective else None
        if price is None or abs(price - best) > 1e-6 * max(1.0, abs(best)):
            cost = float(self.cost @ x) + (0.0 if self.Q is None else float(x @ (self.Q @ x)))
            if abs(cost - best) > 1e-6 * max(1.0, abs(best)):
                raise RuntimeError(f"the best point's cost is {cost}, the search's {best}")
        return (price if price is not None else best), x, bound, info

    def recheck(self, x, rows, bounds):
        """Check the incumbent on the original rows independently of the proof and its deadline."""
        from .certificates import exact
        integer = self.cont == 0
        if bounds is not None and np.any(integer & ((x < bounds[0]) | (x > bounds[1]))):
            return False

        def number(v):
            return int(v) if isinstance(v, np.bool_) else exact(v)

        # Retain the mixed solver's activity tolerance only where a real variable contributes.
        mixed = self.cont.any()
        for ids, coeff, sense, rhs in rows:
            tol = 1e-6 if mixed and any(self.cont[j] and a for j, a in zip(ids, coeff)) else 0
            gap = sum(number(a) * number(x[j]) for j, a in zip(ids, coeff) if x[j] and a) - number(rhs)
            if gap > tol and sense != ">=" or gap < -tol and sense != "<=":
                return False
        return True

    def check(self, x, *, tree=False, candidate=False):
        """Check binary rows exactly. Mixed search candidates allow rounded activities."""
        tol = 0 if self.binary else 1e-6
        out = np.flatnonzero((x < self.lo - tol) | (x > self.up + tol))
        if len(out):
            raise RuntimeError(f"variable {out[0]} at {x[out[0]]:g} is outside its bounds at the best point")
        if self.m == 0:
            return True
        terms = self.rv * np.asarray(x[self.rc], dtype=np.float64)
        a = np.add.reduceat(terms, self.rb[:-1]) - self.rhs   # every row has two terms or more
        bad = ((a > tol) & (self.sense != 1)) | ((a < -tol) & (self.sense != 0))
        # Integer variables alone do not make the activity an exact integer.
        if self.cont.any() or self.low or np.max(np.abs(terms)) >= 2**53 / len(terms) or np.any(self.rv != np.trunc(self.rv)):
            from .certificates import exact
            # Each term sees a product, at most n-1 additions and a subtraction.
            # Four unit roundoffs per operation cover rounding the bound itself.
            mag = np.add.reduceat(np.abs(terms), self.rb[:-1]) + np.abs(self.rhs) + 1
            err = mag * ((np.diff(self.rb) + 1.) * 2**-51)
            uncertain = ~np.isfinite(a) | (np.abs(np.abs(a) - tol) <= err)
            for r, _ in self.low:
                if r != self.m:
                    uncertain[r] = True
            for r in np.flatnonzero(uncertain):
                s = slice(self.rb[r], self.rb[r + 1])
                lhs = sum((exact(v) + self.low.get((r, j), 0)) * exact(x[j]) for j, v in zip(self.rc[s], self.rv[s]))
                gap = lhs - exact(self.rhs[r]) - self.low.get((r, None), 0)
                bad[r] = (gap > tol and self.sense[r] != 1) or (gap < -tol and self.sense[r] != 0)
                if bad[r] and not candidate:
                    raise RuntimeError(f"row {r} is violated by {gap} at the best point")
            if candidate:
                return not bad.any()
        if candidate and self.binary:
            return not bad.any()
        for r in np.flatnonzero(bad):
            if tree:   # cancellation in the reduction can reject a point checked exactly by tree01
                from fractions import Fraction
                s = slice(self.rb[r], self.rb[r + 1])
                gap = sum(map(Fraction, self.rv[s][x[self.rc[s]] != 0])) - Fraction(self.rhs[r])
                if (self.sense[r] == 1 or gap <= tol) and (self.sense[r] == 0 or gap >= -tol):
                    continue
            raise RuntimeError(f"row {r} is violated by {a[r]:g} at the best point")
        return True
