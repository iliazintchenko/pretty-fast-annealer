"""Weighted partial Max-SAT and set cover."""
import ctypes
import time

import numpy as np

from .bindings import _lib
from .graph_orders import _order
from .loop import LOOP_YIELD, _check_budget, _check_cpu, _check_seed, _clocked, _entry_t0, _report
from .reduction import _edges


def _sat_rows(hard, soft, weights):
    from itertools import repeat

    yield from zip(hard, repeat(0))
    for cl, w in zip(soft, repeat(1) if weights is None else weights, strict=weights is not None):
        w = int(w)
        if w <= 0:
            raise ValueError("weights must give one positive int per soft clause")
        yield cl, w


def _clauses(clauses, weights=None, deadline=0.0):
    """Clauses in DIMACS form (nonzero ints, sign the polarity, 1-based variables) to literal ranges with repeated
    variables merged and tautologies dropped. Takes (clause, weight) pairs or parallel iterables. Returns
    (off, lits, weights kept, variables) or None at the CPU deadline."""
    from array import array

    # Native-width buffers avoid a final conversion and a list of Python integers to free at expiry.
    off, lits, kept, n = array("i", [0]), array("i"), array("q"), 0
    rows = clauses if weights is None else zip(clauses, weights)
    read = 0
    for cl, w in rows:
        seen = {}
        for lit in cl:
            if deadline:
                if not read % 4096 and time.process_time() >= deadline:
                    return None
                read += 1   # include repeats and tautologies, which need no output
            lit = int(lit)
            if lit == 0:
                raise ValueError("a literal is 0")
            v = abs(lit)
            if v > n:
                n = v
            if seen is None:   # still read and validate the rest of a tautology
                continue
            if seen.get(v, lit) != lit:
                seen = None
                continue
            seen[v] = lit
        if seen is None:
            continue
        if not seen:
            raise ValueError("an empty clause")
        for lit in seen.values():
            lits.append(2 * (abs(lit) - 1) + (lit < 0))
            if deadline and not len(lits) % 4096 and time.process_time() >= deadline:
                return None
        off.append(len(lits))
        kept.append(w)
    return np.asarray(off), np.asarray(lits), np.asarray(kept), n


@_clocked
def maxsat(hard, soft, *, weights=None, num_steps: int | None = None, seed: int = 42, variables: int | None = None,
           target: int = 0, cpu_limit: float = 0.0) -> tuple[int, np.ndarray]:
    """
    Weighted partial Max-SAT: hard and soft are lists of clauses, each a sequence of nonzero ints in DIMACS convention
    (sign the polarity, variables from 1; variables defaults to the largest named); weights one positive int per soft
    clause, all ones if None. Minimises the total weight of falsified soft clauses subject to every hard clause.
    The search is the loop over the weighted flip search and the conflict-driven search, each started from the
    other's best (see the README). num_steps is the budget in counted work (memory the kernels touch, about a
    nanosecond each); a run is a function of the seed and the budget. cpu_limit > 0 also ends the run after that many
    seconds of process CPU from the call (the loop's deadline); such a run depends on the machine. Returns early at a feasible cost <= target or
    on a proof of optimality. Returns (cost, assignment), one 0/1 per variable; cost -1 if no feasible assignment was found.
    If the clock ends while reading clauses and variables was omitted, the variable count is unknown and the
    assignment is empty.
    """
    _check_cpu(cpu_limit)   # num_steps below 1: refused by _clocked
    _check_seed(seed)
    deadline = _entry_t0() + cpu_limit if cpu_limit else 0.0
    formula = _clauses(_sat_rows(hard, soft, weights), deadline=deadline)
    if formula is None:
        _report(0, why="cpu_limit")
        return -1, np.zeros(0 if variables is None else int(variables), dtype=np.uint8)
    off, lits, w, n = formula
    if variables is not None:
        if int(variables) < n:
            raise ValueError("variables must cover every index")
        n = int(variables)
    nh = int(np.count_nonzero(w == 0))
    best, st = np.zeros(max(n, 1), dtype=np.uint8), np.zeros(20)
    rng = int(np.random.default_rng(seed).integers(1, 2**63))
    sw = np.ascontiguousarray(w[nh:], dtype=np.int64)
    _lib.pfa_loop_yield(LOOP_YIELD)
    sec = max(deadline - time.process_time(), 1e-9) if deadline else 0.0
    cost = _lib.pfa_maxsat_solve(n, len(w), nh, off, lits, sw.ctypes.data_as(ctypes.c_void_p), int(num_steps), sec, int(target), rng, 0,
                                 best, None, 0, st)
    _report(st[5], why="target" if cost >= 0 and (cost <= target or st[3]) else None, proven=st[3] and cost >= -1)
    return int(cost), best


_LP_F_ASIS = 4   # pfa_maxsat_solve's flag: the clauses as given (a column's cost not read as a relaxed row)
SETCOVER_PRESOLVE_SHARE = 0.5   # the exact presolve before the search (mandatory columns, dominated rows, columns
                                # dominated by cost, and set folding as in setcoveringsolver): its work at most this
                                # share of num_steps or SETCOVER_PRESOLVE_LEAST, the larger
SETCOVER_PRESOLVE_LEAST = 10**8  # (its tests stop there; about a tenth of a second); SHARE 0: no limit
SETCOVER_PRESOLVE_CPU = 0.25   # with cpu_limit, the presolve's tests also stop at this share of it from the call
SETCOVER_PAIRS_UNIQUE = [0]   # count of calls whose (row, column) pairs needed sorting (a row's ids not strictly ascending)
SETCOVER_SWAP_RHO = 2.0   # the gate: equal kernel costs, entries per row at most this (every row of two: a graph) or above
                          # SETCOVER_LOOPLESS_RHO
SETCOVER_SWAP_FLOOR = 2    # the gate's floor: the exchange runs only if its budget is at least this many times its set-up work
SETCOVER_SWAP_SKIPPED = [0]   # count of gated-on runs whose exchange was skipped because the loop proved its cover optimal
SETCOVER_SWAP_FLOORED = [0]   # count of runs the gate refused on the floor alone
SETCOVER_SWAP_LAST = [None]   # the last exchange's 13 stats (setcover_swap.c)
SETCOVER_WSWAP = 1      # on a kernel of unequal column costs the loop gets SETCOVER_SPLIT and the weighted exchange (decision form
                        # on cost, gain and loss per cost) the rest from the loop's cover. Zero runs the loop alone.
SETCOVER_RATE = (130, 10)  # one loop unit is RATE[0] / RATE[1] exchange units (about equal CPU)
SETCOVER_SPLIT = (1, 4)   # the loop's share of the budget when the exchange runs: num_steps * SPLIT[0] // SPLIT[1]
SETCOVER_PART = 0.9    # on the no-loop band, dom()'s walk searches a kernel whose largest connected part holds at most this
                       # share of its columns; the exchange alone searches the rest
SETCOVER_EXACT = 64    # on dom()'s walk, connected parts of at most this many columns (at most 64) are solved exactly first and
                       # leave the walk; 0: none
SETCOVER_EXACT_NODES = (2**16, 2**24)   # a part whose search passes NODES[0] nodes stays in the walk; no part is searched past
                                       # NODES[1] nodes in all
SETCOVER_RESET = 0.5   # on dom()'s walk, once the walk has gone this many times the work it took to reach its last lower best
                       # without a lower one, it is put back on its best with its row weights forgotten (_dom_walk's reset); 0: never
SETCOVER_LOOPLESS_RHO = 4.0   # the no-loop band: on a kernel of equal column costs with entries per row above SETCOVER_SWAP_RHO and
                              # at most this, no loop runs and the exchange starts from its own greedy cover with the whole budget,
                              # num_steps * SETCOVER_RATE; set to SETCOVER_SWAP_RHO, the band is empty


def _setcover_swap_setup(km, kn, nnz):
    """A lower bound, in counted work, of what setcover_swap.c charges before its first step: 101 per entry, 11 per row,
    28 per column."""
    return 101 * int(nnz) + 11 * int(km) + 28 * int(kn)


def _setcover_loopless(km, nnz, kc):
    """Whether the kernel is in the no-loop band: rows present, equal column costs, and entries per row above
    SETCOVER_SWAP_RHO and at most SETCOVER_LOOPLESS_RHO."""
    return km > 0 and bool(np.all(kc == kc[0])) and SETCOVER_SWAP_RHO * km < nnz <= SETCOVER_LOOPLESS_RHO * km


def _setcover_floor(km, kn, nnz, budget):
    """The gate's floor alone, for the no-loop band: budget at least SETCOVER_SWAP_FLOOR times the exchange's set-up work;
    a refusal is counted in SETCOVER_SWAP_FLOORED."""
    if int(budget) < SETCOVER_SWAP_FLOOR * _setcover_swap_setup(km, kn, nnz):
        SETCOVER_SWAP_FLOORED[0] += 1
        return False
    return True


def _setcover_gate(km, kn, nnz, kc, budget):
    """Whether the exchange runs after the loop: rows present, equal column costs, nnz / km outside the no-loop band
    (at most SETCOVER_SWAP_RHO or above SETCOVER_LOOPLESS_RHO), and budget at least SETCOVER_SWAP_FLOOR times the
    exchange's set-up work."""
    if not (km > 0 and bool(np.all(kc == kc[0]))) or _setcover_loopless(km, nnz, kc):
        return False
    if int(budget) < SETCOVER_SWAP_FLOOR * _setcover_swap_setup(km, kn, nnz):
        SETCOVER_SWAP_FLOORED[0] += 1
        return False
    return True


def _setcover_presolve(m, n, c, ri, cj, mutant=0, cap=0, cpu_end=0.0):
    """presolve.c on the incidence (ri, cj: unique pairs, ascending by (row, column)). Returns (kernel rows, kernel
    columns, kernel entries (kri, kcj) in kernel numbering, ascending by (row, column), the kernel columns' ids, the
    fixed-in mask, the folds (rows of (s, a, b), in order) for _setcover_unfold); the fixed mask may hold folded columns.
    mutant 1 (tests only): row domination removes the dominating row. cap > 0: the tests stop once presolve.c's work
    reaches it (the reductions made so far); cpu_end > 0: they stop at that process CPU time (time.process_time())."""
    rcol = cj.astype(np.int32)
    o = _order(cj)
    roff = np.zeros(m + 1, dtype=np.int32); roff[1:] = np.cumsum(np.bincount(ri, minlength=m))
    crow = ri[o].astype(np.int32)
    coff = np.zeros(n + 1, dtype=np.int32); coff[1:] = np.cumsum(np.bincount(cj, minlength=n))
    rlive, cst, st = np.zeros(m, dtype=np.uint8), np.zeros(n, dtype=np.uint8), np.zeros(13)
    flog = np.zeros(3 * (n // 2 + 1), dtype=np.int32)
    fr, fc = np.zeros(max(len(ri), 1), dtype=np.int32), np.zeros(max(len(ri), 1), dtype=np.int32)
    _lib.pfa_scp_presolve(m, n, roff, rcol, coff, crow, np.ascontiguousarray(c, dtype=np.int64), int(mutant), 1000, 256, float(cpu_end),
                          rlive, cst, flog, fr, fc, st, int(cap))
    if st[8]:
        raise RuntimeError("presolve: a row left bare")
    folds = flog[:3 * int(st[10])].reshape(-1, 3).astype(np.int64)
    rows, cols = np.flatnonzero(rlive == 1), np.flatnonzero(cst == 1)
    rmap = -np.ones(m, dtype=np.int64); rmap[rows] = np.arange(len(rows))
    cmap = -np.ones(n, dtype=np.int64); cmap[cols] = np.arange(len(cols))
    mod = np.zeros(n, dtype=bool); mod[fc[:int(st[11])]] = True
    keep = (rlive[ri] == 1) & (cst[cj] == 1) & ~mod[cj]
    kr = np.concatenate([ri[keep], fr[:int(st[11])].astype(np.int64)])
    kc = np.concatenate([cj[keep], fc[:int(st[11])].astype(np.int64)])
    if len(folds):
        o = np.lexsort((kc, kr)); kr, kc = kr[o], kc[o]
    return len(rows), len(cols), rmap[kr], cmap[kc], cols, cst == 2, folds


def _setcover_unfold(x, folds):
    """The instance's cover from a cover x (one bool per column) of the folded one: folds undone last first; a folded
    column s taken gives a and b, left out it gives s."""
    if len(folds) == 0:
        return x
    v = bytearray(x.astype(np.uint8).tobytes())
    for s, a, b in reversed(folds.tolist()):
        t = v[s]; v[a] = t; v[b] = t; v[s] = 1 - t
    return np.frombuffer(bytes(v), dtype=np.uint8).astype(bool)


def _setcover_clauses(km, kn, kri, kcj, kc, ordered=False):
    """The kernel as weighted partial Max-SAT in _clauses's arrays, vectorised: a hard clause per row (its columns,
    ascending), then a soft clause not-x_j of weight c_j per column. Equals _clauses(hard + soft, [0] * km + kc) when each
    row's columns are distinct. ordered: entries already ascending by (row, column), so no sort is needed."""
    o = slice(None) if ordered else np.lexsort((kcj, kri))
    off = np.zeros(km + kn + 1, dtype=np.int64)
    off[1:km + 1] = np.cumsum(np.bincount(kri, minlength=km))
    off[km + 1:] = off[km] + np.arange(1, kn + 1)
    lits = np.concatenate([2 * kcj[o], 2 * np.arange(kn) + 1])
    w = np.concatenate([np.zeros(km, dtype=np.int64), np.asarray(kc, dtype=np.int64)])
    return off.astype(np.int32), lits.astype(np.int32), w, kn


@_clocked
def setcover(rows, *, costs=None, num_steps: int | None = None, seed: int = 42, columns: int | None = None,
             target: int = 0, cpu_limit: float = 0.0) -> tuple[int, np.ndarray]:
    """
    Weighted set covering: rows a sequence of rows, each a non-empty sequence of column ids from 0 (columns defaults to
    the largest named plus one); costs one positive int per column, all ones if None. Minimises the total cost of a set
    of columns meeting every row.
    An exact presolve (not counted in the budget) removes the columns every cover needs, rows another
    row implies and columns another covers more cheaply, and folds columns. A kernel of pairs within the
    flow weight range is vertex cover, searched in exchange units. Other kernels are solved
    as weighted partial Max-SAT by maxsat()'s loop (a hard clause per row, a soft clause per column of its cost) and the
    cover lifted back. On a kernel _setcover_gate admits (equal costs, entries per row outside the no-loop band), the
    loop gets SETCOVER_SPLIT of the budget and the rest, converted by SETCOVER_RATE, goes to an exchange from the
    loop's cover (setcover_swap.c: Root's joint pair move with row weights bumped as in Root's hitting-set search); a
    loop that proves its cover optimal or meets target returns it.
    In the no-loop band (SETCOVER_LOOPLESS_RHO) no loop runs: on a kernel of many connected parts (the largest at most
    SETCOVER_PART of the columns) its parts of at most SETCOVER_EXACT columns solved exactly (pfa_setcover_small_parts, not
    counted in the budget; interrupted parts stay open) and dom()'s walk (_dom_walk: the exchange with a best per part,
    put back on its best with its row weights forgotten each time it stalls, SETCOVER_RESET) on the rest, else the
    exchange alone, from their greedy start with the whole budget, converted by SETCOVER_RATE. A loop that ends with no
    cover can spend the remaining budget on the exchange. If its setup cannot fit, all kernel columns give a cover.
    num_steps is the budget in counted work, as in maxsat(); a run is a function of the seed and the budget. cpu_limit > 0
    also ends the run after that many seconds from the call: the presolve's work is capped at its share of them (about
    10^9 units a second) and its tests stop at SETCOVER_PRESOLVE_CPU of them; the loop reads what is left as its deadline
    (process CPU) and, when the exchange follows, takes SETCOVER_SPLIT of it; the
    exchange reads process CPU every 1024 steps and its greedy every 1024 picks (past it, each uncovered row takes its
    first column). Returns early at a cover of cost <= target. Returns (cost, cover), one 0/1 per column.
    """
    t0 = _entry_t0()
    deadline = t0 + cpu_limit if cpu_limit > 0 else 0.0
    from itertools import chain
    _check_budget(num_steps, seed, cpu_limit)
    rows = [r if type(r) is list else list(r) for r in rows]   # read twice, never written: lists are not copied
    ln = np.fromiter(map(len, rows), dtype=np.int64, count=len(rows))
    if not rows or (ln == 0).any():
        raise ValueError("every row needs at least one column")
    cj = np.fromiter(chain.from_iterable(rows), dtype=np.int64, count=int(ln.sum()))
    if cj.min() < 0:
        raise ValueError("column ids start at 0")
    n = int(cj.max()) + 1 if columns is None else int(columns)
    if n <= int(cj.max()):
        raise ValueError("columns must cover every id")
    c = np.ones(n, dtype=np.int64) if costs is None else np.asarray(costs, dtype=np.int64)
    if c.shape != (n,) or (c <= 0).any():
        raise ValueError("costs must give one positive int per column")
    m = len(rows)
    pairs = np.repeat(np.arange(m, dtype=np.int64), ln) * n + cj
    if not (pairs[1:] > pairs[:-1]).all():   # sorted (a stable sort: the rows' runs merge), deduplicated
        pairs = np.sort(pairs, kind="stable")
        pairs = pairs[np.r_[True, pairs[1:] != pairs[:-1]]]
        SETCOVER_PAIRS_UNIQUE[0] += 1
    ri, cj = pairs // n, pairs % n
    # pairs are ascending and unique; folds are undone in the lift
    work = min(int(num_steps), int(cpu_limit * 1e9)) if cpu_limit > 0 else int(num_steps)
    cap = max(int(SETCOVER_PRESOLVE_LEAST), int(work * SETCOVER_PRESOLVE_SHARE)) if SETCOVER_PRESOLVE_SHARE else 0
    km, kn, kri, kcj, cols, fixed, folds = _setcover_presolve(m, n, c, ri, cj, cap=cap,
                                                              cpu_end=t0 + SETCOVER_PRESOLVE_CPU * cpu_limit if cpu_limit > 0 else 0.0)
    x = fixed.copy()

    def finish(loop=0, exchange=0):
        # The least integer allowance for this much exchange work reverses the floor used to compute hx.
        rate, scale = SETCOVER_RATE
        _report(int(loop) + (int(exchange) * scale + rate - 1) // rate)
        cover = _setcover_unfold(x, folds)
        # Each column cost fits int64. The lifted cover and presolve offsets need not.
        return sum(map(int, c[cover])), cover.astype(np.int32)

    if km > 0:
        kc = c[cols]
        rng = int(np.random.default_rng(seed).integers(1, 2**63))
        kt = max(int(target) - sum(map(int, c[fixed])) - sum(map(int, c[folds[:, 0]])), 0)   # each fold adds its c_s
        unit = int(kc[0])
        # Live rows are nonempty and their distinct entries are consecutive.
        if len(kri) == 2 * km and np.array_equal(kri[::2], kri[1::2]) and (kcj[::2] != kcj[1::2]).all():
            from .graphs import _cover_reduced, _cover_weight
            equal = np.all(kc == unit)
            if equal or _cover_weight(kc) < (2**63 - 1) // 4:
                u, v = np.ascontiguousarray(_edges(kcj.reshape(-1, 2)).T, dtype=np.int32)
                log = {}
                budget = int(num_steps) * SETCOVER_RATE[0] // SETCOVER_RATE[1]
                _, pick = _cover_reduced(kn, u, v, None if equal else kc, num_steps, seed,
                                         kt // unit if equal else kt, log, deadline, budget=budget)
                x[cols] = pick
                return finish(exchange=log.get("spent", 0))
        loopless = _setcover_loopless(km, len(kri), kc)
        nl = 0 if loopless else int(num_steps) * SETCOVER_SPLIT[0] // SETCOVER_SPLIT[1]   # the loop's share
        hx = (int(num_steps) - nl) * SETCOVER_RATE[0] // SETCOVER_RATE[1]   # the exchange's share, in its units
        if loopless:   # the floor alone, on the whole budget
            swap = _setcover_floor(km, kn, len(kri), int(num_steps))
        else:
            swap = _setcover_gate(km, kn, len(kri), kc, int(num_steps) - nl)
        parts = (km, kn, len(kri), np.ascontiguousarray(kri, dtype=np.int32),
                 np.ascontiguousarray(kcj, dtype=np.int32)) if swap and loopless else None
        if parts and _lib.pfa_setcover_largest_part(*parts) <= SETCOVER_PART * kn:
            done = np.zeros(kn, dtype=np.int32)
            if SETCOVER_EXACT and (not deadline or time.process_time() < deadline):
                _lib.pfa_setcover_deadline(deadline)
                _lib.pfa_setcover_small_parts(*parts, int(SETCOVER_EXACT), *SETCOVER_EXACT_NODES, done)
                _lib.pfa_setcover_deadline(0.0)
            expired = deadline and time.process_time() >= deadline
            if expired and _lib.pfa_setcover_complete(*parts, done):
                raise RuntimeError("setcover: a kernel row with no column")
            x[cols[done == 1]] = True
            if expired:
                return finish()
            live = (done == 0)[kcj]   # a row's columns lie in one part: its entries are all open or all closed
            kr = kri[live]
            log = {"spent": 0}
            if len(kr):
                orow = kr[np.r_[True, kr[1:] != kr[:-1]]]   # already sorted by row
                ocol = np.flatnonzero(done == 0)
                rmap = np.zeros(km, dtype=np.int64); rmap[orow] = np.arange(len(orow))
                cmap = np.zeros(kn, dtype=np.int64); cmap[ocol] = np.arange(len(ocol))
                from .graphs import _dom_walk
                bx, _ = _dom_walk(len(orow), len(ocol), rmap[kr], cmap[kcj[live]], seed, hx, cpu_limit, t0, log,
                                  target=kt // unit - int((done == 1).sum()) if kt > 0 else None, reset=SETCOVER_RESET)
                x[cols[ocol[np.asarray(bx).astype(bool)]]] = True
            _report(proven=not len(kr))
            return finish(exchange=log["spent"])
        wswap = bool(SETCOVER_WSWAP) and not swap and not loopless and not np.all(kc == unit) \
            and int(num_steps) - nl >= SETCOVER_SWAP_FLOOR * _setcover_swap_setup(km, kn, len(kri))   # the weighted exchange follows
        ns = nl if swap or wswap else int(num_steps)
        if swap and loopless:   # no loop runs, so no clauses are built; best is never read on this path
            nv = kn
        else:
            off, lits, w, nv = _setcover_clauses(km, kn, kri, kcj, kc, ordered=True)
        best, st = np.zeros(max(nv, 1), dtype=np.uint8), np.zeros(20)
        left = max(deadline - time.process_time(), 1e-9) if deadline else 0.0
        sec = left * SETCOVER_SPLIT[0] / SETCOVER_SPLIT[1] if (swap or wswap) and not loopless else left
        if swap and loopless:   # no loop cover: the exchange builds its greedy start
            cost = -1
        elif np.all(kc == unit):
            _lib.pfa_loop_yield(LOOP_YIELD)
            cost = _lib.pfa_maxsat_solve(nv, len(w), km, off, lits, None, ns, sec, kt // unit, rng, 0, best, None, 0, st)
        else:
            sw = np.ascontiguousarray(kc, dtype=np.int64)
            _lib.pfa_loop_yield(LOOP_YIELD)
            cost = _lib.pfa_maxsat_solve(nv, len(w), km, off, lits, sw.ctypes.data_as(ctypes.c_void_p), ns, sec, kt, rng, _LP_F_ASIS, best, None, 0, st)
        if cost < 0 and not swap and not wswap:
            swap = bool(np.all(kc == unit))
            wswap = not swap
        _report(proven=st[3] and cost >= 0)
        if swap and st[3]:
            SETCOVER_SWAP_SKIPPED[0] += 1
        # A SAT search without a reserved exchange share can use the entire allowance.
        hx = min(hx, (int(num_steps) - int(st[5])) * SETCOVER_RATE[0] // SETCOVER_RATE[1])
        goal = kt if wswap else kt // unit
        exchange = 0
        if ((swap or wswap) and hx > 0 and not st[3] and not (kt > 0 and 0 <= cost <= goal)
                and (not deadline or time.process_time() < deadline)):
            start = np.ascontiguousarray(best[:kn], dtype=np.int32) if cost >= 0 else None
            kb, sst = np.zeros(kn, dtype=np.int32), np.zeros(13)
            args = parts or (km, kn, len(kri), np.ascontiguousarray(kri, dtype=np.int32), np.ascontiguousarray(kcj, dtype=np.int32))
            if wswap:
                args += (np.ascontiguousarray(kc, dtype=np.int64).ctypes.data_as(ctypes.c_void_p),)
            solve = _lib.pfa_setcover_wswap if wswap else _lib.pfa_setcover_swap
            _lib.pfa_setcover_deadline(deadline)
            got = solve(*args, rng, hx, goal, None if start is None else start.ctypes.data_as(ctypes.c_void_p), kb, sst)
            SETCOVER_SWAP_LAST[0] = sst.tolist()
            exchange = sst[8]
            if got < 0 and got != -2:   # -2 means the starting cover did not fit
                raise RuntimeError("setcover: a kernel row with no column")
            if got >= 0:
                x[cols] = kb
                return finish(st[5], exchange)
        x[cols] = best[:kn] if cost >= 0 else True
        return finish(st[5], exchange)
    _report(proven=True)
    return finish()
