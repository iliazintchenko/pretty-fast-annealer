"""Public dispatcher and the protocols for native walks and solver plans."""
import contextlib
import os
import time

import numpy as np

from ..utils import validate
from .bindings import _lib
from .drive import _CALL, _Move, _opening
from .core import K, W
from .loop import (_check_budget, _check_cpu, _clock, _clocked, _drive, _entry_t0, _exact, _lane, _perm_fold,
    _report, _walk_books)


def run(
    couplings: np.ndarray | None = None,
    fields: np.ndarray | None = None,
    *,
    sizes: np.ndarray | None = None,
    counts: np.ndarray | None = None,
    table: np.ndarray | None = None,
    num_steps: int | None = None,
    seed: int = 42,
    tabu_lambda: float = 3.0,
    tabu_tenure: float = 0.25,
    start: np.ndarray | None = None,
    labels: int | None = None,
    factors: np.ndarray | None = None,
    cpu_limit: float = 0.0,
    order: int | None = None,
    routes: int | None = None,
    subset: int | None = None,
    assign: int | None = None,
    cycle: bool = False,
    plan: int | None = None,
    cost=None,
    target: int | None = None,
    books: dict | None = None,
):
    """
    Minimizes 0.5 * s @ couplings @ s + fields @ s over spins s = +-1 (or, with sizes or counts, the
    energies below) with a rejection-free annealer (see the README): every step flips one spin, chosen
    with probability proportional to exp(-beta * dE) by Gumbel-max sampling, while beta rises. For
    tabu_tenure * n flips after a spin flips, its dE is raised by tabu_lambda temperatures (a tabu).

    num_steps is the budget; the schedule is read from the problem. cpu_limit > 0 also ends the run after that many
    seconds of process CPU (read between restarts, the moves' calls, a walk's slices, and by levels' pace); such a run
    depends on the machine, and cpu_limit given alone runs num_steps unbounded (sparse spins then run by levels where
    the time left buys under SPIN_LEVEL_UNDER flips a spin at the kernel's measured rate). A scan from a random start
    cools K slices of W sweeps per doubling of beta, recording at each doubling the share of the coupling weight
    (sum of |J| and |h| per spin) on spins that still move; it ends STILL doublings after that share falls
    under a tenth. Each restart melts the best state (on the sparse spin kernel some only part way) and
    re-anneals over the scanned range, the slices shared among the doublings in proportion to the weight
    that froze in each; the rest of the budget buys restarts of the scan's cost. After each anneal the best
    state takes every cluster of spins that the anneal's lowest states have lower (clusters: the uncoupled
    groups of differing spins), and the spins that still differ are annealed as a problem of their own.
    On spin problems a cold move runs beside these: a best-flip trajectory at very high beta with a hard
    tabu of drawn tenure (n/100 + 1 to n/100 + 10 flips), ignoring tabu_lambda and tabu_tenure, and a region move:
    the spins of the best state whose flips lose least, re-solved by that trajectory with the others fixed. The loop
    divides the budget between the moves by gain. On the array kernel without a start these two run alone, the
    trajectory starting again from a random state after 5n flips without a new lowest of its own (SPIN_RESTART) and
    taking a tabu flip that goes below its lowest (aspiration). With a CPU limit, dense problems of 64 to 2048
    spins with at least four neighbours each, signed byte couplings and integral fields of magnitude at most
    2**19 use exact integer gains, randomized ties and tabu tenures that carry across slices. Every other restart,
    if the trajectory's best and the run's best differ, keeps the spins on which they agree and randomizes the rest.

    The couplings are an array or a scipy.sparse matrix; the format does not change the run. run() picks
    the array kernel (one SIMD pass over a C-contiguous float64 array per step) or the sparse kernel (only
    the neighbours' fields updated, the next spin drawn from a tree of weight sums) by the number of nonzero
    couplings, or by memory when the array would take more than half of it. A seed gives different runs on
    the two kernels.

    With sizes, the problem is categorical: variable r takes a value x_r in 0 .. sizes[r] - 1. Each value
    other than 0 has a row and column of the couplings and an entry of the fields, variable by variable;
    the energy sums the fields of the values taken plus half the couplings between every two of them, and
    value 0 adds nothing. Couplings between two values of the same variable must be 0. Every step changes
    one variable's value; the tabu acts per variable, for tabu_tenure times the number of variables steps.
    Dead-end elimination first removes values that another value of the same variable dominates.
    from_one_hot() converts the one-hot form.

    With counts, variable r takes a value x_r in 0 .. q - 1, counts[v] variables at value v throughout,
    and the energy is
        sum over r of fields[r, x_r] + sum over r < s of couplings[r, s] * table[x_r, x_s]
    with couplings n x n, table q x q and fields n x q. Every step exchanges the values of two variables at
    different values, so the counts never change: k of n, balanced partitions, permutations (counts all 1).
    The tabu holds a variable's return to the value it left, for tabu_tenure times the mean number of steps
    between two moves of a variable at that value. With cpu_limit alone, a balanced cut into 4, 8 or 16
    blocks on a mesh-like graph can instead use weighted levels. The search allows slack on the way
    down, restores the counts and exchanges equal numbers of vertices around cycles of blocks.

    With labels, variable r takes any value x_r in 0 .. labels - 1, and the energy is
        sum over r < s of couplings[r, s] [x_r == x_s]  +  0.5 sum over values v of |sum over r at v of factors[r]|^2
    with factors n x f (default none): a low-rank coupling between every two variables at the same value, kept as one
    running sum per value and factor. Modularity is couplings -A and factors the degrees over sqrt(2m) (the energy is
    -m times the modularity, up to a constant). A move of r draws its value among its neighbours' values and one
    unused value, or with every value held one held by no neighbour, as does a variable alone at its value where a
    factor takes both signs (every value with labels at most LABEL_ALL). Two labels without factors use spins
    when a scan fits. Otherwise solved by levels in cycles (_run_labels), with at most one
    factor each ending in kicks (with one factor, shared with evolve steps, _Labels.tail). Labels above n
    are n: any number of values, as in correlation clustering (minimum-cost multicut: couplings minus the cut costs, no
    factors), where each cycle ends in chains on every two coupled values (LABEL_PAIRS).

    With order, the state is a sequence of the order items 0 .. order - 1, and cost prices it: an order x order integer
    array, cost[i, j] paid when item i comes before item j (the linear ordering problem; the diagonal is not read), or
    a class's pricer (_Order: flowshop(), bfsp(), flowtime(), wtardiness(), pmsetup(), rcmax(), hfs(), ocm(), fas() and
    binpack2d() build theirs). Each lane of the loop holds native walks on perm.c (insertion descent, kicks, folds with
    the run's best) whose class functions price insertions; the pricer gives the walks, their moves (imports named in
    its class's docstring) and the check of the best sequence against the search's cost. num_steps then counts the
    pricer's work, start (a sequence) is the run's first state and lane 0's first walk's, target (a cost: a bound or
    a goal) ends the run at the end of the slice that reaches it, and books, a dict when given, gets "spent", "log"
    ((work, cost) at each fall), "lanes" and "walks" (each walk's books). The array form is lop()'s search
    (cost = a.T); tabu_lambda and tabu_tenure are not read.

    With routes, the state is routes over the routes customers, and cost is a class's routing pricer (_Routes, _Top:
    route(), mdvrp(), hfvrp(), vrpb(), mtvrp(), ccvrp(), evrp(), pdptw(), carp(), top(), irp()'s days and lrp()'s
    depot sets build theirs): the kernel's pool, Split and moves (route.c and the class's own: route_pairs.c,
    route_arcs.c, route_prize.c, imports named in its class's docstring). Its plan gives the loop's moves (route()'s by
    default: restarts, the iterated local search, route elimination and the region move, _route_moves), lanes, budget
    and end; the loop (_drive) runs them, num_steps counting restarts, seed an integer or a Generator to draw from;
    returns the pricer's answer of the best (the routes; None where no pool holds one).

    With order and cycle, the state is a tour of the order cities, and cost is a class's tour pricer (_Cycle: tour(),
    atsp() (and nwfsp() through it), sop(), tsptw() and gtsp() make their plans: tour.c's walks, descents, kicks and
    folds, the asymmetric moves and region, sop.c's, tsptw.c's and the generalised tour's walks, imports named in each
    docstring); the plan's first state, moves, lanes and end run on the loop as with routes (seed an integer or a
    Generator, the class's setup stream); returns the best tour.

    With plan, cost is a class's _Plan. The loop runs its moves and lanes from the given first state under
    the plan's budget, target and clock. The seed may be an integer, a Generator or None. Returns the best
    state as the loop holds it and stores its cost in the plan's energy.

    With subset, the state is subset entries, 0/1 (a pricer may read them otherwise: mcs()'s map), and cost is a
    class's pricer (_Subset: kplex(), kdc(), qclique(), cds(), fvs(), dfvs(), mcs() and setpartition() build theirs;
    cover() and clique() a portfolio of resumable kernels, _KernelSubset): its native
    walk and moves (kplex.c, kdc.c, cds.c, fvs.c, dfvs.c, mcs.c, setpart.c; cover.c, arw.c, cover_region.c,
    wcover.c, clique.c's walk; imports named in its class's docstring), its first state and its check; lanes of its
    walks under the loop as with order; num_steps counts the pricer's work, target (a cost) ends the run once
    reached, books as with order. Returns the best state, None where the loop holds none (a first state without one,
    never bettered).

    With assign, the state is an assignment of assign entries (a value each, or a tuple of arrays: a period and a
    room each), and cost is a class's pricer (_Assign: timetable(), exams(), binpack() and cflp() build theirs): its
    walk (the annealing of timetabling.c, binpack.c's tabu search), its fold, extra moves per lane (binpack()'s LP
    tree), its first state (lane 0's first walk's, or the LP's dive); a first state at the target ends the run
    before the loop. num_steps counts the pricer's work; books as with order; returns the best assignment.

    Parameters:
        couplings (np.ndarray or scipy.sparse matrix): couplings[i, j] is the coupling between spins i and j.
        fields (np.ndarray, optional): External fields (n x q with counts). Defaults to None (zero).
        sizes (np.ndarray, optional): For categorical problems, the number of values of each variable.
        counts (np.ndarray, optional): For variables that exchange values, the number of variables at each value.
        table (np.ndarray, optional): With counts, the q x q symmetric table between the values.
        num_steps (int): The budget: steps in all, each flipping a spin or changing one variable's value, at least
            K * W per variable (one doubling of the scan). Supply num_steps, a positive cpu_limit, or both.
        seed (int): Seed for the random number generator.
        tabu_lambda (float): Tabu penalty on a just-flipped spin, in temperatures. Defaults to 3.0.
        tabu_tenure (float): How long a spin stays tabu, as a fraction of n flips; 0 turns the tabu off.
            Defaults to 0.25.
        start (np.ndarray, optional): A state to begin from, in the form run() returns (+-1 spins, or with counts
            the value of each variable). The scan begins from it (temperatures are still read from a random
            state), so the result is never above it in energy. Not taken with sizes; with order a sequence.
            Defaults to None: random.
        labels (int, optional): The number of values of every variable in the label form above (above n: n).
        factors (np.ndarray, optional): With labels, the n x f factors of the low-rank term, finite (as the couplings
            must be with labels). Defaults to None.
        cpu_limit (float): Seconds of process CPU, counted from the call, after which the run ends; 0: none. Defaults to 0.
        order (int, optional): The number of items of the sequence form above; takes cost, start, target and books
            alone.
        routes (int, optional): The number of customers of the routes form above; takes cost (and books) alone.
        subset (int, optional): The number of entries of the subset form above; takes cost, start, target and books.
        assign (int, optional): The number of entries of the assign form above; takes cost, target and books.
        cycle (bool): With order, the tour form above; takes cost alone. Defaults to False.
        plan (int, optional): The number of items (jobs, activities, teams, ...) of a class's hosted loop above; takes cost
            alone.
        cost (np.ndarray, _Order or _Routes, optional): With order, the pair costs or a class's pricer; with routes, a
            routing pricer.
        target (int, optional): With order, a cost that ends the run once reached.
        books (dict, optional): With order, the run's books; any form gets the call's record.
    Returns:
        The lowest-energy state found. Spins, categorical values and orders are arrays. A hosted solver
        returns its pricer's answer, which can be a tuple, a list of routes or None.
    Raises:
        ValueError: If input parameters are invalid.
    """

    t0 = _entry_t0()
    if sum(f is not None for f in (order, routes, subset, assign, plan)) > 1:
        raise ValueError("order, routes, subset, assign and plan are forms of their own: one at most")
    if routes is not None:
        if any(a is not None for a in (couplings, fields, sizes, counts, table, start, labels, factors, target)):
            raise ValueError("routes takes cost alone (books get the call's record)")
        if not hasattr(cost, "plan") or int(routes) != cost.nc:
            raise ValueError("routes takes a routing pricer (cost) of that many customers")
        return _run_plan(cost, num_steps, seed, cpu_limit, t0)
    if plan is not None:   # the class's plan on the loop (its moves, lanes and clock)
        if any(a is not None for a in (couplings, fields, sizes, counts, table, start, labels, factors, target)):
            raise ValueError("plan takes cost alone (books get the call's record)")
        if not isinstance(cost, _Plan) or int(plan) != cost.n:
            raise ValueError("plan takes a class's plan (cost) of that many items")
        return _run_plan(cost, num_steps, seed, cpu_limit, t0)
    if cycle and order is None:
        raise ValueError("cycle is taken with order")
    if cycle:   # a tour: the pricer's plan on the loop (tour.c's walks, descents and folds)
        if any(a is not None for a in (couplings, fields, sizes, counts, table, labels, factors, start, target)):
            raise ValueError("order with cycle takes cost alone (books get the call's record)")
        if not hasattr(cost, "plan") or int(order) != cost.n:
            raise ValueError("order with cycle takes a tour pricer (cost) of that many cities")
        return _run_plan(cost, num_steps, seed, cpu_limit, t0)
    if order is not None:
        if any(a is not None for a in (couplings, fields, sizes, counts, table, labels, factors)):
            raise ValueError("order takes cost, start, target and books alone")
        # the CPU limit counts from the entry call (an entry point's setup included)
        return _run_walks(_Order.of(order, cost), num_steps, seed, cpu_limit, None if target is None else int(target),
                          books, start, t0)
    if subset is not None:
        if any(a is not None for a in (couplings, fields, sizes, counts, table, labels, factors)):
            raise ValueError("subset takes cost, start, target and books alone")
        if not isinstance(cost, _Subset) or cost.n != int(subset):
            raise ValueError("subset takes a subset pricer (cost) of that many entries")
        return _run_walks(cost, num_steps, seed, cpu_limit, target, books, start, t0)
    if assign is not None:
        if any(a is not None for a in (couplings, fields, sizes, counts, table, labels, factors, start)):
            raise ValueError("assign takes cost, target and books alone")
        if not isinstance(cost, _Assign) or cost.n != int(assign):
            raise ValueError("assign takes an assignment pricer (cost) of that many entries")
        return _run_walks(cost, num_steps, seed, cpu_limit, target, books, None, t0)
    if cost is not None or target is not None:
        raise ValueError("cost and target are taken with order, routes, subset or assign")
    if couplings is None:
        raise ValueError("couplings are needed without order")
    if factors is not None and labels is None:
        raise ValueError("factors need labels")
    if table is not None and counts is None:
        raise ValueError("table needs counts")
    if labels is not None:
        if sizes is not None or counts is not None or fields is not None or start is not None:
            raise ValueError("labels takes no sizes, counts, fields or start")
        validate(couplings)
        from scipy.sparse import csr_matrix
        A = csr_matrix(couplings, dtype=np.float64)
        A.eliminate_zeros()
        A.sort_indices()
        n = A.shape[0]
        U = np.zeros((n, 0)) if factors is None else np.asarray(factors, dtype=np.float64).reshape(n, -1)
        if not (np.isfinite(A.data).all() and np.isfinite(U).all()):
            raise ValueError("labels takes finite couplings and factors")
        if int(labels) < 1:
            raise ValueError("labels must be at least 1")
        if num_steps < n:
            raise ValueError(f"num_steps must be at least one step per variable (minimum {n} for labels)")
        from .labels import _run_labels
        return _run_labels(A, U, min(int(labels), n), num_steps, seed, cpu_limit, t0)[0].astype(np.int64)
    original = (couplings, fields) if start is not None else None
    if counts is not None:
        if sizes is not None:
            raise ValueError("sizes and counts cannot both be given")
        if table is None:
            raise ValueError("counts needs table, the couplings between the values")
        validate(couplings)
        counts = np.asarray(counts, dtype=np.int64)
        original_table = table
        table = np.ascontiguousarray(table, dtype=np.float64)
        n, q = couplings.shape[0], len(counts)
        if np.any(counts < 0) or int(counts.sum()) != n:
            raise ValueError("counts must be non-negative and sum to the number of variables")
        if table.shape != (q, q) or not np.array_equal(table, table.T):
            raise ValueError("table must be a symmetric q x q matrix, q the length of counts")
        if fields is not None and np.shape(fields) != (n, q):
            raise ValueError("fields must be n x q with counts")
    else:
        validate(couplings, fields=fields)
        if sizes is None and couplings.shape[0] == 0:
            raise ValueError("at least one spin is required")
    sparse = hasattr(couplings, "tocsr")
    if sparse:
        couplings = couplings.tocsr().astype(np.float64)
        couplings.sum_duplicates()
        couplings.eliminate_zeros()
    if sizes is not None:
        sizes = np.asarray(sizes, dtype=np.int64)
        if np.any(sizes < 1) or int(np.sum(sizes - 1)) != couplings.shape[0]:
            raise ValueError("sizes must be positive, with one couplings row per value other than 0: sum(sizes - 1)")
        ends = np.cumsum(sizes - 1)
        if sparse:
            var = np.repeat(np.arange(len(sizes)), sizes - 1)   # variable of each row
            row, col = couplings.nonzero()
            within = bool(np.any(var[row] == var[col]))
        else:
            within = any(np.any(couplings[e - q + 1 : e, e - q + 1 : e]) for q, e in zip(sizes, ends) if q > 2)
        if within:
            raise ValueError("Couplings between values of the same variable must be zero")

    variables = len(sizes) if sizes is not None else couplings.shape[0]
    if K < 1 or W < 1:
        raise ValueError("K and W must be positive")
    if num_steps < K * W * variables:
        raise ValueError(f"num_steps must be at least {K * W} per variable, one doubling of the scan "
                         f"(minimum {K * W * variables} for {variables} variables)")
    if tabu_lambda < 0.0:
        raise ValueError("tabu_lambda must be non-negative")
    if tabu_tenure < 0.0:
        raise ValueError("tabu_tenure must be non-negative")
    if start is not None:
        if sizes is not None:
            raise ValueError("start is not taken with sizes")
        start = np.asarray(start)
        if start.shape != (couplings.shape[0],):
            raise ValueError("start must hold one value per variable")
        if counts is not None:
            if not np.array_equal(start, np.round(start)) or np.any(start < 0) or np.any(start >= q):
                raise ValueError("start must hold a value in 0 .. q - 1 for each variable")
            if not np.array_equal(np.bincount(start.astype(np.int64), minlength=q), counts):
                raise ValueError("start must hold counts[v] variables at each value v")
        elif not np.all((start == 1) | (start == -1)):
            raise ValueError("start must hold +1 or -1 for each spin")
    if counts is not None:
        from .counts import _swap_search, _swap_worse
        # Validate in the caller's coordinates, then build every workspace on the values that can occur.
        initial = start
        held = None
        if not counts.all():
            held = np.flatnonzero(counts)
            counts = counts[held]
            table = table[np.ix_(held, held)]
            if fields is not None:
                fields = np.asarray(fields)[:, held]
            if start is not None:
                start = np.searchsorted(held, start)
        fields = np.zeros((n, len(counts))) if fields is None else np.ascontiguousarray(fields, dtype=np.float64)
        x = _swap_search(couplings, fields, counts, table, num_steps, seed, tabu_lambda, tabu_tenure, start,
                         t0 + cpu_limit if cpu_limit else 0.0)
        if held is not None:
            x = held[x]
        if initial is not None and not np.array_equal(initial, x):
            initial = initial.astype(np.int64)
            if _swap_worse(*original, original_table, initial, x):
                return initial
        return x
    fields = np.zeros(couplings.shape[0]) if fields is None else np.ascontiguousarray(fields, dtype=np.float64)
    until = t0 + cpu_limit if cpu_limit else 0.0
    with _walks_until(until):
        if sizes is not None:
            from .cats import _run_categorical
            return _run_categorical(couplings, fields, sizes, num_steps, seed, tabu_lambda, tabu_tenure, until)
        from .spins import _run_spins
        form = _spin_form(couplings, len(fields))
        return _run_spins(form, fields, num_steps, seed, tabu_lambda, tabu_tenure, start, until, original)


def _run_unit(a):
    """run()'s unit of num_steps by its form: kernel work for a pricer's walks, restarts for routes, else steps."""
    if any(a.get(f) is not None for f in ("order", "subset", "assign")):
        return "work"
    return "restarts" if a.get("routes") is not None else "steps"


_run = run   # Internal calls share the enclosing solver’s budget and record.
run = _clocked(run, unit=_run_unit,
               meaning=lambda u: "one cost entry read or a unit of work counted by the supplied pricer" if u == "work" else None)


class _Walk:
    """A pricer of run()'s order and subset forms: a class's native walk uhps_<pre>_* (new: made by new; _slice, _best,
    _work, _take, _fold with fold "perm", _books, _free (free)); n the state's length, unit the walk's counted work in
    the loop's nominal second, keys its books' names (None: none kept). fold: each lane's second move, "perm" (perm.c's
    fold with the run's best, _perm_fold), a function (h, e, x, left) or None; take: lane 0 takes the run's best
    (uhps_<pre>_take), a function (h, x, e) or None; lanes: fresh walks open as lanes of the loop; deadline: perm.c's
    walks stop at the CPU limit (uhps_<clock>_deadline, clock "perm": perm.c's); first: the run's first state (e, x,
    work), None: lane 0's first walk's best, or a function of the walks made (lane 0's) giving it; settle: a first
    state at or below the target ends the run before the loop. moves(k, mv): lane k's moves, given its walks' (mv).
    state(x): the loop's best as the pricer reads it. check(state, e) sets result, what the class returns of the best.
    done: a function read with the CPU clock's end (a proof); fallback: with no first state and none found, lane 0's
    first walk's best is the result (else None); drive_books: books get the loop's own books whole (first, spent, log,
    moves, why, lanes). A lane whose new() is None holds the pricer's moves alone (moves(k, [])): kernels of a
    portfolio (cover()'s) beside or instead of walks."""
    keys = ("kicks", "folds", "fold_falls", "work")
    fold = None
    take = True
    lanes = True
    deadline = False
    clock = "perm"
    first = (np.inf, None, 0)
    opening_work = 0   # extra first-state work, or None to account for openings from the native totals
    tree = None
    settle = False
    fallback = True
    drive_books = False
    done = None
    result = None

    def close(self):
        """After the walks are freed: the pricer's own native state released."""

    def clocked(self, cpu_limit, t0):
        """The loop's unit, end and piece (_drive's): the CPU limit's from t0 (_clock), or a clock of the pricer's."""
        return _clock(self.unit, cpu_limit, t0)

    def moves(self, k, mv):
        # Only lane zero searches the tree. Keep the same slots and the walk's credit in later lanes.
        if self.tree is not None:
            tree = self.tree() if not k else _Move(lambda e, x, rng, left: (e, x, 0), cut=True, stalled=lambda: True, own=mv[0].own)
            mv.insert(self.tree_slot, tree)
        return mv

    def state(self, x):
        return np.ascontiguousarray(x, dtype=np.int32)

    def new(self, k, seed, num_steps, cpu_limit):
        """The walk of lane k (seed: the run's seed + k * 2^32), num_steps and cpu_limit the run's budget; a tuple of
        walks: the lane holds each one's moves, in turn."""
        raise NotImplementedError

    def renew(self, k):
        """_lane's renew for lane k's walks (stall, a fresh walk, free, unit), None: never renewed."""
        return None

    def best(self, h):
        """A walk's best: (cost, state)."""
        bx = np.empty(self.n, dtype=np.int32)
        return getattr(_lib, f"uhps_{self.pre}_best")(h, bx), bx

    def free(self, h):
        getattr(_lib, f"uhps_{self.pre}_free")(h)

    def load(self, h, x, e):
        """The start x, of cost e, put into lane 0's walk h: here taken where below the walk's own (uhps_<pre>_take)."""
        getattr(_lib, f"uhps_{self.pre}_take")(h, x, int(e))

    def cost(self, x):
        """The exact cost of a state."""
        raise NotImplementedError

    def valid(self, x):
        """Whether a state is one the walks may return (here: a permutation of the items)."""
        return sorted(x.tolist()) == list(range(self.n))

    def check(self, x, e):
        """Raises unless the best state (valid) costs the search's best e; result its cost."""
        self.result = self.cost(x)
        if self.result != int(e):
            raise RuntimeError(f"the best state's cost is {self.result}, the search's best {e}")


class _Order(_Walk):
    """A pricer of run()'s order form: a class's walk on perm.c (its fold by default, its CPU deadline)."""
    fold = "perm"
    deadline = True

    @staticmethod
    def of(order, cost):
        """run()'s cost as a pricer of `order` items: a pricer as given, an array as the linear ordering's (_LopOrder)."""
        if isinstance(cost, _Order):
            if cost.n != int(order):
                raise ValueError("order must be the pricer's number of items")
            return cost
        W = np.asarray(cost)
        if W.shape != (int(order), int(order)) or W.shape[0] < 2:
            raise ValueError("cost must be a pricer or an order x order array with order >= 2")
        from .ordering import _LopOrder
        return _LopOrder(W.T)


class _Subset(_Walk):
    """A pricer of run()'s subset form: a class's walk over a 0/1 state of n entries (its own moves; no fold, no take,
    no walk books by default); valid: entries 0 or 1."""
    keys = None
    take = None

    def valid(self, x):
        return bool(np.isin(x, (0, 1)).all())


class _Assign(_Walk):
    """A pricer of run()'s assign form: a class's walk over an assignment of n entries (a value each, or a tuple of
    arrays: timetabling's (period, room)), its state read as the walk gives it; no take, no fold by default."""
    take = None

    def state(self, x):
        return x

    def valid(self, x):
        return True


def _run_plan(p, num_steps, seed, cpu_limit, t0):
    """run()'s routes, cycle and plan forms on the pricer p: its plan (p.plan(num_steps, cpu_limit, t0, rng): the
    loop's moves, and its first state ((inf, None, 0) by default), budget (num_steps), target, unit, piece, end, carry,
    lanes, books (a dict the loop fills) and a route-kernel CPU deadline held over the loop where given), the loop
    (_drive) on them, then p.energy the best's cost and p.answer(state, rng) the best's answer. seed an integer, a
    Generator to draw from, or None (the moves draw from streams of their own)."""
    _check_cpu(cpu_limit)
    rng = seed if seed is None or isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    plan = p.plan(num_steps, cpu_limit, t0, rng)
    held = plan.get("deadline")
    if held is not None:
        _lib.uhps_route_deadline(held)
    try:
        loop = {k: v for k, v in plan.items() if k not in ("first", "moves", "budget", "deadline")}   # _drive's keywords
        p.energy, x = _drive(plan.get("first", (np.inf, None, 0)), plan["moves"], plan.get("budget", num_steps), rng, **loop)
    finally:
        if held is not None:
            _lib.uhps_route_deadline(0.0)
    return p.answer(x, rng)


class _Plan:
    """A pricer of run()'s plan form (and, as _Cycle, of the cycle form) whose plan its class has made: the loop's
    first state, moves, budget, target, unit, piece, end, lanes and books as given, on n items (jobs, activities, cities);
    the answer the best state as the loop holds it; energy its cost once run."""

    def __init__(self, n, plan):
        self.n, self.made, self.energy = n, plan, None

    def plan(self, num_steps, cpu_limit, t0, rng):
        return self.made

    def answer(self, x, rng):
        return x


def _planned(first, moves, budget, rng=None, **loop):
    """Drive an already prepared loop whose moves can own their random streams."""
    return _drive(first, moves, budget, rng, **loop)


def _built_walks(pre, n, keys, build, unit, num_steps, seed, cpu_limit, t0, *, target=0.0, end=None, size=0,
                 finish=None, take="replay", best=None, fold=None):
    """Walks that build and charge their own first state. build(k, seed) opens a lane. The first handle
    supplies the target and deadline where needed. finish(h, energy, state, initial) reads the live result."""
    c = _Walk()
    c.pre, c.n, c.keys, c.unit, c.take, c.fold = pre, n, keys, unit, take, fold
    c.first = lambda hs: (*c.best(hs[0]), int(getattr(_lib, f"uhps_{pre}_work")(hs[0])))
    c.new = lambda k, s, *_: build(k, s)
    if best is not None:
        c.best = best
    return _run_walks(c, num_steps, seed, cpu_limit, target, {}, None, t0, opening=contextlib.nullcontext(), end=end, size=size,
                      finish=finish or (lambda h, e, x, initial: x))


def _first_state(c, first, hs, before, target):
    """The run's first state (energy, state, work) once lane 0 is open (hs its walks; before, what was left of the
    native cap before it opened) from first, c.first or a start's: None, lane 0's first walk's best; a function of the
    walks, its result; a state of none, charged the native work the opening took. With a positive c.opening_work, that
    work is charged too, and lane 0's best becomes the first state where it is at the target."""
    if first is None:
        first = (*c.best(hs[0]), 0)
    elif callable(first):
        first = first(hs)
    elif first[1] is None:
        first = (*first[:2], first[2] + before - _lib.uhps_cap_get())
    if c.opening_work:
        first = (*first[:2], first[2] + c.opening_work)
        if first[1] is None and target is not None:
            e, x = c.best(hs[0])
            if e <= target:
                first = (e, x, first[2])
    return first


def _walks_log(c, hs, log, opened, size):
    """The books of a run of c's walks: the loop's (log) whole where c.drive_books; else its spent (the walks' work in
    all where c.opening_work is None, else the loop's, else opened, the first state's), its log and lanes, and with
    c.keys each walk's books (_walk_books, `size` int64s each)."""
    if c.drive_books:
        return log
    walks = None
    if c.keys is not None:
        walks = _walk_books(hs, getattr(_lib, f"uhps_{c.pre}_books"), c.keys, size)
        if c.opening_work is None:   # a CPU-only budget leaves the slice schedule independent of openings
            log["spent"] = sum(w["work"] for w in walks)
    return dict(spent=log.get("spent", opened), log=log.get("log", []), lanes=log.get("lanes"),
                **({} if walks is None else dict(walks=walks)))


def _run_walks(c, num_steps, seed, cpu_limit, target, books, start, t0, *, opening=None, end=None, size=0, finish=None):
    """run()'s order and subset forms on the pricer c: lane k the walks of c (c.new), each with c.fold as its second
    move, lane 0's first walk from start when given (the run's first state, else c.first), on the loop (_drive) under
    the CPU limit from t0; the best state checked (c.valid, c.check) and returned as int64, None where the loop holds
    none (a first state without one, never bettered). With finish, return the cost, decoded state and books."""
    _check_budget(num_steps, seed, cpu_limit)
    lib = lambda nm: getattr(_lib, f"uhps_{c.pre}_{nm}")
    hs, owns = [], []
    first = c.first
    if start is not None:
        start = np.ascontiguousarray(start, dtype=np.int32)
        if start.shape != (c.n,) or not c.valid(start):
            raise ValueError("start must be a state of the pricer's")
        first = (_exact(c.cost(start)), start, 0)
    take = lib("take") if c.take is True else c.take or None

    def lane(k):
        h = c.new(k, int(seed) + (int(k) << 32), num_steps, cpu_limit)
        h = () if h is None else h if isinstance(h, tuple) else (h,)   # None: a lane of the pricer's moves alone
        if k == 0 and start is not None:
            c.load(h[0], start, first[0])
        return c.moves(k, [m for g in h for m in _lane(c.pre, hs, owns, g, c.best,
                                                       _perm_fold(c.pre) if c.fold == "perm" else c.fold,
                                                       take if k == 0 else None, c.renew(k))])

    log = {} if books is not None else None
    deadline = getattr(_lib, f"uhps_{c.clock}_deadline")
    deadline(t0 + cpu_limit if c.deadline and cpu_limit > 0 else 0.0)   # the walks stop there
    try:
        try:
            with (opening or _opening(num_steps)) as refused:
                before = _lib.uhps_cap_get()
                moves = lane(0)
                if callable(target):
                    target = target(hs[0])
                first = _first_state(c, first, hs, before, target)
                cut = refused is not None and refused()
            e, x = first[:2]
            clocked = c.clocked(cpu_limit, t0)
            if end is not None:
                clocked["end"] = end
            if c.done is not None:   # the pricer's own end, read with the clock's
                end0 = clocked["end"]
                clocked["end"] = lambda: c.done() or end0()
            if c.settle and target is not None and e <= target:
                _report(first[2], why="target")
            elif cut:
                _report(first[2], why="num_steps")
            else:
                e, x = _drive(first, moves, int(num_steps), None, target=None if target is None else _exact(target),
                              books=log, lanes=lane if c.lanes else None, **clocked)
        finally:
            deadline(0.0)
        if books is not None:
            log = _walks_log(c, hs, log, first[2], size)
        if finish is not None:
            return e, finish(hs[0], e, x, first[1]), log
        if x is None and first[0] == np.inf and c.fallback:   # the budget spent in the first walk's start
            e, x = c.best(hs[0])
        if x is not None:
            x = c.state(x)
            if not c.valid(x):
                raise RuntimeError("the best state is not one of the pricer's")
            c.check(x, e)   # with the walks still held (a check may decode on one)
    finally:
        for g in hs:
            c.free(g)
        c.close()
    if books is not None:
        books.update(log)
    return x if x is None or isinstance(x, tuple) else x.astype(np.int64)


@contextlib.contextmanager
def _walks_until(until):
    """Within it, a slice of a spin or categorical walk that begins at or past the process CPU `until` (> 0) is not made:
    it returns the walk's state as it stands. The earlier of an enclosing run's and this one's holds."""
    outer = _CALL.walk_until
    if until:
        _CALL.walk_until = min(until, outer) if outer else until
    try:
        yield
    finally:
        _CALL.walk_until = outer


def _walk_over():
    """Whether the walks' slices have stopped (_walks_until)."""
    until = _CALL.walk_until
    return bool(until) and time.process_time() >= until


def _ends(until):
    """_solve's and _drive's end for a process CPU deadline (0: None, no end)."""
    return (lambda: time.process_time() >= until) if until else None


def _deadline(until, counted, step):
    """A run's end for _drive, its deadline as it starts and the deadline its pieces are cut for (_piece): until, a
    process CPU deadline (0: none), or a function until(work, step) of the run's counted work so far (counted()) and one
    exchange step's work giving the deadline, read again at each end; its attribute horizon, when set, the latest
    deadline it can give (else its first)."""
    if not callable(until):
        return _ends(until), until, until
    due = lambda: until(counted(), step)
    first = due()
    return (lambda: time.process_time() >= due()), first, getattr(until, "horizon", first)


def _sparse_is_faster(changed, size, spins):
    """Whether a sparse-kernel step (a fixed cost plus one exponential per changed weight) is faster than an
    array-kernel step (one pass over size candidates). changed: the weights a step changes on average. The
    constants come from timings of both kernels."""
    return changed < (size / 30 - 7 if spins else size / 9 - 20)


def _memory():
    """Bytes of memory of this machine."""
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def _use_sparse(changed, size, spins, stored):
    """Whether the sparse kernel runs: where its step is faster, unless the size x size float64 array would take
    more than half of the machine's memory; then where its couplings (stored bytes) take less."""
    array = 8 * size * size
    if 2 * array > _memory():
        return stored < array
    return _sparse_is_faster(changed, size, spins)


def _entries(couplings):
    """(row, column, value) of the nonzero couplings, row by row with ascending columns, from an array, a CSR matrix
    with sorted columns and no stored zeros, or entries (returned as given)."""
    if isinstance(couplings, tuple):
        return couplings
    if hasattr(couplings, "tocsr"):
        return np.repeat(np.arange(couplings.shape[0]), np.diff(couplings.indptr)), couplings.indices, couplings.data
    row, col = np.nonzero(couplings)
    return row, col, np.asarray(couplings[row, col], dtype=np.float64)


def _array(couplings, n):
    """The couplings as an n x n C-contiguous float64 array: an array of that kind is returned as given."""
    if isinstance(couplings, tuple):
        out = np.zeros((n, n))
        out[couplings[0], couplings[1]] = couplings[2]
        return out
    return couplings.toarray() if hasattr(couplings, "tocsr") else np.ascontiguousarray(couplings, dtype=np.float64)


def _count(couplings):
    """The number of nonzero couplings."""
    if isinstance(couplings, tuple):
        return len(couplings[2])
    return couplings.nnz if hasattr(couplings, "tocsr") else np.count_nonzero(couplings)


def _spin_form(couplings, n):
    """The couplings of n spins in the chosen kernel's form: a float64 array for the array kernel, or _entries() for
    the sparse kernel. Input is an array, a CSR matrix or entries; the result does not depend on the input format."""
    count = _count(couplings)
    if _use_sparse(count / n, n, True, 24 * count):   # 24 bytes per stored coupling
        return _entries(couplings)
    return _array(couplings, n)
