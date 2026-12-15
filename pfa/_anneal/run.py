"""Part of pfa.anneal (run): executed in pfa.anneal's namespace by anneal.py, not importable on its own."""
def run(
    couplings: np.ndarray,
    fields: np.ndarray | None = None,
    sizes: np.ndarray | None = None,
    counts: np.ndarray | None = None,
    table: np.ndarray | None = None,
    num_steps: int = 1000,
    seed: int = 42,
    tabu_lambda: float = 3.0,
    tabu_tenure: float = 0.25,
    start: np.ndarray | None = None,
    labels: int | None = None,
    factors: np.ndarray | None = None,
    cpu_limit: float = 0.0,
) -> np.ndarray:
    """
    Minimizes 0.5 * s @ couplings @ s + fields @ s over spins s = +-1 (or, with sizes or counts, the
    energies below) with PFA, a rejection-free annealer (see the README): every step flips one spin, chosen
    with probability proportional to exp(-beta * dE) by Gumbel-max sampling, while beta rises. For
    tabu_tenure * n flips after a spin flips, its dE is raised by tabu_lambda temperatures (a tabu).

    num_steps is the budget; the schedule is read from the problem. cpu_limit > 0 also ends the run after that many
    seconds of process CPU (read between restarts, the moves' calls, a walk's slices, and by levels' pace); such a run
    depends on the machine, and cpu_limit given alone runs num_steps unbounded. A scan from a random start cools
    K slices of W sweeps per doubling of beta, recording at each doubling the share of the coupling weight
    (sum of |J| and |h| per spin) on spins that still move; it ends STILL doublings after that share falls
    under a tenth. Each restart melts the best state (on the sparse spin kernel some only part way) and
    re-anneals over the scanned range, the slices shared among the doublings in proportion to the weight
    that froze in each; the rest of the budget buys restarts of the scan's cost. After each anneal the best
    state takes every cluster of spins that the anneal's lowest states have lower (clusters: the uncoupled
    groups of differing spins), and the spins that still differ are annealed as a problem of their own.
    On spin problems a cold move runs beside these: a best-flip trajectory at very high beta with a hard
    tabu of drawn tenure (n/100 + 1 to n/100 + 10 flips), ignoring tabu_lambda and tabu_tenure, and a region move:
    the spins of the best state whose flips lose least, re-solved by that trajectory with the others fixed. The loop
    divides the budget between the moves by gain.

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
    between two moves of a variable at that value.

    With labels, variable r takes any value x_r in 0 .. labels - 1, and the energy is
        sum over r < s of couplings[r, s] [x_r == x_s]  +  0.5 sum over values v of |sum over r at v of factors[r]|^2
    with factors n x f (default none): a low-rank coupling between every two variables at the same value, kept as one
    running sum per value and factor. Modularity is couplings -A and factors the degrees over sqrt(2m) (the energy is
    -m times the modularity, up to a constant). A move of r draws its value among its neighbours' values and one
    unused value, or with every value held one held by no neighbour (every value with labels at most LABEL_ALL). Solved by levels in cycles (_run_labels), with at most one
    factor each ending in kicks (with one factor, shared with evolve steps, _Labels.tail). Labels above n
    are n: any number of values, as in correlation clustering (minimum-cost multicut: couplings minus the cut costs, no
    factors), where each cycle ends in chains on every two coupled values (LABEL_PAIRS).

    Parameters:
        couplings (np.ndarray or scipy.sparse matrix): couplings[i, j] is the coupling between spins i and j.
        fields (np.ndarray, optional): External fields (n x q with counts). Defaults to None (zero).
        sizes (np.ndarray, optional): For categorical problems, the number of values of each variable.
        counts (np.ndarray, optional): For variables that exchange values, the number of variables at each value.
        table (np.ndarray, optional): With counts, the q x q symmetric table between the values.
        num_steps (int): The budget: steps in all, each flipping a spin or changing one variable's value, at least
            K * W per variable (one doubling of the scan). Defaults to 1000.
        seed (int): Seed for the random number generator.
        tabu_lambda (float): Tabu penalty on a just-flipped spin, in temperatures. Defaults to 3.0.
        tabu_tenure (float): How long a spin stays tabu, as a fraction of n flips; 0 turns the tabu off.
            Defaults to 0.25.
        start (np.ndarray, optional): A state to begin from, in the form run() returns (+-1 spins, or with counts
            the value of each variable). The scan begins from it (temperatures are still read from a random
            state), so the result is never above it in energy. Not taken with sizes. Defaults to None: random.
        labels (int, optional): The number of values of every variable in the label form above (above n: n).
        factors (np.ndarray, optional): With labels, the n x f factors of the low-rank term, finite (as the couplings
            must be with labels). Defaults to None.
        cpu_limit (float): Seconds of process CPU, counted from the call, after which the run ends; 0: none. Defaults to 0.
    Returns:
        np.ndarray: The lowest-energy state found: +-1 spins, or with sizes or counts the value of each variable.
    Raises:
        ValueError: If input parameters are invalid.
    """

    t0 = time.process_time()
    if not 0 <= cpu_limit < np.inf:
        raise ValueError("cpu_limit must be finite and >= 0")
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
            raise ValueError("num_steps must be at least one step per variable")
        return _run_labels(A, U, min(int(labels), n), num_steps, seed, cpu_limit, t0)[0].astype(np.int64)
    if counts is not None:
        if sizes is not None:
            raise ValueError("sizes and counts cannot both be given")
        if table is None:
            raise ValueError("counts needs table, the couplings between the values")
        validate(couplings)
        counts = np.asarray(counts, dtype=np.int64)
        table = np.ascontiguousarray(table, dtype=np.float64)
        n, q = couplings.shape[0], len(counts)
        if np.any(counts < 0) or int(counts.sum()) != n:
            raise ValueError("counts must be non-negative and sum to the number of variables")
        if table.shape != (q, q) or not np.array_equal(table, table.T):
            raise ValueError("table must be a symmetric q x q matrix, q the length of counts")
        if fields is not None and np.shape(fields) != (n, q):
            raise ValueError("fields must be n x q with counts")
    else:
        validate(couplings, fields)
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
    if num_steps < K * W * variables:
        raise ValueError(f"num_steps must be at least {K * W} per variable, one doubling of the scan")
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
        fields = np.zeros((n, q)) if fields is None else np.ascontiguousarray(fields, dtype=np.float64)
        return _run_swap(couplings, fields, counts, table, num_steps, seed, tabu_lambda, tabu_tenure, start,
                         t0 + cpu_limit if cpu_limit else 0.0)
    fields = np.zeros(couplings.shape[0]) if fields is None else np.ascontiguousarray(fields, dtype=np.float64)
    until = t0 + cpu_limit if cpu_limit else 0.0
    with _walks_until(until):
        if sizes is not None:
            return _run_categorical(couplings, fields, sizes, num_steps, seed, tabu_lambda, tabu_tenure, until)
        form = _spin_form(couplings, len(fields))
        return _run_spins(form, fields, num_steps, seed, tabu_lambda, tabu_tenure, start, until)


_WALK_UNTIL = [0.0]   # the process CPU at which the spin and categorical walks' slices stop (_walks_until); 0: never


@contextlib.contextmanager
def _walks_until(until):
    """Within it, a slice of a spin or categorical walk that begins at or past the process CPU `until` (> 0) is not made:
    it returns the walk's state as it stands. The earlier of an enclosing run's and this one's holds."""
    outer = _WALK_UNTIL[0]
    if until:
        _WALK_UNTIL[0] = min(until, outer) if outer else until
    try:
        yield
    finally:
        _WALK_UNTIL[0] = outer


def _walk_over():
    """Whether the walks' slices have stopped (_walks_until)."""
    return bool(_WALK_UNTIL[0]) and time.process_time() >= _WALK_UNTIL[0]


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
