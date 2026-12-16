"""Part of pfa.anneal (partition): executed in pfa.anneal's namespace by anneal.py, not importable on its own."""
HP_SLACK = 0.0          # the levels run with lmax raised by this share of the mean block weight, at least the heaviest vertex; the finest state is then brought under lmax
HP_T = 160              # coarsening stops at about max(HP_CMIN, HP_T k) vertices; a cluster weighs at most lmax k over that
HP_CMIN = 320           # (and a bisection of the coarsest coarsens on to about HP_CMIN vertices)
HP_SWEEPS = 6           # annealing sweeps per level (then greedy sweeps until one gains nothing)
HP_ISWEEPS = 100        # annealing sweeps per try at the coarsest level
HP_TRIES = 16           # annealed tries at the coarsest level of a fresh cycle (per bisection with HP_RB when no pool)
HP_PAIR = 1             # a coarsening pass joins a vertex to: 1, the best neighbour not yet clustered (a level halves at most); 2, that, else the best cluster; 0, the best of all;
                        # 3, the best of all, one not yet clustered on ties (KaHyPar's)
HP_RB = 1               # 1: the coarsest by recursive bisection when k is a power of two; 0: tries at k
HP_ISLACK = 0.1         # a try anneals with lmax raised by this share more, then is brought back under the levels' bound and descends by the cold move
HP_B0 = 0.5             # a level's anneal runs from beta HP_B0 to HP_B1, in units of the level's mean net weight
HP_B1 = 8.0
HP_KICK = 1.0           # a V-cycle's (or a fold's) coarsest state is annealed from this beta
HP_IDLE = 200           # each level's annealed state then descends by the cold move (best moves even at a loss, each vertex once a pass, undone after the lowest), a pass ending after this many moves without a lower cost; 0: not
HP_UNIT = 2e9           # counted work in the loop's nominal second
HP_RATE = 200           # nets above this many pins are not read when rating pairs, pricing neighbours or growing flow regions;
                        # vertices on more nets are not re-priced as neighbours (priced when drawn)
HP_FLOW = 2             # flow refinement of block pairs: 2 after every level (n-level: each level's splits), 1 at the finest, 0 none
HP_ALPHA = 16.0         # a flow region's first scale: each side up to what the other block may take under (1 + alpha eps) ceil(W / k)
HP_NLEVEL = 1           # 1: n-level uncoarsening (clusters split one at a time from the coarsest, a local search from the two halves
                        # after each split when either touches a cut net); 0: level by level, each annealed and descended
HP_PEN = 1              # 1: a pair's rating is divided by the product of the weights; 0: not
HP_CAP = 0.0            # > 0: a cluster weighs at most lmax / HP_CAP (also under lmax k over the coarsest's size)
HP_NIDLE = 20           # a split's local search ends after this many moves without a lower cost
HP_ROUNDS = 1           # flow rounds at the finest level, while one lowers the cost
HP_POOL = 4             # rounds of KaHyPar's flat starts per bisection of the coarsest (BFS, greedy growing by 3 scores, label propagation)


def hypart(pins, offsets, k: int, epsilon: float = 0.03, *, vertex_weights=None, net_weights=None, num_steps: int = 10**13,
           seed: int = 42, cpu_limit: float = 0.0, target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Hypergraph partitioning under the connectivity metric: net e holds the vertices pins[offsets[e]:offsets[e + 1]]
    (vertices 0 .. n - 1, n the largest pin + 1 or len(vertex_weights)); a partition into k blocks (2 <= k <= 64)
    costs the sum over nets of the net's weight times (the number of blocks its pins touch - 1), every block's weight at
    most (1 + epsilon) ceil(W / k), W the total vertex weight. Weights default to 1.
    The state is a block per vertex. Each net keeps a counter of its pins per block and the set of blocks it touches, so
    a vertex's gain to each block is read in O(its degree). A cycle coarsens by levels (each vertex, in a random order,
    pairs with the not yet clustered neighbour of the highest rating (HP_PAIR), the sum over shared nets of
    w(e) / (|e| - 1) over the weights' product; parallel nets merged) to about max(HP_CMIN, HP_T k) vertices (the first
    lane's first fresh cycle makes the input's Louvain communities, KaHyPar's community detection, given up past 15 % of the run's time; at k > 2 on its fresh cycles, once the levels
    reach 16 times that, the next pair only within one of them; made again free when they end above 4 times it; where k
    (1 - their modularity) is at most 0.64 and the input has at least 0.75 nets a vertex (below, Louvain weighs its arcs
    by degree, KaHyPar's hybrid), KaHyPar's coarsening, on every lane: within them from the finest until they stall,
    free from there when above 4 times it, a vertex joining the cluster of the highest rating, one not yet clustered on
    ties, the rating not divided; at k = 2 on an input of at least 0.75 nets a vertex the first fresh cycle makes both
    the plain levels and KaHyPar's coarsening, partitions both coarsest levels and goes on from the cheaper partition,
    the second cycle is fresh by the other coarsening (while the time left holds the first's), and later fresh cycles
    take the coarsening whose fresh cycles ended lower; at k = 2 and with KaHyPar's levels that stall above twice
    that go on, a vertex with no free neighbour joining its best cluster), partitions the coarsest by recursive
    bisection (HP_RB; each bisection by the same levels on to about HP_CMIN vertices, HP_POOL rounds there of KaHyPar's
    flat starts when the levels reached at most 2 HP_CMIN vertices: breadth-first search, greedy growing by the cost
    saved, the pins or the nets on the grown block, label propagation; otherwise and at k not a power of two HP_TRIES
    annealed tries; each brought back under its bound and descended by the cold move (a pool start's with each vertex's
    gain kept, KaHyPar's 2-way FM), then uncoarsened as below),
    then uncoarsens: with HP_NLEVEL the clusters of each level split one at a time, a local search from the two halves
    after each split (best moves even at a loss, each unit once, ending after HP_NIDLE moves without a lower cost, undone
    after the lowest); without, each finer level anneals the projection (HP_SWEEPS sweeps, every vertex offered its best
    move, then greedy sweeps), undoing the moves after the lowest feasible cost seen, and descends by the cold move
    (HP_IDLE: best moves even at a loss, each vertex once a pass, undone after the lowest). The levels run with slack
    (HP_SLACK, at least the heaviest vertex); the finest state is brought under the bound by the cheapest moves out
    of each overloaded block (a moved vertex's neighbours re-priced), then quenched. After each level (HP_FLOW) every
    pair of blocks sharing cut nets takes the most balanced minimum cut on a region around them (at k <= 8 a net of two
    or three pins is an arc pair or a triangle on its ends in the network, not Lawler's two nodes), the region
    shrinking (alpha halves) while none fits; when that keeps no split, the first region is pierced (HyperFlowCutter's
    piercing: nodes of the side that stays too heavy made terminals up to the excess, its own block's farthest from the
    cut first, the flow augmented on) until a cut fits or the flow reaches the current cut. A cycle that lowers
    the walk's best is followed by a V-cycle from it (clusters within its blocks, the coarsest annealed from beta HP_KICK), any
    other by a fresh cycle; a lane's second move folds its best with the run's best (clusters within the blocks of both, the coarsest from the better); fresh
    walks open as lanes of the loop. Connected components (vertices joined by nets) of at most the mean room a block has
    over the mean weight, the heaviest component excepted, are left out of the search, which partitions the rest under
    the same bound; each then goes whole, heaviest first, into the block with the most room (always open), at no cost.
    num_steps is the budget in counted work (no step past it but the first partition's: the cycle that meets it is
    dropped); cpu_limit > 0 also ends the run after that many seconds of process CPU from
    the call, read at slice ends and inside a cycle's searches (past it a cycle only brings its state under the bound);
    before it a cycle paces itself to the time left (each phase a share by its pins: fewer tries at the coarsest,
    shorter local searches and no flows on a level that runs behind its share).
    target: the run ends at the end of the slice in which the cost reaches it. Returns (cost, part).
    books, a dict when given, gets "spent", "log", "lanes" and "walks".
    """
    t0 = time.process_time()
    P = np.ascontiguousarray(np.asarray(pins), dtype=np.int64)
    O = np.ascontiguousarray(np.asarray(offsets), dtype=np.int64)
    if O.ndim != 1 or len(O) < 1 or O[0] != 0 or O[-1] != len(P) or np.any(np.diff(O) < 0) or (len(P) and P.min() < 0):
        raise ValueError("offsets must rise from 0 to len(pins) and pins be vertex indices >= 0")
    if not 2 <= int(k) <= 64 or not 0 <= epsilon < np.inf:
        raise ValueError("k must lie in 2 .. 64 and epsilon be finite and >= 0")
    if num_steps < 1 or not 0 <= cpu_limit < np.inf or not 0 <= int(seed) < 2**32:
        raise ValueError("num_steps must be at least 1, cpu_limit finite and >= 0, seed in 0 .. 2^32 - 1")
    n = int(P.max()) + 1 if len(P) else 0
    if vertex_weights is not None:
        n = max(n, len(vertex_weights))
    m = len(O) - 1
    vw = np.ones(n, dtype=np.int64) if vertex_weights is None else np.ascontiguousarray(vertex_weights, dtype=np.int64)
    ew = np.ones(m, dtype=np.int64) if net_weights is None else np.ascontiguousarray(net_weights, dtype=np.int64)
    if len(vw) != n or len(ew) != m or (n and vw.min() < 1) or (m and ew.min() < 1):
        raise ValueError("vertex_weights (n) and net_weights (m) must be positive integers")
    if n < k or len(P) >= 2**31:
        raise ValueError("need at least k vertices and fewer than 2^31 pins")
    # pins deduplicated within each net
    net = np.repeat(np.arange(m), np.diff(O))
    key = np.sort(net * np.int64(n) + P)   # sorted, not np.unique: several times faster
    key = key[np.diff(key, prepend=-1) != 0]
    net, P = key // n, key % n
    O = np.concatenate(([0], np.cumsum(np.bincount(net, minlength=m)))).astype(np.int64)
    W = int(vw.sum())
    lmax = int(np.floor((1 + epsilon) * -(-W // k)))
    if vw.max() > lmax:
        raise ValueError("a vertex weighs more than a block may")
    lslack = lmax + max(int(np.ceil(HP_SLACK * W / k)), int(vw.max()))   # at least one vertex's room, so that a move is open at exact balance
    lab = np.empty(n, dtype=np.int64)
    nc = _lib.pfa_hp_components(n, m, O, P, lab)
    cw = np.bincount(lab, weights=vw, minlength=nc).astype(np.int64)
    fill = cw <= (k * lmax - W) // k
    fill[cw.argmax()] = False
    if (~fill[lab]).sum() < k:
        fill[:] = False
    live = ~fill[lab]
    hn, hvw = int(live.sum()), np.ascontiguousarray(vw[live])
    on = live[P]
    hnets, hnet = np.unique(net[on], return_inverse=True)
    hm, hew = len(hnets), np.ascontiguousarray(ew[hnets])
    eptr = np.ascontiguousarray(np.concatenate(([0], np.cumsum(np.bincount(hnet, minlength=hm)))), dtype=np.int32)
    pin32 = np.ascontiguousarray((np.cumsum(live) - 1)[P[on]], dtype=np.int32)
    hs, owns = [], []

    def lane(j):   # a walk of seed + j * 2^32: its cycles and the fold
        h = _lib.pfa_hp_new(hn, hm, eptr, pin32, hvw, hew, int(k), lmax, lslack, int(seed) + (int(j) << 32), HP_SWEEPS,
                            HP_ISWEEPS, HP_TRIES, HP_T, HP_B0, HP_B1, HP_KICK, HP_IDLE, HP_ISLACK,
                            HP_RB, HP_PAIR, HP_CMIN)
        _lib.pfa_hp_set(h, int(HP_RATE), int(HP_FLOW), float(HP_ALPHA), int(HP_ROUNDS), int(HP_POOL), -(-W // k))
        _lib.pfa_hp_nlevel(h, int(HP_NLEVEL), int(HP_NIDLE), int(HP_PEN), float(HP_CAP), int(j == 0))
        if j:
            _lib.pfa_hp_follow(h, hs[0])
        _lib.pfa_hp_deadline(h, t0 + cpu_limit if cpu_limit > 0 else 0.0, int(j == 0))
        hs.append(h); owns.append(np.inf)
        i = len(hs) - 1

        def out(e, x, w0):
            bx = np.empty(hn, dtype=np.int32); b = _lib.pfa_hp_best(h, bx)
            b = np.inf if b >= 2**62 else float(b)
            owns[i] = min(owns[i], b)
            work = int(_lib.pfa_hp_work(h) - w0)
            return (b, bx, work) if b < e else (e, x, work)

        def walk(e, x, rng, left):
            w0 = _lib.pfa_hp_work(h)
            _lib.pfa_hp_slice(h, max(1, int(left)))
            return out(e, x, w0)

        def fold(e, x, rng, left):   # folds with the run's best until the slice is spent (or a turn does no work: past
            w0, left = _lib.pfa_hp_work(h), max(1, int(left))   # the deadline); V-cycles when there is none
            while _lib.pfa_hp_work(h) - w0 < left:
                w1 = _lib.pfa_hp_work(h)
                if x is None or not _lib.pfa_hp_fold(h, np.ascontiguousarray(x, dtype=np.int32), int(min(e, 2**62))):
                    _lib.pfa_hp_slice(h, left - (_lib.pfa_hp_work(h) - w0))
                if _lib.pfa_hp_work(h) == w1:
                    break
            return out(e, x, w0)

        def take(e, x, rng):
            if x is None:
                return False, 0
            t = _lib.pfa_hp_take(h, np.ascontiguousarray(x, dtype=np.int32), int(e))
            if t:
                owns[i] = min(owns[i], float(e))
            return bool(t), 0

        return [_Move(walk, take=take if j == 0 else None, cut=True, own=lambda: owns[i]),
                _Move(fold, cut=True, own=lambda: owns[i])]

    log = {}
    try:
        e, x = _planned((np.inf, None, 0), lane(0), int(num_steps), None, target=None if target is None else float(target),
                      books=log, lanes=lane, **_clock(HP_UNIT, cpu_limit, t0))
        walks = []
        for g in hs:
            b6 = np.zeros(8, dtype=np.int64); _lib.pfa_hp_books(g, b6)
            walks.append(dict(cycles=int(b6[0]), vcycles=int(b6[1]), vcycle_falls=int(b6[2]), folds=int(b6[3]),
                              fold_falls=int(b6[4]), work=int(b6[5]), flows=int(b6[6]), flow_falls=int(b6[7])))
    finally:
        for g in hs:
            _lib.pfa_hp_free(g)
    if x is None:
        raise RuntimeError("no partition within the balance bound was found")
    part = np.zeros(n, dtype=np.int64)
    part[live] = x
    bw = np.bincount(part[live], weights=hvw, minlength=k)
    to = np.zeros(nc, dtype=np.int64)
    for c in np.flatnonzero(fill)[np.argsort(-cw[fill], kind="stable")]:
        to[c] = bw.argmin(); bw[to[c]] += cw[c]
    part[~live] = to[lab[~live]]
    if part.min() < 0 or part.max() >= k or bw.max() > lmax:
        raise RuntimeError("the best partition breaks the balance bound")
    pb = part[P]
    first = np.sort(net * np.int64(k) + pb)
    lam = np.bincount(first[np.diff(first, prepend=-1) != 0] // k, minlength=m)
    cost = int((ew * np.maximum(lam - 1, 0)).sum())
    if cost != int(e):
        raise RuntimeError(f"the best partition's cost is {cost}, the search's best {int(e)}")
    if books is not None:
        books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"), walks=walks)
    return cost, part


BIN_TMIN = 10           # the tabu tenure: BIN_TMIN + U[0, BIN_TRANGE + the items scanned) iterations
BIN_TRANGE = 20
BIN_MOVES = 63          # 1 shift an item, 2 swap two items, 4 swap a pair of an overflowing bin for one item; 8 ties broken by the
                        # largest gain in squared fills; 16 one overflowing bin drawn per iteration; 32 the two-bin region move
BIN_PACK = 10           # the partial packing (odd lanes): tabu iterations between packs of every bin against the trash
BIN_WEIGH = 1           # the partial search's item weights: 0 the sizes; 1 raised by BIN_RISE as an item enters the trash;
BIN_RISE = 100          # 2 raised by BIN_RISE each iteration it stays there
BIN_DIVE_TRY = 3        # the dive: patterns tried in turn at a step, the LP's most used first
BIN_CG = 20000          # the most pricing rounds of the LP's column generation and dive
BIN_LP_CPU = 0.5        # with cpu_limit: the root LP ends by this share of it, and its dive unless the root was solved
BIN_LP_UNIT = 2e10      # the LP's counted work (dictionary entries pivoted, knapsack cells) in a nominal second: about
                        # ten CPU seconds (2e9 a second), so the tree's slices run ten times their nominal length
BIN_LP_CALL = 30000     # the work counted for each pivot or knapsack call besides its entries
BIN_COVER = 0.1         # with cpu_limit: binpack()'s share of it for the root LP's optimum and _bin_cover
BIN_ENUM = 20000        # _bin_cover: the most patterns enumerated
BIN_ENUM_NODES = 10**5  # _bin_cover: the most steps of each of its searches
BIN_LP_STEEP = 256      # the LP and its dive with this many sizes or more, or sizes filling whole bins exactly
                        # (their sum a multiple of the capacity): dual steepest edge and the smoothed pricing
BIN_LP_SMOOTH = 0.8     # the pricing's prices: this share those of the best Farley bound, the rest the LP's (Wentges)
BIN_LP_MORE = 5         # with the smoothing: the most patterns a pricing round adds besides the smoothed one
BIN_LP_CHUNK = 64       # the simplex's pivots between reads of the clock
BIN_UNIT = 5e8          # counted work (move evaluations) in the loop's nominal second (about a second)
BIN_WALK_FIRST = 1 / 64  # with the LP tree: the first walk's share of a nominal second, run before the loop


CE_TWINS = 1    # 1: vertices with the same closed neighbourhood (critical cliques) are one variable, its size the factor; 0: not


def cluster_edit(edges, n: int, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0) -> tuple[int, np.ndarray]:
    """
    Cluster editing: the fewest edges added or deleted that turn the graph (vertices 0 .. n - 1, edges a list of pairs)
    into disjoint cliques; a clustering costs the edges between its clusters plus the non-edges within them.
    It is correlation clustering with weights +-1, solved by run()'s label form (_run_labels, labels above n): each
    variable takes a cluster, an edge couples its ends by -2 and every two variables at the same value pay 1 through one
    factor of 1 each (0.5 sum over values of the count squared, held as a running sum), so the dense non-edges cost
    nothing to store. With CE_TWINS each critical clique (vertices with the same closed neighbourhood, which an optimal
    clustering keeps together) is first one variable whose factor is its size, the coupling between two -2 times the
    product of their sizes; the classes keep the order of their first vertices. The factor and couplings are
    integral, so moves tie (_Labels.ties): each lane starts from a plateau walk (from singletons, each vertex in index
    order to its best cluster with ties drawn at random, sweep by sweep while that lowers the edits, LABEL_PLATEAU_MAX
    sweeps at most; KaPoCE's label propagation, an import) and its later cycles anneal every level; as with any one
    factor, each cycle ends in LABEL_KICKS kicks per variable (a variable and up to 3 neighbours at its value moved to a
    neighbour's value or a new one, repaired at zero temperature from the moved and their neighbours, the moved held off
    their old values, undone if the energy rose) shared by slices with evolve steps (a mutation of a share of the whole
    state, then a plateau walk; KaPoCE's evolutionary step, an import) and swaps (each vertex in turn into its best
    other neighbouring cluster of at most LABEL_SWAP_MOST, that cluster's other vertices then each to its best other
    cluster where that is not worse, kept if not worse in all; KaPoCE's node swapper, an import), each slice to the
    move that fell fastest per second, for as many steps as the cycle took before them (on the lane holding the best,
    on past that while its slices keep falling and the fastest move falls faster per CPU second than whole cycles from
    a lane's state did), cut by the budget.
    num_steps is the budget in the label kernel's steps; cpu_limit > 0 also ends the run at that many seconds of process
    CPU from the call: no cycle starts that would end past it, and its rest goes to that tail on the best state. Returns
    (edits, cluster of each vertex).
    """
    t0 = time.process_time()
    n = int(n)
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if n < 1 or (len(E) and (E.min() < 0 or E.max() >= n or np.any(E[:, 0] == E[:, 1]))):
        raise ValueError("n must be at least 1 and edges pairs of distinct vertices in 0 .. n - 1")
    if num_steps < n or not 0 <= cpu_limit < np.inf:
        raise ValueError("num_steps must be at least one step per vertex, cpu_limit finite and >= 0")
    from scipy.sparse import csr_matrix
    key = np.sort(np.minimum(E[:, 0], E[:, 1]) * n + np.maximum(E[:, 0], E[:, 1]), kind="stable")
    key = key[np.diff(key, prepend=-1) != 0]
    E = np.stack([key // n, key % n], axis=1)
    G = csr_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n))
    if CE_TWINS:   # a vertex's class: its closed neighbourhood and its degree, hashed by sums of random 64-bit keys
        key = np.random.default_rng(0).integers(0, 2**63, n, dtype=np.uint64)
        deg = np.diff(G.indptr)
        h = np.add.reduceat(np.r_[key[G.indices], np.uint64(0)], np.minimum(G.indptr[:-1], len(G.indices)))
        h = np.where(deg > 0, h, np.uint64(0)) + key + deg.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        _, first, cls = np.unique(h, return_index=True, return_inverse=True)
        cls = np.argsort(np.argsort(first))[cls.ravel()]   # classes in the order of their first vertex
    else:
        cls = np.arange(n)
    k = int(cls.max()) + 1
    size = np.bincount(cls, minlength=k).astype(np.float64)
    P = csr_matrix((np.ones(n), (np.arange(n), cls)), shape=(n, k))
    A = (P.T @ G @ P).tocsr()
    A.setdiag(0.0)
    A.eliminate_zeros()
    A.data[:] = -2.0 * size[np.repeat(np.arange(k), np.diff(A.indptr))] * size[A.indices]
    A.sort_indices()
    left = cpu_limit and max(1e-3, cpu_limit - (time.process_time() - t0))   # the limit counts the setup above
    x, _ = _run_labels(A, size[:, None], k, max(num_steps, k), seed, left)
    used = np.zeros(k, dtype=bool)
    used[x] = True
    part = (np.cumsum(used) - 1)[np.asarray(x)[cls]]   # clusters numbered in the order of their values
    within = int(np.count_nonzero(part[E[:, 0]] == part[E[:, 1]])) if len(E) else 0
    c = np.bincount(part).astype(np.int64)
    return len(E) - within + int((c * (c - 1) // 2).sum()) - within, part
