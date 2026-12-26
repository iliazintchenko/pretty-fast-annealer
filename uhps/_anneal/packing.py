"""Packing and cutting stock."""
import bisect
import heapq
import math
import time

import numpy as np

from .bindings import _lib
from .choice import _check_choices
from .loop import _Phase, _check_budget, _clocked, _cpu_end, _end, _entry_t0, _fold_slice, _report, _tree_move
from .run import _Assign, _Order, _planned, _run

BP2_TP = 1.0            # the acceptance's temperature: BP2_TP x the mean item area
BP2_UNIT = 3e7          # counted work (free rectangles read, items decoded) in the loop's nominal second
BP2_FF = 0.0            # oriented: the skyline decode, the order's first BP2_FF x n items placed in turn
BP2_SKY_N = 2000        # the skyline decode up to this many items (its decode costs about n^2 times the positions)
BP2_SHOT = 2            # the skyline decode: the bound tried first (the goal) where the first packing is this near


def _bp2_grid(w, h, W, H, lb):
    """A grid or one strip per bin attaining the area bound, with rotations allowed."""
    short, long = np.minimum(w, h), np.maximum(w, h)
    a, b = int(short.max()), int(long.max())
    for dx, dy in ((a, b), (b, a)):
        cols = W // dx
        cells = cols * (H // dy)
        if cells * lb >= len(w):
            bins, pos = np.divmod(np.arange(len(w)), cells)
            turn = w > h if dx <= dy else w < h
            return np.column_stack((bins, pos % cols * dx, pos // cols * dy, turn))
    # Minimize each item's span along the strip even if it already fits unturned.
    # First fit can then combine items of different sizes in each bin.
    for axis, length, breadth, side in ((1, W, H, w), (2, H, W, h)):
        span = np.where(long <= breadth, short, long)
        if span.sum() > lb * length:
            continue
        if lb > 1 and not np.any((span != side) & (w <= W) & (h <= H)):
            continue   # the ordinary decoder already tries these orientations
        bins = np.full(len(w), -1, dtype=np.int32)
        order = np.argsort(-span, kind="stable").astype(np.int32)
        load = np.empty_like(bins)
        if _lib.uhps_bin_fill(len(w), span, length, order, bins, load) == lb:
            pl = np.zeros((len(w), 4), dtype=np.int64)
            pl[:, 0], pl[:, 3] = bins, span != side
            for i in reversed(range(len(w))):
                load[bins[i]] -= span[i]
                pl[i, axis] = load[bins[i]]
            return pl


def _bp2_columns(w, h, W, H, goals, steps, seed, seconds):
    """Pack the projections of rectangles spanning more than half a bin, then fill the gaps above them."""
    n = len(w)
    for axis, goal in enumerate(goals):
        if axis:
            w, h, W, H = h, w, H, W
        tall = h > H // 2
        if goal < max(goals) or n - tall.sum() > goal or goal * W >= 2**31:
            continue
        w, h = w.tolist(), h.tolist()
        cols = sorted(np.flatnonzero(tall).tolist(), key=w.__getitem__, reverse=True)
        rest = sorted(np.flatnonzero(~tall).tolist(), key=h.__getitem__, reverse=True)
        pair = {}
        # Where no two compatible columns fit side by side, join a wide item
        # to the widest one it can top. Only the overhang costs extra width.
        for j in rest:
            ok = [i for i in cols if i not in pair and h[i] + h[j] <= H]
            if ok and w[j] > w[ok[0]] and (len(ok) == 1 or w[ok[-1]] + w[ok[-2]] > W):
                pair[ok[0]] = j
        width = {i: w[pair.get(i, i)] for i in cols}
        if sum(width.values()) > goal * W:
            return None, n * n
        b = {}
        k, where = binpack(list(width.values()), W, seed=seed, books=b, num_steps=steps, cpu_limit=seconds)
        work = b["spent"] + n * n
        if k != goal:
            return None, work
        groups = [[] for _ in range(k)]
        for i, g in zip(cols, where):
            groups[g].append(i)
        pl = np.zeros((n, 4), dtype=np.int64)
        height = {i: h[i] + (h[pair[i]] if i in pair else 0) for i in cols}
        for g, items in enumerate(groups):
            x = 0
            for i in sorted(items, key=height.__getitem__, reverse=True):
                pl[i, :2] = g, x
                if i in pair:
                    pl[pair[i], :3] = g, x, h[i]
                x += width[i]
        # Heights decrease to the right. Place at most one free item in
        # each upper right corner, choosing the tightest horizontal fit.
        free = set(range(k))
        for j in sorted(set(rest) - set(pair.values()), key=lambda i: (-w[i] * h[i], i)):
            gaps = ((W - sum(width[i] for i in groups[g] if height[i] + h[j] > H), g) for g in free)
            g = min((v for v in gaps if v[0] >= w[j]), default=(0, -1))[1]
            if g < 0:
                return None, work
            pl[j, :3] = g, W - w[j], H - h[j]
            free.remove(g)
        if axis:
            pl[:, [1, 2]] = pl[:, [2, 1]]
        return (k, pl), work
    return None, 0


@_clocked
def binpack2d(widths, heights, W, H, *, rotation: bool = False, num_steps: int | None = None, seed: int = 42,
              cpu_limit: float = 0.0, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Two-dimensional bin packing: n rectangles widths[i] x heights[i] (positive integers) into the fewest W x H bins,
    no overlap, sides parallel to the bin's; with rotation an item may be turned by 90 degrees. A grid
    or one strip per bin attaining the area bound settles a rotatable packing immediately.
    Bin packing's partial form on an order: K bins, the items left out costing their weight times their area. Each
    kick takes out one item (half the time one left out) and tries drawn positions for it. Every eighth kick raises
    the weights of the items left out by one. Oriented, up to BP2_SKY_N items: the order decoded by the
    sequence pack: on the bins' skylines, the first BP2_FF x n items in turn at
    their best positions, then repeatedly the best pair of a remaining item and a position (by the position holding
    no other item, the waste left, the sides touching); the first packing the fewest bins from the bound whose
    decode of the items by decreasing area leaves nothing out; the forced pack on the walk's best order
    decoded with three shares in turn (BP2_FF 0, 1/2, 1), at each K and then as often as the moves' work
    allows: every bin and pair of bins with every item left out repacked into those bins by a tabu repack, taken when
    less is left out. When projection gives a stronger bound, binpack() can first pack columns of tall items
    or rows of wide ones. At the one-bin bound the largest item is also tried last. The first force can start in
    longest-side order. Small squeezes first try direct assignment and separating overlaps by moving items right
    or up. A stalled repair can raise the weights of omitted items locally once. K first the bound
    (the goal) where the first packing is at most BP2_SHOT bins above it.
    Else: the items placed in the order each at the lowest, then leftmost, corner of a free rectangle of the first
    bin that holds it (the bin's maximal free rectangles), the first packing by decreasing height in as many bins as
    needed. A packing found is kept and K drops by one. A lane whose packing takes more bins than the run's best
    takes the run's count (K one below it, its weights reset) and goes on from its own order. The run ends at the
    bound (area, also both projections without rotation and the count of items over half the bin in both sides
    for the skyline decode), num_steps of counted work over all lanes, or cpu_limit seconds of process CPU. Returns
    (bins, placement): placement one row per item (bin, x, y, turned), (x, y) its lower left corner, checked for
    overlap and bounds. books gets "spent", "log", "lanes", "walks".
    """
    w, h = np.asarray(widths), np.asarray(heights)
    if w.ndim != 1 or w.shape != h.shape or len(w) < 1 or w.dtype.kind not in "iu" or h.dtype.kind not in "iu":
        raise ValueError("widths and heights: one positive integer each per item")
    if not (int(W) > 0 and int(H) > 0) or (w <= 0).any() or (h <= 0).any() or int(W) * int(H) >= 2**31:
        raise ValueError("sizes must be positive and W H below 2^31")
    fits = ((w <= W) & (h <= H)) | (bool(rotation) & (h <= W) & (w <= H))
    if not fits.all():
        raise ValueError(f"item {int(np.flatnonzero(~fits)[0])} fits in no bin")
    _check_budget(num_steps, seed, cpu_limit)
    n = len(w)
    wi, hi = np.ascontiguousarray(w, dtype=np.int32), np.ascontiguousarray(h, dtype=np.int32)
    lb = max(1, -(-int((w.astype(np.int64) * h).sum()) // (int(W) * int(H))))
    ffr = -1.0 if rotation or n > BP2_SKY_N else BP2_FF
    if not rotation:
        # Tall items overlap in height, so their widths must fit side by side. Likewise for wide items.
        tall, wide = hi > int(H) // 2, wi > int(W) // 2
        goals = -(-int(wi[tall].sum()) // int(W)), -(-int(hi[wide].sum()) // int(H))
        if ffr >= 0:
            lb = max(lb, int((wide & tall).sum()))
        columns = max(goals) > lb
        lb = max(lb, *goals)
    c = _Bp2Order(wi, hi, int(W), int(H), int(bool(rotation)), lb, ffr)
    exact = None
    if rotation:
        grid = _bp2_grid(wi, hi, int(W), int(H), lb)
        if grid is not None:
            exact = lb, grid
    elif columns and ffr >= 0 and num_steps >= 20 * n * n and (not cpu_limit or cpu_limit >= 1):
        exact, c.setup = _bp2_columns(wi, hi, int(W), int(H), goals, int(num_steps) // 10, seed, cpu_limit / 10)
    if exact is None:
        _run(order=n, cost=c, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit, target=lb, books=books)
        bins, pl = c.result
    else:
        bins, pl = exact
        if books is not None:
            books.update(spent=c.setup, log=[], walks=[], lanes=None)
        _report(c.setup, why="target")
    _bp2_check(pl, w.astype(np.int64), h.astype(np.int64), int(W), int(H), bool(rotation))
    _report(proven=exact is not None or bins == lb)
    return bins, pl


class _Bp2Order(_Order):
    """binpack2d()'s pricer (run()'s order form): binpack2d.c's walk, an order decoded into K bins; the cost
    K, falling at each packing found. Its state the best packing's order, then its placement (4 n: bin, x, y, turned
    per item). Its second move the join (uhps_bp2_join), no take; with the skyline decode the walks read the CPU limit."""
    pre, take = "bp2", None
    setup = 0

    def __init__(self, wi, hi, W, H, rot, lb, ffr):
        self.unit = BP2_UNIT
        self.n, self.wi, self.hi, self.W, self.H, self.rot, self.lb = len(wi), wi, hi, W, H, rot, lb
        self.ffr, self.deadline = ffr, ffr >= 0
        if ffr >= 0:
            self.first, self.settle = self._opening, True
        self.fold = _fold_slice(self.pre, lambda h, x, e, left: _lib.uhps_bp2_join(h, x, int(e)),
                                repeat=False, stop_at_refusal=False)

    def _opening(self, hs):
        """End at a proven first packing before starting the move loop."""
        k, x = self.best(hs[0])
        return (k, x, self.setup) if k == self.lb else (np.inf, None, self.setup)

    def new(self, k, seed, num_steps, cpu_limit):   # lanes after the first from a random order
        return _lib.uhps_bp2_new(self.n, self.wi, self.hi, self.W, self.H, self.rot, self.lb, seed, BP2_TP, int(k > 0),
                                self.ffr, BP2_SHOT)

    def best(self, h):
        bx = np.empty(5 * self.n, dtype=np.int32)
        return _lib.uhps_bp2_best(h, bx), bx

    def valid(self, x):
        return len(x) == 5 * self.n and sorted(x[:self.n].tolist()) == list(range(self.n))

    def check(self, x, e):   # the placement fills its e bins, nothing left out
        pl = np.asarray(x[self.n:]).reshape(self.n, 4).astype(np.int64)
        if pl[:, 0].min() < 0 or len(np.unique(pl[:, 0])) != int(e) or pl[:, 0].max() + 1 != int(e):
            raise RuntimeError("the best placement does not fill its bins")
        self.result = int(e), pl


def _bp2_check(pl, w, h, W, H, rotation):
    """every item inside its bin and no two items of a bin overlapping"""
    _check_choices(pl[:, 3], len(w), 1 + int(rotation))
    ww, hh = np.where(pl[:, 3] == 1, h, w), np.where(pl[:, 3] == 1, w, h)
    x0, y0, x1, y1 = pl[:, 1], pl[:, 2], pl[:, 1] + ww, pl[:, 2] + hh
    if (x0 < 0).any() or (y0 < 0).any() or (x1 > W).any() or (y1 > H).any():
        raise RuntimeError("an item outside its bin")
    # a sweep over x per bin: the items an x crosses hold disjoint y intervals, kept sorted by their lower ends, so an
    # item entering overlaps one of them only if it overlaps the one below or above its lower end (an item leaving at
    # an x leaves before those entering there: touching sides do not overlap)
    n = len(pl)
    ev = np.concatenate([np.stack([pl[:, 0], x1, np.zeros(n, dtype=np.int64), np.arange(n)], 1),
                         np.stack([pl[:, 0], x0, np.ones(n, dtype=np.int64), np.arange(n)], 1)])
    ev = ev[np.lexsort((ev[:, 3], ev[:, 2], ev[:, 1], ev[:, 0]))]
    lows, ids, cur = [], [], None
    for b, _, enter, i in ev.tolist():
        if b != cur:
            lows, ids, cur = [], [], b
        k = bisect.bisect_left(lows, (int(y0[i]), i))
        if not enter:
            del lows[k], ids[k]
            continue
        if (k > 0 and y1[ids[k - 1]] > y0[i]) or (k < len(lows) and lows[k][0] < y1[i]):
            raise RuntimeError(f"two items overlap in bin {int(b)}")
        lows.insert(k, (int(y0[i]), i)); ids.insert(k, i)


BIN_TMIN = 10           # the tabu tenure: BIN_TMIN + U[0, BIN_TRANGE + the items scanned) iterations
BIN_TRANGE = 20
BIN_PACK = 10           # the partial packing (odd lanes): tabu iterations between packs of every bin against the trash
BIN_RISE = 100          # the partial search's item weights: the sizes, raised by BIN_RISE as an item enters the trash
BIN_DIVE_TRY = 3        # the dive: patterns tried in turn at a step, the LP's most used first
BIN_CG = 20000          # the most pricing rounds of the LP's column generation and dive
BIN_LP_CPU = 0.5        # with cpu_limit: the root LP ends by this share of it, and its dive unless the root was solved
BIN_LP_UNIT = 2e10      # the LP's counted work (dictionary entries pivoted, knapsack cells) in a nominal second: about
                        # ten CPU seconds (2e9 a second), so the tree's slices run ten times their nominal length
BIN_LP_CALL = 30000     # the work counted for each pivot or knapsack call besides its entries
BIN_LP_CELLS = 5e7      # cell budget for pricing and for the dictionary with its saved root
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
BIN_RF = 0.95          # with cpu_limit, first fit decreasing above the bound: the relax-and-fix's share of it
BIN_RF_UNIT = 1e8      # the relax-and-fix's work (pivots x sizes, pricing cells) in the loop's nominal second
BIN_RF_CELLS = 7e7     # cell budget for relax-and-fix pricing and for its rounding by bin
RF_MF = 400.0          # _BinRF: a pattern's cost in the LP
RF_COLS = 1000         # _BinRF: the most patterns a pricing round adds
RF_MERGES = 256        # _BinRF: the most merged sizes in use at once (its tree's depth in merges)
RF_EVERY = 10          # _BinRF: a relax-and-fix block at every this many merges made
RF_PATIENCE = 32       # _BinRF: its work ends at this many times the root's
RF_IPM = 20            # _BinRF: an interior point iteration's work in simplex pivots
RF_CUTS = 20           # _BinRF: the most subset-row cuts a round adds
RF_ROUNDS = 10         # _BinRF: the most rounds of cuts at a node
RF_IDLE = 100          # _BinRF: a cut is dropped after this many LPs at price 0


def _capacity_bound(w, C, prefix):
    """Sorted positive demands and prefix counts or durations. At most C // w[i] of the suffix fit at once."""
    return int(-((prefix[:-1] - prefix[-1]) // (C // w)).min(initial=0))


def _bin_bound(w, C, d=None):
    """The L2 lower bound. Items above C - a need a bin each. The remaining items of size at least
    a need at least their total size in bins, and at least one bin per item above C/2. Only a = 0 and
    item sizes up to C/2 need testing. d is the count of each size (default one each)."""
    w = np.asarray(w, dtype=np.int64)
    d = np.ones(len(w), dtype=np.int64) if d is None else np.asarray(d, dtype=np.int64)
    o = np.argsort(w, kind="stable")
    w, d = w[o], d[o]
    size = np.concatenate(([0], np.cumsum(w * d)))
    if int(size[-1]) <= C:
        return int(size[-1] > 0)
    count = np.concatenate(([0], np.cumsum(d)))
    a = np.concatenate(([0], w[w <= C // 2]))
    lo, hi = np.searchsorted(w, a), np.searchsorted(w, C - a, side="right")
    mid = len(a) - 1   # number of sizes <= C // 2, so hi >= mid at every threshold
    bins = -((size[lo] - size[hi]) // C)
    l2 = int(np.max(count[-1] - count[hi] + np.maximum(count[hi] - count[mid], bins)))
    return max(l2, _capacity_bound(w, C, count))


def _bin_certificates(sz, d, C, count, bound, lp, node):
    """The integer bounds suffice unless Farley claims more bins."""
    from .certificates import checked

    def farley():
        # Use the existing knapsack on integers. Even C copies sum exactly
        # in binary64, and the DP's tie tolerance cannot bridge a unit.
        if node is None or node.dual is None:   # no root LP solved: no prices
            return False
        price = np.rint(np.asarray(node.dual, float) * (2**51 // C))
        if price.shape != sz.shape or not np.max(abs(price)) <= 2**52 // C:
            return False
        best = int(_lib.uhps_lp_knap(len(sz), sz, price, np.minimum(d, C // sz), C, np.empty_like(sz)))
        return best > 0 and sum(int(n) * int(v) for n, v in zip(d, price)) > (math.ceil(lp) - 1) * best

    if _cpu_end() and time.process_time() >= _cpu_end():
        return dict(bound=None, lp=None)
    l2 = _bin_bound(sz, C, d)
    return dict(bound=bound if bound <= l2 <= count else None,
                lp=lp if lp <= count and (lp <= l2 or checked(farley)) else None)


def _ffd_types(sz, dem, C):
    """First fit decreasing on item types (sz ascending, dem their counts). Each group of equal bins is
    indexed by its first bin. As sizes decrease, groups move from the heap of free space to the heap of
    eligible bin numbers. Splitting a group shares its pattern (type, copies, previous pattern)."""
    groups, waiting, ready = {}, [], []
    end = 0

    def put(b, space, pattern, count):
        groups[b] = space, pattern, count
        heapq.heappush(waiting, (-space, b))

    for j in range(len(sz) - 1, -1, -1):
        q, s = int(dem[j]), int(sz[j])
        while waiting and -waiting[0][0] >= s:
            heapq.heappush(ready, heapq.heappop(waiting)[1])
        while q > 0:
            if ready:
                b = heapq.heappop(ready)
                space, p, c = groups[b]
            else:
                b, space, p = end, C, None
                c = 1 + (q - 1) // (C // s)
                end += c
            t = space // s
            k = min(c, q // t)
            if k:
                put(b, space - t * s, (j, t, p), k)
                b += k; c -= k; q -= k * t
            if c and q:   # one bin takes the rest
                put(b, space - q * s, (j, q, p), 1)
                b += 1; c -= 1; q = 0
            if c: put(b, space, p, c)
    return [groups[b][1:] for b in sorted(groups)]


def _dense_types(groups, m):
    """Expand first fit's patterns only for the LPs and cutting stock's pattern output."""
    out = []
    for p, c in groups:
        a = np.zeros(m, dtype=np.int64)
        while p:
            j, a_j, p = p
            a[j] = a_j
        out.append((a, c))
    return out


def _take(p, c, rest, put):
    """c bins of pattern p, each cut to what is left of `rest`, appended to put as (pattern, count); returns the rest."""
    while c > 0:
        a = np.minimum(p, rest)
        if not a.any(): break
        k = min(c, int((rest[a > 0] // a[a > 0]).min()))   # the copies before the cut changes
        put.append((a, k)); rest = rest - k * a; c -= k
    return rest


def _bin_rows(m):
    """Dictionary rows that fit alongside the saved root, including their right-hand sides."""
    return int(BIN_LP_CELLS // (2 * (m + 1)))


def _nbins(groups):
    """The bins of a list of (pattern, count)."""
    return sum(c for _, c in groups)


def _bin_lp(sz, d, C, rounds, stop, seed, out, once=False, end=None, like=None):
    """Gilmore and Gomory's LP on the sizes sz (ascending, demands d) by column generation (_BinLP), then its dive. At
    most `rounds` pricing rounds in all and, with stop, until that process time (the dive of a root LP solved by then
    until end instead). Bins are kept as (pattern, count); out(bins) -> (bins used, the state) completes a dive's bins
    (the rest by first fit decreasing). once, end, like: as _BinLP. Returns (Farley's lower bound, the dive's (bins,
    state), the tree's node (the _BinLP, None when the root LP was not solved), the LP's work (a function); None for
    the last three when the knapsack table or the initial dictionary would be too large)."""
    sz, d = np.asarray(sz, dtype=np.int64), np.asarray(d, dtype=np.int64)
    if (C + 1) * len(sz) > BIN_LP_CELLS: return float(sz @ d) / C, None, None, None
    lp = _BinLP(sz, d, C, rounds, stop, seed, out, once, end, like)
    ok = lp.build(d, [])
    if lp.T is None: return float(sz @ d) / C, None, None, None
    lb, ok = lp.solve(lp.d) if ok else (0.0, False)
    lp.root = lp.snapshot()
    return lb, lp.dive(lb, ok), (lp if ok else None), lp.spent


class _BinLP:
    """Gilmore and Gomory's LP by column generation, its dive, and the node of the tree over its dives (_lp_tree calls
    it): rows the sizes sz (ascending, demands d), columns the patterns (counts that fit a bin). Its dual (a price per
    size, every pattern priced at most 1, the demands' price maximised) is solved by a simplex on a dictionary over the
    prices: from the slack basis of the singletons and first fit decreasing's bins (build), primal simplex (Dantzig's
    column), then the dual simplex after each added pattern (the leaving row the most negative; with steep, by dual
    steepest edge read on the dictionary's rows), both in C (uhps_lp_primal, uhps_lp_dual; the right-hand sides and the
    objective perturbed by 1e-7, Bland's rule after 2m pivots of a call; after 8m the dictionary is built afresh).
    steep: BIN_LP_STEEP sizes or more, or a total size that is a multiple of C (every packing at the size bound then
    fills its bins and the prices s / C are optimal wherever the LP reaches that bound: a degenerate LP), in the LP and
    its dive. redive: the sizes fill whole bins exactly and number BIN_LP_STEEP or more. like: (steep, redive) given
    instead of read from the sizes. once: first fit decreasing's distinct patterns enter the dictionary once each (also
    when one row per bin would exceed the dictionary budget). end: the process time at which a tree node's solve stops
    (None: none). The tree reads and sets limit and refused (_tree_move's cap on the LP work), visits, dive_from and
    give_way; dual holds the root bound's prices (None until the root LP is solved)."""

    def __init__(self, sz, d, C, rounds, stop, seed, out, once=False, end=None, like=None):
        self.sz, self.d, self.C, self.m = sz, d, C, len(sz)
        self.rounds, self.out, self.once, self.end = rounds, out, once, end
        self.rows = _bin_rows(self.m)
        self.rng = np.random.default_rng(seed)
        # The dictionary: T (row 0 the objective; row r: its basic variable = T[r, 0] + T[r, 1:] . the nonbasic ones),
        # R rows in use, row_of / col_of (a price's row when basic, its column when not), lab_b / lab_n (the basic and
        # nonbasic variables: j < m a price, m + p pattern p's slack), pats (the patterns of the rows); None until built.
        self.T = self.R = self.row_of = self.col_of = self.lab_b = self.lab_n = self.pats = None
        self.left, self.work, self.lim = rounds, 0, stop   # pricing rounds left; the work; the process time to stop at
        self.done = np.zeros(1, dtype=np.int32)
        exact = int(sz @ d) % C == 0
        self.steep, self.redive = like or (self.m >= BIN_LP_STEEP or exact, exact and self.m >= BIN_LP_STEEP)
        self.shrink = like is not None or self.m >= BIN_LP_STEEP
        self.cold = self.steep   # dual steepest edge and smoothed pricing: the LP and its dive; False in the tree's nodes
        self.big = np.flatnonzero(2 * sz > C)   # sizes above C / 2: a bin each
        self.cut = {}   # the tree's patterns (cut to what was left) by their bytes
        self.root, self.reroot = None, True   # the dictionary before the dive; the next root node starts from it
        self.limit, self.refused, self.dual = None, False, None
        if self.redive: self.dive_from, self.give_way = 1, True

    def spent(self):
        """The LP's work so far."""
        return self.work

    def snapshot(self):
        return (self.T.copy(), self.R, self.row_of.copy(), self.col_of.copy(), self.lab_b.copy(), self.lab_n.copy(),
                list(self.pats))

    def restore(self, s):
        T, self.R, row_of, col_of, lab_b, lab_n, pats = s
        self.T, self.row_of, self.col_of, self.lab_b, self.lab_n, self.pats = (
            T.copy(), row_of.copy(), col_of.copy(), lab_b.copy(), lab_n.copy(), list(pats))

    def late(self):
        return self.lim is not None and time.process_time() > self.lim

    def add(self, a):   # the row 1 - a . price >= 0 in the nonbasic variables
        m, T, R = self.m, self.T, self.R
        if R == len(T):
            if R == self.rows: return False
            new = np.empty((min(2 * R, self.rows), m + 1))
            new[:R] = T
            T = self.T = new
            self.lab_b = np.concatenate((self.lab_b, self.lab_b))
        r = np.zeros(m + 1)
        for j in np.flatnonzero(a):
            if self.row_of[j] >= 0: r -= a[j] * T[self.row_of[j]]
            else: r[self.col_of[j]] -= a[j]
        r[0] += 1.0 + 1e-7 * self.rng.random()
        T[R] = r; self.R = R + 1; self.lab_b[R] = m + len(self.pats); self.pats.append(a)
        return True

    def objective(self, dem):   # row 0 for the demands (perturbed)
        dem = dem * (1 + 1e-7 * self.rng.random(self.m))
        T, row_of, col_of = self.T, self.row_of, self.col_of
        b = row_of >= 0
        T[0] = dem[b] @ T[row_of[b]] if b.any() else 0.0
        T[0, col_of[~b]] += dem[~b]

    def prices_now(self):   # the LP's prices: the basic ones' values, at least 0
        p = np.zeros(self.m)
        b = self.row_of >= 0
        p[b] = np.maximum(self.T[self.row_of[b], 0], 0.0)
        return p

    def fits(self, cost, count=1):
        """How many pivots or pricing tables fit in the tree's remaining LP work."""
        if self.limit is not None:
            count = min(count, (self.limit - self.work) // cost)
            self.refused = count == 0
        return count

    def simplex(self, f, *a):   # Bland's rule after 2m pivots, stop after 8m to bound the cost of degeneracy
        it, m = 0, self.m
        cost = self.R * (m + 1) + BIN_LP_CALL
        while it < 8 * m:
            chunk = self.fits(cost, min(BIN_LP_CHUNK, 8 * m - it))
            if not chunk: return False
            k = f(self.T, self.R, m + 1, self.lab_b, self.lab_n, self.row_of, self.col_of, it, 2 * m, chunk, *a,
                  self.done)
            it += int(self.done[0])
            self.work += int(self.done[0]) * cost
            if k: return k > 0
            if self.late(): return False
        return False

    def primal(self):
        return self.simplex(_lib.uhps_lp_primal)

    def resolve(self):   # the dual simplex
        return self.simplex(_lib.uhps_lp_dual, int(self.cold))

    def build(self, dem, seeds):   # one objective row, singletons, first fit's bins and the seed patterns
        sz, m, rows = self.sz, self.m, self.rows
        groups = _ffd_types(sz, dem, self.C)
        # Equal bins impose the same inequality. Keep their independent perturbations where they fit.
        count = len(groups) if self.once else _nbins(groups)
        short = 1 + m + count + len(seeds) > rows
        # First fit already bounds the price of every size in demand. Leave room to price new patterns.
        singles = np.flatnonzero(dem == 0) if short else range(m)
        need = 1 + len(singles) + (len(groups) if short else count) + len(seeds)
        if need > rows: return False
        size = min(rows, max(2 * m + 64, need))
        self.T, self.R = np.zeros((size, m + 1)), 1
        self.row_of, self.col_of = -np.ones(m, dtype=np.int64), np.arange(1, m + 1, dtype=np.int64)
        self.lab_b, self.lab_n, self.pats = -np.ones(size, dtype=np.int64), np.arange(m, dtype=np.int64), []
        for j in singles:
            a = np.zeros(m, dtype=np.int64); a[j] = 1; self.add(a)
        for a, c in _dense_types(groups, m):
            for _ in range(1 if self.once or short else c): self.add(a)
        for a in seeds: self.add(a)
        self.objective(dem.astype(float))
        return self.primal()

    def solve(self, dem, whole=False):
        """Column generation on the demands (whole: to the LP's optimum, else until Farley's bound and the LP round up
        alike): (Farley's bound, False when it gave up). The pricing oracle is the bounded knapsack (uhps_lp_knap) of
        the prices (cold: smoothed toward the prices of the best Farley bound so far, BIN_LP_SMOOTH of those and the
        rest the LP's: Wentges); its best pattern is added when it prices above 1 at the LP's prices (else the pricing
        is tried again nearer the LP's, halving that share, and with the LP's own a pattern that does not price out
        ends the LP; with the smoothing, up to BIN_LP_MORE more join it while they price out: the best at the LP's own
        prices, Farley's bound read at those prices too, then each the best at them over the sizes in none of the
        patterns so far). The root's solve keeps its bound's prices in dual."""
        sz, m, C = self.sz, self.m, self.C
        cap = np.ascontiguousarray(np.minimum(dem, C // sz), dtype=np.int64)
        lb, pc, al = 0.0, None, BIN_LP_SMOOTH if self.cold else 0.0
        cost = m * (C + 1) + BIN_LP_CALL
        while self.left > 0 and not self.late():
            if not self.fits(cost): return lb, False
            self.left -= 1
            p = self.prices_now()
            q = p if pc is None or al == 0 else al * pc + (1 - al) * p
            a = np.zeros(m, dtype=np.int64)
            K = _lib.uhps_lp_knap(m, sz, q, cap, C, a)
            self.work += cost
            if float(dem @ q) / max(K, 1.0) > lb: lb, pc = float(dem @ q) / max(K, 1.0), q
            if not whole and np.ceil(lb - 1e-6) >= np.ceil(self.T[0, 0] - 1e-6): break
            if a @ p <= 1.0 + 1e-6:   # no pattern prices out at the LP's prices: optimal, else priced again nearer them
                if q is p: break
                al = al / 2 if al > 0.05 else 0
                continue
            al = BIN_LP_SMOOTH if self.cold else 0.0
            if not self.add(a): return lb, False
            # Smoothed pricing also tries the LP's own prices, then the sizes unused so far.
            for t in range(BIN_LP_MORE if q is not p else 0):
                if not self.fits(cost): return lb, False
                b = np.zeros(m, dtype=np.int64)
                K = _lib.uhps_lp_knap(m, sz, p, cap, C, b)
                self.work += cost
                if t == 0 and float(dem @ p) / max(K, 1.0) > lb: lb, pc = float(dem @ p) / max(K, 1.0), p
                if K <= 1.0 + 1e-6 or (b == a).all(): break
                if not self.add(b): return lb, False
                p = np.where((a > 0) | (b > 0), 0.0, p)
            if not self.resolve(): return lb, False
        if dem is self.d and not whole:
            self.dual = pc   # keep the root bound's prices across the dive and the tree
        return lb, True

    def reseed(self, res):   # the dictionary afresh on the rest, the patterns the LP used as seeds; as solve()
        x = self.used()
        seeds = [np.minimum(self.pats[r], res) for r in np.flatnonzero(x > 1e-6)]
        if not self.build(res, [a for a in seeds if a.any()]): return 0.0, False
        return self.solve(res)

    def used(self):   # the LP's count of each pattern (its slack's reduced cost)
        x = np.zeros(len(self.pats))
        for c, lab in enumerate(self.lab_n):
            if lab >= self.m: x[lab - self.m] = max(-self.T[0, c + 1], 0.0)
        return x

    def scarce(self, res):
        """The size above C / 2 left whose bins can be completed exactly in the fewest ways (subsets of the sizes up
        to C / 2 left summing to its gap, counted over the loads); None: none left."""
        sz, C, big = self.sz, self.C, self.big
        on = big[res[big] > 0]
        if not len(on): return None
        N = np.zeros(C + 1); N[0] = 1.0
        for j in np.flatnonzero((2 * sz <= C) & (res > 0)):
            s, M = int(sz[j]), N.copy()
            for t in range(1, int(min(res[j], C // sz[j])) + 1):
                M[t * s:] += N[:C + 1 - t * s]
            N = M
        return int(on[np.argmin(N[C - sz[on]])])

    def choices(self, x, res):
        """The next step of a dive or the tree, by the LP's pattern counts x: (tops, whole, singles). With redive, tops
        the LP's patterns holding scarce()'s size, most used first, at most BIN_DIVE_TRY (the exact cover's most
        constrained first, as the gaps with many completions, filled first, spend the small sizes the others need);
        None without redive or with no size above C / 2 left. whole: (pattern, count) of the patterns the LP uses at
        least once; singles: its BIN_DIVE_TRY most used patterns."""
        tops = None
        if self.redive:
            j = self.scarce(res)
            if j is not None:
                tops = [int(r) for r in np.argsort(-x, kind="stable")
                        if x[r] > 1e-6 and self.pats[r][j] > 0][:BIN_DIVE_TRY]
        whole = [(int(r), int(np.floor(x[r] + 1e-6))) for r in np.flatnonzero(x >= 1 - 1e-6)]
        singles = [int(r) for r in np.argsort(-x, kind="stable")[:BIN_DIVE_TRY] if x[r] > 1e-6]
        return tops, whole, singles

    def dive(self, lb, ok):
        """The dive from the root LP (lb its Farley bound, ok: solved): the patterns the LP uses at least once are
        fixed, their items' demand taken off, and the LP solved again from its basis on the rest, until first fit
        decreasing packs the rest within lb's bins rounded up or every item has a bin; when the LP uses none whole, its
        BIN_DIVE_TRY most used are tried in turn, one bin each, the first kept whose rest's LP still rounds up to lb's
        bins (else the last); with redive the step is choices()' tops instead. With shrink (BIN_LP_STEEP sizes or more),
        once the rest holds at most half the sizes, it is handed to a fresh LP and dive on the sizes it holds (_bin_lp
        on them, its steepest edge and redive as here), whose bins end the dive (a pivot runs over the whole dictionary,
        most of whose rows and columns the rest no longer needs). A root solved in time dives on until end. Returns
        out(the bins fixed)."""
        sz, d, C, m = self.sz, self.d, self.C, self.m
        aim = int(np.ceil(lb - 1e-6))
        res, fixed = d.copy(), []
        if ok and not self.late(): self.lim = self.end   # a root solved in time: its dive runs on to the end
        while res.any() and self.left > 0 and not self.late():
            if self.shrink and 2 * np.count_nonzero(res) <= m:   # the rest by a fresh LP and dive on the sizes it holds
                on = np.flatnonzero(res)
                _, sub, _, w = _bin_lp(sz[on], res[on], C, self.left, self.lim, int(self.rng.integers(2**62)),
                                       lambda f: f, self.once, self.lim, (self.steep, self.redive))
                if sub is None: break
                self.work += w()
                for a, c in sub:
                    b = np.zeros(m, dtype=np.int64); b[on] = a
                    fixed.append((b, c)); res = res - c * b
                break
            if not ok:
                ok = self.reseed(res)[1]
                if not ok: break
            tops, whole, singles = self.choices(self.used(), res)
            if tops is not None: cands = [[(r, 1)] for r in tops]
            else: cands = [whole] if whole else [[(r, 1)] for r in singles]
            took = False
            for t, cand in enumerate(cands):   # the first whose rest still rounds up to the LP's bins, else the last
                put, rest = [], res.copy()
                for r, c in cand:
                    rest = _take(self.pats[r], c, rest, put)
                if not put: continue
                self.objective(rest.astype(float))
                ok = self.primal()
                more_lb, ok = self.solve(rest) if ok and rest.any() else (0.0, ok)
                if not ok or _nbins(fixed) + _nbins(put) + np.ceil(more_lb - 1e-6) <= aim or t == len(cands) - 1:
                    fixed += put; res = rest; took = True
                    break
            if not took or _nbins(fixed) + _nbins(_ffd_types(sz, res, C)) <= aim: break   # first fit decreasing ends it
        return self.out(fixed)

    def key(self, r, res):   # pattern r cut to res, kept for the tree by its bytes
        a = np.minimum(self.pats[r], res); k = a.tobytes(); self.cut[k] = a
        return k

    def __call__(self, path):
        """The tree's node (_lp_tree): the patterns of `path` fixed (a bin each, cut to what is left), the LP solved on
        the rest; its children those of choices(), the whole patterns together first. The root's first solve (with
        redive each) starts from the dictionary as it stood before the dive."""
        sz, C, m = self.sz, self.C, self.m
        self.left, self.lim, self.cold = self.rounds, self.end, False
        if not path and self.reroot:
            self.restore(self.root)
            self.reroot = self.redive
        res, fixed = self.d.copy(), []
        for ch in path:
            for k, c in ch:
                res = _take(self.cut[k], c, res, fixed)
        if not res.any():
            return _nbins(fixed), None, self.out(fixed)
        self.objective(res.astype(float))
        ok = self.primal()
        more, ok = self.solve(res) if ok else (0.0, False)
        if not ok:
            if self.refused: return None
            more, ok = self.reseed(res)
            if not ok: return None
        bound = _nbins(fixed) + int(np.ceil(more - 1e-6))
        g = _ffd_types(sz, res, C)
        if _nbins(fixed) + _nbins(g) <= bound:   # first fit decreasing packs the rest at the bound
            return bound, None, self.out(fixed + _dense_types(g, m))
        x = self.used()
        on = np.flatnonzero(x > 1e-6)
        if (np.abs(x[on] - np.round(x[on])) < 1e-6).all():   # an integral optimum: a packing
            f2, r2 = list(fixed), res
            for r in on:
                r2 = _take(self.pats[r], int(round(x[r])), r2, f2)
            if not r2.any(): return bound, None, self.out(f2)
        tops, whole, singles = self.choices(x, res)
        if tops is not None: return bound, [((self.key(r, res), 1),) for r in tops], None
        kids = [tuple((self.key(r, res), c) for r, c in whole)] if whole else []
        for r in singles:
            if ((self.key(r, res), 1),) not in kids: kids.append(((self.key(r, res), 1),))
        return bound, kids, None

    def prices(self, until):
        """The root LP solved on toward its optimum (on a copy of its dictionary as it stood before the dive) until
        that process time, its prices divided by the most a pattern is worth at them (Farley's: no pattern prices
        above 1), or None when its simplex gave up; the draws as they were (the tree's perturbations unchanged)."""
        self.restore(self.root)
        state = self.rng.bit_generator.state
        self.left, self.lim, self.cold = self.rounds, until, self.steep
        ok = self.solve(self.d, True)[1]
        self.rng.bit_generator.state = state
        if not ok: return None
        p = self.prices_now()
        K = _lib.uhps_lp_knap(self.m, self.sz, p, np.ascontiguousarray(np.minimum(self.d, self.C // self.sz),
                                                                       dtype=np.int64), self.C,
                              np.zeros(self.m, dtype=np.int64))
        return p / max(K, 1.0)


def _bin_cover(sz, d, C, pi, k, end=None):
    """A packing of the demands d (sizes sz ascending) in k bins by the patterns whose reduced cost 1 - a . pi is at
    most k - d . pi, pi prices at which no pattern prices above 1 (any packing in k bins uses only those: its bins'
    reduced costs are at least 0 and sum to k - d . pi). The patterns are enumerated depth first (sizes by price per
    unit, cut by the fractional knapsack's bound), then covered exactly depth first: the size left in the fewest
    patterns that fit what is left within the reduced cost left takes each of them in turn, least reduced cost first,
    the t-th branch without the patterns before it; a node where some size left has none is dropped. Returns
    [(pattern, 1)] a bin, or None: no such packing, more than BIN_ENUM patterns, more than BIN_ENUM_NODES steps of
    either search, or the process time end passed."""
    m, g = len(sz), k - float(d @ pi) + 1e-7
    if not 0 <= g < 1: return None
    o = np.argsort(-pi / sz, kind="stable")
    S, P, D = sz[o], pi[o], d[o]
    pats, a, steps = [], np.zeros(m, dtype=np.int64), [0]

    def enum(i, cap, val):
        steps[0] += 1
        if len(pats) > BIN_ENUM or steps[0] > BIN_ENUM_NODES: return
        if end is not None and steps[0] % 4096 == 0 and time.process_time() > end: steps[0] = BIN_ENUM_NODES + 1
        if val >= 1 - g: pats.append(a.copy())
        b, c = val, cap   # the fractional knapsack's bound on what the rest adds
        for j in range(i, m):
            t = min(D[j], c // S[j])
            b += t * P[j]; c -= t * S[j]
            if t < D[j] and S[j] > c: b += P[j] * c / S[j]; break
        if b < 1 - g: return
        for j in range(i, m):
            for t in range(1, min(D[j], cap // S[j]) + 1):
                a[o[j]] = t
                enum(j + 1, cap - t * S[j], val + t * P[j])
            a[o[j]] = 0
    enum(0, C, 0.0)
    if not pats or len(pats) > BIN_ENUM or steps[0] > BIN_ENUM_NODES: return None
    A = np.array(pats)
    rc = 1.0 - A @ pi
    order = np.argsort(rc, kind="stable").astype(np.int32)
    path = np.empty(min(int(d.sum()), BIN_ENUM_NODES), dtype=np.int32)
    length = _lib.uhps_bin_cover(m, len(A), A, np.array(d, dtype=np.int64), rc, order, g, BIN_ENUM_NODES,
                                np.inf if end is None else end, len(path), path)
    if length < 0: raise MemoryError("cannot allocate the pattern cover search")
    return [(A[i], 1) for i in path[:length]] if length else None


class _BinRF:
    """Root, relax-and-fix and item-merging dive (search()): the Gilmore-Gomory LP (rows the sizes, demands d, covered
    at least; columns the patterns, cost RF_MF each) by HiGHS's primal simplex, warm from its last basis, no presolve
    or scaling, tolerances 1e-9 / 1e-10, the columns priced by uhps_rf_price (cg), a column of cost 2 per size keeping
    the LP feasible. Every pattern's waste is at most, at the root, the LP's (C (LP - the sizes' sum / C)), later what
    one bin fewer than the incumbent leaves to all bins together; the patterns over it, or holding more than the sizes
    left, are bounded at 0. After each LP the rounding (rnd). Its work: the LP's simplex pivots times the sizes, an
    interior point iteration as RF_IPM pivots, plus the pricing's cells and steps. With end, each LP is solved within
    the time left and each pricing and rounding stopped there: one stopped, or no time left before an LP, ends the
    search with its best packing so far (_RfStop); without end, at least one LP, and an LP not solved raises. start:
    the groups from _ffd_types, the first incumbent; bound: a lower bound."""

    def __init__(self, sz, d, C, start, bound, budget, end=None):
        from scipy.optimize._highspy._core import _Highs
        m0, tot = len(sz), int(sz @ d)
        M = m0 + RF_MERGES   # the sizes, then room for the merged ones
        self.m0, self.tot, self.M, self.C, self.d, self.budget, self.end = m0, tot, M, C, d, budget, end
        self.L0, self.goal = tot / C, max(int(bound), -(-tot // C))
        self.sz = sz = np.concatenate((sz, np.full(RF_MERGES, C))).astype(np.int64)
        self.E = np.zeros((M, m0), dtype=np.int64)   # each size in the original sizes
        self.E[np.arange(m0), np.arange(m0)] = 1
        h = self.h = _Highs()
        for k, v in (("output_flag", False), ("presolve", "off"), ("simplex_strategy", 4),
                     ("simplex_scale_strategy", 0), ("primal_feasibility_tolerance", 1e-9),
                     ("dual_feasibility_tolerance", 1e-10), ("random_seed", 0)):
            h.setOptionValue(k, v)
        self.inf = inf = h.getInfinity()
        no = np.zeros(0, dtype=np.int32)
        self.rest = rest = np.concatenate((d, np.zeros(RF_MERGES, dtype=np.int64))).astype(np.int64)   # sizes left
        for i in range(M):
            h.addRow(float(rest[i]), inf, 0, no, np.zeros(0))
        one = lambda i: (np.array([i], dtype=np.int32), np.ones(1))
        for i in range(M):   # the cover's stand-in: a unit of size i at 2 bins
            h.addCol(2 * RF_MF, 0.0, inf, 1, *one(i))
        self.nbest, self.packing = _nbins(start), _dense_types(start, m0)   # the incumbent: its bins, its packing
        mult = self.nbest / self.L0
        for i in range(m0):   # the dual inequalities' columns
            h.addCol(RF_MF * float(np.ceil(mult * sz[i] * 1e9) / C / 1e9), 0.0, inf, 1, *one(i))
        self.base = M + m0
        self.P = np.zeros((1024, M), dtype=np.int16)   # the patterns (HiGHS column base + j)
        self.waste, self.on, self.seen, self.orders = [], [], {}, {}   # per pattern: waste, bounded above 0; by bytes
        self.fixed, self.stack, self.nodes = [], [], []   # the fixed bins; the fixings (bins each); the dive's nodes, a
        self.slots = 0                                    # copy each ([a, b, merged size, kept apart]); merged sizes
        self.cf = np.zeros((M, M), dtype=np.uint8)   # sizes kept apart (the right branches, carried to merged sizes)
        self.bad = np.zeros(0, dtype=bool)    # per pattern: holds sizes kept apart
        self.dead = np.zeros(0, dtype=bool)   # per pattern: holds a freed merged size
        self.cuts, self.cut_on, self.cut_idle = [], [], []   # subset-row cuts (three sizes each, HiGHS row M + c); on;
        self.mu, self.seen_cut = np.zeros(0), set()          # LPs since its price was last above 0; their prices
        self.work, self.patience = 0, np.inf   # the work; past the root, the most it may reach
        self.table = np.empty(0)   # the pricing's DP
        self.big = np.argsort(-sz[:m0], kind="stable")   # the sizes in use, largest first
        self.ra, self.past_root = C - 1, False   # the waste allowed; past the root

    def order(self, j):   # pattern j's sizes, largest first
        if not self.orders.get(j):
            self.orders[j] = tuple(sorted(np.repeat(self.sz, self.P[j]), reverse=True))
        return self.orders[j]

    def add(self, cols):   # new patterns at bound [0, inf) when they fit, a known one bounded at 0 put back the same way
        h, P = self.h, self.P
        k, new = 0, []
        for a in cols:
            key = a.tobytes()
            if key in self.seen:
                j = self.seen[key]
                if j < len(self.waste) and not self.on[j] and self.fits(j):
                    h.changeColBounds(self.base + j, 0.0, self.inf); self.on[j] = True; k += 1
                continue
            j = len(self.waste) + len(new)
            if j == len(P): P = self.P = np.concatenate((P, np.zeros_like(P)))
            P[j] = a; self.seen[key] = j; new.append(a)
        if not new: return k
        A = np.array(new)
        w = self.C - A @ self.sz
        b = self.apart(A)
        self.bad = np.concatenate((self.bad, b)); self.dead = np.concatenate((self.dead, np.zeros(len(b), dtype=bool)))
        ok = (w <= self.ra) & (A <= self.rest).all(axis=1) & ~b
        self.waste.extend(w.tolist()); self.on.extend(ok.tolist())
        if self.cuts: A = np.hstack((A, (A[:, np.array(self.cuts)].sum(axis=2) // 2)))   # the cuts' rows
        r, c = np.nonzero(A)
        n = len(new)
        h.addCols(n, np.full(n, RF_MF), np.zeros(n), np.where(ok, self.inf, 0.0), len(r),
                  np.searchsorted(r, np.arange(n)).astype(np.int32), c.astype(np.int32), A[r, c].astype(np.float64))
        return k + int(ok.sum())

    def room(self, lp=None):   # the most waste a pattern may have: at the root the LP's, C (LP - the sizes' sum / C);
        if lp is not None: return int(np.floor(self.C * (lp - self.L0) + 1e-6))   # in the relax-and-fix what one bin
        return (self.nbest - 1) * self.C - self.tot   # fewer than the incumbent leaves (negative: no such packing)

    def waste_of(self, a):
        return self.C - int(a @ self.sz)

    def fits(self, j):
        return (self.waste[j] <= self.ra and (self.P[j] <= self.rest).all() and not self.bad[j]
                and not self.dead[j])

    def apart(self, A):   # the patterns (rows of A) holding two sizes kept apart
        b = np.zeros(len(A), dtype=bool)
        for i, k in zip(*np.nonzero(np.triu(self.cf))):
            b |= A[:, i] >= 2 if i == k else (A[:, i] > 0) & (A[:, k] > 0)
        return b

    def conflicts(self):   # the sizes kept apart, replayed along the nodes (a conflict DAG): a right node's pair;
        cf = self.cf       # a merged size apart from every size apart from either of its two
        cf[:] = 0
        for a, b, t, right in self.nodes:
            if right: cf[a, b] = cf[b, a] = 1
            else:
                hs = np.flatnonzero(cf[a] | cf[b]); cf[hs, t] = 1; cf[t, hs] = 1
        self.bad = self.apart(self.P[:len(self.waste)])

    def bounds(self):   # the columns' bounds after the sizes left or the waste allowed changed
        n = len(self.waste)
        ok = (np.asarray(self.waste) <= self.ra) & (self.P[:n] <= self.rest).all(axis=1) & ~self.bad & ~self.dead
        for j in np.flatnonzero(ok != np.asarray(self.on, dtype=bool)):
            self.h.changeColBounds(self.base + int(j), 0.0, self.inf if ok[j] else 0.0); self.on[j] = bool(ok[j])

    def lp(self):   # with end, the simplex within the time left (HiGHS's limit, on its run clock summed over its
        h, M = self.h, self.M   # runs): none left or stopped by it, the search ends (_RfStop) at its best packing so far
        if self.end is not None:
            left = self.end - time.process_time()
            if left <= 0: raise _RfStop
            h.setOptionValue("time_limit", h.getRunTime() + left)
        h.run()
        self.work += h.getInfo().simplex_iteration_count * M
        status = h.modelStatusToString(h.getModelStatus())
        if self.end is not None and status == "Time limit reached": raise _RfStop
        if status != "Optimal":
            raise RuntimeError("the relax-and-fix LP did not solve")
        s = h.getSolution()
        x, rd = np.array(s.col_value), np.array(s.row_dual) / RF_MF
        if self.cuts:   # a cut whose price stayed 0 for RF_IDLE LPs is dropped
            self.mu = np.maximum(-rd[M:], 0.0)
            for c in np.flatnonzero(self.cut_on):
                self.cut_idle[c] = 0 if self.mu[c] > 1e-13 else self.cut_idle[c] + 1
                if self.cut_idle[c] > RF_IDLE:
                    self.cut_on[c] = False; h.changeRowBounds(M + int(c), -self.inf, self.inf)
        return (x[self.base:], x[:M], np.maximum(rd[:M], 0.0),
                h.getInfo().objective_function_value / RF_MF + len(self.fixed))

    def rnd(self, x, target):
        """The rounding: the LP's columns above 0.6 (each whole copy at 1, the rest at its value) by value, ties by
        their sizes largest first, a bin kept while its waste fits what the LP's bins rounded up (target) leave to all
        bins and it meets at least 2 items left, the rest best fit decreasing into every bin; a packing of fewer bins
        than the incumbent becomes the incumbent. Past end (read every 64 bins and every size) the search ends."""
        C, M, m0, sz = self.C, self.M, self.m0, self.sz
        out = lambda: self.end is not None and time.process_time() > self.end
        sa = (target - self.L0) * C
        bins = []
        for r in np.flatnonzero(x > 0.6):
            f = int(np.floor(x[r] + 1e-9))
            bins += [(1.0, self.order(r), r)] * f
            if x[r] > f + 0.6: bins.append((x[r] - f, self.order(r), r))
        bins.sort(reverse=True)
        r2, got = self.rest.copy(), [a.copy() for a in self.fixed]
        for i, (_, _, r) in enumerate(bins):
            if not i % 64 and out(): raise _RfStop
            a = np.minimum(self.P[r], r2)
            if r2[self.P[r] > 0].sum() >= 2 and self.waste_of(a) <= sa:
                sa -= self.waste_of(a); r2 -= a; got.append(a)
        res = sorted((self.waste_of(a), b) for b, a in enumerate(got))
        for j in self.big:
            if r2[j] and out(): raise _RfStop
            s = int(sz[j])
            for _ in range(int(r2[j])):
                k = bisect.bisect_left(res, (s, -1))
                if k == len(res):
                    got.append(np.zeros(M, dtype=np.int64)); k = len(got) - 1; w = C
                else:
                    w, k = res.pop(k)
                got[k][j] += 1
                bisect.insort(res, (w - s, k))
        if len(got) < self.nbest:   # in the original sizes: a merged size's count through E (rows of the sizes in use)
            G = np.array(got); on = m0 + np.flatnonzero(G[:, m0:].any(axis=0))
            self.nbest, self.packing = len(got), [(a, 1) for a in G[:, :m0] + G[:, on] @ self.E[on]]
            if self.past_root: self.ra = min(C - 1, self.room()); self.bounds()

    def ipm(self):   # the fresh solve: the LP solved afresh by the interior point method and crossover (the simplex
        h = self.h   # then warm from its basis), within end as lp()
        h.setOptionValue("solver", "ipm"); h.clearSolver()
        if self.end is not None:
            left = self.end - time.process_time()
            if left <= 0: raise _RfStop
            h.setOptionValue("time_limit", h.getRunTime() + left)
        h.run()
        i = h.getInfo()
        self.work += (RF_IPM * i.ipm_iteration_count + i.crossover_iteration_count) * self.M
        if self.end is not None and h.modelStatusToString(h.getModelStatus()) == "Time limit reached": raise _RfStop
        h.setOptionValue("solver", "simplex"); h.setOptionValue("time_limit", self.inf)

    def late(self):
        return self.work > min(self.budget, self.patience) or (self.end is not None and time.process_time() > self.end)

    def open_(self):   # no packing at the goal yet and work left
        return self.nbest > self.goal and not self.late()

    def cg(self, root, binary=False, old=None):
        """The LP priced to its optimum: (x, its value, inf when no packing below the incumbent can hold the fixed
        bins). The pricing (uhps_rf_price) adds up to RF_COLS columns a round, each size in at most 3, the sizes left
        with their copies (binary: one copy of each), the cuts' prices charged. root: the waste allowed is the LP's;
        old: priced only while the LP is above it. An LP at the fixed bins plus the sizes left / C is optimal and ends
        its pricing."""
        C, M, sz, cf = self.C, self.M, self.sz, self.cf
        while True:
            x, art, y, obj = self.lp()
            used = (art > 1e-9).any()
            if not used and np.ceil(obj - 1e-6) < self.nbest: self.rnd(x, int(np.ceil(obj - 1e-6)))
            if self.nbest <= self.goal or self.late() or (old is not None and obj <= old + 1e-9 and not used):
                return x, obj
            if not used and obj <= len(self.fixed) + float(self.rest @ sz) / C + 1e-9: return x, obj   # the size bound
            if root or self.past_root:
                r = self.room(obj if root else None)
                if r < 0: return x, np.inf
                if min(C - 1, r) != self.ra: self.ra = min(C - 1, r); self.bounds()
            cap = np.minimum(self.rest, C // sz)
            if binary: cap = np.minimum(cap, 1)
            if self.nodes: cap = np.where(np.diagonal(cf) > 0, np.minimum(cap, 1), cap)
            if len(self.table) < (int(cap.sum()) + 1) * (C + 1): self.table = np.empty((int(cap.sum()) + 1) * (C + 1))
            out, b, w = np.zeros((RF_COLS, M), dtype=np.int64), np.zeros(1), np.zeros(1, dtype=np.int64)
            live = np.flatnonzero(self.mu > 1e-13) if self.cuts else []
            k = _lib.uhps_rf_price(M, sz, y, np.ascontiguousarray(cap), C, self.ra, RF_COLS, 3,
                                  cf.ctypes.data if cf.any() else None, len(live),
                                  np.ascontiguousarray(np.array(self.cuts, dtype=np.int32)[live].ravel()) if len(live)
                                  else np.zeros(0, dtype=np.int32), np.ascontiguousarray(self.mu[live]), self.table,
                                  out, b, w, 0.0 if self.end is None else self.end)
            self.work += int(w[0])
            if k < 0: raise _RfStop   # the pricing reached the end
            if not k or not self.add(out[:k]): return x, (np.inf if used else obj)

    def fix(self, x, obj):
        """The fixing, a new one on the stack, its sizes taken out of the LP: the columns at 1 or more (their copies,
        cut to what is left; a column that no longer fits whole skipped), else the largest by value (rounded to 0.01,
        ties by its largest size), or while one bin fewer than the incumbent leaves a gap, the largest at 0.51 or more
        whose shortfalls from 1 fit the gap."""
        P, rest = self.P, self.rest
        ids = [r for r in np.flatnonzero(x > 1 - 1e-9) for _ in range(int(np.floor(x[r] + 1e-9)))]
        if not ids:
            gap = self.nbest - obj - 1 - 1e-10
            fr = sorted(((round(100 * x[r]) / 100, self.order(r)[0], r) for r in np.flatnonzero(x > 1e-9)),
                        reverse=True)
            if gap <= 0: ids = [fr[0][2]]
            else:
                r2 = rest.copy()
                for v, _, r in fr:
                    if ids and (1 - v > gap or v < 0.51): break
                    if ids and (P[r] > r2).any(): continue
                    r2 -= np.minimum(P[r], r2); gap -= 1 - v; ids.append(r)
        node = []
        for r in ids:
            if node and (P[r] > rest).any(): continue
            a = np.minimum(P[r], rest).astype(np.int64)
            if a.any(): node.append(a); rest[:] -= a
        self.stack.append(node); self.fixed.extend(node)
        self.rows()

    def rows(self):   # the rows' demands and the columns' bounds after the sizes left changed; a cut on while its
        h, M, rest = self.h, self.M, self.rest   # sizes are each left once
        for i in range(M): h.changeRowBounds(i, float(rest[i]), self.inf)
        for c, ks in enumerate(self.cuts):
            if self.cut_on[c] != (self.cut_idle[c] <= RF_IDLE and (rest[list(ks)] == 1).all()):
                self.cut_on[c] = not self.cut_on[c]
                h.changeRowBounds(M + c, -self.inf, 1.0 if self.cut_on[c] else self.inf)
        self.ra = min(self.C - 1, self.room()); self.bounds()

    def undo(self, k):   # the last k fixings undone
        for _ in range(k):
            for a in self.stack.pop():
                self.rest[:] += a; self.fixed.pop()
        self.rows()

    def pair(self, x):   # the branching pair: held together fractionally, the largest sum; (a, b, copies) or None
        M, P, sz, rest = self.M, self.P, self.sz, self.rest
        af = np.zeros((M, M))   # x-weighted co-occurrences of two sizes in a pattern; the diagonal a size with itself
        for r in np.flatnonzero(x > 1e-9):
            t = np.flatnonzero(P[r]); c = P[r, t].astype(np.float64)
            af[np.ix_(t, t)] += x[r] * c[:, None] * (c[None, :] - np.eye(len(t)))
        af[np.diag_indices(M)] /= 2
        cand = [(int(sz[a] + sz[b]), a, b) for a, b in zip(*np.nonzero(np.abs(af - np.round(af)) >= 1e-3))
                if sz[a] >= sz[b] and sz[a] + sz[b] <= self.C and rest[a] > 0 and rest[b] > (a == b)
                and not self.cf[a, b]]
        if not cand: return None
        _, a, b = max(cand)
        return int(a), int(b), 1 if a == b else int(min(rest[a], rest[b], np.ceil(af[a, b] - 1e-7)))

    def merge(self, a, b, q):   # q copies of sizes a and b as one new size (a node each); the LP's patterns holding
        sz, P, rest = self.sz, self.P, self.rest   # both rewritten
        t = self.m0 + self.slots; self.slots += 1
        sz[t] = sz[a] + sz[b]; self.E[t] = self.E[a] + self.E[b]
        rest[a] -= q; rest[b] -= q; rest[t] = q
        self.nodes.extend([a, b, t, False] for _ in range(q))
        self.conflicts()
        self.big = np.argsort(-sz[:t + 1], kind="stable")
        n = len(self.waste)
        both = np.flatnonzero((P[:n, a] > 0) & (P[:n, b] > (a == b)))
        cols = []
        for j in both:
            c = P[j].astype(np.int64); c[a] -= 1; c[b] -= 1; c[t] += 1; cols.append(c)
        self.rows(); self.add(cols)

    def separate(self, x):
        """Subset-row cuts: three original sizes left once each and held together pairwise in the LP; over the
        patterns holding two or more of them at most 1; the RF_CUTS most violated, a new row each. A cut is off while
        its sizes are not each left once and dropped after RF_IDLE LPs at price 0; the pricing charges their prices."""
        P, m0 = self.P, self.m0
        ix = np.flatnonzero(x > 1e-9)
        one = np.flatnonzero(self.rest[:m0] == 1)
        if len(ix) == 0 or len(one) < 3: return False
        B = (P[ix][:, one] > 0).astype(np.int8)
        xv = x[ix]
        af = np.zeros((len(one), len(one)))   # x-weighted pairs held together (no BLAS: summed per pattern)
        for q in range(len(ix)):
            t = np.flatnonzero(B[q])
            if len(t) > 1: af[np.ix_(t, t)] += xv[q]
        np.fill_diagonal(af, 0.0)
        rel = af > 1e-8
        found = []
        for a in range(len(one) - 2):
            L = np.flatnonzero(rel[a, a + 1:]) + a + 1
            if len(L) < 2: continue
            bi, ki = np.nonzero(np.triu(rel[np.ix_(L, L)], 1))
            b, k = L[bi], L[ki]
            g = af[a, b] + af[b, k] + af[k, a] > 1 + 1e-8
            b, k = b[g], k[g]
            if not len(b): continue
            lhs = ((B[:, a][:, None] + B[:, b] + B[:, k] >= 2) * xv[:, None]).sum(axis=0)
            for v, bb, kk in zip(lhs, b, k):
                key = (int(one[a]), int(one[bb]), int(one[kk]))
                if v > 1 + 1e-8 and key not in self.seen_cut: found.append((float(v), key))
        if not found: return False
        found.sort(reverse=True)
        for _, key in found[:RF_CUTS]:
            self.seen_cut.add(key); self.cuts.append(key); self.cut_on.append(True); self.cut_idle.append(0)
            n = len(self.waste)
            cnt = P[:n][:, list(key)].sum(axis=1) // 2
            j = np.flatnonzero(cnt)
            self.h.addRow(-self.inf, 1.0, len(j), (self.base + j).astype(np.int32), cnt[j].astype(np.float64))
        self.mu = np.zeros(len(self.cuts))
        return True

    def cutting(self, x, obj):   # up to RF_ROUNDS rounds of cuts while the LP stays below the incumbent
        for _ in range(RF_ROUNDS):
            if np.ceil(obj - 1e-6) >= self.nbest or not self.open_() or not self.separate(x): break
            x, obj = self.cg(False)
        return x, obj

    def right(self):   # the right branch: the last node's copy unmerged, its two sizes kept apart
        a, b, t, _ = self.nodes[-1]
        self.rest[a] += 1; self.rest[b] += 1; self.rest[t] -= 1; self.nodes[-1][3] = True
        self.conflicts(); self.rows()

    def pop(self):   # a right node undone; its merged size freed with its last node (its patterns dead, never reused)
        a, b, t, _ = self.nodes.pop()
        if not self.nodes or self.nodes[-1][2] != t:
            P = self.P
            for j in np.flatnonzero(P[:len(self.waste), t] > 0):
                self.dead[j] = True; self.seen.pop(P[j].astype(np.int64).tobytes(), None)
            self.slots -= 1
            self.big = np.argsort(-self.sz[:t], kind="stable")
        self.conflicts(); self.rows()

    def search(self):
        """The root runs first with a column per size at RF_MF x the incumbent's bins / (the sizes' sum / C) x its
        size / C (dual inequalities: each price at most that), priced on one copy of each size when the copies number
        above 1.2 per size, then without them. Relax-and-fix (fix): the LP solved again (priced only while it is above
        the last) until the fixed bins and the LP rounded up reach the incumbent; then the last quarter of the fixings
        is undone and the dive goes on, three dives, then all undone; a block that found no packing at the bound is
        followed by a fresh solve (ipm) and up to RF_ROUNDS rounds of cuts (separate). Between relax-and-fix blocks
        (one at every RF_EVERY merges) branch-and-price on the Ryan-Foster scheme, depth first: of the pairs of sizes
        the LP holds together a fractional number of times, the largest sum is merged into a new size (merge), the LP
        priced again, then its cut rounds; once the LP rounds up to the incumbent (or holds no such pair) the right
        branch: the nodes kept apart on top undone (pop), the last merged copy unmerged and its two sizes kept apart
        (right: the patterns holding both bounded at 0, the pricing's recovery skipping them, a merged size apart from
        every size apart from either of its two); with no node left, the run ends. It runs until its work passes
        budget or RF_PATIENCE times the root's, a packing reaches the bound or, with end, until that process time.
        Returns (the packing of the fewest bins found as [(pattern, count)], the work)."""
        C, M, m0 = self.C, self.M, self.m0
        try:
            x, obj = self.cg(False, binary=int(np.minimum(self.d, C // self.sz[:m0]).sum()) > 1.2 * m0)
            for i in range(m0): self.h.changeColBounds(M + i, 0.0, 0.0)
            if self.nbest > self.goal and not self.late():
                x, obj = self.cg(True)
            self.past_root = True
            self.patience = RF_PATIENCE * self.work
            if self.room() >= 0: self.ra = min(C - 1, self.room()); self.bounds()
            fresh, lefts = True, 0   # a node reached by a merge (not by a right branch); the merges made
            while self.open_():
                if fresh and np.ceil(obj - 1e-6) < self.nbest and lefts % RF_EVERY == 0:
                    for runs in (2, 1, 0):
                        b0 = self.nbest
                        while self.open_() and np.ceil(obj - 1e-6) < self.nbest and self.room() >= 0:
                            self.fix(x, obj)
                            x, obj = self.cg(False, old=obj)
                        if not self.open_(): break
                        k = len(self.stack)
                        self.undo(k if self.nbest < b0 or runs == 0 else k - (3 * k) // 4)
                        x, obj = self.cg(False)
                    if not self.open_(): break
                    self.ipm()
                    if not self.open_(): break
                    x, obj = self.cg(False)
                    x, obj = self.cutting(x, obj)
                p = self.pair(x) if np.ceil(obj - 1e-6) < self.nbest and self.slots < RF_MERGES else None
                if p is None:   # pruned (or no pair): the right nodes above the last left one undone, that one apart
                    while self.nodes and self.nodes[-1][3]: self.pop()
                    if not self.nodes: break   # the tree searched whole
                    self.right(); fresh = False
                else:
                    self.merge(*p); lefts += 1; fresh = True
                x, obj = self.cutting(*self.cg(False))
        except _RfStop:   # an LP out of time at the end: the search ends there, with its work counted
            pass
        return self.packing, self.work


class _RfStop(Exception):
    """_BinRF: an LP stopped at the search's end (end) by its time limit, or none begun with no time left."""


def _bin_triples(w, C, bound, limit, end):
    """Try a perfect packing by removing full triples, then partitioning a small remainder."""
    items = {}
    for i, v in enumerate(w.tolist()):
        items.setdefault(v, []).append(i)
    left = {v: len(items[v]) for v in sorted(items, reverse=True)}
    bins = np.empty(len(w), dtype=np.int64)

    def stop():
        nonlocal limit
        limit -= 1
        if end is not None and time.process_time() >= end: limit = -1
        return limit < 0

    def finish(unit, b):
        # A bit for each sum attainable by a suffix. Every open bin must still be fillable.
        rest = [v for v in left for _ in range(left[v])]
        if len(rest) > 32: return False
        room = [C // unit] * (bound - b)
        sums = [1] * (len(rest) + 1)
        mask = (1 << (C // unit + 1)) - 1
        for i in reversed(range(len(rest))):
            s = sums[i + 1]
            sums[i] = (s | s << (rest[i] // unit)) & mask

        def put(i):
            if i == len(rest): return True
            if stop(): return False
            v = rest[i] // unit
            for j, r in enumerate(room):
                if v > r or r in room[:j]: continue
                room[j] -= v
                if all(sums[i + 1] >> t & 1 for t in room) and put(i + 1):
                    bins[items[rest[i]].pop()] = b + j
                    return True
                room[j] += v
            return False
        return put(0)

    def match(unit, b, choices=None):
        if stop(): return False
        if choices is None:
            # At even capacity each odd item above half needs an odd partner below half.
            # With equal counts they pair one-to-one. Try completing each pair with one even item.
            if C & unit: return finish(unit, b)
            odd = [v for v in left if left[v] and v & unit]
            big = [v for v in odd if 2 * v > C]
            small = odd[len(big):]
            if sum(left[v] for v in big) != sum(left[v] for v in small): return finish(unit, b)
            choices = {v: [] for v in odd}
            gaps = sum(left[x] * (C - x) for x in big)
            total = sum(left[y] * y for y in small)
            for x in big:
                if stop(): return False
                for y in small:
                    z = C - x - y
                    if left.get(z):
                        p = x, y, z
                        choices[x].append(p)
                        choices[y].append(p)
            # Prefer partners taking the same share of the gap as in aggregate.
            for pairs in choices.values():
                if stop(): return False
                pairs.sort(key=lambda p: abs(gaps * p[1] - total * (C - p[0])))
        best = None
        for i, (v, pairs) in enumerate(choices.items()):
            if i % 64 == 63 and stop(): return False
            if not left[v]: continue
            live = [p for p in pairs if left[p[0]] and left[p[1]] and left[p[2]]]
            if not live: return False
            if best is None or len(live) < len(best):
                best = live
                if len(best) == 1: break
        if best is None: return match(2 * unit, b)   # the rest and the capacity now halve exactly
        for p in best:
            for v in p: left[v] -= 1
            if match(unit, b + 1, choices):
                for v in p: bins[items[v].pop()] = b
                return True
            for v in p: left[v] += 1
            if limit < 0: break
        return False

    if match(1, 0): return bound, bins


@_clocked
def binpack(sizes, capacity, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
            books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    One-dimensional bin packing: items of integer sizes 1 .. capacity into the fewest bins of that capacity.
    A walk starts from first fit decreasing. It fixes k bins and minimises the overflow (the sum over bins of the load
    above the capacity) by a tabu search: each iteration makes the best move (ties at random) that takes an item out of an
    overflowing bin, by a shift of one item to another bin, a swap with a smaller item of another bin, or a
    swap of a pair for one smaller item, ties broken by the largest gain in the sum of squared fills (best fit), the items
    taken from one overflowing bin drawn at random; a moved item is tabu for BIN_TMIN + U[0, BIN_TRANGE + its bin's
    items) iterations unless the move lowers the overflow below its lowest at k. When no move lowers the overflow, the
    region move on two bins comes first: the drawn bin and another with room for its overflow, their items (at most 20)
    split exactly by enumeration so that neither overflows, the first such bin from a random start. At zero overflow the packing is kept and the
    lightest bin dropped (its items put back largest first where they fit fullest, else in the lightest bin), k one
    less. This is the soft-constraint form: every item always has a bin, the capacity is the penalised constraint.
    Each lane also holds the fold of its packing with the run's best: the bins without overflow of both,
    fullest first, taken whole while disjoint, up to k = min(k, best - 1), the rest put back by best fit, then the
    tabu search; the packing before the fold comes back if the fold reached neither fewer bins nor a lower overflow.
    Fresh walks (own seeds) open as lanes of the loop; the odd lanes search the partial packing instead:
    every bin within capacity, the other items in a trash whose weight is
    minimised, the trash counting as packed when it splits exactly into two bins (so k is three below the fewest bins
    found). Its tabu search swaps up to two items of a bin for one or two trash items not tabu (the best by the trash's
    weight, ties at random; the items put into the trash tabu for BIN_TMIN + U[0, BIN_TRANGE) iterations; an item weighs
    its size plus BIN_RISE for each time it entered the trash), and every
    BIN_PACK iterations each bin takes the heaviest subset of its items and the trash that fits (subset sums).
    Skip the LP when first fit decreasing attains the lower bound and meets the target.
    When first fit decreasing's bins are above the bound (and pricing and rounding each fit BIN_RF_CELLS cells),
    try a perfect packing by parity on whole-bin totals (_bin_triples), then the root, relax-and-fix,
    branch-and-price and cuts (_BinRF; with cpu_limit within BIN_RF of
    it, else BIN_RF of num_steps at BIN_RF_UNIT of its work a nominal second) from those bins: a packing at the bound is the
    run's first best and no LP follows; else its best packing is the first best when better than the dive below.
    Before the walks, the Gilmore-Gomory LP by column generation and its dive (_bin_lp; with cpu_limit, within
    BIN_LP_CPU of it; the dive of a root LP solved by then runs on to the end): the dive's packing is the run's
    first best, which the walks' folds take. When the dive is above the goal, the root LP is solved on toward its
    optimum and _bin_cover packs at the goal from the patterns whose reduced cost fits the gap (both within
    BIN_COVER of cpu_limit and the run's end); a cover found is the first best. The first lane also holds, ahead of its walk (which
    first runs up to BIN_WALK_FIRST of a nominal second within num_steps), a tree over the dives (_lp_tree): a node's
    children fix the LP's whole patterns together, else one bin of one of its BIN_DIVE_TRY most used; a node whose
    rest first fit decreasing packs at its bound is a leaf; a node is pruned once its fixed bins plus its rest's LP
    bound rounded up reach the run's best; from its pass TREE_DIVE_FROM the tree gives way to random dives from the
    root (a child of rank r drawn with weight TREE_DRAW^r); where the sizes fill whole bins exactly and number
    BIN_LP_STEEP or more, from its second pass, each from the root LP's own dictionary, a pruned child giving way to
    the next drawn, and there the dive and the tree fix a bin of the size above C / 2 whose gap has the fewest exact
    completions, by the LP's patterns holding it.
    num_steps is the budget in counted work (move evaluations) over all lanes, none past it once a first packing is
    held (binpack.c checks each part of an iteration, fold or drop before it is done); cpu_limit > 0 also ends the run
    after that many seconds of process CPU, read at slice ends. target: the run ends as soon as the bins reach it; by
    default the maximum of L2, the capacity thresholds and the LP bound rounded up. Returns (bins, bin of each
    item in 0 .. bins - 1). books, a dict when given, gets "bound", "lp" (Farley's bound on the number of bins,
    None if unverified), "dive" (the dive's bins),
    "rf" (the relax-and-fix's bins, when it ran), "spent", "log" ((work, bins) at each fall), "lanes" and "walks"
    (iterations, drops, folds, kept folds, work, bins and overflow now per walk).
    """
    t0 = _entry_t0()   # the setup counts against cpu_limit
    w = np.asarray(sizes)
    # A bin can never hold more than the total allowed size. Keep its capacity representable by C int.
    C = min(int(capacity), 2**31 - 1)
    if w.ndim != 1 or w.size < 1 or w.dtype.kind not in "iu":
        raise ValueError("sizes must be a non-empty 1-d array of integers")
    if C < 1 or (w < 1).any() or (w > C).any() or w.size >= 2**31 or int(w.sum()) >= 2**31:
        raise ValueError("sizes must lie in 1 .. capacity and sum below 2^31")
    _check_budget(num_steps, seed, cpu_limit)
    n = w.size
    wf = np.ascontiguousarray(w, dtype=np.int32)
    # Every load is a multiple of the common unit. Discard the unusable tail before sizing pricing tables.
    unit = int(np.gcd.reduce(wf))
    if unit > 1:
        wf, C = wf // unit, C // unit
    bound = _bin_bound(wf, C)
    goal = float(bound if target is None else int(target))

    sz, d = np.unique(wf.astype(np.int64), return_counts=True)
    order = np.argsort(-wf, kind="stable").astype(np.int32)

    def pack(fixed):   # the bins (pattern, count) as items' bins, the rest by first fit decreasing: (bins, bin of each item)
        bin_of = np.full(n, -1, dtype=np.int32)
        end = np.cumsum(d[::-1])[::-1]   # each size takes its last remaining item first
        k = 0
        for a, c in fixed:
            bins = np.arange(k + c - 1, k - 1, -1, dtype=np.int32)
            for j in np.flatnonzero(a):
                hi = end[j]
                end[j] -= c * a[j]
                bin_of[order[end[j]:hi]] = np.repeat(bins, a[j])
            k += c
        if (bin_of < 0).any():
            k = _lib.uhps_bin_fill(n, wf, C, order, bin_of, np.empty(n, dtype=np.int32))
        return k, bin_of.astype(np.int64)

    budget = _Phase(num_steps, cpu_limit, t0)
    rf = perfect = None
    settled = bound in (1, n)
    oversized = 1 + len(sz) + bound > _bin_rows(len(sz))
    can_fix = not settled and (int(np.minimum(d, C // sz).sum()) + 1) * (C + 1) <= BIN_RF_CELLS
    if not settled and (can_fix or (bound <= goal and len(sz) * (C + 1) <= BIN_LP_CELLS)):
        start = _ffd_types(sz, d, C)
        count = sum(c for _, c in start)
        settled = count == bound
        # Bound the recursion, the pair lists and the suffix bitsets. Leave most of the budget for the LP.
        if (count > bound and (can_fix or oversized) and bound <= 512 and n <= 2048
                and C <= 2**18 and C % 2 == 0 and sz @ d == bound * C):
            perfect = _bin_triples(wf, C, bound, min(4096, num_steps // 10000), budget.part(0.05).deadline or None)
        # Rounding expands the bins into pattern rows, then stacks a copy to undo the merges.
        if perfect is None and can_fix and count > bound and 2 * count * (len(sz) + RF_MERGES) <= BIN_RF_CELLS:
            opening = budget.part(BIN_RF)
            rf, _ = _BinRF(sz, d, C, start, bound, opening.work * BIN_RF_UNIT / BIN_UNIT,
                           opening.deadline or None).search()
            rf = (sum(c for _, c in rf), pack(rf)[1])
    if perfect is not None or (settled and bound <= goal) or (rf is not None and rf[0] <= bound):
        lp, dive, node, lpwork = float(bound), perfect or rf, None, None
    else:
        lp, dive, node, lpwork = _bin_lp(sz, d, C, BIN_CG, budget.part(BIN_LP_CPU).deadline or None, int(seed),
                                         pack, end=budget.deadline or None)
        if rf is not None and (dive is None or rf[0] < dive[0]): dive = rf
    if dive is not None: dive = dive[1]
    if target is None: goal = float(max(bound, int(np.ceil(lp - 1e-6))))
    if node is not None and np.ceil(lp - 1e-6) <= goal < dive.max() + 1:   # a cover of the goal's patterns
        until = min(time.process_time() + budget.part(BIN_COVER).seconds, budget.deadline) if cpu_limit > 0 else None
        pi = node.prices(until)
        cover = None if pi is None else _bin_cover(sz, d, C, pi, int(goal), until)
        if cover is not None: dive = pack(cover)[1]
    tree = None if node is None else (lambda: _tree_move(node, lambda b: b, lpwork, BIN_UNIT / BIN_LP_UNIT, [np.inf],
                                                         draw=np.random.default_rng(int(seed)), end=_end(cpu_limit, t0)))
    c = _BinAssign(n, wf, C, goal, dive, tree)
    x = _run(assign=n, cost=c, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit, target=goal, books=books)
    if unit > 1 and np.bincount(x, weights=w).max() > capacity:
        raise RuntimeError("a bin exceeds the original capacity")
    if books is not None:
        books.update(_bin_certificates(sz, d, C, c.result, bound, lp, node), dive=None if dive is None else int(dive.max() + 1))
        if rf is not None: books.update(rf=rf[0])
    return c.result, x.astype(np.int64)


class _BinAssign(_Assign):
    """binpack()'s pricer (run()'s assign form): binpack.c's tabu walk on K bins (a bin per item), its fold with the
    run's best then its search; with the LP's tree (tree: the move's maker) the tree ahead of lane 0's moves and an
    idle move ahead of the others', lane 0's walk first given a short slice; the first state the better of lane 0's
    first walk and the LP's dive, one at the goal ending the run; the best's bins renumbered and counted (uhps_bin_check)."""
    pre, settle, tree_slot = "bin", True, 0
    keys = ("iterations", "drops", "folds", "fold_kept", "work", "bins", "overflow")

    def __init__(self, n, wf, C, goal, dive, tree):
        self.n, self.wf, self.C, self.goal, self.dive, self.tree = n, wf, C, goal, dive, tree
        self.unit = BIN_UNIT
        self.fold = _fold_slice(self.pre, lambda h, x, e, left: _lib.uhps_bin_fold(h, x, int(e), left),
                                repeat=False, stop_at_refusal=True)

    def new(self, k, seed, num_steps, cpu_limit):   # a walk of seed + k * 2^32: the tabu search and the fold
        refused = _lib.uhps_cap_refused()
        h = _lib.uhps_bin_new(self.n, self.wf, self.C, seed, BIN_TMIN, BIN_TRANGE, k % 2,
                             int(self.goal), BIN_PACK, BIN_RISE)
        if not k and self.tree is not None and _lib.uhps_cap_refused() == refused:
            _lib.uhps_bin_slice(h, int(BIN_UNIT * BIN_WALK_FIRST))
        return h

    def first(self, hs):
        b0, x = self.best(hs[0])
        e = float(b0)
        if self.dive is not None and self.dive.max() + 1 < e:   # the LP's dive
            e, x = float(self.dive.max() + 1), self.dive.astype(np.int32)
        return e, x, int(_lib.uhps_bin_work(hs[0]))

    def state(self, x):   # bins numbered 0 .. bins - 1
        _, x = np.unique(np.ascontiguousarray(x, dtype=np.int32), return_inverse=True)
        return np.ascontiguousarray(x, dtype=np.int32)

    def check(self, x, e):
        k = int(_lib.uhps_bin_check(self.n, self.wf, self.C, x))
        if k != int(e):
            raise RuntimeError(f"the best packing checks as {k} bins, the search's best {e}")
        self.result = k



CUT_ITEMS = 5000         # cutstock(): demands summing to at most this many items run binpack()'s walks on the items
CUT_FREE = 2             # on types: the bins released to binpack() hold this many times the waste of the rolls above the bound
CUT_REPACK = 0.3         # on types: binpack()'s share of the budget left after the dive (the tree's the rest)


def _patterns(x, types, k, m):
    """A packing of pieces (x the bin of each, types its type among m) in k bins as (the distinct patterns, one row
    each with the pieces of each type; the bins cut by each)."""
    P = np.zeros((k, m), dtype=np.int64)
    np.add.at(P, (x, types), 1)
    return np.unique(P, axis=0, return_counts=True)


@_clocked
def cutstock(sizes, demands, capacity, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0,
             target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray, np.ndarray]:
    """
    One-dimensional cutting stock: demands[j] pieces of length sizes[j] (distinct integers 1 .. capacity) cut from the
    fewest rolls of length capacity. Total requested length must be below 2^62. The model by item type uses
    Gilmore and Gomory's LP over the
    types, its knapsack pricing bounded by the demands, first fit decreasing a type at a time with bins of equal content
    kept as one pattern and count, and a dive that fixes the LP's patterns with their multiplicity (_bin_lp). When the
    demands sum to at most CUT_ITEMS and the total length divided by the sizes' GCD is below 2^31,
    binpack() packs the individual pieces. Otherwise the dive is the start; its bins of most waste (fullest last, holding CUT_FREE times the waste of the
    rolls above the bound, at most CUT_ITEMS pieces) are released and their pieces packed by binpack() with the share
    CUT_REPACK of the budget left, aiming at the bound; then the tree over the dives (_lp_tree, as in binpack()) runs on
    the types until the budget ends, the bins reach the bound or the tree is searched whole. num_steps and cpu_limit as in
    binpack() (the tree's LP work counted at BIN_UNIT / BIN_LP_UNIT). target: the run ends once the rolls reach it; by
    default the maximum of L2, the capacity thresholds and the LP bound rounded up. Returns (rolls, patterns: one row per distinct cutting
    pattern, pieces of each type; counts: rolls cut by each pattern). books, a dict when given, gets on types "bound",
    "lp" (a bound on rolls, None if unverified), "dive", "nodes" (LP solves in the tree) and "spent" (the LP's work),
    else binpack()'s books.
    """
    t0 = _entry_t0()   # the setup counts against cpu_limit
    s, q, C = np.asarray(sizes), np.asarray(demands), int(capacity)
    if s.ndim != 1 or s.size < 1 or s.shape != q.shape or s.dtype.kind not in "iu" or q.dtype.kind not in "iu":
        raise ValueError("sizes and demands must be non-empty 1-d integer arrays of one length")
    if C < 1 or (s < 1).any() or (s > C).any() or (q < 1).any() or np.unique(s).size != s.size:
        raise ValueError("sizes must be distinct, in 1 .. capacity; demands at least 1")
    total = sum(int(a) * int(b) for a, b in zip(s, q))
    if total >= 2**62:
        raise ValueError("the total length must stay below 2^62")
    s, q = s.astype(np.int64), q.astype(np.int64)
    _check_budget(num_steps, seed, cpu_limit)
    m, n = s.size, int(q.sum())
    original = s
    # Recover the piece solver or type pricing. No pattern can use the tail below one common unit.
    if n <= CUT_ITEMS or m > 1:
        unit = int(np.gcd.reduce(s))
        if unit > 1:
            s, C, total = s // unit, C // unit, total // unit
    if n <= CUT_ITEMS and total < 2**31:
        k, x = binpack(np.repeat(s, q), C, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit, target=target, books=books)
        pats, cnt = _patterns(x, np.repeat(np.arange(m), q), k, m)
        if s is not original and (pats @ original > capacity).any():
            raise RuntimeError("a pattern exceeds the original capacity")
        return k, pats, cnt.astype(np.int64)
    o = np.argsort(s, kind="stable")
    sz, d = s[o], q[o]
    bound = _bin_bound(sz, C, d)

    def out(fixed):   # the bins (pattern, count), the rest by first fit decreasing on types
        rest = d - sum(c * a for a, c in fixed) if fixed else d
        g = list(fixed) + _dense_types(_ffd_types(sz, rest, C), m)
        return sum(c for _, c in g), g

    budget = _Phase(num_steps, cpu_limit, t0)
    lp, dive, node, lpwork = _bin_lp(sz, d, C, BIN_CG, budget.part(BIN_LP_CPU).deadline or None, int(seed), out,
                                     once=True, end=budget.deadline or None)
    k, g = dive if dive is not None else out([])
    goal = max(bound, int(np.ceil(lp - 1e-6))) if target is None else int(target)
    nodes = 0

    def repack():   # release the bins of most waste and repack their pieces toward the goal
        nonlocal k, g
        rel, kept, R, W = np.zeros(m, dtype=np.int64), [], 0, 0
        for i in np.argsort([int(a @ sz) for a, _ in g], kind="stable"):   # fullest last
            a, c = g[i]
            waste = C - int(a @ sz)
            t = 0 if waste == 0 else min(c, -(-(CUT_FREE * (k - goal) * C - W) // waste),
                                          (CUT_ITEMS - int(rel.sum())) // max(1, int(a.sum())),
                                          (2**31 - 1 - int(rel @ sz)) // max(1, C - waste))   # binpack()'s total length
            t = max(t, 0)
            rel += t * a; R += t; W += t * waste
            if c > t: kept.append((a, c - t))
        if R < 2: return
        rest = cpu_limit - (time.process_time() - t0)
        kb, x = binpack(np.repeat(sz, rel), C, num_steps=max(1, int(CUT_REPACK * num_steps)), seed=seed,
                        cpu_limit=max(0.01, CUT_REPACK * rest) if cpu_limit > 0 else 0.0, target=R - (k - goal))
        if kb < R:
            u, cnt = _patterns(x, np.repeat(np.arange(m), rel), kb, m)
            k, g = k - R + kb, kept + [(a, int(c)) for a, c in zip(u, cnt)]

    if k > goal:
        repack()
    if node is not None and k > goal:
        late = lambda: cpu_limit > 0 and time.process_time() - t0 >= cpu_limit
        own = [np.inf]
        tree = _tree_move(node, lambda b: b, lpwork, BIN_UNIT / BIN_LP_UNIT, own, budget=num_steps,
                          draw=np.random.default_rng(int(seed)), end=lambda: own[0] <= goal or late())
        k, g = _planned((k, g, 0), [tree], int(num_steps), unit=BIN_UNIT, target=goal, end=late)
        nodes = node.visits
    merged = {}
    for a, c in g:
        key = a.tobytes()
        merged[key] = (a, merged.get(key, (a, 0))[1] + c)
    pats = np.zeros((len(merged), m), dtype=np.int64)
    pats[:, o] = np.array([a for a, _ in merged.values()], dtype=np.int64).reshape(len(merged), m)
    cnt = np.array([c for _, c in merged.values()], dtype=np.int64)
    if (pats < 0).any() or (cnt <= 0).any() or (pats @ original.astype(object) > capacity).any() or \
            (cnt.astype(object) @ pats != q).any() or sum(map(int, cnt)) != k:
        raise RuntimeError("the best cutting plan does not check")
    if books is not None:
        books.update(_bin_certificates(sz, d, C, k, bound, lp, node), dive=None if dive is None else int(dive[0]), nodes=nodes,
                     spent=0 if lpwork is None else int(lpwork() * (BIN_UNIT / BIN_LP_UNIT)))
    return k, pats, cnt
