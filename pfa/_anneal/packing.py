"""Packing and cutting stock."""
import bisect
import heapq
import math
import time

import numpy as np

from .bindings import _lib
from .choice import _check_choices
from .drive import _Move
from .graphs import _KernelSubset
from .loop import _check_budget, _clocked, _cpu_end, _end, _entry_t0, _idle, _lp_tree, _report, _tree_move
from .run import _Assign, _Order, _run

BP2_TP = 1.0            # the acceptance's temperature: BP2_TP x the mean item area
BP2_UNIT = 3e7          # counted work (free rectangles read, items decoded) in the loop's nominal second
BP2_FF = 0.0            # oriented: the skyline decode (GDA's), the order's first BP2_FF x n items placed in turn
BP2_SKY_N = 2000        # the skyline decode up to this many items (its decode costs about n^2 times the positions)
BP2_SHOT = 2            # the skyline decode: the bound tried first (GDA's goal) where the first packing is this near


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
        if _lib.pfa_bin_fill(len(w), span, length, order, bins, load) == lb:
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
    the weights of the items left out by one. Oriented, up to BP2_SKY_N items: the order decoded by GDA's
    SequencePack (Wei, Oon, Zhu, Lim 2013; imported): on the bins' skylines, the first BP2_FF x n items in turn at
    their best positions, then repeatedly the best pair of a remaining item and a position (by the position holding
    no other item, the waste left, the sides touching); the first packing the fewest bins from the bound whose
    decode of the items by decreasing area leaves nothing out; GDA's ForcePack (imported) on the walk's best order
    decoded with GDA's three shares in turn (BP2_FF 0, 1/2, 1), at each K and then as often as the moves' work
    allows: every bin and pair of bins with every item left out repacked into those bins by TabuPack, taken when
    less is left out. When projection gives a stronger bound, binpack() can first pack columns of tall items
    or rows of wide ones. At the one-bin bound the largest item is also tried last. The first force can start in
    longest-side order. Small squeezes first try direct assignment and separating overlaps by moving items right
    or up. A stalled repair can raise the weights of omitted items locally once. K first the bound
    (GDA's goal) where the first packing is at most BP2_SHOT bins above it.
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
        _check_budget(num_steps, seed, cpu_limit)
        grid = _bp2_grid(wi, hi, int(W), int(H), lb)
        if grid is not None:
            exact = lb, grid
    elif columns and ffr >= 0 and num_steps >= 20 * n * n and (not cpu_limit or cpu_limit >= 1):
        _check_budget(num_steps, seed, cpu_limit)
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
    per item). Its second move the join (_bp2_join), no take; with the skyline decode the walks read the CPU limit."""
    pre, take = "bp2", None
    setup = 0

    def __init__(self, wi, hi, W, H, rot, lb, ffr):
        self.unit = BP2_UNIT
        self.n, self.wi, self.hi, self.W, self.H, self.rot, self.lb = len(wi), wi, hi, W, H, rot, lb
        self.ffr, self.deadline = ffr, ffr >= 0
        if ffr >= 0:
            self.first, self.settle = self._opening, True
        self.fold = _bp2_join

    def _opening(self, hs):
        """End at a proven first packing before starting the move loop."""
        k, x = self.best(hs[0])
        return (k, x, self.setup) if k == self.lb else (np.inf, None, self.setup)

    def new(self, k, seed, num_steps, cpu_limit):   # lanes after the first from a random order
        return _lib.pfa_bp2_new(self.n, self.wi, self.hi, self.W, self.H, self.rot, self.lb, seed, BP2_TP, int(k > 0),
                                self.ffr, BP2_SHOT)

    def best(self, h):
        bx = np.empty(5 * self.n, dtype=np.int32)
        return _lib.pfa_bp2_best(h, bx), bx

    def valid(self, x):
        return len(x) == 5 * self.n and sorted(x[:self.n].tolist()) == list(range(self.n))

    def check(self, x, e):   # the placement fills its e bins, nothing left out
        pl = np.asarray(x[self.n:]).reshape(self.n, 4).astype(np.int64)
        if pl[:, 0].min() < 0 or len(np.unique(pl[:, 0])) != int(e) or pl[:, 0].max() + 1 != int(e):
            raise RuntimeError("the best placement does not fill its bins")
        self.result = int(e), pl


def _bp2_join(h, e, x, left):
    """binpack2d()'s second move of a lane: the walk joins the run's count (e bins, its packing x) when its own packing
    takes more bins (pfa_bp2_join), then its slice for what is left (none once the join took it all)"""
    w0 = _lib.pfa_bp2_work(h)
    if x is not None:
        _lib.pfa_bp2_join(h, np.ascontiguousarray(x, dtype=np.int32), int(e))
    if left > _lib.pfa_bp2_work(h) - w0:
        _lib.pfa_bp2_slice(h, left - (_lib.pfa_bp2_work(h) - w0))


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
RF_MF = 400.0          # _bin_rf: a pattern's cost in the LP (SSBCP's scale)
RF_COLS = 1000         # _bin_rf: the most patterns a pricing round adds
RF_MERGES = 256        # _bin_rf: the most merged sizes in use at once (its tree's depth in merges)
RF_EVERY = 10          # _bin_rf: a relax-and-fix block at every this many merges made
RF_PATIENCE = 32       # _bin_rf: its work ends at this many times the root's
RF_IPM = 20            # _bin_rf: an interior point iteration's work in simplex pivots (0: no re-solve by it)
RF_CUTS = 20           # _bin_rf: the most subset-row cuts a round adds (0: none)
RF_ROUNDS = 10         # _bin_rf: the most rounds of cuts at a node
RF_IDLE = 100          # _bin_rf: a cut is dropped after this many LPs at price 0


def _bin_bound(w, C, d=None):
    """Martello and Toth's L2. Items above C - a need a bin each. The remaining items of size at least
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
    return int(np.max(count[-1] - count[hi] + np.maximum(count[hi] - count[mid], bins)))


def _bin_certificates(sz, d, C, count, bound, lp, node):
    """The integer L2 bound suffices unless Farley claims more bins."""
    from .certificates import checked

    def farley():
        # Use the existing knapsack on integers. Even C copies sum exactly
        # in binary64, and the DP's tie tolerance cannot bridge a unit.
        price = np.rint(np.asarray(node.dual, float) * (2**51 // C))
        if price.shape != sz.shape or not np.max(abs(price)) <= 2**52 // C:
            return False
        best = int(_lib.pfa_lp_knap(len(sz), sz, price, np.minimum(d, C // sz), C, np.empty_like(sz)))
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


def _bin_lp(sz, d, C, rounds, stop, seed, out, once=False, end=None, like=None):
    """Gilmore and Gomory's LP by column generation: rows the sizes sz (ascending, demands d), columns the patterns
    (counts that fit a bin). Its dual (a price per size, every pattern priced at most 1, the demands' price maximised)
    is solved by a simplex on a dictionary over the prices: from the slack basis of the singletons and first fit
    decreasing's bins, primal simplex (Dantzig's column), then the dual simplex after each added pattern (the leaving
    row the most negative; with BIN_LP_STEEP sizes or more, or a total size that is a multiple of C (every packing at
    the size bound then fills its bins and the prices s / C are optimal wherever the LP reaches that bound: a
    degenerate LP), in the LP and its dive, by dual steepest edge read on the dictionary's rows), both in C
    (pfa_lp_primal, pfa_lp_dual; the right-hand sides and the objective perturbed by 1e-7, Bland's rule after 2m
    pivots of a call; after 8m the dictionary is built afresh). The pricing oracle is the bounded knapsack
    (pfa_lp_knap) of the prices (on the LPs that take the steepest edge, smoothed toward the prices of the best
    Farley bound so far, BIN_LP_SMOOTH of those and the rest the LP's: Wentges); its best pattern is
    added when it prices above 1 at the LP's prices (else the pricing is tried again nearer the LP's, halving that
    share, and with the LP's own a pattern that does not price out ends the LP; with the smoothing, up to BIN_LP_MORE
    more join it while they price out: the best at the LP's own prices, Farley's bound read at those prices too, then
    each the best at them over the sizes in none of the patterns so far), while Farley's bound and the LP round up to
    different bin counts. Then the dive: the patterns the LP uses at least once are fixed, their items' demand
    taken off, and the LP solved again from its basis on the rest, until first fit decreasing packs the rest within the
    first LP's bins rounded up or every item has a bin; when the LP uses none whole, its BIN_DIVE_TRY most used are
    tried in turn, one bin each, the first kept whose rest's LP still rounds up to the first LP's bins (else the last);
    the tree (_lp_tree over node) searches from there, its first root solve from the LP's dictionary as it stood before
    the dive. Where the sizes fill whole bins exactly and number BIN_LP_STEEP or more, a dead end of a perfect packing
    shows only many bins below the step that made it, past the reach of the tree's later passes in the budget: every
    root solve starts from that dictionary, the random dives follow the first pass (node.dive_from 1) and a pruned child
    gives way to the next drawn (node.give_way); there the dive's step and the tree's children are the LP's patterns
    (most used first, at most BIN_DIVE_TRY) holding the size above C / 2 whose bin's gap has the fewest exact
    completions by the sizes up to C / 2 left (subsets summing to it, counted over the loads): the exact cover's most
    constrained first, as the gaps with many completions, filled first, spend the small sizes the others need. With
    BIN_LP_STEEP sizes or more, once the dive's rest holds at most half the sizes, the rest is handed to a fresh LP and
    dive on the sizes it holds (this function on them, its steepest edge and redive as here: like), whose bins end the
    dive (a pivot runs over the whole dictionary, most of whose rows and columns the rest no longer needs). At most
    `rounds` pricing rounds in all and, with stop, until that process time (the dive of a root LP solved by then until end instead). Bins are kept as (pattern, count); out(bins)
    -> (bins used, the state) completes a dive's bins (the rest by first fit decreasing). once: first fit decreasing's
    distinct patterns enter the dictionary once each (also when one row per bin would exceed the dictionary budget).
    end: the process time at which a tree node's
    solve stops (None: none). like: (steep, redive) given instead of read from the sizes. node.prices(until): the root
    LP solved on toward its optimum (on a copy of its dictionary as it stood before the dive) until that process time,
    its prices divided by the most a pattern is worth at them (Farley's: no pattern prices above 1), or None when its
    simplex gave up. Returns (Farley's lower bound, the dive's (bins, state), the tree's node, the LP's work; None for
    the last three when the knapsack table or the initial dictionary would be too large)."""
    sz, d = np.asarray(sz, dtype=np.int64), np.asarray(d, dtype=np.int64)
    m = len(sz)
    rows = _bin_rows(m)
    if (C + 1) * m > BIN_LP_CELLS: return float(sz @ d) / C, None, None, None
    rng = np.random.default_rng(seed)
    st = {}   # buf (row 0 the objective; row r: its basic variable = T[r, 0] + T[r, 1:] . the nonbasic ones), R rows,
              # row_of / col_of (a price's row when basic, its column when not),
              # labels (j < m a price, m + p pattern p's slack)
    left, work, lim = [rounds], [0], [stop]

    def late():
        return lim[0] is not None and time.process_time() > lim[0]

    def add(a):   # the row 1 - a . price >= 0 in the nonbasic variables
        buf, R = st["buf"], st["R"]
        if R == len(buf):
            if R == rows: return False
            new = np.empty((min(2 * R, rows), m + 1))
            new[:R] = buf
            buf = st["buf"] = new
            st["lab_b"] = np.concatenate((st["lab_b"], st["lab_b"]))
        r = np.zeros(m + 1)
        for j in np.flatnonzero(a):
            if st["row_of"][j] >= 0: r -= a[j] * buf[st["row_of"][j]]
            else: r[st["col_of"][j]] -= a[j]
        r[0] += 1.0 + 1e-7 * rng.random()
        buf[R] = r; st["R"] = R + 1; st["lab_b"][R] = m + len(st["pats"]); st["pats"].append(a)
        return True

    def objective(dem):   # row 0 for the demands (perturbed)
        dem = dem * (1 + 1e-7 * rng.random(m))
        T, row_of, col_of = st["buf"], st["row_of"], st["col_of"]
        b = row_of >= 0
        T[0] = dem[b] @ T[row_of[b]] if b.any() else 0.0
        T[0, col_of[~b]] += dem[~b]

    done = np.zeros(1, dtype=np.int32)

    def fits(cost, count=1):
        """How many pivots or pricing tables fit in the tree's remaining LP work."""
        if node.limit is not None:
            count = min(count, (node.limit - work[0]) // cost)
            node.refused = count == 0
        return count

    def simplex(f, *a):   # Bland's rule after 2m pivots, stop after 8m to bound the cost of degeneracy
        it = 0
        cost = st["R"] * (m + 1) + BIN_LP_CALL
        while it < 8 * m:
            chunk = fits(cost, min(BIN_LP_CHUNK, 8 * m - it))
            if not chunk: return False
            k = f(st["buf"], st["R"], m + 1, st["lab_b"], st["lab_n"], st["row_of"], st["col_of"], it, 2 * m,
                  chunk, *a, done)
            it += int(done[0])
            work[0] += int(done[0]) * cost
            if k: return k > 0
            if late(): return False
        return False

    primal = lambda: simplex(_lib.pfa_lp_primal)
    dual = lambda: simplex(_lib.pfa_lp_dual, int(cold[0]))
    exact = int(sz @ d) % C == 0
    steep, redive = like or (m >= BIN_LP_STEEP or exact, exact and m >= BIN_LP_STEEP)
    shrink = like is not None or m >= BIN_LP_STEEP
    cold = [steep]   # the LP and its dive (dual steepest edge, smoothed pricing); False in the tree's nodes

    def build(dem, seeds):   # one objective row, singletons, first fit's bins and the seed patterns
        groups = _ffd_types(sz, dem, C)
        # Equal bins impose the same inequality. Keep their independent perturbations where they fit.
        count = len(groups) if once else sum(c for _, c in groups)
        tight = 1 + m + count + len(seeds) > rows
        # First fit already bounds the price of every size in demand. Leave room to price new patterns.
        singles = np.flatnonzero(dem == 0) if tight else range(m)
        need = 1 + len(singles) + (len(groups) if tight else count) + len(seeds)
        if need > rows: return False
        size = min(rows, max(2 * m + 64, need))
        st.update(buf=np.zeros((size, m + 1)), R=1, row_of=-np.ones(m, dtype=np.int64),
                  col_of=np.arange(1, m + 1, dtype=np.int64),
                  lab_b=-np.ones(size, dtype=np.int64), lab_n=np.arange(m, dtype=np.int64), pats=[])
        for j in singles:
            a = np.zeros(m, dtype=np.int64); a[j] = 1; add(a)
        for a, c in _dense_types(groups, m):
            for _ in range(1 if once or tight else c): add(a)
        for a in seeds: add(a)
        objective(dem.astype(float))
        return primal()

    def solve(dem, whole=False):   # column generation on the demands (whole: to the LP's optimum, else until
                                   # Farley's bound and the LP round up alike); (Farley's bound, False: gave up)
        cap = np.ascontiguousarray(np.minimum(dem, C // sz), dtype=np.int64)
        lb, pc, al = 0.0, None, BIN_LP_SMOOTH if cold[0] else 0.0
        cost = m * (C + 1) + BIN_LP_CALL
        while left[0] > 0 and not late():
            if not fits(cost): return lb, False
            left[0] -= 1
            p = np.zeros(m)
            b = st["row_of"] >= 0
            p[b] = np.maximum(st["buf"][st["row_of"][b], 0], 0.0)
            q = p if pc is None or al == 0 else al * pc + (1 - al) * p
            a = np.zeros(m, dtype=np.int64)
            K = _lib.pfa_lp_knap(m, sz, q, cap, C, a)
            work[0] += cost
            if float(dem @ q) / max(K, 1.0) > lb: lb, pc = float(dem @ q) / max(K, 1.0), q
            if not whole and np.ceil(lb - 1e-6) >= np.ceil(st["buf"][0, 0] - 1e-6): break
            if a @ p <= 1.0 + 1e-6:   # no pattern prices out at the LP's prices: optimal, else priced again nearer them
                if q is p: break
                al = al / 2 if al > 0.05 else 0
                continue
            al = BIN_LP_SMOOTH if cold[0] else 0.0
            if not add(a): return lb, False
            # Smoothed pricing also tries the LP's own prices, then the sizes unused so far.
            for t in range(BIN_LP_MORE if q is not p else 0):
                if not fits(cost): return lb, False
                b = np.zeros(m, dtype=np.int64)
                K = _lib.pfa_lp_knap(m, sz, p, cap, C, b)
                work[0] += cost
                if t == 0 and float(dem @ p) / max(K, 1.0) > lb: lb, pc = float(dem @ p) / max(K, 1.0), p
                if K <= 1.0 + 1e-6 or (b == a).all(): break
                if not add(b): return lb, False
                p = np.where((a > 0) | (b > 0), 0.0, p)
            if not dual(): return lb, False
        if dem is d and not whole:
            node.dual = pc   # keep the root bound's prices across the dive and the tree
        return lb, True

    def used():   # the LP's count of each pattern (its slack's reduced cost)
        x = np.zeros(len(st["pats"]))
        for c, lab in enumerate(st["lab_n"]):
            if lab >= m: x[lab - m] = max(-st["buf"][0, c + 1], 0.0)
        return x

    nb = lambda fixed: sum(c for _, c in fixed)
    big = np.flatnonzero(2 * sz > C)   # sizes above C / 2: a bin each

    def tight(res):   # with redive: the size above C / 2 left whose bins can be completed exactly in the fewest ways
        on = big[res[big] > 0]          # (subsets of the sizes up to C / 2 left summing to its gap; None: none left)
        if not len(on): return None
        N = np.zeros(C + 1); N[0] = 1.0
        for j in np.flatnonzero((2 * sz <= C) & (res > 0)):
            s, M = int(sz[j]), N.copy()
            for t in range(1, int(min(res[j], C // sz[j])) + 1):
                M[t * s:] += N[:C + 1 - t * s]
            N = M
        return int(on[np.argmin(N[C - sz[on]])])

    def mrv(x, res):   # with redive: the LP's patterns holding tight()'s size, most used first; None: no such size
        j = tight(res)
        if j is None: return None
        return [int(r) for r in np.argsort(-x, kind="stable") if x[r] > 1e-6 and st["pats"][r][j] > 0][:BIN_DIVE_TRY]

    pats = {}   # the tree's patterns by their bytes

    def node(path):   # the tree's node (_lp_tree): the patterns of `path` fixed (a bin each, cut to what is left)
        left[0], lim[0], cold[0] = rounds, end, False
        if not path and root:   # the root's first solve (with redive each): its dictionary before the dive
            st.update({k: (v.copy() if hasattr(v, "copy") else v) for k, v in root.items()})
            if not redive: root.clear()
        res, fixed = d.copy(), []
        for ch in path:
            for key, c in ch:
                res = _take(pats[key], c, res, fixed)
        if not res.any():
            return nb(fixed), None, out(fixed)
        objective(res.astype(float))
        ok = primal()
        more, ok = solve(res) if ok else (0.0, False)
        if not ok:   # the dictionary afresh on the rest, the patterns the LP used as seeds
            if node.refused: return None
            x = used()
            seeds = [np.minimum(st["pats"][r], res) for r in np.flatnonzero(x > 1e-6)]
            ok = build(res, [a for a in seeds if a.any()])
            more, ok = solve(res) if ok else (0.0, False)
            if not ok: return None
        bound = nb(fixed) + int(np.ceil(more - 1e-6))
        g = _ffd_types(sz, res, C)
        if nb(fixed) + nb(g) <= bound:   # first fit decreasing packs the rest at the bound
            return bound, None, out(fixed + _dense_types(g, m))
        x = used()
        on = np.flatnonzero(x > 1e-6)
        if (np.abs(x[on] - np.round(x[on])) < 1e-6).all():   # an integral optimum: a packing
            f2, r2 = list(fixed), res
            for r in on:
                r2 = _take(st["pats"][r], int(round(x[r])), r2, f2)
            if not r2.any(): return bound, None, out(f2)

        def key(r):
            a = np.minimum(st["pats"][r], res); k = a.tobytes(); pats[k] = a
            return k
        tops = mrv(x, res) if redive else None
        if tops is not None: return bound, [((key(r), 1),) for r in tops], None
        kids = []
        whole = [(key(r), int(np.floor(x[r] + 1e-6))) for r in on if x[r] >= 1 - 1e-6]
        if whole: kids.append(tuple(whole))
        for r in np.argsort(-x, kind="stable")[:BIN_DIVE_TRY]:
            if x[r] > 1e-6 and ((key(r), 1),) not in kids: kids.append(((key(r), 1),))
        return bound, kids, None

    node.limit, node.refused = None, False
    ok = build(d, [])
    if not st: return float(sz @ d) / C, None, None, None
    lb, ok = solve(d) if ok else (0.0, False)
    root = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in st.items()}
    aim = int(np.ceil(lb - 1e-6))
    res, fixed = d.copy(), []
    dive_ok = ok
    if ok and not late(): lim[0] = end   # a root solved in time: its dive runs on to the end
    while res.any() and left[0] > 0 and not late():
        if shrink and 2 * np.count_nonzero(res) <= m:   # the rest by a fresh LP and dive on the sizes it holds
            on = np.flatnonzero(res)
            _, sub, _, w = _bin_lp(sz[on], res[on], C, left[0], lim[0], int(rng.integers(2**62)), lambda f: f, once,
                                   lim[0], (steep, redive))
            if sub is None: break
            work[0] += w()
            for a, c in sub:
                b = np.zeros(m, dtype=np.int64); b[on] = a
                fixed.append((b, c)); res = res - c * b
            break
        if not dive_ok:   # the dictionary afresh on the rest, the patterns the LP used as seeds
            x = used()
            seeds = [np.minimum(st["pats"][r], res) for r in np.flatnonzero(x > 1e-6)]
            dive_ok = build(res, [a for a in seeds if a.any()]) and solve(res)[1]
            if not dive_ok: break
        x = used()
        tops = mrv(x, res) if redive else None
        whole = [(r, int(np.floor(x[r] + 1e-6))) for r in np.flatnonzero(x >= 1 - 1e-6)]
        top = np.argsort(-x, kind="stable")[:BIN_DIVE_TRY]
        if tops is not None: cands = [[(r, 1)] for r in tops]
        else: cands = [whole] if whole else [[(int(r), 1)] for r in top if x[r] > 1e-6]
        took = False
        for t, cand in enumerate(cands):   # the first whose rest still rounds up to the LP's bins, else the last
            put, rest = [], res.copy()
            for r, c in cand:
                rest = _take(st["pats"][r], c, rest, put)
            if not put: continue
            objective(rest.astype(float))
            dive_ok = primal()
            more_lb, dive_ok = solve(rest) if dive_ok and rest.any() else (0.0, dive_ok)
            if not dive_ok or nb(fixed) + nb(put) + np.ceil(more_lb - 1e-6) <= aim or t == len(cands) - 1:
                fixed += put; res = rest; took = True
                break
        if not took or nb(fixed) + nb(_ffd_types(sz, res, C)) <= aim: break   # first fit decreasing ends it

    def prices(until):   # node.prices; the draws as they were (the tree's perturbations unchanged)
        st.update({k: (v.copy() if hasattr(v, "copy") else v) for k, v in root.items()})
        state, left[0], lim[0], cold[0] = rng.bit_generator.state, rounds, until, steep
        ok = solve(d, True)[1]
        rng.bit_generator.state = state
        if not ok: return None
        p = np.zeros(m)
        b = st["row_of"] >= 0
        p[b] = np.maximum(st["buf"][st["row_of"][b], 0], 0.0)
        K = _lib.pfa_lp_knap(m, sz, p, np.ascontiguousarray(np.minimum(d, C // sz), dtype=np.int64), C,
                             np.zeros(m, dtype=np.int64))
        return p / max(K, 1.0)
    node.prices = prices
    if redive: node.dive_from, node.give_way = 1, True
    return lb, out(fixed), (node if ok else None), (lambda: work[0])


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
    length = _lib.pfa_bin_cover(m, len(A), A, np.array(d, dtype=np.int64), rc, order, g, BIN_ENUM_NODES,
                                np.inf if end is None else end, len(path), path)
    if length < 0: raise MemoryError("cannot allocate the pattern cover search")
    return [(A[i], 1) for i in path[:length]] if length else None


def _bin_rf(sz, d, C, start, bound, budget, end=None):
    """SSBCP's root, relax-and-fix and item-merging dive (da Silva and Schouery, IJOC 2024; an import of method):
    Gilmore and Gomory's LP (rows the sizes, demands d, covered at least; columns the patterns, cost RF_MF each) by
    HiGHS's primal simplex, warm from its last basis, no presolve or scaling, tolerances 1e-9 / 1e-10 (SSBCP's settings),
    the columns priced by pfa_rf_price (up to RF_COLS a round, each size in at most 3, the sizes left with their
    copies), a column of cost 2 per size keeping the LP feasible. The root runs first with a column per size at RF_MF x
    the incumbent's bins / (the sizes' sum / C) x its size / C (SSBCP's dual inequalities: each price at most that),
    priced on one copy of each size when the copies number above 1.2 per size, then without them; an LP at the fixed
    bins plus the sizes left / C is optimal and ends its pricing. Every pattern's waste is at most, at the root, the
    LP's (C (LP - the sizes' sum / C)), later what one bin fewer than the incumbent leaves to all bins together; the
    patterns over it, or holding more than the sizes left, are bounded at 0.
    After each LP the rounding (SSBCP's): the LP's columns above 0.6 (each whole copy at 1, the rest at its value) by
    value, ties by their sizes largest first, a bin kept while its waste fits what the LP's bins rounded up leave to all
    bins and it meets at least 2 items left, the rest best fit decreasing into every bin. Relax-and-fix: the columns at
    1 or more fixed (their copies, cut to what is left; a column that no longer fits whole skipped), else the largest by
    value (rounded to 0.01, ties by its largest size), or while one bin fewer than the incumbent leaves a gap, the
    largest at 0.51 or more whose shortfalls from 1 fit the gap; their sizes leave the LP, which is solved again (priced
    only while it is above the last), until the fixed bins and the LP rounded up reach the incumbent; then the last
    quarter of the fixings is undone and the dive goes on, three dives, then all undone; a block that found no packing
    at the bound is followed by SSBCP's FastPL (the LP solved afresh by HiGHS's interior point method and crossover,
    the simplex warm from its basis) and up to RF_ROUNDS rounds of SSBCP's subset-row cuts (three original sizes left
    once each and held together pairwise in the LP; over the patterns holding two or more of them at most 1; the
    RF_CUTS most violated a round, each a row; a cut is off while its sizes are not each left once and dropped after
    RF_IDLE LPs at price 0; the pricing charges their prices). Between relax-and-fix blocks (one at every RF_EVERY
    merges) SSBCP's branch-and-price on its Ryan-Foster scheme, depth first: of the pairs of sizes the LP holds
    together a fractional number of times, the largest sum is merged into a new size (as many copies as that number
    rounded up, one for a size with itself, a node each; the LP's patterns holding both rewritten), the LP priced
    again, then its cut rounds; once the LP rounds up to the incumbent (or holds no such pair) the right branch: the
    nodes kept apart on top undone, the last merged copy unmerged and its two sizes kept apart (the patterns holding
    both bounded at 0, the pricing's recovery skipping them, a merged size apart from every size apart from either of
    its two); with no node left, the run ends. It runs until its work (the LP's simplex pivots times the sizes, an
    interior point iteration as RF_IPM pivots, plus the pricing's cells and steps) passes budget or RF_PATIENCE times
    the root's, a packing reaches bound (a lower bound) or, with end, until that process time (each LP solved within the
    time left, each pricing and rounding stopped there: one stopped, or no time left before an LP, ends the search with
    its best packing so far; without end, at least one LP, and an LP not solved raises). start: the groups from
    _ffd_types, the first incumbent. Returns (the packing of the fewest bins found as [(pattern, count)], the
    work)."""
    from scipy.optimize._highspy._core import _Highs
    m0, tot = len(sz), int(sz @ d)
    M = m0 + RF_MERGES   # the sizes, then room for the merged ones
    L0, goal = tot / C, max(int(bound), -(-tot // C))
    sz = np.concatenate((sz, np.full(RF_MERGES, C))).astype(np.int64)
    E = np.zeros((M, m0), dtype=np.int64); E[np.arange(m0), np.arange(m0)] = 1   # each size in the original sizes
    h = _Highs()
    for k, v in (("output_flag", False), ("presolve", "off"), ("simplex_strategy", 4),
                 ("simplex_scale_strategy", 0), ("primal_feasibility_tolerance", 1e-9),
                 ("dual_feasibility_tolerance", 1e-10), ("random_seed", 0)):
        h.setOptionValue(k, v)
    inf, no = h.getInfinity(), np.zeros(0, dtype=np.int32)
    rest = np.concatenate((d, np.zeros(RF_MERGES, dtype=np.int64))).astype(np.int64)   # the sizes left
    for i in range(M):
        h.addRow(float(rest[i]), inf, 0, no, np.zeros(0))
    one = lambda i: (np.array([i], dtype=np.int32), np.ones(1))
    for i in range(M):   # the cover's stand-in: a unit of size i at 2 bins
        h.addCol(2 * RF_MF, 0.0, inf, 1, *one(i))
    best = [sum(c for _, c in start), _dense_types(start, m0)]
    mult = best[0] / L0
    for i in range(m0):   # the dual inequalities' columns
        h.addCol(RF_MF * float(np.ceil(mult * sz[i] * 1e9) / C / 1e9), 0.0, inf, 1, *one(i))
    base = M + m0
    P = np.zeros((1024, M), dtype=np.int16)   # the patterns (HiGHS column base + j)
    waste, on, seen, order_ = [], [], {}, {}
    order = lambda j: order_.get(j) or order_.setdefault(j, tuple(sorted(np.repeat(sz, P[j]), reverse=True)))
    fixed, stack, nodes, slots = [], [], [], [0]   # the fixed bins; the fixings (bins each); the dive's nodes, a copy
                                                   # each ([a, b, merged size, kept apart]); the merged sizes in use
    cf = np.zeros((M, M), dtype=np.uint8)   # sizes kept apart (the right branches, carried to merged sizes)
    bad = [np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)]   # per pattern: holds sizes kept apart; dead (a freed size)
    cuts, cut_on, cut_idle, mu = [], [], [], [np.zeros(0)]   # subset-row cuts (three sizes each, HiGHS row M + c); on;
    seen_cut = set()                                         # LPs since its price was last above 0; their prices
    work, patience = [0], [np.inf]   # the work; past the root, the most it may reach
    table = [np.empty(0)]   # the pricing's DP
    big = [np.argsort(-sz[:m0], kind="stable")]   # the sizes in use, largest first

    def add(cols):   # new patterns at bound [0, inf) when they fit, a known one bounded at 0 put back the same way
        nonlocal P
        k, new = 0, []
        for a in cols:
            key = a.tobytes()
            if key in seen:
                j = seen[key]
                if j < len(waste) and not on[j] and fits(j): h.changeColBounds(base + j, 0.0, inf); on[j] = True; k += 1
                continue
            j = len(waste) + len(new)
            if j == len(P): P = np.concatenate((P, np.zeros_like(P)))
            P[j] = a; seen[key] = j; new.append(a)
        if not new: return k
        A = np.array(new)
        w = C - A @ sz
        b = apart(A)
        bad[0] = np.concatenate((bad[0], b)); bad[1] = np.concatenate((bad[1], np.zeros(len(b), dtype=bool)))
        ok = (w <= ra[0]) & (A <= rest).all(axis=1) & ~b
        waste.extend(w.tolist()); on.extend(ok.tolist())
        if cuts: A = np.hstack((A, (A[:, np.array(cuts)].sum(axis=2) // 2)))   # the cuts' rows
        r, c = np.nonzero(A)
        n = len(new)
        h.addCols(n, np.full(n, RF_MF), np.zeros(n), np.where(ok, inf, 0.0), len(r),
                  np.searchsorted(r, np.arange(n)).astype(np.int32), c.astype(np.int32), A[r, c].astype(np.float64))
        return k + int(ok.sum())

    def room(lp=None):   # the most waste a pattern may have: at the root the LP's, C (LP - the sizes' sum / C); in the
        if lp is not None: return int(np.floor(C * (lp - L0) + 1e-6))   # relax-and-fix what one bin fewer than the
        return (best[0] - 1) * C - tot                                    # incumbent leaves (negative: no such packing)

    waste_of = lambda a: C - int(a @ sz)
    ra, rf = [C - 1], [False]   # the waste allowed; past the root
    fits = lambda j: waste[j] <= ra[0] and (P[j] <= rest).all() and not bad[0][j] and not bad[1][j]

    def apart(A):   # the patterns (rows of A) holding two sizes kept apart
        b = np.zeros(len(A), dtype=bool)
        for i, k in zip(*np.nonzero(np.triu(cf))):
            b |= A[:, i] >= 2 if i == k else (A[:, i] > 0) & (A[:, k] > 0)
        return b

    def conflicts():   # the sizes kept apart, replayed along the nodes (SSBCP's conflict DAG): a right node's pair;
        cf[:] = 0      # a merged size apart from every size apart from either of its two
        for a, b, t, right in nodes:
            if right: cf[a, b] = cf[b, a] = 1
            else:
                hs = np.flatnonzero(cf[a] | cf[b]); cf[hs, t] = 1; cf[t, hs] = 1
        bad[0] = apart(P[:len(waste)])

    def bound():   # the columns' bounds after the sizes left or the waste allowed changed
        n = len(waste)
        ok = (np.asarray(waste) <= ra[0]) & (P[:n] <= rest).all(axis=1) & ~bad[0] & ~bad[1]
        ch = np.flatnonzero(ok != np.asarray(on, dtype=bool))
        for j in ch:
            h.changeColBounds(base + int(j), 0.0, inf if ok[j] else 0.0); on[j] = bool(ok[j])

    def lp():   # with end, the simplex within the time left (HiGHS's limit, on its run clock summed over its
        if end is not None:   # runs): none left or stopped by it, the search ends (_RfStop) at its best packing so far
            left = end - time.process_time()
            if left <= 0: raise _RfStop
            h.setOptionValue("time_limit", h.getRunTime() + left)
        h.run()
        work[0] += h.getInfo().simplex_iteration_count * M
        status = h.modelStatusToString(h.getModelStatus())
        if end is not None and status == "Time limit reached": raise _RfStop
        if status != "Optimal":
            raise RuntimeError("the relax-and-fix LP did not solve")
        s = h.getSolution()
        x, rd = np.array(s.col_value), np.array(s.row_dual) / RF_MF
        if cuts:   # a cut whose price stayed 0 for RF_IDLE LPs is dropped (SSBCP's)
            mu[0] = np.maximum(-rd[M:], 0.0)
            for c in np.flatnonzero(cut_on):
                cut_idle[c] = 0 if mu[0][c] > 1e-13 else cut_idle[c] + 1
                if cut_idle[c] > RF_IDLE: cut_on[c] = False; h.changeRowBounds(M + int(c), -inf, inf)
        return x[base:], x[:M], np.maximum(rd[:M], 0.0), h.getInfo().objective_function_value / RF_MF + len(fixed)

    def rnd(x, target):   # SSBCP's rounding, then best fit decreasing; a better packing becomes the best
        out = lambda: end is not None and time.process_time() > end   # past end the search ends (_RfStop), read every
        sa = (target - L0) * C                                         # 64 bins and every size
        bins = []
        for r in np.flatnonzero(x > 0.6):
            f = int(np.floor(x[r] + 1e-9))
            bins += [(1.0, order(r), r)] * f
            if x[r] > f + 0.6: bins.append((x[r] - f, order(r), r))
        bins.sort(reverse=True)
        r2, got = rest.copy(), [a.copy() for a in fixed]
        for i, (_, _, r) in enumerate(bins):
            if not i % 64 and out(): raise _RfStop
            a = np.minimum(P[r], r2)
            if r2[P[r] > 0].sum() >= 2 and waste_of(a) <= sa:
                sa -= waste_of(a); r2 -= a; got.append(a)
        res = sorted((waste_of(a), b) for b, a in enumerate(got))
        for j in big[0]:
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
        if len(got) < best[0]:   # in the original sizes: a merged size's count through E (rows of the sizes in use)
            G = np.array(got); on = m0 + np.flatnonzero(G[:, m0:].any(axis=0))
            best[:] = [len(got), [(a, 1) for a in G[:, :m0] + G[:, on] @ E[on]]]
            if rf[0]: ra[0] = min(C - 1, room()); bound()

    def ipm():   # SSBCP's FastPL: the LP solved afresh by the interior point method and crossover (the simplex then
        h.setOptionValue("solver", "ipm"); h.clearSolver()   # warm from its basis), within end as lp()
        if end is not None:
            left = end - time.process_time()
            if left <= 0: raise _RfStop
            h.setOptionValue("time_limit", h.getRunTime() + left)
        h.run()
        i = h.getInfo()
        work[0] += (RF_IPM * i.ipm_iteration_count + i.crossover_iteration_count) * M
        if end is not None and h.modelStatusToString(h.getModelStatus()) == "Time limit reached": raise _RfStop
        h.setOptionValue("solver", "simplex"); h.setOptionValue("time_limit", inf)

    def late():
        return work[0] > min(budget, patience[0]) or (end is not None and time.process_time() > end)

    def cg(root, binary=False, old=None):   # the LP priced to its optimum: (x, its value, inf when no packing below
        while True:                          # the incumbent can hold the fixed bins)
            x, art, y, obj = lp()
            used = (art > 1e-9).any()
            if not used and np.ceil(obj - 1e-6) < best[0]: rnd(x, int(np.ceil(obj - 1e-6)))
            if best[0] <= goal or late() or (old is not None and obj <= old + 1e-9 and not used): return x, obj
            if not used and obj <= len(fixed) + float(rest @ sz) / C + 1e-9: return x, obj   # at the size bound: optimal
            if root or rf[0]:
                r = room(obj if root else None)
                if r < 0: return x, np.inf
                if min(C - 1, r) != ra[0]: ra[0] = min(C - 1, r); bound()
            cap = np.minimum(rest, C // sz)
            if binary: cap = np.minimum(cap, 1)
            if nodes: cap = np.where(np.diagonal(cf) > 0, np.minimum(cap, 1), cap)
            if len(table[0]) < (int(cap.sum()) + 1) * (C + 1): table[0] = np.empty((int(cap.sum()) + 1) * (C + 1))
            out, b, w = np.zeros((RF_COLS, M), dtype=np.int64), np.zeros(1), np.zeros(1, dtype=np.int64)
            live = np.flatnonzero(mu[0] > 1e-13) if cuts else []
            k = _lib.pfa_rf_price(M, sz, y, np.ascontiguousarray(cap), C, ra[0], RF_COLS, 3,
                                  cf.ctypes.data if cf.any() else None, len(live),
                                  np.ascontiguousarray(np.array(cuts, dtype=np.int32)[live].ravel()) if len(live) else
                                  np.zeros(0, dtype=np.int32), np.ascontiguousarray(mu[0][live]), table[0], out, b, w,
                                  0.0 if end is None else end)
            work[0] += int(w[0])
            if k < 0: raise _RfStop   # the pricing reached the end
            if not k or not add(out[:k]): return x, (np.inf if used else obj)

    def fix(x, obj):   # SSBCP's fixing: a new fixing on the stack, the sizes it takes out of the LP
        ids = [r for r in np.flatnonzero(x > 1 - 1e-9) for _ in range(int(np.floor(x[r] + 1e-9)))]
        if not ids:
            gap = best[0] - obj - 1 - 1e-10
            fr = sorted(((round(100 * x[r]) / 100, order(r)[0], r) for r in np.flatnonzero(x > 1e-9)), reverse=True)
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
        stack.append(node); fixed.extend(node)
        rows()

    def rows():   # the rows' demands and the columns' bounds after the sizes left changed; a cut on while its sizes
        for i in range(M): h.changeRowBounds(i, float(rest[i]), inf)   # are each left once
        for c, ks in enumerate(cuts):
            if cut_on[c] != (cut_idle[c] <= RF_IDLE and (rest[list(ks)] == 1).all()):
                cut_on[c] = not cut_on[c]; h.changeRowBounds(M + c, -inf, 1.0 if cut_on[c] else inf)
        ra[0] = min(C - 1, room()); bound()

    def undo(k):   # the last k fixings undone
        for _ in range(k):
            for a in stack.pop():
                rest[:] += a; fixed.pop()
        rows()

    def pair(x):   # SSBCP's branching pair: held together fractionally, the largest sum; (a, b, copies) or None
        af = np.zeros((M, M))   # x-weighted co-occurrences of two sizes in a pattern; the diagonal a size with itself
        for r in np.flatnonzero(x > 1e-9):
            t = np.flatnonzero(P[r]); c = P[r, t].astype(np.float64)
            af[np.ix_(t, t)] += x[r] * c[:, None] * (c[None, :] - np.eye(len(t)))
        af[np.diag_indices(M)] /= 2
        cand = [(int(sz[a] + sz[b]), a, b) for a, b in zip(*np.nonzero(np.abs(af - np.round(af)) >= 1e-3))
                if sz[a] >= sz[b] and sz[a] + sz[b] <= C and rest[a] > 0 and rest[b] > (a == b) and not cf[a, b]]
        if not cand: return None
        _, a, b = max(cand)
        return int(a), int(b), 1 if a == b else int(min(rest[a], rest[b], np.ceil(af[a, b] - 1e-7)))

    def merge(a, b, q):   # q copies of sizes a and b as one new size (a node each); the LP's patterns holding both rewritten
        t = m0 + slots[0]; slots[0] += 1
        sz[t] = sz[a] + sz[b]; E[t] = E[a] + E[b]
        rest[a] -= q; rest[b] -= q; rest[t] = q
        nodes.extend([a, b, t, False] for _ in range(q))
        conflicts()
        big[0] = np.argsort(-sz[:t + 1], kind="stable")
        n = len(waste)
        both = np.flatnonzero((P[:n, a] > 0) & (P[:n, b] > (a == b)))
        cols = []
        for j in both:
            c = P[j].astype(np.int64); c[a] -= 1; c[b] -= 1; c[t] += 1; cols.append(c)
        rows(); add(cols)

    def separate(x):   # SSBCP's subset-row cuts: three sizes left once each (originals), pairwise held together in the
        if not RF_CUTS: return False   # LP, over the patterns holding two or more of them at most 1; the most
        ix = np.flatnonzero(x > 1e-9)   # violated RF_CUTS, a new row each
        one = np.flatnonzero(rest[:m0] == 1)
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
                if v > 1 + 1e-8 and key not in seen_cut: found.append((float(v), key))
        if not found: return False
        found.sort(reverse=True)
        for _, key in found[:RF_CUTS]:
            seen_cut.add(key); cuts.append(key); cut_on.append(True); cut_idle.append(0)
            n = len(waste)
            cnt = P[:n][:, list(key)].sum(axis=1) // 2
            j = np.flatnonzero(cnt)
            h.addRow(-inf, 1.0, len(j), (base + j).astype(np.int32), cnt[j].astype(np.float64))
        mu[0] = np.zeros(len(cuts))
        return True

    def cutting(x, obj):   # up to RF_ROUNDS rounds of cuts while the LP stays below the incumbent
        for _ in range(RF_ROUNDS):
            if np.ceil(obj - 1e-6) >= best[0] or not open_() or not separate(x): break
            x, obj = cg(False)
        return x, obj

    def right():   # SSBCP's right branch: the last node's copy unmerged, its two sizes kept apart
        a, b, t, _ = nodes[-1]
        rest[a] += 1; rest[b] += 1; rest[t] -= 1; nodes[-1][3] = True
        conflicts(); rows()

    def pop():   # a right node undone; its merged size freed with its last node (its patterns dead, never reused)
        a, b, t, _ = nodes.pop()
        if not nodes or nodes[-1][2] != t:
            n = len(waste)
            for j in np.flatnonzero(P[:n, t] > 0):
                bad[1][j] = True; seen.pop(P[j].astype(np.int64).tobytes(), None)
            slots[0] -= 1
            big[0] = np.argsort(-sz[:t], kind="stable")
        conflicts(); rows()

    try:
        x, obj = cg(False, binary=int(np.minimum(d, C // sz[:m0]).sum()) > 1.2 * m0)
        for i in range(m0): h.changeColBounds(M + i, 0.0, 0.0)
        if best[0] > goal and not late():
            x, obj = cg(True)
        rf[0] = True
        patience[0] = RF_PATIENCE * work[0]
        if room() >= 0: ra[0] = min(C - 1, room()); bound()
        open_ = lambda: best[0] > goal and not late()
        fresh, lefts = True, 0   # a node reached by a merge (not by a right branch); the merges made
        while open_():
            if fresh and np.ceil(obj - 1e-6) < best[0] and lefts % RF_EVERY == 0:
                for runs in (2, 1, 0):
                    b0 = best[0]
                    while open_() and np.ceil(obj - 1e-6) < best[0] and room() >= 0:
                        fix(x, obj)
                        x, obj = cg(False, old=obj)
                    if not open_(): break
                    undo(len(stack) if best[0] < b0 or runs == 0 else len(stack) - (3 * len(stack)) // 4)
                    x, obj = cg(False)
                if not open_(): break
                if RF_IPM:
                    ipm()
                    if not open_(): break
                    x, obj = cg(False)
                x, obj = cutting(x, obj)
            p = pair(x) if np.ceil(obj - 1e-6) < best[0] and slots[0] < RF_MERGES else None
            if p is None:   # pruned (or no pair): the right nodes above the last left one undone, that one kept apart
                while nodes and nodes[-1][3]: pop()
                if not nodes: break   # the tree searched whole
                right(); fresh = False
            else:
                merge(*p); lefts += 1; fresh = True
            x, obj = cutting(*cg(False))
    except _RfStop:   # an LP out of time at the end: the search ends there, with its work counted
        pass
    return best[1], work[0]


class _RfStop(Exception):
    """_bin_rf: an LP stopped at the search's end (end) by its time limit, or none begun with no time left."""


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
    Fresh walks (own seeds) open as lanes of the loop; the odd lanes search the partial packing instead
    (CNS's form, Buljubasic and Vasquez): every bin within capacity, the other items in a trash whose weight is
    minimised, the trash counting as packed when it splits exactly into two bins (so k is three below the fewest bins
    found). Its tabu search swaps up to two items of a bin for one or two trash items not tabu (the best by the trash's
    weight, ties at random; the items put into the trash tabu for BIN_TMIN + U[0, BIN_TRANGE) iterations; an item weighs
    its size plus BIN_RISE for each time it entered the trash), and every
    BIN_PACK iterations each bin takes the heaviest subset of its items and the trash that fits (subset sums).
    Skip the LP when first fit decreasing attains the lower bound and meets the target.
    When first fit decreasing's bins are above the bound (and pricing and rounding each fit BIN_RF_CELLS cells),
    try a perfect packing by parity on whole-bin totals (_bin_triples), then SSBCP's root, relax-and-fix,
    branch-and-price and cuts (_bin_rf, an import; with cpu_limit within BIN_RF of
    it, else BIN_RF of num_steps at BIN_RF_UNIT of its work a nominal second) from those bins: a packing at the bound is the
    run's first best and no LP follows; else its best packing is the first best when better than the dive below.
    Before the walks, Gilmore and Gomory's LP by column generation and its dive (_bin_lp; with cpu_limit, within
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
    default the larger of Martello and Toth's lower bound L2 and the LP's bound rounded up. Returns (bins, bin of each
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
            k = _lib.pfa_bin_fill(n, wf, C, order, bin_of, np.empty(n, dtype=np.int32))
        return k, bin_of.astype(np.int64)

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
            perfect = _bin_triples(wf, C, bound, min(4096, num_steps // 10000),
                                   t0 + 0.05 * cpu_limit if cpu_limit > 0 else None)
        # Rounding expands the bins into pattern rows, then stacks a copy to undo the merges.
        if perfect is None and can_fix and count > bound and 2 * count * (len(sz) + RF_MERGES) <= BIN_RF_CELLS:
            rf, _ = _bin_rf(sz, d, C, start, bound, BIN_RF * num_steps * BIN_RF_UNIT / BIN_UNIT,
                            t0 + BIN_RF * cpu_limit if cpu_limit > 0 else None)
            rf = (sum(c for _, c in rf), pack(rf)[1])
    if perfect is not None or (settled and bound <= goal) or (rf is not None and rf[0] <= bound):
        lp, dive, node, lpwork = float(bound), perfect or rf, None, None
    else:
        lp, dive, node, lpwork = _bin_lp(sz, d, C, BIN_CG, t0 + BIN_LP_CPU * cpu_limit if cpu_limit > 0 else None, int(seed),
                                         pack, end=t0 + cpu_limit if cpu_limit > 0 else None)
        if rf is not None and (dive is None or rf[0] < dive[0]): dive = rf
    if dive is not None: dive = dive[1]
    if target is None: goal = float(max(bound, int(np.ceil(lp - 1e-6))))
    if node is not None and np.ceil(lp - 1e-6) <= goal < dive.max() + 1:   # a cover of the goal's patterns
        until = min(time.process_time() + BIN_COVER * cpu_limit, t0 + cpu_limit) if cpu_limit > 0 else None
        pi = node.prices(until)
        cover = None if pi is None else _bin_cover(sz, d, C, pi, int(goal), until)
        if cover is not None: dive = pack(cover)[1]
    tree = None if node is None else (lambda: _tree_move(node, lambda b: b, lpwork, BIN_UNIT / BIN_LP_UNIT, [np.inf],
                                                         draw=np.random.default_rng(int(seed)), end=_end(cpu_limit, t0)))
    c = _BinAssign(n, wf, C, goal, dive, tree)
    x = _run(assign=n, cost=c, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit, target=goal, books=books)
    if books is not None:
        books.update(_bin_certificates(sz, d, C, c.result, bound, lp, node), dive=None if dive is None else int(dive.max() + 1))
        if rf is not None: books.update(rf=rf[0])
    return c.result, x.astype(np.int64)


class _BinAssign(_Assign):
    """binpack()'s pricer (run()'s assign form): binpack.c's tabu walk on K bins (a bin per item), its fold with the
    run's best then its search; with the LP's tree (tree: the move's maker) the tree ahead of lane 0's moves and an
    idle move ahead of the others', lane 0's walk first given a short slice; the first state the better of lane 0's
    first walk and the LP's dive, one at the goal ending the run; the best's bins renumbered and counted (pfa_bin_check)."""
    pre, settle = "bin", True
    keys = ("iterations", "drops", "folds", "fold_kept", "work", "bins", "overflow")

    def __init__(self, n, wf, C, goal, dive, tree):
        self.n, self.wf, self.C, self.goal, self.dive, self.tree = n, wf, C, goal, dive, tree
        self.unit = BIN_UNIT

    def new(self, k, seed, num_steps, cpu_limit):   # a walk of seed + k * 2^32: the tabu search and the fold
        refused = _lib.pfa_cap_refused()
        h = _lib.pfa_bin_new(self.n, self.wf, self.C, seed, BIN_TMIN, BIN_TRANGE, k % 2,
                             int(self.goal), BIN_PACK, BIN_RISE)
        if not k and self.tree is not None and _lib.pfa_cap_refused() == refused:
            _lib.pfa_bin_slice(h, int(BIN_UNIT * BIN_WALK_FIRST))
        return h

    def best(self, h):
        bx = np.empty(self.n, dtype=np.int32); return _lib.pfa_bin_best(h, bx), bx

    def fold(self, h, e, x, left):   # the fold with the run's best, then the tabu search for the rest of the slice
        w0, r0 = _lib.pfa_bin_work(h), _lib.pfa_cap_refused()   # (none after a step refused at the run's end)
        if x is not None:
            _lib.pfa_bin_fold(h, np.ascontiguousarray(x, dtype=np.int32), int(e), left)
        r = left - (_lib.pfa_bin_work(h) - w0)
        if r > 0 and _lib.pfa_cap_refused() == r0:
            _lib.pfa_bin_slice(h, r)

    def moves(self, k, mv):   # the walk; ahead of lane 0's the tree over the dives (_lp_tree), an idle move in the others
        if self.tree is None:
            return mv
        return [_idle(mv[0])] + mv if k else [self.tree()] + mv

    def first(self, hs):
        b0, x = self.best(hs[0])
        e = float(b0)
        if self.dive is not None and self.dive.max() + 1 < e:   # the LP's dive
            e, x = float(self.dive.max() + 1), self.dive.astype(np.int32)
        return e, x, int(_lib.pfa_bin_work(hs[0]))

    def state(self, x):   # bins numbered 0 .. bins - 1
        _, x = np.unique(np.ascontiguousarray(x, dtype=np.int32), return_inverse=True)
        return np.ascontiguousarray(x, dtype=np.int32)

    def check(self, x, e):
        k = int(_lib.pfa_bin_check(self.n, self.wf, self.C, x))
        if k != int(e):
            raise RuntimeError(f"the best packing checks as {k} bins, the search's best {e}")
        self.result = k



CUT_ITEMS = 5000         # cutstock(): demands summing to at most this many items run binpack()'s walks on the items
CUT_FREE = 2             # on types: the bins released to binpack() hold this many times the waste of the rolls above the bound
CUT_REPACK = 0.3         # on types: binpack()'s share of the budget left after the dive (the tree's the rest)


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
    default the larger of L2 and the LP's bound rounded up. Returns (rolls, patterns: one row per distinct cutting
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
    # Recover the piece solver when only the length limit excludes it.
    # Every pattern uses a multiple of the common unit, so the tail is unusable.
    unit = int(np.gcd.reduce(s)) if n <= CUT_ITEMS and total >= 2**31 else 1
    if n <= CUT_ITEMS and total // unit < 2**31:
        if unit > 1:
            s, C = s // unit, C // unit
        k, x = binpack(np.repeat(s, q), C, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit, target=target, books=books)
        P = np.zeros((k, m), dtype=np.int64)
        np.add.at(P, (x, np.repeat(np.arange(m), q)), 1)
        pats, cnt = np.unique(P, axis=0, return_counts=True)
        return k, pats, cnt.astype(np.int64)
    o = np.argsort(s, kind="stable")
    sz, d = s[o], q[o]
    bound = _bin_bound(sz, C, d)

    def out(fixed):   # the bins (pattern, count), the rest by first fit decreasing on types
        rest = d - sum(c * a for a, c in fixed) if fixed else d
        g = list(fixed) + _dense_types(_ffd_types(sz, rest, C), m)
        return sum(c for _, c in g), g

    lp, dive, node, lpwork = _bin_lp(sz, d, C, BIN_CG, t0 + BIN_LP_CPU * cpu_limit if cpu_limit > 0 else None, int(seed), out,
                                     once=True, end=t0 + cpu_limit if cpu_limit > 0 else None)
    best = [dive if dive is not None else out([])]
    goal = max(bound, int(np.ceil(lp - 1e-6))) if target is None else int(target)
    nodes = 0

    def found(e, x):
        if e < best[0][0]: best[0] = (e, x)

    def repack():   # the bins of most waste released, their pieces packed by binpack() aiming at goal's count
        k, g = best[0]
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
            P = np.zeros((kb, m), dtype=np.int64)
            np.add.at(P, (x, np.repeat(np.arange(m), rel)), 1)
            u, cnt = np.unique(P, axis=0, return_counts=True)
            best[0] = (k - R + kb, kept + [(a, int(c)) for a, c in zip(u, cnt)])

    if best[0][0] > goal:
        repack()
    if node is not None and best[0][0] > goal:   # the tree over the dives (_lp_tree), the one move of run()'s loop
        tree = _lp_tree(node, lambda: best[0][0], found, np.random.default_rng(int(seed)))
        w0, scale, over, whole, count = lpwork(), BIN_UNIT / BIN_LP_UNIT, [False], [False], [0]
        late = lambda: cpu_limit > 0 and time.process_time() - t0 >= cpu_limit

        def go(e, x, rng, left):   # LP solves until the slice's work, the goal, the budget or the CPU limit
            w1 = lpwork()
            while not over[0] and (lpwork() - w1) * scale < left:
                try:
                    next(tree)   # one LP solve a step
                except StopIteration:
                    over[0] = whole[0] = True
                    break
                count[0] += 1
                over[0] = best[0][0] <= goal or (lpwork() - w0) * scale >= num_steps or late()
            return best[0][0], (best[0],), max(1, int((lpwork() - w1) * scale))
        # the tree searched whole, the move is done; the loop ends at the goal (target), its count of the LP's work
        # (num_steps) or the CPU limit (end)
        c = _KernelSubset(1, (best[0][0], (best[0],), 0), [_Move(go, cut=True, done=lambda: whole[0])],
                          dict(unit=BIN_UNIT, end=late, piece=0))
        _run(subset=1, cost=c, num_steps=num_steps, seed=0, target=goal)
        nodes = count[0]
    k, g = best[0]
    merged = {}
    for a, c in g:
        key = a.tobytes()
        merged[key] = (a, merged.get(key, (a, 0))[1] + c)
    pats = np.zeros((len(merged), m), dtype=np.int64)
    pats[:, o] = np.array([a for a, _ in merged.values()], dtype=np.int64).reshape(len(merged), m)
    cnt = np.array([c for _, c in merged.values()], dtype=np.int64)
    if (pats < 0).any() or (cnt <= 0).any() or (pats @ s.astype(object) > C).any() or \
            (cnt.astype(object) @ pats != q).any() or sum(map(int, cnt)) != k:
        raise RuntimeError("the best cutting plan does not check")
    if books is not None:
        books.update(_bin_certificates(sz, d, C, k, bound, lp, node), dive=None if dive is None else int(dive[0]), nodes=nodes,
                     spent=0 if lpwork is None else int(lpwork() * (BIN_UNIT / BIN_LP_UNIT)))
    return k, pats, cnt
