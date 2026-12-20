// Two-dimensional bin packing (rectangles in W x H bins, the items oriented or turned by 90 degrees): bin packing's
// partial form on an order. The state is an order of the items; a decode places them in K bins, an item that fits
// nowhere left out: with rotation one by one, each at the lowest (then leftmost) position of the first bin that holds
// it (on the bin's maximal free rectangles, both orientations); oriented, by GDA's skyline SequencePack (bp2_sky). The
// cost is the weight times the area of the items left out; every eighth unsuccessful kick raises omitted items'
// weights by one (bin packing's weighted ejection). perm.c carries the order and accepts moves. The walk reinserts one
// item, half the time one left out; with the skyline decode GDA's ForcePack repacks bins of the best order's packing with the
// items left out (bp2_force). A packing found is kept (its placement with it) and K drops by one, down to the bound.
// A walk whose packing takes more bins than the run's best joins the run's count (pfa_bp2_join). pfa_bp2_*().
#include <stdlib.h>
#include <string.h>
#include "perm.c"

#define BP2_DRAW 6   // the positions drawn for an item's best position (the front among them)

typedef struct { int x, y, w, h; } Bp2Rect;
typedef struct { int x, y, w; } Bp2Seg;   // a skyline's segment: [x, x + w) at height y

typedef struct {
    Perm P;                     // first: a Perm * is a Bp2 *
    int W, H, rot, K, kbest, lb;
    const int *iw, *ih;
    long *area, *wt, abin;
    long *used, *miss;
    int *seq2, *sol;               // a scratch order; the best packing's order (kbest bins)
    int *pl, *tq;                  // a decode's placement, with the failed fit's work for an omitted item; a tabu swap's order
    Bp2Rect **fr;                  // maximal free rectangles per bin
    int *fcp, *nf;                 // fcp[b] of room, nf[b] held
    long mv;                       // the most work a move has taken: a move fits the run's end if this does
    double ffr;                    // below 0: the decode on maximal free rectangles; else the skyline decode (bp2_sky),
                                   // the order's first ffr x k items by its first fitness
    struct Bp2Sky *sk;             // the skyline decode's bins
    int *sw, *sh;                  // the skyline decode: the order's sizes in its order
    char *done;                    // the skyline decode: placed or left out, by place in the order
    Bp2Seg *seg2;                  // the skyline decode: a put's scratch (2 n + 4 segments)
    int *solpl;                    // the best packing's placement (per item bin, x, y, turned; bins 0 .. kbest - 1 all used)
    int *fp, *fq, *uq;             // the squeeze: the packing it improves, a sub-packing, the items it repacks
    int *tl, ntl;                  // the squeeze's tabu list: (item, item, until) triples
    int iter, sqnew, nforce, shot; // the squeeze's tabu iterations; a force due at once (a new count); forces made;
                                   // forces left at the bound before the walk
    long sqw, sqc, sqmax;          // the work at the last force, the work it took; the most a squeeze took
    int *mem, stampc;              // the sky decode: per bin and item the stamp of the bin's lists holding it; stamps made
    long memcap;
    jmp_buf stop;                // an unfinished skyline trial leaves the saved packing intact
} Bp2;

// bin b's free rectangles given room for at least `need` (grown by doubling, from 16)
static Bp2Rect *bp2_room(Bp2 *B, int b, int need) {
    if (need > B->fcp[b]) {
        int c = B->fcp[b] ? B->fcp[b] : 16;
        while (c < need) c *= 2;
        B->fr[b] = realloc(B->fr[b], sizeof(Bp2Rect) * c); B->fcp[b] = c;
        if (!B->fr[b]) abort();
    }
    return B->fr[b];
}

// Lowest then leftmost fitting corner. A tie, even across rectangles, favours the unturned item.
// Return 1 for turned, 0 for unturned, -1 for no fit. Work counts each allowed orientation.
static int bp2_mr_fit(Bp2 *B, int b, int w, int h, int *ox, int *oy) {
    const Bp2Rect *f = B->fr[b];
    int nf = B->nf[b], rot = B->rot && w != h, by = B->H, bx = 0, best = -1;
    for (int i = 0; i < nf; i++, f++) {
        int turn = f->w < w || f->h < h;
        if (turn && (!rot || f->w < h || f->h < w)) continue;
        if (f->y < by || (f->y == by && (f->x < bx || (f->x == bx && turn < best)))) {
            by = f->y; bx = f->x; best = turn;
        }
    }
    B->P.work += (nf + 1L) * (1 + rot);
    *ox = bx; *oy = by;
    return best;
}
// w x h placed at (x, y) in bin b: every free rectangle it meets split into the parts beside it, those inside another
// dropped. The bin's rectangles are maximal and distinct before the put, so a rectangle the item misses stays (a part
// is inside the rectangle it came from, which holds no other); only the parts are tested: one is dropped when a
// rectangle that stays holds it, another part holds it and is larger, or an earlier part is the same. The list after:
// the ones that stay in their order, then the parts kept in theirs. The count charged is the all-pairs test's over
// the m rectangles and parts (the work model's price of a put).
static inline int bp2_holds(Bp2Rect o, Bp2Rect r) {
    return o.x <= r.x && o.y <= r.y && o.x + o.w >= r.x + r.w && o.y + o.h >= r.y + r.h;
}
static void bp2_mr_put(Bp2 *B, int b, int x, int y, int w, int h) {
    int nf = B->nf[b], m = nf, k = 0;
    Bp2Rect *f = bp2_room(B, b, 5 * nf);   // each rectangle met leaves at most 4 parts
    if (nf == 1) {   // placed at its corner: only right and upper strips, neither contains the other
        Bp2Rect r = f[0];
        if (w < r.w) f[k++] = (Bp2Rect){x + w, y, r.w - w, r.h};
        if (h < r.h) f[k++] = (Bp2Rect){x, y + h, r.w, r.h - h};
        m += k;
    } else {
        for (int i = 0; i < nf; i++) {
            Bp2Rect r = f[i];
            int right = r.x + r.w, top = r.y + r.h;
            if (r.x >= x + w || right <= x || r.y >= y + h || top <= y) { f[k++] = r; continue; }
            if (r.x < x) f[m++] = (Bp2Rect){r.x, r.y, x - r.x, r.h};
            if (right > x + w) f[m++] = (Bp2Rect){x + w, r.y, right - x - w, r.h};
            if (r.y < y) f[m++] = (Bp2Rect){r.x, r.y, r.w, y - r.y};
            if (top > y + h) f[m++] = (Bp2Rect){r.x, y + h, r.w, top - y - h};
        }
        for (int i = nf; i < m; i++) {
            Bp2Rect r = f[i];
            int in = 0;
            for (int j = 0; j < k && !in; j++) in = bp2_holds(f[j], r);
            for (int j = i + 1; j < m && !in; j++)
                if (f[j].w > r.w || f[j].h > r.h) in = bp2_holds(f[j], r);
            if (!in) f[k++] = r;
        }
    }
    B->nf[b] = k;
    B->P.work += (long)m * m / 4 + m;
}

// The skyline decode, imported from GDA's SequencePack (Wei, Oon, Zhu, Lim, EJOR 224, 2013: fitness (5)
// and (6), the waste of its Fig. 4; as rebuilt for the oriented case): every bin a skyline (segments x, y, w left to
// right, neighbours at different heights); a position the left end of a segment whose left neighbour is higher (or
// the wall), the item extending right, or the right end of one whose right neighbour is higher, extending left; an
// item sits there on the segment's height when every segment under it is at or below it. Its waste: the area under
// it above lower segments, the gap left beside it to the next higher segment when no other remaining item is that
// narrow (filled up to the lower of the item's top and that segment), the strip above it when no other remaining
// item is that low; its touching sides fn: its bottom as wide as the segment, its top at the bin's top, each side
// flush against a segment exactly its height (a wall side counts when its top is at the bin's top). The first ff
// items of the order go one by one to the position of least (another remaining item fits there, waste, -fn, bin, y,
// x) over all K bins; then, repeatedly, of every remaining item and every position, the pair of least (the
// position holds no other remaining item, waste, -fn, the item's place in the order, bin, y, x) is placed, until
// none fits. A well narrower than every remaining item is raised to its lower neighbour first (no placement lost).
typedef struct { int i, x, y, fn; long waste; } Bp2Cand;   // i: the item's place in the order
typedef struct { int side, c0, nc, d0, nd; } Bp2Pos;       // candidates c[c0 .. c0 + nc), right ends' twins d[d0 ..)
typedef struct Bp2Sky {
    Bp2Seg *s; int ns, scap;
    Bp2Pos *p; int np, pcap;
    Bp2Cand *c; int nc, ccap;
    int *d; int nd, dcap;
    char valid, dead, empty;       // empty: no item placed (every empty bin alike: only the first one priced)
    char bval, bhave;              // the bin's best pair kept (bk, at bx, by, of item bi); one found
    long bk[7];
    int bx, by, bi, stamp;         // stamp: its lists' mark in the items' membership (mem)
} Bp2Sky;

#define BP2_GROW(ptr, cap, need) do { if ((need) > (cap)) { int c_ = (cap) ? (cap) : 16; while (c_ < (need)) c_ *= 2; \
    (ptr) = realloc((ptr), sizeof(*(ptr)) * c_); (cap) = c_; if (!(ptr)) abort(); } } while (0)

static inline int bp2_imin(int a, int b) { return a < b ? a : b; }
static inline int bp2_imax(int a, int b) { return a > b ? a : b; }

static void bp2_sky_merge(Bp2Sky *S) {   // neighbours at one height joined
    int m = 0;
    for (int t = 0; t < S->ns; t++) {
        if (m && S->s[m - 1].y == S->s[t].y) S->s[m - 1].w += S->s[t].w;
        else S->s[m++] = S->s[t];
    }
    S->ns = m;
}

// a well (both neighbours higher, a wall as H) narrower than wmin raised to its lower neighbour, until none is
static void bp2_sky_raise(Bp2Sky *S, int wmin, int H) {
    for (int j = 0; j < S->ns; ) {
        Bp2Seg *s = S->s;
        int k = S->ns, lh = j == 0 ? H : s[j - 1].y, rh = j == k - 1 ? H : s[j + 1].y;
        if (s[j].w >= wmin || s[j].y >= lh || s[j].y >= rh) { j++; continue; }
        s[j].y = bp2_imin(lh, rh);
        bp2_sky_merge(S);
        j = 0;
    }
}

// w x h at (x0, y0) on the skyline: the segments it covers cut, its top one segment (o: room for ns + 2)
static void bp2_sky_put(Bp2Sky *S, Bp2Seg *o, int x0, int y0, int w, int h) {
    int xe = x0 + w, m = 0, put = 0, k = S->ns;
    const Bp2Seg *s = S->s;
    for (int t = 0; t < k; t++) {
        int a = s[t].x, e = s[t].x + s[t].w;
        if (e <= x0 || a >= xe) {
            if (a >= xe && !put) { o[m++] = (Bp2Seg){x0, y0 + h, w}; put = 1; }
            o[m++] = s[t]; continue;
        }
        if (a < x0) o[m++] = (Bp2Seg){a, s[t].y, x0 - a};
        if (!put) { o[m++] = (Bp2Seg){x0, y0 + h, w}; put = 1; }
        if (e > xe) o[m++] = (Bp2Seg){xe, s[t].y, e - xe};
    }
    if (!put) o[m++] = (Bp2Seg){x0, y0 + h, w};
    BP2_GROW(S->s, S->scap, m);
    memcpy(S->s, o, sizeof(Bp2Seg) * m); S->ns = m;
    bp2_sky_merge(S);
}

static inline int bp2_sky_concave(const Bp2Seg *s, int k, int j, int side) {
    return side == 0 ? (j == 0 || s[j - 1].y > s[j].y) : (j == k - 1 || s[j + 1].y > s[j].y);
}

// the widest item the position takes (the run of segments at or below its base)
static inline int bp2_sky_wmax(const Bp2Seg *s, int k, int j, int side, int W) {
    int y0 = s[j].y, t = j;
    if (side == 0) { while (t < k && s[t].y <= y0) t++; return (t < k ? s[t].x : W) - s[j].x; }
    while (t >= 0 && s[t].y <= y0) t--;
    return s[j].x + s[j].w - (t >= 0 ? s[t].x + s[t].w : 0);
}

// a w x h item at the position (j, side) of a fitting run: its corner, waste and touching sides; 0 when it does not fit
static int bp2_sky_eval(const Bp2Seg *s, int k, int j, int side, int w, int h, int wmin, int hmin, int W, int H,
                        int *ox, int *oy, long *owaste, int *ofn) {
    int y0 = s[j].y, x0, t;
    long waste = 0;
    if (y0 + h > H) return 0;
    if (side == 0) {
        x0 = s[j].x;
        if (x0 + w > W) return 0;
        for (t = j; t < k && s[t].x < x0 + w; t++) {
            if (s[t].y > y0) return 0;
            waste += (long)(y0 - s[t].y) * (bp2_imin(s[t].x + s[t].w, x0 + w) - bp2_imax(s[t].x, x0));
        }
    } else {
        int x1 = s[j].x + s[j].w;
        x0 = x1 - w;
        if (x0 < 0) return 0;
        for (t = j; t >= 0 && s[t].x + s[t].w > x0; t--) {
            if (s[t].y > y0) return 0;
            waste += (long)(y0 - s[t].y) * (bp2_imin(s[t].x + s[t].w, x1) - bp2_imax(s[t].x, x0));
        }
    }
    int xe = x0 + w, fn = (w == s[j].w) + (y0 + h == H);
    if (x0 == 0) fn += y0 + h == H;
    else {
        for (t = j; t >= 0 && s[t].x >= x0; t--) ;
        if (t >= 0 && s[t].x + s[t].w == x0 && s[t].y > y0 && s[t].y - y0 == h) fn++;
    }
    if (xe == W) fn += y0 + h == H;
    else {
        for (t = j; t < k && s[t].x < xe; t++) ;
        if (t < k && s[t].x == xe && s[t].y > y0 && s[t].y - y0 == h) fn++;
    }
    if (side == 0 && xe < W) {   // the gap right of a left-end placement, up to the next higher segment
        int u, wallx = W, wally = H;
        for (t = j; t < k && s[t].x + s[t].w <= xe; t++) ;
        for (u = t; u < k && s[u].y <= y0; u++) ;
        if (u < k) { wallx = s[u].x; wally = s[u].y; }
        int gap = wallx - xe;
        if (gap > 0 && gap < wmin) {
            int fill = bp2_imin(y0 + h, wally);
            for (int v = t; v < u; v++) {
                int a = bp2_imax(s[v].x, xe), b = s[v].x + s[v].w;
                if (b > a && fill > s[v].y) waste += (long)(fill - s[v].y) * (b - a);
            }
        }
    } else if (side == 1 && x0 > 0) {   // the gap left of a right-end placement
        int u, wallx = 0, wally = H;
        for (t = j; t >= 0 && s[t].x >= x0; t--) ;
        for (u = t; u >= 0 && s[u].y <= y0; u--) ;
        if (u >= 0) { wallx = s[u].x + s[u].w; wally = s[u].y; }
        int gap = x0 - wallx;
        if (gap > 0 && gap < wmin) {
            int fill = bp2_imin(y0 + h, wally);
            for (int v = t; v > u; v--) {
                int a = s[v].x, b = bp2_imin(s[v].x + s[v].w, x0);
                if (b > a && fill > s[v].y) waste += (long)(fill - s[v].y) * (b - a);
            }
        }
    }
    int top = H - (y0 + h);
    if (top > 0 && top < hmin) waste += (long)top * w;
    *ox = x0; *oy = y0; *owaste = waste; *ofn = fn;
    return 1;
}

// keys compared in order, the least first
static inline int bp2_key_less(const long *a, const long *b) {
    for (int t = 0; t < 7; t++) if (a[t] != b[t]) return a[t] < b[t];
    return 0;
}

// the skyline decode of seq[0 .. k) into B->K bins, its first ff items by the first fitness; the cost of the items left
// out; with out, per item of seq (bin or -1, x, y, 0)
static long bp2_sky(Bp2 *B, const int *seq, int k, int ff, int *out) {
    int K = B->K, W = B->W, H = B->H;
    long work = 0;
    if (ff > k) ff = k;
    if ((long)K * k > B->memcap) {
        B->mem = realloc(B->mem, sizeof(int) * (long)K * k);
        if (!B->mem) abort();
        memset(B->mem + B->memcap, 0, sizeof(int) * ((long)K * k - B->memcap)); B->memcap = (long)K * k;
    }
    int *SW = B->sw, *SH = B->sh;
    char *done = B->done;
    for (int t = 0; t < k; t++) { SW[t] = B->iw[seq[t]]; SH[t] = B->ih[seq[t]]; done[t] = 0; }
    for (int b = 0; b < K; b++) {
        Bp2Sky *S = &B->sk[b];
        BP2_GROW(S->s, S->scap, 1);
        S->s[0] = (Bp2Seg){0, 0, W}; S->ns = 1; S->valid = 0; S->dead = 0; S->empty = 1;
    }
    if (out) for (int t = 0; t < k; t++) out[4 * seq[t]] = -1;
    long c = 0;
    // the first ff items in their order, each at its best position
    for (int t = 0; t < ff; t++) {
        int wmin = W + 1, hmin = H + 1;
        for (int i = 0; i < k; i++) if (!done[i] && i != t) { wmin = bp2_imin(wmin, SW[i]); hmin = bp2_imin(hmin, SH[i]); }
        work += k;
        int wa = bp2_imin(wmin, SW[t]), have = 0, e1 = 0, bb = -1, bx = 0, by = 0;
        long best[7];
        for (int b = 0; b < K; b++) {
            Bp2Sky *S = &B->sk[b];
            if (S->empty && e1) continue;
            e1 |= S->empty;
            bp2_sky_raise(S, wa, H);
            const Bp2Seg *s = S->s;
            int ns = S->ns;
            work += ns;
            for (int j = 0; j < ns; j++) for (int side = 0; side < 2; side++) {
                if (!bp2_sky_concave(s, ns, j, side)) continue;
                if (side == 1 && SW[t] == s[j].w && bp2_sky_concave(s, ns, j, 0)) continue;   // the left end's placement
                int wm = bp2_sky_wmax(s, ns, j, side, W), hm = H - s[j].y;
                if (SW[t] > wm || SH[t] > hm) continue;
                int x, y, fn;
                long waste;
                if (!bp2_sky_eval(s, ns, j, side, SW[t], SH[t], wmin, hmin, W, H, &x, &y, &waste, &fn)) continue;
                int other = 0;
                for (int i = 0; i < k && !other; i++) other = !done[i] && i != t && SW[i] <= wm && SH[i] <= hm;
                work += k;
                long key[7] = {other, waste, -fn, b, y, x, 0};
                if (!have || bp2_key_less(key, best)) { memcpy(best, key, sizeof best); have = 1; bb = b; bx = x; by = y; }
            }
        }
        done[t] = 1;
        if (have) {
            bp2_sky_put(&B->sk[bb], B->seg2, bx, by, SW[t], SH[t]); B->sk[bb].empty = 0;
            if (out) { out[4 * seq[t]] = bb; out[4 * seq[t] + 1] = bx; out[4 * seq[t] + 2] = by; out[4 * seq[t] + 3] = 0; }
        } else c += B->wt[seq[t]] * B->area[seq[t]];
    }
    // the rest: the best pair of a remaining item and a position, until none fits; a bin's lists kept until it takes an
    // item or the remaining minima change (an item placed leaves every list)
    int left = k - ff, cw[6] = {-1, -1, -1, -1, -1, -1};
    while (left > 0) {
        int w1 = W + 1, w2 = W + 1, h1 = H + 1, h2 = H + 1, iw1 = -1, ih1 = -1;
        for (int i = 0; i < k; i++) if (!done[i]) {
            int w = SW[i], h = SH[i];
            if (w < w1) { w2 = w1; w1 = w; iw1 = i; } else if (w < w2) w2 = w;
            if (h < h1) { h2 = h1; h1 = h; ih1 = i; } else if (h < h2) h2 = h;
        }
        work += k;
        if (w1 != cw[0] || w2 != cw[1] || iw1 != cw[2] || h1 != cw[3] || h2 != cw[4] || ih1 != cw[5]) {
            for (int b = 0; b < K; b++) B->sk[b].valid = 0;
            cw[0] = w1; cw[1] = w2; cw[2] = iw1; cw[3] = h1; cw[4] = h2; cw[5] = ih1;
        }
        long best[7];
        int have = 0, bb = -1, bx = 0, by = 0, bi = -1, e1 = 0;
        for (int b = 0; b < K; b++) {
            Bp2Sky *S = &B->sk[b];
            if (S->empty && e1) continue;
            e1 |= S->empty;
            if (S->dead) continue;
            if (!S->valid) {
                bp2_sky_raise(S, w1, H);
                const Bp2Seg *s = S->s;
                int ns = S->ns;
                S->np = S->nc = S->nd = 0;
                for (int j = 0; j < ns; j++) for (int side = 0; side < 2; side++) {
                    if (!bp2_sky_concave(s, ns, j, side)) continue;
                    int wm = bp2_sky_wmax(s, ns, j, side, W), hm = H - s[j].y, sw = s[j].w;
                    int twin = side == 1 && bp2_sky_concave(s, ns, j, 0), wm0 = twin ? bp2_sky_wmax(s, ns, j, 0, W) : 0;
                    int c0 = S->nc, d0 = S->nd;
                    for (int i = 0; i < k; i++) if (!done[i]) {
                        work++;
                        if (SH[i] > hm) continue;
                        if (twin && SW[i] == sw) {   // the left end's placement: counted here, priced there
                            if (SW[i] <= wm0) { BP2_GROW(S->d, S->dcap, S->nd + 1); S->d[S->nd++] = i; }
                            continue;
                        }
                        if (SW[i] > wm) continue;
                        int x, y, fn;
                        long waste;
                        bp2_sky_eval(s, ns, j, side, SW[i], SH[i], i == iw1 ? w2 : w1, i == ih1 ? h2 : h1, W, H, &x, &y, &waste, &fn);
                        BP2_GROW(S->c, S->ccap, S->nc + 1);
                        S->c[S->nc++] = (Bp2Cand){i, x, y, fn, waste};
                    }
                    if (S->nc == c0) { S->nd = d0; continue; }
                    BP2_GROW(S->p, S->pcap, S->np + 1);
                    S->p[S->np++] = (Bp2Pos){side, c0, S->nc - c0, d0, S->nd - d0};
                }
                S->valid = 1; S->bval = 0;
                if (S->nc == 0) { S->dead = 1; continue; }   // nothing left fits this bin, now or later
                if (B->stampc == 1 << 30) { memset(B->mem, 0, sizeof(int) * B->memcap); B->stampc = 0; }
                S->stamp = ++B->stampc;
                int *mb = B->mem + (long)b * k;
                for (int r = 0; r < S->nc; r++) mb[S->c[r].i] = S->stamp;
                for (int r = 0; r < S->nd; r++) mb[S->d[r]] = S->stamp;
            }
            if (!S->bval) {   // the bin's best pair, kept until its lists change or an item they hold is placed
                S->bval = 1; S->bhave = 0;
                for (int q = 0; q < S->np; q++) {
                    const Bp2Pos *p = &S->p[q];
                    const Bp2Cand *cc = S->c + p->c0;
                    int live = 0;
                    for (int r = 0; r < p->nc; r++) live += !done[cc[r].i];
                    work += p->nc;
                    if (live == 0) continue;
                    if (p->side == 1) for (int r = 0; r < p->nd; r++) live += !done[S->d[p->d0 + r]];
                    for (int r = 0; r < p->nc; r++) {
                        if (done[cc[r].i]) continue;
                        long key[7] = {live == 1 ? 0 : 1, cc[r].waste, -cc[r].fn, cc[r].i, b, cc[r].y, cc[r].x};
                        if (!S->bhave || bp2_key_less(key, S->bk)) {
                            memcpy(S->bk, key, sizeof key); S->bhave = 1; S->bx = cc[r].x; S->by = cc[r].y; S->bi = cc[r].i;
                        }
                    }
                }
            }
            work++;
            if (S->bhave && (!have || bp2_key_less(S->bk, best))) {
                memcpy(best, S->bk, sizeof best); have = 1; bb = b; bx = S->bx; by = S->by; bi = S->bi;
            }
        }
        if (!have) break;
        bp2_sky_put(&B->sk[bb], B->seg2, bx, by, SW[bi], SH[bi]); B->sk[bb].empty = 0;
        B->sk[bb].valid = 0;
        done[bi] = 1; left--;
        for (int b = 0; b < K; b++) {   // bins whose lists hold the item placed: their best pairs read again
            Bp2Sky *S = &B->sk[b];
            if (S->valid && S->bval && B->mem[(long)b * k + bi] == S->stamp) S->bval = 0;
        }
        work += K;
        if (out) { out[4 * seq[bi]] = bb; out[4 * seq[bi] + 1] = bx; out[4 * seq[bi] + 2] = by; out[4 * seq[bi] + 3] = 0; }
    }
    for (int i = ff; i < k; i++) if (!done[i]) c += B->wt[seq[i]] * B->area[seq[i]];
    // The number of candidate pairs varies even for two orders of the same
    // items. Reject an unaffordable trial before it can replace the incumbent.
    if (!perm_fits(&B->P, work / 8 + k)) longjmp(B->stop, 1);
    B->P.work += work / 8 + k;
    return c;
}

// the decode of seq[0 .. k) into B->K bins; the cost of the items left out; with out, per item (bin or -1, x, y, turned)
static long bp2_decode(Bp2 *B, const int *seq, int k, int *out) {
    if (B->ffr >= 0) return bp2_sky(B, seq, k, (int)(B->ffr * k), out);
    int K = B->K, first = 0;
    long c = 0;
    for (int b = 0; b < K; b++) { B->used[b] = 0; *bp2_room(B, b, 1) = (Bp2Rect){0, 0, B->W, B->H}; B->nf[b] = 1; }
    for (int q = 0; q < k; q++) {
        int i = seq[q], w = B->iw[i], h = B->ih[i], placed = 0;
        long before = B->P.work;
        while (first < K && B->used[first] == B->abin) first++;
        for (int b = first; b < K && !placed; b++) {
            if (B->used[b] + B->area[i] > B->abin) continue;
            int x, y, r = bp2_mr_fit(B, b, w, h, &x, &y);
            if (r < 0) continue;
            bp2_mr_put(B, b, x, y, r ? h : w, r ? w : h);
            B->used[b] += B->area[i]; placed = 1;
            if (out) { out[4 * i] = b; out[4 * i + 1] = x; out[4 * i + 2] = y; out[4 * i + 3] = r; }
        }
        if (!placed) {
            c += B->wt[i] * B->area[i];
            if (out) { out[4 * i] = -1; B->miss[i] = B->P.work - before + 1; }
        }
        B->P.work += 1;
    }
    return c;
}

// with the sky decode and a CPU deadline: whether it has passed, the clock read at each call (a squeeze or a move of
// the sky decode takes far more than the read; perm_late's 2^16 work between reads is milliseconds here)
static inline int bp2_late(Bp2 *B) {
    if (B->ffr < 0 || perm_cpu_end <= 0.0) return 0;
    return B->P.late = B->P.late || cpu_now() >= perm_cpu_end;
}

static int bp2_pos(Perm *P, const int *seq, int k, int x, long *val) {
    Bp2 *B = (Bp2 *)P;
    int bp = 0;
    long bc = -1;
    for (int t = 0; t < BP2_DRAW && t <= k && !(t && bp2_late(B)); t++) {   // past the deadline: the positions read
        int p = t == 0 ? 0 : rng_below(&P->rng, k + 1);
        memcpy(B->seq2, seq, sizeof(int) * p); B->seq2[p] = x; memcpy(B->seq2 + p + 1, seq + p, sizeof(int) * (k - p));
        long c = bp2_decode(B, B->seq2, k + 1, NULL);
        if (bc < 0 || c < bc) { bc = c; bp = p; }
    }
    *val = bc;
    return bp;
}

static void bp2_restart(Bp2 *B) {   // the weights back to 1, the costs re-read at the new K
    Perm *P = &B->P;
    for (int i = 0; i < P->n; i++) B->wt[i] = 1;
    P->cc = bp2_decode(B, P->cur, P->n, NULL);
    P->bc = B->ffr >= 0 && !memcmp(P->best, P->cur, sizeof(int) * P->n)
        ? P->cc : bp2_decode(B, P->best, P->n, NULL);
}

// When even a single bin holds many items, restart the first few repairs
// with short swap lists before spending full tabu passes on each pair.
static int bp2_brief(Bp2 *B) {
    return B->K > 2 && !B->shot && B->P.n > 16 * B->K && B->nforce < 9;
}

// GDA's TabuPack (imported; for nb <= 2 bins: no force inside): the items U[0 .. m) by decreasing area
// (stable) decoded into nb fresh bins with each first-fitness share 0, m / 2, m in turn; from each, `iter` steps of
// its tabu search: of up to 10 drawn swaps of two items of different sizes (200 draws at most) not tabu, the best
// decode taken, its pair tabu for 3 m steps. The least cost (weight times area left out) found goes to out (per
// item of U); returns it, 0 at once when one leaves nothing out. Each decode counted on the walk's work.
static long bp2_tabu(Bp2 *B, int *U, int m, int nb, int iter, int *out) {
    Perm *P = &B->P;
    int K = B->K, *seq = B->seq2, *s2 = B->tq;
    int brief = bp2_brief(B);
    long best = -1;
    B->K = nb;
    for (int a = 1; a < m; a++) {   // insertion sort: decreasing area, stable
        int x = U[a], b = a;
        while (b > 0 && B->area[U[b - 1]] < B->area[x]) { U[b] = U[b - 1]; b--; }
        U[b] = x;
    }
    for (int r = 0; r < (brief ? 1 : 3) && best != 0 && !P->late; r++) {
        int ff = r == 0 ? 0 : r == 1 ? m / 2 : m;
        memcpy(seq, U, sizeof(int) * m);
        long c = bp2_sky(B, seq, m, ff, B->fq);
        if (best < 0 || c < best) { best = c; for (int q = 0; q < m; q++) memcpy(out + 4 * seq[q], B->fq + 4 * seq[q], 4 * sizeof(int)); }
        B->ntl = 0;
        for (int it = 1; it <= iter && best != 0 && m >= 2; it++) {
            int made = 0, ba = -1, bb = -1;
            long bc = -1;
            for (int tries = 0; made < (brief ? 2 : 10) && tries < 200; tries++) {
                int a = rng_below(&P->rng, m), b = rng_below(&P->rng, m);
                if (a == b) continue;
                int ia = seq[a], ib = seq[b];
                if (B->iw[ia] == B->iw[ib] && B->ih[ia] == B->ih[ib]) continue;
                int lo = ia < ib ? ia : ib, hi = ia ^ ib ^ lo, tabu = 0;
                for (int t = 0; t < B->ntl && !tabu; t++) tabu = B->tl[3 * t] == lo && B->tl[3 * t + 1] == hi && B->tl[3 * t + 2] > it;
                if (tabu) continue;
                made++;
                memcpy(s2, seq, sizeof(int) * m); s2[a] = ib; s2[b] = ia;
                long c2 = bp2_sky(B, s2, m, ff, B->fq);
                if (c2 < best) { best = c2; for (int q = 0; q < m; q++) memcpy(out + 4 * s2[q], B->fq + 4 * s2[q], 4 * sizeof(int)); }
                if (best == 0 || (m > 12 && bp2_late(B))) break;
                if (bc < 0 || c2 < bc) { bc = c2; ba = a; bb = b; }
            }
            if (best == 0 || ba < 0 || P->late) break;
            int t = seq[ba]; seq[ba] = seq[bb]; seq[bb] = t;
            int lo = seq[ba] < seq[bb] ? seq[ba] : seq[bb], hi = seq[ba] ^ seq[bb] ^ lo;
            B->tl[3 * B->ntl] = lo; B->tl[3 * B->ntl + 1] = hi; B->tl[3 * B->ntl + 2] = it + 3 * m; B->ntl++;
        }
    }
    B->K = K;
    return best;
}

// On small squeezes try assigning the items directly. Area and pairwise
// incompatibilities rule out many assignments before any coordinates are needed.
#define BP2_SMALL 16
typedef struct {
    int n, left, cap[2], dim[2][BP2_SMALL], clash[BP2_SMALL];
    long area[BP2_SMALL], cost[BP2_SMALL], best;
    int b[BP2_SMALL], pos[2][BP2_SMALL];
} Bp2Small;

// Start each item at the origin. To remove an overlap, at least one
// coordinate must grow to the far side of the other item or further.
static int bp2_separate(Bp2Small *s, unsigned mask, int depth) {
    if (--s->left < 0 || depth == 64) { s->left = -1; return 0; }
    int *x = s->pos[0], *y = s->pos[1], *w = s->dim[0], *h = s->dim[1];
    for (unsigned a = mask; a; a &= a - 1) {
        int i = __builtin_ctz(a);
        for (unsigned b = a & (a - 1); b; b &= b - 1) {
            int j = __builtin_ctz(b);
            if (x[i] + w[i] <= x[j] || x[j] + w[j] <= x[i] || y[i] + h[i] <= y[j] || y[j] + h[j] <= y[i]) continue;
            for (int k = 0; k < 4; k++) {
                int d = k & 1, u = k < 2 ? j : i, v = u ^ i ^ j;
                int old = s->pos[d][u], p = s->pos[d][v] + s->dim[d][v];
                if (p > s->cap[d] - s->dim[d][u]) continue;
                s->pos[d][u] = p;
                if (bp2_separate(s, mask, depth + 1)) return 1;
                s->pos[d][u] = old;
            }
            return 0;
        }
    }
    return 1;
}

static int bp2_assign(Bp2Small *s, int i, int a, int b, long x, long y, long cost) {
    if (cost >= s->best || --s->left < 0) return 0;
    if (i == s->n) {
        memset(s->pos, 0, sizeof s->pos);
        if (!bp2_separate(s, a, 0) || !bp2_separate(s, b, 0)) return 0;
        s->best = cost;
        return 1;
    }
    long t = s->area[i];
    s->b[i] = 0;
    if (t <= x && !(s->clash[i] & a) && bp2_assign(s, i + 1, a | (1 << i), b, x - t, y, cost)) return 1;
    s->b[i] = 1;
    if (a && t <= y && !(s->clash[i] & b) && bp2_assign(s, i + 1, a, b | (1 << i), x, y - t, cost)) return 1;
    s->b[i] = -1;
    return bp2_assign(s, i + 1, a, b, x, y, cost + s->cost[i]);
}

// Return -1 on reaching the node limit so the tabu search can take over.
static long bp2_small(Bp2 *B, int m, int two, long cost) {
    int *u = B->uq;
    // A jump to the bound has more omitted items and more ways to reassign them.
    int nodes = B->shot ? 2048 : 512;
    Bp2Small s = {.n = m, .left = nodes, .best = cost, .cap = {B->W, B->H}};
    for (int i = 0; i < m; i++) {
        int t = u[i];
        s.dim[0][i] = B->iw[t]; s.dim[1][i] = B->ih[t];
        s.area[i] = B->area[t]; s.cost[i] = B->area[t] * B->wt[t];
        for (int j = 0; j < i; j++)
            if (B->iw[t] > B->W - B->iw[u[j]] && B->ih[t] > B->H - B->ih[u[j]]) s.clash[i] |= 1 << j;
    }
    int ok = bp2_assign(&s, 0, 0, 0, B->abin, two ? B->abin : 0, 0);
    int work = m * m + nodes - s.left;
    if (!perm_fits(&B->P, work)) return cost;
    B->P.work += work;
    if (!ok) return s.left < 0 ? -1 : cost;
    for (int i = 0; i < m; i++) {
        int *p = B->pl + 4 * u[i];
        p[0] = s.b[i]; p[1] = s.pos[0][i]; p[2] = s.pos[1][i];
    }
    return s.best;
}

// GDA's Squeeze (imported): the items of bins b1 (and b2) and every item left out repacked into those bins
// (bp2_tabu); taken when it leaves less out (by weight times area). *c the packing fp's cost; returns whether taken
static int bp2_squeeze(Bp2 *B, int b1, int b2, int iter, long *c) {
    int n = B->P.n, m = 0, *fp = B->fp, *U = B->uq;
    for (int i = 0; i < n; i++) if (fp[4 * i] < 0) U[m++] = i;
    for (int i = 0; i < n; i++) if (fp[4 * i] == b1) U[m++] = i;
    if (b2 != b1) for (int i = 0; i < n; i++) if (fp[4 * i] == b2) U[m++] = i;
    int *sub = B->pl;
    long s = m <= BP2_SMALL ? bp2_small(B, m, b1 != b2, *c) : -1;
    if (s < 0) {
        if (!perm_fits(&B->P, B->sqmax)) return 0;
        s = bp2_tabu(B, U, m, b2 == b1 ? 1 : 2, iter < m ? iter : m, sub);
    }
    if (s >= *c) return 0;
    for (int q = 0; q < m; q++) {
        int i = U[q], *f = fp + 4 * i, *g = sub + 4 * i;
        f[0] = g[0] < 0 ? -1 : g[0] == 0 ? b1 : b2; f[1] = g[1]; f[2] = g[2]; f[3] = 0;
    }
    *c = s;
    return 1;
}

// Choose the first partial packing before starting a costly repair.
// Longest side first favours items that cannot fit between most neighbours.
static long bp2_start_force(Bp2 *B, long c) {
    int n = B->P.n, *q = B->seq2;
    for (int i = 0; i < n; i++) {
        int a = B->P.best[i], j = i;
        int length = bp2_imax(B->iw[a], B->ih[a]);
        while (j && bp2_imax(B->iw[q[j - 1]], B->ih[q[j - 1]]) < length) {
            q[j] = q[j - 1]; j--;
        }
        q[j] = a;
    }
    // On a jump also try placing the larger half in order before matching pairs.
    int extra = B->shot != 0;
    for (int k = -extra; k <= extra && c && !bp2_late(B); k++) {
        long cost = bp2_sky(B, k < 0 ? B->P.best : q, n, k ? n / 2 : 0, B->fq);
        if (cost < c) {
            int *p = B->fq; B->fq = B->fp; B->fp = p;
            c = cost;
        }
    }
    return c;
}

// GDA's ForcePack (imported, TabuPack's last step): squeezes of every bin and pair of bins of the K-bin packing fp (cost
// *c) in turn, again while one is taken; stops when nothing is left out, at the CPU deadline or where a squeeze (the
// most one has taken) would pass the run's end. Returns 1 when nothing is left out, -1 when stopped there, else 0
static int bp2_force(Bp2 *B, long *c) {
    Perm *P = &B->P;
    int K = B->K;
    for (int again = 1, raised = 0; again && *c > 0; ) {
        again = 0;
        for (int i = 0; i < K && *c > 0; i++) for (int j = 0; j <= i && *c > 0; j++) {
            if (bp2_late(B) || !perm_fits(P, B->sqmax)) return -1;
            long w = P->work;
            again |= bp2_squeeze(B, i, j, B->iter, c);
            if (P->work - w > B->sqmax) B->sqmax = P->work - w;
        }
        // Break a plateau by repricing the omitted items in this packing.
        if (!again && *c && K > 2 && !raised) {
            if (!perm_fits(P, P->n)) return -1;
            for (int i = 0; i < P->n; i++) if (B->fp[4 * i] < 0) {
                B->wt[i]++;
                *c += B->area[i];
            }
            P->work += P->n;
            raised = again = 1;
        }
    }
    return *c == 0;
}

// the placement pl of K bins (nothing left out) as the best packing: its bins renumbered in order, the empty dropped;
// returns the bins it fills
static int bp2_store(Bp2 *B, const int *pl, int K) {
    int n = B->P.n, *map = B->uq, k = 0;
    for (int b = 0; b < K; b++) map[b] = -1;
    for (int i = 0; i < n; i++) map[pl[4 * i]] = 0;
    for (int b = 0; b < K; b++) if (map[b] == 0) map[b] = k++;
    for (int i = 0; i < n; i++) { memcpy(B->solpl + 4 * i, pl + 4 * i, 4 * sizeof(int)); B->solpl[4 * i] = map[pl[4 * i]]; }
    return k;
}

// the sky decode's first count: the fewest bins from lb up whose decode of the order leaves nothing out, by steps
// doubling from lb, then halving back (each count one decode)
static int bp2_sky_first(Bp2 *B, const int *ord, int lb) {
    int n = B->P.n, lo = lb, hi, step = 1;
    for (hi = lb; ; hi = hi + step < n ? hi + step : n, step *= 2) {
        B->K = hi;
        if (bp2_decode(B, ord, n, NULL) == 0 || hi == n) break;
        lo = hi + 1;
    }
    while (lo < hi) {   // the fewest in [lo, hi] (hi leaves nothing out)
        int m = lo + (hi - lo) / 2;
        B->K = m;
        if (bp2_decode(B, ord, n, NULL) == 0) hi = m; else lo = m + 1;
    }
    return hi;
}

// a walk: the items by decreasing height (then width), a packing in as many bins as the decode opens, then K one less;
// with the sky decode (ffr >= 0) the items by decreasing area, the count bp2_sky_first's.
// lb: the bound; Tp: the acceptance's temperature in units of the mean item area; shot: see below.
void *pfa_bp2_new(int n, const int *w, const int *h, int W, int H, int rot, int lb, uint64_t seed, double Tp, int shuffle,
                  double ffr, int shot) {
    Bp2 *B = calloc(1, sizeof(Bp2));
    Perm *P = &B->P;
    perm_init(P, n, 1, seed);
    B->W = W; B->H = H; B->rot = rot; B->iw = w; B->ih = h; B->lb = lb; B->abin = (long)W * H; B->ffr = ffr;
    B->used = malloc(sizeof(long) * n);
    B->area = malloc(sizeof(long) * n); B->wt = malloc(sizeof(long) * n); B->seq2 = malloc(sizeof(int) * n); B->sol = malloc(sizeof(int) * n);
    B->pl = malloc(sizeof(int) * 4 * n); B->miss = malloc(sizeof(long) * n); B->tq = malloc(sizeof(int) * n);
    B->nf = malloc(sizeof(int) * n); B->fr = calloc(n, sizeof(Bp2Rect *)); B->fcp = calloc(n, sizeof(int));
    if (ffr >= 0) {
        B->sk = calloc(n, sizeof(Bp2Sky)); B->sw = malloc(sizeof(int) * n); B->sh = malloc(sizeof(int) * n);
        B->done = malloc(n); B->seg2 = malloc(sizeof(Bp2Seg) * (2 * n + 4));
    }
    double mean = 0;
    for (int i = 0; i < n; i++) { B->area[i] = (long)w[i] * h[i]; B->wt[i] = 1; mean += B->area[i]; P->ord[i] = i; }
    P->T = Tp * mean / n;
    if (shuffle) rng_shuffle(&P->rng, P->ord, n);
    else if (ffr >= 0) for (int a = 1; a < n; a++) {   // insertion sort: decreasing area, stable
        int x = P->ord[a], b = a;
        while (b > 0 && B->area[P->ord[b - 1]] < B->area[x]) { P->ord[b] = P->ord[b - 1]; b--; }
        P->ord[b] = x;
    }
    else for (int a = 1; a < n; a++) {   // insertion sort: decreasing height, then width, stable
        int x = P->ord[a], b = a;
        while (b > 0 && (h[P->ord[b - 1]] < h[x] || (h[P->ord[b - 1]] == h[x] && w[P->ord[b - 1]] < w[x]))) { P->ord[b] = P->ord[b - 1]; b--; }
        P->ord[b] = x;
    }
    B->K = ffr >= 0 ? bp2_sky_first(B, P->ord, lb) : n;
    // In one bin a large first item can fix the rest of the skyline.
    // Defer it once before giving up on the area bound.
    if (ffr >= 0 && lb == 1 && B->K > 1 && !shuffle) {
        memcpy(B->seq2, P->ord + 1, sizeof(int) * (n - 1));
        B->seq2[n - 1] = P->ord[0];
        int k = B->K;
        B->K = 1;
        if (bp2_decode(B, B->seq2, n, NULL) == 0) memcpy(P->ord, B->seq2, sizeof(int) * n);
        else B->K = k;
    }
    B->solpl = malloc(sizeof(int) * 4 * n); B->fp = malloc(sizeof(int) * 4 * n); B->fq = malloc(sizeof(int) * 4 * n);
    B->uq = malloc(sizeof(int) * n); B->tl = malloc(sizeof(int) * 3 * n); B->iter = 1; B->sqnew = 1;
    bp2_decode(B, P->ord, n, B->pl);
    int k = 0;
    for (int i = 0; i < n; i++) if (B->pl[4 * i] + 1 > k) k = B->pl[4 * i] + 1;
    B->kbest = bp2_store(B, B->pl, k); memcpy(B->sol, P->ord, sizeof(int) * n);
    memcpy(P->cur, P->ord, sizeof(int) * n); memcpy(P->best, P->ord, sizeof(int) * n);
    // GDA's goal first, the bound, where the first packing is within `shot` bins of it (further from it, every
    // squeeze repacks many items left out: those forces cost more than the descent)
    B->shot = ffr >= 0 && k > lb + 1 && k <= lb + shot ? 3 : 0;
    if (k > lb) { B->K = B->shot ? lb : k - 1; bp2_restart(B); }
    else { B->K = k; P->cc = P->bc = 0; }   // at the bound: the order leaves nothing out in its k bins (weights 1), no walk
    return B;
}

void pfa_bp2_free(void *h) {
    Bp2 *B = h;
    for (int b = 0; b < B->P.n; b++) free(B->fr[b]);
    perm_release(&B->P);
    free(B->used); free(B->area); free(B->wt); free(B->seq2); free(B->sol); free(B->pl); free(B->miss); free(B->tq); free(B->nf);
    free(B->fr); free(B->fcp); free(B->solpl); free(B->fp); free(B->fq); free(B->uq); free(B->tl);
    if (B->sk) {
        for (int b = 0; b < B->P.n; b++) { free(B->sk[b].s); free(B->sk[b].p); free(B->sk[b].c); free(B->sk[b].d); }
        free(B->sk); free(B->sw); free(B->sh); free(B->done); free(B->seg2); free(B->mem);
    }
    free(B);
}

long pfa_bp2_work(void *h) { return ((Bp2 *)h)->P.work; }

void pfa_bp2_books(void *h, int64_t *out) {
    Bp2 *B = h;
    out[0] = B->P.kicks; out[1] = B->P.folds; out[2] = B->P.fold_falls; out[3] = B->P.work;
}

// the bins of the best packing; in out its order, then its placement (per item bin, x, y, turned)
long pfa_bp2_best(void *h, int *out) {
    Bp2 *B = h;
    memcpy(out, B->sol, sizeof(int) * B->P.n);
    memcpy(out + B->P.n, B->solpl, sizeof(int) * 4 * B->P.n);
    return B->kbest;
}

// a packing kept, pl its placement in K bins (with the sky decode its count the bins it fills): K one less (down to
// the bound), the weights back to 1, a force due
static void bp2_kept(Bp2 *B, const int *pl) {
    Perm *P = &B->P;
    int k = bp2_store(B, pl, B->K);
    B->kbest = B->ffr >= 0 ? k : B->K; memcpy(B->sol, P->best, sizeof(int) * P->n);
    B->K = B->kbest;
    memcpy(P->cur, P->best, sizeof(int) * P->n);
    if (B->K > B->lb) B->K--;
    B->sqnew = 1; B->shot = 0;
    bp2_restart(B);
}

// moves until `left` more counted work, the bound reached, or a move (its work the most one has taken) would pass
// the run's end (common.c's cap): an item (half the time one the order leaves out) taken
// out and put back at the best of BP2_DRAW drawn positions, perm.c's acceptance at its temperature; every BP2_EVERY moves
// the weights of the items the current order leaves out rise by one. With the sky decode, GDA's force (bp2_force) on
// the packing of the walk's best order decoded with GDA's three first-fitness shares (0, n / 2, n) in turn: first
// three at the bound (GDA's goal: its first target the bound), then at each new count and whenever the moves since
// the last force have taken its work; the squeeze's tabu steps doubled after each three that end with items left out
// (GDA's iter)
#define BP2_EVERY 8
long pfa_bp2_slice(void *h, long left) {
    Bp2 *B = h;
    // A zero-work pull hands a proven solution back to the scheduler immediately.
    if (B->ffr >= 0 && (B->kbest == B->lb || B->P.late)) return B->kbest;
    Perm *P = &B->P;
    int n = P->n;
    long until = P->work + (left > 0 ? left : 1);
    perm_open(P);
    if (setjmp(B->stop)) {
        P->late = 1;
        perm_shut(P);
        return B->kbest;
    }
    if (perm_fits(P, 1)) P->work++;
    while (P->work < until && B->kbest > B->lb && perm_fits(P, B->mv) && !bp2_late(B)) {
        if (B->ffr >= 0 && (B->shot || B->sqnew || P->work - B->sqw >= B->sqc)) {
            int ff = B->nforce % 3 == 0 ? 0 : B->nforce % 3 == 1 ? n / 2 : n;
            int brief = bp2_brief(B);
            if (brief) ff = 0;
            long w = P->work, c = bp2_sky(B, P->best, n, ff, B->fp);
            if (B->nforce == 0 && B->K > 2 && c) c = bp2_start_force(B, c);
            memcpy(B->miss, B->wt, sizeof(long) * n);
            int r = c == 0 ? 1 : bp2_force(B, &c);
            memcpy(B->wt, B->miss, sizeof(long) * n);
            B->nforce++;
            B->sqnew = 0;
            if (r > 0) bp2_kept(B, B->fp);
            else if (r == 0 && B->shot) {   // the bound not reached: the walk one below the first packing
                if (--B->shot == 0) { B->K = B->kbest - 1; B->sqnew = 1; bp2_restart(B); }
            }
            else if (r == 0 && brief) B->sqnew = 1;
            else if (r == 0 && B->nforce % 3 == 0 && B->iter < (1 << 20)) B->iter *= 2;
            B->sqw = P->work; B->sqc = P->work - w;
            if (r < 0) break;
            continue;
        }
        long w1 = P->work;
        memcpy(P->tmp, P->cur, sizeof(int) * n);
        bp2_decode(B, P->cur, n, B->pl);
        int leftout = 0;
        for (int q = 0; q < n; q++) if (B->pl[4 * P->cur[q]] < 0) P->rem[leftout++] = q;
        int at = leftout && (rng_next(&P->rng) & 1) ? P->rem[rng_below(&P->rng, leftout)] : rng_below(&P->rng, n);
        int x = P->tmp[at];
        long c;
        memmove(P->tmp + at, P->tmp + at + 1, sizeof(int) * (n - 1 - at));
        // Removing an omitted item preserves every placement of the maximal-rectangles decode and saves exactly its
        // failed fit in the work model; the sky decode's choices read every remaining item, so it decodes again
        if (B->ffr < 0 && B->pl[4 * x] < 0) P->work += P->work - w1 - B->miss[x];
        else bp2_decode(B, P->tmp, n - 1, NULL);
        int pos = bp2_pos(P, P->tmp, n - 1, x, &c);
        perm_put(P->tmp, n - 1, pos, x);
        P->kicks++;
        perm_accept(P, c);
        if (P->bc == 0) {   // the best order's placement (not counted: the decode is the one that priced it)
            long w = P->work, end = P->end;
            P->end = LONG_MAX;
            bp2_decode(B, P->best, n, B->pl);
            P->work = w; P->end = end;
            bp2_kept(B, B->pl);
        }
        else if (P->kicks % BP2_EVERY == 0) {
            long before = P->work;
            P->cc = bp2_decode(B, P->cur, n, B->pl);
            if (B->ffr >= 0 && !perm_fits(P, P->work - before)) break;
            for (int i = 0; i < n; i++) if (B->pl[4 * i] < 0) { B->wt[i]++; P->cc += B->area[i]; }
            P->work += P->work - before;   // repricing the same placements has the same decode price
            P->bc = bp2_decode(B, P->best, n, NULL);
            if (P->cc < P->bc) { P->bc = P->cc; memcpy(P->best, P->cur, sizeof(int) * n); }
        }
        if (P->work - w1 > B->mv) B->mv = P->work - w1;
    }
    perm_shut(P);
    return B->kbest;
}

// a walk whose own packing takes more bins than the run's best (other: its order, then its placement, in kother bins)
// joins the run's count: its best packing becomes other, K one below kother, the weights back to 1; its order stays
// its own; not past the run's end. Returns whether it joined
int pfa_bp2_join(void *h, const int *other, int kother) {
    Bp2 *B = h;
    if (kother >= B->kbest || kother <= B->lb) return 0;
    perm_open(&B->P);
    if (setjmp(B->stop)) {
        B->P.late = 1;
        perm_shut(&B->P);
        return 0;
    }
    int fits = perm_fits(&B->P, B->mv);   // its two decodes take less than a move
    if (fits) {
        B->kbest = kother; memcpy(B->sol, other, sizeof(int) * B->P.n);
        memcpy(B->solpl, other + B->P.n, sizeof(int) * 4 * B->P.n);
        B->K = kother - 1;
        B->sqnew = 1; B->shot = 0;
        bp2_restart(B);
    }
    perm_shut(&B->P);
    return fits;
}
