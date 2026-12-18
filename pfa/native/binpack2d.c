// Two-dimensional bin packing (rectangles in W x H bins, the items oriented or turned by 90 degrees): bin packing's
// partial form on an order. The state is an order of the items; a decode places them one by one, each at the lowest
// (then leftmost) position of the first of K bins that holds it (on the bin's maximal free rectangles; both
// orientations with rotation), and an item that fits nowhere is left out. The cost is the
// weight times the area of the items left out; an item's weight rises by one after each kick that leaves it out (bin
// packing's weighted ejection). perm.c's insertion kernel carries the order (its best position of an item read at a few
// drawn positions, the acceptance, the fold with its descent); the walk's move reinserts one item, half the time one
// left out. When an order leaves nothing out, its K bins are a packing: it is kept and K drops by one, down to the area
// bound. A walk whose packing takes more bins than the run's best joins the run's count (pfa_bp2_join). pfa_bp2_*().
#include <stdlib.h>
#include <string.h>
#include "perm.c"

#define BP2_DRAW 6   // the positions drawn for an item's best position (the front among them)

typedef struct { int x, y, w, h; } Bp2Rect;

typedef struct {
    Perm P;                     // first: a Perm * is a Bp2 *
    int W, H, rot, K, kbest, lb;
    const int *iw, *ih;
    long *area, *wt, abin;
    long *used;
    int *seq2, *sol;               // a scratch order; the best packing's order (kbest bins)
    int *pl, *outq, nout;          // a decode's placement; the kick's items left out
    Bp2Rect **fr;                  // maximal free rectangles per bin
    int *fcp, *nf;                 // fcp[b] of room, nf[b] held
    long mv;                       // the most work a move has taken: a move fits the run's end if this does
    int *pl0, k0;                  // the first decode's placement of the first order (P.ord), in its k0 bins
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

// the decode of seq[0 .. k) into B->K bins; the cost of the items left out; with out, per item (bin or -1, x, y, turned)
static long bp2_decode(Bp2 *B, const int *seq, int k, int *out) {
    int K = B->K;
    long c = 0;
    for (int b = 0; b < K; b++) { B->used[b] = 0; *bp2_room(B, b, 1) = (Bp2Rect){0, 0, B->W, B->H}; B->nf[b] = 1; }
    for (int q = 0; q < k; q++) {
        int i = seq[q], w = B->iw[i], h = B->ih[i], placed = 0;
        for (int b = 0; b < K && !placed; b++) {
            if (B->used[b] + B->area[i] > B->abin) continue;
            int x, y, r = bp2_mr_fit(B, b, w, h, &x, &y);
            if (r < 0) continue;
            bp2_mr_put(B, b, x, y, r ? h : w, r ? w : h);
            B->used[b] += B->area[i]; placed = 1;
            if (out) { out[4 * i] = b; out[4 * i + 1] = x; out[4 * i + 2] = y; out[4 * i + 3] = r; }
        }
        if (!placed) { c += B->wt[i] * B->area[i]; if (out) out[4 * i] = -1; }
        B->P.work += 1;
    }
    return c;
}

static long bp2_cost(Perm *P, const int *seq, int k) { return bp2_decode((Bp2 *)P, seq, k, NULL); }

static int bp2_pos(Perm *P, const int *seq, int k, int x, long base, long *val) {
    Bp2 *B = (Bp2 *)P;
    (void)base;
    int bp = 0;
    long bc = -1;
    for (int t = 0; t < BP2_DRAW && t <= k; t++) {
        int p = t == 0 ? 0 : rng_below(&P->rng, k + 1);
        memcpy(B->seq2, seq, sizeof(int) * p); B->seq2[p] = x; memcpy(B->seq2 + p + 1, seq + p, sizeof(int) * (k - p));
        long c = bp2_decode(B, B->seq2, k + 1, NULL);
        if (bc < 0 || c < bc) { bc = c; bp = p; }
    }
    *val = bc;
    return bp;
}

static long bp2_out(Perm *P, const int *seq, int k, int at, long base) {
    Bp2 *B = (Bp2 *)P;
    (void)base;
    memcpy(B->seq2, seq, sizeof(int) * at); memcpy(B->seq2 + at, seq + at + 1, sizeof(int) * (k - 1 - at));
    return bp2_decode(B, B->seq2, k - 1, NULL);
}

// the kick's next item: with probability 1/2 one the order leaves out (read when the kick starts), else any
static int bp2_pick(Perm *P, const int *seq, int k) {
    Bp2 *B = (Bp2 *)P;
    if (k == P->n) {
        bp2_decode(B, seq, k, B->pl);
        B->nout = 0;
        for (int q = 0; q < k; q++) if (B->pl[4 * seq[q]] < 0) B->outq[B->nout++] = seq[q];
    }
    while (B->nout && (rng_next(&P->rng) & 1)) {
        int r = rng_below(&P->rng, B->nout), x = B->outq[r];
        B->outq[r] = B->outq[--B->nout];
        for (int q = 0; q < k; q++) if (seq[q] == x) return q;
    }
    return rng_below(&P->rng, k);
}

static void bp2_restart(Bp2 *B) {   // the weights back to 1, the costs re-read at the new K
    Perm *P = &B->P;
    for (int i = 0; i < P->n; i++) B->wt[i] = 1;
    P->cc = bp2_decode(B, P->cur, P->n, NULL);
    P->bc = bp2_decode(B, P->best, P->n, NULL);
}

// a walk: the items by decreasing height (then width), a packing in as many bins as the decode opens, then K one less.
// lb: the area bound; d: the kick's items; Tp: the acceptance's temperature in units of the mean item area.
void *pfa_bp2_new(int n, const int *w, const int *h, int W, int H, int rot, int lb, uint64_t seed, int d, double Tp, int shuffle) {
    Bp2 *B = calloc(1, sizeof(Bp2));
    Perm *P = &B->P;
    perm_init(P, n, d, seed);
    P->pos = bp2_pos; P->out = bp2_out; P->cost = bp2_cost; P->pick = bp2_pick;
    B->W = W; B->H = H; B->rot = rot; B->iw = w; B->ih = h; B->lb = lb; B->abin = (long)W * H;
    B->used = malloc(sizeof(long) * n);
    B->area = malloc(sizeof(long) * n); B->wt = malloc(sizeof(long) * n); B->seq2 = malloc(sizeof(int) * n); B->sol = malloc(sizeof(int) * n);
    B->pl = malloc(sizeof(int) * 4 * n); B->outq = malloc(sizeof(int) * n);
    B->nf = malloc(sizeof(int) * n); B->fr = calloc(n, sizeof(Bp2Rect *)); B->fcp = calloc(n, sizeof(int));
    double mean = 0;
    for (int i = 0; i < n; i++) { B->area[i] = (long)w[i] * h[i]; B->wt[i] = 1; mean += B->area[i]; P->ord[i] = i; }
    P->T = Tp * mean / n;
    if (shuffle) rng_shuffle(&P->rng, P->ord, n);
    else for (int a = 1; a < n; a++) {   // insertion sort: decreasing height, then width, stable
        int x = P->ord[a], b = a;
        while (b > 0 && (h[P->ord[b - 1]] < h[x] || (h[P->ord[b - 1]] == h[x] && w[P->ord[b - 1]] < w[x]))) { P->ord[b] = P->ord[b - 1]; b--; }
        P->ord[b] = x;
    }
    B->K = n;
    B->pl0 = malloc(sizeof(int) * 4 * n);
    bp2_decode(B, P->ord, n, B->pl0);
    int k = 0;
    for (int i = 0; i < n; i++) if (B->pl0[4 * i] + 1 > k) k = B->pl0[4 * i] + 1;
    B->k0 = k;
    B->kbest = k; memcpy(B->sol, P->ord, sizeof(int) * n);
    memcpy(P->cur, P->ord, sizeof(int) * n); memcpy(P->best, P->ord, sizeof(int) * n);
    if (k > lb) { B->K = k - 1; bp2_restart(B); }
    else { B->K = k; P->cc = P->bc = 0; }   // at the bound: the order leaves nothing out in its k bins (weights 1), no walk
    return B;
}

void pfa_bp2_free(void *h) {
    Bp2 *B = h;
    for (int b = 0; b < B->P.n; b++) free(B->fr[b]);
    perm_release(&B->P);
    free(B->used); free(B->area); free(B->wt); free(B->seq2); free(B->sol); free(B->pl); free(B->pl0); free(B->outq); free(B->nf);
    free(B->fr); free(B->fcp);
    free(B);
}

long pfa_bp2_work(void *h) { return ((Bp2 *)h)->P.work; }

void pfa_bp2_books(void *h, int64_t *out) {
    Bp2 *B = h;
    out[0] = B->P.kicks; out[1] = B->P.folds; out[2] = B->P.fold_falls; out[3] = B->P.work;
}

// the bins of the best packing, its order in out
long pfa_bp2_best(void *h, int *out) {
    Bp2 *B = h;
    memcpy(out, B->sol, sizeof(int) * B->P.n);
    return B->kbest;
}

// a packing kept: K one less (down to the area bound), the weights back to 1
static void bp2_kept(Bp2 *B) {
    Perm *P = &B->P;
    B->kbest = B->K; memcpy(B->sol, P->best, sizeof(int) * P->n);
    memcpy(P->cur, P->best, sizeof(int) * P->n);
    if (B->K > B->lb) B->K--;
    bp2_restart(B);
}

// moves until `left` more counted work, the area bound reached, or a move (its work the most one has taken) would pass
// the run's end (common.c's cap): an item (half the time one the order leaves out) taken
// out and put back at the best of BP2_DRAW drawn positions, perm.c's acceptance at its temperature; every BP2_EVERY moves
// the weights of the items the current order leaves out rise by one
#define BP2_EVERY 8
long pfa_bp2_slice(void *h, long left) {
    Bp2 *B = h;
    Perm *P = &B->P;
    int n = P->n;
    long until = P->work + (left > 0 ? left : 1);
    perm_open(P);
    if (perm_fits(P, 1)) P->work++;
    while (P->work < until && B->kbest > B->lb && perm_fits(P, B->mv)) {
        long w1 = P->work;
        memcpy(P->tmp, P->cur, sizeof(int) * n);
        int at = bp2_pick(P, P->tmp, n), x = P->tmp[at];
        long base = bp2_out(P, P->tmp, n, at, 0), c;
        memmove(P->tmp + at, P->tmp + at + 1, sizeof(int) * (n - 1 - at));
        int pos = bp2_pos(P, P->tmp, n - 1, x, base, &c);
        perm_put(P->tmp, n - 1, pos, x);
        P->kicks++;
        perm_accept(P, c);
        if (P->bc == 0) bp2_kept(B);
        else if (P->kicks % BP2_EVERY == 0) {
            bp2_decode(B, P->cur, n, B->pl);
            for (int i = 0; i < n; i++) if (B->pl[4 * i] < 0) B->wt[i]++;
            P->cc = bp2_decode(B, P->cur, n, NULL);
            P->bc = bp2_decode(B, P->best, n, NULL);
            if (P->cc < P->bc) { P->bc = P->cc; memcpy(P->best, P->cur, sizeof(int) * n); }
        }
        if (P->work - w1 > B->mv) B->mv = P->work - w1;
    }
    perm_shut(P);
    return B->kbest;
}

// a walk whose own packing takes more bins than the run's best (other, in kother bins) joins the run's count: its best
// packing becomes other, K one below kother, the weights back to 1; its order stays its own; not past the run's end.
// Returns whether it joined
int pfa_bp2_join(void *h, const int *other, int kother) {
    Bp2 *B = h;
    if (kother >= B->kbest || kother <= B->lb) return 0;
    perm_open(&B->P);
    int fits = perm_fits(&B->P, B->mv);   // its two decodes take less than a move
    if (fits) {
        B->kbest = kother; memcpy(B->sol, other, sizeof(int) * B->P.n);
        B->K = kother - 1;
        bp2_restart(B);
    }
    perm_shut(&B->P);
    return fits;
}

// the placement of order in K bins: per item (bin or -1, x, y, turned) in out; returns the items left out. The first
// order in its first decode's bins is that decode's placement (first fit opens no bin past them), kept from it
int pfa_bp2_place(void *h, const int *order, int K, int *out) {
    Bp2 *B = h;
    int k0 = B->K, left = 0;
    if (K == B->k0 && !memcmp(order, B->P.ord, sizeof(int) * B->P.n)) memcpy(out, B->pl0, sizeof(int) * 4 * B->P.n);
    else { B->K = K; bp2_decode(B, order, B->P.n, out); B->K = k0; }
    for (int i = 0; i < B->P.n; i++) left += out[4 * i] < 0;
    return left;
}
