// Two-dimensional bin packing (rectangles in W x H bins, the items oriented or turned by 90 degrees): bin packing's
// partial form on an order. The state is an order of the items; a decode places them one by one, each at the lowest
// (then leftmost) position of the first of K bins that holds it (bottom-left on a skyline, or with rule 1 on the bin's
// maximal free rectangles; both orientations with rotation), and an item that fits nowhere is left out. The cost is the
// weight times the area of the items left out; an item's weight rises by one after each kick that leaves it out (bin
// packing's weighted ejection). perm.c's insertion kernel carries the order (its best position of an item read at a few
// drawn positions, the acceptance, the fold with its descent); the walk's move reinserts one item, half the time one
// left out. When an order leaves nothing out, its K bins are a packing: it is kept and K drops by one, down to the area
// bound. A walk whose packing takes more bins than the run's best joins the run's count (pfa_bp2_join). pfa_bp2_*().
#include <stdlib.h>
#include <string.h>
#include "perm.c"

#define BP2_DRAW 6   // the positions drawn for an item's best position (the front among them)

typedef struct {
    Perm P;                     // first: a Perm * is a Bp2 *
    int W, H, rot, K, kbest, lb;
    const int *iw, *ih;
    long *area, *wt, abin;
    int *sx, *sy, *sw, *ns, *ts;   // per bin its skyline: segments (x, y, width) in order of x, K x (n + 2) each; scratch
    long *used;
    int *seq2, *sol;               // a scratch order; the best packing's order (kbest bins)
    int *pl, *outq, nout;          // a decode's placement; the kick's items left out
    int rule, fcap, *fr, *nf;      // rule 1: maximal free rectangles per bin (x, y, w, h), at most fcap a bin
    long mv;                       // the most work a move has taken: a move fits the run's end if this does
} Bp2;

// the lowest, then leftmost, position of a w x h item on bin b's skyline; 0 if none
static int bp2_fit(Bp2 *B, int b, int w, int h, int *ox, int *oy) {
    int n2 = B->P.n + 2, *sx = B->sx + b * n2, *sy = B->sy + b * n2, ns = B->ns[b];
    int by = B->H + 1, bx = 0;
    for (int i = 0; i < ns && sx[i] + w <= B->W; i++) {
        int y = 0, j = i, end = sx[i] + w;
        while (j < ns && sx[j] < end) { if (sy[j] > y) y = sy[j]; j++; }
        B->P.work += j - i + 1;
        if (y + h <= B->H && y < by) { by = y; bx = sx[i]; }
    }
    if (by > B->H) return 0;
    *ox = bx; *oy = by;
    return 1;
}

// the item w x h at (x, y) on bin b's skyline (x a segment's start): the segments under [x, x + w) replaced by one at
// y + h, equal neighbours merged
static void bp2_put(Bp2 *B, int b, int x, int y, int w, int h) {
    int n2 = B->P.n + 2, *sx = B->sx + b * n2, *sy = B->sy + b * n2, *sw = B->sw + b * n2, ns = B->ns[b];
    int *t = B->ts, m = 0, end = x + w;
    for (int i = 0; i < ns; i++) if (sx[i] + sw[i] <= x) { t[3 * m] = sx[i]; t[3 * m + 1] = sy[i]; t[3 * m + 2] = sw[i]; m++; }
    t[3 * m] = x; t[3 * m + 1] = y + h; t[3 * m + 2] = w; m++;
    for (int i = 0; i < ns; i++) { int e = sx[i] + sw[i]; if (e > end) { int a = sx[i] > end ? sx[i] : end; t[3 * m] = a; t[3 * m + 1] = sy[i]; t[3 * m + 2] = e - a; m++; } }
    int k = 0;
    for (int i = 0; i < m; i++) {
        if (k && sy[k - 1] == t[3 * i + 1]) { sw[k - 1] += t[3 * i + 2]; continue; }
        sx[k] = t[3 * i]; sy[k] = t[3 * i + 1]; sw[k] = t[3 * i + 2]; k++;
    }
    B->ns[b] = k;
    B->P.work += 2 * ns + m;
}

// maximal rectangles (rule 1): the lowest, then leftmost, free rectangle's corner that holds w x h in bin b
static int bp2_mr_fit(Bp2 *B, int b, int w, int h, int *ox, int *oy) {
    int *f = B->fr + (long)b * B->fcap * 4, nf = B->nf[b], by = B->H + 1, bx = 0;
    for (int i = 0; i < nf; i++, f += 4) if (f[2] >= w && f[3] >= h && (f[1] < by || (f[1] == by && f[0] < bx))) { by = f[1]; bx = f[0]; }
    B->P.work += nf + 1;
    if (by > B->H) return 0;
    *ox = bx; *oy = by;
    return 1;
}
// w x h placed at (x, y) in bin b: every free rectangle it meets split into the parts beside it, those inside another dropped
static void bp2_mr_put(Bp2 *B, int b, int x, int y, int w, int h) {
    int *f = B->fr + (long)b * B->fcap * 4, nf = B->nf[b], m = nf;
    for (int i = 0; i < nf; i++) {
        int *r = f + 4 * i;
        if (r[0] >= x + w || r[0] + r[2] <= x || r[1] >= y + h || r[1] + r[3] <= y) continue;
        int p[4][4] = {{r[0], r[1], x - r[0], r[3]}, {x + w, r[1], r[0] + r[2] - x - w, r[3]}, {r[0], r[1], r[2], y - r[1]}, {r[0], y + h, r[2], r[1] + r[3] - y - h}};
        for (int q = 0; q < 4; q++) if (p[q][2] > 0 && p[q][3] > 0 && m < B->fcap) { memcpy(f + 4 * m, p[q], sizeof p[q]); m++; }
        r[2] = 0;   // dropped below
    }
    int k = 0;
    for (int i = 0; i < m; i++) {
        int *r = f + 4 * i, in = r[2] == 0;
        for (int j = 0; j < m && !in; j++) {
            int *o = f + 4 * j;
            if (j == i || o[2] == 0) continue;
            if (o[0] <= r[0] && o[1] <= r[1] && o[0] + o[2] >= r[0] + r[2] && o[1] + o[3] >= r[1] + r[3] && (j < i || o[0] != r[0] || o[1] != r[1] || o[2] != r[2] || o[3] != r[3])) in = 1;
        }
        if (in) r[2] = -1;
    }
    for (int i = 0; i < m; i++) if (f[4 * i + 2] > 0) { if (k != i) memcpy(f + 4 * k, f + 4 * i, 4 * sizeof(int)); k++; }
    B->nf[b] = k;
    B->P.work += (long)m * m / 4 + m;
}

// the decode of seq[0 .. k) into B->K bins; the cost of the items left out; with out, per item (bin or -1, x, y, turned)
static long bp2_decode(Bp2 *B, const int *seq, int k, int *out) {
    int n2 = B->P.n + 2, K = B->K;
    long c = 0;
    for (int b = 0; b < K; b++) { B->ns[b] = 1; B->sx[b * n2] = 0; B->sy[b * n2] = 0; B->sw[b * n2] = B->W; B->used[b] = 0;
        if (B->rule) { int *f = B->fr + (long)b * B->fcap * 4; f[0] = f[1] = 0; f[2] = B->W; f[3] = B->H; B->nf[b] = 1; } }
    for (int q = 0; q < k; q++) {
        int i = seq[q], w = B->iw[i], h = B->ih[i], placed = 0;
        for (int b = 0; b < K && !placed; b++) {
            if (B->used[b] + B->area[i] > B->abin) continue;
            int (*fit)(Bp2 *, int, int, int, int *, int *) = B->rule ? bp2_mr_fit : bp2_fit;
            int x, y, x2, y2, r = 0, f = fit(B, b, w, h, &x, &y);
            if (B->rot && w != h && fit(B, b, h, w, &x2, &y2) && (!f || y2 < y || (y2 == y && x2 < x))) { f = 1; r = 1; x = x2; y = y2; }
            if (!f) continue;
            if (B->rule) bp2_mr_put(B, b, x, y, r ? h : w, r ? w : h); else bp2_put(B, b, x, y, r ? h : w, r ? w : h);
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
void *pfa_bp2_new(int n, const int *w, const int *h, int W, int H, int rot, int lb, uint64_t seed, int d, double Tp, int shuffle, int rule) {
    Bp2 *B = calloc(1, sizeof(Bp2));
    Perm *P = &B->P;
    perm_init(P, n, d, seed);
    P->pos = bp2_pos; P->out = bp2_out; P->cost = bp2_cost; P->pick = bp2_pick;
    B->W = W; B->H = H; B->rot = rot; B->iw = w; B->ih = h; B->lb = lb; B->abin = (long)W * H;
    int n2 = n + 2;
    B->sx = malloc(sizeof(int) * n * n2); B->sy = malloc(sizeof(int) * n * n2); B->sw = malloc(sizeof(int) * n * n2);
    B->ns = malloc(sizeof(int) * n); B->ts = malloc(sizeof(int) * 3 * (2 * n2 + 4)); B->used = malloc(sizeof(long) * n);
    B->area = malloc(sizeof(long) * n); B->wt = malloc(sizeof(long) * n); B->seq2 = malloc(sizeof(int) * n); B->sol = malloc(sizeof(int) * n);
    B->pl = malloc(sizeof(int) * 4 * n); B->outq = malloc(sizeof(int) * n);
    B->rule = rule; B->fcap = 4 * n + 16; B->nf = malloc(sizeof(int) * n); B->fr = rule ? malloc(sizeof(int) * 4 * (long)n * B->fcap) : NULL;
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
    int *out = malloc(sizeof(int) * 4 * n);
    bp2_decode(B, P->ord, n, out);
    int k = 0;
    for (int i = 0; i < n; i++) if (out[4 * i] + 1 > k) k = out[4 * i] + 1;
    free(out);
    B->kbest = k; memcpy(B->sol, P->ord, sizeof(int) * n);
    memcpy(P->cur, P->ord, sizeof(int) * n); memcpy(P->best, P->ord, sizeof(int) * n);
    B->K = k > lb ? k - 1 : k;
    bp2_restart(B);
    return B;
}

void pfa_bp2_free(void *h) {
    Bp2 *B = h;
    perm_release(&B->P);
    free(B->sx); free(B->sy); free(B->sw); free(B->ns); free(B->ts); free(B->used); free(B->area); free(B->wt); free(B->seq2); free(B->sol); free(B->pl); free(B->outq); free(B->nf); free(B->fr);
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

// the placement of order in K bins: per item (bin or -1, x, y, turned) in out; returns the items left out
int pfa_bp2_place(void *h, const int *order, int K, int *out) {
    Bp2 *B = h;
    int k0 = B->K, left = 0;
    B->K = K;
    bp2_decode(B, order, B->P.n, out);
    B->K = k0;
    for (int i = 0; i < B->P.n; i++) left += out[4 * i] < 0;
    return left;
}
