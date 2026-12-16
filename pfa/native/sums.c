// Selection for the sparse kernels (included by pfa.c). Each of n candidates k (a spin, or a value of a
// variable) has a value x[k] = -dE_k minus its tabu penalty, and the next one is drawn with probability
// exp(beta x[k]) / sum_j exp(beta x[j]). That is the distribution of argmax_k(beta x[k] + g_k) with fresh Gumbel
// noise g at every step, which the array kernels sample with stored noise. A sparse step changes few x[k], and
// nothing here passes over all candidates per step.
//   - Weights w[k] = exp(beta0 (x[k] - x0)) are the leaves of a tree of sums with fan-out 8: every entry of a level
//     is the sum of 8 entries of the level below. A new x[k] recomputes its weight and the sums above it from their
//     8 children, so rounding errors do not build up. A draw takes a uniform number times the total and walks down.
//   - beta0 is the beta at which all weights were last computed and x0 the largest x then. beta has risen since, and
//     the draw is corrected by rejection: candidate k is accepted with probability exp((beta - beta0) (x[k] - xmax)),
//     with xmax >= every x. Its weight times that is proportional to exp(beta x[k]), so the accepted candidate has
//     the distribution above at the beta of this step.
//   - All weights are recomputed at the current beta once the rejected draws since the last time have cost as much
//     as that takes: with rejections becoming more frequent at a steady rate, this is when recomputing costs the
//     least per step. They are also recomputed when the total falls under SUMS_LO: the weights that count then lie
//     far below x0, where theirs may have left the range of a double.
//   - A total past SUMS_HI (a weight risen far above x0) is not recomputed in full: from then until the next
//     computation every entry has a reference of its own, r (x0 to begin with), its sum taken over exp(beta0 r) and
//     entering its parent's as that sum times f = exp(beta0 (r - r of the parent)) (1 while the two share one; v keeps
//     the sum where f is not 1). An entry whose sum passes SUMS_HI takes xmax as its reference, its 8 children
//     recomputed in it, and so up the changed path: an update of a few entries per level, where the weights that
//     count hold, at any beta.
#include <math.h>

#define SUMS_LEVELS 12   // 8^11 candidates per entry of the top level
#define SUMS_HI 0x1p960  // the most a sum holds before a new reference
#define SUMS_LO 0x1p-900 // the least the total holds before all weights are recomputed

// With references (local): per level l in 1 .. top each entry's own sum v (where f is not 1), reference r and factor
// f, r[top + 1][0] the root's.
typedef struct { double *v[SUMS_LEVELS], *r[SUMS_LEVELS + 1], *f[SUMS_LEVELS]; } SumsRefs;

typedef struct {
    long n; int top;          // candidates; number of levels above the weights
    double *x;                // the values
    double *w[SUMS_LEVELS];   // w[0]: the weights, padded with 0 to whole groups of 8; w[l]: the sums of level l (times f)
    SumsRefs *ref;            // the references (NULL for a tree whose levels its owner sums itself, sparse_swap.c)
    double beta0, x0, xmax;   // see above
    int local;                // the entries have references of their own (since the total passed SUMS_HI)
    long rejected;            // draws rejected since all weights were computed
    long builds;              // the times all weights were computed (each n weights), and the draws rejected in all:
    long rejections;          // the work of a draw that a flip's count does not hold (the kernels' clock charges it)
    long rescales;            // the entries given a new reference (8 weights or factors each)
    double room, cb, cr;      // the work left to the call in flips (< 0: no end), a computation's and a rejection's
    int out;                  // a draw not made: its most work (a computation, a rejection or the flip) passed room
} Sums;

static inline double sums_8(const double *w) {
    return ((w[0] + w[1]) + (w[2] + w[3])) + ((w[4] + w[5]) + (w[6] + w[7]));
}

// A weight, exp(a). Below -746 the double exp(a) is +0 (the smallest subnormal is exp(-744.44)), so the weight is
// written as 0 without the call: the same bits, a store instead of an exp.
static inline double sums_weight(double a) { return a < -746.0 ? 0.0 : exp(a); }

// The own sum of entry c of level l (1 .. top), with references.
static inline double sums_own(const Sums *t, int l, long c) { return t->ref->f[l][c] == 1.0 ? t->w[l][c] : t->ref->v[l][c]; }

// Entry c of level l (1 .. top + 1) takes xmax as its reference, its 8 children recomputed in it: one rescale, taken
// off the room as 8 / n of a computation. Returns its sum.
static double sums_frame(Sums *t, int l, long c) {
    double *w = t->w[l - 1] + 8 * c; const double ref = t->xmax;
    t->rescales++;
    if (t->room >= 0) { t->room -= 8.0 * t->cb / (double)t->n; if (t->room < 0) t->room = 0; }
    if (l == 1) {
        const long k0 = 8 * c, k1 = k0 + 8 < t->n ? k0 + 8 : t->n;
        for (long k = k0; k < k1; k++) w[k - k0] = sums_weight(t->beta0 * (t->x[k] - ref));
    } else {
        const double *r = t->ref->r[l - 1] + 8 * c; double *f = t->ref->f[l - 1] + 8 * c, *v = t->ref->v[l - 1] + 8 * c;
        for (int i = 0; i < 8; i++) {
            const double own = sums_own(t, l - 1, 8 * c + i);
            f[i] = r[i] == ref ? 1.0 : sums_weight(t->beta0 * (r[i] - ref));
            v[i] = own;
            w[i] = own > 0.0 ? own * f[i] : 0.0;
        }
    }
    t->ref->r[l][c] = ref;
    return sums_8(w);
}

// With references: entry c of level l (1 .. top + 1) from its 8 children, xmax its reference where its sum passed
// SUMS_HI; inline where neither that nor its own factor applies.
static void sums_up_(Sums *t, int l, long c, double v) {
    if (l > t->top) {   // the root: its sum is the total, summed by the draw
        if (!(v <= SUMS_HI)) sums_frame(t, l, c);
        return;
    }
    if (!(v <= SUMS_HI)) {
        v = sums_frame(t, l, c);
        t->ref->f[l][c] = t->ref->r[l][c] == t->ref->r[l + 1][c >> 3] ? 1.0 : sums_weight(t->beta0 * (t->ref->r[l][c] - t->ref->r[l + 1][c >> 3]));
    }
    const double f = t->ref->f[l][c];
    if (f == 1.0) t->w[l][c] = v;
    else { t->ref->v[l][c] = v; t->w[l][c] = v > 0.0 ? v * f : 0.0; }
}
static inline void sums_up(Sums *t, int l, long c) {
    const double v = sums_8(t->w[l - 1] + 8 * c);
    if (__builtin_expect(l <= t->top && v <= SUMS_HI && t->ref->f[l][c] == 1.0, 1)) t->w[l][c] = v;
    else sums_up_(t, l, c, v);
}

// The total passed SUMS_HI: (every entry at the reference x0 with f 1, the first time) the entries whose sums passed
// it, down from the root, recomputed with references.
static void sums_fix(Sums *t, int l, long c) {
    if (l > 1)
        for (int i = 0; i < 8; i++) if (!(t->w[l - 1][8 * c + i] <= SUMS_HI)) sums_fix(t, l - 1, 8 * c + i);
    sums_up(t, l, c);
}
static void sums_local(Sums *t) {
    if (!t->local) {
        long cnt = (t->n + 7) & ~7L;
        for (int l = 1; l <= t->top; l++) {
            cnt = ((cnt >> 3) + 7) & ~7L;
            for (long c = 0; c < cnt; c++) { t->ref->r[l][c] = t->x0; t->ref->f[l][c] = 1.0; }
        }
        t->ref->r[t->top + 1][0] = t->x0; t->local = 1;
    }
    sums_fix(t, t->top + 1, 0);
}

// After new x[lo .. hi): their weights and the sums above them.
static inline void sums_refresh(Sums *t, long lo, long hi) {
    const double *x = t->x; double *w = t->w[0];
    if (!t->local) {
        for (long k = lo; k < hi; k++) {
            if (x[k] > t->xmax) t->xmax = x[k];
            w[k] = sums_weight(t->beta0 * (x[k] - t->x0));
        }
        for (int l = 1; l <= t->top; l++) {
            lo >>= 3; hi = ((hi - 1) >> 3) + 1;
            for (long c = lo; c < hi; c++) t->w[l][c] = sums_8(t->w[l - 1] + 8 * c);
        }
        return;
    }
    const double *r = t->ref->r[1];
    for (long k = lo; k < hi; k++) {
        if (x[k] > t->xmax) t->xmax = x[k];
        w[k] = sums_weight(t->beta0 * (x[k] - r[k >> 3]));
    }
    for (int l = 1; l <= t->top + 1; l++) {
        lo >>= 3; hi = ((hi - 1) >> 3) + 1;
        for (long c = lo; c < hi; c++) sums_up(t, l, c);
    }
}

// The same for the candidates idx[0 .. cnt); in ascending order, each sum above them is computed once.
static inline void sums_refresh_at(Sums *t, const int *idx, int cnt) {
    const double *r = t->local ? t->ref->r[1] : NULL;
    for (int e = 0; e < cnt; e++) {
        const int k = idx[e];
        if (t->x[k] > t->xmax) t->xmax = t->x[k];
        t->w[0][k] = sums_weight(t->beta0 * (t->x[k] - (r ? r[k >> 3] : t->x0)));
    }
    for (int l = 1; l <= t->top + (t->local ? 1 : 0); l++) {
        long last = -1;
        for (int e = 0; e < cnt; e++) {
            const long c = idx[e] >> (3 * l);
            if (c == last) continue;
            last = c;
            if (t->local) sums_up(t, l, c);
            else t->w[l][c] = sums_8(t->w[l - 1] + 8 * c);
        }
    }
}

// All weights, at beta, at the reference x0.
PINNED static void sums_build(Sums *t, double beta) {
    double m = t->x[0];
    for (long k = 1; k < t->n; k++) if (t->x[k] > m) m = t->x[k];
    t->beta0 = beta; t->x0 = t->xmax = m; t->rejected = 0; t->builds++; t->local = 0;
    for (long k = 0; k < t->n; k++) t->w[0][k] = sums_weight(beta * (t->x[k] - m));
    long cnt = t->n;
    for (int l = 1; l <= t->top; l++) {
        cnt = ((cnt - 1) >> 3) + 1;
        for (long c = 0; c < cnt; c++) t->w[l][c] = sums_8(t->w[l - 1] + 8 * c);
    }
}

static inline double sums_uniform(uint64_t *rng) {   // in [0, 1), from a xorshift64* generator
    uint64_t x = *rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *rng = x;
    return (double)((x * 2685821657736338717ULL) >> 11) * 0x1p-53;
}

// A candidate drawn with probability proportional to exp(beta x[k]); beta >= the beta of every earlier draw. With a
// room (>= 0), each computation of the weights, each rejection and the accepted draw's flip is first checked to fit in
// it and taken off it; -1 (out set) when one does not fit: nothing more is made.
PINNED static inline int sums_draw(Sums *t, double beta, uint64_t *rng) {
    for (;;) {
        double total = sums_8(t->w[t->top]);
        if (!(total <= SUMS_HI)) { sums_local(t); total = sums_8(t->w[t->top]); }
        if (t->rejected * (t->top + 2) >= t->n || !(total >= SUMS_LO)) {
            if (t->room >= 0) {
                if (t->cb > t->room) { t->out = 1; return -1; }
                t->room -= t->cb;
            }
            sums_build(t, beta);
            total = sums_8(t->w[t->top]);
        }
        if (t->room >= 0 && 1.0 + t->cr > t->room) { t->out = 1; return -1; }   // a flip if taken, else a rejection
        double r = sums_uniform(rng) * total;
        long c = 0;
        for (int l = t->top; l >= 0; l--) {   // the entry of this group that r falls in (then r in its own sum)
            const double *w = t->w[l] + 8 * c;
            int k = 0, last = 0;
            for (; k < 8; k++) {
                if (w[k] > 0.0) last = k;
                if (r < w[k]) break;
                r -= w[k];
            }
            if (k == 8) { k = last; r = 0.0; }   // rounding took r past the end
            c = 8 * c + k;
            if (t->local && l > 0 && t->ref->f[l][c] != 1.0) r /= t->ref->f[l][c];
        }
        if (beta == t->beta0 || sums_uniform(rng) < exp((beta - t->beta0) * (t->x[c] - t->xmax))) {
            if (t->room >= 0) t->room -= 1.0;
            return (int)c;
        }
        t->rejected++; t->rejections++;
        if (t->room >= 0) t->room -= t->cr;
    }
}

// The work of the weights computed so far, in computations of all n: the full ones and the rescales' 8 each.
static inline double sums_computed(const Sums *t) { return (double)t->builds + 8.0 * (double)t->rescales / (double)t->n; }

// n candidates; the caller fills x before the first draw. Memory from the workspace ws (swap.c's ws_take; NULL: the
// heap's, for sums_free). frames: the references of sums_up (the sparse kernels' draws), else the levels alone (a
// tree its owner sums itself).
static void sums_alloc(Sums *t, long n, Ws *ws, int frames) {
    long cnt = (n + 7) & ~7L;
    *t = (Sums){0};
    t->n = n; t->rejected = n;   // the first draw computes the weights
    t->room = -1;
    t->x = ws_take(ws, sizeof(double) * n, 0);
    t->w[0] = ws_take(ws, sizeof(double) * cnt, 1);
    if (frames) t->ref = ws_take(ws, sizeof(SumsRefs), 1);
    while (cnt > 8) {
        cnt = ((cnt >> 3) + 7) & ~7L;
        t->w[++t->top] = ws_take(ws, sizeof(double) * cnt, 1);
        if (frames) {
            t->ref->v[t->top] = ws_take(ws, sizeof(double) * cnt, 1); t->ref->r[t->top] = ws_take(ws, sizeof(double) * cnt, 1);
            t->ref->f[t->top] = ws_take(ws, sizeof(double) * cnt, 1);
        }
    }
    if (frames) t->ref->r[t->top + 1] = ws_take(ws, sizeof(double), 1);
}
static void sums_new(Sums *t, long n, Ws *ws) { sums_alloc(t, n, ws, 1); }

static void sums_free(Sums *t) {
    free(t->x);
    for (int l = 0; l <= t->top; l++) free(t->w[l]);
    if (t->ref) {
        for (int l = 1; l <= t->top; l++) { free(t->ref->v[l]); free(t->ref->f[l]); }
        for (int l = 1; l <= t->top + 1; l++) free(t->ref->r[l]);
        free(t->ref);
    }
}
