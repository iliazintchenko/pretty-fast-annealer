// Single-machine total weighted tardiness, with optional sequence-dependent setups (1||sum wT, 1|sij|sum wT). The state
// is the order of the n jobs; perm.c's insertion kernel runs on it. Without setups an item's every position is priced in
// O(k) from suffix sums of the later jobs' tardiness shifted by its processing time; with setups each position's shift
// differs: the later jobs are summed only when a bound (their tardy jobs' weight times the shift) leaves room below the
// best so far, and until the partial cost reaches it. Block moves (the ends of positions i .. j exchanged, or a segment of
// 1 .. seg jobs carried from one end to the other; seg 1 is Grosso, Della Croce and Tadei's insertions) feed perm_dyna,
// the dynasearch of Congram, Potts and van de Velde; without setups a block move leaves every other job's completion
// unchanged, so the changes of disjoint blocks add. pfa_wt_*().
#include <stdlib.h>
#include <string.h>
#include "perm.c"

typedef struct {
    Perm P;                  // first: a Perm * is a Wt *
    const int *p, *w, *d;    // per job: processing time, weight, due date
    const int *s, *s0;       // with setups: s[a n + b] when b follows a, s0[b] when b is first; else NULL
    long *C, *pc, *G;        // per position: completion, cost of the prefix before it, shifted suffix cost from it
    long *Ws;                // per position: the weight of the tardy jobs from it on (bounds a shifted suffix's change)
    int seg;                 // block moves carry segments of 1 .. seg jobs from one end to the other
    int span;                // blocks of at most span positions (0: any)
} Wt;

static inline long wt_set(const Wt *W, int a, int b) {   // the setup before b after a (a < 0: b first)
    return !W->s ? 0 : a < 0 ? W->s0[b] : W->s[(long)a * W->P.n + b];
}

static inline long wt_tard(const Wt *W, int x, long C) {
    long t = C - W->d[x];
    return t > 0 ? W->w[x] * t : 0;
}

// completions of seq[0 .. k) into W->C, the prefix costs into W->pc (pc[t] before position t); returns the cost
static long wt_scan(Wt *W, const int *seq, int k) {
    long C = 0, c = 0;
    int prev = -1;
    for (int t = 0; t < k; t++) {
        int x = seq[t];
        W->pc[t] = c;
        C += wt_set(W, prev, x) + W->p[x];
        W->C[t] = C;
        c += wt_tard(W, x, C);
        prev = x;
    }
    W->pc[k] = c;
    W->P.work += k;
    return c;
}

// after wt_scan of seq[0 .. k): Ws[t], the weight of the tardy jobs in seq[t .. k)
static void wt_wsuf(Wt *W, const int *seq, int k) {
    W->Ws[k] = 0;
    for (int t = k - 1; t >= 0; t--) W->Ws[t] = W->Ws[t + 1] + (W->pc[t + 1] > W->pc[t] ? W->w[seq[t]] : 0);
    W->P.work += k;
}

// a lower bound on the change of the tardiness of seq[lo .. hi) shifted by sh: tardy jobs move by w sh, the others do
// not fall and cannot rise below 0
static inline long wt_lb(const Wt *W, int lo, int hi, long sh) {
    if (sh >= 0) return sh * (W->Ws[lo] - W->Ws[hi]);
    long a = -sh * (W->Ws[lo] - W->Ws[hi]), b = W->pc[hi] - W->pc[lo];
    return -(a < b ? a : b);
}

static long wt_cost(Perm *P, const int *seq, int k) { return wt_scan((Wt *)P, seq, k); }

static int wt_pos(Perm *P, const int *seq, int k, int x, long base, long *val) {
    Wt *W = (Wt *)P;
    (void)base;
    wt_scan(W, seq, k);
    long *C = W->C, *pc = W->pc, bv = 0;
    int bp = -1;
    if (!W->s) {
        long px = W->p[x], *G = W->G;
        G[k] = 0;
        for (int t = k - 1; t >= 0; t--) G[t] = G[t + 1] + wt_tard(W, seq[t], C[t] + px);
        for (int pos = 0; pos <= k; pos++) {
            long v = pc[pos] + wt_tard(W, x, (pos ? C[pos - 1] : 0) + px) + G[pos];
            if (bp < 0 || v < bv) { bv = v; bp = pos; }
        }
        P->work += 2L * k + 1;
    } else {
        wt_wsuf(W, seq, k);
        for (int pos = 0; pos <= k; pos++) {
            int a = pos ? seq[pos - 1] : -1;
            long cx = (pos ? C[pos - 1] : 0) + wt_set(W, a, x) + W->p[x];
            long v = pc[pos] + wt_tard(W, x, cx);
            if (pos < k) {
                long sh = cx + wt_set(W, x, seq[pos]) + W->p[seq[pos]] - C[pos];
                if (bp >= 0 && v + pc[k] - pc[pos] + wt_lb(W, pos, k, sh) >= bv) continue;
                for (int u = pos; u < k && (bp < 0 || v < bv); u++) v += wt_tard(W, seq[u], C[u] + sh);
                P->work += k - pos;
            }
            if (bp < 0 || v < bv) { bv = v; bp = pos; }
        }
        P->work += k + 1;
    }
    *val = bv;
    return bp;
}

static long wt_out(Perm *P, const int *seq, int k, int at, long base) {
    Wt *W = (Wt *)P;
    (void)base;
    long C = 0, c = 0;
    int prev = -1;
    for (int t = 0; t < k; t++) {
        if (t == at) continue;
        int x = seq[t];
        C += wt_set(W, prev, x) + W->p[x];
        c += wt_tard(W, x, C);
        prev = x;
    }
    P->work += k;
    return c;
}

// every block's best move (the ends exchanged, or a segment of 1 .. seg jobs carried from one end to the other). A move
// keeps the block's middle in order, shifted by one amount, so it is priced from the moved jobs re-timed (head before
// the middle, tail after it), then bounded by wt_lb on the middle and the later jobs; each is summed only while the
// bound leaves room below the block's best so far. Without setups the later jobs keep their completions.
static void wt_blocks(Perm *P, const int *seq, long *delta, unsigned char *kind) {
    Wt *W = (Wt *)P;
    int n = P->n;
    long *C = W->C, *pc = W->pc;
    wt_scan(W, seq, n);
    wt_wsuf(W, seq, n);
    for (int i = 0; i < n; i++) {
        long C0 = i ? C[i - 1] : 0;
        int a = i ? seq[i - 1] : -1;
        for (int j = i + 1; j < n; j++) {
            long best = 0;
            int bk = 0;
            delta[(long)i * n + j] = 0; kind[(long)i * n + j] = 0;
            if (!W->s && pc[j + 1] == pc[i]) continue;   // no tardy job in the block: no move confined to it gains
            if (W->span && j - i >= W->span) continue;
            int len = j - i + 1, kinds = j == i + 1 ? 1 : 1 + 2 * (len - 1 < W->seg ? len - 1 : W->seg);
            for (int k = 0; k < kinds; k++) {
                // head h0 .. h1 - 1, middle lo .. hi - 1, tail t0 .. t1 - 1 (positions in seq); for k = 0 head j, tail i
                int l = (k + 1) / 2, h0, h1, lo, hi, t0, t1;
                if (k == 0) { h0 = j; h1 = j + 1; lo = i + 1; hi = j; t0 = i; t1 = i + 1; }
                else if (k & 1) { h0 = h1 = 0; lo = i + l; hi = j + 1; t0 = i; t1 = i + l; }
                else { h0 = j + 1 - l; h1 = j + 1; lo = i; hi = j + 1 - l; t0 = t1 = 0; }
                long Ct = C0, v = 0, sh = 0;
                int prev = a;
                for (int u = h0; u < h1; u++) {
                    Ct += wt_set(W, prev, seq[u]) + W->p[seq[u]]; v += wt_tard(W, seq[u], Ct); prev = seq[u];
                }
                if (lo < hi) {
                    sh = Ct + wt_set(W, prev, seq[lo]) + W->p[seq[lo]] - C[lo];
                    Ct = C[hi - 1] + sh; prev = seq[hi - 1];
                }
                for (int u = t0; u < t1; u++) {
                    Ct += wt_set(W, prev, seq[u]) + W->p[seq[u]]; v += wt_tard(W, seq[u], Ct); prev = seq[u];
                }
                v -= (pc[h1] - pc[h0]) + (pc[t1] - pc[t0]);
                long sn = j + 1 < n ? Ct + wt_set(W, prev, seq[j + 1]) + W->p[seq[j + 1]] - C[j + 1] : 0;
                long ls = sn ? wt_lb(W, j + 1, n, sn) : 0;
                P->work += h1 - h0 + t1 - t0 + 1;
                if (sh) {
                    if (v + wt_lb(W, lo, hi, sh) + ls >= best) continue;
                    for (int u = lo; u < hi; u++) v += wt_tard(W, seq[u], C[u] + sh);
                    v -= pc[hi] - pc[lo];
                    P->work += hi - lo;
                }
                if (sn) {
                    if (v + ls >= best) continue;
                    for (int u = j + 1; u < n; u++) v += wt_tard(W, seq[u], C[u] + sn);
                    v -= pc[n] - pc[j + 1];
                    P->work += n - j;
                }
                if (v < best) { best = v; bk = k; }
            }
            delta[(long)i * n + j] = best; kind[(long)i * n + j] = (unsigned char)bk;
        }
    }
}

// a walk: the jobs by earliest due date (or in a random order when shuffle), each put at its best position, then the
// descent. dyna: the dynasearch as the descent's second neighbourhood (1: after an insertion pass gains nothing; 2: to
// its end before each insertion pass). swap_kick: the kick exchanges d drawn pairs.
void *pfa_wt_new(int n, const int *p, const int *w, const int *d, const int *s, const int *s0, int setups, uint64_t seed,
                 int d_kick, double Tp, int shuffle, int dyna, int swap_kick, int seg, int span) {
    Wt *W = calloc(1, sizeof(Wt));
    Perm *P = &W->P;
    perm_init(P, n, d_kick, seed);
    P->pos = wt_pos; P->out = wt_out; P->cost = wt_cost;
    P->blocks = wt_blocks; P->more = dyna ? perm_dyna : NULL; P->more_first = dyna == 2;
    P->additive = !setups; P->swap_kick = swap_kick;
    W->p = p; W->w = w; W->d = d; W->s = setups ? s : NULL; W->s0 = setups ? s0 : NULL;
    W->C = malloc(sizeof(long) * (n + 1)); W->pc = malloc(sizeof(long) * (n + 1)); W->G = malloc(sizeof(long) * (n + 1));
    W->Ws = malloc(sizeof(long) * (n + 1));
    W->seg = seg < 1 ? 1 : seg > 8 ? 8 : seg; W->span = span;
    double mw = 0, mp = 0;
    for (int j = 0; j < n; j++) { mw += w[j]; mp += p[j]; P->ord[j] = j; }
    P->T = Tp * (mw / n) * (mp / n) + 1e-9;
    if (shuffle) {
        rng_shuffle(&P->rng, P->ord, n);
    } else {
        for (int a = 1; a < n; a++) {   // insertion sort: earliest due date, stable
            int x = P->ord[a], b = a;
            while (b > 0 && d[P->ord[b - 1]] > d[x]) { P->ord[b] = P->ord[b - 1]; b--; }
            P->ord[b] = x;
        }
    }
    memcpy(P->rem, P->ord, sizeof(int) * n);
    perm_start(P, P->rem);
    return W;
}

void pfa_wt_free(void *h) {
    Wt *W = h;
    free(W->C); free(W->pc); free(W->G); free(W->Ws); perm_release(&W->P);
    free(W);
}

long pfa_wt_work(void *h) { return ((Wt *)h)->P.work; }

// books: kicks, folds, folds that lowered the current, compound moves, block moves in them, work
void pfa_wt_books(void *h, int64_t *out) {
    Perm *P = &((Wt *)h)->P;
    out[0] = P->kicks; out[1] = P->folds; out[2] = P->fold_falls; out[3] = P->dynas; out[4] = P->dyna_moves;
    out[5] = P->work;
}

long pfa_wt_best(void *h, int *out) {
    Perm *P = &((Wt *)h)->P;
    memcpy(out, P->best, sizeof(int) * P->n);
    return P->bc;
}

long pfa_wt_slice(void *h, long left) { return perm_slice(&((Wt *)h)->P, left); }

int pfa_wt_fold(void *h, const int *other) { return perm_fold(&((Wt *)h)->P, other); }

int pfa_wt_take(void *h, const int *x, long s) { return perm_take(&((Wt *)h)->P, x, s); }

// the total weighted tardiness of an order (setups: 0 none)
long pfa_wt_cost(int n, const int *p, const int *w, const int *d, const int *s, const int *s0, int setups, const int *seq) {
    Wt W = {0};
    W.P.n = n; W.p = p; W.w = w; W.d = d; W.s = setups ? s : NULL; W.s0 = setups ? s0 : NULL;
    W.C = malloc(sizeof(long) * (n + 1)); W.pc = malloc(sizeof(long) * (n + 1));
    long c = wt_scan(&W, seq, n);
    free(W.C); free(W.pc);
    return c;
}
