// One-dimensional bin packing: k bins fixed, the overflow (the sum over bins of the load above the capacity) minimised by
// a tabu search over item moves (shift one item, swap two, swap a pair for one), every move taking an item out of an
// overflowing bin; at zero overflow the packing is kept and the lightest bin dropped, its items put back by best fit
// (the overflow allowed), k one less. The fold of two packings keeps the fullest disjoint bins of both, the rest put
// back by best fit. pfa_bin_*().
#include <stdlib.h>
#include <string.h>
#include "common.c"

typedef struct {
    int n, k, C;              // items, bins now, capacity
    const int *w;             // sizes
    int *bin, *load;          // bin of each item; load of each bin (n entries)
    int *best, kb;            // the packing with the fewest bins found (kb bins, zero overflow)
    int goal;                 // a slice ends once kb reaches it
    int *keep, kk;            // scratch: a packing to return to (the fold)
    int *ov_items, *tmp, *used, *ord;
    long *tabu;
    long F, Fb;               // the overflow now; its lowest at k
    long it;                  // tabu iterations
    int tmin, trange;         // tenure: tmin + U[0, trange + overflowing items)
    int moves;                // 1 shift, 2 swap, 4 a pair of an overflowing bin for one item
    uint64_t rng;
    long work, drops, folds, fold_falls;
} Bin;

static inline long bin_ov(const Bin *B, long l) { return l > B->C ? l - B->C : 0; }

static void bin_loads(Bin *B) {
    memset(B->load, 0, sizeof(int) * B->n);
    for (int i = 0; i < B->n; i++) if (B->bin[i] >= 0) B->load[B->bin[i]] += B->w[i];
    B->F = 0;
    for (int b = 0; b < B->k; b++) B->F += bin_ov(B, B->load[b]);
    B->work += B->n;
}

// item i into the bin where it fits fullest, else the one it overflows least (the lightest)
static void bin_put(Bin *B, int i) {
    int fb = -1, lb = 0;
    for (int b = 0; b < B->k; b++) {
        if (B->load[b] + B->w[i] <= B->C && (fb < 0 || B->load[b] > B->load[fb])) fb = b;
        if (B->load[b] < B->load[lb]) lb = b;
    }
    int b = fb >= 0 ? fb : lb;
    B->F += bin_ov(B, B->load[b] + B->w[i]) - bin_ov(B, B->load[b]);
    B->bin[i] = b; B->load[b] += B->w[i];
    B->work += B->k;
}

// ord <- the items of `cnt` in ord sorted by decreasing size (insertion sort on a short list, shell for long ones)
static void bin_sort_desc(const Bin *B, int *a, int cnt) {
    for (int gap = cnt / 2; gap > 0; gap /= 2)
        for (int x = gap; x < cnt; x++) {
            int v = a[x], y = x;
            while (y >= gap && B->w[a[y - gap]] < B->w[v]) { a[y] = a[y - gap]; y -= gap; }
            a[y] = v;
        }
}

// zero overflow: keep the packing, drop the lightest bin (its items put back largest first by bin_put), k one less
static void bin_found(Bin *B) {
    if (B->k < B->kb) { B->kb = B->k; memcpy(B->best, B->bin, sizeof(int) * B->n); }
    if (B->k <= 1) return;
    int lb = 0;
    for (int b = 1; b < B->k; b++) if (B->load[b] < B->load[lb]) lb = b;
    int cnt = 0;
    for (int i = 0; i < B->n; i++) if (B->bin[i] == lb) B->tmp[cnt++] = i;
    int last = B->k - 1;   // the last bin takes the dropped bin's index
    for (int i = 0; i < B->n; i++) if (B->bin[i] == last) B->bin[i] = lb;
    B->load[lb] = B->load[last]; B->load[last] = 0;
    B->k--;
    bin_sort_desc(B, B->tmp, cnt);
    for (int x = 0; x < cnt; x++) bin_put(B, B->tmp[x]);
    B->Fb = B->F;
    B->drops++;
    B->work += B->n;
}

// the region move on two bins: the items of overflowing bin a and of bin b (la + lb <= 2C, at most BIN_PAIR_MAX items)
// split exactly by enumeration, b taking the fullest subset that leaves neither bin overflowing; bins b tried from a
// random start, the first that splits is applied (its items tabu). Returns 1 when applied.
#define BIN_PAIR_MAX 20
static int bin_pair(Bin *B, int a) {
    int n = B->n, k = B->k, C = B->C, *bin = B->bin, *load = B->load;
    const int *w = B->w;
    int ia[BIN_PAIR_MAX], na = 0;
    for (int i = 0; i < n && na <= BIN_PAIR_MAX; i++) if (bin[i] == a) { if (na == BIN_PAIR_MAX) { na++; break; } ia[na++] = i; }
    B->work += n;
    if (na > BIN_PAIR_MAX) return 0;
    int s0 = rng_below(&B->rng, k);
    for (int r = 0; r < k; r++) {
        int b = (s0 + r) % k;
        if (b == a || (long)load[a] + load[b] > 2L * C) continue;
        int S[BIN_PAIR_MAX], m = na;
        memcpy(S, ia, sizeof(int) * na);
        for (int i = 0; i < n && m <= BIN_PAIR_MAX; i++) if (bin[i] == b) { if (m == BIN_PAIR_MAX) { m++; break; } S[m++] = i; }
        B->work += n;
        if (m > BIN_PAIR_MAX) continue;
        long T = (long)load[a] + load[b], lo = T - C, bx = -1;
        unsigned bm = 0, top = 1u << m;
        long sum = 0;
        for (unsigned g = 1; g < top; g++) {   // Gray code: one item in or out per step
            int t = __builtin_ctz(g);
            unsigned gm = g ^ (g >> 1);
            sum += (gm >> t & 1) ? w[S[t]] : -w[S[t]];
            if (sum >= lo && sum <= C && sum > bx) { bx = sum; bm = gm; if (sum == C) break; }
        }
        B->work += top;
        if (bx < 0) continue;
        long ten = B->tmin + rng_below(&B->rng, B->trange + m);
        long F0 = bin_ov(B, load[a]) + bin_ov(B, load[b]);
        for (int x = 0; x < m; x++) {
            int to = (bm >> x & 1) ? b : a;
            if (bin[S[x]] != to) B->tabu[S[x]] = B->it + ten;
            bin[S[x]] = to;
        }
        load[b] = (int)bx; load[a] = (int)(T - bx);
        B->F -= F0;
        if (B->F < B->Fb) B->Fb = B->F;
        return 1;
    }
    return 0;
}

static inline long bin_fill(const Bin *B, long l) { long f = l < B->C ? l : B->C; return f * f; }

// one tabu iteration: with moves & 32 and no move lowering the overflow, the region move on two bins; else the best move (lowest overflow change; with moves & 8 then the largest gain in the sum of squared
// fills; ties at random) taking items out of an overflowing bin (with moves & 16 one drawn at random, else any), a tabu
// item moved only when the move lowers the overflow below its lowest at this k
static void bin_step(Bin *B) {
    int n = B->n, k = B->k, C = B->C, no = 0;
    const int *w = B->w;
    int *bin = B->bin, *load = B->load;
    int one = -1;
    if (B->moves & 16) {
        int nb = 0;
        for (int b = 0; b < k; b++) if (load[b] > C && rng_below(&B->rng, ++nb) == 0) one = b;
        B->work += k;
    }
    for (int i = 0; i < n; i++) if (one >= 0 ? bin[i] == one : load[bin[i]] > C) B->ov_items[no++] = i;
    B->work += n;
    long bd = 1L << 60, bg = 0; int bi = -1, bj = -1, bi2 = -1, bb = -1, ties = 0, fill = B->moves & 8;
    long it = B->it;
#define CAND(d, A, LA, I, J, I2, BB) do { long d_ = (d), g_ = 0; \
        if (fill && d_ <= bd) { long m_ = w[I] + ((I2) >= 0 ? w[I2] : 0) - ((J) >= 0 ? w[J] : 0); \
            g_ = bin_fill(B, (LA) - m_) - bin_fill(B, LA) + bin_fill(B, load[BB] + m_) - bin_fill(B, load[BB]); } \
        if (d_ < bd || (d_ == bd && g_ > bg)) { bd = d_; bg = g_; bi = (I); bj = (J); bi2 = (I2); bb = (BB); ties = 1; } \
        else if (d_ == bd && g_ == bg && rng_below(&B->rng, ++ties) == 0) { bi = (I); bj = (J); bi2 = (I2); bb = (BB); } } while (0)
    for (int x = 0; x < no; x++) {
        int i = B->ov_items[x], a = bin[i];
        long la = load[a], oa = la - C;
        int ti = B->tabu[i] > it;
        if (B->moves & 1) {
            long da = bin_ov(B, la - w[i]) - oa;
            for (int b = 0; b < k; b++) {
                if (b == a) continue;
                long d = da + bin_ov(B, load[b] + w[i]) - bin_ov(B, load[b]);
                if (ti && B->F + d >= B->Fb) continue;
                CAND(d, a, la, i, -1, -1, b);
            }
            B->work += k;
        }
        if (B->moves & 2) {
            for (int j = 0; j < n; j++) {
                int b = bin[j];
                if (b == a || w[j] >= w[i]) continue;
                long d = bin_ov(B, la - w[i] + w[j]) - oa + bin_ov(B, load[b] + w[i] - w[j]) - bin_ov(B, load[b]);
                if ((ti || B->tabu[j] > it) && B->F + d >= B->Fb) continue;
                CAND(d, a, la, i, j, -1, b);
            }
            B->work += n;
        }
        if (B->moves & 4) {
            for (int y = x + 1; y < no; y++) {
                int i2 = B->ov_items[y];
                if (bin[i2] != a) continue;
                long wp = w[i] + w[i2];
                int tp = ti || B->tabu[i2] > it;
                for (int j = 0; j < n; j++) {
                    int b = bin[j];
                    if (b == a || w[j] >= wp) continue;
                    long d = bin_ov(B, la - wp + w[j]) - oa + bin_ov(B, load[b] + wp - w[j]) - bin_ov(B, load[b]);
                    if ((tp || B->tabu[j] > it) && B->F + d >= B->Fb) continue;
                    CAND(d, a, la, i, j, i2, b);
                }
                B->work += n;
            }
        }
    }
#undef CAND
    B->it++;
    if ((B->moves & 32) && bd >= 0 && no && bin_pair(B, bin[B->ov_items[rng_below(&B->rng, no)]])) {
        if (B->F == 0) bin_found(B);
        return;
    }
    if (bi < 0) return;   // every move tabu: the iteration passes
    int a = bin[bi], ten = B->tmin + rng_below(&B->rng, B->trange + no);
    long mv = w[bi] + (bi2 >= 0 ? w[bi2] : 0) - (bj >= 0 ? w[bj] : 0);
    load[a] -= mv; load[bb] += mv;
    bin[bi] = bb; B->tabu[bi] = B->it + ten;
    if (bi2 >= 0) { bin[bi2] = bb; B->tabu[bi2] = B->it + ten; }
    if (bj >= 0) { bin[bj] = a; B->tabu[bj] = B->it + ten; }
    B->F += bd;
    if (B->F < B->Fb) B->Fb = B->F;
    if (B->F == 0) bin_found(B);
}

// first fit decreasing, then drops while the overflow is zero
void *pfa_bin_new(int n, const int *w, int C, uint64_t seed, int tmin, int trange, int moves, int goal) {
    Bin *B = calloc(1, sizeof(Bin));
    B->goal = goal;
    B->n = n; B->w = w; B->C = C; B->tmin = tmin; B->trange = trange > 0 ? trange : 1; B->moves = moves;
    B->rng = seed * 2 + 1;
    for (int i = 0; i < 4; i++) rng_next(&B->rng);
    B->bin = malloc(sizeof(int) * n); B->load = calloc(n, sizeof(int)); B->best = malloc(sizeof(int) * n);
    B->keep = malloc(sizeof(int) * n); B->ov_items = malloc(sizeof(int) * n); B->tabu = calloc(n, sizeof(long));
    B->tmp = malloc(sizeof(int) * n); B->used = malloc(sizeof(int) * n); B->ord = malloc(sizeof(int) * n);
    for (int i = 0; i < n; i++) B->ord[i] = i;
    for (int i = n - 1; i > 0; i--) { int r = rng_below(&B->rng, i + 1), t = B->ord[i]; B->ord[i] = B->ord[r]; B->ord[r] = t; }
    bin_sort_desc(B, B->ord, n);
    B->k = 0;
    for (int x = 0; x < n; x++) {
        int i = B->ord[x], b = 0;
        while (b < B->k && B->load[b] + w[i] > C) b++;
        if (b == B->k) B->k++;
        B->bin[i] = b; B->load[b] += w[i];
    }
    B->kb = B->k + 1;
    B->F = 0;
    bin_found(B);
    return B;
}

void pfa_bin_free(void *h) {
    Bin *B = h;
    free(B->bin); free(B->load); free(B->best); free(B->keep); free(B->ov_items); free(B->tabu); free(B->tmp);
    free(B->used); free(B->ord); free(B);
}

long pfa_bin_work(void *h) { return ((Bin *)h)->work; }

// books: iterations, drops, folds, folds that lowered the overflow, work, bins now, overflow now
void pfa_bin_books(void *h, int64_t *out) {
    Bin *B = h;
    out[0] = B->it; out[1] = B->drops; out[2] = B->folds; out[3] = B->fold_falls; out[4] = B->work; out[5] = B->k; out[6] = B->F;
}

// the packing with the fewest bins into out; returns its bins
int pfa_bin_best(void *h, int *out) {
    Bin *B = h;
    memcpy(out, B->best, sizeof(int) * B->n);
    return B->kb;
}

// tabu iterations until `left` more counted work or the fewest bins at the goal; returns the fewest bins
int pfa_bin_slice(void *h, long left) {
    Bin *B = h;
    long until = B->work + (left > 0 ? left : 1);
    while (B->work < until && B->k > 1 && B->kb > B->goal) bin_step(B);
    if (B->kb <= B->goal) return B->kb;
    if (B->work < until) B->work = until;   // one bin left: nothing to do
    return B->kb;
}

// the fold of the current packing with other (kb_o bins, no overflow) at k = min(k, kb_o - 1) bins: the bins of both
// without overflow, fullest first (ties at random), each taken whole when it shares no item with a bin taken, up to k;
// the rest put back largest first by best fit. Then tabu iterations for `left` work; the current packing comes back
// when they reached neither a lower overflow nor fewer bins. Returns 1 when the fold was kept.
int pfa_bin_fold(void *h, const int *other, int kb_o, long left) {
    Bin *B = h;
    int n = B->n, k0 = B->k, k = kb_o - 1 < k0 ? kb_o - 1 : k0;
    if (k < 1) return 0;
    long F0 = B->F;
    memcpy(B->keep, B->bin, sizeof(int) * n);
    // candidate bins: 0 .. k0 - 1 the current's (feasible ones), k0 .. k0 + kb_o - 1 the other's
    int nc = k0 + kb_o;
    int *lo = malloc(sizeof(int) * nc), *cand = malloc(sizeof(int) * nc), *take = malloc(sizeof(int) * nc);
    long *key = malloc(sizeof(long) * nc);
    memset(lo, 0, sizeof(int) * nc);
    for (int i = 0; i < n; i++) { lo[B->bin[i]] += B->w[i]; lo[k0 + other[i]] += B->w[i]; }
    int m = 0;
    for (int c = 0; c < nc; c++) if (lo[c] <= B->C && lo[c] > 0) { cand[m] = c; key[c] = ((long)lo[c] << 20) | rng_below(&B->rng, 1 << 20); m++; }
    for (int x = 1; x < m; x++) {   // fullest first
        int v = cand[x], y = x;
        while (y > 0 && key[cand[y - 1]] < key[v]) { cand[y] = cand[y - 1]; y--; }
        cand[y] = v;
    }
    // members of each candidate bin: a pass per taken bin over the items (k passes, O(k n))
    for (int c = 0; c < nc; c++) take[c] = -1;
    memset(B->used, 0, sizeof(int) * n);
    int got = 0;
    for (int x = 0; x < m && got < k; x++) {
        int c = cand[x], ok = 1;
        for (int i = 0; i < n && ok; i++) if ((c < k0 ? B->keep[i] == c : other[i] == c - k0) && B->used[i]) ok = 0;
        B->work += n;
        if (!ok) continue;
        take[c] = got++;
        for (int i = 0; i < n; i++) if (c < k0 ? B->keep[i] == c : other[i] == c - k0) B->used[i] = 1;
    }
    int r = 0;
    for (int i = 0; i < n; i++) {
        if (B->used[i]) { int c = take[B->keep[i]] >= 0 && B->keep[i] < k0 ? B->keep[i] : k0 + other[i]; B->bin[i] = take[c]; }
        else { B->tmp[r++] = i; B->bin[i] = -1; }
    }
    free(lo); free(cand); free(take); free(key);
    B->k = k;
    bin_loads(B);
    bin_sort_desc(B, B->tmp, r);
    for (int x = 0; x < r; x++) bin_put(B, B->tmp[x]);
    B->Fb = B->F;
    B->folds++;
    for (int i = 0; i < n; i++) B->tabu[i] = 0;
    if (B->F == 0) bin_found(B);
    long until = B->work + (left > 0 ? left : 1);
    while (B->work < until && B->k > 1 && B->k >= k && B->kb > B->goal) bin_step(B);
    if (B->k < k || B->Fb < F0 || k < k0) { B->fold_falls++; return 1; }
    memcpy(B->bin, B->keep, sizeof(int) * n);   // back to the packing before the fold
    B->k = k0;
    bin_loads(B);
    B->Fb = B->F;
    return 0;
}

// the bins of a packing (-1 when an item has no bin in 0 .. n - 1 or a bin overflows); loads into scratch
int pfa_bin_check(int n, const int *w, int C, const int *bin) {
    int *l = calloc(n, sizeof(int)), k = 0;
    for (int i = 0; i < n; i++) {
        if (bin[i] < 0 || bin[i] >= n) { free(l); return -1; }
        l[bin[i]] += w[i];
        if (bin[i] + 1 > k) k = bin[i] + 1;
    }
    for (int b = 0; b < k; b++) if (l[b] > C || l[b] == 0) { free(l); return -1; }
    free(l);
    return k;
}
