// One-dimensional bin packing: k bins fixed, the overflow (the sum over bins of the load above the capacity) minimised by
// a tabu search over item moves (shift one item, swap two, swap a pair for one), every move taking an item out of an
// overflowing bin; at zero overflow the packing is kept and the lightest bin dropped, its items put back by best fit
// (the overflow allowed), k one less. The fold of two packings keeps the fullest disjoint bins of both, the rest put
// back by best fit. The partial packing (partial) keeps every bin within capacity and the rest in a trash whose
// weight is minimised: a tabu search swaps up to two items of a bin for one or two trash items, the pack fills a bin
// exactly from its items and the trash, and the trash counts as packed when it splits into two bins. The swap prices
// items by weights: their sizes, raised by the walk's rise as an item enters the trash, so the
// items that keep returning to it are packed first. pfa_bin_*().
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

#define BIN_PACK_MAX 96   // the most items in a pack or a split of the trash

typedef struct {
    int n, k, C;              // items, bins now, capacity
    const int *w;             // sizes
    int *bin, *load;          // bin of each item; load of each bin (n entries)
    int *best, kb;            // the packing with the fewest bins found (kb bins, zero overflow)
    int goal;                 // a slice ends once kb reaches it
    int *keep;                // scratch: a packing to return to (the fold)
    int *ov_items, *tmp, *used, *ord;
    long *tabu;
    long F, Fb;               // the overflow now; its lowest at k
    long it;                  // tabu iterations
    int tmin, trange;         // tenure: tmin + U[0, trange + overflowing items)
    int partial, pack, rise;  // partial packing: bin -1 is the trash, F its weight, pack iterations between packs
    int *ub, *pi, *pj, *head, *nxt, nu;   // the partial search's scratch: trash items by size, their pairs, items by bin
    long *ps, *wt, *pw;       // wt: each item's weight in the partial search (its size, raised); pw: the pairs' weights
    int *pm, *pmp;            // prefix argmax of the weight over the trash items by size and over the pairs by sum
    uint64_t *dp; int dp_items;   // reachable sums for up to dp_items items, plus the empty set's row
    uint64_t rng;
    long work, drops, folds, fold_falls;
    long end; int stop;       // the call's end (cap_open; LONG_MAX outside a slice or fold); a step stopped at it
} Bin;

// The run's end in a slice (common.c's cap): work is checked against the call's end before it is done. BIN_FITS: c more
// fits (else the refusal is counted and the step stops: B->stop, nothing more moved); BIN_PAY: the same, and charged.
#define BIN_FITS(B, c) (cap_fits((B)->work, (c), (B)->end) ? 1 : ((B)->stop = 1, 0))
#define BIN_PAY(B, c) (BIN_FITS(B, c) ? ((B)->work += (c), 1) : 0)

static inline long bin_ov(const Bin *B, long l) { return l > B->C ? l - B->C : 0; }

static void bin_loads(Bin *B) {
    memset(B->load, 0, sizeof(int) * B->n);
    for (int i = 0; i < B->n; i++) if (B->bin[i] >= 0) B->load[B->bin[i]] += B->w[i];
    B->F = 0;
    if (B->partial) { for (int i = 0; i < B->n; i++) if (B->bin[i] < 0) B->F += B->w[i]; }
    else for (int b = 0; b < B->k; b++) B->F += bin_ov(B, B->load[b]);
    B->work += B->n;
}

// item i into the bin where it fits fullest, else the one it overflows least (the lightest), or the trash when partial
static void bin_put(Bin *B, int i) {
    int fb = -1, lb = 0;
    for (int b = 0; b < B->k; b++) {
        if (B->load[b] + B->w[i] <= B->C && (fb < 0 || B->load[b] > B->load[fb])) fb = b;
        if (B->load[b] < B->load[lb]) lb = b;
    }
    B->work += B->k;
    if (fb < 0 && B->partial) { B->bin[i] = -1; B->F += B->w[i]; return; }
    int b = fb >= 0 ? fb : lb;
    B->F += bin_ov(B, B->load[b] + B->w[i]) - bin_ov(B, B->load[b]);
    B->bin[i] = b; B->load[b] += B->w[i];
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
static void bin_drop_partial(Bin *B);
static void bin_found(Bin *B) {
    if (B->partial) { bin_drop_partial(B); return; }
    if (B->k < B->kb) { B->kb = B->k; memcpy(B->best, B->bin, sizeof(int) * B->n); }
    if (B->k <= 1) return;
    int lb = 0;
    for (int b = 1; b < B->k; b++) if (B->load[b] < B->load[lb]) lb = b;
    int cnt = 0;
    for (int i = 0; i < B->n; i++) if (B->bin[i] == lb) B->tmp[cnt++] = i;
    if (!BIN_FITS(B, (long)cnt * (B->k - 1) + B->n)) return;   // the drop past the end: the packing stays at k bins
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

// The fullest subset of S that fits, skipping the latest item on ties. The pack and split charge
// m bitset rows before calling. Save one row per prefix only when the full set does not fit.
static int bin_subset(Bin *B, const int *S, int m, uint8_t *take) {
    int C = B->C, words = C / 64 + 1, total = 0;
    for (int x = 0; x < m; x++) total += B->w[S[x]];
    if (total <= C) { memset(take, 1, m); return total; }
    if (m > B->dp_items) {
        free(B->dp);
        B->dp = malloc(sizeof(uint64_t) * (m + 1) * words);
        if (!B->dp) abort();
        B->dp_items = m;
    }
    uint64_t *dp = B->dp;
    memset(dp, 0, sizeof(uint64_t) * words);
    dp[0] = 1;
    for (int x = 0; x < m; x++) {
        uint64_t *src = dp + (long)x * words, *dst = src + words;
        int sh = B->w[S[x]], ws = sh >> 6, bs = sh & 63;
        memcpy(dst, src, sizeof(uint64_t) * words);
        for (int q = words - 1; q >= ws; q--) {
            uint64_t v = src[q - ws] << bs;
            if (bs && q - ws - 1 >= 0) v |= src[q - ws - 1] >> (64 - bs);
            dst[q] |= v;
        }
    }
    // Positive sizes only shift sums up, so the capacity mask is needed only on the last row.
    uint64_t *last = dp + (long)m * words;
    int k = words - 1;
    last[k] &= UINT64_MAX >> (63 - (C & 63));
    while (!last[k]) k--;   // zero is always reachable
    int top = 64 * k + 63 - __builtin_clzll(last[k]), best = top;
    for (int x = m - 1; x >= 0; x--) {
        uint64_t *row = dp + (long)x * words;
        take[x] = !(row[top >> 6] >> (top & 63) & 1);
        if (take[x]) top -= B->w[S[x]];
    }
    return best;
}

// Split the trash into at most two bins. On success its items take bins k and k + 1 in B->bin.
// Return the bins used (0 on failure).
static int bin_split(Bin *B) {
    int n = B->n, C = B->C, m = 0, S[BIN_PACK_MAX];
    uint8_t take[BIN_PACK_MAX];
    if (B->F > 2L * C) return 0;
    for (int i = 0; i < n; i++) if (B->bin[i] < 0) { if (m == BIN_PACK_MAX) return 0; S[m++] = i; }
    if (!m || !BIN_PAY(B, (long)m * (C / 64 + 1) + n)) return 0;
    int top = bin_subset(B, S, m, take);
    if (top < B->F - C) return 0;
    for (int x = 0; x < m; x++) B->bin[S[x]] = B->k + !take[x];
    return 1 + (top != B->F);
}

// the partial packing's drop: with the trash split into two bins, the packing (k + the bins used) is kept; the trash
// comes back, and the lightest bins are emptied (their items where they fit fullest, else the trash) until k is three
// below the fewest bins found (two bins for the trash, one fewer in all)
static void bin_drop_partial(Bin *B) {
    int n = B->n, used = 0;
    if (B->F == 0) used = 0;
    else if (!(used = bin_split(B))) return;
    if (B->k + used < B->kb) { B->kb = B->k + used; memcpy(B->best, B->bin, sizeof(int) * n); }
    for (int i = 0; i < n; i++) if (B->bin[i] >= B->k) B->bin[i] = -1;
    while (B->k > 0 && B->k > B->kb - 3) {
        int lb = 0;
        for (int b = 1; b < B->k; b++) if (B->load[b] < B->load[lb]) lb = b;
        int cnt = 0;
        for (int i = 0; i < n; i++) if (B->bin[i] == lb) B->tmp[cnt++] = i;
        if (!BIN_FITS(B, (long)cnt * (B->k - 1) + n)) break;   // this drop past the end: the packing stays
        int last = B->k - 1;
        for (int i = 0; i < n; i++) if (B->bin[i] == last) B->bin[i] = lb;
        B->load[lb] = B->load[last]; B->load[last] = 0;
        B->k--;
        bin_sort_desc(B, B->tmp, cnt);
        for (int x = 0; x < cnt; x++) bin_put(B, B->tmp[x]);
        B->drops++;
        B->work += n;
    }
    if (!B->stop && B->k == 0 && (used = bin_split(B))) {   // no bin left: the split is the whole search
        if (used < B->kb) { B->kb = used; memcpy(B->best, B->bin, sizeof(int) * n); }
        for (int i = 0; i < n; i++) B->bin[i] = -1;
    }
    B->Fb = B->F;
}

// the region move on two bins: the items of overflowing bin a and of bin b (la + lb <= 2C, at most BIN_PAIR_MAX items)
// split exactly by enumeration, b taking the fullest subset that leaves neither bin overflowing; bins b tried from a
// random start, the first that splits is applied (its items tabu). Returns 1 when applied (0 also when stopped at the
// end: B->stop).
#define BIN_PAIR_MAX 20
static int bin_pair(Bin *B, int a) {
    int n = B->n, k = B->k, C = B->C, *bin = B->bin, *load = B->load;
    const int *w = B->w;
    int ia[BIN_PAIR_MAX], na = 0;
    if (!BIN_PAY(B, n)) return 0;
    for (int i = 0; i < n && na <= BIN_PAIR_MAX; i++) if (bin[i] == a) { if (na == BIN_PAIR_MAX) { na++; break; } ia[na++] = i; }
    if (na > BIN_PAIR_MAX) return 0;
    int s0 = rng_below(&B->rng, k);
    for (int r = 0; r < k; r++) {
        int b = (s0 + r) % k;
        if (b == a || (long)load[a] + load[b] > 2L * C) continue;
        int S[BIN_PAIR_MAX], m = na;
        memcpy(S, ia, sizeof(int) * na);
        if (!BIN_PAY(B, n)) return 0;
        for (int i = 0; i < n && m <= BIN_PAIR_MAX; i++) if (bin[i] == b) { if (m == BIN_PAIR_MAX) { m++; break; } S[m++] = i; }
        if (m > BIN_PAIR_MAX) continue;
        long T = (long)load[a] + load[b], lo = T - C, bx = -1;
        unsigned bm = 0, top = 1u << m;
        if (!BIN_PAY(B, top)) return 0;
        long sum = 0;
        for (unsigned g = 1; g < top; g++) {   // Gray code: one item in or out per step
            int t = __builtin_ctz(g);
            unsigned gm = g ^ (g >> 1);
            sum += (gm >> t & 1) ? w[S[t]] : -w[S[t]];
            if (sum >= lo && sum <= C && sum > bx) { bx = sum; bm = gm; if (sum == C) break; }
        }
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

// one tabu iteration: with no move lowering the overflow, the region move on two bins; else the best move (shift one
// item, swap two, swap a pair of an overflowing bin for one item; lowest overflow change, then the largest gain in the
// sum of squared fills; ties at random) taking items out of one overflowing bin drawn at random, a tabu item moved only
// when the move lowers the overflow below its lowest at this k
static void bin_pstep(Bin *B);
static void bin_step(Bin *B) {
    if (B->partial) { bin_pstep(B); return; }
    int n = B->n, k = B->k, C = B->C, no = 0;
    const int *w = B->w;
    int *bin = B->bin, *load = B->load;
    int one = -1, nb = 0;
    if (!BIN_PAY(B, k)) return;   // each part of the iteration paid before it is read (BIN_PAY): none moves an item
    for (int b = 0; b < k; b++) if (load[b] > C && rng_below(&B->rng, ++nb) == 0) one = b;
    if (!BIN_PAY(B, n)) return;
    for (int i = 0; i < n; i++) if (one >= 0 ? bin[i] == one : load[bin[i]] > C) B->ov_items[no++] = i;
    long bd = 1L << 60, bg = 0; int bi = -1, bj = -1, bi2 = -1, bb = -1, ties = 0;
    long it = B->it;
#define CAND(d, A, LA, I, J, I2, BB) do { long d_ = (d), g_ = 0; \
        if (d_ <= bd) { long m_ = w[I] + ((I2) >= 0 ? w[I2] : 0) - ((J) >= 0 ? w[J] : 0); \
            g_ = bin_fill(B, (LA) - m_) - bin_fill(B, LA) + bin_fill(B, load[BB] + m_) - bin_fill(B, load[BB]); } \
        if (d_ < bd || (d_ == bd && g_ > bg)) { bd = d_; bg = g_; bi = (I); bj = (J); bi2 = (I2); bb = (BB); ties = 1; } \
        else if (d_ == bd && g_ == bg && rng_below(&B->rng, ++ties) == 0) { bi = (I); bj = (J); bi2 = (I2); bb = (BB); } } while (0)
    for (int x = 0; x < no; x++) {
        int i = B->ov_items[x], a = bin[i];
        long la = load[a], oa = la - C;
        int ti = B->tabu[i] > it;
        long da = bin_ov(B, la - w[i]) - oa;
        if (!BIN_PAY(B, k)) return;
        for (int b = 0; b < k; b++) {
            if (b == a) continue;
            long d = da + bin_ov(B, load[b] + w[i]) - bin_ov(B, load[b]);
            if (ti && B->F + d >= B->Fb) continue;
            CAND(d, a, la, i, -1, -1, b);
        }
        if (!BIN_PAY(B, n)) return;
        for (int j = 0; j < n; j++) {
            int b = bin[j];
            if (b == a || w[j] >= w[i]) continue;
            long d = bin_ov(B, la - w[i] + w[j]) - oa + bin_ov(B, load[b] + w[i] - w[j]) - bin_ov(B, load[b]);
            if ((ti || B->tabu[j] > it) && B->F + d >= B->Fb) continue;
            CAND(d, a, la, i, j, -1, b);
        }
        for (int y = x + 1; y < no; y++) {
            int i2 = B->ov_items[y];
            if (bin[i2] != a) continue;
            long wp = w[i] + w[i2];
            int tp = ti || B->tabu[i2] > it;
            if (!BIN_PAY(B, n)) return;
            for (int j = 0; j < n; j++) {
                int b = bin[j];
                if (b == a || w[j] >= wp) continue;
                long d = bin_ov(B, la - wp + w[j]) - oa + bin_ov(B, load[b] + wp - w[j]) - bin_ov(B, load[b]);
                if ((tp || B->tabu[j] > it) && B->F + d >= B->Fb) continue;
                CAND(d, a, la, i, j, i2, b);
            }
        }
    }
#undef CAND
    B->it++;
    if (bd >= 0 && no) {
        const int paired = bin_pair(B, bin[B->ov_items[rng_below(&B->rng, no)]]);
        if (B->stop) return;
        if (paired) {
            if (B->F == 0) bin_found(B);
            return;
        }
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

// the partial packing (every bin within capacity, the rest in the trash; the weight of the trash minimised). The pack: bin
// b takes the heaviest subset of its items and the trash that fits (subset sums, one bitset row per item, at most
// BIN_PACK_MAX items: b's and the trash's largest), the rest goes to the trash. Returns the fall of the trash's weight.
static long bin_pack_one(Bin *B, int b) {
    int n = B->n, m = 0;
    int S[BIN_PACK_MAX];
    uint8_t take[BIN_PACK_MAX];
    for (int i = 0; i < n && m < BIN_PACK_MAX; i++) if (B->bin[i] == b) S[m++] = i;
    int nt = 0;
    for (int x = 0; x < B->nu && m < BIN_PACK_MAX; x++) { S[m++] = B->ub[B->nu - 1 - x]; nt++; }   // the trash's largest
    if (!nt || !BIN_PAY(B, (long)m * (B->C / 64 + 1))) return 0;
    int top = bin_subset(B, S, m, take);
    if (top <= B->load[b]) return 0;
    long gain = top - B->load[b];
    for (int x = 0; x < m; x++) {
        int i = S[x];
        if (take[x]) B->bin[i] = b;
        else if (B->bin[i] == b) { B->bin[i] = -1; B->tabu[i] = B->it + B->tmin; }
    }
    B->load[b] += (int)gain;
    B->F -= gain;
    return gain;
}

// the trash's items by increasing size into ub (nu); with tabu, those not tabu only
static void bin_trash(Bin *B, int all) {
    if (!BIN_PAY(B, B->n)) return;
    int nu = 0;
    for (int i = 0; i < B->n; i++) if (B->bin[i] < 0 && (all || B->tabu[i] <= B->it)) B->ub[nu++] = i;
    for (int x = 1; x < nu; x++) {
        int v = B->ub[x], y = x;
        while (y > 0 && B->w[B->ub[y - 1]] > B->w[v]) { B->ub[y] = B->ub[y - 1]; y--; }
        B->ub[y] = v;
    }
    B->nu = nu;
}

// every bin packed against the trash, in a random order
static void bin_pack_all(Bin *B) {
    int k = B->k, *ord = B->ord;
    for (int b = 0; b < k; b++) ord[b] = b;
    for (int b = k - 1; b > 0; b--) { int r = rng_below(&B->rng, b + 1), t = ord[b]; ord[b] = ord[r]; ord[r] = t; }
    for (int x = 0; x < k && B->F > 0 && !B->stop; x++) {
        bin_trash(B, 1);
        if (!B->stop) bin_pack_one(B, ord[x]);
    }
    if (B->F < B->Fb) B->Fb = B->F;
}

// one iteration of the partial search: the best swap (lowest weight of the trash after it; ties at random) of a set S of
// at most two items of a bin for a set T of one or two trash items not tabu, the bin within capacity after it; S's items
// go to the trash, tabu for tmin + U[0, trange) iterations. Every `pack` iterations, the pack of every bin.
static void bin_pstep(Bin *B) {
    int n = B->n, k = B->k, C = B->C;
    const int *w = B->w;
    int *bin = B->bin, *load = B->load;
    bin_trash(B, 0);
    if (B->stop) return;
    int nu = B->nu, *ub = B->ub, np = 0;
    // the pairs of trash items by increasing sum (insertion into a sorted list: nu is small)
    for (int x = 0; x < nu && x < BIN_PACK_MAX; x++)
        for (int y = x + 1; y < nu && y < BIN_PACK_MAX; y++) {
            long v = (long)w[ub[x]] + w[ub[y]];
            if (v > C) break;
            int z = np++;
            while (z > 0 && B->ps[z - 1] > v) { B->ps[z] = B->ps[z - 1]; B->pi[z] = B->pi[z - 1]; B->pj[z] = B->pj[z - 1]; z--; }
            B->ps[z] = v; B->pi[z] = ub[x]; B->pj[z] = ub[y];
        }
    if (!BIN_PAY(B, (long)np * 4 + nu)) return;   // the pairs (scratch) counted before they are read
    if (!BIN_PAY(B, nu + np)) return;
    const long *wt = B->wt;
    for (int x = 0; x < nu; x++) B->pm[x] = x > 0 && wt[ub[B->pm[x - 1]]] > wt[ub[x]] ? B->pm[x - 1] : x;   // the last of the heaviest
    for (int z = 0; z < np; z++) { B->pw[z] = wt[B->pi[z]] + wt[B->pj[z]]; B->pmp[z] = z > 0 && B->pw[B->pmp[z - 1]] > B->pw[z] ? B->pmp[z - 1] : z; }
    // items by bin
    if (!BIN_PAY(B, n)) return;
    for (int b = 0; b < k; b++) B->head[b] = -1;
    for (int i = n - 1; i >= 0; i--) if (bin[i] >= 0) { B->nxt[i] = B->head[bin[i]]; B->head[bin[i]] = i; }
    long bd = 1L << 60; int bb = -1, s1 = -1, s2 = -1, t1 = -1, t2 = -1, ties = 0;
#define PCAND(d, BB, S1, S2, T1, T2) do { long d_ = (d); \
        if (d_ < bd) { bd = d_; bb = (BB); s1 = (S1); s2 = (S2); t1 = (T1); t2 = (T2); ties = 1; } \
        else if (d_ == bd && rng_below(&B->rng, ++ties) == 0) { bb = (BB); s1 = (S1); s2 = (S2); t1 = (T1); t2 = (T2); } } while (0)
    int *bi = B->tmp;
    for (int b = 0; b < k; b++) {
        int cnt = 0;
        for (int i = B->head[b]; i >= 0; i = B->nxt[i]) bi[cnt++] = i;
        if (!BIN_PAY(B, 8 * (1 + (long)cnt * (cnt + 1) / 2))) return;   // the bin's sets S, 8 each
        for (int x = -1; x < cnt; x++)
            for (int y = x < 0 ? -1 : x; y < cnt; y++) {   // S = {}, {bi[x]} (y == x) or {bi[x], bi[y]}
                int a = x < 0 ? -1 : bi[x], c = y > x ? bi[y] : -1;
                long ws = (a >= 0 ? w[a] : 0) + (c >= 0 ? w[c] : 0), cap = C - load[b] + ws;
                long vs = (a >= 0 ? wt[a] : 0) + (c >= 0 ? wt[c] : 0);
                int lo = 0, hi = nu;   // the heaviest trash item and the heaviest pair within cap
                while (lo < hi) { int md = (lo + hi) / 2; if (w[ub[md]] <= cap) lo = md + 1; else hi = md; }
                if (lo > 0) { int u = ub[B->pm[lo - 1]]; PCAND(vs - wt[u], b, a, c, u, -1); }
                lo = 0; hi = np;
                while (lo < hi) { int md = (lo + hi) / 2; if (B->ps[md] <= cap) lo = md + 1; else hi = md; }
                if (lo > 0) { int z = B->pmp[lo - 1]; PCAND(vs - B->pw[z], b, a, c, B->pi[z], B->pj[z]); }
                if (x < 0) break;
            }
    }
#undef PCAND
    B->it++;
    if (bb >= 0) {
        long ten = B->tmin + rng_below(&B->rng, B->trange);
        long mv = (t1 >= 0 ? w[t1] : 0) + (t2 >= 0 ? w[t2] : 0) - (s1 >= 0 ? w[s1] : 0) - (s2 >= 0 ? w[s2] : 0);
        if (s1 >= 0) { bin[s1] = -1; B->tabu[s1] = B->it + ten; B->wt[s1] += B->rise; }
        if (s2 >= 0) { bin[s2] = -1; B->tabu[s2] = B->it + ten; B->wt[s2] += B->rise; }
        if (t1 >= 0) bin[t1] = bb;
        if (t2 >= 0) bin[t2] = bb;
        load[bb] += (int)mv;
        B->F -= mv;
        if (B->F < B->Fb) B->Fb = B->F;
    }
    if (B->F > 0 && B->pack > 0 && B->it % B->pack == 0) bin_pack_all(B);
    if (!B->stop && (B->partial ? B->F <= 2L * C : B->F == 0)) bin_found(B);
}

// Complete a partial packing (bin -1 for each item left) by first fit in ord order. Each subtree
// holds the most free space in its bins, so descending left whenever possible finds the first fit.
int pfa_bin_fill(int n, const int *w, int C, const int *ord, int *bin, int *load) {
    size_t base = 1;
    while (base < n) base *= 2;
    int *room = calloc(2 * base, sizeof(int));
    if (!room) abort();
    int k = 0;
    memset(load, 0, sizeof(int) * n);
    for (int i = 0; i < n; i++) if (bin[i] >= 0) {
        load[bin[i]] += w[i];
        if (bin[i] >= k) k = bin[i] + 1;
    }
    for (int b = 0; b < k; b++) room[base + b] = C - load[b];
    for (size_t p = base - 1; p; p--) room[p] = room[2*p] > room[2*p+1] ? room[2*p] : room[2*p+1];
    for (int x = 0; x < n; x++) {
        int i = ord[x];
        if (bin[i] >= 0) continue;
        size_t p = 1;
        if (room[1] < w[i]) p = base + k++;
        else while (p < base) p = 2*p + (room[2*p] < w[i]);
        int b = bin[i] = p - base;
        load[b] += w[i];
        room[p] = C - load[b];
        while ((p /= 2)) room[p] = room[2*p] > room[2*p+1] ? room[2*p] : room[2*p+1];
    }
    free(room);
    return k;
}

// first fit decreasing, then drops while the overflow is zero
void *pfa_bin_new(int n, const int *w, int C, uint64_t seed, int tmin, int trange, int partial, int goal, int pack, int rise) {
    Bin *B = calloc(1, sizeof(Bin));
    B->end = cap_open(0);   // first fit decreasing is feasible before the first drop
    B->goal = goal; B->partial = partial != 0; B->pack = pack; B->rise = rise;
    if (B->partial) {
        int m = n < BIN_PACK_MAX ? n : BIN_PACK_MAX, npair = m * (m - 1) / 2 + 1;
        B->ub = malloc(sizeof(int) * n); B->head = malloc(sizeof(int) * n); B->nxt = malloc(sizeof(int) * n);
        B->ps = malloc(sizeof(long) * npair); B->pi = malloc(sizeof(int) * npair); B->pj = malloc(sizeof(int) * npair);
        B->pw = malloc(sizeof(long) * npair); B->pmp = malloc(sizeof(int) * npair); B->pm = malloc(sizeof(int) * n);
        B->wt = malloc(sizeof(long) * n);
        if (!B->ub || !B->head || !B->nxt || !B->ps || !B->pi || !B->pj || !B->pw || !B->pmp || !B->pm || !B->wt) abort();
        for (int i = 0; i < n; i++) B->wt[i] = w[i];
    } else {
        B->ov_items = malloc(sizeof(int) * n);
        if (!B->ov_items) abort();
    }
    B->n = n; B->w = w; B->C = C; B->tmin = tmin; B->trange = trange > 0 ? trange : 1;
    B->rng = seed * 2 + 1;
    for (int i = 0; i < 4; i++) rng_next(&B->rng);
    B->bin = malloc(sizeof(int) * n); B->load = malloc(sizeof(int) * n); B->best = malloc(sizeof(int) * n);
    B->keep = malloc(sizeof(int) * n); B->tabu = calloc(n, sizeof(long));
    B->tmp = malloc(sizeof(int) * n); B->used = malloc(sizeof(int) * n); B->ord = malloc(sizeof(int) * n);
    for (int i = 0; i < n; i++) { B->ord[i] = i; B->bin[i] = -1; }
    rng_shuffle(&B->rng, B->ord, n);
    bin_sort_desc(B, B->ord, n);
    B->k = pfa_bin_fill(n, w, C, B->ord, B->bin, B->load);
    B->kb = B->k + 1;
    B->F = 0;
    bin_found(B);   // partial: kb = k, then bins emptied into the trash
    cap_close(B->work); B->end = LONG_MAX;
    return B;
}

// the LP's dictionary (rows x cols, row-major; row r: its basic variable = T[r][0] + T[r][1:] . the nonbasic ones): the
// basic variable of row r leaves, the nonbasic one of column c enters
static void lp_pivot(double *T, int rows, int cols, int r, int c) {
    double *R = T + (long)r * cols, p = R[c];
    for (int j = 0; j < cols; j++) R[j] = -R[j] / p;
    R[c] = 1.0 / p;
    for (int i = 0; i < rows; i++) {
        double *X = T + (long)i * cols, f = X[c];
        if (i == r || f == 0.0) continue;
        X[c] = 0.0;
        for (int j = 0; j < cols; j++) X[j] += f * R[j];
    }
}

// lp_pivot, the labels swapped: lab_b / lab_n the labels of the basic / nonbasic variables (< cols - 1 a price),
// row_of / col_of a price's row or column
static void lp_step(double *T, int rows, int cols, int r, int c, int64_t *lab_b, int64_t *lab_n, int64_t *row_of,
                    int64_t *col_of) {
    lp_pivot(T, rows, cols, r, c);
    int64_t out = lab_b[r], in = lab_n[c - 1];
    lab_b[r] = in; lab_n[c - 1] = out;
    if (in < cols - 1) { row_of[in] = r; col_of[in] = -1; }
    if (out < cols - 1) { row_of[out] = -1; col_of[out] = c; }
}

// the dual simplex on that dictionary (row 0 the objective): the leaving row among those below -1e-9 the one of the
// largest T[r][0]^2 / (1 + |T[r][1:]|^2) with steep (dual steepest edge read on the dictionary's rows), else the first
// most negative; the entering column the first least ratio -T[0][c] / T[r][c] over T[r][c] > 1e-7; past `bland` pivots
// (it counts those made before the call) the row of the lowest label and, among ratios within 1e-12 of the least, the
// column of the lowest label. Labels as lp_step. At most `most` pivots, their count into *done. Returns 1 when no row
// is below -1e-9, 0 after `most` pivots, -1 when the leaving row has no entering column.
int pfa_lp_dual(double *T, int rows, int cols, int64_t *lab_b, int64_t *lab_n, int64_t *row_of, int64_t *col_of, int it,
                int bland, int most, int steep, int32_t *done) {
    for (*done = 0; *done < most; ++*done, ++it) {
        int r = -1, late = it > bland;
        double best = -1.0;
        for (int i = 1; i < rows; i++) {
            const double *X = T + (long)i * cols;
            if (X[0] >= -1e-9) continue;
            if (late) { if (r < 0 || lab_b[i] < lab_b[r]) r = i; continue; }
            double s = 1.0;
            if (steep) for (int j = 1; j < cols; j++) s += X[j] * X[j];
            if (X[0] * X[0] / s > best) { best = X[0] * X[0] / s; r = i; }
        }
        if (r < 0) return 1;
        const double *X = T + (long)r * cols;
        int c = -1;
        double q = 0.0;
        for (int j = 1; j < cols; j++) {
            if (X[j] <= 1e-7) continue;
            double t = -T[j] / X[j];
            if (c < 0 || t < q) { c = j; q = t; }
        }
        if (c < 0) return -1;
        if (late) {
            for (int j = 1; j < cols; j++)
                if (X[j] > 1e-7 && -T[j] / X[j] <= q + 1e-12 && lab_n[j - 1] < lab_n[c - 1]) c = j;
        }
        lp_step(T, rows, cols, r, c, lab_b, lab_n, row_of, col_of);
    }
    return 0;
}

// the primal simplex on that dictionary: the entering column the first of the largest T[0][c] above 1e-9, the leaving
// row the first least ratio T[r][0] / -T[r][c] over T[r][c] < -1e-7; past `bland` pivots the column of the lowest label
// among those above 1e-9 and, among ratios within 1e-12 of the least, the row of the lowest label. Labels, `most`,
// *done as pfa_lp_dual. Returns 1 when no column is above 1e-9, 0 after `most` pivots, -1 when the entering column has
// no leaving row.
int pfa_lp_primal(double *T, int rows, int cols, int64_t *lab_b, int64_t *lab_n, int64_t *row_of, int64_t *col_of,
                  int it, int bland, int most, int32_t *done) {
    for (*done = 0; *done < most; ++*done, ++it) {
        int c = -1, late = it > bland;
        for (int j = 1; j < cols; j++) {
            if (T[j] <= 1e-9) continue;
            if (c < 0 || (late ? lab_n[j - 1] < lab_n[c - 1] : T[j] > T[c])) c = j;
        }
        if (c < 0) return 1;
        int r = -1;
        double q = 0.0;
        for (int i = 1; i < rows; i++) {
            const double *X = T + (long)i * cols;
            if (X[c] >= -1e-7) continue;
            double t = X[0] / -X[c];
            if (r < 0 || t < q) { r = i; q = t; }
        }
        if (r < 0) return -1;
        if (late) {
            for (int i = 1; i < rows; i++) {
                const double *X = T + (long)i * cols;
                if (X[c] < -1e-7 && X[0] / -X[c] <= q + 1e-12 && lab_b[i] < lab_b[r]) r = i;
            }
        }
        lp_step(T, rows, cols, r, c, lab_b, lab_n, row_of, col_of);
    }
    return 0;
}

// Descend in capacity so a row can overwrite its predecessor. A bit records each
// take for traceback. Reduced-cost tables take ties, witness rows skip them.
enum { KNAP_MAX, KNAP_MIN, KNAP_MIN_TIES };
static inline void knap_row(const double *p, double *q, long cap, long w, double value, int mode, double eps, uint64_t *take) {
    if (take) memset(take, 0, (cap / 64 + 1) * sizeof *take);
    if (p != q) memcpy(q, p, (w <= cap ? w : cap + 1) * sizeof *p);
    for (long c = cap; c >= w; c--) {
        double v = p[c - w] + value;
        int use = mode == KNAP_MAX ? v > p[c] + eps : mode == KNAP_MIN ? v < p[c] : !(p[c] < v);
        q[c] = use ? v : p[c];
        if (use && take) take[c >> 6] |= 1ULL << (c & 63);
    }
}
static inline int knap_taken(const uint64_t *row, long c) { return row[c >> 6] >> (c & 63) & 1; }

// the bounded knapsack: values v, sizes s, at most cap[j] of size j, capacity C, by binary splitting (one bit row of
// takes per part); the best pattern's counts into a; returns its value
double pfa_lp_knap(int m, const int64_t *s, const double *v, const int64_t *cap, int C, int64_t *a) {
    int parts = 0, words = C / 64 + 1;
    for (int j = 0; j < m; j++) if (v[j] > 1e-12) for (long k = 1, left = cap[j]; left > 0; left -= k, k *= 2) parts++;
    double *V = calloc(C + 1, sizeof(double));
    uint64_t *take = malloc((size_t)(parts ? parts : 1) * words * sizeof *take);
    int *pj = malloc(sizeof(int) * (parts ? parts : 1)); long *pq = malloc(sizeof(long) * (parts ? parts : 1));
    int x = 0;
    for (int j = 0; j < m; j++) {
        if (v[j] <= 1e-12) continue;
        for (long k = 1, left = cap[j]; left > 0; left -= k, k *= 2) {
            long q = k < left ? k : left;
            knap_row(V, V, C, q * s[j], q * v[j], KNAP_MAX, 1e-12, take + (long)x * words);
            pj[x] = j; pq[x] = q; x++;
            if (q < k) break;
        }
    }
    memset(a, 0, sizeof(int64_t) * m);
    long c = C;
    for (x = parts - 1; x >= 0; x--) if (knap_taken(take + (long)x * words, c)) {
        a[pj[x]] += pq[x]; c -= pq[x] * s[pj[x]];
    }
    double best = V[C];
    free(V); free(take); free(pj); free(pq);
    return best;
}

// Exact cover of the remaining counts r by rows of A. The live rows form one list in stable reduced-cost
// order, headed and ended by n. Each link change removes at least one row until undone on backtracking.
// A chosen row can repeat below that choice, then drops out for its later siblings.
typedef struct { double used; int size, prev, mark; } BinCoverNode;
typedef struct { int prev, row; } BinLink;

// Each choice covers at least one item and consumes one node. levels bounds both stack and path by the
// smaller of the item and node counts. Return the path length, zero without a cover, -1 on allocation failure.
int pfa_bin_cover(int m, int n, const int64_t *A, int64_t *r, const double *rc, const int *order, double gap,
                  int limit, double end, int levels, int *path) {
    if (!levels || limit < 2) return 0;
    BinCoverNode *stack = malloc(sizeof(*stack) * levels);
    BinLink *undo = malloc(sizeof(*undo) * n);
    int *next = malloc(sizeof(int) * (n + 1)), *count = malloc(sizeof(int) * m);
    int found = -1;
    if (!stack || !undo || !next || !count) goto done;
    int depth = 0, top = 0, step = 1;   // the root counts as one node
    found = 0;
    next[n] = n;
    for (int t = n - 1; t >= 0; t--) { next[order[t]] = next[n]; next[n] = order[t]; }
    stack[0] = (BinCoverNode){0.0, -1, n, 0};
    while (step < limit) {
        BinCoverNode *f = stack + depth;
        if (f->size < 0) {   // enter the node, keeping the parent's exclusions even if a price rounds below zero
            double room = gap - f->used;
            memset(count, 0, sizeof(int) * m);
            for (int prev = n; next[prev] != n;) {
                int i = next[prev], j = 0;
                const int64_t *a = A + (long)i * m;
                int affordable = rc[i] <= room;
                if (affordable) while (j < m && a[j] <= r[j]) j++;
                if (j < m) {
                    undo[top++] = (BinLink){prev, i};
                    next[prev] = affordable ? next[i] : n;   // over the price limit: drop the whole suffix
                } else {
                    for (j = 0; j < m; j++) count[j] += a[j] > 0;
                    prev = i;
                }
            }
            // Choose the size in the fewest live patterns, largest on ties.
            for (int j = 0; j < m; j++) if (r[j] && (f->size < 0 || count[j] <= count[f->size])) f->size = j;
        }
        int i = next[f->prev];
        while (i != n && !A[(long)i * m + f->size]) { f->prev = i; i = next[i]; }
        if (i == n) {
            if (!depth) break;
            while (top > f->mark) { BinLink l = undo[--top]; next[l.prev] = l.row; }
            i = path[--depth];
            for (int j = 0; j < m; j++) r[j] += A[(long)i * m + j];
            int prev = stack[depth].prev;
            undo[top++] = (BinLink){prev, i};
            next[prev] = next[i];
            continue;
        }
        if (++step % 256 == 0 && end < INFINITY && cpu_now() > end) break;
        path[depth++] = i;
        int left = 0;
        for (int j = 0; j < m; j++) { r[j] -= A[(long)i * m + j]; left |= r[j] != 0; }
        if (!left) { found = depth; break; }
        stack[depth] = (BinCoverNode){f->used + rc[i], -1, n, top};
    }
done:
    free(stack); free(undo); free(next); free(count);
    return found;
}

// The relax-and-fix's pricing (an import of SSBCP's, da Silva and Schouery, IJOC 2024): a 0-1 DP over copies of the
// sizes (min(cap[j], C / s[j]) copies of size j, the sizes ascending, every size with cap[j] > 0 whatever its price v[j]),
// dp[i][w] the least -v over the subsets of the first i copies weighing between w - ra and w, so its patterns fill the
// bin within ra; then the improving patterns (reduced cost 1 - v . a below -RF_EPS) recovered from its table depth
// first, only along branches that can still end improving, the branch that takes copy i before the one that skips every
// copy of its size left, a branch dropped once a size it holds is in more than 2 mf patterns found, at most cells / 20
// steps once one is found (cells / 5 in all; and RF_CANDS patterns). With cf (m x m, 1: two sizes kept apart, a size
// apart from itself held once; SSBCP's right branch) a copy that meets a size the branch holds apart is not taken (the
// table ignores cf: a bound, as SSBCP's). With nk subset-row cuts (sizes ks[3 c .. 3 c + 2], price mu[c] >= 0 each, a
// pattern paying it once per two of its sizes it holds) the branches carry what the cuts charge (the table ignores
// them: still a bound) and a pattern is kept only below -RF_EPS. They are returned by reduced cost, a pattern
// skipped when a size it holds is in mf of those already returned, at most maxc. dp: the table's room, (copies + 1) x
// (C + 1) doubles. Returns their count (patterns into out, m counts each); *best the least reduced cost, *work the
// cells filled plus the steps. With cpu_end > 0 (process CPU; read every table row and every 2^16 steps) a call that
// reaches it returns -1, its work counted.
#define RF_CANDS 8192
#define RF_EPS 1e-11
typedef struct {
    int m, C, mf, nc;
    long trys, most;
    const int *it; const int64_t *s; const double *v;
    const double *dp; const uint8_t *cf;
    const double *mu; int *cs, *cl, *sc;   // the cuts: the cuts of size j cl[cs[j] .. cs[j + 1]), their counts so far
    int64_t *cur; int *freq, *on, non; double *rc;
    int *off, *ct, *cc, cap;    // the patterns found: sizes ct[off[r] .. off[r + 1]), their counts cc
    double end; int out;        // the CPU end (0: none); reached
} RfPrice;

static void rf_rec(RfPrice *k, int i, int res, double val) {   // val: 1 - v . the pattern so far
    if (k->nc >= RF_CANDS) return;
    if (i <= 0 || res == 0) {
        if (val >= -RF_EPS) return;
        if (k->off[k->nc] + k->non > k->cap) {
            k->cap = 2 * k->cap + k->non; k->ct = realloc(k->ct, sizeof(int) * k->cap); k->cc = realloc(k->cc, sizeof(int) * k->cap);
        }
        int o = k->off[k->nc];
        for (int j = 0; j < k->non; j++) { k->ct[o + j] = k->on[j]; k->cc[o + j] = (int)k->cur[k->on[j]]; }
        k->off[k->nc + 1] = o + k->non;
        k->rc[k->nc++] = val;
        for (int j = 0; j < k->non; j++) k->freq[k->on[j]]++;
        return;
    }
    if ((--k->trys < 0 && k->nc > 0) || --k->most < 0) return;
    if (k->end > 0 && !(k->most & 0xffff) && cpu_now() >= k->end) k->out = 1;
    if (k->out) return;
    const double *P = k->dp + (long)(i - 1) * (k->C + 1);
    int t = k->it[i], w2 = res - (int)k->s[t];
    int apart = 0;
    if (k->cf) for (int j = 0; j < k->non && !apart; j++) apart = k->cf[(long)t * k->m + k->on[j]];
    double pen = 0.0;
    if (k->cs) for (int e = k->cs[t]; e < k->cs[t + 1]; e++) if (++k->sc[k->cl[e]] % 2 == 0) pen += k->mu[k->cl[e]];
    if (w2 >= 0 && !apart && P[w2] + val - k->v[t] + pen < -RF_EPS) {
        if (!k->cur[t]++) k->on[k->non++] = t;
        rf_rec(k, i - 1, w2, val - k->v[t] + pen);
        if (!--k->cur[t]) k->non--;
    }
    if (k->cs) for (int e = k->cs[t]; e < k->cs[t + 1]; e++) k->sc[k->cl[e]]--;
    for (int j = 0; j < k->non; j++) if (k->freq[k->on[j]] > 2 * k->mf) return;
    while (i > 0 && k->it[i] == t) i--;
    if (k->dp[(long)i * (k->C + 1) + res] + val < -RF_EPS) rf_rec(k, i, res, val);
}

static const double *rf_sort_rc;
static int rf_cmp(const void *a, const void *b) {
    double x = rf_sort_rc[*(const int *)a], y = rf_sort_rc[*(const int *)b];
    return x < y ? -1 : x > y ? 1 : *(const int *)a - *(const int *)b;
}

int pfa_rf_price(int m, const int64_t *s, const double *v, const int64_t *cap, int C, int ra, int maxc, int mf,
                 const uint8_t *cf, int nk, const int *ks, const double *mu, double *dp, int64_t *out, double *best,
                 int64_t *work, double cpu_end) {
    int N = 0;
    for (int j = 0; j < m; j++) if (cap[j] > 0) N += cap[j] < C / s[j] ? (int)cap[j] : (int)(C / s[j]);
    int *it = malloc(sizeof(int) * (N + 1)), x = 1;
    it[0] = -1;
    for (int j = 0; j < m; j++) {
        int q = cap[j] <= 0 ? 0 : cap[j] < C / s[j] ? (int)cap[j] : (int)(C / s[j]);
        for (int r = 0; r < q; r++) it[x++] = j;
    }
    for (int w = 0; w <= C; w++) dp[w] = w <= ra ? 0.0 : 1e30;
    for (int i = 1; i <= N; i++) {
        if (cpu_end > 0 && cpu_now() >= cpu_end) { *work = (int64_t)i * (C + 1); free(it); return -1; }
        double *p = dp + (long)(i - 1) * (C + 1);
        knap_row(p, p + C + 1, C, s[it[i]], -v[it[i]], KNAP_MIN_TIES, 0, NULL);
    }
    *best = 1.0 + dp[(long)N * (C + 1) + C];
    int *cs = NULL, *cl = NULL, *sc = NULL;
    if (nk > 0) {   // each size's cuts
        cs = calloc(m + 1, sizeof(int)); cl = malloc(sizeof(int) * 3 * nk); sc = calloc(nk, sizeof(int));
        for (int e = 0; e < 3 * nk; e++) cs[ks[e] + 1]++;
        for (int j = 0; j < m; j++) cs[j + 1] += cs[j];
        int *at = malloc(sizeof(int) * m);
        memcpy(at, cs, sizeof(int) * m);
        for (int e = 0; e < 3 * nk; e++) cl[at[ks[e]]++] = e / 3;
        free(at);
    }
    RfPrice k = {m, C, mf, 0, (long)N * C / 20, (long)N * C / 5, it, s, v, dp, cf, mu, cs, cl, sc, calloc(m, sizeof(int64_t)), calloc(m, sizeof(int)),
                 malloc(sizeof(int) * (m + 1)), 0, malloc(sizeof(double) * RF_CANDS), calloc(RF_CANDS + 1, sizeof(int)),
                 malloc(sizeof(int) * 4096), malloc(sizeof(int) * 4096), 4096, cpu_end, 0};
    if (*best < -RF_EPS) rf_rec(&k, N, C, 1.0);
    *work = (int64_t)(N + 1) * (C + 1) + (int64_t)N * C / 5 - (k.most > 0 ? k.most : 0);
    int *ord = malloc(sizeof(int) * (k.nc + 1)), nout = 0;
    for (int r = 0; r < k.nc; r++) ord[r] = r;
    rf_sort_rc = k.rc;
    qsort(ord, k.nc, sizeof(int), rf_cmp);
    memset(k.freq, 0, sizeof(int) * m);
    memset(out, 0, sizeof(int64_t) * (long)maxc * m);
    for (int q = 0; q < k.nc && nout < maxc; q++) {
        int r = ord[q], ok = 1;
        for (int e = k.off[r]; e < k.off[r + 1] && ok; e++) if (k.freq[k.ct[e]] >= mf) ok = 0;
        if (!ok) continue;
        for (int e = k.off[r]; e < k.off[r + 1]; e++) { k.freq[k.ct[e]]++; out[(long)nout * m + k.ct[e]] = k.cc[e]; }
        nout++;
    }
    free(it); free(k.cur); free(k.freq); free(k.on); free(k.rc); free(k.off); free(k.ct);
    free(k.cc); free(ord); free(cs); free(cl); free(sc);
    return k.out ? -1 : nout;
}

void pfa_bin_free(void *h) {
    Bin *B = h;
    free(B->bin); free(B->load); free(B->best); free(B->keep); free(B->ov_items); free(B->tabu); free(B->tmp);
    free(B->used); free(B->ord); free(B->ub); free(B->head); free(B->nxt); free(B->ps); free(B->pi); free(B->pj); free(B->dp);
    free(B->pw); free(B->pmp); free(B->pm); free(B->wt); free(B);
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

// tabu iterations until `left` more counted work, the fewest bins at the goal or an iteration stopped at the run's end
// (pfa_cap: no work past it); returns the fewest bins
int pfa_bin_slice(void *h, long left) {
    Bin *B = h;
    const long w0 = B->work, until = B->work + (left > 0 ? left : 1);
    B->end = cap_open(w0); B->stop = 0;
    while (B->work < until && !B->stop && B->k > 1 - B->partial && B->kb > B->goal) bin_step(B);
    cap_close(B->work - w0); B->end = LONG_MAX;
    return B->kb;
}

// the fold of the current packing with other (kb_o bins, no overflow) at k = min(k, kb_o - 1) bins: the bins of both
// without overflow, fullest first (ties at random), each taken whole when it shares no item with a bin taken, up to k;
// the rest put back largest first by best fit. Then tabu iterations for `left` work; the current packing comes back
// when they reached neither a lower overflow nor fewer bins. Returns 1 when the fold was kept. No work past the
// run's end (pfa_cap): the fold is made only where its most work fits (else refused, 0), the iterations after it stop
// short of the end less the restore's work.
int pfa_bin_fold(void *h, const int *other, int kb_o, long left) {
    Bin *B = h;
    int n = B->n, k0 = B->k, k = kb_o - 1 - 2 * B->partial < k0 ? kb_o - 1 - 2 * B->partial : k0;
    if (k < 1) return 0;
    const long w0 = B->work;
    B->end = cap_open(w0); B->stop = 0;
    // its most work: a pass over the items per candidate bin, the loads, every item put back, the restore's loads
    if (!BIN_FITS(B, (long)(k0 + kb_o + 2) * n + (long)n * k)) { B->end = LONG_MAX; return 0; }
    long F0 = B->F;
    memcpy(B->keep, B->bin, sizeof(int) * n);
    // candidate bins: 0 .. k0 - 1 the current's (feasible ones), k0 .. k0 + kb_o - 1 the other's
    int nc = k0 + kb_o;
    int *lo = malloc(sizeof(int) * nc), *cand = malloc(sizeof(int) * nc), *take = malloc(sizeof(int) * nc);
    long *key = malloc(sizeof(long) * nc);
    memset(lo, 0, sizeof(int) * nc);
    for (int i = 0; i < n; i++) { if (B->bin[i] >= 0) lo[B->bin[i]] += B->w[i]; lo[k0 + other[i]] += B->w[i]; }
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
        if (B->used[i]) { int c = B->keep[i] >= 0 && take[B->keep[i]] >= 0 ? B->keep[i] : k0 + other[i]; B->bin[i] = take[c]; }
        else { B->tmp[r++] = i; B->bin[i] = -1; }
    }
    free(lo); free(cand); free(take); free(key);
    B->k = k;
    bin_loads(B);
    if (B->partial) B->F = 0;   // bin_put charges the trash anew as each item fails to fit
    bin_sort_desc(B, B->tmp, r);
    for (int x = 0; x < r; x++) bin_put(B, B->tmp[x]);
    B->Fb = B->F;
    B->folds++;
    for (int i = 0; i < n; i++) B->tabu[i] = 0;
    B->end = B->end == LONG_MAX ? LONG_MAX : B->end - n;   // room kept for the restore's loads
    if (B->partial ? B->F <= 2L * B->C : B->F == 0) bin_found(B);
    long until = B->work + (left > 0 ? left : 1);
    while (B->work < until && !B->stop && B->k > 1 - B->partial && B->k >= k && B->kb > B->goal) bin_step(B);
    int kept = 1;
    if (B->k < k || B->Fb < F0 || k < k0) B->fold_falls++;
    else {
        memcpy(B->bin, B->keep, sizeof(int) * n);   // back to the packing before the fold
        B->k = k0;
        bin_loads(B);
        B->Fb = B->F;
        kept = 0;
    }
    cap_close(B->work - w0); B->end = LONG_MAX;
    return kept;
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
