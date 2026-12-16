// Breakout local search on sparse spins (included by pfa.c), an import of BLS: U. Benlic, J.-K. Hao, "Breakout local
// search for the max-cut problem", Eng. Appl. AI 26(3) 1162-1173, 2013 (Algorithms 1-3, Table 1), for real couplings
// stored by row as the sparse spin kernel holds them. One walk, continued call after call:
//   - a descent flips the spin of the largest gain (-dE) while one is positive, tabu or not;
//   - at its local optimum a lower energy than the walk's lowest is kept; the perturbation's length L grows by one
//     when the descent came back to the local optimum it left (same energy and signs), else is L0; then L moves: with
//     P = max(exp(-w / BRK_T), BRK_P0), w the local optima since the walk's lowest, the best eligible spin (not tabu,
//     or tabu with a flip that beats the lowest) with probability P BRK_Q, the best spin of each sign that is not
//     tabu with P (1 - BRK_Q), both flipped as one move, a random spin otherwise; after BRK_T local optima without a
//     new lowest, random moves;
//   - every flip makes its spin tabu for a tenure drawn in [3, max(3, n / 10)] moves.
// The spins fall in three queues by gain: one for each sign, and one of the tabu spins met at the top of their sign's
// queue while a perturbation move is chosen, which a ring of expiries returns when their tenure ends (bls2's). With
// couplings and fields all whole multiples of a power of two 2^-p (p <= BRK_FINE; gains then whole multiples of
// 2^(1-p)) and gains within BRK_BINS such steps either side of 0, a queue is bls2's buckets: a list per gain, the last
// in first; else a max tree of fan-out 8 over float keys (the gains themselves in double), ties
// to the first equal entry of each group from a drawn offset.
#define BRK_T 1000      // local optima without a new lowest before random moves; Formula (2)'s T
#define BRK_P0 0.8      // the least probability of a directed perturbation
#define BRK_Q 0.5       // the share of a directed perturbation's single moves
#define BRK_BINS (1L << 20)   // the most buckets a queue takes, either side of 0
#define BRK_FINE 8      // the finest step of the buckets' couplings and fields, 2^-BRK_FINE

typedef struct { double g; union { float key; int bin; }; signed char s; unsigned char tree; unsigned char pad[2]; } BrkRec;
typedef struct { int top; float *w[SUMS_LEVELS]; } BrkMax;   // w[1 .. top]: the maxima of level 1 up

static void brk_max_new(BrkMax *t, long n) {
    long cnt = (n + 7) & ~7L;
    t->top = 0;
    while (cnt > 8) {
        cnt = ((cnt >> 3) + 7) & ~7L;
        t->w[++t->top] = malloc(sizeof(float) * cnt);
    }
}
static void brk_max_free(BrkMax *t) { for (int l = 1; l <= t->top; l++) free(t->w[l]); }
static inline float brk_hi(float a, float b) { return a > b ? a : b; }
static inline float brk_max8(const float *w) {
    return brk_hi(brk_hi(brk_hi(w[0], w[1]), brk_hi(w[2], w[3])), brk_hi(brk_hi(w[4], w[5]), brk_hi(w[6], w[7])));
}
// The largest key of tree k among the 8 records from r.
static inline float brk_rec8(const BrkRec *r, int k) {
    float m[8];
    for (int i = 0; i < 8; i++) m[i] = r[i].tree == k ? r[i].key : -HUGE_VALF;
    return brk_max8(m);
}
// Group c of level l of tree k (records at level 0): its largest entry.
static inline float brk_group(const BrkMax *t, const BrkRec *rec, int k, int l, long c) {
    return l == 1 ? brk_rec8(rec + 8 * c, k) : brk_max8(t->w[l - 1] + 8 * c);
}
// The record of j entered tree k at key v (a rise): the maxima above it lifted up to the first that holds as much.
static inline void brk_rise(BrkMax *t, long j, float v) {
    for (int l = 1; l <= t->top; l++) {
        j >>= 3;
        if (t->w[l][j] >= v) return;
        t->w[l][j] = v;
    }
}
// The record of j left tree k, or its key fell, from old: the maxima above it that were old recomputed, up to the
// first that does not change.
static inline void brk_fall(BrkMax *t, const BrkRec *rec, int k, long j, float old) {
    for (int l = 1; l <= t->top; l++) {
        j >>= 3;
        if (t->w[l][j] > old) return;
        const float m = brk_group(t, rec, k, l, j);
        if (m == t->w[l][j]) return;
        t->w[l][j] = m;
    }
}
// The 8 entries from w equal to v as bits.
static inline unsigned brk_eq8(const float *w, float v) {
    unsigned b = 0;
    for (int i = 0; i < 8; i++) b |= (unsigned)(w[i] == v) << i;
    return b;
}
static inline uint64_t brk_next(uint64_t *r) {
    uint64_t x = *r;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *r = x;
    return x * 2685821657736338717ULL;
}

typedef struct {
    int n, L0, L, tmax, R, strong, kind;   // kind: the perturbation's, 0 best eligible, 1 best of each sign, 2 random
    const int64_t *ptr; const int *idx; const double *val; const double *h;
    BrkRec *rec;        // per spin (padded with records of no tree to whole groups of 8)
    float *best; long long *H; uint64_t *zob;   // H: the last move of a spin's tenure
    BrkMax tr[3];       // the queues by sign (0: -1, 1: +1), and of the tabu spins taken out of them (2), as trees
    long off;           // buckets: gain g in bucket g / step + off of head[k], 0 .. 2 off (0: trees)
    double step;        // buckets: the gains' step, 2^(1-p)
    int *head[3], *bn, *bp; long maxg[3];   // each bucket's last in, the lists, a bound on the highest nonempty
    int *rhead, *rnxt, *rprv;
    long long it, omega;
    long pert;          // perturbation moves left (0: descending)
    double E, low, Ep, tol;
    uint64_t hash, hashp, rng;
} Brk;

static inline void bk_in(Brk *b, int j) {
    const int k = b->rec[j].tree, x = b->rec[j].bin;
    b->bp[j] = -1; b->bn[j] = b->head[k][x];
    if (b->head[k][x] >= 0) b->bp[b->head[k][x]] = j;
    b->head[k][x] = j;
    if (x > b->maxg[k]) b->maxg[k] = x;
}
static inline void bk_out(Brk *b, int j) {
    const int k = b->rec[j].tree, x = b->rec[j].bin;
    if (b->bp[j] >= 0) b->bn[b->bp[j]] = b->bn[j]; else b->head[k][x] = b->bn[j];
    if (b->bn[j] >= 0) b->bp[b->bn[j]] = b->bp[j];
}
static inline long bk_top(Brk *b, int k) {
    while (b->maxg[k] >= 0 && b->head[k][b->maxg[k]] < 0) b->maxg[k]--;
    return b->maxg[k];
}
// Queue k's largest gain (as a float key; -inf if it is empty).
static inline float brk_root(Brk *b, int k) {
    if (b->off) { const long x = bk_top(b, k); return x < 0 ? -HUGE_VALF : (float)(b->step * (double)(x - b->off)); }
    const BrkMax *t = &b->tr[k];
    return t->top ? brk_max8(t->w[t->top]) : brk_rec8(b->rec, k);
}
// A spin of queue k of the largest gain (-1 if it is empty); a tree's: down from the top, in each group the first equal
// entry from an offset drawn for the level (three bits of one draw each).
static long brk_arg(Brk *b, int k) {
    if (b->off) { const long x = bk_top(b, k); return x < 0 ? -1 : b->head[k][x]; }
    const BrkMax *t = &b->tr[k];
    const float v = brk_root(b, k);
    if (v == -HUGE_VALF) return -1;
    const uint64_t r = brk_next(&b->rng);
    long c = 0;
    for (int l = t->top; l >= 0; l--) {
        unsigned m;
        if (l) m = brk_eq8(t->w[l] + 8 * c, v);
        else {
            m = 0;
            for (int i = 0; i < 8; i++) m |= (unsigned)(b->rec[8 * c + i].tree == k && b->rec[8 * c + i].key == v) << i;
        }
        const int off = (int)(r >> (3 * l + 1)) & 7;
        const unsigned rot = ((m >> off) | (m << (8 - off))) & 0xFF;
        c = 8 * c + ((__builtin_ctz(rot) + off) & 7);
    }
    return c;
}
// Spin j to queue k (from its own); its gain as it stands.
static inline void brk_move(Brk *b, long j, int k) {
    if (b->off) { bk_out(b, (int)j); b->rec[j].tree = (unsigned char)k; bk_in(b, (int)j); return; }
    const int from = b->rec[j].tree;
    b->rec[j].tree = (unsigned char)k;
    brk_fall(&b->tr[from], b->rec, from, j, b->rec[j].key);
    brk_rise(&b->tr[k], j, b->rec[j].key);
}
// Spin j's gain to g, in its queue.
static inline void brk_key(Brk *b, long j, double g) {
    BrkRec *r = b->rec + j;
    if (b->off) { bk_out(b, (int)j); r->g = g; r->bin = (int)(lrint(g / b->step) + b->off); bk_in(b, (int)j); return; }
    const float old = r->key, v = (float)g;
    r->g = g; r->key = v;
    if (v >= old) brk_rise(&b->tr[r->tree], j, v);
    else brk_fall(&b->tr[r->tree], b->rec, r->tree, j, old);
}

// Spin i flipped: the energy, the gains of i and its neighbours, the hash; i in its new sign's tree (out of the
// tabu tree and the ring), tabu for a drawn tenure.
static void brk_flip(Brk *b, int i) {
    BrkRec *ri = b->rec + i;
    if (ri->tree == 2) {
        if (b->rprv[i] >= 0) b->rnxt[b->rprv[i]] = b->rnxt[i]; else b->rhead[(b->H[i] + 1) % b->R] = b->rnxt[i];
        if (b->rnxt[i] >= 0) b->rprv[b->rnxt[i]] = b->rprv[i];
    }
    const double gi = ri->g, f = -4.0 * (double)ri->s;
    b->E -= gi; b->hash ^= b->zob[i];
    if (b->off) {
        bk_out(b, i);
        ri->s = (signed char)-ri->s; ri->g = -gi; ri->bin = (int)(2 * b->off - ri->bin); ri->tree = (unsigned char)(ri->s > 0);
        bk_in(b, i);
    } else {
        const int from = ri->tree;
        ri->tree = 3;   // out of every tree while it changes
        brk_fall(&b->tr[from], b->rec, from, i, ri->key);
        ri->s = (signed char)-ri->s; ri->g = -gi; ri->key = (float)-gi; ri->tree = (unsigned char)(ri->s > 0);
        brk_rise(&b->tr[ri->tree], i, ri->key);
    }
    for (int64_t e = b->ptr[i]; e < b->ptr[i + 1]; e++) {
        const int j = b->idx[e];
        if (j == i) continue;
        brk_key(b, j, b->rec[j].g + f * (double)b->rec[j].s * b->val[e]);
    }
    b->H[i] = b->it + 3 + (long long)((brk_next(&b->rng) >> 32) % (uint64_t)(b->tmax - 2));
}
// The next move: the spins whose tenure has ended back in their sign's tree.
static void brk_advance(Brk *b) {
    b->it++;
    const int r = (int)(b->it % b->R);
    for (int v = b->rhead[r]; v >= 0; v = b->rnxt[v]) brk_move(b, v, b->rec[v].s > 0);
    b->rhead[r] = -1;
}
// The spin of the largest gain of sign tree k that is not tabu (-1: none): the tabu ones met at its top go to the
// tabu tree and the ring until their tenure ends.
static int brk_free(Brk *b, int k) {
    for (;;) {
        const long v = brk_arg(b, k);
        if (v < 0 || b->H[v] < b->it) return (int)v;
        brk_move(b, v, 2);
        const int r = (int)((b->H[v] + 1) % b->R);
        b->rprv[v] = -1; b->rnxt[v] = b->rhead[r];
        if (b->rhead[r] >= 0) b->rprv[b->rhead[r]] = (int)v;
        b->rhead[r] = (int)v;
    }
}
// The walk from state s0 at energy E0, its lowest E0: gains, trees, no tabu, L0.
static void brk_start(Brk *b, const float *s0, double E0) {
    const int n = b->n;
    b->hash = 0;
    for (int v = 0; v < n; v++) b->rec[v].s = s0[v] > 0.0f ? 1 : -1;
    for (int v = 0; v < n; v++) {
        double f = b->h[v];
        for (int64_t e = b->ptr[v]; e < b->ptr[v + 1]; e++)
            if (b->idx[e] != v) f += b->val[e] * (double)b->rec[b->idx[e]].s;
        BrkRec *r = b->rec + v;
        r->g = 2.0 * (double)r->s * f; r->tree = (unsigned char)(r->s > 0);
        if (b->off) r->bin = (int)(lrint(r->g / b->step) + b->off); else r->key = (float)r->g;
        b->H[v] = -1;
        if (r->s > 0) b->hash ^= b->zob[v];
    }
    if (b->off) {
        for (int k = 0; k < 3; k++) { for (long x = 0; x <= 2 * b->off; x++) b->head[k][x] = -1; b->maxg[k] = -1; }
        for (int v = 0; v < n; v++) bk_in(b, v);
    } else for (int k = 0; k < 3; k++) {   // the maxima, level by level
        BrkMax *t = &b->tr[k];
        long cnt = (n + 7) & ~7L;
        for (int l = 1; l <= t->top; l++) {
            const long lo = cnt;
            cnt = ((cnt >> 3) + 7) & ~7L;
            for (long c = 0; c < cnt; c++) t->w[l][c] = 8 * c < lo ? brk_group(t, b->rec, k, l, c) : -HUGE_VALF;
        }
    }
    for (int r = 0; r < b->R; r++) b->rhead[r] = -1;
    for (int v = 0; v < n; v++) b->best[v] = (float)b->rec[v].s;
    b->E = b->low = E0; b->Ep = HUGE_VAL; b->hashp = b->hash ^ 1;
    b->L = b->L0; b->omega = 0; b->strong = 0; b->pert = 0; b->kind = 0;
}

// fields h, couplings by row (ptr, idx, val) as pfa_anneal_sparse_spin's, kept by reference: the caller keeps them.
// s0, E0: the walk's first state and its energy (its lowest then: a first descent's optimum below it is kept).
void *pfa_breakout_open(const int64_t *ptr, const int *idx, const double *val, const double *h, int n, const float *s0,
                        double E0, uint64_t seed) {
    Brk *b = calloc(1, sizeof(Brk));
    const long cnt = (n + 7) & ~7L;
    b->n = n; b->ptr = ptr; b->idx = idx; b->val = val; b->h = h;
    b->L0 = (int)lround(0.01 * n); if (b->L0 < 1) b->L0 = 1;
    b->tmax = n / 10 < 3 ? 3 : n / 10; b->R = b->tmax + 2;
    b->rec = malloc(sizeof(BrkRec) * cnt);
    for (long v = n; v < cnt; v++) b->rec[v] = (BrkRec){0.0, -HUGE_VALF, 1, 3, {0, 0}};
    b->best = malloc(sizeof(float) * n); b->H = malloc(sizeof(long long) * n); b->zob = malloc(sizeof(uint64_t) * n);
    b->rhead = malloc(sizeof(int) * b->R); b->rnxt = malloc(sizeof(int) * n); b->rprv = malloc(sizeof(int) * n);
    b->rng = seed | 1;
    for (int v = 0; v < n; v++) b->zob[v] = brk_next(&b->rng);
    double wmax = 0.0;
    for (int v = 0; v < n; v++) {
        double w = fabs(h[v]);
        for (int64_t e = ptr[v]; e < ptr[v + 1]; e++) w += fabs(val[e]);
        if (w > wmax) wmax = w;
    }
    b->tol = 1e-12 * wmax;   // a gain this small is none (the rounding of the gains kept up to date)
    int p = 0, whole = 0;   // the least p with every coupling and field a whole multiple of 2^-p
    for (; p <= BRK_FINE && !whole && ldexp(wmax, p) < (double)BRK_BINS; p++) {
        whole = 1;
        for (int v = 0; v < n && whole; v++) {
            whole = ldexp(h[v], p) == rint(ldexp(h[v], p));
            for (int64_t e = ptr[v]; e < ptr[v + 1] && whole; e++) whole = ldexp(val[e], p) == rint(ldexp(val[e], p));
        }
    }
    if (whole) {   // |gain| / step <= wmax 2^p
        b->step = ldexp(2.0, 1 - p); b->off = (long)ldexp(wmax, p - 1) + 1;
        for (int k = 0; k < 3; k++) b->head[k] = malloc(sizeof(int) * (2 * b->off + 1));
        b->bn = malloc(sizeof(int) * n); b->bp = malloc(sizeof(int) * n);
    } else for (int k = 0; k < 3; k++) brk_max_new(&b->tr[k], n);
    brk_start(b, s0, E0);
    return b;
}
void pfa_breakout_close(void *p) {
    Brk *b = p;
    free(b->rec); free(b->best); free(b->H); free(b->zob); free(b->rhead); free(b->rnxt); free(b->rprv);
    if (b->off) { for (int k = 0; k < 3; k++) free(b->head[k]); free(b->bn); free(b->bp); }
    else for (int k = 0; k < 3; k++) brk_max_free(&b->tr[k]);
    free(b);
}
// The walk moved to s0 at energy E0, its lowest then (a take of the run's best).
void pfa_breakout_take(void *p, const float *s0, double E0) { brk_start((Brk *)p, s0, E0); }

// The spin of the largest gain of the three queues (ties between them to the first), -1 if they are empty.
static int brk_top(Brk *b) {
    int at = 0;
    float v = brk_root(b, 0);
    for (int k = 1; k < 3; k++) {
        const float m = brk_root(b, k);
        if (m > v) { v = m; at = k; }
    }
    return (int)brk_arg(b, at);
}
// The best eligible spin: the largest gain of the spins not tabu (ties between the signs to a draw), or of the tabu
// tree where that flip beats the walk's lowest and every gain not tabu, or where every spin is tabu.
static int brk_eligible(Brk *b) {
    const int u = brk_free(b, 0), v = brk_free(b, 1);
    const BrkRec *r = b->rec;
    int f = u < 0 ? v : v < 0 ? u : r[u].g > r[v].g ? u : r[v].g > r[u].g ? v : (brk_next(&b->rng) >> 63) ? u : v;
    const long t = brk_arg(b, 2);
    if (t >= 0 && (f < 0 || (b->E - r[t].g < b->low - b->tol && r[t].g > r[f].g))) f = (int)t;
    return f;
}

// The walk continued for `flips` flips (a move of each sign makes two: with one flip left, the best eligible spin's
// in its place). Returns the flips made; *low gets the walk's lowest, and where this call lowered it, out its state.
long pfa_breakout(void *p, long flips, double *low, float *out) {
    Brk *b = p;
    const double low0 = b->low;
    long made = 0;
    while (made < flips) {
        if (b->pert > 0) {   // a perturbation move
            if (b->kind == 0 || (b->kind == 1 && made + 1 == flips)) { brk_flip(b, brk_eligible(b)); made++; }
            else if (b->kind == 1) {
                const int u = brk_free(b, 0), v = brk_free(b, 1);
                if (u >= 0) { brk_flip(b, u); made++; }
                if (v >= 0) { brk_flip(b, v); made++; }
                if (u < 0 && v < 0) { brk_flip(b, brk_eligible(b)); made++; }
            } else { brk_flip(b, (int)((brk_next(&b->rng) >> 11) % (uint64_t)b->n)); made++; }
            brk_advance(b);
            b->pert--;
            continue;
        }
        const int d = brk_top(b);
        if (b->rec[d].g > b->tol) {   // a descent move
            brk_flip(b, d);
            brk_advance(b);
            made++;
            continue;
        }
        // a local optimum
        if (b->E < b->low - b->tol) {
            b->low = b->E; b->omega = 0;
            for (int v = 0; v < b->n; v++) b->best[v] = (float)b->rec[v].s;
        } else b->omega++;
        if (b->omega > BRK_T) { b->omega = 0; b->strong = 1; }
        b->L = b->hash == b->hashp && fabs(b->E - b->Ep) <= b->tol ? b->L + 1 : b->L0;
        b->hashp = b->hash; b->Ep = b->E;
        if (b->strong) { b->kind = 2; b->strong = 0; }
        else {
            double P = exp(-(double)b->omega / BRK_T);
            if (P < BRK_P0) P = BRK_P0;
            const double r = (double)(brk_next(&b->rng) >> 11) * 0x1p-53;
            b->kind = r < P * BRK_Q ? 0 : r < P ? 1 : 2;
        }
        b->pert = b->L;
    }
    *low = b->low;
    if (b->low < low0) __builtin_memcpy(out, b->best, sizeof(float) * b->n);
    return made;
}
