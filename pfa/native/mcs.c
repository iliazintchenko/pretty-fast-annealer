// Maximum common induced subgraph of G (n1 vertices) and H (n2): the largest injective map f from G into H with
// u ~ u' in G exactly when f(u) ~ f(u') in H, a clique of the modular product walked without building it.
// cnt[u n2 + v] counts the mapped pairs (a, b) in conflict with (u, v) (u = a, v = b, or a ~ u in G but b !~ v in H
// or the converse), so (u, v) may be added at 0 and swapped in for its one conflict at 1; an add or drop changes
// every row of G by one of two byte rows of H (n1 n2 counts). A mapped pair counts itself twice to stay out of
// the swap set. A pair with different vertex labels starts at MCS_OFF.
// G is read in the caller's n1 x n1 byte matrix, H (whose order may be far above G's) in the caller's neighbour
// lists, a row of H set from them where it is read.
// A step adds, of up to MCS_SAMPLE drawn addable pairs, the one leaving the largest bound: free vertices of G and H
// fall into classes by label and adjacency to the mapped vertices (a 64-bit key per mapped vertex XORed into its
// neighbours' hashes, starting from the hashed label), and the bound sums, over classes split by
// adjacency to u and to v, the smaller side (McSplit's bound, read one step ahead). Else it swaps a drawn pair for
// its one conflict, else drops a drawn mapped pair. A pair taken out may not re-enter for MCS_TABU steps plus a draw
// below the swap set's size, unless the result would beat the best; after MCS_STALL steps without a new best the
// walk empties and grows anew. A slice makes no step past the run's end (common.c's cap): each unit of counted work is
// checked first, and a refusal ends the slice where it stands. pfa_mcs_*().
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MCS_TABU 7
#define MCS_SAMPLE 16
#define MCS_STALL 4000
#define MCS_OFF 16384
#define MCS_BLOCK 16

typedef struct {
    int n1, n2, k, na, ns, nbest, nfu, nfv;
    const uint8_t *A1; const int64_t *hp; const int32_t *hi;   // G's matrix; H's neighbours of v: hi[hp[v] .. hp[v + 1])
    uint8_t *r0, *r1, *hrow;                                    // scratch rows of H (hrow zero between uses)
    int16_t *cnt;
    int *f, *g, *mu, *pos, *best, *addl, *swl, *fu, *fv, *cu, *cv, *tl, *tr;
    uint64_t *key, *h1, *h2, *hash;
    int64_t *tabu;
    uint64_t rng, work, step, last;
    WorkClock clock;
    long cend; int capped;   // the slice's end (cap_open); a step refused in this slice
} Mcs;

// `cost` more work fits under the slice's end; else the walk is capped
static int mcs_fits(Mcs *R, int64_t cost) {
    if (R->capped) return 0;
    if (!work_late(&R->clock, R->work) && cap_fits((long)R->work, (long)cost, R->cend)) return 1;
    R->capped = 1;
    return 0;
}

static void mcs_rows(Mcs *R, int a, int b, int s) {   // the counts changed by s (+1 add, -1 drop) for the pair (a, b)
    int n1 = R->n1, n2 = R->n2;
    uint64_t z = R->key[a];
    memset(R->r1, 1, n2); memset(R->r0, 0, n2);
    for (int64_t e = R->hp[b]; e < R->hp[b + 1]; e++) {
        int v = R->hi[e];
        R->r1[v] = 0; R->r0[v] = 1; R->h2[v] ^= z;
    }
    R->r1[b] = R->r0[b] = 1;
    const uint8_t *ga = R->A1 + (int64_t)a * n1;
    for (int u = 0; u < n1; u++) {
        int16_t *row = R->cnt + (int64_t)u * n2;
        if (u == a) {
            for (int v = 0; v < n2; v++) row[v] += (int16_t)s;
            row[b] += (int16_t)s;
            continue;
        }
        const uint8_t *r = ga[u] ? R->r1 : R->r0;
        if (s > 0) for (int v = 0; v < n2; v++) row[v] += r[v];
        else for (int v = 0; v < n2; v++) row[v] -= r[v];
    }
    for (int u = 0; u < n1; u++) if (ga[u]) R->h1[u] ^= z;
    R->work += (uint64_t)n1 * n2;
}

static void mcs_add(Mcs *R, int a, int b) {
    R->key[a] = split_next(&R->rng);
    mcs_rows(R, a, b, 1);
    R->f[a] = b; R->g[b] = a; R->pos[a] = R->k; R->mu[R->k++] = a;
}

static void mcs_drop(Mcs *R, int a) {
    mcs_rows(R, a, R->f[a], -1);
    int p = R->pos[a], last = R->mu[--R->k];
    R->mu[p] = last; R->pos[last] = p; R->pos[a] = -1; R->g[R->f[a]] = -1; R->f[a] = -1;
}

static void mcs_record(Mcs *R) {
    if (R->k > R->nbest) {
        R->nbest = R->k;
        for (int u = 0; u < R->n1; u++) R->best[u] = R->f[u];
        R->last = R->step;
    }
}

// Read the counts a block at a time, emitting only addable and swappable pairs in row order.
static void mcs_sets(Mcs *R) {
    int n = R->n1 * R->n2, na = 0, ns = 0;
    for (int i = 0; i < n; i += MCS_BLOCK) {
        unsigned mask = 0;
        for (int j = 0; j < MCS_BLOCK; j++) mask |= (unsigned)(R->cnt[i + j] <= 1) << j;
        for (; mask; mask &= mask - 1) {
            int q = i + __builtin_ctz(mask);
            if (R->cnt[q] == 0) R->addl[na++] = q;
            else R->swl[ns++] = q;
        }
    }
    R->na = na; R->ns = ns;
    R->work += n;
}

// The bound sums over classes in any order. Assign IDs on first sight, using its count buffer for linear probing.
static inline int mcs_id(Mcs *R, uint64_t h, int slots, int *count) {
    int p = ((uint64_t)(uint32_t)h * slots) >> 32;
    while (R->tl[p] >= 0 && R->hash[R->tl[p]] != h) if (++p == slots) p = 0;
    if (R->tl[p] < 0) { R->tl[p] = *count; R->hash[(*count)++] = h; }
    return R->tl[p];
}

static int mcs_classes(Mcs *R) {   // class ids of the free vertices (cu[u], cv[v]) by hash; returns their count
    int c = 0, slots = 2 * (R->n1 + R->n2 - 2 * R->k);
    memset(R->tl, -1, sizeof(int) * slots);
    R->nfu = R->nfv = 0;
    for (int u = 0; u < R->n1; u++) if (R->f[u] < 0) {
        R->fu[R->nfu++] = u;
        R->cu[u] = mcs_id(R, R->h1[u], slots, &c);
    }
    for (int v = 0; v < R->n2; v++) if (R->g[v] < 0) {
        R->fv[R->nfv++] = v;
        R->cv[v] = mcs_id(R, R->h2[v], slots, &c);
    }
    R->work += (uint64_t)(R->nfu + R->nfv) * 8;
    return c;
}

// H's row of v in hrow (on = 1), or hrow cleared again (on = 0)
static const uint8_t *mcs_hrow(Mcs *R, int v, int on) {
    for (int64_t e = R->hp[v]; e < R->hp[v + 1]; e++) R->hrow[R->hi[e]] = (uint8_t)on;
    return R->hrow;
}

static int mcs_bound(Mcs *R, int u, int v, int C) {   // the bound after adding (u, v): classes split by adjacency
    memset(R->tl, 0, sizeof(int) * 2 * C); memset(R->tr, 0, sizeof(int) * 2 * C);
    const uint8_t *gu = R->A1 + (int64_t)u * R->n1, *hv = mcs_hrow(R, v, 1);
    for (int i = 0; i < R->nfu; i++) { int x = R->fu[i]; if (x != u) R->tl[2 * R->cu[x] + gu[x]]++; }
    for (int i = 0; i < R->nfv; i++) { int y = R->fv[i]; if (y != v) R->tr[2 * R->cv[y] + hv[y]]++; }
    mcs_hrow(R, v, 0);
    int b = 0;
    for (int j = 0; j < 2 * C; j++) b += R->tl[j] < R->tr[j] ? R->tl[j] : R->tr[j];
    R->work += (uint64_t)(R->nfu + R->nfv + 2 * C);
    return b;
}

// A1: G's n1 x n1 0/1 matrix; hp, hi: H's neighbour lists; both read in place while the walk lives
void *pfa_mcs_new(int n1, int n2, const uint8_t *A1, const int64_t *hp, const int32_t *hi, const int32_t *l1,
                  const int32_t *l2, uint64_t seed) {
    Mcs *R = calloc(1, sizeof(Mcs));
    int64_t P = (int64_t)n1 * n2;
    R->n1 = n1; R->n2 = n2; R->rng = seed;
    R->A1 = A1; R->hp = hp; R->hi = hi;
    R->r0 = malloc(n2); R->r1 = malloc(n2); R->hrow = calloc(n2, 1);
    R->cnt = malloc(sizeof(int16_t) * (P + MCS_BLOCK - 1));
    for (int64_t i = P; i < P + MCS_BLOCK - 1; i++) R->cnt[i] = MCS_OFF;
    for (int u = 0; u < n1; u++)
        for (int v = 0; v < n2; v++) R->cnt[(int64_t)u * n2 + v] = l1[u] == l2[v] ? 0 : MCS_OFF;
    R->f = malloc(sizeof(int) * n1); R->g = malloc(sizeof(int) * n2); R->mu = malloc(sizeof(int) * n1);
    R->pos = malloc(sizeof(int) * n1); R->best = malloc(sizeof(int) * n1);
    R->addl = malloc(sizeof(int) * P); R->swl = malloc(sizeof(int) * P);
    R->fu = malloc(sizeof(int) * n1); R->fv = malloc(sizeof(int) * n2);
    R->cu = malloc(sizeof(int) * n1); R->cv = malloc(sizeof(int) * n2);
    R->tl = malloc(sizeof(int) * 2 * (n1 + n2)); R->tr = malloc(sizeof(int) * 2 * (n1 + n2));
    R->key = calloc(n1, sizeof(uint64_t)); R->h1 = malloc(sizeof(uint64_t) * n1); R->h2 = malloc(sizeof(uint64_t) * n2);
    // Spread consecutive labels across the low 32 bits used for probing, without drawing from the walk.
    for (int u = 0; u < n1; u++) R->h1[u] = l1[u] * 0x9e3779b97f4a7c15ULL;
    for (int v = 0; v < n2; v++) R->h2[v] = l2[v] * 0x9e3779b97f4a7c15ULL;
    R->hash = malloc(sizeof(uint64_t) * (n1 + n2));
    R->tabu = calloc(P, sizeof(int64_t));
    for (int u = 0; u < n1; u++) { R->f[u] = R->best[u] = -1; R->pos[u] = -1; }
    for (int v = 0; v < n2; v++) R->g[v] = -1;
    return R;
}

void pfa_mcs_free(void *p) {
    Mcs *R = p;
    free(R->r0); free(R->r1); free(R->hrow); free(R->cnt); free(R->f); free(R->g);
    free(R->mu); free(R->pos); free(R->best); free(R->addl); free(R->swl); free(R->fu); free(R->fv); free(R->cu);
    free(R->cv); free(R->tl); free(R->tr); free(R->key); free(R->h1); free(R->h2); free(R->hash); free(R->tabu);
    free(R);
}

int64_t pfa_mcs_work(void *p) { return (int64_t)((Mcs *)p)->work; }
void pfa_mcs_deadline(void *p, double end) { ((Mcs *)p)->clock.end = end; }

// steps until `left` more work is counted (cells of the counts read or changed), none past the run's end (common.c's
// cap: once refused, the slice ends); returns n1 less the best size
int64_t pfa_mcs_slice(void *p, int64_t left) {
    Mcs *R = p;
    int n2 = R->n2;
    int64_t P = (int64_t)R->n1 * n2;
    uint64_t end = R->work + (uint64_t)left, w0 = R->work;
    R->cend = cap_open((long)R->work); R->capped = 0;
    while (R->work < end && !R->capped) {
        R->step++;
        if (R->step - R->last > MCS_STALL) {
            while (R->k > 0 && mcs_fits(R, P)) mcs_drop(R, R->mu[R->k - 1]);
            if (R->capped) break;
            R->last = R->step;
        }
        if (!mcs_fits(R, P)) break;
        mcs_sets(R);
        int64_t st = (int64_t)R->step;
        int na = R->na, ns = R->ns, pick = -1, pb = -1;
        if (na > 0) {
            if (!mcs_fits(R, (int64_t)(R->n1 + n2 - 2 * R->k) * 8)) break;
            int C = mcs_classes(R);
            int draws = na <= MCS_SAMPLE ? na : MCS_SAMPLE, o = (int)(split_next(&R->rng) % (uint64_t)na);
            for (int d = 0; d < draws; d++) {
                int q = na <= MCS_SAMPLE ? R->addl[(o + d) % na] : R->addl[split_next(&R->rng) % (uint64_t)na];
                if (R->tabu[q] > st && R->k + 1 <= R->nbest) continue;
                if (!mcs_fits(R, (int64_t)(R->n1 + n2 - 2 * R->k) + 2 * C)) break;
                int b = mcs_bound(R, q / n2, q % n2, C);
                if (b > pb) { pb = b; pick = q; }
            }
            if (R->capped) break;
        }
        if (pick >= 0) { if (!mcs_fits(R, P)) break; mcs_add(R, pick / n2, pick % n2); mcs_record(R); continue; }
        int64_t tt = MCS_TABU + (ns > 0 ? (int64_t)(split_next(&R->rng) % (uint64_t)ns) : 0);
        int sq = -1;
        int draws = ns <= MCS_SAMPLE ? ns : MCS_SAMPLE, o = ns > 0 ? (int)(split_next(&R->rng) % (uint64_t)ns) : 0;
        for (int d = 0; d < draws && sq < 0; d++) {
            int q = ns <= MCS_SAMPLE ? R->swl[(o + d) % ns] : R->swl[split_next(&R->rng) % (uint64_t)ns];
            if (R->tabu[q] <= st) sq = q;
        }
        if (sq >= 0) {   // the one mapped pair in conflict leaves, (u, v) enters
            if (!mcs_fits(R, R->k + 2 * P)) break;
            int u = sq / n2, v = sq % n2, out = -1;
            const uint8_t *gu = R->A1 + (int64_t)u * R->n1, *hv = mcs_hrow(R, v, 1);
            for (int i = 0; i < R->k && out < 0; i++) {
                int a = R->mu[i], b = R->f[a];
                if (a == u || b == v || gu[a] != hv[b]) out = a;
            }
            mcs_hrow(R, v, 0);
            R->work += R->k;
            R->tabu[(int64_t)out * n2 + R->f[out]] = st + tt;
            mcs_drop(R, out); mcs_add(R, u, v);
            mcs_record(R);
            continue;
        }
        if (R->k > 0) {
            int a = R->mu[split_next(&R->rng) % (uint64_t)R->k];
            if (!mcs_fits(R, P)) break;
            R->tabu[(int64_t)a * n2 + R->f[a]] = st + tt;
            mcs_drop(R, a);
        } else R->last = R->step;   // nothing addable from the empty map (labels apart): the walk waits
    }
    cap_close((long)(R->work - w0));
    return (int64_t)R->n1 - R->nbest;
}

// the best map: x[u] = f(u), -1 when unmapped
int64_t pfa_mcs_best(void *p, int32_t *x) {
    Mcs *R = p;
    for (int u = 0; u < R->n1; u++) x[u] = R->best[u];
    return (int64_t)R->n1 - R->nbest;
}

// moves the walk to the map x (a common induced subgraph); returns 1
int pfa_mcs_take(void *p, const int32_t *x, int64_t e) {
    Mcs *R = p;
    (void)e;
    while (R->k > 0) mcs_drop(R, R->mu[R->k - 1]);
    for (int u = 0; u < R->n1; u++) if (x[u] >= 0) mcs_add(R, u, x[u]);
    mcs_record(R);
    R->last = R->step;
    return 1;
}

void pfa_mcs_books(void *p, int64_t *b) {
    Mcs *R = p;
    b[0] = (int64_t)R->step; b[1] = R->nbest; b[2] = (int64_t)R->work;
}
