// The loop on the job shop: Peng, Lu and Cheng's path relinking (TS/PR) over a pool of schedules. A restart walks the
// path from one member toward another (adjacent inverted pairs bubbled toward the other's order, each swap passed
// through an O(1) acyclicity test), searches points on it briefly and the last of them long with the tabu search of
// shop.c, and offers the result to the pool, which drops its worst member by makespan for it unless it repeats a
// member. The budget is the number of restarts.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// The arc distance of two machine orders: job pairs ordered differently, summed over machines. posB: work of n*m.
static long shop_inversions(int *v, int *tmp, int lo, int hi) {   // of v[lo..hi), v sorted in place
    if (hi - lo < 2) return 0;
    int mid = (lo + hi) / 2;
    long d = shop_inversions(v, tmp, lo, mid) + shop_inversions(v, tmp, mid, hi);
    int i = lo, j = mid, k = lo;
    while (i < mid && j < hi) { if (v[i] <= v[j]) tmp[k++] = v[i++]; else { d += mid - i; tmp[k++] = v[j++]; } }
    while (i < mid) tmp[k++] = v[i++];
    while (j < hi) tmp[k++] = v[j++];
    memcpy(v + lo, tmp + lo, sizeof(int) * (hi - lo));
    return d;
}
static long shop_arc_dist(int n, int m, const int *A, const int *B, int *work, uint64_t *count) {   // work: 3n ints
    int *posB = work, *v = work + n, *tmp = work + 2 * n;
    long d = 0;
    *count += (uint64_t)n * m;
    for (int k = 0; k < m; k++) {
        const int *a = A + k * n, *b = B + k * n;
        for (int p = 0; p < n; p++) posB[b[p]] = p;
        for (int p = 0; p < n; p++) v[p] = posB[a[p]];
        d += shop_inversions(v, tmp, 0, n);
    }
    return d;
}

// One relink step toward B: an adjacent pair of A's order inverted relative to B, drawn at random among those whose
// swap the O(1) test allows (u before v adjacent on the machine; a cycle would need a path JS(u) -> ... -> JP(v), which
// forces r_JP(v) >= r_JS(u) + p_JS(u)); heads are recomputed after. Returns 0 when no admissible inverted pair is left.
static int shop_relink_step(Shop *S, const int *B, int *posB, uint64_t *rng) {
    const int n = S->n, m = S->m;
    *S->work += (uint64_t)n * m;   // the scan for the inverted pairs
    int cand_k = -1, cand_p = -1, seen = 0;
    for (int k = 0; k < m; k++) {
        const int *b = B + k * n, *a = S->seq + k * n;
        for (int p = 0; p < n; p++) posB[b[p]] = p;
        for (int p = 0; p + 1 < n; p++) {
            if (posB[a[p]] <= posB[a[p + 1]]) continue;
            int u = S->opof[k * n + a[p]], v = S->opof[k * n + a[p + 1]], js = shop_js(S, u), jp = shop_jp(S, v);
            if (!(js < 0 || jp < 0 || S->r[jp] < S->r[js] + S->dur[js])) continue;
            if ((int)((shop_rng(rng) >> 33) % (uint64_t)++seen) == 0) { cand_k = k; cand_p = p; }
        }
    }
    if (seen == 0) return 0;
    int *a = S->seq + cand_k * n, t = a[cand_p]; a[cand_p] = a[cand_p + 1]; a[cand_p + 1] = t;
    shop_reindex(S, cand_k, cand_p > 0 ? cand_p - 1 : 0, cand_p + 2 < n ? cand_p + 2 : n - 1);
    if (!shop_eval(S)) return -1;   // the test is sufficient: cannot happen
    return 1;
}

// The pool: P members of n*m ints, their makespans (INT_MAX where empty), the distance matrix dm (P*P longs). A
// newcomer that repeats a member is refused; while the pool fills it takes the next slot, then the place of the member
// of the largest makespan when it is lower.
static int shop_pool_offer_worst(int P, int N, int n, int m, int *pool, int *pcost, long *dm, const int *t, int c, int *work, uint64_t *count) {
    int filled = 0, worst = -1;
    for (int i = 0; i < P; i++) filled += pcost[i] < 0x7fffffff;
    for (int i = 0; i < filled; i++) if (shop_arc_dist(n, m, t, pool + (long)i * N, work, count) == 0) return 0;
    if (filled < P) worst = filled;
    else { worst = 0; for (int i = 1; i < P; i++) if (pcost[i] > pcost[worst]) worst = i; if (c >= pcost[worst]) return 0; }
    pcost[worst] = c; memcpy(pool + (long)worst * N, t, sizeof(int) * N);
    for (int i = 0; i < P; i++) dm[worst * P + i] = dm[i * P + worst] = i == worst ? 0 : shop_arc_dist(n, m, t, pool + (long)i * N, work, count);
    return 1;
}

// The restart as a machine (ShopRelink) that stops when its clock reaches a count and goes on from there: between two
// iterations of a search, between two steps of the path, or before a restart. Everything a restart holds is kept (the
// path's schedule and members, its counters, the search in progress, the generator), so where it is stopped changes
// nothing it does: the cut relink. Its clock counts the heads and tails its searches compute and the operations it
// scans (a Giffler-Thompson draw, a relink step, an arc distance).
//
// A restart: until the pool holds P members, a search from a Giffler-Thompson start (the first member the best of the
// non-delay draws, the others a random choice, for the pool's spread). Then TS/PR's (Peng, Lu and Cheng): two members
// drawn uniformly, the path from A toward B walked with a point taken every beta = max(d/10, 2) steps from distance
// alpha = max(d/5, 1) until within alpha of B, a tabu search of a 25th of `cutoff` (at least 50) non-improving
// iterations from each point, then one of `cutoff` (from the last point's best when that search lowered the
// restart's best, else from where it ended; from A when the path held no point), the result offered to the pool.
struct ShopRelink {
    int n, m, N, P; const int *mach, *dur; long cutoff;
    int *pool, *pcost; long *dm;                 // the pool: the caller's, persistent
    int *t, *best, *work, *A, *B;                // the restart's schedule, a search's best, scratch, the path's two members
    uint64_t rng, clock;                         // the generator; the work counted
    long st[4], tst[8];                          // restarts, tabu iterations, relink steps, offers taken; a search's counts
    int phase;                                   // what the restart does next (RL_*)
    ShopSearch *X; Shop *S;                      // the search in progress; the schedule walked along the path
    long d, alpha, beta, walked, s2, si; int bestc;
};
enum { RL_START, RL_LONG, RL_ALPHA, RL_POINT, RL_SHORT, RL_BETA, RL_FINAL };
typedef struct ShopRelink ShopRelink;

ShopRelink *pfa_shop_relink_new(int n, int m, const int *mach, const int *dur, long cutoff, int P, int *pool, int *pcost, long *dm) {
    ShopRelink *R = calloc(1, sizeof(ShopRelink));
    const int N = n * m;
    R->n = n; R->m = m; R->N = N; R->P = P; R->mach = mach; R->dur = dur; R->cutoff = cutoff; R->pool = pool; R->pcost = pcost; R->dm = dm;
    R->t = malloc(sizeof(int) * N); R->best = malloc(sizeof(int) * N); R->work = malloc(sizeof(int) * (N > 3 * n ? N : 3 * n));
    R->A = malloc(sizeof(int) * N); R->B = malloc(sizeof(int) * N);
    R->phase = RL_START;
    return R;
}
void pfa_shop_relink_seed(ShopRelink *R, uint64_t seed) { R->rng = shop_seed(seed); }   // the generator, as pfa_shop_loop's seed sets it
uint64_t pfa_shop_relink_work(const ShopRelink *R) { return R->clock; }
int pfa_shop_relink_busy(const ShopRelink *R) { return R->phase != RL_START; }   // a restart is in progress
void pfa_shop_relink_stats(const ShopRelink *R, long *out) { memcpy(out, R->st, sizeof(R->st)); }
void pfa_shop_relink_free(ShopRelink *R) {
    if (R->X) shop_search_end(R->X, -1, NULL);
    if (R->S) shop_free(R->S);
    free(R->t); free(R->best); free(R->work); free(R->A); free(R->B); free(R);
}

static ShopSearch *rl_search(ShopRelink *R, long cutoff) {
    ShopSearch *X = shop_search_new(R->n, R->m, R->mach, R->dur, R->t, 0x7fffffffffffL, cutoff, 0.0, shop_rng(&R->rng), R->best, &R->clock);
    if (!X) abort();   // a restart's schedule is acyclic by construction
    return X;
}

// Restarts until `restarts` of them have ended in this call or the clock reaches `until` (then stopped where it is, to
// go on at the next call). Returns the restarts that ended.
long pfa_shop_relink_run(ShopRelink *R, long restarts, uint64_t until) {
    const int n = R->n, m = R->m, N = R->N, P = R->P;
    long ended = 0;
    while (ended < restarts) {
        if (R->clock >= until) return ended;
        switch (R->phase) {
        case RL_START: {
            int filled = 0;
            for (int i = 0; i < P; i++) filled += R->pcost[i] < 0x7fffffff;
            if (filled < P) {   // the pool fills first
                if (filled == 0) { pfa_shop_start(n, m, R->mach, R->dur, shop_rng(&R->rng), SHOP_STARTS, R->t); R->clock += (uint64_t)SHOP_STARTS * 3 * N; }   // the first member the best of the non-delay draws, the rest random for the pool's spread
                else { pfa_shop_gt(n, m, R->mach, R->dur, shop_rng(&R->rng), 0, R->t); R->clock += (uint64_t)N; }
                R->X = rl_search(R, R->cutoff); R->phase = RL_LONG;
                break;
            }
            int ia = (int)((shop_rng(&R->rng) >> 33) % (uint64_t)filled), ib;
            do { ib = (int)((shop_rng(&R->rng) >> 33) % (uint64_t)filled); } while (ib == ia);
            R->si = R->cutoff / 25 > 50 ? R->cutoff / 25 : 50;
            memcpy(R->A, R->pool + (long)ia * N, sizeof(int) * N); memcpy(R->B, R->pool + (long)ib * N, sizeof(int) * N);
            R->d = shop_arc_dist(n, m, R->A, R->B, R->work, &R->clock);
            R->alpha = R->d / 5 > 1 ? R->d / 5 : 1; R->beta = R->d / 10 > 2 ? R->d / 10 : 2;
            R->S = shop_new(n, m, R->mach, R->dur, R->A); R->S->work = &R->clock;
            shop_eval(R->S);
            R->bestc = 0x7fffffff; R->walked = 0; R->s2 = 0; R->phase = RL_ALPHA;
            break;
        }
        case RL_ALPHA:   // to distance alpha from A
            if (R->s2 < R->alpha) { if (shop_relink_step(R->S, R->B, R->work, &R->rng) <= 0) R->phase = RL_POINT; else { R->walked++; R->s2++; } }
            else R->phase = RL_POINT;
            break;
        case RL_POINT:   // a path point, while not within alpha of B: the short search from it
            if (R->walked <= R->d - R->alpha) { memcpy(R->t, R->S->seq, sizeof(int) * N); R->X = rl_search(R, R->si); R->phase = RL_SHORT; }
            else R->phase = RL_FINAL;
            break;
        case RL_SHORT: {
            int status = shop_search_run(R->X, until);
            if (status == 0) return ended;
            int c = shop_search_end(R->X, status, R->tst); R->X = NULL;
            R->st[1] += R->tst[0];
            if (c < R->bestc) { R->bestc = c; memcpy(R->t, R->best, sizeof(int) * N); }
            R->s2 = 0; R->phase = RL_BETA;
            break;
        }
        case RL_BETA:    // beta steps to the next point; a path that ends ends the walk
            if (R->s2 < R->beta) { if (shop_relink_step(R->S, R->B, R->work, &R->rng) <= 0) R->phase = RL_FINAL; else { R->walked++; R->s2++; } }
            else R->phase = RL_POINT;
            break;
        case RL_FINAL:
            R->st[2] += R->walked;
            shop_free(R->S); R->S = NULL;
            if (R->bestc == 0x7fffffff) memcpy(R->t, R->A, sizeof(int) * N);
            R->X = rl_search(R, R->cutoff); R->phase = RL_LONG;
            break;
        case RL_LONG: {   // the long search, then the offer to the pool: the restart's end
            int status = shop_search_run(R->X, until);
            if (status == 0) return ended;
            int c = shop_search_end(R->X, status, R->tst); R->X = NULL;
            R->st[1] += R->tst[0];
            R->st[3] += shop_pool_offer_worst(P, N, n, m, R->pool, R->pcost, R->dm, R->best, c, R->work, &R->clock);
            R->st[0]++; ended++; R->phase = RL_START;
            break;
        }
        }
    }
    return ended;
}

// The hand-over: a schedule (the loop's best, from another move) offered to the pool by the pool's own rule for a
// newcomer. A restart in progress is not disturbed: it holds copies of its path's two members. Returns 1 when the pool
// took it.
int pfa_shop_relink_offer(ShopRelink *R, const int *seq, int cost) {
    return shop_pool_offer_worst(R->P, R->N, R->n, R->m, R->pool, R->pcost, R->dm, seq, cost, R->work, &R->clock);
}

// `restarts` restarts of the loop, each to its end. pool (P x n*m), pcost (P, 0x7fffffff where empty) and dm (P*P)
// persist across calls. Returns the best makespan in the pool. stats: restarts, tabu iterations, relink steps, offers taken.
int pfa_shop_loop(int n, int m, const int *mach, const int *dur, long restarts, long cutoff, uint64_t seed,
                  int P, int *pool, int *pcost, long *dm, long *stats) {
    ShopRelink *R = pfa_shop_relink_new(n, m, mach, dur, cutoff, P, pool, pcost, dm);
    pfa_shop_relink_seed(R, seed);
    pfa_shop_relink_run(R, restarts, UINT64_MAX);
    if (stats) memcpy(stats, R->st, sizeof(R->st));
    pfa_shop_relink_free(R);
    int bc = 0x7fffffff;
    for (int i = 0; i < P; i++) if (pcost[i] < bc) bc = pcost[i];
    return bc;
}
