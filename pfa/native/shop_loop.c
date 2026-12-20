// Peng, Lu and Cheng's path relinking for fixed and flexible job shops. A restart walks from one pool member
// toward another, searches sampled points briefly and the last one long, then offers the result to the pool.
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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

// One relink step toward B: an adjacent pair of A's order inverted relative to B, drawn at random among those whose
// swap the O(1) test allows (u before v adjacent on the machine; a cycle would need a path JS(u) -> ... -> JP(v), which
// forces r_JP(v) >= r_JS(u) + p_JS(u)); heads are recomputed after. Returns 0 when no admissible inverted pair is left.
static int shop_relink_step(Shop *S, const int *rank, uint64_t *rng) {
    const int n = S->n, m = S->m;
    *S->work += SHOP_C_STEP * (uint64_t)n * m;   // the scan for the inverted pairs
    int cand_k = -1, cand_p = -1, seen = 0;
    for (int k = 0; k < m; k++) {
        const int *posB = rank + k * n, *a = S->seq + k * n;
        for (int p = 0; p + 1 < n; p++) {
            if (posB[a[p]] <= posB[a[p + 1]]) continue;
            int u = S->opof[k * n + a[p]], v = S->opof[k * n + a[p + 1]], js = shop_js(S, u), jp = shop_jp(S, v);
            if (!(js < 0 || jp < 0 || S->r[jp] < S->r[js] + S->dur[js])) continue;
            if (rng_mod(rng, ++seen) == 0) { cand_k = k; cand_p = p; }
        }
    }
    if (seen == 0) return 0;
    int *a = S->seq + cand_k * n, t = a[cand_p]; a[cand_p] = a[cand_p + 1]; a[cand_p + 1] = t;
    shop_reindex(S, cand_k, cand_p > 0 ? cand_p - 1 : 0, cand_p + 2 < n ? cand_p + 2 : n - 1);
    if (!shop_eval(S)) return -1;   // the test is sufficient: cannot happen
    return 1;
}

// A path borrows two pool entries until the long search offers its result. Only the path mutates S or W.
// The tabu search uses a separate state so a slice can stop between any two moves and resume exactly.
enum { RL_START, RL_LONG, RL_ALPHA, RL_POINT, RL_SHORT, RL_BETA, RL_FINAL };
typedef struct {
    int n, m, N, width, P, filled, phase;   // width: ints per schedule (N fixed, 2N flexible)
    int *pool, *pcost, *t, *best, *posB;
    const int *A, *B;
    long cutoff, d, alpha, beta, walked, left, st[4];
    int bestc;
    uint64_t rng, clock, arc;
    const int *mach, *dur;
    Shop *S; ShopSearch *X;
    Fj *F, *W; FjSearch *Y; FjTabu *tab; long itg;
} ShopRelink;

static ShopRelink *rl_new(int n, int m, int N, int width, long cutoff, int P, int *pool, int *pcost) {
    ShopRelink *R = calloc(1, sizeof(ShopRelink));
    R->n = n; R->m = m; R->N = N; R->width = width; R->P = P; R->cutoff = cutoff; R->pool = pool; R->pcost = pcost;
    R->t = malloc(sizeof(int) * width); R->best = malloc(sizeof(int) * width); R->posB = malloc(sizeof(int) * N);
    R->arc = SHOP_C_ARC(width == N ? n : N) * (uint64_t)N;
    while (R->filled < P && pcost[R->filled] < INT_MAX) R->filled++;
    return R;
}

ShopRelink *pfa_shop_relink_new(int n, int m, const int *mach, const int *dur, long cutoff, int P, int *pool, int *pcost) {
    ShopRelink *R = rl_new(n, m, n * m, n * m, cutoff, P, pool, pcost);
    R->mach = mach; R->dur = dur;
    return R;
}

ShopRelink *pfa_fjsp_relink_new(int n, int m, const int *jfirst, const int *pd, long cutoff, int P, int *pool, int *pcost) {
    Fj *F = fj_new(n, m, jfirst, pd);
    // Start combining assignments early when many machine choices have the same duration.
    if (F->interchangeable && P > 5) P = 5;
    ShopRelink *R = rl_new(n, m, jfirst[n], 2 * jfirst[n], cutoff, P, pool, pcost);
    R->F = F; F->work = &R->clock;
    R->tab = fj_tabu_new(); R->itg = 1;
    return R;
}

void pfa_shop_relink_seed(ShopRelink *R, uint64_t seed) { R->rng = shop_seed(seed); }
uint64_t pfa_shop_relink_work(const ShopRelink *R) { return R->clock; }
int pfa_shop_relink_busy(const ShopRelink *R) { return R->phase != RL_START; }
void pfa_shop_relink_stats(const ShopRelink *R, long *out) { memcpy(out, R->st, sizeof(R->st)); }
void pfa_shop_relink_free(ShopRelink *R) {
    if (R->X) shop_search_free(R->X);
    if (R->Y) fj_search_free(R->Y);
    if (R->S) shop_free(R->S);
    if (R->W) fj_free(R->W);
    if (R->F) { fj_free(R->F); fj_tabu_free(R->tab); }
    free(R->t); free(R->best); free(R->posB); free(R);
}

// Compare the schedule with every member up to the first duplicate. Charge one distance per comparison,
// and one per other slot on insertion. Equal-cost newcomers never evict a member.
static void rl_offer(ShopRelink *R, int c) {
    int i = R->filled;
    for (int j = 0; j < R->filled; j++) {
        R->clock += R->arc;
        if (!memcmp(R->best, R->pool + (long)j * R->width, sizeof(int) * R->width)) return;
    }
    if (i == R->P) {
        i = 0;
        for (int j = 1; j < R->P; j++) if (R->pcost[j] > R->pcost[i]) i = j;
        if (c >= R->pcost[i]) return;
    } else R->filled++;
    R->pcost[i] = c;
    memcpy(R->pool + (long)i * R->width, R->best, sizeof(int) * R->width);
    R->clock += R->arc * (R->P - 1);
    R->st[3]++;
}

static int rl_construct(ShopRelink *R) {
    if (R->F) {
        if (R->filled) fj_construct(R->F, &R->rng, rng_below(&R->rng, 3), 0, R->t);
        else {
            int low = INT_MAX;
            for (int i = 0; i < SHOP_STARTS; i++) {
                fj_construct(R->F, &R->rng, 0, 1, R->best);
                fj_load(R->F, R->best);
                if (!fj_eval(R->F)) return 0;
                if (R->F->cmax < low) { low = R->F->cmax; memcpy(R->t, R->best, sizeof(int) * R->width); }
            }
        }
    } else if (R->filled) {
        pfa_shop_gt(R->n, R->m, R->mach, R->dur, rng_next(&R->rng), 0, R->t);
        R->clock += SHOP_C_GT(R->n) * R->N;
    } else {
        if (pfa_shop_start(R->n, R->m, R->mach, R->dur, rng_next(&R->rng), SHOP_STARTS, R->t) < 0) return 0;
        R->clock += pfa_shop_start_work(R->n, R->m, SHOP_STARTS);
    }
    return 1;
}

// Distance counts machine changes and inversions among operations staying on each machine.
// Rank the destination just once. Its concatenated order also ranks every flexible machine separately.
static int rl_path(ShopRelink *R) {
    const int n = R->n, N = R->N;
    int a = R->F ? rng_below(&R->rng, R->P) : rng_mod(&R->rng, R->P), b;
    do { b = R->F ? rng_below(&R->rng, R->P) : rng_mod(&R->rng, R->P); } while (a == b);
    const int *A = R->A = R->pool + (long)a * R->width, *B = R->B = R->pool + (long)b * R->width;
    int *v = R->t, *tmp = R->best;   // unused until the first path point
    long d = 0;
    R->clock += R->arc;
    if (R->F) {
        if (!R->W) {
            R->W = fj_new(n, R->m, R->F->jfirst, R->F->pd);
            R->W->work = &R->clock;
        }
        fj_load(R->W, A);
        if (!fj_eval(R->W)) return 0;
        for (int i = 0; i < N; i++) { R->posB[B[N + i]] = i; d += A[i] != B[i]; }
        for (int k = 0; k < R->m; k++) {
            const int *s = R->W->seq[k];
            int w = 0;
            for (int p = 0; p < R->W->cnt[k]; p++) if (B[s[p]] == k) v[w++] = R->posB[s[p]];
            d += shop_inversions(v, tmp, 0, w);
        }
    } else {
        R->S = shop_new(n, R->m, R->mach, R->dur, A); R->S->work = &R->clock;
        if (!shop_eval(R->S)) return 0;
        for (int i = 0; i < N; i += n) {
            for (int p = 0; p < n; p++) R->posB[i + B[i + p]] = p;
            for (int p = 0; p < n; p++) v[p] = R->posB[i + A[i + p]];
            d += shop_inversions(v, tmp, 0, n);
        }
    }
    R->d = d; R->alpha = d / 5 > 1 ? d / 5 : 1; R->beta = d / 10 > 2 ? d / 10 : 2;
    R->walked = 0; R->left = R->alpha; R->bestc = INT_MAX;
    return 1;
}

static int rl_search(ShopRelink *R, int phase) {
    long cutoff = phase == RL_LONG ? R->cutoff : R->cutoff / 25 > 50 ? R->cutoff / 25 : 50;
    R->phase = phase;
    if (R->F) {
        // Keep the best polished point in t while testing the next point in the search buffer.
        int *start = R->F->interchangeable && phase == RL_SHORT ? R->best : R->t;
        if (phase == RL_SHORT) fj_store(R->W, start);
        fj_load(R->F, start);
        if (!fj_eval(R->F)) return 0;
        R->Y = fj_search_new(R->F, R->tab, &R->itg, cutoff, rng_next(&R->rng), R->best);
    } else {
        R->X = shop_search_new(R->n, R->m, R->mach, R->dur, R->t, cutoff, rng_next(&R->rng), R->best, &R->clock);
        if (!R->X) return 0;
    }
    return 1;
}

// Sample after alpha steps and every beta thereafter until within alpha of B. At a slice boundary
// the phase records the next action. Return completed restarts, or -1 for a cyclic schedule.
long pfa_shop_relink_run(ShopRelink *R, long restarts, uint64_t until) {
    long ended = 0;
    while (ended < restarts && R->clock < until) {
        switch (R->phase) {
        case RL_START:
            if (R->filled < R->P || R->filled < 2) {
                if (!rl_construct(R) || !rl_search(R, RL_LONG)) return -1;
            } else {
                if (!rl_path(R)) return -1;
                R->phase = RL_ALPHA;
            }
            break;
        case RL_ALPHA:
        case RL_BETA: {
            int next = R->phase == RL_ALPHA ? RL_POINT : RL_FINAL;
            if (!R->left) { R->phase = RL_POINT; break; }
            int step = R->F ? fj_relink_step(R->W, R->B, R->posB, &R->rng) : shop_relink_step(R->S, R->posB, &R->rng);
            if (step < 0) return -1;
            if (step) { R->left--; R->walked++; }
            else R->phase = next;
            break;
        }
        case RL_POINT:
            if (R->walked > R->d - R->alpha) { R->phase = RL_FINAL; break; }
            if (!R->F) memcpy(R->t, R->S->seq, sizeof(int) * R->width);
            if (!rl_search(R, RL_SHORT)) return -1;
            break;
        case RL_SHORT:
        case RL_LONG: {
            int c;
            if (R->F) {
                if (!fj_search_run(R->Y, until)) return ended;
                c = R->Y->bestc; R->st[1] += R->Y->it;
                fj_search_free(R->Y); R->Y = NULL;
            } else {
                int status = shop_search_run(R->X, until);
                if (status < 0) return -1;
                if (!status) return ended;
                c = R->X->best; R->st[1] += R->X->it;
                // Without a new record the fixed shop continues from the terminal schedule.
                if (R->phase == RL_SHORT && c >= R->bestc) memcpy(R->t, R->X->S->seq, sizeof(int) * R->width);
                shop_search_free(R->X); R->X = NULL;
            }
            if (R->phase == RL_SHORT) {
                if (c < R->bestc) { R->bestc = c; memcpy(R->t, R->best, sizeof(int) * R->width); }
                R->left = R->beta; R->phase = RL_BETA;
            } else {
                rl_offer(R, c); R->st[0]++; ended++; R->phase = RL_START;
            }
            break;
        }
        case RL_FINAL:
            R->st[2] += R->walked;
            if (R->S) { shop_free(R->S); R->S = NULL; }
            if (R->bestc == INT_MAX) memcpy(R->t, R->A, sizeof(int) * R->width);
            if (!rl_search(R, RL_LONG)) return -1;
            break;
        }
    }
    return ended;
}

// When the budget ends inside a search, keep its best even if no restart has finished.
void pfa_shop_relink_flush(ShopRelink *R) {
    if (R->X) rl_offer(R, R->X->best);
    if (R->F && R->F->interchangeable && R->phase >= RL_POINT && R->bestc < (R->Y ? R->Y->bestc : INT_MAX)) {
        memcpy(R->best, R->t, sizeof(int) * R->width);
        rl_offer(R, R->bestc);
    } else if (R->Y) rl_offer(R, R->Y->bestc);
}
