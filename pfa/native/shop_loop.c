// Peng, Lu and Cheng's path relinking for schedules in a pool. A restart walks from one pool member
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

// Rank B once for the relink steps and count inversions from A in each order.
static long osp_dist(const int *A, const int *B, int rows, int len, int *posB, int *v) {
    long d = 0;
    for (int r = 0; r < rows; r++, A += len, B += len) {
        for (int i = 0; i < len; i++) posB[B[i]] = i;
        for (int i = 0; i < len; i++) v[i] = posB[A[i]];
        d += shop_inversions(v, v + len, 0, len);
    }
    return d;
}

// Flexible and open shop use relink.c with a separate tabu state. The fixed shop still
// advances its own phases, including the terminal schedule on a non-improving short search.
enum { RL_START, RL_LONG, RL_ALPHA, RL_POINT, RL_SHORT, RL_BETA, RL_FINAL, RL_LINK };
typedef struct {
    int n, m, N, width, P, filled, phase;   // width: ints per schedule (N fixed, 2N flexible or open)
    int *pool, *pcost, *t, *best, *posB;
    const int *A, *B;
    long cutoff, d, alpha, beta, walked, left, st[4];
    int bestc;
    uint64_t rng, clock, arc;
    const int *mach, *dur;
    Shop *S; ShopSearch *X;
    Fj *F, *W; FjSearch *Y; FjTabu *tab; long itg;
    Osp *O, *walk; OspSearch *Z;
    Relink link;
} ShopRelink;

static ShopRelink *rl_new(int n, int m, int N, int width, int ranks, long cutoff, int P, int *pool, int *pcost) {
    ShopRelink *R = calloc(1, sizeof(ShopRelink));
    R->n = n; R->m = m; R->N = N; R->width = width; R->P = P; R->cutoff = cutoff; R->pool = pool; R->pcost = pcost;
    R->t = malloc(sizeof(int) * width); R->best = malloc(sizeof(int) * width); R->posB = malloc(sizeof(int) * ranks);
    R->arc = SHOP_C_ARC(width == N ? n : N) * (uint64_t)ranks;
    while (R->filled < P && pcost[R->filled] < INT_MAX) R->filled++;
    if (width != N) { R->tab = fj_tabu_new(); R->itg = 1; R->link.best = LONG_MAX; }
    return R;
}

ShopRelink *pfa_shop_relink_new(int n, int m, const int *mach, const int *dur, long cutoff, int P, int *pool, int *pcost) {
    ShopRelink *R = rl_new(n, m, n * m, n * m, n * m, cutoff, P, pool, pcost);
    R->mach = mach; R->dur = dur;
    return R;
}

ShopRelink *pfa_fjsp_relink_new(int n, int m, const int *jfirst, const int *pd, long cutoff, int P, int *pool, int *pcost) {
    Fj *F = fj_new(n, m, jfirst, pd);
    // Start combining assignments early when many machine choices have the same duration.
    if (F->interchangeable && P > 5) P = 5;
    ShopRelink *R = rl_new(n, m, jfirst[n], 2 * jfirst[n], jfirst[n], cutoff, P, pool, pcost);
    R->F = F; F->work = &R->clock;
    return R;
}

ShopRelink *pfa_openshop_relink_new(int n, int m, const int *p, long cutoff, int P, int *pool, int *pcost) {
    ShopRelink *R = rl_new(n, m, n * m, 2 * n * m, 2 * n * m, cutoff, P, pool, pcost);
    R->dur = p;
    R->O = osp_new(n, m, p, &R->clock); R->walk = osp_new(n, m, p, &R->clock);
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
    if (R->F) fj_free(R->F);
    if (R->Z) osp_search_free(R->Z);
    if (R->O) { osp_free(R->O); osp_free(R->walk); }
    if (R->tab) fj_tabu_free(R->tab);
    free(R->t); free(R->best); free(R->posB); free(R);
}

// Compare the schedule with every member up to the first duplicate. Charge one distance per comparison,
// and one per other slot on insertion. Equal-cost newcomers never evict a member.
static int rl_insert(ShopRelink *R, const int *state, int c) {
    int i = R->filled;
    for (int j = 0; j < R->filled; j++) {
        R->clock += R->arc;
        if (!memcmp(state, R->pool + (long)j * R->width, sizeof(int) * R->width)) return 0;
    }
    if (i == R->P) {
        i = 0;
        for (int j = 1; j < R->P; j++) if (R->pcost[j] > R->pcost[i]) i = j;
        if (c >= R->pcost[i]) return 0;
    } else R->filled++;
    R->pcost[i] = c;
    memcpy(R->pool + (long)i * R->width, state, sizeof(int) * R->width);
    R->clock += R->arc * (R->P - 1);
    return 1;
}

static void rl_offer(ShopRelink *R, int c) { R->st[3] += rl_insert(R, R->best, c); }

static int rl_construct(ShopRelink *R) {
    if (R->O) {
        if (!R->filled) osp_first(R->O, R->dur, &R->rng, R->best, R->t);
        else osp_construct(R->O, R->dur, &R->rng, rng_below(&R->rng, 2), R->t);
    } else if (R->F) {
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
    PopPair pair = pop_parents(&R->rng, R->P, R->mach ? rng_mod : rng_below, 1, NULL);
    const int *A = R->A = R->pool + (long)pair.a * R->width, *B = R->B = R->pool + (long)pair.b * R->width;
    int *v = R->t, *tmp = R->best;   // unused until the first path point
    long d = 0;
    R->clock += R->arc;
    if (R->O) {
        d = osp_dist(A, B, R->m, n, R->posB, tmp);
        d += osp_dist(A + N, B + N, n, R->m, R->posB + N, tmp);
        osp_load(R->walk, A); fj_eval(R->walk->F);
    } else if (R->F) {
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
    if (R->mach) { R->walked = 0; R->left = R->alpha; R->bestc = INT_MAX; }
    else {
        // An outside offer can displace the starting member during the walk.
        memcpy(R->t, A, sizeof(int) * R->width);
        R->link = (Relink){d, R->alpha, R->beta, R->alpha, 0, LONG_MAX, R->t, R->best, sizeof(int) * R->width};
    }
    return 1;
}

static int rl_ready(void *model, uint64_t until) {
    ShopRelink *R = model;
    return R->clock < until && !(R->O && R->clock && osp_late(R->O));
}
static int rl_step(void *model, long *remaining) {
    ShopRelink *R = model;
    int moved = R->O ? osp_relink_step(R->walk, R->posB, R->posB + R->N, &R->rng)
                     : fj_relink_step(R->W, R->B, R->posB, &R->rng);
    *remaining -= moved;
    return moved;
}
static int rl_begin(void *model, int final) {
    ShopRelink *R = model;
    long cutoff = final ? R->cutoff : R->cutoff / 25 > 50 ? R->cutoff / 25 : 50;
    // Ordinary flexible schedules retain the last raw point if its descent sets no record.
    int *start = !final && (R->O || R->F->interchangeable) ? R->best : R->t;
    if (final) { R->st[2] += R->link.walked; R->link.best = LONG_MAX; }
    if (R->O) {
        if (!final) osp_store(R->walk, start);
        osp_load(R->O, start);
        if (!fj_eval(R->O->F)) abort();
        R->Z = osp_search_new(R->O, R->tab, &R->itg, cutoff, rng_next(&R->rng), R->best);
    } else {
        if (!final) fj_store(R->W, start);
        fj_load(R->F, start);
        if (!fj_eval(R->F)) return 0;
        R->Y = fj_search_new(R->F, R->tab, &R->itg, cutoff, rng_next(&R->rng), R->best);
    }
    return 1;
}
static int rl_descend(void *model, uint64_t until, long *cost) {
    ShopRelink *R = model;
    if (R->O) {
        if (!osp_search_run(R->Z, until)) return 0;
        *cost = R->Z->bestc; R->st[1] += R->Z->it;
        osp_search_free(R->Z); R->Z = NULL;
    } else {
        if (!fj_search_run(R->Y, until)) return 0;
        *cost = R->Y->bestc; R->st[1] += R->Y->it;
        fj_search_free(R->Y); R->Y = NULL;
    }
    if (R->link.phase == LINK_LONG) rl_offer(R, *cost);
    return 1;
}

static int rl_search(ShopRelink *R, int phase) {
    long cutoff = phase == RL_LONG ? R->cutoff : R->cutoff / 25 > 50 ? R->cutoff / 25 : 50;
    R->phase = phase;
    R->X = shop_search_new(R->n, R->m, R->mach, R->dur, R->t, cutoff, rng_next(&R->rng), R->best, &R->clock);
    return R->X != NULL;
}

// Sample after alpha steps and every beta thereafter until within alpha of B. At a slice boundary
// the phase records the next action. Return completed restarts, or -1 for a cyclic schedule.
long pfa_shop_relink_run(ShopRelink *R, long restarts, uint64_t until) {
    long ended = 0;
    while (ended < restarts && rl_ready(R, until)) {
        switch (R->phase) {
        case RL_START:
            if (R->filled < R->P || R->filled < 2) {
                if (!rl_construct(R)) return -1;
                if (R->mach) { if (!rl_search(R, RL_LONG)) return -1; }
                else {
                    R->link = (Relink){.phase = LINK_LONG};
                    if (!rl_begin(R, 1)) return -1;
                    R->phase = RL_LINK;
                }
            } else {
                if (!rl_path(R)) return -1;
                R->phase = R->mach ? RL_ALPHA : RL_LINK;
            }
            break;
        case RL_LINK: {
            int done = relink_run(&R->link, R, until, rl_ready, rl_step, rl_begin, rl_descend);
            if (done <= 0) return done ? -1 : ended;
            R->st[0]++; ended++; R->phase = RL_START;
            break;
        }
        case RL_ALPHA:
        case RL_BETA: {
            int next = R->phase == RL_ALPHA ? RL_POINT : RL_FINAL;
            if (!R->left) { R->phase = RL_POINT; break; }
            int step = shop_relink_step(R->S, R->posB, &R->rng);
            if (step < 0) return -1;
            if (step) { R->left--; R->walked++; }
            else R->phase = next;
            break;
        }
        case RL_POINT:
            if (R->walked > R->d - R->alpha) { R->phase = RL_FINAL; break; }
            memcpy(R->t, R->S->seq, sizeof(int) * R->width);
            if (!rl_search(R, RL_SHORT)) return -1;
            break;
        case RL_SHORT:
        case RL_LONG: {
            int status = shop_search_run(R->X, until);
            if (status < 0) return -1;
            if (!status) return ended;
            int c = R->X->best; R->st[1] += R->X->it;
            // Without a new record the fixed shop continues from the terminal schedule.
            if (R->phase == RL_SHORT && c >= R->bestc) memcpy(R->t, R->X->S->seq, sizeof(int) * R->width);
            shop_search_free(R->X); R->X = NULL;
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
    if (R->F && R->F->interchangeable && R->link.best < (R->Y ? R->Y->bestc : INT_MAX))
        R->st[3] += rl_insert(R, R->t, R->link.best);
    else if (R->Y) rl_offer(R, R->Y->bestc);
}

void pfa_openshop_relink_seed(ShopRelink *R, uint64_t seed) { pfa_shop_relink_seed(R, seed); }
uint64_t pfa_openshop_relink_work(const ShopRelink *R) { return pfa_shop_relink_work(R); }
int pfa_openshop_relink_busy(const ShopRelink *R) { return pfa_shop_relink_busy(R); }
void pfa_openshop_relink_stats(const ShopRelink *R, long *out) { pfa_shop_relink_stats(R, out); }
void pfa_openshop_relink_free(ShopRelink *R) { pfa_shop_relink_free(R); }
long pfa_openshop_relink_run(ShopRelink *R, long n, uint64_t until) { return pfa_shop_relink_run(R, n, until); }

// A short descent's best stays on the path until the long search takes it, then in that search
// until the pool takes it. The decision bound must never rise between these transfers.
int pfa_openshop_relink_best(const ShopRelink *R, int *state) {
    int i = 0;
    for (int k = 1; k < R->P; k++) if (R->pcost[k] < R->pcost[i]) i = k;
    int c = R->pcost[i];
    const int *orders = R->pool + (long)i * R->width;
    if (R->Z && R->Z->bestc < c) { c = R->Z->bestc; orders = R->best; }
    if (R->link.best < c) { c = R->link.best; orders = R->t; }
    if (c < INT_MAX) memcpy(state, orders, sizeof(int) * R->width);
    return c;
}

// A schedule below the in-flight search's best (the decision form's) taken by that search: it goes on from there with
// its tabu list, the schedule its best. Returns 1 when taken.
int pfa_openshop_relink_adopt(ShopRelink *R, const int *state, int cost) {
    OspSearch *X = R->Z;
    if (!X || cost >= X->bestc) return 0;
    osp_load(X->O, state);
    if (!fj_eval(X->O->F) || X->O->F->cmax != cost) abort();
    X->bestc = cost; osp_store(X->O, X->best); X->since = 0; X->esc = 0;
    *X->O->F->work += SHOP_C_STEP * (uint64_t)X->O->N * 2;
    return 1;
}

int pfa_openshop_relink_offer(ShopRelink *R, const int *state, int cost) { return rl_insert(R, state, cost); }
