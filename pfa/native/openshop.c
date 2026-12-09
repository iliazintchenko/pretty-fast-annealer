// The open shop: n jobs, m machines, operation o = j*m + k of job j on machine k for p[o]; the order of a job's
// operations is free as well as every machine's. The state is both families of orders; the makespan is the longest
// path of the disjunctive graph whose every operation has a machine and a job neighbour on each side. fjsp.c's kernel
// on two views of one graph: F, machines as fjsp's machines and the job orders as its (now changing) job links, and T,
// the transpose, jobs as machines, sharing F's heads, tails and durations with its links crossed. A critical path's
// blocks are runs on one machine (F) or on one job (T); N7's moves and estimates and Balas and Vazacopoulos's test
// apply to both unchanged, the job orders priced inside the same moves. The loop is fjsp.c's path relinking, its step an
// adjacent pair inverted relative to the other member on a machine or in a job. A state is 2N ints: the machines'
// orders (n each), then the jobs' orders (m each). The clock is shop.c's (SHOP_C_*).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int osp_draw = 1;   // 1: the critical path drawn among the tied ones (osp_critical); 0: fjsp.c's fixed choice
static int osp_ins = 1;     // 1: every critical operation also reinserted in both its orders at once (osp_reinsert); 0: N7 only
void pfa_openshop_knob(int draw, int ins) { osp_draw = draw; osp_ins = ins; }

typedef struct {
    int n, m, N;
    Fj *F, *T;
    int *jfirst;
} Osp;

static Osp *osp_new(int n, int m, const int *p, uint64_t *clock) {
    Osp *O = calloc(1, sizeof(Osp));
    const int N = n * m;
    O->n = n; O->m = m; O->N = N;
    O->jfirst = malloc(sizeof(int) * (n + 1));
    for (int j = 0; j <= n; j++) O->jfirst[j] = j * m;
    int *pd = calloc((size_t)N * m, sizeof(int)), *td = calloc((size_t)N * n, sizeof(int));
    for (int o = 0; o < N; o++) { pd[o * m + o % m] = p[o]; td[o * n + o / m] = p[o]; }
    Fj *F = O->F = fj_new(n, m, O->jfirst, pd);
    F->work = clock;
    for (int o = 0; o < N; o++) { F->mach[o] = o % m; F->dur[o] = p[o]; }
    for (int k = 0; k < m; k++) F->cnt[k] = n;
    Fj *T = O->T = calloc(1, sizeof(Fj));
    T->n = m; T->m = n; T->N = N; T->pd = td; T->work = clock;
    T->jp = F->mp; T->js = F->ms; T->mp = F->jp; T->ms = F->js;
    T->r = F->r; T->q = F->q; T->dur = F->dur; T->topo = F->topo; T->indeg = F->indeg;
    T->mach = malloc(sizeof(int) * N); T->seq = malloc(sizeof(int) * (size_t)N * n); T->cnt = malloc(sizeof(int) * n);
    T->pos = malloc(sizeof(int) * N);
    for (int o = 0; o < N; o++) T->mach[o] = o / m;
    for (int j = 0; j < n; j++) T->cnt[j] = m;
    return O;
}
static void osp_free(Osp *O) {
    free((void *)O->F->pd); free((void *)O->T->pd);
    free(O->T->mach); free(O->T->seq); free(O->T->cnt); free(O->T->pos); free(O->T);
    fj_free(O->F); free(O->jfirst); free(O);
}

static inline void osp_last(Osp *O, int j) { O->F->last[j] = O->T->seq[(size_t)j * O->N + O->m - 1]; }

static void osp_load(Osp *O, const int *state) {
    const int n = O->n, m = O->m, N = O->N;
    for (int k = 0; k < m; k++) { memcpy(O->F->seq + (size_t)k * N, state + k * n, sizeof(int) * n); fj_reindex(O->F, k); }
    for (int j = 0; j < n; j++) { memcpy(O->T->seq + (size_t)j * N, state + N + j * m, sizeof(int) * m); fj_reindex(O->T, j); osp_last(O, j); }
}
static void osp_store(const Osp *O, int *state) {
    const int n = O->n, m = O->m, N = O->N;
    for (int k = 0; k < m; k++) memcpy(state + k * n, O->F->seq + (size_t)k * N, sizeof(int) * n);
    for (int j = 0; j < n; j++) memcpy(state + N + j * m, O->T->seq + (size_t)j * N, sizeof(int) * m);
}

// A move of a view (t: 0 machines, 1 jobs); returns the position x held.
static int osp_apply(Osp *O, int t, const FjMove *M) {
    if (!t) return fj_apply(O->F, M);
    int p0 = fj_apply(O->T, M);
    osp_last(O, M->k);
    return p0;
}

// A start: a dense schedule (no operation waits while its job and machine are both free), built in time order: among
// the unscheduled operations those that can start earliest, then (rule 1) the one whose job and machine have the most
// work left, ties drawn, or (rule 0) one drawn. The orders are read off in start order.
static void osp_construct(Osp *O, const int *p, uint64_t *rng, int rule, int *state) {
    const int n = O->n, m = O->m, N = O->N;
    int *jfree = calloc(n, sizeof(int)), *mfree = calloc(m, sizeof(int)), *jleft = calloc(n, sizeof(int)), *mleft = calloc(m, sizeof(int));
    int *done = calloc(N, sizeof(int)), *jfill = calloc(n, sizeof(int)), *mfill = calloc(m, sizeof(int));
    for (int o = 0; o < N; o++) { jleft[o / m] += p[o]; mleft[o % m] += p[o]; }
    for (int step = 0; step < N; step++) {
        int bs = 0x7fffffff, pick = -1, bv = -1, ties = 0;
        for (int o = 0; o < N; o++) {
            if (done[o]) continue;
            const int j = o / m, k = o % m, s = jfree[j] > mfree[k] ? jfree[j] : mfree[k], v = rule ? jleft[j] + mleft[k] : 0;
            if (s < bs || (s == bs && v > bv)) { bs = s; bv = v; pick = o; ties = 1; }
            else if (s == bs && v == bv && rng_below(rng, ++ties) == 0) pick = o;
        }
        const int j = pick / m, k = pick % m;
        done[pick] = 1; jfree[j] = mfree[k] = bs + p[pick]; jleft[j] -= p[pick]; mleft[k] -= p[pick];
        state[k * n + mfill[k]++] = pick; state[N + j * m + jfill[j]++] = pick;
    }
    *O->F->work += SHOP_C_STEP * (uint64_t)N * N / 2;
    free(jfree); free(mfree); free(jleft); free(mleft); free(done); free(jfill); free(mfill);
}

// The distance of two states: pairs on one machine or in one job ordered differently.
static long osp_dist(const Osp *O, const int *A, const int *B, int *work, uint64_t *count) {   // work: 3N ints
    const int n = O->n, m = O->m, N = O->N;
    int *posB = work, *v = work + N, *tmp = work + 2 * N;
    long d = 0;
    *count += SHOP_C_ARC(N) * (uint64_t)N * 2;
    for (int k = 0; k < m; k++) for (int i = 0; i < n; i++) posB[B[k * n + i]] = i;
    for (int k = 0; k < m; k++) { for (int i = 0; i < n; i++) v[i] = posB[A[k * n + i]]; d += shop_inversions(v, tmp, 0, n); }
    for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) posB[B[N + j * m + i]] = i;
    for (int j = 0; j < n; j++) { for (int i = 0; i < m; i++) v[i] = posB[A[N + j * m + i]]; d += shop_inversions(v, tmp, 0, m); }
    return d;
}

// One relink step toward B (its positions on the machines posM and in the jobs posJ): drawn uniformly among the adjacent
// pairs, on a machine or in a job, that B orders the other way and that fjsp.c's O(1) test passes; swapped. Returns 0
// when nothing is left.
static int osp_relink_step(Osp *O, const int *posM, const int *posJ, uint64_t *rng) {
    const int N = O->N;
    *O->F->work += 2 * SHOP_C_STEP * (uint64_t)N;
    int pick = -1, view = 0, seen = 0;
    for (int t = 0; t < 2; t++) {
        const Fj *V = t ? O->T : O->F; const int *posB = t ? posJ : posM;
        for (int o = 0; o < N; o++) {
            int v = V->ms[o];
            if (v < 0 || posB[o] < posB[v]) continue;
            int js = V->js[o], jp = V->jp[v];
            if (!(js < 0 || jp < 0 || V->r[jp] < V->r[js] + V->dur[js])) continue;
            if (rng_below(rng, ++seen) == 0) { pick = o; view = t; }
        }
    }
    if (pick < 0) return 0;
    Fj *V = view ? O->T : O->F;
    FjMove M = {pick, V->mach[pick], V->pos[pick] + 1, 0};
    const int p0 = osp_apply(O, view, &M);
    if (!fj_eval(O->F)) { FjMove back = {pick, M.k, p0, 0}; osp_apply(O, view, &back); fj_eval(O->F); return 0; }
    return 1;
}

// The tabu search, fjsp.c's rules over both views' moves. The tabu attribute: x leaving its place after a (on its
// machine or in its job) forbids x to stand right after a again; first place: entry N + k (machine k) or N + m + j.
typedef struct {
    Osp *O; long *tab; int L;
    int *path, *work, *best; FjMove *moves, *two; unsigned char *vw;
    int bestc; long since, it, cutoff, *itg; uint64_t rng;
} OspSearch;

static OspSearch *osp_search_new(Osp *O, long *tab, long *itg, long cutoff, uint64_t seed, int *best_state) {
    OspSearch *X = calloc(1, sizeof(OspSearch));
    X->O = O; X->tab = tab; X->itg = itg; X->cutoff = cutoff; X->rng = shop_seed(seed);
    const int big = O->n > O->m ? O->n : O->m, small = O->n > O->m ? O->m : O->n;
    X->L = 10 + big / small;
    X->path = malloc(sizeof(int) * O->N); X->work = malloc(sizeof(int) * 3 * O->N);
    X->moves = malloc(sizeof(FjMove) * (size_t)12 * O->N); X->two = malloc(sizeof(FjMove) * (size_t)12 * O->N); X->vw = malloc((size_t)12 * O->N);
    X->best = best_state; X->bestc = O->F->cmax; osp_store(O, best_state);
    return X;
}
static void osp_search_free(OspSearch *X) { free(X->two); free(X->vw); free(X->path); free(X->work); free(X->moves); free(X); }

static inline long *osp_tab(const OspSearch *X, int t, int x, int a, int k) {
    const Osp *O = X->O;
    return X->tab + (size_t)x * (O->N + O->m + O->n) + (a >= 0 ? a : O->N + (t ? O->m : 0) + k);
}

// A critical path drawn: its last operation among those ending at the makespan, each step back to a predecessor that
// attains the head, ties drawn (an open shop's schedules tie often, and a fixed choice keeps returning one path).
static int osp_critical(const Fj *F, int *path, uint64_t *rng) {
    int x = -1, seen = 0;
    for (int j = 0; j < F->n; j++) { int o = F->last[j]; if (F->r[o] + F->dur[o] == F->cmax && rng_below(rng, ++seen) == 0) x = o; }
    *F->work += SHOP_C_CRITJOB * (uint64_t)F->n;
    int len = 0;
    while (x >= 0) {
        path[len++] = x;
        int mp = F->mp[x], jp = F->jp[x], a = mp >= 0 && fj_end(F, mp) == F->r[x], b = jp >= 0 && fj_end(F, jp) == F->r[x];
        x = a && b ? (rng_below(rng, 2) ? mp : jp) : a ? mp : b ? jp : -1;
    }
    for (int i = 0; i < len / 2; i++) { int t = path[i]; path[i] = path[len - 1 - i]; path[len - 1 - i] = t; }
    *F->work += SHOP_C_CRIT * (uint64_t)len;
    return len;
}

// fjsp.c's reassignment carried to both orders: a critical operation x taken out of its machine's and its job's order,
// the heads and tails of what is left by one pass, then the pair of places (one in each order) whose path through x is
// shortest, among those that cannot close a cycle (each new successor ending after each new predecessor's head). With x
// out, the makespan after the move is exact: the longer of what is left and the path through x. Appends the moves
// (machine part in moves, job part in two), returns their count; the state is unchanged on return.
static int osp_reinsert(Osp *O, const int *path, int plen, FjMove *moves, FjMove *two, unsigned char *vw, uint64_t *rng) {
    Fj *F = O->F, *T = O->T;
    const int n = O->n, m = O->m, N = O->N;
    int nm = 0;
    for (int c = 0; c < plen; c++) {
        const int x = path[c], k = F->mach[x], j = T->mach[x], pm0 = F->pos[x], pj0 = T->pos[x];
        int *sm = F->seq + (size_t)k * N, *sj = T->seq + (size_t)j * N;
        memmove(sm + pm0, sm + pm0 + 1, sizeof(int) * (n - pm0 - 1)); F->cnt[k]--;
        memmove(sj + pj0, sj + pj0 + 1, sizeof(int) * (m - pj0 - 1)); T->cnt[j]--;
        fj_reindex(F, k); fj_reindex(T, j); F->mp[x] = F->ms[x] = F->jp[x] = F->js[x] = -1;
        F->last[j] = sj[m - 2];
        if (fj_eval(F)) {
            int rest = 0;
            for (int o = 0; o < N; o++) if (o != x) { int e = F->r[o] + F->dur[o] + F->q[o]; if (e > rest) rest = e; }
            int best = -1, bm = 0, bj = 0, ties = 0;
            for (int a = 0; a < n; a++) {
                const int am = a ? sm[a - 1] : -1, bmo = a < n - 1 ? sm[a] : -1;
                for (int b = 0; b < m; b++) {
                    if (a == pm0 && b == pj0) continue;
                    const int aj = b ? sj[b - 1] : -1, bjo = b < m - 1 ? sj[b] : -1;
                    if (am >= 0 && bjo >= 0 && !(fj_end(F, bjo) > F->r[am])) continue;
                    if (aj >= 0 && bmo >= 0 && !(fj_end(F, bmo) > F->r[aj])) continue;
                    int h1 = fj_end(F, am), h2 = fj_end(F, aj), q1 = fj_tail(F, bmo), q2 = fj_tail(F, bjo);
                    int len = (h1 > h2 ? h1 : h2) + F->dur[x] + (q1 > q2 ? q1 : q2);
                    if (best < 0 || len < best) { best = len; bm = a; bj = b; ties = 1; }
                    else if (len == best && rng_below(rng, ++ties) == 0) { bm = a; bj = b; }
                }
            }
            *F->work += SHOP_C_OK * (uint64_t)n * m / 4 + (uint64_t)N;
            if (best >= 0) { vw[nm] = 2; two[nm] = (FjMove){x, j, bj, 0}; moves[nm++] = (FjMove){x, k, bm, best > rest ? best : rest}; }
        }
        memmove(sm + pm0 + 1, sm + pm0, sizeof(int) * (n - 1 - pm0)); sm[pm0] = x; F->cnt[k]++;
        memmove(sj + pj0 + 1, sj + pj0, sizeof(int) * (m - 1 - pj0)); sj[pj0] = x; T->cnt[j]++;
        fj_reindex(F, k); fj_reindex(T, j); osp_last(O, j);
    }
    fj_eval(F);
    return nm;
}

// A move of either kind applied (undo: its old places, *u) or undone.
static void osp_do(Osp *O, const FjMove *M, const FjMove *two, int t, int *u) {
    if (t < 2) { u[0] = osp_apply(O, t, M); return; }
    u[0] = osp_apply(O, 0, M); u[1] = osp_apply(O, 1, two);
}
static void osp_undo(Osp *O, const FjMove *M, const FjMove *two, int t, int k0, int j0, const int *u) {
    if (t < 2) { FjMove b = {M->x, k0, u[0], 0}; osp_apply(O, t, &b); return; }
    FjMove bj = {M->x, j0, u[1], 0}, bm = {M->x, k0, u[0], 0};
    osp_apply(O, 1, &bj); osp_apply(O, 0, &bm);
}

static int osp_search_run(OspSearch *X, uint64_t until) {
    Osp *O = X->O; Fj *F = O->F;
    for (; X->since < X->cutoff; X->it++) {
        if (*F->work >= until) return 0;
        int plen = osp_draw ? osp_critical(F, X->path, &X->rng) : fj_critical(F, X->path);
        int n1 = fj_moves(F, X->path, plen, X->moves, X->work, 0);
        int nm = n1 + fj_moves(O->T, X->path, plen, X->moves + n1, X->work, 0), nt = nm;
        memset(X->vw, 0, n1); memset(X->vw + n1, 1, nt - n1);
        if (osp_ins) nm += osp_reinsert(O, X->path, plen, X->moves + nm, X->two + nm, X->vw + nm, &X->rng);
        if (nm == 0) return 1;   // no move: the path is one operation, or alternates with no block of two
        const long now = *X->itg;
        for (;;) {
            int pick = -1, bestest = 0, ties = 0, admissible = 0;
            for (int i = 0; i < nm; i++) {
                FjMove *M = &X->moves[i];
                if (M->est == 0x7fffffff) continue;
                const int t = X->vw[i];
                *F->work += SHOP_C_ARCRD;
                if (*osp_tab(X, t & 1, M->x, fj_new_pred(t == 1 ? O->T : F, M), M->k) > now && !(M->est < X->bestc)) continue;
                admissible++;
                if (pick < 0 || M->est < bestest) { pick = i; bestest = M->est; ties = 1; }
                else if (M->est == bestest && rng_below(&X->rng, ++ties) == 0) pick = i;
            }
            if (!admissible || (shop_kick && X->since > 0 && X->since % shop_kick == 0)) {
                int live = 0;
                for (int i = 0; i < nm; i++) if (X->moves[i].est != 0x7fffffff && rng_below(&X->rng, ++live) == 0) pick = i;
                if (!live) return 1;
            }
            FjMove *M = &X->moves[pick];
            const int t = X->vw[pick];
            Fj *V = t == 1 ? O->T : F;
            const int x = M->x, k0 = V->mach[x], a0 = V->mp[x], j0 = O->T->mach[x];
            int u[2]; osp_do(O, M, X->two + pick, t, u);
            if (fj_eval(F)) {
                long tenure = X->L + rng_below(&X->rng, X->L / 2 + 1);
                *osp_tab(X, t & 1, x, a0, k0) = now + tenure;
                break;
            }
            osp_undo(O, M, X->two + pick, t, k0, j0, u); fj_eval(F);
            M->est = 0x7fffffff;
        }
        (*X->itg)++;
        if (F->cmax < X->bestc) { X->bestc = F->cmax; osp_store(O, X->best); X->since = 0; }
        else X->since++;
    }
    return 1;
}

static int osp_pool_offer(const Osp *O, int P, int *pool, int *pcost, long *dm, const int *t, int c, int *work, uint64_t *count) {
    const int S2 = 2 * O->N;
    int filled = 0, worst = -1;
    for (int i = 0; i < P; i++) filled += pcost[i] < 0x7fffffff;
    for (int i = 0; i < filled; i++) if (osp_dist(O, t, pool + (long)i * S2, work, count) == 0) return 0;
    if (filled < P) worst = filled;
    else { worst = 0; for (int i = 1; i < P; i++) if (pcost[i] > pcost[worst]) worst = i; if (c >= pcost[worst]) return 0; }
    pcost[worst] = c; memcpy(pool + (long)worst * S2, t, sizeof(int) * S2);
    for (int i = 0; i < P; i++) dm[worst * P + i] = dm[i * P + worst] = i == worst ? 0 : osp_dist(O, t, pool + (long)i * S2, work, count);
    return 1;
}

// The restart machine, fjsp.c's FjRelink over open-shop states, with the same phases and counts.
typedef struct {
    int P, S2; long cutoff, itg, st[4];
    int *pool, *pcost; long *dm, *tab; const int *p;
    int *t, *best, *work, *A, *B, *posM, *posJ;
    uint64_t rng, clock;
    int phase; OspSearch *X; Osp *F, *W;
    long d, alpha, beta, walked, s2, si; int bestc;
} OspRelink;

OspRelink *pfa_openshop_relink_new(int n, int m, const int *p, long cutoff, int P, int *pool, int *pcost, long *dm) {
    OspRelink *R = calloc(1, sizeof(OspRelink));
    R->F = osp_new(n, m, p, &R->clock); R->W = osp_new(n, m, p, &R->clock);
    const int N = n * m;
    R->P = P; R->S2 = 2 * N; R->cutoff = cutoff; R->pool = pool; R->pcost = pcost; R->dm = dm; R->p = p;
    R->tab = calloc((size_t)N * (N + m + n), sizeof(long));
    R->t = malloc(sizeof(int) * 2 * N); R->best = malloc(sizeof(int) * 2 * N); R->work = malloc(sizeof(int) * 3 * N);
    R->A = malloc(sizeof(int) * 2 * N); R->B = malloc(sizeof(int) * 2 * N); R->posM = malloc(sizeof(int) * N); R->posJ = malloc(sizeof(int) * N);
    R->itg = 1;
    return R;
}
void pfa_openshop_relink_seed(OspRelink *R, uint64_t seed) { R->rng = shop_seed(seed); }
uint64_t pfa_openshop_relink_work(const OspRelink *R) { return R->clock; }
int pfa_openshop_relink_busy(const OspRelink *R) { return R->phase != RL_START; }
void pfa_openshop_relink_stats(const OspRelink *R, long *out) { memcpy(out, R->st, sizeof(R->st)); }
void pfa_openshop_relink_free(OspRelink *R) {
    if (R->X) osp_search_free(R->X);
    osp_free(R->F); osp_free(R->W); free(R->tab);
    free(R->t); free(R->best); free(R->work); free(R->A); free(R->B); free(R->posM); free(R->posJ); free(R);
}

static void osp_search_from(OspRelink *R, long cutoff) {
    osp_load(R->F, R->t);
    if (!fj_eval(R->F->F)) abort();   // a restart's state is acyclic by construction
    R->X = osp_search_new(R->F, R->tab, &R->itg, cutoff, rng_next(&R->rng), R->best);
}

long pfa_openshop_relink_run(OspRelink *R, long restarts, uint64_t until) {
    const int P = R->P, S2 = R->S2, N = R->F->N, n = R->F->n, m = R->F->m;
    long ended = 0;
    while (ended < restarts) {
        if (R->clock >= until) return ended;
        switch (R->phase) {
        case RL_START: {
            int filled = 0;
            for (int i = 0; i < P; i++) filled += R->pcost[i] < 0x7fffffff;
            if (filled < P || filled < 2) {   // the pool fills first: the first member the best of SHOP_STARTS rule-1 draws, the rest drawn by either rule
                if (filled == 0) {
                    int bc = 0x7fffffff;
                    for (int d = 0; d < SHOP_STARTS; d++) {
                        osp_construct(R->F, R->p, &R->rng, 1, R->A); osp_load(R->F, R->A); fj_eval(R->F->F);
                        if (R->F->F->cmax < bc) { bc = R->F->F->cmax; memcpy(R->t, R->A, sizeof(int) * S2); }
                    }
                } else osp_construct(R->F, R->p, &R->rng, rng_below(&R->rng, 2), R->t);
                osp_search_from(R, R->cutoff); R->phase = RL_LONG;
                break;
            }
            int ia = rng_below(&R->rng, filled), ib;
            do { ib = rng_below(&R->rng, filled); } while (ib == ia);
            R->si = R->cutoff / 25 > 50 ? R->cutoff / 25 : 50;
            memcpy(R->A, R->pool + (long)ia * S2, sizeof(int) * S2); memcpy(R->B, R->pool + (long)ib * S2, sizeof(int) * S2);
            R->d = osp_dist(R->F, R->A, R->B, R->work, &R->clock);
            R->alpha = R->d / 5 > 1 ? R->d / 5 : 1; R->beta = R->d / 10 > 2 ? R->d / 10 : 2;
            for (int k = 0; k < m; k++) for (int i = 0; i < n; i++) R->posM[R->B[k * n + i]] = i;
            for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) R->posJ[R->B[N + j * m + i]] = i;
            osp_load(R->W, R->A); fj_eval(R->W->F);
            R->bestc = 0x7fffffff; R->walked = 0; R->s2 = 0; R->phase = RL_ALPHA;
            break;
        }
        case RL_ALPHA:
            if (R->s2 < R->alpha) { if (osp_relink_step(R->W, R->posM, R->posJ, &R->rng) <= 0) R->phase = RL_POINT; else { R->walked++; R->s2++; } }
            else R->phase = RL_POINT;
            break;
        case RL_POINT:
            if (R->walked <= R->d - R->alpha) { osp_store(R->W, R->t); osp_search_from(R, R->si); R->phase = RL_SHORT; }
            else R->phase = RL_FINAL;
            break;
        case RL_SHORT: {
            if (!osp_search_run(R->X, until)) return ended;
            int c = R->X->bestc; R->st[1] += R->X->it; osp_search_free(R->X); R->X = NULL;
            if (c < R->bestc) { R->bestc = c; memcpy(R->t, R->best, sizeof(int) * S2); }
            R->s2 = 0; R->phase = RL_BETA;
            break;
        }
        case RL_BETA:
            if (R->s2 < R->beta) { if (osp_relink_step(R->W, R->posM, R->posJ, &R->rng) <= 0) R->phase = RL_FINAL; else { R->walked++; R->s2++; } }
            else R->phase = RL_POINT;
            break;
        case RL_FINAL:
            R->st[2] += R->walked;
            if (R->bestc == 0x7fffffff) memcpy(R->t, R->A, sizeof(int) * S2);
            osp_search_from(R, R->cutoff); R->phase = RL_LONG;
            break;
        case RL_LONG: {
            if (!osp_search_run(R->X, until)) return ended;
            int c = R->X->bestc; R->st[1] += R->X->it; osp_search_free(R->X); R->X = NULL;
            R->st[3] += osp_pool_offer(R->F, P, R->pool, R->pcost, R->dm, R->best, c, R->work, &R->clock);
            R->st[0]++; ended++; R->phase = RL_START;
            break;
        }
        }
    }
    return ended;
}

// A run cut before its first restart ended: the search's best offered to the empty pool.
void pfa_openshop_relink_flush(OspRelink *R) {
    int filled = 0;
    for (int i = 0; i < R->P; i++) filled += R->pcost[i] < 0x7fffffff;
    if (!filled && R->X) osp_pool_offer(R->F, R->P, R->pool, R->pcost, R->dm, R->best, R->X->bestc, R->work, &R->clock);
}

int pfa_openshop_relink_offer(OspRelink *R, const int *state, int cost) {
    return osp_pool_offer(R->F, R->P, R->pool, R->pcost, R->dm, state, cost, R->work, &R->clock);
}

// The start times of a state (start, N), its makespan returned; -1 when an order is not a permutation of its machine's
// or job's operations or the orders are cyclic.
int pfa_openshop_schedule(int n, int m, const int *p, const int *state, int *start) {
    const int N = n * m;
    for (int k = 0; k < m; k++) for (int i = 0; i < n; i++) { int o = state[k * n + i]; if (o < 0 || o >= N || o % m != k) return -1; }
    for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) { int o = state[N + j * m + i]; if (o < 0 || o >= N || o / m != j) return -1; }
    int *seen = calloc(2 * N, sizeof(int)), bad = 0;
    for (int i = 0; i < N; i++) { bad |= seen[state[i]]++; bad |= seen[N + state[N + i]]++; }
    free(seen);
    if (bad) return -1;
    uint64_t clock = 0;
    Osp *O = osp_new(n, m, p, &clock);
    osp_load(O, state);
    int c = fj_eval(O->F) ? O->F->cmax : -1;
    if (c >= 0) memcpy(start, O->F->r, sizeof(int) * N);
    osp_free(O);
    return c;
}
