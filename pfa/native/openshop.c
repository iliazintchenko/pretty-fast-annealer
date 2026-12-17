// The open shop: n jobs, m machines, operation o = j*m + k of job j on machine k for p[o]; the order of a job's
// operations is free as well as every machine's. The state is both families of orders; the makespan is the longest
// path of the disjunctive graph whose every operation has a machine and a job neighbour on each side. fjsp.c's kernel
// on two views of one graph: F, machines as fjsp's machines and the job orders as its (now changing) job links, and T,
// the transpose, jobs as machines, sharing F's heads, tails and durations with its links crossed. A critical path's
// blocks are runs on one machine (F) or on one job (T); N7's moves and estimates and Balas and Vazacopoulos's test
// apply to both unchanged, the job orders priced inside the same moves. A stalled search escapes by a region move
// (osp_region: the critical operations near a time re-solved by branch and bound). The loop is fjsp.c's path
// relinking, its step an adjacent pair inverted relative to the other member on a machine or in a job. A state is 2N
// ints: the machines' orders (n each), then the jobs' orders (m each). The clock is shop.c's (SHOP_C_*).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int n, m, N, lb;   // lb: the largest job or machine total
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
    for (int j = 0; j < n; j++) { int s = 0; for (int k = 0; k < m; k++) s += p[j * m + k]; if (s > O->lb) O->lb = s; }
    for (int k = 0; k < m; k++) { int s = 0; for (int j = 0; j < n; j++) s += p[j * m + k]; if (s > O->lb) O->lb = s; }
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

typedef struct OspBB OspBB;
#define OSP_RK 16          // a region: up to OSP_RK critical operations nearest a drawn time, then half as many of any slack
#define OSP_RNODES 2000    // a region's tree: nodes at most
#define OSP_RTRIES 20      // regions tried at a stall before the search ends
#define OSP_RJUMPS 10      // escapes per search (a region of lower makespan resets the count)
static OspBB *osp_bb_new(const Osp *O, int kmax);
static void osp_bb_free(OspBB *B);

// The tabu search, fjsp.c's rules over both views' moves. The tabu attribute: x leaving its place after a (on its
// machine or in its job) forbids x to stand right after a again; first place: entry N + k (machine k) or N + m + j.
typedef struct {
    Osp *O; FjTabu *tab; int L;
    int *path, *work, *best; FjMove *moves, *two; unsigned char *vw; ShopRun *runs;
    int bestc; long since, it, cutoff, *itg; uint64_t rng;
    OspBB *B; int esc;
} OspSearch;

static OspSearch *osp_search_new(Osp *O, FjTabu *tab, long *itg, long cutoff, uint64_t seed, int *best_state) {
    OspSearch *X = calloc(1, sizeof(OspSearch));
    X->O = O; X->tab = tab; X->itg = itg; X->cutoff = cutoff; X->rng = shop_seed(seed);
    const int big = O->n > O->m ? O->n : O->m, small = O->n > O->m ? O->m : O->n;
    X->L = 10 + big / small;
    X->path = malloc(sizeof(int) * O->N); X->work = malloc(sizeof(int) * 3 * O->N);
    X->moves = malloc(sizeof(FjMove) * (size_t)12 * O->N); X->two = malloc(sizeof(FjMove) * (size_t)12 * O->N); X->vw = malloc((size_t)12 * O->N);
    X->runs = malloc(sizeof(ShopRun) * 5 * (O->N + 2));
    X->best = best_state; X->bestc = O->F->cmax; osp_store(O, best_state);
    X->B = osp_bb_new(O, OSP_RK);
    return X;
}
static void osp_search_free(OspSearch *X) { osp_bb_free(X->B); free(X->two); free(X->vw); free(X->path); free(X->work); free(X->moves); free(X->runs); free(X); }

static inline uint64_t osp_tab(const OspSearch *X, int t, int x, int a, int k) {   // the attribute, in fjsp.c's FjTabu
    const Osp *O = X->O;
    return (uint64_t)x * (O->N + O->m + O->n) + (a >= 0 ? a : O->N + (t ? O->m : 0) + k);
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

// One operation taken out of both its orders (its links cut), or put back at position a on its machine, b in its job.
static void osp_take(Osp *O, int x) {
    Fj *F = O->F, *T = O->T;
    const int N = O->N, k = F->mach[x], j = T->mach[x], pm = F->pos[x], pj = T->pos[x];
    int *sm = F->seq + (size_t)k * N, *sj = T->seq + (size_t)j * N;
    memmove(sm + pm, sm + pm + 1, sizeof(int) * (F->cnt[k] - pm - 1)); F->cnt[k]--;
    memmove(sj + pj, sj + pj + 1, sizeof(int) * (T->cnt[j] - pj - 1)); T->cnt[j]--;
    fj_reindex(F, k); fj_reindex(T, j); F->mp[x] = F->ms[x] = F->jp[x] = F->js[x] = -1;
}
static void osp_put(Osp *O, int x, int a, int b) {
    Fj *F = O->F, *T = O->T;
    const int N = O->N, k = F->mach[x], j = T->mach[x];
    int *sm = F->seq + (size_t)k * N, *sj = T->seq + (size_t)j * N;
    memmove(sm + a + 1, sm + a, sizeof(int) * (F->cnt[k] - a)); sm[a] = x; F->cnt[k]++;
    memmove(sj + b + 1, sj + b, sizeof(int) * (T->cnt[j] - b)); sj[b] = x; T->cnt[j]++;
    fj_reindex(F, k); fj_reindex(T, j);
}

// The region move: k operations taken out of both their orders and put back by a depth-first branch and bound over
// insertions. At a node (heads and tails of the partial schedule by one pass) each operation left is priced at every
// acyclic pair of places (machine, job), the path through it from heads and tails; the bound is the partial makespan
// and each left operation's shortest such path (inserting never shortens a path). The operation whose shortest path
// is longest is branched on, its places in increasing length, those not below the incumbent cut. A leaf equal to the
// schedule the region was cut from (orig) is not kept.
struct OspBB {
    int *rem, nr, *cand, stride, U, found, *best, *orig, *path, *mk, *jb, *tmp;
    long nodes;
};

static OspBB *osp_bb_new(const Osp *O, int kmax) {
    OspBB *B = calloc(1, sizeof(OspBB));
    B->stride = 3 * (O->n + 1) * (O->m + 1);
    B->rem = malloc(sizeof(int) * 2 * kmax); B->cand = malloc(sizeof(int) * (size_t)B->stride * 2 * kmax);
    B->best = malloc(sizeof(int) * 2 * O->N); B->orig = malloc(sizeof(int) * 2 * O->N); B->path = malloc(sizeof(int) * O->N);
    B->mk = malloc(sizeof(int) * O->N); B->jb = malloc(sizeof(int) * O->N); B->tmp = malloc(sizeof(int) * 2 * O->N);
    return B;
}
static void osp_bb_free(OspBB *B) { free(B->rem); free(B->cand); free(B->best); free(B->orig); free(B->path); free(B->mk); free(B->jb); free(B->tmp); free(B); }

// x's places below U on the partial schedule as (length, a, b) triples into c (c NULL: none listed); returns the
// shortest length (0x7fffffff: none below U) and the count in *nc. Acyclicity exact: by one backward pass over the
// topological order, mk[o] the first place on x's machine and jb[o] the first in x's job that o reaches; a pair
// closes a cycle when the new job successor reaches the new machine predecessor, or the new machine successor the
// new job predecessor (heads drop as operations leave, so the heads' test refuses too much here). Operations out of
// the orders reach nothing and are reached by none.
static int osp_places(const Osp *O, OspBB *B, int x, int U, int *c, int *nc) {
    const Fj *F = O->F, *T = O->T;
    const int N = O->N, k = F->mach[x], j = T->mach[x], ck = F->cnt[k], cj = T->cnt[j];
    const int *sm = F->seq + (size_t)k * N, *sj = T->seq + (size_t)j * N;
    int best = 0x7fffffff, cnt = 0, *mk = B->mk, *jb = B->jb;
    *F->work += SHOP_C_OK * (uint64_t)(ck + 1) * (cj + 1) / 4 + SHOP_C_PASS * (uint64_t)N;
    for (int i = N - 1; i >= 0; i--) {
        const int o = F->topo[i], s1 = F->js[o], s2 = F->ms[o];
        int u = F->mach[o] == k ? F->pos[o] : N, v = T->mach[o] == j ? T->pos[o] : N;
        if (s1 >= 0) { if (mk[s1] < u) u = mk[s1]; if (jb[s1] < v) v = jb[s1]; }
        if (s2 >= 0) { if (mk[s2] < u) u = mk[s2]; if (jb[s2] < v) v = jb[s2]; }
        mk[o] = u; jb[o] = v;
    }
    for (int a = 0; a <= ck; a++) {
        const int am = a ? sm[a - 1] : -1, bmo = a < ck ? sm[a] : -1, h1 = fj_end(F, am), q1 = fj_tail(F, bmo);
        if (h1 + F->dur[x] + q1 >= U) continue;
        for (int b = 0; b <= cj; b++) {
            const int aj = b ? sj[b - 1] : -1, bjo = b < cj ? sj[b] : -1;
            if (am >= 0 && bjo >= 0 && mk[bjo] <= a - 1) continue;
            if (aj >= 0 && bmo >= 0 && jb[bmo] <= b - 1) continue;
            const int h2 = fj_end(F, aj), q2 = fj_tail(F, bjo);
            const int len = (h1 > h2 ? h1 : h2) + F->dur[x] + (q1 > q2 ? q1 : q2);
            if (len >= U) continue;
            if (len < best) best = len;
            if (c) { c[3 * cnt] = len; c[3 * cnt + 1] = a; c[3 * cnt + 2] = b; }
            cnt++;
        }
    }
    *nc = cnt;
    return best;
}

static void osp_bb(Osp *O, OspBB *B, int depth) {
    Fj *F = O->F;
    if (B->nodes <= 0) return;
    B->nodes--;
    if (!fj_eval(F) || F->cmax >= B->U) return;
    if (B->nr == 0) {   // a leaf: kept unless it is the schedule the region was cut from
        osp_store(O, B->tmp);
        if (memcmp(B->tmp, B->orig, sizeof(int) * 2 * O->N)) { B->U = F->cmax; memcpy(B->best, B->tmp, sizeof(int) * 2 * O->N); B->found = 1; }
        return;
    }
    int pick = -1, pv = -1, nc;
    for (int i = 0; i < B->nr; i++) {
        const int v = osp_places(O, B, B->rem[i], B->U, NULL, &nc);
        if (v == 0x7fffffff) return;
        if (v > pv) { pv = v; pick = i; }
    }
    const int x = B->rem[pick];
    int *c = B->cand + (size_t)B->stride * depth;
    osp_places(O, B, x, B->U, c, &nc);
    for (int i = 1; i < nc; i++) {   // increasing length
        int t0 = c[3 * i], t1 = c[3 * i + 1], t2 = c[3 * i + 2], h = i - 1;
        while (h >= 0 && c[3 * h] > t0) { c[3 * h + 3] = c[3 * h]; c[3 * h + 4] = c[3 * h + 1]; c[3 * h + 5] = c[3 * h + 2]; h--; }
        c[3 * h + 3] = t0; c[3 * h + 4] = t1; c[3 * h + 5] = t2;
    }
    *F->work += SHOP_C_STEP * (uint64_t)nc;
    B->rem[pick] = B->rem[--B->nr];
    for (int i = 0; i < nc && c[3 * i] < B->U && B->nodes > 0; i++) {
        osp_put(O, x, c[3 * i + 1], c[3 * i + 2]);
        osp_bb(O, B, depth + 1);
        osp_take(O, x);
    }
    B->rem[B->nr++] = B->rem[pick]; B->rem[pick] = x;
}

// One region move on the current schedule (heads and tails current): a time drawn, the k critical operations nearest
// it (every critical path runs through it) and k / 2 more of any slack nearest it, re-solved by osp_bb with the
// incumbent at the makespan plus one: the schedule left is the first different one of no greater makespan, improved
// while nodes last, or the current one. Returns 1 when the schedule changed.
static inline int osp_near(const Fj *F, int o, int t) { const int e = F->r[o] + F->dur[o]; return F->r[o] > t ? F->r[o] - t : e < t ? t - e : 0; }
static int osp_region(Osp *O, OspBB *B, uint64_t *rng) {
    Fj *F = O->F;
    const int N = O->N;
    if (F->cmax <= 0) return 0;
    const int t = rng_below(rng, F->cmax);
    int *d = B->path, k = 2 + rng_below(rng, OSP_RK - 1), cand = 0, nr = 0;
    for (int o = 0; o < N; o++) { d[o] = F->r[o] + F->dur[o] + F->q[o] < F->cmax ? -1 : osp_near(F, o, t); cand += d[o] >= 0; }
    if (k > cand) k = cand;
    for (int pass = 0; pass < 2; pass++) {
        const int want = pass ? k + k / 2 : k;
        if (pass) for (int o = 0; o < N; o++) if (d[o] == -1) d[o] = osp_near(F, o, t);
        for (; nr < want; nr++) {
            int bo = -1, ties = 0;
            for (int o = 0; o < N; o++) {
                if (d[o] < 0) continue;
                if (bo < 0 || d[o] < d[bo]) { bo = o; ties = 1; } else if (d[o] == d[bo] && rng_below(rng, ++ties) == 0) bo = o;
            }
            if (bo < 0) break;
            B->rem[nr] = bo; d[bo] = -2;
        }
    }
    *F->work += SHOP_C_STEP * (uint64_t)N * (nr + 2);
    osp_store(O, B->orig);
    B->U = F->cmax + 1; B->found = 0; B->nodes = OSP_RNODES; B->nr = nr;
    for (int i = 0; i < nr; i++) osp_take(O, B->rem[i]);
    osp_bb(O, B, 0);
    for (int kk = 0; kk < O->m; kk++) F->cnt[kk] = O->n;
    for (int j = 0; j < O->n; j++) O->T->cnt[j] = O->m;
    osp_load(O, B->found ? B->best : B->orig);
    fj_eval(F);
    return B->found;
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

// The stalled search's escape: its best schedule re-solved over regions (OSP_RTRIES at most) until one changes it; the
// search goes on from there (a lower makespan its new best and the escapes counted afresh).
static int osp_escape(OspSearch *X) {
    Osp *O = X->O;
    if (X->esc >= OSP_RJUMPS || X->bestc <= O->lb) return 0;
    osp_load(O, X->best);
    fj_eval(O->F);
    for (int t = 0; t < OSP_RTRIES; t++)
        if (osp_region(O, X->B, &X->rng)) {
            X->esc++; X->since = 0;
            if (O->F->cmax < X->bestc) { X->bestc = O->F->cmax; osp_store(O, X->best); X->esc = 0; }
            return 1;
        }
    return 0;
}

static int osp_search_run(OspSearch *X, uint64_t until) {
    Osp *O = X->O; Fj *F = O->F;
    for (;; X->it++) {
        if (X->since >= X->cutoff && !osp_escape(X)) break;
        if (*F->work >= until) return 0;

        int plen = osp_critical(F, X->path, &X->rng);
        int n1 = fj_moves(F, X->path, plen, X->moves, X->work, X->runs, 0);
        int nm = n1 + fj_moves(O->T, X->path, plen, X->moves + n1, X->work, X->runs, 0), nt = nm;
        memset(X->vw, 0, n1); memset(X->vw + n1, 1, nt - n1);
        nm += osp_reinsert(O, X->path, plen, X->moves + nm, X->two + nm, X->vw + nm, &X->rng);
        if (nm == 0) return 1;   // no move: the path is one operation, or alternates with no block of two
        const long now = *X->itg;
        for (;;) {
            int pick = -1, bestest = 0, ties = 0, admissible = 0;
            for (int i = 0; i < nm; i++) {
                FjMove *M = &X->moves[i];
                if (M->est == 0x7fffffff) continue;
                const int t = X->vw[i];
                *F->work += SHOP_C_ARCRD;
                if (fj_tabu_get(X->tab, osp_tab(X, t & 1, M->x, fj_new_pred(t == 1 ? O->T : F, M), M->k)) > now && !(M->est < X->bestc)) continue;
                admissible++;
                if (pick < 0 || M->est < bestest) { pick = i; bestest = M->est; ties = 1; }
                else if (M->est == bestest && rng_below(&X->rng, ++ties) == 0) pick = i;
            }
            if (!admissible || (X->since > 0 && X->since % SHOP_KICK == 0)) {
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
                fj_tabu_set(X->tab, osp_tab(X, t & 1, x, a0, k0), now + tenure, now);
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

// shop_loop.c's pool offer over open-shop states, charged osp_dist's count a member compared and a slot.
static int osp_pool_offer(const Osp *O, int P, int *pool, int *pcost, const int *t, int c, uint64_t *count) {
    const int S2 = 2 * O->N;
    const uint64_t arc = SHOP_C_ARC(O->N) * (uint64_t)O->N * 2;
    int filled = 0, worst = -1;
    for (int i = 0; i < P; i++) filled += pcost[i] < 0x7fffffff;
    for (int i = 0; i < filled; i++) { *count += arc; if (!memcmp(t, pool + (long)i * S2, sizeof(int) * S2)) return 0; }
    if (filled < P) worst = filled;
    else { worst = 0; for (int i = 1; i < P; i++) if (pcost[i] > pcost[worst]) worst = i; if (c >= pcost[worst]) return 0; }
    pcost[worst] = c; memcpy(pool + (long)worst * S2, t, sizeof(int) * S2);
    *count += arc * (uint64_t)(P - 1);
    return 1;
}

// The restart machine, fjsp.c's FjRelink over open-shop states, with the same phases and counts.
typedef struct {
    int P, S2; long cutoff, itg, st[4];
    int *pool, *pcost; FjTabu *tab; const int *p;
    int *t, *best, *work, *A, *B, *posM, *posJ;
    uint64_t rng, clock;
    int phase; OspSearch *X; Osp *F, *W;
    long d, alpha, beta, walked, s2, si; int bestc;
} OspRelink;

OspRelink *pfa_openshop_relink_new(int n, int m, const int *p, long cutoff, int P, int *pool, int *pcost) {
    OspRelink *R = calloc(1, sizeof(OspRelink));
    R->F = osp_new(n, m, p, &R->clock); R->W = osp_new(n, m, p, &R->clock);
    const int N = n * m;
    R->P = P; R->S2 = 2 * N; R->cutoff = cutoff; R->pool = pool; R->pcost = pcost; R->p = p;
    R->tab = fj_tabu_new();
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
    osp_free(R->F); osp_free(R->W); fj_tabu_free(R->tab);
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
            R->st[3] += osp_pool_offer(R->F, P, R->pool, R->pcost, R->best, c, &R->clock);
            R->st[0]++; ended++; R->phase = RL_START;
            break;
        }
        }
    }
    return ended;
}

// A run cut inside a search (escapes make searches long): the search's best offered to the pool.
void pfa_openshop_relink_flush(OspRelink *R) {
    if (R->X) osp_pool_offer(R->F, R->P, R->pool, R->pcost, R->best, R->X->bestc, &R->clock);
}

// The lowest schedule the relink holds, its pool's or the search's in flight (a long search can run for most of a
// run before it offers its best to the pool): its makespan returned (0x7fffffff: none) and its orders into state.
int pfa_openshop_relink_best(const OspRelink *R, int *state) {
    int i = 0;
    for (int k = 1; k < R->P; k++) if (R->pcost[k] < R->pcost[i]) i = k;
    if (R->X && R->X->bestc < R->pcost[i]) { memcpy(state, R->best, sizeof(int) * R->S2); return R->X->bestc; }
    if (R->pcost[i] < 0x7fffffff) memcpy(state, R->pool + (long)i * R->S2, sizeof(int) * R->S2);
    return R->pcost[i];
}

// A schedule below the in-flight search's best (the decision form's) taken by that search: it goes on from there with
// its tabu list, the schedule its best. Returns 1 when taken.
int pfa_openshop_relink_adopt(OspRelink *R, const int *state, int cost) {
    OspSearch *X = R->X;
    if (!X || cost >= X->bestc) return 0;
    osp_load(X->O, state);
    if (!fj_eval(X->O->F) || X->O->F->cmax != cost) abort();
    X->bestc = cost; osp_store(X->O, X->best); X->since = 0; X->esc = 0;
    *X->O->F->work += SHOP_C_STEP * (uint64_t)X->O->N * 2;
    return 1;
}

int pfa_openshop_relink_offer(OspRelink *R, const int *state, int cost) {
    return osp_pool_offer(R->F, R->P, R->pool, R->pcost, state, cost, &R->clock);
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

// The decision form by lazy clause generation on cd.c: is there a schedule of makespan at most T? One Boolean per pair
// of operations sharing a job or a machine, true when the first (lower index) goes first. The theory keeps heads and
// tails (longest paths over the decided orders as arcs) incrementally: each literal new on the trail since its last
// call is an arc a -> b, read in trail order over the arcs read before it: b's head raised from a's and the rise
// carried forward over b's successors (label correcting), a's tail raised from b's and carried back; each raise is
// logged, and cd.c's mark (tlow) says from which trail place the log is undone before new literals are read. A rise
// that reaches a closes a cycle (its arcs the conflict); an operation whose head, duration and tail exceed T is a
// conflict whose clause is its head path's and tail path's arcs (each operation keeps the arc that last raised it); an
// undecided pair at an operation whose head or tail rose, whose one order would close a path longer than T, is decided
// the other way, its reason the first's head path and the second's tail path. A clause learned at T holds at every
// lower T, so one solver serves the whole run; each call starts from the incumbent's orders as the phases and checks
// every operation and pair against its T once. The clock: cd.c's count, OSP_LCG_UNIT shop.c units each.
#define OSP_LCG_UNIT 40
typedef struct { int o; int32_t L; int64_t v; } LcgUndo;   // o >= 0: head[o] was v with arc L; o < 0: tail[~o]
typedef struct {
    CD *S; int n, m, N, D, np, recheck;   // recheck: T fell since the last call
    const int *p;
    int64_t *pe, TT, K, *head, *tail;   // durations and T in the theory's units (see pfa_openshop_lcg_new), heads, tails
    int *pa, *pb, *adj;          // pair v: operations pa[v] < pb[v]; adj[o D + i]: o's pairs
    int *queue, *inq, *chg, *touched, nch, cst;
    int32_t *hv, *tv, *cl;       // hv[o] (tv[o]): the arc into (out of) o that last raised its head (tail), -1 none
    uint32_t *mark, stamp, *vmark, vst; int *vpos;   // marks: a pair in the clause; an operation on the walk, its place
    int nproc, *ulim;            // trail literals read; ulim[i]: the log's length before trail literal i was read
    int32_t *arc, *mine;         // arc[v]: pair v's literal once read (-1: not read); mine[i]: the i-th literal read
    LcgUndo *log; int nlog, logcap;
    uint8_t *ph;
} OspLcg;

static inline int lcg_from(const OspLcg *G, int32_t L) { return L & 1 ? G->pb[L >> 1] : G->pa[L >> 1]; }
static inline int lcg_to(const OspLcg *G, int32_t L) { return L & 1 ? G->pa[L >> 1] : G->pb[L >> 1]; }
static inline int32_t lcg_out(const OspLcg *G, int o, int v) {   // pair v's arc out of o if read so, else -1
    const int32_t L = G->arc[v];
    return L >= 0 && lcg_from(G, L) == o ? L : -1;
}
static inline int32_t lcg_in(const OspLcg *G, int o, int v) {    // pair v's arc into o if read so, else -1
    const int32_t L = G->arc[v];
    return L >= 0 && lcg_to(G, L) == o ? L : -1;
}
static inline void lcg_add(OspLcg *G, int *k, int32_t lit) { if (G->mark[lit >> 1] != G->stamp) { G->mark[lit >> 1] = G->stamp; G->cl[(*k)++] = lit; } }
static void lcg_head(OspLcg *G, int o, int *k) { while (G->hv[o] >= 0) { int32_t L = G->hv[o]; lcg_add(G, k, L ^ 1); o = lcg_from(G, L); } }
static void lcg_tail(OspLcg *G, int o, int *k) { while (G->tv[o] >= 0) { int32_t L = G->tv[o]; lcg_add(G, k, L ^ 1); o = lcg_to(G, L); } }
static inline int lcg_over(const OspLcg *G, int o) { return G->head[o] + G->pe[o] + G->tail[o] > G->TT; }
// o's path longer than T: the conflict. Mid-way through an arc's rises the arcs that raised the heads can close a
// cycle not yet met (a's head path running into what b's rise reached): the walk that comes back to an operation
// returns that cycle's arcs instead.
static uint32_t lcg_long(OspLcg *G, CD *S, int o) {
    int k = 0;
    G->stamp++; G->vst++;
    for (int x = o, t = 0; t < 2; t++, x = o) {
        int32_t *ptr = t ? G->tv : G->hv;
        if (t) G->vst++;
        while (ptr[x] >= 0) {
            if (G->vmark[x] == G->vst) { if (t) abort(); return cd_explain(S, G->cl + G->vpos[x], k - G->vpos[x]); }   // tails rise over the arcs read, acyclic
            G->vmark[x] = G->vst; G->vpos[x] = k;
            const int32_t L = ptr[x];
            lcg_add(G, &k, L ^ 1); x = t ? lcg_to(G, L) : lcg_from(G, L);
        }
    }
    return cd_explain(S, G->cl, k);
}

static inline void lcg_set(OspLcg *G, int o, int tl, int64_t v, int32_t L) {   // a head (tl 0) or tail raised, logged
    if (G->nlog == G->logcap) { G->logcap = 2 * G->logcap + 64; G->log = realloc(G->log, sizeof(LcgUndo) * (size_t)G->logcap); }
    if (tl) { G->log[G->nlog++] = (LcgUndo){~o, G->tv[o], G->tail[o]}; G->tail[o] = v; G->tv[o] = L; }
    else { G->log[G->nlog++] = (LcgUndo){o, G->hv[o], G->head[o]}; G->head[o] = v; G->hv[o] = L; }
    if (G->chg[o] != G->cst) { G->chg[o] = G->cst; G->touched[G->nch++] = o; }
}
static void lcg_undo(OspLcg *G, int to) {
    while (G->nlog > to) {
        const LcgUndo u = G->log[--G->nlog];
        if (u.o >= 0) { G->head[u.o] = u.v; G->hv[u.o] = u.L; } else { G->tail[~u.o] = u.v; G->tv[~u.o] = u.L; }
    }
}

// The arc L (a -> b) read: heads forward from b, tails back from a, each operation raised checked against T. Returns
// a conflict clause or CD_NONE; on a conflict the caller undoes the arc's rises.
static uint32_t lcg_arc(OspLcg *G, CD *S, int32_t L) {
    const int64_t *pe = G->pe; const int D = G->D, N = G->N, a = lcg_from(G, L), b = lcg_to(G, L);
    int qh = 0, qt = 0; uint64_t w = 0; uint32_t c = CD_NONE;
    for (int pass = 0; pass < 2 && c == CD_NONE; pass++) {
        const int s = pass ? a : b;
        if (pass ? pe[b] + G->tail[b] <= G->tail[a] : G->head[a] + pe[a] <= G->head[b]) continue;
        if (pass) lcg_set(G, a, 1, pe[b] + G->tail[b], L); else lcg_set(G, b, 0, G->head[a] + pe[a], L);
        if (lcg_over(G, s)) { c = lcg_long(G, S, s); break; }
        qh = 0; qt = 1; G->queue[0] = s; G->inq[s] = 1;
        while (qh != qt && c == CD_NONE) {
            const int o = G->queue[qh]; qh = qh + 1 == N + 1 ? 0 : qh + 1; G->inq[o] = 0;
            const int64_t e = pass ? pe[o] + G->tail[o] : G->head[o] + pe[o];
            w += D;
            for (int d = 0; d < D; d++) {
                const int32_t L2 = pass ? lcg_in(G, o, G->adj[o * D + d]) : lcg_out(G, o, G->adj[o * D + d]);
                if (L2 < 0) continue;
                const int t = pass ? lcg_from(G, L2) : lcg_to(G, L2);
                if (e <= (pass ? G->tail[t] : G->head[t])) continue;
                if (!pass && t == a) {   // b reaches a: the cycle's arcs, from o back to b by the arcs that raised them, then a -> b
                    int k = 0;
                    G->stamp++;
                    lcg_add(G, &k, L2 ^ 1); lcg_add(G, &k, L ^ 1);
                    for (int x = o; x != b; x = lcg_from(G, G->hv[x])) lcg_add(G, &k, G->hv[x] ^ 1);
                    c = cd_explain(S, G->cl, k);
                    break;
                }
                lcg_set(G, t, pass, e, L2);
                if (lcg_over(G, t)) { c = lcg_long(G, S, t); break; }
                if (!G->inq[t]) { G->inq[t] = 1; G->queue[qt] = t; qt = qt + 1 == N + 1 ? 0 : qt + 1; }
            }
        }
        while (qh != qt) { G->inq[G->queue[qh]] = 0; qh = qh + 1 == N + 1 ? 0 : qh + 1; }
    }
    S->work += w;
    return c;
}

static uint32_t osp_lcg_theory(CD *S, void *ctx) {
    OspLcg *G = ctx;
    const uint8_t *val = S->val; const int N = G->N, D = G->D; const int64_t *pe = G->pe, TT = G->TT;
    if (S->tlow < G->nproc) {   // the literals read from there on are unread
        lcg_undo(G, G->ulim[S->tlow]);
        while (G->nproc > S->tlow) G->arc[G->mine[--G->nproc] >> 1] = -1;
    }
    S->tlow = 0x7fffffff;
    G->cst++; G->nch = 0;
    S->work += 2 * (uint64_t)(S->ntrail - G->nproc);
    for (; G->nproc < S->ntrail; G->nproc++) {   // an arc is read after those before it on the trail, over them alone
        const int32_t L = S->trail[G->nproc];
        G->ulim[G->nproc] = G->nlog;
        const uint32_t c = lcg_arc(G, S, L);
        if (c != CD_NONE) { lcg_undo(G, G->ulim[G->nproc]); return c; }
        G->arc[L >> 1] = L; G->mine[G->nproc] = L;
    }
    const int all = G->recheck, cnt = all ? N : G->nch;
    if (all) {   // T fell: every operation
        S->work += 2 * (uint64_t)N;
        for (int o = 0; o < N; o++) if (lcg_over(G, o)) return lcg_long(G, S, o);
        G->recheck = 0;
    }
    S->work += 3 * (uint64_t)cnt * D;
    for (int i = 0; i < cnt; i++) {
        const int o = all ? i : G->touched[i];
        for (int d = 0; d < D; d++) {
            const int v = G->adj[o * D + d];
            if (val[2 * v] != 2) continue;
            const int a = G->pa[v], b = G->pb[v], ab = G->head[a] + pe[a] + pe[b] + G->tail[b] > TT;
            if (!ab && G->head[b] + pe[b] + pe[a] + G->tail[a] <= TT) continue;
            int k = 0;
            G->stamp++;
            lcg_add(G, &k, 2 * v + ab);
            lcg_head(G, ab ? a : b, &k); lcg_tail(G, ab ? b : a, &k);
            cd_implied(S, G->cl, k);
        }
    }
    return CD_NONE;
}

OspLcg *pfa_openshop_lcg_new(int n, int m, const int *p) {
    OspLcg *G = calloc(1, sizeof(OspLcg));
    const int N = n * m, D = n + m - 2, np = N * D / 2;
    G->n = n; G->m = m; G->N = N; G->D = D; G->np = np; G->p = p;
    G->pa = malloc(sizeof(int) * np); G->pb = malloc(sizeof(int) * np); G->adj = malloc(sizeof(int) * N * D);
    int *fill = calloc(N, sizeof(int)), v = 0;
    for (int a = 0; a < N; a++) for (int b = a + 1; b < N; b++) if (a / m == b / m || a % m == b % m) {
        G->pa[v] = a; G->pb[v] = b; G->adj[a * D + fill[a]++] = v; G->adj[b * D + fill[b]++] = v; v++;
    }
    free(fill);
    G->head = calloc(N, sizeof(int64_t)); G->tail = calloc(N, sizeof(int64_t)); G->pe = malloc(sizeof(int64_t) * N);
    int zero = 0;
    for (int o = 0; o < N; o++) zero |= p[o] == 0;
    // with a zero duration each is scaled by K = N + 1 plus 1 and T by K plus N: every cycle has a positive length, and a
    // path (at most N operations) is over the scaled T exactly when it is over T
    G->K = zero ? N + 1 : 1;
    for (int o = 0; o < N; o++) G->pe[o] = (int64_t)p[o] * G->K + (zero ? 1 : 0);
    G->queue = malloc(sizeof(int) * (N + 1));
    G->inq = calloc(N, sizeof(int)); G->chg = calloc(N, sizeof(int)); G->touched = malloc(sizeof(int) * N);
    G->hv = malloc(sizeof(int32_t) * N); G->tv = malloc(sizeof(int32_t) * N);
    for (int o = 0; o < N; o++) G->hv[o] = G->tv[o] = -1;
    G->cl = malloc(sizeof(int32_t) * (2 * N + 2)); G->mark = calloc(np, sizeof(uint32_t)); G->ph = malloc(np);
    G->vmark = calloc(N, sizeof(uint32_t)); G->vpos = malloc(sizeof(int) * N);
    G->ulim = malloc(sizeof(int) * (np + 1)); G->mine = malloc(sizeof(int32_t) * (np + 1)); G->arc = malloc(sizeof(int32_t) * np);
    for (int u = 0; u < np; u++) G->arc[u] = -1;
    G->S = pfa_cd_new(np);
    pfa_cd_theory(G->S, osp_lcg_theory, G);
    return G;
}
void pfa_openshop_lcg_free(OspLcg *G) {
    pfa_cd_free(G->S);
    free(G->pa); free(G->pb); free(G->adj); free(G->head); free(G->tail); free(G->pe); free(G->queue); free(G->inq); free(G->chg);
    free(G->touched); free(G->hv); free(G->tv); free(G->cl); free(G->mark); free(G->ph); free(G->vmark); free(G->vpos); free(G->ulim); free(G->mine); free(G->arc); free(G->log); free(G);
}
uint64_t pfa_openshop_lcg_work(const OspLcg *G) { return OSP_LCG_UNIT * G->S->work; }

// A schedule of makespan at most T searched from state's orders for about work of shop.c's units: its orders into out
// and its makespan returned; -2 when there is none (the search is complete: no schedule below T + 1), -1 when the work
// ran out first.
int pfa_openshop_lcg_run(OspLcg *G, int T, const int *state, uint64_t work, int *out) {
    const int n = G->n, m = G->m, N = G->N;
    int *pos = G->queue;
    for (int k = 0; k < m; k++) for (int i = 0; i < n; i++) pos[state[k * n + i]] = i;
    for (int v = 0; v < G->np; v++) if (G->pa[v] % m == G->pb[v] % m) G->ph[v] = pos[G->pa[v]] < pos[G->pb[v]];
    for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) pos[state[N + j * m + i]] = i;
    for (int v = 0; v < G->np; v++) if (G->pa[v] / m == G->pb[v] / m) G->ph[v] = pos[G->pa[v]] < pos[G->pb[v]];
    pfa_cd_rephase(G->S, G->ph, G->np);
    G->TT = (int64_t)T * G->K + (G->K - 1); G->recheck = 1;
    const int r = pfa_cd_solve(G->S, NULL, 0, -1, G->S->work + work / OSP_LCG_UNIT + 1, 0);
    if (r != 1) return r ? -1 : -2;
    pfa_cd_model(G->S, G->ph);
    memset(pos, 0, sizeof(int) * N);   // an acyclic tournament is an order: a place is the count of those before
    int *posJ = G->touched;
    memset(posJ, 0, sizeof(int) * N);
    for (int v = 0; v < G->np; v++) {
        const int later = G->ph[v] ? G->pb[v] : G->pa[v];
        if (G->pa[v] % m == G->pb[v] % m) pos[later]++; else posJ[later]++;
    }
    for (int o = 0; o < N; o++) { out[(o % m) * n + pos[o]] = o; out[N + (o / m) * m + posJ[o]] = o; }
    int *start = malloc(sizeof(int) * N);
    const int c = pfa_openshop_schedule(n, m, G->p, out, start);
    free(start);
    if (c < 0 || c > T) abort();   // the theory admits no cycle and no path over T
    return c;
}

// The decision form's first schedule, before any lane has one: the best of SHOP_STARTS rule-1 dense schedules, its
// orders into state and its makespan returned.
int pfa_openshop_start(int n, int m, const int *p, uint64_t seed, int *state) {
    uint64_t clock = 0, rng = shop_seed(seed);
    Osp *O = osp_new(n, m, p, &clock);
    int *t = malloc(sizeof(int) * 2 * O->N), bc = 0x7fffffff;
    for (int d = 0; d < SHOP_STARTS; d++) {
        osp_construct(O, p, &rng, 1, t); osp_load(O, t); fj_eval(O->F);
        if (O->F->cmax < bc) { bc = O->F->cmax; memcpy(state, t, sizeof(int) * 2 * O->N); }
    }
    free(t); osp_free(O);
    return bc;
}
