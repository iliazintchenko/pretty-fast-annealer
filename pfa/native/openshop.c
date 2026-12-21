// The open shop: n jobs, m machines, operation o = j*m + k of job j on machine k for p[o]; the order of a job's
// operations is free as well as every machine's. The state is both families of orders; the makespan is the longest
// path of the disjunctive graph whose every operation has a machine and a job neighbour on each side. fjsp.c's kernel
// on two views of one graph: F, machines as fjsp's machines and the job orders as its (now changing) job links, and T,
// the transpose, jobs as machines, sharing F's heads, tails and durations with its links crossed. A critical path's
// blocks are runs on one machine (F) or on one job (T); N7's moves and estimates and Balas and Vazacopoulos's test
// apply to both unchanged, the job orders priced inside the same moves. A stalled search escapes by a region move
// (osp_region: the critical operations near a time re-solved by branch and bound). The loop is shop_loop.c's path
// relinking, its step an adjacent pair inverted relative to the other member on a machine or in a job. A state is 2N
// ints: the machines' orders (n each), then the jobs' orders (m each). The clock is shop.c's (SHOP_C_*).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int n, m, N, lb;   // lb: the largest job or machine total
    Fj *F, *T;
    WorkClock cpu;
} Osp;

static Osp *osp_new(int n, int m, const int *p, uint64_t *clock) {
    Osp *O = calloc(1, sizeof(Osp));
    const int N = n * m;
    O->n = n; O->m = m; O->N = N;
    O->cpu.end = cpu_deadline;
    Fj *F = O->F = fj_new(n, m, NULL, NULL);
    Fj *T = O->T = fj_view(m, n, N, NULL);
    F->work = T->work = clock;
    for (int o = 0; o < N; o++) { F->mach[o] = o % m; T->mach[o] = o / m; F->dur[o] = p[o]; }
    T->jp = F->mp; T->js = F->ms; T->mp = F->jp; T->ms = F->js;
    T->r = F->r; T->q = F->q; T->dur = F->dur;
    for (int j = 0; j < n; j++) { int s = 0; for (int k = 0; k < m; k++) s += p[j * m + k]; if (s > O->lb) O->lb = s; }
    for (int k = 0; k < m; k++) { int s = 0; for (int j = 0; j < n; j++) s += p[j * m + k]; if (s > O->lb) O->lb = s; }
    return O;
}
static void osp_free(Osp *O) {
    fj_view_free(O->T); fj_free(O->F); free(O);
}

static inline int osp_late(Osp *O) { return work_late(&O->cpu, *O->F->work); }

static inline void osp_last(Osp *O, int j) { O->F->last[j] = O->T->seq[j][O->m - 1]; }

static void osp_load(Osp *O, const int *state) {
    memcpy(O->F->seq[0], state, sizeof(int) * O->N);
    memcpy(O->T->seq[0], state + O->N, sizeof(int) * O->N);
    for (int k = 0; k < O->m; k++) { O->F->cnt[k] = O->n; fj_reindex(O->F, k); }
    for (int j = 0; j < O->n; j++) { O->T->cnt[j] = O->m; fj_reindex(O->T, j); osp_last(O, j); }
}
static void osp_store(const Osp *O, int *state) {
    memcpy(state, O->F->seq[0], sizeof(int) * O->N);
    memcpy(state + O->N, O->T->seq[0], sizeof(int) * O->N);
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
// work left, or (rule 0) one drawn. Rules 2 and 3 take the longest and shortest. Without a generator ties keep
// the first operation. The orders are read off in start order.
static void osp_construct(Osp *O, const int *p, uint64_t *rng, int rule, int *state) {
    const int n = O->n, m = O->m, N = O->N;
    int *jfree = calloc(n, sizeof(int)), *mfree = calloc(m, sizeof(int)), *jleft = calloc(n, sizeof(int)), *mleft = calloc(m, sizeof(int));
    int *done = calloc(N, sizeof(int)), *jfill = calloc(n, sizeof(int)), *mfill = calloc(m, sizeof(int));
    for (int o = 0; o < N; o++) { jleft[o / m] += p[o]; mleft[o % m] += p[o]; }
    int step = 0;
    for (; step < N; step++) {
        if (!(step & 7) && cpu_expired()) {
            // A common order of the remaining operations completes both sets of lists without cycles.
            for (int o = 0; o < N; o++) if (!done[o]) {
                int j = o / m, k = o % m;
                state[k * n + mfill[k]++] = o; state[N + j * m + jfill[j]++] = o;
            }
            break;
        }
        int bs = 0x7fffffff, pick = -1, bv = -1, ties = 0;
        for (int o = 0; o < N; o++) {
            if (done[o]) continue;
            const int j = o / m, k = o % m, s = jfree[j] > mfree[k] ? jfree[j] : mfree[k];
            const int v = rule == 2 ? p[o] : rule == 3 ? -p[o] : rule ? jleft[j] + mleft[k] : 0;
            if (s < bs || (s == bs && v > bv)) { bs = s; bv = v; pick = o; ties = 1; }
            else if (rng && s == bs && v == bv && rng_below(rng, ++ties) == 0) pick = o;
        }
        const int j = pick / m, k = pick % m;
        done[pick] = 1; jfree[j] = mfree[k] = bs + p[pick]; jleft[j] -= p[pick]; mleft[k] -= p[pick];
        state[k * n + mfill[k]++] = pick; state[N + j * m + jfill[j]++] = pick;
    }
    *O->F->work += SHOP_C_STEP * (uint64_t)N * step / 2;
    free(jfree); free(mfree); free(jleft); free(mleft); free(done); free(jfill); free(mfill);
}

// Both the decision search and the first tabu search start from the best dense draw that fits.
static int osp_first(Osp *O, const int *p, uint64_t *rng, int *t, int *state) {
    int bc = INT_MAX;
    for (int d = 0; d < SHOP_STARTS; d++) {
        osp_construct(O, p, rng, 1, t); osp_load(O, t); fj_eval(O->F);
        if (O->F->cmax < bc) { bc = O->F->cmax; memcpy(state, t, sizeof(int) * 2 * O->N); }
        if (cpu_expired()) break;
    }
    return bc;
}

// One relink step toward B (its positions on the machines posM and in the jobs posJ): drawn uniformly among the adjacent
// pairs, on a machine or in a job, that B orders the other way and that fjsp.c's O(1) test passes; swapped. Returns 0
// when nothing is left.
static int osp_relink_step(Osp *O, const int *posM, const int *posJ, uint64_t *rng) {
    const int N = O->N;
    *O->F->work += 2 * SHOP_C_STEP * (uint64_t)N;
    int seen = 0, pick = fj_inversion(O->F, NULL, posM, &seen, rng);
    int job = fj_inversion(O->T, NULL, posJ, &seen, rng), view = job >= 0;
    if (view) pick = job;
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
static OspBB *osp_bb_new(const Osp *O);
static void osp_bb_free(OspBB *B);

// The tabu search, fjsp.c's rules over both views' moves. The tabu attribute: x leaving its place after a (on its
// machine or in its job) forbids x to stand right after a again; first place: entry N + k (machine k) or N + m + j.
typedef struct {
    Osp *O; FjTabu *tab; int L;
    int *path, *work, *best; FjMove *moves, *two; ShopRun *runs;
    int bestc; long since, it, cutoff, *itg; uint64_t rng;
    OspBB *B; int esc;
} OspSearch;

static OspSearch *osp_search_new(Osp *O, FjTabu *tab, long *itg, long cutoff, uint64_t seed, int *best_state) {
    OspSearch *X = calloc(1, sizeof(OspSearch));
    X->O = O; X->tab = tab; X->itg = itg; X->cutoff = cutoff; X->rng = shop_seed(seed);
    const int big = O->n > O->m ? O->n : O->m, small = O->n > O->m ? O->m : O->n;
    X->L = 10 + big / small;
    X->path = malloc(sizeof(int) * O->N); X->work = malloc(sizeof(int) * 3 * O->N);
    // Adjacent path operations share at most one of job and machine, giving at most four block
    // moves per adjacency across both views. Only the one reinsertion per operation needs a second move.
    X->moves = malloc(sizeof(FjMove) * 5 * O->N); X->two = malloc(sizeof(FjMove) * O->N);
    X->runs = malloc(sizeof(ShopRun) * 5 * (O->N + 2));
    X->best = best_state; X->bestc = O->F->cmax; osp_store(O, best_state);
    return X;
}
static void osp_search_free(OspSearch *X) {
    if (X->B) osp_bb_free(X->B);
    free(X->two); free(X->path); free(X->work); free(X->moves); free(X->runs); free(X);
}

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

// One operation taken out of both its orders (its links cut), or put back at position a on its machine, b in its job.
static void osp_take(Osp *O, int x) {
    Fj *F = O->F, *T = O->T;
    const int k = F->mach[x], j = T->mach[x], pm = F->pos[x], pj = T->pos[x];
    int *sm = F->seq[k], *sj = T->seq[j];
    memmove(sm + pm, sm + pm + 1, sizeof(int) * (F->cnt[k] - pm - 1)); F->cnt[k]--;
    memmove(sj + pj, sj + pj + 1, sizeof(int) * (T->cnt[j] - pj - 1)); T->cnt[j]--;
    fj_reindex(F, k); fj_reindex(T, j); F->mp[x] = F->ms[x] = F->jp[x] = F->js[x] = -1;
}
static void osp_put(Osp *O, int x, int a, int b) {
    Fj *F = O->F, *T = O->T;
    const int k = F->mach[x], j = T->mach[x];
    int *sm = F->seq[k], *sj = T->seq[j];
    memmove(sm + a + 1, sm + a, sizeof(int) * (F->cnt[k] - a)); sm[a] = x; F->cnt[k]++;
    memmove(sj + b + 1, sj + b, sizeof(int) * (T->cnt[j] - b)); sj[b] = x; T->cnt[j]++;
    fj_reindex(F, k); fj_reindex(T, j);
}

// Joint machine and job positions. The single removal keeps x's old indices and uses the heads test.
// A region supplies exact reachability instead and may collect all places below its cutoff.
static inline Choice osp_pairs(const Osp *O, int x, const int *mk, const int *jb, int U, int *c, int *nc, uint64_t *rng) {
    const Fj *F = O->F, *T = O->T;
    const int k = F->mach[x], j = T->mach[x], ck = F->cnt[k], cj = T->cnt[j], *sm = F->seq[k], *sj = T->seq[j];
    Choice best = CHOICE_EMPTY;
    int cnt = 0;
    for (int a = 0; a <= ck; a++) {
        const int am = a ? sm[a - 1] : -1, bmo = a < ck ? sm[a] : -1, h1 = fj_end(F, am), q1 = fj_tail(F, bmo);
        if (h1 + F->dur[x] + q1 >= U) continue;
        for (int b = 0; b <= cj; b++) {
            const int aj = b ? sj[b - 1] : -1, bjo = b < cj ? sj[b] : -1;
            if (!mk && a == F->pos[x] && b == T->pos[x]) continue;
            if (am >= 0 && bjo >= 0 && (mk ? mk[bjo] < a : fj_end(F, bjo) <= F->r[am])) continue;
            if (aj >= 0 && bmo >= 0 && (jb ? jb[bmo] < b : fj_end(F, bmo) <= F->r[aj])) continue;
            const int h2 = fj_end(F, aj), q2 = fj_tail(F, bjo);
            const int len = (h1 > h2 ? h1 : h2) + F->dur[x] + (q1 > q2 ? q1 : q2);
            if (len >= U) continue;
            choice_offer(&best, a, b, len, rng);
            if (c) { c[3 * cnt] = len; c[3 * cnt + 1] = a; c[3 * cnt + 2] = b; }
            cnt++;
        }
    }
    if (nc) *nc = cnt;
    return best;
}

// fjsp.c's reassignment carried to both orders: a critical operation x taken out of its machine's and its job's order,
// the heads and tails of what is left by one pass, then the pair of places (one in each order) whose path through x is
// shortest, among those that cannot close a cycle (each new successor ending after each new predecessor's head). With x
// out, the makespan after the move is exact: the longer of what is left and the path through x. Appends the moves
// (machine part in moves, job part in two), returns their count; the state is unchanged on return.
static int osp_reinsert(Osp *O, const int *path, int plen, FjMove *moves, FjMove *two, uint64_t *rng) {
    Fj *F = O->F, *T = O->T;
    const int n = O->n, m = O->m, N = O->N;
    int nm = 0;
    for (int c = 0; c < plen; c++) {
        if (osp_late(O)) return -1;
        const int x = path[c], k = F->mach[x], j = T->mach[x], pm0 = F->pos[x], pj0 = T->pos[x];
        osp_take(O, x);
        if (fj_eval(F)) {
            Choice z = osp_pairs(O, x, NULL, NULL, INT_MAX, NULL, NULL, rng);
            *F->work += SHOP_C_OK * (uint64_t)n * m / 4 + (uint64_t)N;
            // The isolated x contributes only its duration to cmax, already included in every insertion.
            if (z.value >= 0) { two[nm] = (FjMove){x, j, z.detail, 0}; moves[nm++] = (FjMove){x, k, z.value, z.cost > F->cmax ? (int)z.cost : F->cmax}; }
        }
        osp_put(O, x, pm0, pj0);
    }
    fj_eval(F);
    return nm;
}

// The region move: k operations taken out of both their orders and put back by a depth-first branch and bound over
// insertions. At a node (heads and tails of the partial schedule by one pass) each operation left is priced at every
// acyclic pair of places (machine, job), the path through it from heads and tails; the bound is the partial makespan
// and each left operation's shortest such path (inserting never shortens a path). The operation whose shortest path
// is longest is branched on, its places in increasing length, those not below the incumbent cut. A leaf equal to the
// schedule the region was cut from (orig) is not kept.
struct OspBB {
    int *rem, nr, *cand, U, found, *best, *orig, *path, *mk, *jb, *tmp;
    size_t stride;
    long nodes;
};

static OspBB *osp_bb_new(const Osp *O) {
    OspBB *B = calloc(1, sizeof(OspBB));
    // A removed operation leaves at most n machine positions and m job positions to try.
    const int depth = OSP_RK + OSP_RK / 2;
    B->stride = 3 * (size_t)O->N;
    B->rem = malloc(sizeof(int) * depth); B->cand = malloc(sizeof(int) * B->stride * depth);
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
    int *mk = B->mk, *jb = B->jb;
    *F->work += SHOP_C_OK * (uint64_t)(ck + 1) * (cj + 1) / 4 + SHOP_C_PASS * (uint64_t)N;
    for (int i = N - 1; i >= 0; i--) {
        const int o = F->topo[i], s1 = F->js[o], s2 = F->ms[o];
        int u = F->mach[o] == k ? F->pos[o] : N, v = T->mach[o] == j ? T->pos[o] : N;
        if (s1 >= 0) { if (mk[s1] < u) u = mk[s1]; if (jb[s1] < v) v = jb[s1]; }
        if (s2 >= 0) { if (mk[s2] < u) u = mk[s2]; if (jb[s2] < v) v = jb[s2]; }
        mk[o] = u; jb[o] = v;
    }
    Choice z = osp_pairs(O, x, mk, jb, U, c, nc, NULL);
    return z.value >= 0 ? (int)z.cost : INT_MAX;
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
        if (osp_late(O)) { B->nodes = 0; return; }
        const int v = osp_places(O, B, B->rem[i], B->U, NULL, &nc);
        if (v == 0x7fffffff) return;
        if (v > pv) { pv = v; pick = i; }
    }
    const int x = B->rem[pick];
    int *c = B->cand + B->stride * depth;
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
    if (!X->B) X->B = osp_bb_new(O);
    osp_load(O, X->best);
    fj_eval(O->F);
    for (int t = 0; t < OSP_RTRIES && !osp_late(O); t++)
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
        if (osp_late(O)) return 0;
        if (X->since >= X->cutoff && !osp_escape(X)) break;
        if (*F->work >= until) return 0;

        int plen = osp_critical(F, X->path, &X->rng);
        int n1 = fj_moves(F, X->path, plen, X->moves, X->work, X->runs);
        int nt = n1 + fj_moves(O->T, X->path, plen, X->moves + n1, X->work, X->runs);
        int nr = osp_reinsert(O, X->path, plen, X->moves + nt, X->two, &X->rng);
        if (nr < 0) return 0;
        int nm = nt + nr;
        if (nm == 0) return 1;   // no move: the path is one operation, or alternates with no block of two
        const long now = *X->itg;
        for (;;) {
            int pick = -1, bestest = 0, ties = 0, admissible = 0;
            for (int i = 0; i < nm; i++) {
                FjMove *M = &X->moves[i];
                if (M->est == 0x7fffffff) continue;
                const int t = i < n1 ? 0 : i < nt ? 1 : 2;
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
            const int t = pick < n1 ? 0 : pick < nt ? 1 : 2;
            const FjMove *two = t == 2 ? X->two + (pick - nt) : NULL;
            Fj *V = t == 1 ? O->T : F;
            const int x = M->x, k0 = V->mach[x], a0 = V->mp[x], j0 = O->T->mach[x];
            int u[2]; osp_do(O, M, two, t, u);
            if (fj_eval(F)) {
                long tenure = X->L + rng_below(&X->rng, X->L / 2 + 1);
                fj_tabu_set(X->tab, osp_tab(X, t & 1, x, a0, k0), now + tenure, now);
                break;
            }
            osp_undo(O, M, two, t, k0, j0, u); fj_eval(F);
            M->est = 0x7fffffff;
        }
        (*X->itg)++;
        if (F->cmax < X->bestc) { X->bestc = F->cmax; osp_store(O, X->best); X->since = 0; }
        else X->since++;
    }
    return 1;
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
// lower T, so one solver serves each descent. A decision starts from the incumbent's orders as the phases and checks
// every operation and pair against its T once. The clock: cd.c's count, OSP_LCG_UNIT shop.c units each.
#define OSP_LCG_UNIT 40
#define OSP_TRIAL_CONFLICTS 100000
typedef struct { uint64_t dir[2]; } LcgMask;   // read arcs by adjacency slot, outgoing (0) and incoming (1)
typedef struct OspLcg {
    CD *S; int n, m, N, D, np, recheck;   // recheck: T fell since the last call
    const int *p;
    int64_t *pe, TT, K;          // durations and T in the theory's units (see pfa_openshop_lcg_new)
    int *from, *adj, *slot;     // adj[o D + i]: literal out of o; slot[L]: its bit in the masks of from[L]
    LcgMask *mask; int words;   // words per operation, in adjacency order to preserve ties between paths
    RedQueue q; RedPaths paths;  // head labels at o, tail labels at N + o
    int *chg, *touched, nch, cst, pass, arc;
    int32_t *cl; int nc; uint32_t *mark, stamp, conflict;
    int nproc; size_t *ulim;     // trail literals read; ulim[i]: the log's length before trail literal i was read
    int32_t *mine;               // mine[i]: the i-th literal read
    uint8_t *ph;
    int *why;                    // saved witness endpoints per pair on lazy trials
    struct OspLcg *trial;
    int round, *orders, cost, bound;   // trial's dense or improved orders, their makespan and next cutoff
} OspLcg;

// An arc enters both masks after its rises succeed and leaves them when its trail entry is undone.
static inline void lcg_toggle(OspLcg *G, int32_t L) {
    int x = G->slot[L], y = G->slot[L ^ 1];
    G->mask[x >> 6].dir[0] ^= UINT64_C(1) << (x & 63);
    G->mask[y >> 6].dir[1] ^= UINT64_C(1) << (y & 63);
}
static inline void lcg_emit(void *ctx, int arc) {
    OspLcg *G = ctx;
    if (G->mark[arc >> 1] != G->stamp) { G->mark[arc >> 1] = G->stamp; G->cl[G->nc++] = arc ^ 1; }
}
static inline int lcg_over(const OspLcg *G, int o) {
    return G->paths.value[o] + G->pe[o] + G->paths.value[G->N + o] > G->TT;
}

// The old graph is acyclic. At the first rise of o the new arc may close a cycle back
// to o on its own head path. In that case the cycle alone suffices.
static uint32_t lcg_long(OspLcg *G, CD *S, int o) {
    G->stamp++; G->nc = 0;
    for (int i = G->paths.last[o]; i >= 0;) {
        const int *p = red_path(&G->paths, i);
        lcg_emit(G, p[RED_EDGE]); i = p[RED_PREV];
        if (G->from[p[RED_EDGE]] == o) return cd_explain(S, G->cl, G->nc);
    }
    red_explain(&G->paths, G->paths.last[G->N + o], G, lcg_emit);
    return cd_explain(S, G->cl, G->nc);
}

static inline void lcg_raise(OspLcg *G, int a, int b, int edge, int64_t value) {
    const int off = G->pass * G->N;
    red_extend(&G->paths, off + a, off + b, edge, value);
    if (G->chg[b] != G->cst) { G->chg[b] = G->cst; G->touched[G->nch++] = b; }
    red_push(&G->q, b);
}
static void lcg_propagate(void *ctx, int o) {
    OspLcg *G = ctx;
    if (G->conflict != CD_NONE) return;
    const int pass = G->pass, D = G->D, L = G->arc;
    const int64_t *dist = G->paths.value + pass * G->N, e = dist[o] + G->pe[o];
    const LcgMask *row = G->mask + o * G->words;
    G->S->work += D;
    for (int j = 0; j < G->words; j++) for (uint64_t bits = row[j].dir[pass]; bits; bits &= bits - 1) {
        const int out = G->adj[o * D + 64 * j + __builtin_ctzll(bits)], t = G->from[out ^ 1];
        if (e <= dist[t]) continue;
        if (!pass && t == G->from[L]) {   // cycle through the new arc, in current predecessor order
            G->stamp++; G->nc = 0; lcg_emit(G, out); lcg_emit(G, L);
            for (int x = o; x != G->from[L ^ 1];) {
                int edge = red_path(&G->paths, G->paths.last[x])[RED_EDGE];
                lcg_emit(G, edge); x = G->from[edge];
            }
            G->conflict = cd_explain(G->S, G->cl, G->nc);
            return;
        }
        lcg_raise(G, o, t, out ^ pass, e);
    }
}

// A rise over an old edge cannot increase the through-length beyond its source's:
// the opposite labels already bound that edge. Only the seed needs a cutoff check.
static uint32_t lcg_arc(OspLcg *G, CD *S, int32_t L) {
    G->arc = L; G->conflict = CD_NONE;
    for (G->pass = 0; G->pass < 2 && G->conflict == CD_NONE; G->pass++) {
        int a = G->from[L ^ G->pass], b = G->from[L ^ G->pass ^ 1];
        int64_t *d = G->paths.value + G->pass * G->N, e = d[a] + G->pe[a];
        if (e <= d[b]) continue;
        lcg_raise(G, a, b, L, e);
        if (lcg_over(G, b)) G->conflict = lcg_long(G, S, b);
        red_drain(G, &G->q, lcg_propagate, NULL);
    }
    return G->conflict;
}

// The eager solver reads the current witnesses. Trials retain the endpoints from implication time.
static uint32_t *lcg_reason(void *ctx, int32_t lit) {
    OspLcg *G = ctx;
    G->stamp++; G->nc = 1; lcg_emit(G, lit ^ 1);
    red_explain(&G->paths, G->why ? G->why[lit & ~1] : G->paths.last[G->from[lit ^ 1]], G, lcg_emit);
    red_explain(&G->paths, G->why ? G->why[lit | 1] : G->paths.last[G->N + G->from[lit]], G, lcg_emit);
    G->cl[0] = (G->nc - 1) << CD_SHIFT;
    return (uint32_t *)G->cl;
}

static uint32_t osp_lcg_theory(CD *S, void *ctx) {
    OspLcg *G = ctx;
    const uint8_t *val = S->val; const int N = G->N, D = G->D; const int64_t *pe = G->pe, TT = G->TT;
    const int64_t *head = G->paths.value, *tail = head + N;
    if (S->tlow < G->nproc) {   // the literals read from there on are unread
        red_rewind(&G->paths, G->ulim[S->tlow]);
        while (G->nproc > S->tlow) lcg_toggle(G, G->mine[--G->nproc]);
    }
    S->tlow = 0x7fffffff;
    G->cst++; G->nch = 0;
    S->work += 2 * (uint64_t)(S->ntrail - G->nproc);
    for (; G->nproc < S->ntrail; G->nproc++) {   // an arc is read after those before it on the trail, over them alone
        const int32_t L = S->trail[G->nproc];
        G->ulim[G->nproc] = G->paths.log.len;
        const uint32_t c = lcg_arc(G, S, L);
        if (c != CD_NONE) { red_rewind(&G->paths, G->ulim[G->nproc]); return c; }
        lcg_toggle(G, L); G->mine[G->nproc] = L;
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
        const LcgMask *row = G->mask + o * G->words;
        for (int j = 0; j < G->words; j++) {
            uint64_t bits = ~(row[j].dir[0] | row[j].dir[1]);
            if (j + 1 == G->words) bits &= UINT64_MAX >> (64 * G->words - D);
            for (; bits; bits &= bits - 1) {
                const int L = G->adj[o * D + 64 * j + __builtin_ctzll(bits)] & ~1;
                if (val[L] != 2) continue;   // an implication in this scan has not entered the masks yet
                const int a = G->from[L], b = G->from[L + 1], ab = head[a] + pe[a] + pe[b] + tail[b] > TT;
                if (!ab && head[b] + pe[b] + pe[a] + tail[a] <= TT) continue;
                if (G->why) {
                    G->why[L] = G->paths.last[ab ? a : b];
                    G->why[L + 1] = G->paths.last[N + (ab ? b : a)];
                    cd_enqueue(S, L + ab, CD_LAZY | (L + ab), S->nlim);
                } else {
                    lcg_reason(G, L + ab);
                    cd_implied(S, G->cl + 1, G->nc - 1);
                }
            }
        }
    }
    return CD_NONE;
}

void pfa_openshop_lcg_free(OspLcg *G);

// A partial variable set cannot represent all orders. On expiry discard it and keep the dense start.
OspLcg *pfa_openshop_lcg_new(int n, int m, const int *p) {
    if (cpu_expired()) return NULL;
    OspLcg *G = calloc(1, sizeof(OspLcg));
    const int N = n * m, D = n + m - 2, np = N * D / 2;
    G->S = cd_new(np, cpu_deadline);
    if (G->S->n < np) { pfa_openshop_lcg_free(G); return NULL; }
    G->n = n; G->m = m; G->N = N; G->D = D; G->np = np; G->p = p; G->TT = INT64_MAX;
    G->words = (D + 63) / 64; G->mask = calloc((size_t)N * G->words, sizeof *G->mask);
    G->from = malloc(sizeof(int) * N * D); G->adj = malloc(sizeof(int) * N * D); G->slot = malloc(sizeof(int) * N * D);
    int *fill = calloc(N, sizeof(int)), v = 0;
    for (int a = 0; a < N; a++) {
        if (!(a & 15) && cpu_expired()) { free(fill); pfa_openshop_lcg_free(G); return NULL; }
        // Later operations in the job, then on the machine, in increasing operation order.
        for (int view = 0; view < 2; view++) {
            const int step = view ? m : 1, end = view ? N : (a / m + 1) * m;
            for (int b = a + step; b < end; b += step) {
                const int L = 2 * v++;
                G->from[L] = a; G->from[L + 1] = b;
                G->slot[L] = a * G->words * 64 + fill[a]; G->slot[L + 1] = b * G->words * 64 + fill[b];
                G->adj[a * D + fill[a]++] = L; G->adj[b * D + fill[b]++] = L + 1;
            }
        }
    }
    free(fill);
    G->paths.value = calloc(2 * N, sizeof(int64_t)); G->pe = malloc(sizeof(int64_t) * N);
    int zero = 0;
    for (int o = 0; o < N; o++) zero |= p[o] == 0;
    // with a zero duration each is scaled by K = N + 1 plus 1 and T by K plus N: every cycle has a positive length, and a
    // path (at most N operations) is over the scaled T exactly when it is over T
    G->K = zero ? N + 1 : 1;
    for (int o = 0; o < N; o++) G->pe[o] = (int64_t)p[o] * G->K + (zero ? 1 : 0);
    G->q = red_queue(N, RED_FIFO); G->chg = calloc(N, sizeof(int)); G->touched = malloc(sizeof(int) * N);
    G->paths.last = malloc(sizeof(int) * 2 * N);
    for (int o = 0; o < 2 * N; o++) G->paths.last[o] = -1;
    G->cl = malloc(sizeof(int32_t) * (2 * N + 2)); G->mark = calloc(np, sizeof(uint32_t)); G->ph = malloc(np);
    G->ulim = malloc(sizeof(size_t) * (np + 1)); G->mine = malloc(sizeof(int32_t) * (np + 1));
    pfa_cd_theory(G->S, osp_lcg_theory, G);
    return G;
}
void pfa_openshop_lcg_free(OspLcg *G) {
    if (G->trial) pfa_openshop_lcg_free(G->trial);
    free(G->orders); free(G->paths.log.a); free(G->paths.value); free(G->paths.last); free(G->why);
    pfa_cd_free(G->S);
    free(G->from); free(G->adj); free(G->slot); free(G->mask); free(G->pe); red_free(&G->q); free(G->chg);
    free(G->touched); free(G->cl); free(G->mark); free(G->ph); free(G->ulim); free(G->mine); free(G);
}
uint64_t pfa_openshop_lcg_work(const OspLcg *G) { return OSP_LCG_UNIT * G->S->work; }

static int lcg_phases(OspLcg *G, const int *state) {
    const int n = G->n, m = G->m, N = G->N;
    int *pos = G->q.items.a, *posJ = G->touched;
    for (int k = 0; k < m; k++) for (int i = 0; i < n; i++) pos[state[k * n + i]] = i;
    for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) posJ[state[N + j * m + i]] = i;
    for (int v = 0; v < G->np; v++) {
        if (!(v & 4095) && cpu_expired()) return 0;
        int a = G->from[2 * v], b = G->from[2 * v + 1];
        G->ph[v] = a / m == b / m ? posJ[a] < posJ[b] : pos[a] < pos[b];
    }
    return 1;
}

static int lcg_decide(OspLcg *G, int T, const int *state, uint64_t end, int *out) {
    const int64_t bound = (int64_t)T * G->K + (G->K - 1);
    if (bound > G->TT) abort();   // learned clauses are valid only at equal or tighter bounds
    if (!G->S->pause || bound != G->TT) {
        if (!lcg_phases(G, state)) return -1;
        if (G->S->pause) pfa_cd_prefer(G->S, G->ph, G->np);
        else pfa_cd_rephase(G->S, G->ph, G->np);
        G->TT = bound; G->recheck = 1;
    }
    int64_t left = G->S->pause ? OSP_TRIAL_CONFLICTS - G->S->conflicts : -1;
    const int r = pfa_cd_solve(G->S, NULL, 0, left, end, cpu_deadline);
    if (r != 1) return r ? -1 : -2;
    pfa_cd_model(G->S, G->ph);
    const int n = G->n, m = G->m, N = G->N;
    int *pos = G->q.items.a, *posJ = G->touched;
    memset(pos, 0, sizeof(int) * N);   // an acyclic tournament is an order: a place is the count of those before
    memset(posJ, 0, sizeof(int) * N);
    for (int v = 0; v < G->np; v++) {
        const int later = G->from[2 * v + G->ph[v]];
        if (G->from[2 * v] % m == G->from[2 * v + 1] % m) pos[later]++; else posJ[later]++;
    }
    for (int o = 0; o < N; o++) { out[(o % m) * n + pos[o]] = o; out[N + (o / m) * m + posJ[o]] = o; }
    int *start = malloc(sizeof(int) * N);
    const int c = pfa_openshop_schedule(n, m, G->p, out, start);
    free(start);
    if (c < 0 || c > T) abort();   // the theory admits no cycle and no path over T
    return c;
}

// On small order models a few independent descents fit before a long proof. Keep each one's own bound and
// guide every decision by its last solution. Imposing the global cutoff too early loses the path to it.
static OspLcg *lcg_trial(OspLcg *G) {
    const int n = G->n, m = G->m, N = G->N;
    OspLcg *H = pfa_openshop_lcg_new(n, m, G->p);
    if (!H) return NULL;
    CD *S = H->S;
    H->why = malloc(sizeof(int) * 2 * G->np);
    S->expand = lcg_reason;
    S->pause = 1;
    S->restart_k = 0;   // restart at reductions only, with a larger database on the last descent
    S->reduce_inc = 0;
    S->reduce_gap = S->next_reduce = G->round == 3 ? 2000 : 1000;
    H->orders = malloc(sizeof(int) * 2 * N);
    uint64_t setup = 0;
    Osp *O = osp_new(n, m, G->p, &setup);
    const int rule[] = {2, 1, 3, 2};   // longest, most remaining work, shortest, longest with symmetry broken
    osp_construct(O, G->p, NULL, rule[G->round], H->orders);
    osp_load(O, H->orders); fj_eval(O->F);
    H->cost = H->bound = O->F->cmax;
    osp_free(O);
    S->work += (setup + OSP_LCG_UNIT - 1) / OSP_LCG_UNIT;
    if (G->round >= 2 && lcg_phases(H, H->orders)) {
        // Reversing every order preserves the longest path. Fix the heaviest pair as the start orders it.
        int pick = 0, best = -1;
        for (int v = 0; v < G->np; v++) {
            int w = G->p[G->from[2 * v]] + G->p[G->from[2 * v + 1]];
            if (w > best) { best = w; pick = v; }
        }
        int32_t lit = 2 * pick + !H->ph[pick];
        pfa_cd_add(S, &lit, 1);
    }
    return H;
}

// Return a schedule at most T, -2 for a proof that none exists, or -1 at the slice's work limit.
int pfa_openshop_lcg_run(OspLcg *G, int T, const int *state, uint64_t work, int *out) {
    const uint64_t end = G->S->work + work / OSP_LCG_UNIT + 1;
    while (G->np <= 512 && G->S->conflicts >= 5000 && G->round < 4) {
        if (cpu_expired() || G->S->work >= end) return -1;
        if (!G->trial) {
            G->trial = lcg_trial(G);
            if (!G->trial) return -1;
            G->S->work += G->trial->S->work;
        }
        OspLcg *H = G->trial;
        if (H->cost <= T) {   // A proof at a stronger cutoff would not refute T.
            memcpy(out, H->orders, sizeof(int) * 2 * G->N);
            return H->cost;
        }
        if (H->S->conflicts >= OSP_TRIAL_CONFLICTS) {
            pfa_openshop_lcg_free(H); G->trial = NULL; G->round++;
            continue;
        }
        if (G->S->work >= end) return -1;
        uint64_t before = H->S->work;
        int c = lcg_decide(H, H->bound, H->orders, before + (end - G->S->work), H->orders);
        G->S->work += H->S->work - before;
        if (c < 0) return c;
        H->cost = c; H->bound = c - 1;
        if (c <= T) { memcpy(out, H->orders, sizeof(int) * 2 * G->N); return c; }
    }
    return lcg_decide(G, T, state, end, out);
}

// The decision form's first schedule, before any lane has one: the best of SHOP_STARTS rule-1 dense schedules, its
// orders into state and its makespan returned.
int pfa_openshop_start(int n, int m, const int *p, uint64_t seed, int *state) {
    uint64_t clock = 0, rng = shop_seed(seed);
    Osp *O = osp_new(n, m, p, &clock);
    int *t = malloc(sizeof(int) * 2 * O->N);
    int bc = osp_first(O, p, &rng, t, state);
    free(t); osp_free(O);
    return bc;
}
