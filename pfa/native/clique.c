// Maximum weight clique reductions. A greedy clique gives a lower bound L; a vertex v whose bound w(v) + w(N(v)),
// over the neighbours still kept, is at most L cannot lie in a heavier clique and is peeled, its neighbours' bounds
// lowered in turn (with unit weights: the (L)-core). Greedy cliques are grown from the kept vertices of largest bound,
// each adding, of up to CLQ_DRAW candidates drawn from the common neighbourhood, the one with the largest weight plus the
// weight of its neighbours among the candidates; a growth stops once the clique and its candidates cannot exceed L.
// Rounds of growth and peeling alternate while the bound rises. The kept vertices (the kernel) hold every clique
// heavier than the best found.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CLQ_DRAW 8

// both directions of E edges (eu[i], ev[i]) as CSR over V vertices, by counting: off[V + 1], adj[2 E]
void pfa_clique_csr(int V, int64_t E, const int32_t *eu, const int32_t *ev, int64_t *off, int32_t *adj) {
    memset(off, 0, sizeof(int64_t) * (V + 1));
    for (int64_t i = 0; i < E; i++) { off[eu[i] + 1]++; off[ev[i] + 1]++; }
    for (int v = 0; v < V; v++) off[v + 1] += off[v];
    int64_t *at = malloc(sizeof(int64_t) * V);
    memcpy(at, off, sizeof(int64_t) * V);
    for (int64_t i = 0; i < E; i++) { adj[at[eu[i]]++] = ev[i]; adj[at[ev[i]]++] = eu[i]; }
    free(at);
}

static _Thread_local int64_t *clq_key;
static int clq_by_key(const void *a, const void *b) {
    int64_t x = clq_key[*(const int *)a], y = clq_key[*(const int *)b];
    return x < y ? 1 : x > y ? -1 : 0;
}

// V vertices, CSR adjacency (off[V + 1], adj), weights w. work: the growth's budget in adjacency entries read. keep: one
// 0/1 per vertex out (the kernel); best: the best clique's vertices out, its size in *size. Returns its weight.
int64_t pfa_clique_reduce(int V, const int64_t *off, const int32_t *adj, const int64_t *w, uint64_t seed, int64_t work,
                          int32_t *keep, int32_t *best, int32_t *size) {
    int64_t *ub = malloc(sizeof(int64_t) * V), *active = calloc(V, sizeof(int64_t));
    int *order = malloc(sizeof(int) * V), *cand = malloc(sizeof(int) * V);
    int *clq = malloc(sizeof(int) * V), *queue = malloc(sizeof(int) * V);
    uint32_t *mark = calloc(V, sizeof(uint32_t)), stamp = 0;
    uint8_t *alive = malloc(V), *queued = calloc(V, 1);
    int64_t L = 0, spent = 0;
    int nb = 0;
    for (int v = 0; v < V; v++) {
        alive[v] = 1;
        ub[v] = w[v];
        for (int64_t k = off[v]; k < off[v + 1]; k++) ub[v] += w[adj[k]];
    }
    int start = 0;   // the next start in the order of bounds
    for (int round = 0; round < 64; round++) {
        int n = 0;
        for (int v = 0; v < V; v++) if (alive[v]) order[n++] = v;
        if (n == 0) break;
        clq_key = ub;
        qsort(order, n, sizeof(int), clq_by_key);
        int64_t L0 = L;
        int64_t cap = spent + work / 4 + 1;   // a round's share of the growth
        for (int i = (round == 0 ? 0 : start % n); i < n && spent < cap; i++) {
            int v = order[i];
            if (!alive[v] || ub[v] <= L) continue;
            int nc = 0, m = 1;
            int64_t cw = w[v], room = 0;
            clq[0] = v;
            // Weights outside the common neighbourhood are zero, so scoring a draw is a plain sum.
            for (int64_t k = off[v]; k < off[v + 1]; k++) {
                int u = adj[k];
                if (alive[u]) { cand[nc++] = u; active[u] = w[u]; room += w[u]; }
            }
            spent += off[v + 1] - off[v];
            while (nc > 0 && cw + room > L) {
                int pick = -1;
                int64_t pv = -1;
                int draws = nc < CLQ_DRAW ? nc : CLQ_DRAW;
                for (int d = 0; d < draws; d++) {
                    int u = nc <= CLQ_DRAW ? cand[d] : cand[split_next(&seed) % (uint64_t)nc];
                    int64_t s = w[u];
                    for (int64_t k = off[u]; k < off[u + 1]; k++) s += active[adj[k]];
                    spent += off[u + 1] - off[u];
                    if (s > pv) { pv = s; pick = u; }
                }
                clq[m++] = pick;
                cw += w[pick];
                stamp++;
                for (int64_t k = off[pick]; k < off[pick + 1]; k++) mark[adj[k]] = stamp;
                int nn = 0;
                room = 0;
                for (int j = 0; j < nc; j++) {
                    int u = cand[j];
                    if (mark[u] == stamp) { cand[nn++] = u; room += active[u]; }
                    else active[u] = 0;
                }
                nc = nn;
            }
            for (int j = 0; j < nc; j++) active[cand[j]] = 0;
            if (nc == 0 && cw > L) {
                L = cw;
                nb = m;
                for (int j = 0; j < m; j++) best[j] = clq[j];
            }
        }
        start += n / 4 + 1;
        // peel every vertex whose bound cannot beat L
        int qh = 0, qt = 0;
        for (int v = 0; v < V; v++) if (alive[v] && ub[v] <= L) { queue[qt++] = v; queued[v] = 1; }
        while (qh < qt) {
            int v = queue[qh++];
            alive[v] = 0;
            for (int64_t k = off[v]; k < off[v + 1]; k++) {
                int u = adj[k];
                if (!alive[u]) continue;
                ub[u] -= w[v];
                if (ub[u] <= L && !queued[u]) { queued[u] = 1; queue[qt++] = u; }
            }
        }
        if ((L == L0 && round > 0) || spent >= work) break;
    }
    for (int v = 0; v < V; v++) keep[v] = alive[v];
    *size = nb;
    free(ub); free(active); free(order); free(cand); free(clq); free(queue); free(mark); free(alive); free(queued);
    return L;
}

// The clique walk: a clique C searched by adds, swaps and drops. cnt[v] counts v's neighbours in C and sum[v] their
// indices, so a vertex outside C with cnt = |C| can be added, and one with cnt = |C| - 1 swapped for the one member it
// misses (the index sum of C less sum[v]). Both sets are read from the neighbours of C's two members of least degree.
// A step adds the heaviest addable vertex, or else takes the better of the heaviest swap and the lightest drop; a
// vertex taken out may not re-enter for CLQ_TABU steps plus a draw below the swap set's size, unless the clique would
// then beat the best. Sets of more than CLQ_SAMPLE are read at CLQ_SAMPLE drawn members. After CLQ_STALL steps without a
// new best the walk restarts from a drawn vertex. The state offered to the loop is the complement's
// cover: 1 for every vertex outside the clique, its cost the total weight less the clique's. A slice or hand-over makes
// no step whose most work would pass the run's end (common.c's cap): it returns before it.
#define CLQ_TABU 7
#define CLQ_SAMPLE 64
#define CLQ_STALL 4000

typedef struct {
    int V, nc, na, ns;
    const int64_t *off, *w;
    const int32_t *adj;
    int *C, *pos, *cnt, *addl, *swl, *best, nbest;
    int64_t *sum, csum, cw, bw, total, *tabu;
    uint32_t *mark, stamp;
    uint64_t rng, work, step, last;
    uint64_t dmax, cdeg;   // the greatest degree; C's degrees summed (a step's most work, cw_step_most)
} CWalk;

static void cw_add(CWalk *R, int v) {
    for (int64_t k = R->off[v]; k < R->off[v + 1]; k++) { R->cnt[R->adj[k]]++; R->sum[R->adj[k]] += v; }
    R->work += R->off[v + 1] - R->off[v]; R->cdeg += R->off[v + 1] - R->off[v];
    R->pos[v] = R->nc; R->C[R->nc++] = v; R->cw += R->w[v]; R->csum += v;
}

static void cw_drop(CWalk *R, int v) {
    for (int64_t k = R->off[v]; k < R->off[v + 1]; k++) { R->cnt[R->adj[k]]--; R->sum[R->adj[k]] -= v; }
    R->work += R->off[v + 1] - R->off[v]; R->cdeg -= R->off[v + 1] - R->off[v];
    int p = R->pos[v], last = R->C[--R->nc];
    R->C[p] = last; R->pos[last] = p; R->pos[v] = -1; R->cw -= R->w[v]; R->csum -= v;
}

static void cw_sets(CWalk *R) {   // the add and swap sets from the neighbours of C's two members of least degree
    R->na = R->ns = 0;
    if (R->nc == 0) return;
    int c1 = -1, c2 = -1;
    for (int i = 0; i < R->nc; i++) {
        int c = R->C[i];
        int64_t d = R->off[c + 1] - R->off[c];
        if (c1 < 0 || d < R->off[c1 + 1] - R->off[c1]) { c2 = c1; c1 = c; }
        else if (c2 < 0 || d < R->off[c2 + 1] - R->off[c2]) c2 = c;
    }
    R->work += R->nc;
    R->stamp++;
    for (int64_t k = R->off[c1]; k < R->off[c1 + 1]; k++) {
        int v = R->adj[k];
        R->mark[v] = R->stamp;
        if (R->pos[v] >= 0) continue;
        if (R->cnt[v] == R->nc) R->addl[R->na++] = v;
        else if (R->cnt[v] == R->nc - 1 && R->nc >= 2) R->swl[R->ns++] = v;
    }
    R->work += R->off[c1 + 1] - R->off[c1];
    if (c2 >= 0) {
        for (int64_t k = R->off[c2]; k < R->off[c2 + 1]; k++) {
            int v = R->adj[k];
            if (R->mark[v] != R->stamp && R->pos[v] < 0 && R->cnt[v] == R->nc - 1) R->swl[R->ns++] = v;
        }
        R->work += R->off[c2 + 1] - R->off[c2];
    }
}

static void cw_record(CWalk *R) {
    if (R->cw > R->bw) {
        R->bw = R->cw; R->nbest = R->nc;
        memcpy(R->best, R->C, sizeof(int) * R->nc);
        R->last = R->step;
    }
}

static void cw_restart(CWalk *R) {
    while (R->nc > 0) cw_drop(R, R->C[R->nc - 1]);
    cw_add(R, (int)(split_next(&R->rng) % (uint64_t)R->V));
    R->last = R->step;
}

// The most the next step counts: a restart's drops and add when due, the sets read from two members, then an add, or
// the scan of C with a swap (a drop and an add) or a drop and a restart, every vertex at the greatest degree.
static uint64_t cw_step_most(const CWalk *R) {
    int restart = R->step + 1 - R->last > CLQ_STALL;
    uint64_t n1 = restart ? 1 : (uint64_t)R->nc;
    return (restart ? R->cdeg + R->dmax : 0) + 2 * n1 + 5 * R->dmax;
}

void *pfa_cwalk_open(int V, const int64_t *off, const int32_t *adj, const int64_t *w, uint64_t seed) {
    CWalk *R = calloc(1, sizeof(CWalk));
    R->V = V; R->off = off; R->adj = adj; R->w = w; R->rng = seed;
    for (int v = 0; v < V; v++) if ((uint64_t)(off[v + 1] - off[v]) > R->dmax) R->dmax = (uint64_t)(off[v + 1] - off[v]);
    R->C = malloc(sizeof(int) * V); R->pos = malloc(sizeof(int) * V); R->cnt = calloc(V, sizeof(int));
    R->addl = malloc(sizeof(int) * V); R->swl = malloc(sizeof(int) * V); R->best = malloc(sizeof(int) * V);
    R->sum = calloc(V, sizeof(int64_t)); R->tabu = calloc(V, sizeof(int64_t)); R->mark = calloc(V, sizeof(uint32_t));
    for (int v = 0; v < V; v++) { R->pos[v] = -1; R->total += w[v]; }
    R->bw = -1;
    cw_add(R, (int)(split_next(&R->rng) % (uint64_t)V));
    cw_record(R);
    return R;
}

void pfa_cwalk_close(void *p) {
    CWalk *R = p;
    free(R->C); free(R->pos); free(R->cnt); free(R->addl); free(R->swl); free(R->best); free(R->sum); free(R->tabu);
    free(R->mark); free(R);
}

uint64_t pfa_cwalk_counted(void *p) { return ((CWalk *)p)->work; }
int pfa_cwalk_size(void *p) { return ((CWalk *)p)->V; }

// steps until `left` more work is counted, none whose most work would pass the run's end (common.c's cap); returns the
// best clique's cost (total weight less its weight)
int64_t pfa_cwalk_slice(void *p, uint64_t left) {
    CWalk *R = p;
    uint64_t end = R->work + left;
    const uint64_t w0 = R->work;
    const long cend = cap_open((long)w0);
    while (R->work < end) {
        if (!cap_fits((long)R->work, (long)cw_step_most(R), cend)) break;
        R->step++;
        if (R->step - R->last > CLQ_STALL) cw_restart(R);
        cw_sets(R);
        int64_t st = (int64_t)R->step;
        int pick = -1;
        int64_t pv = 0;
        int draws = R->na <= CLQ_SAMPLE ? R->na : CLQ_SAMPLE;
        int o = R->na > 0 ? (int)(split_next(&R->rng) % (uint64_t)R->na) : 0;   // ties go to a drawn first
        for (int d = 0; d < draws; d++) {
            int v = R->na <= CLQ_SAMPLE ? R->addl[(o + d) % R->na] : R->addl[split_next(&R->rng) % (uint64_t)R->na];
            if (R->tabu[v] > st && R->cw + R->w[v] <= R->bw) continue;
            if (pick < 0 || R->w[v] > pv) { pick = v; pv = R->w[v]; }
        }
        if (pick >= 0) { cw_add(R, pick); cw_record(R); continue; }
        int sv = -1, su = -1;
        int64_t sg = INT64_MIN;
        draws = R->ns <= CLQ_SAMPLE ? R->ns : CLQ_SAMPLE;
        o = R->ns > 0 ? (int)(split_next(&R->rng) % (uint64_t)R->ns) : 0;
        for (int d = 0; d < draws; d++) {
            int v = R->ns <= CLQ_SAMPLE ? R->swl[(o + d) % R->ns] : R->swl[split_next(&R->rng) % (uint64_t)R->ns];
            int u = (int)(R->csum - R->sum[v]);
            int64_t g = R->w[v] - R->w[u];
            if (R->tabu[v] > st && R->cw + g <= R->bw) continue;
            if (g > sg) { sg = g; sv = v; su = u; }
        }
        int du = -1;
        for (int i = 0; i < R->nc; i++) if (du < 0 || R->w[R->C[i]] < R->w[du]) du = R->C[i];
        R->work += R->nc;
        int64_t tt = CLQ_TABU + (R->ns > 0 ? (int64_t)(split_next(&R->rng) % (uint64_t)R->ns) : 0);
        if (sv >= 0 && (du < 0 || sg > -R->w[du])) {
            cw_drop(R, su); cw_add(R, sv);
            R->tabu[su] = st + tt;
            cw_record(R);
        } else if (du >= 0) {
            cw_drop(R, du);
            R->tabu[du] = st + tt;
            if (R->nc == 0) cw_restart(R);
        }
    }
    cap_close((long)(R->work - w0));
    return R->total - R->bw;
}

// the best clique as the complement's cover (1 outside the clique)
void pfa_cwalk_best(void *p, int32_t *x) {
    CWalk *R = p;
    for (int v = 0; v < R->V; v++) x[v] = 1;
    for (int i = 0; i < R->nbest; i++) x[R->best[i]] = 0;
}

// moves the walk to the clique {v : x[v] = 0} (a clique); returns 1, or 0 (declined, unchanged) when its most work
// would pass the run's end (common.c's cap)
int pfa_cwalk_take(void *p, const int32_t *x) {
    CWalk *R = p;
    uint64_t most = R->cdeg + (uint64_t)R->V + R->dmax;
    for (int v = 0; v < R->V; v++) if (!x[v]) most += (uint64_t)(R->off[v + 1] - R->off[v]);
    const uint64_t w0 = R->work;
    if (!cap_fits((long)w0, (long)most, cap_open((long)w0))) return 0;
    while (R->nc > 0) cw_drop(R, R->C[R->nc - 1]);
    for (int v = 0; v < R->V; v++) if (!x[v]) cw_add(R, v);
    R->work += R->V;
    if (R->nc == 0) cw_add(R, (int)(split_next(&R->rng) % (uint64_t)R->V));
    cw_record(R);
    R->last = R->step;
    cap_close((long)(R->work - w0));
    return 1;
}

// SCCWalk's search (Wang, Cai, Chen, Yin, AIJ 2020; an import) on a kernel given as adjacency and non-adjacency lists.
// For each vertex one word: the members it misses (low half) and their index sum mod 2^32 (high half), so the add set
// S0 (misses 0) and the swap set S1 (misses 1, the member missed is the index sum) change only along the non-neighbours
// of a vertex moved, one addition each. Strong configuration checking: a vertex taken out may not re-enter (conf 0)
// until a neighbour of it is added; a restart sets every conf to 1, a swap's or a jump's entering vertex unlocks no
// one. A step takes the
// heaviest allowed add or the best allowed swap (an add only when heavier); with no allowed add, the better of the
// best swap and dropping the lightest of a random half of the clique (a tie swaps); every choice ties to the vertex
// that moved least recently. After maxu steps without raising the restart's best, a walk perturbation: of
// 1 + SW_JUMPS vertices drawn from those allowed and missing at least two members, the one gaining most enters and the
// members it misses leave, whatever the weight. On returning to the same core, take the first draw if a
// uniform jump can be expected to break that core.
// After L such steps the walk restarts: every member out, then random
// adds to a maximal clique. A dense kernel (the caller's flag) takes the long periods and a removed vertex also waits
// SW_TABU steps. The state offered to the loop is the complement's cover, as the clique walk's. A slice or take
// makes no step whose most work would pass the run's end (common.c's cap).
#define SW_JUMPS 100
#define SW_TABU 7
#define SW_TICK 256

typedef struct {
    int V, nc, n0, n1, nbest, maxu, tt, building;
    int64_t L, unimp;
    const int64_t *off, *coff, *w;
    const int32_t *adj, *cadj;
    uint64_t *ms;   // per vertex: the members it misses, count + (index sum << 32)
    int *C, *pos, *S0, *S1, *at, *best, *pool;
    uint8_t *where, *conf;   // where: 0 none, 1 S0, 2 S1, 3 C
    uint8_t *previous;   // membership at the previous perturbation
    int64_t *stamp, *tabu, cw, bw, wlocal, total;
    uint64_t rng, work, step;
    double cpu_end;   // the process CPU at which a slice stops (0: none), read every SW_TICK steps
} SWalk;

static void sw_unset(SWalk *R, int v) {   // v out of S0 or S1
    if (R->where[v] == 1) { int l = R->S0[--R->n0]; R->S0[R->at[v]] = l; R->at[l] = R->at[v]; }
    else if (R->where[v] == 2) { int l = R->S1[--R->n1]; R->S1[R->at[v]] = l; R->at[l] = R->at[v]; }
    R->where[v] = 0;
}

static void sw_place(SWalk *R, int v, int miss) {   // v outside C into the set its count names
    int s = miss == 0 ? 1 : miss == 1 ? 2 : 0;
    if (R->where[v] == s) return;
    sw_unset(R, v);
    if (s == 1) { R->at[v] = R->n0; R->S0[R->n0++] = v; }
    else if (s == 2) { R->at[v] = R->n1; R->S1[R->n1++] = v; }
    R->where[v] = (uint8_t)s;
}

static void sw_in(SWalk *R, int v) {   // v joins C; its non-neighbours' counts rise
    sw_unset(R, v);
    R->where[v] = 3; R->pos[v] = R->nc; R->C[R->nc++] = v; R->cw += R->w[v];
    const uint64_t one = 1 + ((uint64_t)v << 32);
    for (int64_t k = R->coff[v]; k < R->coff[v + 1]; k++) {
        int u = R->cadj[k];
        uint32_t m = (uint32_t)(R->ms[u] += one);
        if (m <= 2 && R->where[u] != 3) sw_place(R, u, (int)m);
    }
    R->work += 1 + R->coff[v + 1] - R->coff[v];
    R->stamp[v] = (int64_t)R->step;
}

static void sw_out(SWalk *R, int v) {   // v leaves C: conf 0, its wait, its non-neighbours' counts fall
    int p = R->pos[v], l = R->C[--R->nc];
    R->C[p] = l; R->pos[l] = p; R->pos[v] = -1; R->cw -= R->w[v]; R->where[v] = 0;
    const uint64_t one = 1 + ((uint64_t)v << 32);
    for (int64_t k = R->coff[v]; k < R->coff[v + 1]; k++) {
        int u = R->cadj[k];
        uint32_t m = (uint32_t)(R->ms[u] -= one);
        if (m <= 1 && R->where[u] != 3) sw_place(R, u, (int)m);
    }
    sw_place(R, v, (int)(uint32_t)R->ms[v]);
    R->work += 1 + R->coff[v + 1] - R->coff[v];
    R->conf[v] = 0; R->tabu[v] = (int64_t)R->step + 1 + R->tt; R->stamp[v] = (int64_t)R->step;
}

static void sw_add(SWalk *R, int v) {   // an add: v's neighbours unlocked
    sw_in(R, v);
    for (int64_t k = R->off[v]; k < R->off[v + 1]; k++) R->conf[R->adj[k]] = 1;
    R->work += R->off[v + 1] - R->off[v];
}

static void sw_swap(SWalk *R, int v) {   // v in, the one member it misses out
    int u = (int)(R->ms[v] >> 32);
    sw_in(R, v); sw_out(R, u);
}

static int sw_allowed(const SWalk *R, int v) { return R->conf[v] && (R->tt == 0 || (int64_t)R->step >= R->tabu[v]); }

static void sw_record(SWalk *R) {
    if (R->cw > R->bw) { R->bw = R->cw; R->nbest = R->nc; memcpy(R->best, R->C, sizeof(int) * R->nc); }
}

static void sw_restart(SWalk *R) {   // every member out, every conf 1; the adds follow step by step
    while (R->nc > 0) sw_out(R, R->C[R->nc - 1]);
    memset(R->conf, 1, R->V);
    memset(R->tabu, 0, sizeof(int64_t) * R->V);
    R->work += R->V;
    R->building = 1;
}

static void sw_perturb(SWalk *R) {
    int n = 0, shared = 0, last = 0;
    int64_t missing = 0;
    for (int v = 0; v < R->V; v++) {
        int member = R->where[v] == 3;
        last += R->previous[v];
        shared += member & R->previous[v];
        R->previous[v] = member;
        uint32_t miss = (uint32_t)R->ms[v];
        if (!member && miss >= 2 && sw_allowed(R, v)) { R->pool[n++] = v; missing += miss; }
    }
    R->work += R->V;
    if (n == 0) return;
    // If both cliques retained three quarters of their members, drop the bias toward small losses
    // when a random jump would remove more than a quarter of the current clique on average.
    int repeat = 4L * shared >= 3L * (last > R->nc ? last : R->nc);
    int draws = repeat && missing > (int64_t)n * R->nc / 4 ? 1 : SW_JUMPS + 1;
    int v = -1;
    int64_t bd = 0;
    for (int j = 0; j < draws; j++) {   // a jump's gain: its weight less the members it misses
        int u = R->pool[split_next(&R->rng) % (uint64_t)n];
        int64_t d = R->w[u];
        for (int64_t k = R->coff[u]; k < R->coff[u + 1]; k++) if (R->where[R->cadj[k]] == 3) d -= R->w[R->cadj[k]];
        R->work += 1 + R->coff[u + 1] - R->coff[u];
        if (v < 0 || d > bd || (d == bd && R->stamp[u] < R->stamp[v])) { v = u; bd = d; }
    }
    for (int64_t k = R->coff[v]; k < R->coff[v + 1]; k++) if (R->where[R->cadj[k]] == 3) sw_out(R, R->cadj[k]);
    R->work += R->coff[v + 1] - R->coff[v];
    sw_in(R, v);
}

static void sw_step(SWalk *R) {
    if (R->building) {   // the restart's random adds to a maximal clique
        if (R->n0 > 0) { sw_add(R, R->S0[split_next(&R->rng) % (uint64_t)R->n0]); R->step++; return; }
        R->building = 0; R->wlocal = R->cw; R->unimp = 0;
        sw_record(R);
    }
    int a = -1, s = -1;
    int64_t sg = 0;
    for (int i = 0; i < R->n0; i++) {
        int v = R->S0[i];
        if (sw_allowed(R, v) && (a < 0 || R->w[v] > R->w[a] || (R->w[v] == R->w[a] && R->stamp[v] < R->stamp[a]))) a = v;
    }
    for (int i = 0; i < R->n1; i++) {
        int v = R->S1[i];
        if (!sw_allowed(R, v)) continue;
        int64_t g = R->w[v] - R->w[R->ms[v] >> 32];
        if (s < 0 || g > sg || (g == sg && R->stamp[v] < R->stamp[s])) { s = v; sg = g; }
    }
    R->work += R->n0 + R->n1;
    if (a >= 0) {
        if (s < 0 || R->w[a] > sg) sw_add(R, a); else sw_swap(R, s);
    } else if (R->nc > 0) {   // the lightest of ceil(|C| / 2) members drawn, ties to the older
        int h = (R->nc + 1) / 2, d = -1;
        memcpy(R->pool, R->C, sizeof(int) * R->nc);
        for (int i = 0; i < h; i++) {
            int j = i + (int)(split_next(&R->rng) % (uint64_t)(R->nc - i)), t = R->pool[i];
            R->pool[i] = R->pool[j]; R->pool[j] = t;
            int v = R->pool[i];
            if (d < 0 || R->w[v] < R->w[d] || (R->w[v] == R->w[d] && R->stamp[v] < R->stamp[d])) d = v;
        }
        R->work += R->nc + h;
        if (s >= 0 && !(-R->w[d] > sg)) sw_swap(R, s); else sw_out(R, d);
    } else if (s >= 0) sw_swap(R, s);
    R->step++;
    if (R->cw > R->wlocal) { R->wlocal = R->cw; R->unimp = 0; sw_record(R); return; }
    if (++R->unimp % R->maxu == 0) {
        sw_perturb(R);
        R->step++;
        if (R->cw > R->wlocal) { R->wlocal = R->cw; R->unimp = 0; sw_record(R); return; }
    }
    if (R->unimp >= R->L) sw_restart(R);
}

// The most the next step counts: every member out and the conf reset (a restart), the sets scanned, a swap or an add
// and a drop, a perturbation's scan, 1 + SW_JUMPS priced draws and |C| + 1 moves, each at most V - 1 lists' entries.
static uint64_t sw_step_most(const SWalk *R) {
    uint64_t V = (uint64_t)R->V, c = (uint64_t)R->nc + 2;
    return (c + 2) * (2 * V + 2) + 4 * V + 3 * c + (SW_JUMPS + 1) * (V + 1) + 2;
}

void *pfa_sccw_open(int V, const int64_t *off, const int32_t *adj, const int64_t *coff, const int32_t *cadj,
                    const int64_t *w, int dense, uint64_t seed) {
    SWalk *R = calloc(1, sizeof(SWalk));
    R->V = V; R->off = off; R->adj = adj; R->coff = coff; R->cadj = cadj; R->w = w; R->rng = seed;
    R->ms = calloc(V, sizeof(uint64_t));
    R->previous = calloc(V, 1);
    R->C = malloc(sizeof(int) * V); R->pos = malloc(sizeof(int) * V); R->S0 = malloc(sizeof(int) * V);
    R->S1 = malloc(sizeof(int) * V); R->at = malloc(sizeof(int) * V); R->best = malloc(sizeof(int) * V);
    R->pool = malloc(sizeof(int) * V); R->where = calloc(V, 1); R->conf = malloc(V);
    R->stamp = calloc(V, sizeof(int64_t)); R->tabu = calloc(V, sizeof(int64_t));
    R->L = dense ? 15000 : 4000; R->maxu = dense ? 3000 : 500; R->tt = dense ? SW_TABU : 0;
    for (int v = 0; v < V; v++) { R->pos[v] = -1; R->total += w[v]; R->at[v] = v; R->S0[v] = v; R->where[v] = 1; }
    R->n0 = V; R->bw = -1;
    sw_restart(R);
    while (R->building) sw_step(R);
    return R;
}

void pfa_sccw_close(void *p) {
    SWalk *R = p;
    free(R->previous);
    free(R->ms); free(R->C); free(R->pos); free(R->S0); free(R->S1); free(R->at); free(R->best); free(R->pool);
    free(R->where); free(R->conf); free(R->stamp); free(R->tabu); free(R);
}

uint64_t pfa_sccw_counted(void *p) { return ((SWalk *)p)->work; }
int pfa_sccw_size(void *p) { return ((SWalk *)p)->V; }
void pfa_sccw_deadline(void *p, double cpu_end) { ((SWalk *)p)->cpu_end = cpu_end; }

// steps until `left` more work is counted or the deadline (pfa_sccw_deadline), none whose most work would pass the
// run's end; returns the best clique's cost (total weight less its weight)
int64_t pfa_sccw_slice(void *p, uint64_t left) {
    SWalk *R = p;
    uint64_t end = R->work + left;
    const uint64_t w0 = R->work;
    const long cend = cap_open((long)w0);
    for (uint64_t i = 1; R->work < end && cap_fits((long)R->work, (long)sw_step_most(R), cend); i++) {
        if (R->cpu_end > 0 && i % SW_TICK == 0 && cpu_now() >= R->cpu_end) break;
        sw_step(R);
    }
    cap_close((long)(R->work - w0));
    return R->total - R->bw;
}

void pfa_sccw_best(void *p, int32_t *x) {   // the best clique as the complement's cover (1 outside the clique)
    SWalk *R = p;
    for (int v = 0; v < R->V; v++) x[v] = 1;
    for (int i = 0; i < R->nbest; i++) x[R->best[i]] = 0;
}

// moves the walk to the clique {v : x[v] = 0}, as a restart from it (every conf 1); returns 1, or 0 (declined,
// unchanged) when its most work would pass the run's end
int pfa_sccw_take(void *p, const int32_t *x) {
    SWalk *R = p;
    uint64_t most = (uint64_t)(R->nc + 2) * (2 * (uint64_t)R->V + 2) + 2 * (uint64_t)R->V;
    for (int v = 0; v < R->V; v++) if (!x[v]) most += 2 * (uint64_t)R->V;
    const uint64_t w0 = R->work;
    if (!cap_fits((long)w0, (long)most, cap_open((long)w0))) return 0;
    sw_restart(R);
    R->building = 0;
    for (int v = 0; v < R->V; v++) if (!x[v]) sw_in(R, v);
    R->work += R->V;
    R->wlocal = R->cw; R->unimp = 0;
    sw_record(R);
    cap_close((long)(R->work - w0));
    return 1;
}
