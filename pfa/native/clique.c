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
    int64_t *ub = malloc(sizeof(int64_t) * V);
    int *order = malloc(sizeof(int) * V), *cand = malloc(sizeof(int) * V), *next = malloc(sizeof(int) * V);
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
            for (int64_t k = off[v]; k < off[v + 1]; k++) {
                int u = adj[k];
                if (alive[u]) { cand[nc++] = u; room += w[u]; }
            }
            spent += off[v + 1] - off[v];
            while (nc > 0 && cw + room > L) {
                int pick = -1;
                int64_t pv = -1;
                int draws = nc < CLQ_DRAW ? nc : CLQ_DRAW;
                stamp++;
                for (int j = 0; j < nc; j++) mark[cand[j]] = stamp;
                for (int d = 0; d < draws; d++) {
                    int u = nc <= CLQ_DRAW ? cand[d] : cand[split_next(&seed) % (uint64_t)nc];
                    int64_t s = w[u];
                    for (int64_t k = off[u]; k < off[u + 1]; k++) if (mark[adj[k]] == stamp) s += w[adj[k]];
                    spent += off[u + 1] - off[u];
                    if (s > pv) { pv = s; pick = u; }
                }
                clq[m++] = pick;
                cw += w[pick];
                stamp++;
                for (int64_t k = off[pick]; k < off[pick + 1]; k++) mark[adj[k]] = stamp;
                int nn = 0;
                room = 0;
                for (int j = 0; j < nc; j++) if (mark[cand[j]] == stamp) { next[nn++] = cand[j]; room += w[cand[j]]; }
                memcpy(cand, next, sizeof(int) * nn);
                nc = nn;
            }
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
    free(ub); free(order); free(cand); free(next); free(clq); free(queue); free(mark); free(alive); free(queued);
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
