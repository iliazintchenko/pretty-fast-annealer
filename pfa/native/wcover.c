// Minimum weight vertex cover (the complement of a maximum weight independent set): cover.c's state and edge
// weights with a positive weight per vertex. The exchange compares vertices by score per vertex weight: the removal
// takes the vertex of C with the greatest score / weight (the least edge loss per unit of weight shed), the addition
// the endpoint of a drawn uncovered edge with the greater score / weight, configuration checking as cover.c. A step
// removes one vertex, then adds endpoints of drawn uncovered edges while the cover's weight stays below the best's
// (the weighted counterpart of cover.c's fixed size), raises the uncovered edges' weights (fw.c), and drops every vertex
// of C the additions made redundant (score 0: all its edges covered twice). A complete cover is recorded when lighter
// than the best, and vertices are then dropped (greatest score / weight first) until an edge is uncovered. The removal
// scans C when it holds at most WCOV_SCAN vertices, else draws WCOV_SAMPLE of C and takes the best of them.
// Also: the weighted greedy start, the weighted presolve, the weighted exact crossover and the weighted region move
// (both by a minimum cut).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

#define WCOV_SCAN 256
#define WCOV_SAMPLE 64

typedef struct {
    Cov S;
    const int64_t *vw;
    int64_t wc, best;                // the weight of C; the best cover's weight
    int done;
    int64_t target;
    long best_step;
    int *best_out, *added, na;       // the additions of the current step
    uint64_t work, told;
} WCovRun;

static inline double wcov_ratio(const WCovRun *R, int v) { return (double)R->S.ds[v] / (double)R->vw[v]; }

static void wcov_add(WCovRun *R, int v) { R->S.touch = 0; cov_add(&R->S, v); R->wc += R->vw[v]; R->work += R->S.touch + MEM_LINE; }
static void wcov_remove(WCovRun *R, int v) { R->S.touch = 0; cov_remove(&R->S, v); R->wc -= R->vw[v]; R->work += R->S.touch + MEM_LINE; }

// The vertex of C to remove: the greatest score / weight, the tabu excepted, ties to the oldest; over all of C or a
// sample of it.
static int wcov_pick_remove(WCovRun *R, int skip_tabu) {
    Cov *S = &R->S;
    int nc = S->nc, b = -1; double bm = -1e300; long bt = 0;
    int full = nc <= WCOV_SCAN, n = full ? nc : WCOV_SAMPLE;
    for (int t = 0; t < n; t++) {
        int v = S->clist[full ? t : rng_below(&S->rng, nc)];
        if (skip_tabu && v == S->tabu && nc > 1) continue;
        double r = wcov_ratio(R, v);
        if (b < 0 || r > bm || (r == bm && S->ts[v] < bt)) { b = v; bm = r; bt = S->ts[v]; }
    }
    R->work += (uint64_t)n * (MEM_SEQ + 3 * MEM_LINE);
    return b < 0 ? S->clist[0] : b;
}

// Greedy independent set by greatest weight / (live degree + 1), ties to the lowest index. Each vertex holds
// one heap slot, at[v]. Its key only rises as its degree falls. A settled vertex (degree -1) skips its turn.
typedef struct { double k; int v; } WHeap;
static int wh_above(WHeap a, WHeap b) { return a.k > b.k || (a.k == b.k && a.v < b.v); }

static void wh_raise(WHeap *h, int *at, int i, double k, int v) {
    WHeap x = {k, v};
    while (i > 0 && wh_above(x, h[(i - 1) / 2])) {
        h[i] = h[(i - 1) / 2]; at[h[i].v] = i;
        i = (i - 1) / 2;
    }
    h[i] = x; at[v] = i;
}

static int wh_pop(WHeap *h, int *at, int n) {   // n entries left after the pop
    int v = h[0].v, i = 0;
    WHeap x = h[n];
    while (i < n / 2) {
        int c = 2 * i + 1;
        if (c + 1 < n && wh_above(h[c + 1], h[c])) c++;
        if (!wh_above(h[c], x)) break;
        h[i] = h[c]; at[h[i].v] = i;
        i = c;
    }
    h[i] = x; at[x.v] = i;
    return v;
}

// Fill backwards from row ends, retaining input order. The two-for-one rule needs sorted edges.
static void wcov_rows(int V, int E, const int *eu, const int *ev, int **off, int **nbr, int sorted) {
    int *p = *off = calloc(V + 1, sizeof(int)), *a = *nbr = malloc((2L * E + 1) * sizeof(int));
    for (int e = 0; e < E; e++) { p[eu[e]]++; p[ev[e]]++; }
    for (int v = 1; v <= V; v++) p[v] += p[v - 1];
    for (int e = E - 1; e >= 0; e--) {
        if (sorted && e && !(eu[e - 1] < eu[e] || (eu[e - 1] == eu[e] && ev[e - 1] < ev[e]))) abort();
        a[--p[ev[e]]] = eu[e]; a[--p[eu[e]]] = ev[e];
    }
}

void pfa_wcover_greedy(int V, int E, const int *eu, const int *ev, const int64_t *vw, int *inc) {
    int *off, *nbr, *at = malloc((V + 1) * sizeof(int)), *deg = malloc((V + 1) * sizeof(int));
    wcov_rows(V, E, eu, ev, &off, &nbr, 0);
    WHeap *h = malloc(V * sizeof(WHeap));
    for (int v = 0; v < V; v++) { deg[v] = off[v + 1] - off[v]; wh_raise(h, at, v, (double)vw[v] / (deg[v] + 1), v); }
    for (int n = V; n > 0; ) {
        int v = wh_pop(h, at, --n);
        if (deg[v] < 0) continue;
        inc[v] = 0; deg[v] = -1;
        for (int i = off[v]; i < off[v + 1]; i++) {
            int u = nbr[i];
            if (deg[u] < 0) continue;
            inc[u] = 1; deg[u] = -1;
            for (int j = off[u]; j < off[u + 1]; j++) {
                int y = nbr[j];
                if (deg[y] >= 0) { deg[y]--; wh_raise(h, at, at[y], (double)vw[y] / (deg[y] + 1), y); }
            }
        }
    }
    free(h); free(at); free(off); free(nbr); free(deg);
}

// The cover opening plus one pass to sum vertex weights, also the budget charge when the exchange has no slice.
uint64_t pfa_wcover_opening(int V, int E) { return cov_open_work(V, E) + MEM_SEQ * V; }

// The search, resumable, as pfa_cover_open/slice: opened on the cover (or any set) inc, the edge weights w and the
// vertex weights vw; best_out gets the lightest cover found (inc itself until one is complete). Ends at a cover of
// weight target or less (target > 0) or at max_steps steps. stats (10): steps, best weight, step of the best, work,
// uncovered edges, |C|, scalings, weight of C, done, the work since the last slice told it.
WCovRun *pfa_wcover_open(int V, int E, const int *eu, const int *ev, const int64_t *vw, int *inc, uint64_t *w,
                         int64_t target, uint64_t seed, int *best_out) {
    WCovRun *R = calloc(1, sizeof *R);
    cov_init(&R->S, V, E, eu, ev, inc, w, seed);
    R->vw = vw; R->target = target; R->best_out = best_out;
    R->added = malloc((V + 1) * sizeof(int));
    for (int v = 0; v < V; v++) if (inc[v]) R->wc += vw[v];
    R->best = R->S.nu == 0 ? R->wc : INT64_MAX;
    memcpy(best_out, inc, V * sizeof(int));
    R->work = pfa_wcover_opening(V, E);
    return R;
}

// Drops every vertex of C that is redundant (score 0) among the neighbours of the vertices added this step.
static void wcov_prune(WCovRun *R) {
    Cov *S = &R->S;
    for (int t = 0; t < R->na; t++) {
        int a = R->added[t];
        if (S->inc[a] && S->ds[a] == 0) wcov_remove(R, a);
        if (!S->inc[a]) continue;
        for (int i = S->off[a]; i < S->off[a + 1]; i++) {
            int n = S->nbr[i];
            R->work += MEM_SEQ + 2 * MEM_LINE;
            if (S->inc[n] && S->ds[n] == 0) wcov_remove(R, n);
        }
    }
    R->na = 0;
}

int64_t pfa_wcover_slice(WCovRun *R, long max_steps, uint64_t work, double *stats) {
    Cov *S = &R->S;
    const uint64_t w0 = R->work;
    const int V = S->V;
    while (!R->done) {
        if (S->nu == 0) {
            if (R->wc < R->best) { R->best = R->wc; R->best_step = S->step; memcpy(R->best_out, S->inc, V * sizeof(int)); R->work += (uint64_t)V * MEM_SEQ; }
            if (R->target > 0 && R->wc <= R->target) { R->done = 1; break; }
            if (S->nc == 0) { R->done = 1; break; }   // the empty cover: no edge
            wcov_remove(R, wcov_pick_remove(R, 0));               // a vertex shed: the search goes on below the best
            continue;
        }
        if (S->step >= max_steps) { R->done = 1; break; }
        if (R->work - w0 >= work && R->work > w0) break;
        if (S->nc > 0) { int rv = wcov_pick_remove(R, 1); wcov_remove(R, rv); S->ts[rv] = S->step; }
        while (S->nu > 0) {   // additions while the cover stays lighter than the best
            int e = S->ulist[rng_below(&S->rng, S->nu)], a = S->eu[e], b = S->ev[e], av;
            if (!S->conf[a]) av = b;
            else if (!S->conf[b]) av = a;
            else {
                double ra = wcov_ratio(R, a), rb = wcov_ratio(R, b);
                av = (ra > rb || (ra == rb && S->ts[a] < S->ts[b])) ? a : b;
            }
            R->work += 9 * MEM_LINE;
            if (R->wc + R->vw[av] >= R->best) break;
            wcov_add(R, av);
            S->ts[av] = S->step; S->tsc[S->cpos[av]] = S->step;
            S->tabu = av;
            R->added[R->na++] = av;
            if (R->na >= V) break;
        }
        R->work += (uint64_t)S->nu * (MEM_SEQ + 5 * MEM_LINE);
        long forgets = S->fw.forgets;
        cov_weights(S);
        if (S->fw.forgets != forgets) R->work += (uint64_t)S->E * (2 * MEM_SEQ8 + 2 * MEM_SEQ + 4 * MEM_LINE) + (uint64_t)V * MEM_SEQ + (uint64_t)S->nc * (MEM_SEQ + MEM_LINE);
        wcov_prune(R);
        S->step++;
    }
    if (stats) {
        stats[0] = (double)S->step; stats[1] = (double)R->best; stats[2] = (double)R->best_step; stats[3] = (double)R->work;
        stats[4] = (double)S->nu; stats[5] = (double)S->nc; stats[6] = (double)S->fw.forgets; stats[7] = (double)R->wc;
        stats[8] = R->done; stats[9] = (double)(R->work - R->told);
    }
    R->told = R->work;
    return R->best;
}

void pfa_wcover_close(WCovRun *R) { cov_free(&R->S); free(R->added); free(R); }

uint64_t pfa_wcover_counted(const WCovRun *R) { return R->work; }

// The weighted presolve: exact reductions for a maximum weight independent set, to a fixed point, from a queue (the
// weighted rules of Lamm, Schulz, Strash, Williger and Zhang). For a vertex v: if w(v) >= the weight of its live
// neighbours, v enters the set (neighbourhood removal; degree 0 included); if v has one neighbour u (w(v) < w(u)), v is
// folded into u: w(u) -= w(v), v leaves, and v enters the set exactly when u does not; if v has two neighbours u, x,
// not adjacent, and w(v) >= both (w(v) < w(u) + w(x)), v, u and x are folded into a new vertex of weight
// w(u) + w(x) - w(v) adjacent to their other neighbours (it in the set: u and x; else v); if v's degree is at most
// WRED_SIMP and its neighbours pairwise adjacent (simplicial): with w(v) at least every neighbour's, v enters the set;
// else the neighbours no heavier than v leave (dominated) and v's weight is taken off the rest, v leaving (it enters
// the set when none of them does: weight transfer, Gu, Zheng, Lamm, Strash and Schulz); if
// v's degree is at most WRED_DOM and a neighbour u has N[u] inside N[v] and w(u) >= w(v), v leaves the graph
// (domination: some maximum set avoids v). A vertex is queued when its neighbourhood or weights change. The lists
// live in one pool as cover.c's presolve's: an entry of a vertex that has left is skipped; folded vertices are
// numbered from V.
#define WRED_SIMP 16
#define WRED_DOM 64

// A leaf and a simplicial transfer both subtract v's weight from the remaining neighbours.
// Update their neighbourhood sums and wake their neighbours before queueing each changed vertex.
static void wred_transfer(Mis *M, int v, int *nb, int n) {
    int kept = 0;
    int64_t d = M->w[v];
    M->alive[v] = 0;
    for (int t = 0; t < n; t++) {
        int y = nb[t];
        if (!M->alive[y]) continue;
        nb[kept++] = y; M->deg[y]--; M->wn[y] -= d; M->w[y] -= d;
        for (int64_t i = M->st[y], e = i + M->ln[y]; i < e; i++) {
            int z = M->pool[i];
            if (M->alive[z]) { M->wn[z] -= d; red_push(&M->todo, z); }
        }
        red_push(&M->todo, y);
    }
    mis_record(M, v, nb, kept);
}

static int wred_clique(Mis *M, const int *nb, int n) {
    int s = ++M->stamp;
    for (int i = 0; i < n; i++) M->mark[nb[i]] = s;
    for (int t = 0; t < n; t++) {
        int y = nb[t], c = 0;
        for (int64_t i = M->st[y], e = i + M->ln[y]; i < e; i++) c += M->mark[M->pool[i]] == s;
        if (c != n - 1) return 0;
    }
    return 1;
}

static void wred_rule(void *state, int v) {
    Mis *M = state;
    if (!M->alive[v]) return;
    if (M->w[v] >= M->wn[v]) { mis_take(M, v); return; }
    int n = M->deg[v];
    if (n <= WRED_SIMP) {
        int nb[WRED_SIMP];
        mis_neighbours(M, v, nb);
        if (n == 1) { M->f1++; wred_transfer(M, v, nb, n); return; }
        if (n == 2 && mis_pair(M, v, nb[0], nb[1])) return;
        if (wred_clique(M, nb, n)) {
            int heavier = 0;
            for (int t = 0; t < n; t++) heavier |= M->w[nb[t]] > M->w[v];
            if (!heavier) { M->simp++; mis_take(M, v); return; }
            for (int t = 0; t < n; t++) if (M->w[nb[t]] <= M->w[v]) { M->c_dom++; mis_kill(M, nb[t]); }
            M->tr++; wred_transfer(M, v, nb, n);
            return;
        }
    }
    if (n <= WRED_DOM) mis_dominate(M, v);
}

// counts (9): kernel vertices, kernel edges, taken, folds of degree 1, simplicial takes, weight settled (taken and
// folded), dominated, folds of degree 2, simplicial weight transfers
void *pfa_wmis_reduce(int V, int E, const int *eu, const int *ev, const int64_t *vw, int64_t *counts) {
    Mis *M = mis_reduce(V, E, eu, ev, vw, wred_rule, NULL);
    int64_t c[9] = {M->k, M->ke, M->nt, M->f1, M->simp, M->settled, M->c_dom, M->nf, M->tr};
    memcpy(counts, c, sizeof c);
    return M;
}

void pfa_wmis_kernel(void *h, int *ku, int *kv, int64_t *kw) {
    Mis *M = h;
    pfa_mis_kernel(h, ku, kv);
    for (int i = 0; i < M->k; i++) kw[i] = M->w[M->ids[i]];
}

void pfa_wmis_lift(void *h, const int *kcover, int *cover) { pfa_mis_lift(h, kcover, cover); }
void pfa_wmis_close(void *h) { pfa_mis_close(h); }

// The weighted exact crossover: of two independent sets A and B (given as covers), the common part C and a maximum
// weight independent set of the bipartite G[A ^ B] (A \ B on the left, B \ A on the right), by a minimum cut: source to
// each left vertex at its weight, left to right unbounded, each right vertex to the sink at its weight (Dinic). The
// set is the left vertices reachable from the source in the residual graph and the right ones not reachable. The child
// is never heavier as a cover than either parent; checked, any failure aborts.
typedef struct {
    int V, *off, *nbr;
    char *side; int *loc, *ids, *aoff, *ato, *lev, *it, *qu; int64_t *cap;
    uint64_t work;
} WComb;

void *pfa_wcombine_open(int V, int E, const int *eu, const int *ev) {
    WComb *K = calloc(1, sizeof *K);
    K->V = V;
    wcov_rows(V, E, eu, ev, &K->off, &K->nbr, 0);
    K->side = malloc(V + 1); K->loc = malloc((V + 1) * sizeof(int)); K->ids = malloc((V + 2) * sizeof(int));
    K->aoff = malloc((V + 3) * sizeof(int)); K->lev = malloc((V + 2) * sizeof(int)); K->it = malloc((V + 2) * sizeof(int));
    K->qu = malloc((V + 2) * sizeof(int));
    long A = 4L * E + 4L * V + 8;
    K->ato = malloc(A * sizeof(int)); K->cap = malloc(A * sizeof(int64_t));
    K->work = (uint64_t)V * 4 * MEM_LINE + (uint64_t)E * 6 * (MEM_SEQ + MEM_LINE);
    return K;
}

int64_t pfa_wcombine(void *h, const int *ca, const int *cb, const int64_t *vw, int *child) {
    WComb *K = h;
    const int V = K->V, *off = K->off, *nbr = K->nbr;
    char *side = K->side;
    uint64_t trav = 0;
    int64_t wa = 0, wb = 0;
    int n = 0;
    for (int v = 0; v < V; v++) {
        side[v] = (char)((!ca[v]) | (!cb[v]) << 1);
        wa += ca[v] ? vw[v] : 0; wb += cb[v] ? vw[v] : 0;
        if (side[v] == 1 || side[v] == 2) { K->loc[v] = n; K->ids[n++] = v; }
    }
    for (int v = 0; v < V; v++)
        if (side[v]) for (int i = off[v]; i < off[v + 1]; i++) { trav++; if (side[v] & side[nbr[i]]) abort(); }
    // the network: nodes 0 .. n - 1 the difference, n the source, n + 1 the sink; arcs as (tail-sorted) pairs, built
    // by counting: each left vertex: source arc pair, one pair per right neighbour; each right vertex: sink arc pair
    int s = n, t = n + 1, N = n + 2;
    int *deg = K->lev;   // a count per node, reused
    for (int x = 0; x < N; x++) deg[x] = 0;
    for (int i = 0; i < n; i++) {
        int v = K->ids[i];
        if (side[v] == 1) {
            deg[s]++; deg[i]++;
            for (int j = off[v]; j < off[v + 1]; j++) if (side[nbr[j]] == 2) { deg[i]++; deg[K->loc[nbr[j]]]++; trav++; }
        } else { deg[i]++; deg[t]++; }
    }
    K->aoff[0] = 0;
    for (int x = 0; x < N; x++) K->aoff[x + 1] = K->aoff[x] + deg[x];
    int *fill = K->it;
    for (int x = 0; x < N; x++) fill[x] = K->aoff[x];
    // pairs are not adjacent in a tail-sorted layout: each arc keeps its reverse's index (rev)
    int M = K->aoff[N];
    int *rev = malloc((M + 1) * sizeof(int));
    #define WC_ARC(x, y, c) do { int p = fill[x]++, r = fill[y]++; K->ato[p] = y; K->cap[p] = c; K->ato[r] = x; K->cap[r] = 0; rev[p] = r; rev[r] = p; } while (0)
    const int64_t INF = INT64_MAX / 4;
    for (int i = 0; i < n; i++) {
        int v = K->ids[i];
        if (side[v] == 1) {
            WC_ARC(s, i, vw[v]);
            for (int j = off[v]; j < off[v + 1]; j++) if (side[nbr[j]] == 2) WC_ARC(i, K->loc[nbr[j]], INF);
        } else WC_ARC(i, t, vw[v]);
    }
    #undef WC_ARC
    int64_t flow = 0;
    for (;;) {   // Dinic: levels by breadth-first search, then blocking flow by depth-first search (iterative)
        for (int x = 0; x < N; x++) K->lev[x] = -1;
        int qh = 0, qt = 0; K->qu[qt++] = s; K->lev[s] = 0;
        while (qh < qt) {
            int x = K->qu[qh++];
            for (int a = K->aoff[x]; a < K->aoff[x + 1]; a++) { trav++; int y = K->ato[a]; if (K->cap[a] > 0 && K->lev[y] < 0) { K->lev[y] = K->lev[x] + 1; K->qu[qt++] = y; } }
        }
        if (K->lev[t] < 0) break;
        for (int x = 0; x < N; x++) K->it[x] = K->aoff[x];
        int *stk = malloc((N + 1) * sizeof(int)), *arc = malloc((N + 1) * sizeof(int));
        for (;;) {   // one augmenting path along levels, a stack of arcs
            int sp = 0, x = s;
            while (x != t) {
                int a = K->it[x], found = 0;
                for (; a < K->aoff[x + 1]; a++) { trav++; int y = K->ato[a]; if (K->cap[a] > 0 && K->lev[y] == K->lev[x] + 1) { found = 1; break; } }
                K->it[x] = a;
                if (!found) {
                    K->lev[x] = -2;   // dead end
                    if (sp == 0) break;
                    x = stk[--sp]; K->it[x]++;
                    continue;
                }
                stk[sp] = x; arc[sp++] = a; x = K->ato[a];
            }
            if (x != t) break;
            int64_t f = INF;
            for (int i = 0; i < sp; i++) if (K->cap[arc[i]] < f) f = K->cap[arc[i]];
            for (int i = 0; i < sp; i++) { K->cap[arc[i]] -= f; K->cap[rev[arc[i]]] += f; }
            flow += f;
        }
        free(stk); free(arc);
    }
    free(rev);
    // the cut: reachable from the source in the residual graph
    for (int x = 0; x < N; x++) K->lev[x] = 0;
    int qh = 0, qt = 0; K->qu[qt++] = s; K->lev[s] = 1;
    while (qh < qt) {
        int x = K->qu[qh++];
        for (int a = K->aoff[x]; a < K->aoff[x + 1]; a++) { trav++; int y = K->ato[a]; if (K->cap[a] > 0 && !K->lev[y]) { K->lev[y] = 1; K->qu[qt++] = y; } }
    }
    int64_t wchild = 0, wdiff = 0;
    for (int v = 0; v < V; v++) {
        int in = side[v] == 3;
        if (side[v] == 1 || side[v] == 2) { wdiff += vw[v]; in = (side[v] == 1) == (K->lev[K->loc[v]] == 1); }
        child[v] = !in; wchild += child[v] ? vw[v] : 0;
    }
    (void)wdiff;
    if (wchild > wa || wchild > wb) abort();
    for (int v = 0; v < V; v++)
        if (!child[v]) for (int i = off[v]; i < off[v + 1]; i++) { trav++; if (!child[nbr[i]]) abort(); }
    (void)flow;
    K->work += trav * (MEM_SEQ + 2 * MEM_LINE) + (uint64_t)V * 12 * MEM_LINE;
    return wchild;
}

uint64_t pfa_wcombine_counted(const void *h) { return ((const WComb *)h)->work; }

void pfa_wcombine_close(void *h) {
    WComb *K = h;
    free(K->off); free(K->nbr); free(K->side); free(K->loc); free(K->ids); free(K->aoff); free(K->lev); free(K->it); free(K->qu);
    free(K->ato); free(K->cap); free(K);
}

// A maximum weight independent set of a bipartite graph by a minimum cut (as pfa_wcombine's): n nodes, side[i] 1 left or
// 2 right, weights w[i], each left node's right neighbours ladj[loff[i] .. loff[i + 1]] (local indices). in[i] set to
// 1 for the set's nodes. The workspace F grows on demand. Returns the traversals made (the work's measure): the arc
// count M (2 n plus twice the left nodes' ladj entries) and the cut's; F->tend limits the cut alone.
// end > 0: wflow_cut gives up at that process CPU time with cut 0 (no cut); cut 1 when it ends with one.
// tend > 0: wflow_cut's traversals stay below tend; it stops before the one that would reach it, with cut 0 and tstop 1
// (F's arcs, levels and in[] then hold nothing to read). tend 0 (as calloc leaves it): no such limit.
typedef struct { int ncap, acap, *aoff, *ato, *rev, *lev, *it, *qu, *stk, *arc; int64_t *cap; double end; int cut; uint64_t tend; int tstop; } WFlow;

static void wflow_room(WFlow *F, int N, int M) {
    if (N + 1 > F->ncap) {
        F->ncap = 2 * (N + 1);
        F->aoff = realloc(F->aoff, (F->ncap + 1) * sizeof(int)); F->lev = realloc(F->lev, F->ncap * sizeof(int));
        F->it = realloc(F->it, F->ncap * sizeof(int)); F->qu = realloc(F->qu, F->ncap * sizeof(int));
        F->stk = realloc(F->stk, F->ncap * sizeof(int)); F->arc = realloc(F->arc, F->ncap * sizeof(int));
    }
    if (M > F->acap) {
        F->acap = 2 * M;
        F->ato = realloc(F->ato, F->acap * sizeof(int)); F->rev = realloc(F->rev, F->acap * sizeof(int));
        F->cap = realloc(F->cap, F->acap * sizeof(int64_t));
    }
}

static void wflow_free(WFlow *F) { free(F->aoff); free(F->ato); free(F->rev); free(F->lev); free(F->it); free(F->qu); free(F->stk); free(F->arc); free(F->cap); }

// Dinic on F (arcs aoff/ato/cap/rev over N nodes) from s to t, then F->lev[x] = 1 for the nodes the source reaches in
// the residual graph (the minimum cut's source side); with F->end, the clock read each phase and every 64th path; with
// F->tend, each traversal compared with it first. Returns the traversals made.
static uint64_t wflow_cut(WFlow *F, int N, int s, int t) {
    uint64_t trav = 0;
    const uint64_t tlast = F->tend ? F->tend - 1 : UINT64_MAX;   // trav == tlast: no traversal more
    #define WF_TRAV() do { if (trav == tlast) { F->tstop = 1; return trav; } trav++; } while (0)
    const int64_t INF = INT64_MAX / 4;
    F->cut = 0; F->tstop = 0;
    for (long path = 0;;) {   // Dinic
        if (F->end > 0 && cpu_now() >= F->end) return trav;
        for (int x = 0; x < N; x++) F->lev[x] = -1;
        int qh = 0, qt = 0; F->qu[qt++] = s; F->lev[s] = 0;
        while (qh < qt) {
            int x = F->qu[qh++];
            for (int a = F->aoff[x]; a < F->aoff[x + 1]; a++) { WF_TRAV(); int y = F->ato[a]; if (F->cap[a] > 0 && F->lev[y] < 0) { F->lev[y] = F->lev[x] + 1; F->qu[qt++] = y; } }
        }
        if (F->lev[t] < 0) break;
        for (int x = 0; x < N; x++) F->it[x] = F->aoff[x];
        for (;;) {
            if (F->end > 0 && !(++path & 63) && cpu_now() >= F->end) return trav;
            int sp = 0, x = s;
            while (x != t) {
                int a = F->it[x], found = 0;
                for (; a < F->aoff[x + 1]; a++) { WF_TRAV(); int y = F->ato[a]; if (F->cap[a] > 0 && F->lev[y] == F->lev[x] + 1) { found = 1; break; } }
                F->it[x] = a;
                if (!found) { F->lev[x] = -2; if (sp == 0) break; x = F->stk[--sp]; F->it[x]++; continue; }
                F->stk[sp] = x; F->arc[sp++] = a; x = F->ato[a];
            }
            if (x != t) break;
            int64_t f = INF;
            for (int i = 0; i < sp; i++) if (F->cap[F->arc[i]] < f) f = F->cap[F->arc[i]];
            for (int i = 0; i < sp; i++) { F->cap[F->arc[i]] -= f; F->cap[F->rev[F->arc[i]]] += f; }
        }
    }
    for (int x = 0; x < N; x++) F->lev[x] = 0;
    int qh = 0, qt = 0; F->qu[qt++] = s; F->lev[s] = 1;
    while (qh < qt) {
        int x = F->qu[qh++];
        for (int a = F->aoff[x]; a < F->aoff[x + 1]; a++) { WF_TRAV(); int y = F->ato[a]; if (F->cap[a] > 0 && !F->lev[y]) { F->lev[y] = 1; F->qu[qt++] = y; } }
    }
    #undef WF_TRAV
    F->cut = 1;
    return trav;
}

static uint64_t wflow_mwis(WFlow *F, int n, const char *side, const int64_t *w, const int *loff, const int *ladj, char *in) {
    int s = n, t = n + 1, N = n + 2, M = 2 * n;
    for (int i = 0; i < n; i++) if (side[i] == 1) M += 2 * (loff[i + 1] - loff[i]);
    wflow_room(F, N, M);
    uint64_t trav = 0;
    int *deg = F->lev, *fill = F->it;
    for (int x = 0; x < N; x++) deg[x] = 0;
    for (int i = 0; i < n; i++) {
        if (side[i] == 1) { deg[s]++; deg[i]++; for (int j = loff[i]; j < loff[i + 1]; j++) { deg[i]++; deg[ladj[j]]++; } }
        else { deg[i]++; deg[t]++; }
    }
    F->aoff[0] = 0;
    for (int x = 0; x < N; x++) F->aoff[x + 1] = F->aoff[x] + deg[x];
    for (int x = 0; x < N; x++) fill[x] = F->aoff[x];
    #define WF_ARC(x, y, c) do { int p = fill[x]++, r = fill[y]++; F->ato[p] = y; F->cap[p] = c; F->ato[r] = x; F->cap[r] = 0; F->rev[p] = r; F->rev[r] = p; } while (0)
    const int64_t INF = INT64_MAX / 4;
    for (int i = 0; i < n; i++) {
        if (side[i] == 1) { WF_ARC(s, i, w[i]); for (int j = loff[i]; j < loff[i + 1]; j++) WF_ARC(i, ladj[j], INF); }
        else WF_ARC(i, t, w[i]);
    }
    #undef WF_ARC
    trav += wflow_cut(F, N, s, t);
    if (F->tstop) return trav + (uint64_t)M;   // stopped at F->tend: in[] left as it was
    for (int i = 0; i < n; i++) in[i] = (side[i] == 1) == (F->lev[i] == 1);
    return trav + (uint64_t)M;
}

static void wmis_bipartite(Mis *M, int n, const int *ids, int *col) {
    int64_t edges = 0;
    for (int i = 0; i < n; i++) {
        int v = ids[i];
        if (M->w[v] >= INT64_MAX / 4) return;   // leave scaling to the kernel
        if (col[v] == 1) edges += M->deg[v];
    }
    if (edges + n > INT_MAX / 4) return;   // doubled arc storage uses int offsets
    char *side = malloc(n), *in = malloc(n);
    int64_t *w = malloc(n * sizeof(int64_t));
    int *off = malloc((n + 1) * sizeof(int)), *adj = malloc(edges * sizeof(int));
    for (int i = 0; i < n; i++) {
        int v = ids[i];
        w[i] = M->w[v]; side[i] = col[v]; col[v] = i;
    }
    off[0] = 0;
    for (int i = 0; i < n; i++) {
        int v = ids[i];
        off[i + 1] = off[i];
        if (side[i] == 1) for (int64_t j = M->st[v], e = j + M->ln[v]; j < e; j++) {
            int y = M->pool[j];
            if (M->alive[y]) adj[off[i + 1]++] = col[y];
        }
    }
    WFlow F = {0};
    wflow_mwis(&F, n, side, w, off, adj, in);
    wflow_free(&F);
    for (int i = 0; i < n; i++) {
        M->alive[ids[i]] = 0;
        if (in[i]) { mis_record(M, ids[i], NULL, 0); M->nt++; }
    }
    free(side); free(in); free(w); free(off); free(adj);
}

// The weighted region move (cover_region.c's Konig region on weights): on an independent set I, a region R of about
// 2^k vertices (k uniform in [kmin, kmax]) grown by breadth-first search from a root outside I, kept bipartite, its
// sides I and the rest (a vertex outside I enters with all its neighbours in I, when none of its neighbours outside I
// is in R). R is re-solved exactly (a maximum weight independent set of the bipartite rest, by a minimum cut; with at
// most WREG_ENUM vertices outside I, by enumeration) with the rest fixed, never to a lighter set. The roots come from a
// queue, the neighbours of vertices a gain changed; an empty queue undoes the last kick if the set lost weight since
// it, then forces a random vertex outside I in (wregion_step), and a queued vertex is a root only when at most one of
// its neighbours is in I or it outweighs them (the free, one-tight and star roots of HILS's swaps; the others are
// dropped, their counts kept as I changes). queue 2: the queue opens with every vertex in random order (a first descent
// before the first kick).
// Resumable as the exchange; its state is a cover (the complement of I). A slice or hand-over makes no step whose work
// would pass the run's end (common.c's cap). A region's solve is charged trav traversals at WREG_TC and n vertices of R
// at WREG_VC (and, by enumeration, its subsets); it compares that cost with the room left before each traversal (the
// grow, R's ladj, the flow's arcs and cut), each vertex added and the enumeration, and stops before the
// one that would pass the end: refused, charged what it did (which fits), nothing applied. A solve that runs to its end
// is priced with its apply; refused there, it is charged all it did (which fits) and nothing applied. A kick's undo
// and force are priced at their most, each root popped. A refused step leaves I as it was and the slice returns.
typedef struct {
    int V, *off, *nbr, kmin, kmax;
    const int64_t *vw;
    char *in, *col, *lside, *lin; int *loc, *mark, stamp, *R, *q, *loff, *ladj; int64_t *lw;
    int64_t cur, best, tot; int *best_out, stale;   // stale: I is the best and best_out not yet written
    uint64_t rng, work, steps, gains;
    RedQueue roots;
    RedUndo journal; uint64_t undo; int kicked; int64_t before;
    int *nin; int64_t *win;          // each vertex's neighbours in I, their count and weight
    WFlow F;
    long end; int capped;            // the call's end (cap_open; LONG_MAX outside a slice); refused
} WReg;

// Whether `cost` more work fits under the call's end; once it does not, nothing more does in this call.
static inline int wreg_fits(WReg *G, uint64_t cost) {
    if (!G->capped && !cap_fits((long)G->work, (long)cost, G->end)) G->capped = 1;
    return !G->capped;
}
// The room left under the call's end (cap_fits' end - work; 0 when none is).
static inline uint64_t wreg_room(const WReg *G) { return (long)G->work < G->end ? (uint64_t)(G->end - (long)G->work) : 0; }
#define WREG_TC (MEM_SEQ + 2 * MEM_LINE)   // a region solve's charge per traversal
#define WREG_VC (8 * MEM_LINE)             // and per vertex of R
// A region solve stopped before the traversal or vertex that would pass the end: the refusal counted once (as cap_fits
// counts it), and charged its trav traversals and n vertices, which fit (each was compared with the room first).
static void wreg_stop(WReg *G, uint64_t trav, int n) {
    G->capped = 1; cap_refused++;
    G->work += trav * WREG_TC + (uint64_t)n * WREG_VC;
}
static inline uint64_t wreg_deg(const WReg *G, int v) { return (uint64_t)(G->off[v + 1] - G->off[v]); }

static void wreg_note(WReg *G, int v) {
    int *r = red_record(&G->journal, 2);
    r[0] = v; r[1] = G->in[v];
    G->undo += (2 + wreg_deg(G, v)) * MEM_LINE;
}

static void wreg_write(WReg *G) {   // best_out from I, when stale
    if (!G->stale) return;
    for (int v = 0; v < G->V; v++) G->best_out[v] = !G->in[v];
    G->stale = 0; G->work += (uint64_t)G->V * MEM_SEQ;
}

static void wreg_in(WReg *G, int y, char v) {   // I's membership of y; its neighbours' counts
    if (G->in[y] == v) return;
    G->in[y] = v;
    int d = v ? 1 : -1; int64_t w = v ? G->vw[y] : -G->vw[y];
    for (int j = G->off[y]; j < G->off[y + 1]; j++) { int z = G->nbr[j]; G->nin[z] += d; G->win[z] += w; }
    G->work += (uint64_t)(G->off[y + 1] - G->off[y]) * MEM_LINE;
}

static void wreg_count(WReg *G) {   // the counts from I
    memset(G->nin, 0, G->V * sizeof(int)); memset(G->win, 0, G->V * sizeof(int64_t));
    for (int v = 0; v < G->V; v++)
        if (G->in[v]) for (int j = G->off[v]; j < G->off[v + 1]; j++) { G->nin[G->nbr[j]]++; G->win[G->nbr[j]] += G->vw[v]; }
    G->work += (uint64_t)G->V * MEM_SEQ + (uint64_t)G->off[G->V] * MEM_LINE;
}

void *pfa_wregion_open(int V, int E, const int *eu, const int *ev, const int64_t *vw, const int *cover, uint64_t seed, int kmin, int kmax,
                       int queue) {
    WReg *G = calloc(1, sizeof *G);
    G->end = LONG_MAX;
    G->roots = red_queue(V, RED_LIFO);
    G->nin = malloc((V + 1) * sizeof(int)); G->win = malloc((V + 1) * sizeof(int64_t));
    G->V = V; G->vw = vw; G->kmin = kmin; G->kmax = kmax; G->rng = (seed << 1) | 1;
    wcov_rows(V, E, eu, ev, &G->off, &G->nbr, 0);
    G->in = malloc(V + 1); G->col = malloc(V + 1); G->loc = malloc((V + 1) * sizeof(int)); G->mark = calloc(V + 1, sizeof(int));
    G->best_out = malloc((V + 1) * sizeof(int));
    int cap = V + 1;   // a region may pass 2^kmax by one vertex's neighbours
    G->R = malloc(cap * sizeof(int)); G->q = malloc(cap * sizeof(int)); G->lside = malloc(cap); G->lin = malloc(cap);
    G->loff = malloc((cap + 1) * sizeof(int)); G->lw = malloc(cap * sizeof(int64_t)); G->ladj = NULL;
    for (int v = 0; v < V; v++) { G->in[v] = !cover[v]; G->cur += G->in[v] ? vw[v] : 0; G->best_out[v] = cover[v] != 0; }
    G->best = G->cur;
    for (int v = 0; v < V; v++) G->tot += vw[v];
    wreg_count(G);
    G->work = (uint64_t)V * 4 * MEM_LINE + (uint64_t)E * 6 * (MEM_SEQ + MEM_LINE);
    if (queue == 2) {
        for (int v = 0; v < V; v++) red_push(&G->roots, v);
        rng_shuffle(&G->rng, G->roots.items.a, V);
        G->work += (uint64_t)V * (MEM_SEQ + 2 * MEM_LINE);
    }
    return G;
}

#define WREG_DRAWS 8
#define WREG_ENUM 6
static void wregion_solve(WReg *G);
// In a region solve, with lim its room at the start (wreg_room) and tmax = (lim - n * WREG_VC) / WREG_TC, so that its
// cost so far, trav * WREG_TC + n * WREG_VC, stays within lim: a traversal is made only while trav < tmax, a vertex
// added only while WREG_VC more fits (tmax then lowered to the new n); else the solve stops there (wreg_stop).
#define WREG_TRAV() do { if (trav == tmax) { wreg_stop(G, trav, n); return; } trav++; } while (0)
#define WREG_VERT() do { if (lim - (uint64_t)n * WREG_VC - trav * WREG_TC < WREG_VC) { wreg_stop(G, trav, n); return; } \
                         tmax = (lim - (uint64_t)(n + 1) * WREG_VC) / WREG_TC; } while (0)

// The apply of a region's new set: each changed vertex journalled under a kick; on a gain its neighbours queued.
static void wreg_set(WReg *G, int y, char v, int gain) {
    if (G->kicked) wreg_note(G, y);
    wreg_in(G, y, v);
    if (gain) for (int j = G->off[y]; j < G->off[y + 1]; j++) red_push(&G->roots, G->nbr[j]);
}

// A region with o <= WREG_ENUM vertices outside I (R's first n vertices; each entered with all its
// neighbours in I, and none is adjacent to another): its heaviest set by enumeration. A subset S of them takes the place
// of its neighbours in I; each vertex of I in R gets the mask of its neighbours among them, cw[mask] its weight summed,
// and the subset sums of cw give, for each S, the weight of I in R that no vertex of S touches. Kept on a gain only.
// trav: the solve's traversals so far, lim its room (the solve's); the enumeration is priced before it is made.
static void wregion_enum(WReg *G, int n, uint64_t trav, uint64_t lim) {
    int o = 0;
    uint64_t tmax = (lim - (uint64_t)n * WREG_VC) / WREG_TC;
    int64_t cw[1 << WREG_ENUM] = {0}, sw[1 << WREG_ENUM], old = 0;
    for (int t = 0; t < n; t++) { int y = G->R[t]; if (G->in[y]) { G->loc[y] = 0; old += G->vw[y]; } else G->q[o++] = y; }
    for (int i = 0; i < o; i++) {
        int y = G->q[i];
        for (int j = G->off[y]; j < G->off[y + 1]; j++) { WREG_TRAV(); int z = G->nbr[j]; if (G->in[z]) G->loc[z] |= 1 << i; }
    }
    const uint64_t cost = trav * WREG_TC + (uint64_t)n * WREG_VC + ((uint64_t)o << o) * MEM_SEQ;   // with the enumeration
    if (cost > lim) { wreg_stop(G, trav, n); return; }   // the enumeration would pass the end
    for (int t = 0; t < n; t++) { int x = G->R[t]; if (G->in[x]) cw[G->loc[x]] += G->vw[x]; }
    int full = (1 << o) - 1, bs = 0; int64_t bg = 0;
    for (int i = 0; i < o; i++) for (int m = 0; m <= full; m++) if (m >> i & 1) cw[m] += cw[m ^ (1 << i)];
    sw[0] = 0;
    for (int m = 1; m <= full; m++) {
        sw[m] = sw[m & (m - 1)] + G->vw[G->q[__builtin_ctz(m)]];
        int64_t g = sw[m] + cw[full ^ m] - old;
        if (g > bg) { bg = g; bs = m; }
    }
    uint64_t flip = 0;   // the apply's recounts (wreg_in)
    if (bs) {
        for (int t = 0; t < n; t++) { int x = G->R[t]; if (G->in[x] && (G->loc[x] & bs)) flip += wreg_deg(G, x) * MEM_LINE; }
        for (int i = 0; i < o; i++) if (bs >> i & 1) flip += wreg_deg(G, G->q[i]) * MEM_LINE;
    }
    if (!wreg_fits(G, cost + flip)) { G->work += cost; return; }   // the apply refused: charged all it did (within lim)
    if (bs) {
        for (int t = 0; t < n; t++) { int x = G->R[t]; if (G->in[x] && (G->loc[x] & bs)) wreg_set(G, x, 0, 1); }
        for (int i = 0; i < o; i++) if (bs >> i & 1) wreg_set(G, G->q[i], 1, 1);
        G->cur += bg; G->gains++;
    }
    G->steps++;
    G->work += cost;
}

static void wreg_restore(void *p, const int *r) {
    WReg *G = p;
    wreg_in(G, r[0], r[1]);
    G->work += 2 * MEM_LINE;
}

static void wreg_draw(void *p, int n, int pass, Choice *c) {
    WReg *G = p;
    int v = rng_below(&G->rng, n);
    if (!G->in[v]) c->value = v;
}

// One step: a region solve; when the queue is empty, instead: the last kick undone (from the journal) if the set is
// lighter than before it, then a random vertex outside I forced in, its neighbours in I out, and their neighbours and
// its own queued.
static void wregion_step(WReg *G) {
    if (G->roots.items.len) { wregion_solve(G); return; }
    if (!wreg_fits(G, G->stale ? (uint64_t)G->V * MEM_SEQ : 0)) return;
    wreg_write(G);
    if (G->kicked && G->cur < G->before) {
        if (!wreg_fits(G, G->undo)) return;
        red_unwind(&G->journal, G, wreg_restore, NULL);
        G->cur = G->before;
    }
    G->journal.len = G->undo = 0; G->kicked = 1; G->before = G->cur;
    int r = choice_complete(G, G->V, 0, WREG_DRAWS, wreg_draw, NULL).value;
    if (r < 0) return;
    uint64_t force = wreg_deg(G, r) * (MEM_SEQ + 3 * MEM_LINE);   // r's recount and pushes; each neighbour in I out
    for (int i = G->off[r]; i < G->off[r + 1]; i++) if (G->in[G->nbr[i]]) force += wreg_deg(G, G->nbr[i]) * (MEM_SEQ + 2 * MEM_LINE);
    if (!wreg_fits(G, force)) return;
    wreg_note(G, r); wreg_in(G, r, 1); G->cur += G->vw[r];
    for (int i = G->off[r]; i < G->off[r + 1]; i++) {
        int y = G->nbr[i];
        red_push(&G->roots, y);
        if (!G->in[y]) continue;
        wreg_note(G, y); wreg_in(G, y, 0); G->cur -= G->vw[y];
        for (int j = G->off[y]; j < G->off[y + 1]; j++) red_push(&G->roots, G->nbr[j]);
        G->work += (uint64_t)(G->off[y + 1] - G->off[y]) * (MEM_SEQ + MEM_LINE);
    }
    G->work += (uint64_t)(G->off[r + 1] - G->off[r]) * (MEM_SEQ + 2 * MEM_LINE);
}

// One region solve: the root the queue's next vertex outside I among the roots above; none ends the step.
static void wregion_solve(WReg *G) {
    int k = G->kmin + rng_below(&G->rng, G->kmax - G->kmin + 1), cap = 1 << k, r = -1;
    while (G->roots.items.len && r < 0) {
        if (!wreg_fits(G, MEM_LINE)) return;
        int v = red_pop(&G->roots); G->work += MEM_LINE;
        if (!G->in[v] && (G->nin[v] <= 1 || G->win[v] < G->vw[v])) r = v;
    }
    if (r < 0) return;
    int s = ++G->stamp, n = 0, qh = 0;
    uint64_t trav = 0;
    const uint64_t lim = wreg_room(G);   // the solve's room; its cost stays within it (WREG_TRAV, WREG_VERT)
    uint64_t tmax = lim / WREG_TC;
    #define WREG_ADD(y, c) do { WREG_VERT(); G->mark[y] = s; G->col[y] = (char)(c); G->R[n++] = (y); } while (0)
    // the sides are I and the rest: a vertex outside I enters with all its neighbours in I, if none of its neighbours
    // outside I is in R
    WREG_ADD(r, G->in[r]);
    if (!G->in[r]) for (int j = G->off[r]; j < G->off[r + 1]; j++) { int z = G->nbr[j]; if (G->in[z] && G->mark[z] != s) WREG_ADD(z, 1); }
    while (qh < n && n < cap) {
        int x = G->R[qh++];
        for (int i = G->off[x]; i < G->off[x + 1] && n < cap; i++) {
            WREG_TRAV();
            int y = G->nbr[i], ok = 1;
            if (G->mark[y] == s) continue;
            if (G->in[y]) { WREG_ADD(y, 1); continue; }
            for (int j = G->off[y]; j < G->off[y + 1] && ok; j++) { WREG_TRAV(); int z = G->nbr[j]; ok = G->mark[z] != s || G->in[z]; }
            if (!ok) continue;
            WREG_ADD(y, 0);
            for (int j = G->off[y]; j < G->off[y + 1]; j++) { int z = G->nbr[j]; if (G->in[z] && G->mark[z] != s) WREG_ADD(z, 1); }
        }
    }
    #undef WREG_ADD
    int o = 0;
    for (int t = 0; t < n; t++) o += !G->in[G->R[t]];
    if (o <= WREG_ENUM) { wregion_enum(G, n, trav, lim); return; }
    // local numbering, left = colour 0 (outside I)
    int m = 0; int64_t old = 0, ne = 0;
    for (int t = 0; t < n; t++) {
        int y = G->R[t];
        if (G->in[y]) old += G->vw[y];
        G->loc[y] = m;
        G->q[m] = y; G->lside[m] = G->col[y] ? 2 : 1; G->lw[m] = G->vw[y]; m++; ne += G->off[y + 1] - G->off[y];
    }
    G->ladj = realloc(G->ladj, (ne + 1) * sizeof(int));
    int p = 0;
    for (int i = 0; i < m; i++) {
        int y = G->q[i]; G->loff[i] = p;
        if (G->lside[i] == 1) for (int j = G->off[y]; j < G->off[y + 1]; j++) { WREG_TRAV(); int z = G->nbr[j]; if (G->mark[z] == s) G->ladj[p++] = G->loc[z]; }
    }
    G->loff[m] = p;
    // the flow: wflow_mwis's arc count M (2 m and twice the left vertices' ladj entries, p: a right vertex has none),
    // checked before its arcs are built, then the cut, which may make the traversals left (F.tend one past them)
    const uint64_t M = 2 * (uint64_t)m + 2 * (uint64_t)p;
    if (tmax - trav < M) { wreg_stop(G, trav, n); return; }
    G->F.tend = tmax - trav - M + 1;
    trav += wflow_mwis(&G->F, m, G->lside, G->lw, G->loff, G->ladj, G->lin);
    if (G->F.tstop) { wreg_stop(G, trav, n); return; }   // the cut stopped at the room left; G->lin not written
    // The solve ran to its end: cost (all of trav and n) is within lim. The apply (flip) is priced with it; refused
    // there, the solve is charged cost and nothing applied; else charged cost, and the apply counts its own recounts.
    const uint64_t cost = trav * WREG_TC + (uint64_t)n * WREG_VC;
    int64_t nw = 0;
    for (int i = 0; i < m; i++) nw += G->lin[i] ? G->vw[G->q[i]] : 0;
    uint64_t flip = 0;   // the apply's recounts (wreg_in)
    if (nw >= old) for (int i = 0; i < m; i++) if (G->in[G->q[i]] != G->lin[i]) flip += wreg_deg(G, G->q[i]) * MEM_LINE;
    if (!wreg_fits(G, cost + flip)) { G->work += cost; return; }
    if (nw >= old) {   // never lighter: R's set replaced by the cut's
        for (int i = 0; i < m; i++)
            if (G->in[G->q[i]] != G->lin[i]) wreg_set(G, G->q[i], G->lin[i], nw > old);
        G->cur += nw - old;
        if (nw > old) G->gains++;
    }
    G->steps++;
    G->work += cost;
}
#undef WREG_TRAV
#undef WREG_VERT

// Steps until `work` more units are counted (one at least, unless it does not fit under the run's end, common.c's cap);
// returns the best cover's weight (total - best set's).
int64_t pfa_wregion_slice(void *h, uint64_t work) {
    WReg *G = h;
    uint64_t w0 = G->work;
    G->end = cap_open((long)w0); G->capped = 0;
    do {
        wregion_step(G);
        if (G->cur > G->best) { G->best = G->cur; G->stale = 1; }   // written when a kick leaves it or when read
    } while (G->work - w0 < work && !G->capped);
    cap_close((long)(G->work - w0)); G->end = LONG_MAX; G->capped = 0;
    return G->tot - G->best;
}

void pfa_wregion_best(void *h, int *cover) {
    WReg *G = h;
    wreg_write(G);
    memcpy(cover, G->best_out, G->V * sizeof(int));
}

// The hand-over: a lighter cover replaces the state. Declined (0) when not lighter than the best, or when its count or
// its recount would pass the run's end (common.c's cap).
int pfa_wregion_take(void *h, const int *cover) {
    WReg *G = h; int64_t s = 0;
    const uint64_t w0 = G->work;
    const long end = cap_open((long)w0);
    if (!cap_fits((long)w0, (long)((uint64_t)G->V * MEM_SEQ), end)) return 0;
    for (int v = 0; v < G->V; v++) s += cover[v] ? 0 : G->vw[v];
    G->work += (uint64_t)G->V * MEM_SEQ;
    const uint64_t recount = (uint64_t)G->V * MEM_SEQ + (uint64_t)G->off[G->V] * MEM_LINE;
    if (s <= G->best || !cap_fits((long)G->work, (long)recount, end)) { cap_close((long)(G->work - w0)); return 0; }
    for (int v = 0; v < G->V; v++) { G->in[v] = !cover[v]; G->best_out[v] = cover[v] != 0; }
    wreg_count(G);
    G->cur = G->best = s; G->kicked = 0; G->journal.len = G->undo = 0; G->stale = 0;
    cap_close((long)(G->work - w0));
    return 1;
}

uint64_t pfa_wregion_counted(const void *h) { return ((const WReg *)h)->work; }

void pfa_wregion_close(void *h) {
    WReg *G = h;
    free(G->off); free(G->nbr); free(G->in); free(G->col); free(G->loc); free(G->mark); free(G->best_out); free(G->R); free(G->q);
    free(G->lside); free(G->lin); free(G->loff); free(G->lw); free(G->ladj); free(G->nin); free(G->win);
    red_free(&G->roots); free(G->journal.a); wflow_free(&G->F); free(G);
}
