// Minimum vertex cover: a set C of vertices, the energy the number of edges with neither end in C, zero a cover; the
// smallest C with energy zero is sought, so the search runs at a fixed |C|, drops one vertex when every edge is
// covered, and continues. The state keeps per vertex its score, the weighted count of edges whose coverage flipping the
// vertex would change (positive outside C: the uncovered edges it would cover; non-positive inside: minus the edges
// only it covers), the uncovered edges as a list with positions, and C as a list with positions, so a move's update is
// one pass over the moved vertex's neighbours, reading the edges' weights from a copy in the adjacency's order. The
// kernel is NuMVC's two-stage exchange (Cai, Su, Luo and Sattar 2013) as its code runs it: remove the vertex of C with
// the greatest score (the least weighted loss), the vertex just added excepted, ties to the oldest; pick an uncovered
// edge at random and add the endpoint of greater score, an endpoint whose configuration has not changed since it left C
// never (configuration checking), ties to the oldest; then every uncovered edge's weight rises by one, and when the
// mean weight reaches half the vertex count every weight is scaled by 0.3 (forgetting): the failure weights of fw.c,
// the cover's edges their items. Zero temperature; the weights are the search's memory in place of a tabu.
// On a large sparse graph C is a heap (cov_heap_on): the same pick in O(degree log V) a step, ties past the oldest to
// the lowest index.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"
#include "fw.c"

typedef struct {
    int V, E;
    const int *eu, *ev;          // the edges' ends
    int *off, *nbr, *ned;        // CSR adjacency: neighbours and the index of the edge to each
    int *wa, *slot;              // the weight of the edge to each neighbour, in the adjacency's order (a copy of w read
                                 // in sequence); each edge's two places in it
    int *inc;                    // 1 if in C
    uint64_t *w;                 // edge weights (bounded: the mean is kept under V/2 by the forgetting, so a score is an int)
    int *ds;                     // scores (bounded by a vertex's weighted degree)
    int *conf;                   // configuration changed since the vertex left C
    int64_t *ts;                 // step of the vertex's last move
    int *ulist, *upos, nu;       // uncovered edges, a list with positions
    int *clist, *cpos, nc;       // C, a list with positions
    int *dsc; long *tsc;         // scores and time stamps of C by position: all the removal scan reads
    int *bmax;                   // the scan's greatest score in each block of 32 positions of C
    int lean;                    // 1 (runs that scan C): a score of C kept only in dsc, ds holding the scores outside C
    int tabu;                    // the vertex just added, or -1
    int *hp, *hpos, nh;          // with a heap (cov_heap_on): C as a binary heap, greatest score first, then oldest, then lowest index
    FW fw;                       // the weights' rule (fw.c): +1 on every uncovered edge after a step, all scaled by 0.3 at a mean of V/2
    long step;
    uint64_t rng;
    uint64_t touch;              // the memory traffic of the last cov_add or cov_remove (the clock's units, common.c)
} Cov;


static inline void cov_uncover(Cov *S, int e) { S->upos[e] = S->nu; S->ulist[S->nu++] = e; }
static inline void cov_cover(Cov *S, int e) { int p = S->upos[e], f = S->ulist[--S->nu]; S->ulist[p] = f; S->upos[f] = p; S->upos[e] = -1; }

// Indexed removal heap. With a work limit each comparison is charged before the sift
// can proceed. A walk counting only traffic charges upward moves and all child probes.
typedef struct {
    int *heap, *pos, *size;
    const int *score;
    const int64_t *wide, *stamp;
    uint64_t *work;
    WorkLimit *limit;
} CoverHeap;

static inline CoverHeap cov_heap(Cov *S) {
    return (CoverHeap){S->hp, S->hpos, &S->nh, S->ds, NULL, S->ts, &S->touch, NULL};
}
static inline void hp_charge(CoverHeap h, uint64_t cost) {
    if (h.limit) work_check(h.limit, *h.work, cost);
    *h.work += cost;
}
static inline int64_t hp_score(CoverHeap h, int v) { return h.wide ? h.wide[v] : h.score[v]; }
static inline int hp_above(CoverHeap h, int a, int b) {
    int64_t x = hp_score(h, a), y = hp_score(h, b);
    if (x != y) return x > y;
    return h.stamp[a] != h.stamp[b] ? h.stamp[a] < h.stamp[b] : a < b;
}
static inline void hp_put(CoverHeap h, int i, int v) { h.heap[i] = v; h.pos[v] = i; }
static inline void hp_up(CoverHeap h, int i) {
    int v = h.heap[i];
    while (i > 0) {
        int p = (i - 1) / 2, u = h.heap[p];
        int lift = hp_above(h, v, u);
        if (lift || h.limit) hp_charge(h, 3 * MEM_LINE);
        if (!lift) break;
        hp_put(h, i, u); i = p;
    }
    hp_put(h, i, v);
}
static inline void hp_down(CoverHeap h, int i) {
    int v = h.heap[i], n = *h.size;
    while (i < n / 2) {
        int c = 2 * i + 1;
        hp_charge(h, 4 * MEM_LINE);
        if (c + 1 < n && hp_above(h, h.heap[c + 1], h.heap[c])) c++;
        if (!hp_above(h, h.heap[c], v)) break;
        hp_put(h, i, h.heap[c]); i = c;
    }
    hp_put(h, i, v);
}
static inline void hp_insert(CoverHeap h, int v) {
    int i = (*h.size)++;
    hp_put(h, i, v);
    if (h.limit) hp_charge(h, 2 * MEM_LINE);
    hp_up(h, i);
}
static inline void hp_del(CoverHeap h, int v) {
    int i = h.pos[v], u = h.heap[--*h.size];
    h.pos[v] = -1;
    if (h.limit) hp_charge(h, 3 * MEM_LINE);
    if (u == v) return;
    hp_put(h, i, u); hp_up(h, i);
    if (h.limit || h.pos[u] == i) hp_down(h, h.pos[u]);
}
static inline void hp_build(CoverHeap h) {
    for (int i = *h.size / 2 - 1; i >= 0; i--) hp_down(h, i);
}
static inline int hp_best(CoverHeap h, int except) {
    if (h.heap[0] != except || *h.size == 1) return h.heap[0];
    return *h.size > 2 && hp_above(h, h.heap[2], h.heap[1]) ? h.heap[2] : h.heap[1];
}
static void cov_build(Cov *S) {
    S->nh = S->nc;
    CoverHeap h = cov_heap(S);
    for (int i = 0; i < S->nc; i++) hp_put(h, i, S->clist[i]);
    hp_build(h);
}

static inline void cov_cadd(Cov *S, int v) {
    S->cpos[v] = S->nc; S->dsc[S->nc] = S->ds[v]; S->tsc[S->nc] = S->ts[v]; S->clist[S->nc++] = v;
    if (S->hp) hp_insert(cov_heap(S), v);
}
static inline void cov_cdel(Cov *S, int v) {
    int p = S->cpos[v], u = S->clist[--S->nc];
    S->clist[p] = u; S->cpos[u] = p; S->dsc[p] = S->dsc[S->nc]; S->tsc[p] = S->tsc[S->nc]; S->cpos[v] = -1;
}

// A neighbour pass is counted per neighbour as nbr, wa, cpos and ds; outside C ds, conf and the uncovered list's
// entries (cover: upos, ulist twice, upos twice; uncover: upos, ulist), in C ds and dsc.
static void cov_add(Cov *S, int v) {
    S->inc[v] = 1; S->ds[v] = -S->ds[v];
    int *ds = S->ds, *dsc = S->dsc, *conf = S->conf, lean = S->lean;
    const int *nbr = S->nbr, *wa = S->wa, *cpos = S->cpos;
    int i0 = S->off[v], i1 = S->off[v + 1];
    uint64_t out = 0;
    for (int i = i0; i < i1; i++) {
        int n = nbr[i], p = cpos[n], w = wa[i];
        if (p < 0) { ds[n] -= w; conf[n] = 1; cov_cover(S, S->ned[i]); out++; }
        else { dsc[p] += w; if (!lean) { ds[n] += w; if (S->hp) hp_up(cov_heap(S), S->hpos[n]); } }
    }
    S->touch += 8 * MEM_LINE + (uint64_t)(i1 - i0) * (2 * MEM_SEQ + 5 * MEM_LINE) + out * 4 * MEM_LINE;   // inc, ds, off twice; cpos, dsc, tsc, clist
    cov_cadd(S, v);
}

static void cov_remove(Cov *S, int v) {
    if (S->hp) hp_del(cov_heap(S), v);
    S->inc[v] = 0; S->ds[v] = -(S->lean ? S->dsc[S->cpos[v]] : S->ds[v]); S->conf[v] = 0;
    int *ds = S->ds, *dsc = S->dsc, *conf = S->conf, lean = S->lean;
    const int *nbr = S->nbr, *wa = S->wa, *cpos = S->cpos;
    int i0 = S->off[v], i1 = S->off[v + 1];
    uint64_t out = 0;
    for (int i = i0; i < i1; i++) {
        int n = nbr[i], p = cpos[n], w = wa[i];
        if (p < 0) { ds[n] += w; conf[n] = 1; cov_uncover(S, S->ned[i]); out++; }
        else { dsc[p] -= w; if (!lean) { ds[n] -= w; if (S->hp) hp_down(cov_heap(S), S->hpos[n]); } }
    }
    S->touch += 13 * MEM_LINE + (uint64_t)(i1 - i0) * (2 * MEM_SEQ + 5 * MEM_LINE) + out * MEM_LINE;   // inc, ds, conf, off twice; cpos twice, clist twice, dsc twice, tsc twice
    cov_cdel(S, v);
}

// Scores, the uncovered list and the C list from inc and w.
static void cov_rescore(Cov *S) {
    for (int v = 0; v < S->V; v++) S->ds[v] = 0;
    S->nu = 0; S->nc = 0; S->nh = 0;
    for (int e = 0; e < S->E; e++) {
        int a = S->eu[e], b = S->ev[e], c = S->inc[a] + S->inc[b];
        S->upos[e] = -1;
        if (c == 0) { S->ds[a] += (int)S->w[e]; S->ds[b] += (int)S->w[e]; cov_uncover(S, e); }
        else if (c == 1) S->ds[S->inc[a] ? a : b] -= (int)S->w[e];
    }
    for (int v = 0; v < S->V; v++) { S->cpos[v] = -1; if (S->inc[v]) cov_cadd(S, v); }
}

// The adjacency's copy of the weights from w.
static void cov_mirror(Cov *S) {
    for (int i = 0; i < 2 * S->E; i++) S->wa[i] = (int)S->w[S->ned[i]];
}

// After a scaling of the weights: the copy and the scores again (the uncovered list is unchanged by it).
static void cov_resum(Cov *S) {
    cov_mirror(S);
    for (int v = 0; v < S->V; v++) S->ds[v] = 0;
    for (int e = 0; e < S->E; e++) {
        int a = S->eu[e], b = S->ev[e], c = S->inc[a] + S->inc[b];
        if (c == 0) { S->ds[a] += (int)S->w[e]; S->ds[b] += (int)S->w[e]; }
        else if (c == 1) S->ds[S->inc[a] ? a : b] -= (int)S->w[e];
    }
    for (int i = 0; i < S->nc; i++) S->dsc[i] = S->ds[S->clist[i]];
    if (S->hp) cov_build(S);
}

static void cov_risen(void *ctx, uint32_t e, uint64_t d) {   // both ends outside C: no score of C to mirror
    Cov *S = ctx;
    S->ds[S->eu[e]] += (int)d; S->ds[S->ev[e]] += (int)d;
    S->wa[S->slot[2 * e]] += (int)d; S->wa[S->slot[2 * e + 1]] += (int)d;
}

static void cov_weights(Cov *S) {
    if (fw_rise(&S->fw, (const uint32_t *)S->ulist, (uint32_t)S->nu, 1, NULL, cov_risen, S)) cov_resum(S);
}

static void cov_init(Cov *S, int V, int E, const int *eu, const int *ev, int *inc, uint64_t *w, uint64_t seed) {
    S->V = V; S->E = E; S->eu = eu; S->ev = ev; S->inc = inc; S->w = w;
    S->ned = malloc(2L * E * sizeof(int));
    S->wa = malloc(2L * E * sizeof(int)); S->slot = malloc(2L * E * sizeof(int));
    csr_new(V, E, eu, ev, &S->off, &S->nbr, (CsrData){.id = S->ned, .slot = S->slot});
    cov_mirror(S);
    S->ds = malloc(V * sizeof(int)); S->conf = malloc(V * sizeof(int)); S->ts = calloc(V, sizeof(*S->ts));
    S->ulist = malloc(E * sizeof(int)); S->upos = malloc(E * sizeof(int));
    S->clist = malloc(V * sizeof(int)); S->cpos = malloc(V * sizeof(int));
    S->dsc = malloc(V * sizeof(int)); S->tsc = malloc(V * sizeof(long)); S->bmax = malloc((V / 32 + 1) * sizeof(int));
    for (int v = 0; v < V; v++) S->conf[v] = 1;
    S->tabu = -1; S->step = 0; S->hp = S->hpos = NULL; S->nh = 0; S->lean = 0;
    fw_open(&S->fw, E, w, V / 2, 0.3f, 0);   // the mean weight carried with the weights
    S->rng = (seed << 1) | 1;
    cov_rescore(S);
}

static void cov_free(Cov *S) {
    free(S->off); free(S->nbr); free(S->ned); free(S->wa); free(S->slot); free(S->ds); free(S->conf); free(S->ts);
    free(S->ulist); free(S->upos); free(S->clist); free(S->cpos); free(S->dsc); free(S->tsc); free(S->bmax); free(S->hp); free(S->hpos);
}

// The heap on C when a step's sifts (the moved vertices' neighbours at the mean degree, two lines a level) cost less
// than the scan of C at half the vertices: on large sparse graphs the removal is then O(degree log V), not O(V).
static void cov_heap_on(Cov *S) {
    uint64_t deg = S->V ? (2 * (uint64_t)S->E + S->V - 1) / S->V : 0, lg = 1;
    while ((1ULL << lg) <= (uint64_t)S->V) lg++;
    if (64 * (deg + 1) * lg >= 2 * (uint64_t)S->V) return;
    S->hp = malloc(S->V * sizeof(int)); S->hpos = malloc(S->V * sizeof(int));
    for (int v = 0; v < S->V; v++) S->hpos[v] = -1;
    cov_build(S);
}

// The vertex of C with the greatest score, the one just added excepted, ties to the oldest (the first in C's order
// among equals). One pass over C's contiguous scores keeps each block of 32's maximum; the stamps are read only in the
// blocks at the greatest. With the heap, its top, or with the tabu on top the better of its children.
static int cov_best_remove(Cov *S) {
    if (S->hp) return hp_best(cov_heap(S), S->tabu);
    int nc = S->nc, tp = S->tabu >= 0 ? S->cpos[S->tabu] : -1;
    int saved = 0, m = -(1 << 30);
    const int *d = S->dsc;
    if (tp >= 0) { saved = S->dsc[tp]; S->dsc[tp] = -(1 << 30); }
    for (int i0 = 0, k = 0; i0 < nc; i0 += 32, k++) {
        int i1 = i0 + 32 < nc ? i0 + 32 : nc, bm = -(1 << 30);
        for (int i = i0; i < i1; i++) bm = d[i] > bm ? d[i] : bm;
        S->bmax[k] = bm; m = bm > m ? bm : m;
    }
    int b = -1; long bt = 0;
    for (int i0 = 0, k = 0; i0 < nc; i0 += 32, k++)
        if (S->bmax[k] == m) {
            int i1 = i0 + 32 < nc ? i0 + 32 : nc;
            for (int i = i0; i < i1; i++) if (d[i] == m && (b < 0 || S->tsc[i] < bt)) { b = i; bt = S->tsc[i]; }
        }
    if (tp >= 0) S->dsc[tp] = saved;
    return S->clist[b < 0 ? 0 : b];
}

// The position in C of the greatest score (the first among equals), for the drop to the next level.
static int cov_argmax_c(Cov *S) {
    if (S->hp) return S->hp[0];
    int m = -(1 << 30), b = 0;
    for (int i = 0; i < S->nc; i++) if (S->dsc[i] > m) { m = S->dsc[i]; b = i; }
    return S->clist[b];
}

// During greedy completion scores only fall. Reinsert stale maxima until a current
// key wins. The low word breaks ties by smallest index. Initial sifts are prepaid.
static inline void greedy_push(CoverHeap h, uint64_t *keys, long i, int v, int initial) {
    uint64_t k = (uint64_t)hp_score(h, v) << 32 | ~(uint32_t)v;
    while (i > 0 && keys[(i - 1) / 2] < k) {
        keys[i] = keys[(i - 1) / 2]; i = (i - 1) / 2;
        if (!initial && h.limit) hp_charge(h, MEM_LINE);
    }
    keys[i] = k;
}
static inline void greedy_build(CoverHeap h, uint64_t *keys, int n) {
    if (h.limit) hp_charge(h, (uint64_t)n * (MEM_SEQ8 + MEM_LINE));
    for (int v = 0; v < n; v++) greedy_push(h, keys, v, v, 1);
}
// One pop per call so the caller can poll its clock even on stale keys.
static inline int greedy_pop(CoverHeap h, uint64_t *keys, long *size, const int *inc) {
    uint64_t top = keys[0], k = keys[--*size];
    long i = 0, n = *size;
    while (i < n / 2) {
        long c = 2 * i + 1;
        if (c + 1 < n && keys[c + 1] > keys[c]) c++;
        if (keys[c] <= k) break;
        keys[i] = keys[c]; i = c;
        if (h.limit) hp_charge(h, MEM_LINE);
    }
    if (n) keys[i] = k;
    if (h.limit) hp_charge(h, 3 * MEM_LINE);
    int v = (int)~(uint32_t)top;
    if (inc[v]) return -1;
    int64_t score = h.wide ? (int64_t)(top >> 32) : (int)(top >> 32);
    if (score == hp_score(h, v)) return v;
    greedy_push(h, keys, (*size)++, v, 0);
    return -1;
}

static long cov_heap_greedy(Cov *S) {
    uint64_t *keys = malloc(((size_t)S->V + 1) * sizeof(uint64_t));
    long n = S->V, ops = n;
    CoverHeap h = cov_heap(S);
    greedy_build(h, keys, S->V);
    while (S->nu > 0) {
        long before = n;
        int v = greedy_pop(h, keys, &n, S->inc);
        ops += 1 + (n == before);   // one pop and possibly a push
        if (v >= 0) cov_add(S, v);
    }
    free(keys);
    return ops;
}

// NuMVC's greedy start: cov_heap_greedy at unit weights (the vertex covering the most uncovered edges, ties to the
// lowest index). inc is written.
void pfa_cover_greedy(int V, int E, const int *eu, const int *ev, int *inc) {
    uint64_t *w = malloc(E * sizeof(uint64_t));
    for (int e = 0; e < E; e++) w[e] = 1;
    for (int v = 0; v < V; v++) inc[v] = 0;
    Cov S; cov_init(&S, V, E, eu, ev, inc, w, 1);
    cov_heap_greedy(&S);
    cov_free(&S); free(w);
}

// The search, resumable. A run is opened on the set inc (any set; its size is the level) and the edge weights w (E
// 64-bit ints, carried between runs; all ones for a fresh memory), and is then made in slices: a run cut into slices
// of any lengths is the run made in one (the same steps, draws and weights). A slice reads no clock and is cut only
// before a step, never between finding a cover and dropping to the next level. Its work is the memory traffic of what
// it reads and writes, in common.c's units; the opening's build is told with the first slice.
// The run ends at a cover of size target or at max_steps steps in all; then every slice returns at once. best_out gets
// the smallest cover found (inc itself if none is complete), low_out, if given, the state with the fewest uncovered
// edges seen at the last level; inc is the search's state, w its weights (both updated in place).
typedef struct {
    Cov S;
    int target, done; long best, best_step, min_nu;
    int *best_out, *low_out;
    uint64_t work, told;
    uint64_t dmax, lg;           // the greatest degree; the heap's levels, at most (a step's most work, cov_step_most)
} CovRun;

// The most a drop of v (the level down) counts: the pick, v's removal (its neighbours' branches at the larger), with
// the heap its sifts.
static uint64_t cov_drop_most(const CovRun *R, int v) {
    const Cov *S = &R->S;
    uint64_t d = (uint64_t)(S->off[v + 1] - S->off[v]);
    return (S->hp ? MEM_LINE + R->lg * 4 * MEM_LINE * (d + 1) : (uint64_t)S->nc * MEM_SEQ) + 13 * MEM_LINE + d * (2 * MEM_SEQ + 6 * MEM_LINE);
}

// The most one exchange step from here counts, rv the vertex it removes (cov_best_remove's): the pick, rv's removal,
// the edge drawn and the rise over at most nu + deg(rv) uncovered edges, the addition of a vertex of the greatest
// degree, with the heap every sift at its full depth, and a scaling of the weights when that rise may reach it.
static uint64_t cov_step_most(const CovRun *R, int rv) {
    const Cov *S = &R->S;
    uint64_t dr = (uint64_t)(S->off[rv + 1] - S->off[rv]), nu = (uint64_t)S->nu + dr, nc = (uint64_t)S->nc;
    uint64_t most = (S->hp ? 4 * MEM_LINE : nc * (2 * MEM_SEQ + MEM_SEQ8) + 2 * MEM_LINE)
                    + 13 * MEM_LINE + dr * (2 * MEM_SEQ + 6 * MEM_LINE)
                    + 13 * MEM_LINE + nu * (MEM_SEQ + 5 * MEM_LINE)
                    + 8 * MEM_LINE + R->dmax * (2 * MEM_SEQ + 9 * MEM_LINE);
    if (S->hp) most += R->lg * 4 * MEM_LINE * (dr + R->dmax + 3);
    if (S->fw.limit && S->fw.n && S->fw.ave + (S->fw.dtot + nu) / S->fw.n >= S->fw.limit)
        most += (uint64_t)S->E * (2 * MEM_SEQ8 + 2 * MEM_SEQ + 4 * MEM_LINE) + (uint64_t)S->V * MEM_SEQ + nc * (MEM_SEQ + MEM_LINE)
                + (S->hp ? (nc / 2 + 1) * R->lg * 4 * MEM_LINE : 0);
    return most;
}

static uint64_t cov_open_work(int V, int E) {   // the adjacency and scores
    return 8 * MEM_SEQ * V + (8 * MEM_SEQ + MEM_SEQ8 + 4 * MEM_LINE) * E;
}

CovRun *pfa_cover_open(int V, int E, const int *eu, const int *ev, int *inc, uint64_t *w, int target, uint64_t seed,
                       int *best_out, int *low_out) {
    CovRun *R = calloc(1, sizeof *R);
    cov_init(&R->S, V, E, eu, ev, inc, w, seed);
    cov_heap_on(&R->S);
    R->S.lean = !R->S.hp;
    R->target = target; R->best = V + 1; R->min_nu = 1L << 60; R->best_out = best_out; R->low_out = low_out;
    for (int v = 0; v < V; v++) { uint64_t d = (uint64_t)(R->S.off[v + 1] - R->S.off[v]); if (d > R->dmax) R->dmax = d; }
    R->lg = 1;
    while ((1ULL << R->lg) <= (uint64_t)V) R->lg++;
    R->work = cov_open_work(V, E);
    // from the empty set (nothing to remove), the greedy cover by the run's own weights first; counted: the adds, and
    // per heap push or pop a line per heap level plus two (inc, ds)
    if (R->S.nc == 0 && R->S.nu > 0) {
        R->S.touch = 0;
        long ops = cov_heap_greedy(&R->S);
        R->work += R->S.touch + (uint64_t)ops * (R->lg + 2) * MEM_LINE;
    }
    memcpy(best_out, inc, V * sizeof(int));
    return R;
}

// One slice: steps until the run ends or `work` more units are counted (at least one step while the run goes on).
// Returns the best cover's size (V + 1 while none). stats (10): steps, best size, step of the best, work so far,
// uncovered edges now, |C| now, scalings of the weights, the fewest uncovered edges at the last level, 1 if the run has
// ended, the work since the last slice told it (the first slice's includes the opening). No step or drop whose most
// work would pass the run's end (common.c's cap) is made: the slice returns before it, at no step if the first does not fit.
long pfa_cover_slice(CovRun *R, long max_steps, uint64_t work, double *stats) {
    Cov *S = &R->S;
    const uint64_t w0 = R->work;
    const long end = cap_open((long)w0);
    const int V = S->V;
    while (!R->done) {
        if (S->nu < R->min_nu) { R->min_nu = S->nu; if (R->low_out) memcpy(R->low_out, S->inc, V * sizeof(int)); }
        if (S->nu == 0) {
            if (S->nc < R->best) { R->best = S->nc; R->best_step = S->step; memcpy(R->best_out, S->inc, V * sizeof(int)); }
            // a cover of one vertex is a minimum; dropping to the empty set would leave the next step nothing to remove
            if (S->nc <= R->target || S->nc == 1) { R->done = 1; break; }
            int v = cov_argmax_c(S);                              // one level down: drop the vertex of least loss
            if (!cap_fits((long)R->work, (long)cov_drop_most(R, v), end)) break;
            R->work += S->hp ? MEM_LINE : (uint64_t)S->nc * MEM_SEQ;
            S->touch = 0; cov_remove(S, v); R->work += S->touch;
            R->min_nu = S->nu; if (R->low_out) memcpy(R->low_out, S->inc, V * sizeof(int));
            continue;
        }
        if (S->step >= max_steps) { R->done = 1; break; }
        if (R->work - w0 >= work && R->work > w0) break;          // the cut: before a step, and after one at least
        int rv = cov_best_remove(S);
        if (!cap_fits((long)R->work, (long)cov_step_most(R, rv), end)) break;
        R->work += S->hp ? 4 * MEM_LINE : (uint64_t)S->nc * (2 * MEM_SEQ + MEM_SEQ8) + 2 * MEM_LINE;   // the heap's top and children, or the scan: dsc, then dsc and tsc; the tabu's place
        S->touch = 0; cov_remove(S, rv); R->work += S->touch;
        int e = S->ulist[rng_below(&S->rng, S->nu)], a = S->eu[e], b = S->ev[e], av;
        if (!S->conf[a]) av = b;
        else if (!S->conf[b]) av = a;
        else av = (S->ds[a] > S->ds[b] || (S->ds[a] == S->ds[b] && S->ts[a] < S->ts[b])) ? a : b;
        R->work += 9 * MEM_LINE + 4 * MEM_LINE + (uint64_t)S->nu * (MEM_SEQ + 5 * MEM_LINE);   // the edge drawn: ulist, ends, conf, ds, ts; the stamps; the rise: w, the ends, their ds
        S->touch = 0; cov_add(S, av); R->work += S->touch;
        S->ts[av] = S->ts[rv] = S->step; S->tsc[S->cpos[av]] = S->step;
        if (S->hp) { S->touch = 0; hp_down(cov_heap(S), S->hpos[av]); R->work += S->touch; }   // the newest sinks
        S->tabu = av;
        long forgets = S->fw.forgets;
        S->touch = 0; cov_weights(S);
        if (S->fw.forgets != forgets) R->work += (uint64_t)S->E * (2 * MEM_SEQ8 + 2 * MEM_SEQ + 4 * MEM_LINE) + (uint64_t)V * MEM_SEQ + (uint64_t)S->nc * (MEM_SEQ + MEM_LINE) + S->touch;   // the scaling and the scores again, the heap rebuilt
        S->step++;
    }
    cap_close((long)(R->work - w0));
    if (stats) {
        stats[0] = (double)S->step; stats[1] = (double)R->best; stats[2] = (double)R->best_step; stats[3] = (double)R->work;
        stats[4] = (double)S->nu; stats[5] = (double)S->nc; stats[6] = (double)S->fw.forgets; stats[7] = (double)R->min_nu;
        stats[8] = R->done; stats[9] = (double)(R->work - R->told);
    }
    R->told = R->work;
    return R->best;
}

void pfa_cover_close(CovRun *R) { cov_free(&R->S); free(R); }

// The hand-over (the loop's offer of the common best, when covers run with a second move): the set replaced by a
// smaller cover and the run going on from it, a level lower at its next step; the weights, stamps, step and generator
// kept, the configuration flags fresh. Declined (0) when the cover is not smaller than the run's best, or when its
// count or its rebuild would pass the run's end (common.c's cap).
int pfa_cover_take(CovRun *R, const int *cover) {
    Cov *S = &R->S; int size = 0;
    const uint64_t w0 = R->work;
    const long end = cap_open((long)w0);
    if (!cap_fits((long)R->work, (long)((uint64_t)S->V * MEM_SEQ), end)) return 0;
    for (int v = 0; v < S->V; v++) size += cover[v] != 0;
    R->work += (uint64_t)S->V * MEM_SEQ;
    const uint64_t rebuild = 8 * MEM_SEQ * (uint64_t)S->V + (uint64_t)S->E * (MEM_SEQ8 + 2 * MEM_SEQ + 4 * MEM_LINE);
    if (size >= R->best || !cap_fits((long)R->work, (long)rebuild, end)) { cap_close((long)(R->work - w0)); return 0; }
    for (int v = 0; v < S->V; v++) { S->inc[v] = cover[v] != 0; S->conf[v] = 1; }
    S->tabu = -1;
    cov_rescore(S);
    R->work += rebuild;
    R->best = size; R->best_step = S->step; memcpy(R->best_out, S->inc, S->V * sizeof(int));
    R->min_nu = 1L << 60; R->done = 0;
    cap_close((long)(R->work - w0));
    return 1;
}

// The work counted so far, the opening's included (the loop's clock is the sum of the moves' counts).
uint64_t pfa_cover_counted(const CovRun *R) { return R->work; }

// The work of one exchange step as the slice counts it with the scan (the budget's unit; with the heap a step counts
// less), at the run's set as it stands (cover() reads it at the greedy start to scale num_steps): the removal scan of
// C, the edge drawn and the stamps, and the two neighbour passes at the mean degree, each neighbour charged its fixed
// reads and the larger of its two branches; no uncovered edge to raise.
uint64_t pfa_cover_step(int V, int E, int size) {
    uint64_t deg = V ? (2 * (uint64_t)E + V - 1) / V : 0;
    return (uint64_t)size * (2 * MEM_SEQ + MEM_SEQ8) + 2 * MEM_LINE          // the scan and the tabu's place
           + 13 * MEM_LINE + deg * (2 * MEM_SEQ + 2 * MEM_LINE + 4 * MEM_LINE)   // the removal: its own reads, its neighbours
           + 13 * MEM_LINE                                                  // the edge drawn and the stamps
           + 8 * MEM_LINE + deg * (2 * MEM_SEQ + 2 * MEM_LINE + 7 * MEM_LINE);   // the addition: its own reads, its neighbours
}

uint64_t pfa_cover_step_work(const CovRun *R) { return pfa_cover_step(R->S.V, R->S.E, R->S.nc); }


// cover()'s presolve: exact reductions for a maximum independent set (the complement of a minimum vertex cover) to a
// fixed point, the cheap rules of the linear-time kernels of KaMIS (Lamm, Sanders, Schulz, Strash and Werneck) and of
// Akiba and Iwata. A vertex of degree 0 or 1 enters the set (its neighbour leaves the graph); one of degree 2 enters it
// when its two neighbours are adjacent, and otherwise it and its neighbours u, w are folded into one new vertex
// adjacent to their other neighbours (a maximum set holds u and w, for the new vertex in, or v); a vertex u with a
// neighbour v whose closed neighbourhood lies in u's leaves the graph (some maximum set avoids it). Each rule keeps the
// size of a maximum set: MIS(G) = MIS(kernel) + taken + folds. The degree rules run from a stack (a vertex is pushed
// when its degree falls to 2 or less), then one domination pass in index order, and one pass of the unconfined rule
// (Xiao and Nagamochi; Akiba and Iwata): S = {v}; while some u in N(S) has exactly one neighbour in S, take the first
// such u with the fewest neighbours outside N[S]; none outside: v is unconfined and leaves the graph; exactly one, w: w
// joins S; more, or no such u: v is confined (|S| capped at 64); until a pass removes nothing. Every removal is made on
// the graph as it stands. The rule's later passes check only a vertex whose neighbourhood, or a neighbour's, changed
// since the previous pass began. The lists live in one pool: an entry of a vertex that has left is skipped, and dropped
// when its list moves to grow; folded vertices are numbered from V.
typedef struct {
    int V, n;                          // original vertices; vertices made so far (V + folds)
    int *pool; int64_t np, pcap;       // the adjacency lists
    int64_t *st; int *ln, *cp;         // each list's start, length (entries of departed vertices included), capacity
    int *deg; char *alive;             // the live degree; in the graph
    RedQueue todo;
    RedUndo undo;
    int *mark, stamp, *buf;            // marks; a scratch list
    int nt, nf;                        // vertices taken, folds of degree two
    int64_t *w, *wn, settled, simp, f1, tr;   // weighted only: vertex and neighbourhood weights, rule counts
    int k, *ids; int64_t ke; int *ku, *kv;   // the kernel: its vertices in order, its edges renumbered
    int64_t c_deg0, c_deg1, c_tri, c_dom, passes;
    int *ins2, *cnt, *nsl; int64_t c_unc;   // the unconfined rule: S's marks, |N(u) & S| by mark, N(S) as a list
    int *dirty, tick;                  // the pass (tick) in which a vertex's neighbourhood last changed
} Mis;

// Both policies use the same graph. Changes wake all weighted vertices, or just the low-degree vertices
// for the unit policy (which also keeps a timestamp for its unconfined pass).
static void mis_changed(Mis *M, int v) {
    if (!M->w) M->dirty[v] = M->tick;
    if (M->w || M->deg[v] <= 2) red_push(&M->todo, v);
}

static void mis_kill(Mis *M, int v) {   // v leaves the graph (into the cover)
    M->alive[v] = 0;
    for (int64_t i = M->st[v], e = i + M->ln[v]; i < e; i++) {
        int y = M->pool[i];
        if (M->alive[y]) {
            M->deg[y]--;
            if (M->w) M->wn[y] -= M->w[v];
            mis_changed(M, y);
        }
    }
}

// Take v if none of its remaining neighbours is selected. An unconditional take has an empty list.
static void mis_record(Mis *M, int v, const int *nb, int n) {
    int *r = red_record(&M->undo, n + 2);
    r[0] = v; r[1] = n;
    if (n) memcpy(r + 2, nb, n * sizeof(int));
    if (M->w) M->settled += M->w[v];
}

static void mis_take(Mis *M, int v) {
    mis_record(M, v, NULL, 0);
    M->nt++; M->alive[v] = 0;
    for (int64_t i = M->st[v], e = i + M->ln[v]; i < e; i++) if (M->alive[M->pool[i]]) mis_kill(M, M->pool[i]);
}

static int64_t mis_block(Mis *M, int64_t c) {   // c free places at the pool's end
    if (M->np + c > M->pcap) {
        while (M->np + c > M->pcap) M->pcap *= 2;
        M->pool = realloc(M->pool, M->pcap * sizeof(int));
    }
    int64_t s = M->np; M->np += c;
    return s;
}

static void mis_append(Mis *M, int x, int y) {   // y onto x's list; a full list moves first, keeping its live entries
    if (M->ln[x] == M->cp[x]) {
        int c = 2 * M->deg[x] + 4, live = 0;
        int64_t s = mis_block(M, c), o = M->st[x];
        for (int64_t i = o; i < o + M->ln[x]; i++) if (M->alive[M->pool[i]]) M->pool[s + live++] = M->pool[i];
        M->st[x] = s; M->ln[x] = live; M->cp[x] = c;
    }
    M->pool[M->st[x] + M->ln[x]++] = y;
}

// Common degree-two rule. The weighted policy can reject the fold or leave a triangle to the simplicial rule.
static int mis_pair(Mis *M, int v, int u, int w) {
    int a = M->ln[u] <= M->ln[w] ? u : w, b = a == u ? w : u;
    for (int64_t i = M->st[a], e = i + M->ln[a]; i < e; i++) if (M->pool[i] == b) {
        if (M->w) return 0;
        M->c_tri++; mis_take(M, v); return 1;
    }
    if (M->w && (M->w[v] < M->w[u] || M->w[v] < M->w[w])) return 0;
    int s = ++M->stamp, nj = 0;   // the fold: the new vertex's neighbours, u's and w's others, once each
    M->mark[v] = M->mark[u] = M->mark[w] = s;
    for (int t = 0; t < 2; t++) {
        int z = t ? w : u;
        for (int64_t i = M->st[z], e = i + M->ln[z]; i < e; i++) {
            int y = M->pool[i];
            if (M->alive[y] && M->mark[y] != s) { M->mark[y] = s; M->buf[nj++] = y; }
        }
    }
    int x = M->n++;
    int *r = red_record(&M->undo, 4);
    r[0] = v; r[1] = ~x; r[2] = u; r[3] = w; M->nf++;
    if (M->w) {
        M->settled += M->w[v]; M->w[x] = M->w[u] + M->w[w] - M->w[v];
        M->alive[v] = 0;
    } else mis_kill(M, v);
    mis_kill(M, u); mis_kill(M, w);
    M->alive[x] = 1; M->deg[x] = M->ln[x] = nj; M->cp[x] = nj + 4; M->st[x] = mis_block(M, nj + 4);
    memcpy(M->pool + M->st[x], M->buf, nj * sizeof(int));
    for (int t = 0; t < nj; t++) {
        int y = M->buf[t]; mis_append(M, y, x); M->deg[y]++;
        if (M->w) { M->wn[y] += M->w[x]; M->wn[x] += M->w[y]; }
        mis_changed(M, y);
    }
    mis_changed(M, x);
    return 1;
}

static void mis_neighbours(Mis *M, int v, int *nb) {
    for (int64_t i = M->st[v], e = i + M->ln[v]; i < e; i++) if (M->alive[M->pool[i]]) *nb++ = M->pool[i];
}

static void mis_degree(void *state, int v) {
    Mis *M = state;
    if (!M->alive[v] || M->deg[v] > 2) return;
    if (M->deg[v] < 2) { if (M->deg[v] == 0) M->c_deg0++; else M->c_deg1++; mis_take(M, v); return; }
    int nb[2]; mis_neighbours(M, v, nb);
    mis_pair(M, v, nb[0], nb[1]);
}

static int mis_dominate(Mis *M, int u) {
    int s = ++M->stamp; M->mark[u] = s;
    for (int64_t i = M->st[u], e = i + M->ln[u]; i < e; i++) M->mark[M->pool[i]] = s;
    for (int64_t i = M->st[u], e = i + M->ln[u]; i < e; i++) {
        int v = M->pool[i], in = 1;
        if (!M->alive[v] || M->deg[v] > M->deg[u] || (M->w && M->w[v] < M->w[u])) continue;
        for (int64_t j = M->st[v], f = j + M->ln[v]; j < f && in; j++) in = !M->alive[M->pool[j]] || M->mark[M->pool[j]] == s;
        if (in) { mis_kill(M, u); M->c_dom++; return 1; }
    }
    return 0;
}

// One pass of the unconfined rule in index order; returns the vertices removed. For the v checked, mark[x] == s marks
// N(S) (x outside S), ins2[x] == s marks S, cnt[x] counts x's neighbours in S (valid where mark[x] == s); nsl lists N(S).
// The worklist: pass t (tick) after the first checks v only if v or a live neighbour has dirty >= t - 1 (a change since
// pass t - 1 began).
#define MIS_UNC_CAP 64
static int64_t mis_unconfined(Mis *M) {
    int64_t gone = 0;
    int t = ++M->tick;
    for (int v = 0; v < M->n; v++) {
        if (!M->alive[v] || M->deg[v] == 0) continue;
        if (t > 1 && M->dirty[v] < t - 1) {
            int near = 0;
            for (int64_t i = M->st[v], e = i + M->ln[v]; i < e && !near; i++) near = M->alive[M->pool[i]] && M->dirty[M->pool[i]] >= t - 1;
            if (!near) continue;
        }
        int s = ++M->stamp, nn = 0, ns = 0, x = v;
        for (;;) {   // x joins S: its neighbours outside S join N(S), each counted once more
            M->ins2[x] = s; ns++;
            for (int64_t i = M->st[x], e = i + M->ln[x]; i < e; i++) {
                int y = M->pool[i];
                if (!M->alive[y] || M->ins2[y] == s) continue;
                if (M->mark[y] != s) { M->mark[y] = s; M->cnt[y] = 0; M->nsl[nn++] = y; }
                M->cnt[y]++;
            }
            int bu = -1, bo = 3, bw = -1;   // the first u of N(S) with one neighbour in S and the fewest outside N[S]
            for (int t = 0; t < nn && bo > 0; t++) {
                int u = M->nsl[t], o = 0, w = -1;
                if (M->cnt[u] != 1) continue;
                for (int64_t i = M->st[u], e = i + M->ln[u]; i < e && o < 2; i++) {
                    int y = M->pool[i];
                    if (M->alive[y] && M->ins2[y] != s && M->mark[y] != s) { o++; w = y; }
                }
                if (o < bo) { bo = o; bu = u; bw = w; }
            }
            if (bu < 0 || bo >= 2) break;                          // confined
            if (bo == 0) { mis_kill(M, v); gone++; break; }        // unconfined: some maximum set avoids v
            if (ns >= MIS_UNC_CAP) break;                          // the cap: counted as confined
            x = bw;                                                // w, outside N[S], joins S
        }
    }
    return gone;
}

static int mis_cmp(const void *a, const void *b) { int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }

static int mis_pass(void *state, int round) {
    Mis *M = state;
    int64_t before = M->c_dom + M->c_unc;
    M->passes = round + 1;
    for (int u = 0; u < M->n; u++) if (M->alive[u] && M->deg[u]) mis_dominate(M, u);
    M->c_unc += mis_unconfined(M);
    return M->c_dom + M->c_unc > before;
}

static void mis_bipartite(Mis *M);   // cover_region.c, with the exact crossover

static Mis *mis_reduce(int V, int E, const int *eu, const int *ev, const int64_t *vw, RedRule rule, RedPass pass) {
    Mis *M = calloc(1, sizeof *M);
    int nmax = V + V / 2 + 2;
    M->V = V; M->n = V;
    M->st = malloc(nmax * sizeof(int64_t)); M->ln = calloc(nmax, sizeof(int)); M->cp = calloc(nmax, sizeof(int));
    M->deg = calloc(nmax, sizeof(int)); M->alive = calloc(nmax, 1); M->todo = red_queue(nmax, RED_LIFO);
    M->mark = calloc(nmax, sizeof(int)); M->buf = malloc(nmax * sizeof(int));
    for (int e = 0; e < E; e++) { M->deg[eu[e]]++; M->deg[ev[e]]++; }
    M->pcap = 2 * (int64_t)E + 16; M->pool = malloc(M->pcap * sizeof(int));
    for (int v = 0; v < V; v++) { M->st[v] = M->np; M->cp[v] = M->deg[v]; M->np += M->deg[v]; M->alive[v] = 1; }
    for (int e = 0; e < E; e++) { int a = eu[e], b = ev[e]; M->pool[M->st[a] + M->ln[a]++] = b; M->pool[M->st[b] + M->ln[b]++] = a; }
    if (vw) {
        M->w = calloc(nmax, sizeof(int64_t)); M->wn = calloc(nmax, sizeof(int64_t));
        memcpy(M->w, vw, V * sizeof(int64_t));
        for (int e = 0; e < E; e++) { M->wn[eu[e]] += vw[ev[e]]; M->wn[ev[e]] += vw[eu[e]]; }
        for (int v = V - 1; v >= 0; v--) red_push(&M->todo, v);
    } else {
        M->ins2 = calloc(nmax, sizeof(int)); M->cnt = malloc(nmax * sizeof(int)); M->nsl = malloc(nmax * sizeof(int));
        M->dirty = calloc(nmax, sizeof(int));
        for (int v = 0; v < V; v++) if (M->deg[v] <= 2) red_push(&M->todo, v);
    }
    red_fixpoint(M, &M->todo, rule, pass, 0);
    mis_bipartite(M);
    // the kernel: the vertices left in index order, renumbered; its edges (u < v) in order
    int *at = M->buf; M->ids = malloc((M->n + 1) * sizeof(int));
    for (int v = 0; v < M->n; v++) if (M->alive[v]) { at[v] = M->k; M->ids[M->k++] = v; }
    for (int i = 0; i < M->k; i++) M->ke += M->deg[M->ids[i]];
    M->ke /= 2;
    M->ku = malloc((M->ke + 1) * sizeof(int)); M->kv = malloc((M->ke + 1) * sizeof(int));
    int64_t q = 0;
    for (int i = 0; i < M->k; i++) {
        int v = M->ids[i], *row = M->kv + q, nr = 0;
        for (int64_t j = M->st[v], e = j + M->ln[v]; j < e; j++) { int y = M->pool[j]; if (M->alive[y] && at[y] > i) row[nr++] = at[y]; }
        qsort(row, nr, sizeof(int), mis_cmp);
        for (int t = 0; t < nr; t++) M->ku[q + t] = i;
        q += nr;
    }
    free(M->pool); free(M->st); free(M->ln); free(M->cp); free(M->deg); free(M->alive); free(M->wn);
    free(M->mark); free(M->buf); free(M->ins2); free(M->cnt); free(M->nsl); free(M->dirty);
    return M;
}

// The reductions on the graph of V vertices and E edges (each once, no self-loop).
// counts (11): the kernel's vertices, its edges, the vertices taken, the folds, the takes at degree 0, at degree 1 and at
// degree 2 (a triangle), the dominated vertices removed, the domination passes, the vertex numbers used, the
// vertices the unconfined rule removed. Returns the run for pfa_mis_kernel and pfa_mis_lift; pfa_mis_close frees it.
void *pfa_mis_reduce(int V, int E, const int *eu, const int *ev, int64_t *counts) {
    Mis *M = mis_reduce(V, E, eu, ev, NULL, mis_degree, mis_pass);
    int64_t c[11] = {M->k, M->ke, M->nt, M->nf, M->c_deg0, M->c_deg1, M->c_tri, M->c_dom, M->passes, M->n, M->c_unc};
    memcpy(counts, c, sizeof c);
    return M;
}

// The kernel's edges, its vertices numbered 0 .. k - 1 in index order (ku[i] < kv[i], in order).
void pfa_mis_kernel(void *h, int *ku, int *kv) {
    Mis *M = h;
    memcpy(ku, M->ku, M->ke * sizeof(int)); memcpy(kv, M->kv, M->ke * sizeof(int));
}

// Negative second word: expand the new vertex x into either the pair or the centre.
// Otherwise take the centre exactly when all the listed neighbours are absent.
static void mis_restore(void *solution, const int *r) {
    char *in = solution;
    if (r[1] < 0) {
        if (in[~r[1]]) { in[r[2]] = in[r[3]] = 1; return; }
    } else for (int i = 0; i < r[1]; i++) if (in[r[2 + i]]) return;
    in[r[0]] = 1;
}

void pfa_mis_lift(void *h, const int *kcover, int *cover) {
    Mis *M = h;
    char *in = calloc(M->n, 1);
    for (int i = 0; i < M->k; i++) in[M->ids[i]] = !kcover[i];
    red_lift(&M->undo, in, mis_restore);
    for (int v = 0; v < M->V; v++) cover[v] = !in[v];
    free(in);
}

void pfa_mis_close(void *h) {
    Mis *M = h;
    free(M->w); free(M->undo.a); free(M->ids); free(M->ku); free(M->kv); free(M);
}
