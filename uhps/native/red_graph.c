// The vertex set of the clique walks (clique.c, kplex.c, kdc.c; included by uhps.c after reduction.c): a packed set S
// on sorted CSR with each vertex's count of neighbours in S, the add and swap lists, the candidates read from S's
// members, and the peeling of the live vertices.
#ifndef UHPS_RED_GRAPH_C
#define UHPS_RED_GRAPH_C
#define RED_BITS_MAX 30000   // the most vertices whose adjacency is also kept as bits (n ceil(n / 64) words: 112 MB)

// A packed vertex set S on sorted CSR. cnt counts neighbours in S. Optional adjacency
// bits accelerate pair tests, live degrees mark peeled vertices with -1.
typedef struct {
    const int64_t *off; const int *adj;
    uint64_t *bits, *work; int64_t words;
    int n, *live, *deg, count, min, max;
    int *cand; uint32_t *mark, stamp;
    int *S, *pos, *cnt, nc, *addl, *swl, na, ns, *best, nbest;
} RedGraph;

static RedGraph red_graph(int n, const int64_t *off, const int *adj, uint64_t *work, int pairs) {
    RedGraph g = {.off = off, .adj = adj, .n = n, .work = work};
    g.cand = malloc(sizeof(int) * n); g.mark = calloc(n, sizeof(uint32_t));
    g.S = malloc(sizeof(int) * n); g.pos = malloc(sizeof(int) * n); g.cnt = calloc(n, sizeof(int));
    g.addl = malloc(sizeof(int) * n); g.swl = malloc(sizeof(int) * n); g.best = malloc(sizeof(int) * n);
    for (int v = 0; v < n; v++) {
        g.pos[v] = -1;
        if (off[v + 1] - off[v] > g.max) g.max = off[v + 1] - off[v];
    }
    if (pairs && n <= RED_BITS_MAX) {
        g.words = (n + 63) / 64; g.bits = calloc((size_t)n * g.words, sizeof(uint64_t));
        if (!g.bits) abort();
        for (int u = 0; u < n; u++) for (int64_t e = off[u]; e < off[u + 1]; e++)
            g.bits[u * g.words + (adj[e] >> 6)] |= 1ULL << (adj[e] & 63);
    }
    return g;
}

static void red_graph_free(RedGraph *g) {
    free(g->bits); free(g->cand); free(g->mark); free(g->live); free(g->deg);
    free(g->S); free(g->pos); free(g->cnt); free(g->addl); free(g->swl); free(g->best);
}
static inline int64_t red_deg(const RedGraph *g, int v) { return g->off[v + 1] - g->off[v]; }

static inline void red_member(RedGraph *g, int v, int d) { red_packed(g->S, g->pos, &g->nc, v, d); }

// Update each neighbour's auxiliary score using its old count before moving v.
static inline void red_move(RedGraph *g, int v, int d, void *ctx, void (*score)(void *, int, int, int)) {
    for (int64_t i = g->off[v]; i < g->off[v + 1]; i++) {
        int u = g->adj[i];
        if (score) score(ctx, u, v, d);
        g->cnt[u] += d;
    }
    *g->work += red_deg(g, v);
    red_member(g, v, d);
}

static inline int red_save(const RedGraph *g, int *set) { memcpy(set, g->S, sizeof(int) * g->nc); return g->nc; }
static void red_mask(const RedGraph *g, int *x, int outside) {
    for (int v = 0; v < g->n; v++) x[v] = outside;
    for (int i = 0; i < g->nbest; i++) x[g->best[i]] = !outside;
}

// Grow by most neighbours, keeping the first addable vertex on ties.
static inline int red_grow(RedGraph *g, int upper, int *best, int L, void *ctx, int (*sets)(void *), RedRule add) {
    while (g->nc < upper && sets(ctx)) {
        int v = g->addl[0];
        for (int i = 1; i < g->na; i++) if (g->cnt[g->addl[i]] > g->cnt[v]) v = g->addl[i];
        add(ctx, v);
    }
    return g->nc > L ? red_save(g, best) : L;
}

static inline int red_adj(const RedGraph *g, int u, int v) {
    if (g->bits) return (g->bits[u * g->words + (v >> 6)] >> (v & 63)) & 1;
    int64_t lo = g->off[u], hi = g->off[u + 1] - 1;
    *g->work += 8;
    while (lo <= hi) {
        int64_t m = (lo + hi) >> 1;
        if (g->adj[m] == v) return 1;
        if (g->adj[m] < v) lo = m + 1; else hi = m - 1;
    }
    return 0;
}

static void red_live(RedGraph *g) {
    g->count = g->min = g->n;
    g->live = malloc(sizeof(int) * g->n); g->deg = malloc(sizeof(int) * g->n);
    for (int v = 0; v < g->n; v++) {
        g->live[v] = v; int d = g->deg[v] = (int)red_deg(g, v);
        if (d < g->min) g->min = d;
    }
}

static inline int red_candidate(RedGraph *g, int n, int v) {
    if (g->pos[v] < 0 && g->mark[v] != g->stamp) { g->mark[v] = g->stamp; g->cand[n++] = v; }
    return n;
}

// Whether cost more fits (fits NULL: no budget).
static inline int red_room(void *ctx, int (*fits)(void *, int64_t), int64_t cost) { return !fits || fits(ctx, cost); }

// Scan the neighbours of the k least-degree members, or all members for a smaller set.
// At the cutoff a vertex scan is cheaper. Return -1 on a refused scan.
static inline int red_candidates(RedGraph *g, int k, int ordered_pair, int64_t cutoff,
                                 void *ctx, int (*fits)(void *, int64_t)) {
    int low[65], n = 0, ns = g->nc, *s = g->S;
    g->na = g->ns = 0;
    g->stamp++;
    if (ordered_pair) {   // One reserved pass, stable by degree then position.
        low[0] = low[1] = -1;
        for (int i = 0; i < ns; i++) {
            int v = s[i];
            if (low[0] < 0 || red_deg(g, v) < red_deg(g, low[0])) { low[1] = low[0]; low[0] = v; }
            else if (low[1] < 0 || red_deg(g, v) < red_deg(g, low[1])) low[1] = v;
        }
        *g->work += ns;
        s = low; if (ns > 2) ns = 2;
    } else if (ns >= k) {
        if (k > 65) k = 65;
        int64_t sum = (int64_t)k * g->min;
        if (sum < cutoff) {
            if (!red_room(ctx, fits, (int64_t)ns * k)) return -1;
            memcpy(low, s, sizeof(int) * k);
            int high = -1;   // first maximum, valid until replaced
            for (int i = k; i < ns; i++) {
                if (high < 0) {
                    high = 0;
                    for (int j = 1; j < k; j++) if (red_deg(g, low[j]) > red_deg(g, low[high])) high = j;
                }
                if (red_deg(g, s[i]) < red_deg(g, low[high])) { low[high] = s[i]; high = -1; }
            }
            *g->work += (uint64_t)ns * k;
            s = low; ns = k; sum = 0;
            if (cutoff < INT64_MAX) for (int i = 0; i < k; i++) sum += red_deg(g, s[i]);
        }
        if (sum >= cutoff) {
            if (!red_room(ctx, fits, g->n)) return -1;
            for (int v = 0; v < g->n; v++) if (g->pos[v] < 0) g->cand[n++] = v;
            *g->work += g->n;
            return n;
        }
    }
    for (int i = 0; i < ns; i++) {
        int v = s[i];
        if (!red_room(ctx, fits, red_deg(g, v))) return -1;
        for (int64_t e = g->off[v]; e < g->off[v + 1]; e++) n = red_candidate(g, n, g->adj[e]);
        *g->work += red_deg(g, v);
    }
    return n;
}

// Peel the live vertices of degree below need. A vertex enters the FIFO once (marked with a fresh stamp) and its
// degree becomes -1 only once its neighbours are lowered, so every vertex not yet removed keeps its degree among the
// vertices not yet removed, also where a refusal stops the peel between removals. A later call then removes the rest
// and drops the removed vertices from live (a live minimum, when kept, is 0 until then). Charge the removal hook per
// vertex and a live minimum, when requested, over the full compaction scan.
static inline void red_peel_live(RedGraph *g, int64_t need, void *ctx,
                                 int (*fits)(void *, int64_t), RedRule remove, int *minimum) {
    int n = g->count, *d = g->deg, *q = g->cand, nq = 0, gone = 0;
    if (need <= (minimum ? *minimum : 0) || !fits(ctx, n)) return;
    g->stamp++;
    for (int i = 0; i < n; i++) {
        int v = g->live[i];
        if (d[v] < 0) gone++;
        else if (d[v] < need) { q[nq++] = v; g->mark[v] = g->stamp; }
    }
    *g->work += n;
    if (minimum && nq) *minimum = 0;
    for (int i = 0; i < nq; i++) {
        int v = q[i]; int64_t cost = red_deg(g, v) + (remove != NULL);
        if (!fits(ctx, cost)) return;
        for (int64_t e = g->off[v]; e < g->off[v + 1]; e++) {
            int u = g->adj[e];
            if (d[u] >= 0 && --d[u] < need && g->mark[u] != g->stamp) { g->mark[u] = g->stamp; q[nq++] = u; }
        }
        d[v] = -1;
        if (remove) remove(ctx, v);
        *g->work += cost;
    }
    if (minimum) {
        if (!fits(ctx, n)) return;
        *minimum = g->n; *g->work += n;
    } else if (!nq && !gone) return;
    g->count = 0;
    for (int i = 0; i < n; i++) {
        int v = g->live[i];
        if (d[v] < 0) continue;
        g->live[g->count++] = v;
        if (minimum && d[v] < *minimum) *minimum = d[v];
    }
}
#endif
