// A local rule consumes a candidate, checks that it is still eligible and schedules affected candidates.
// After the worklist empties a pass may run global rules and request another round (zero limit: no cap).
// Order is part of the rule: FIFO and LIFO suppress duplicates, STACK retains them, including stale entries.
#ifndef UHPS_REDUCTION_C
#define UHPS_REDUCTION_C
typedef void (*RedRule)(void *, int);
typedef int (*RedPass)(void *, int);
enum { RED_FIFO, RED_LIFO, RED_STACK };
typedef struct { int *a, len, cap; } RedList;
typedef struct { RedList items; int head, mode; char *queued; } RedQueue;

static void red_append(RedList *l, int v) {
    if (l->len == l->cap) { l->cap = l->cap ? 2 * l->cap : 4; l->a = realloc(l->a, l->cap * sizeof(int)); }
    l->a[l->len++] = v;
}

static RedQueue red_queue(int n, int mode) {
    return (RedQueue){{malloc(n * sizeof(int)), 0, n}, 0, mode, mode == RED_STACK ? NULL : calloc(n, 1)};
}

// Start a FIFO with every item, in the given permutation or in index order.
static void red_seed(RedQueue *q, const int *order) {
    int n = q->items.cap;
    q->head = 0; q->items.len = n; memset(q->queued, 1, n);
    if (order) memcpy(q->items.a, order, n * sizeof(int));
    else order_init(q->items.a, n, NULL);
}

static inline int red_slot(const RedQueue *q, int offset) {
    if (q->mode != RED_FIFO) return q->items.len - 1 - offset;
    size_t i = (size_t)q->head + offset, n = q->items.cap;
    return i < n ? i : i - n;
}
static inline int red_peek(const RedQueue *q, int offset) { return q->items.a[red_slot(q, offset)]; }

static inline void red_push(RedQueue *q, int v) {
    if (q->queued && q->queued[v]) return;
    if (q->queued) q->queued[v] = 1;
    RedList *l = &q->items;
    if (q->mode == RED_FIFO && q->head) l->a[red_slot(q, l->len++)] = v;
    else red_append(l, v);
}

static inline int red_pop(RedQueue *q) {
    int v = red_peek(q, 0);
    q->items.len--;
    if (q->mode == RED_FIFO) {
        q->head++;
        if (!q->items.len || q->head == q->items.cap) q->head = 0;
    }
    if (q->queued) q->queued[v] = 0;
    return v;
}

// A budget refusal leaves the unread suffix in the queue, including the refused item.
static inline void red_drain(void *state, RedQueue *q, RedRule rule, int (*ready)(void *)) {
    while (q->items.len && (!ready || ready(state))) rule(state, red_pop(q));
}

static void red_reset(RedQueue *q) { while (q->items.len) red_pop(q); }
static void red_free(RedQueue *q) { free(q->items.a); free(q->queued); }

static void red_fixpoint(void *state, RedQueue *q, RedRule rule, RedPass pass, int limit) {
    for (int round = 0; !limit || round < limit; round++) {
        red_drain(state, q, rule, NULL);
        if (!pass || !pass(state, round)) break;
    }
    red_free(q);
}

// A view of directed rows, either CSR or separate lists with the same edge numbering.
// Restrict vertices by mark, and arcs by a skip mask or positive residual capacity.
typedef struct {
    const int *off, *adj, *mark;
    const RedList *rows;
    const char *skip;
    const int64_t *cap;
    int live, skip_empty_roots;
    void *ctx;
    int (*stop)(void *, uint64_t);
    int (*label)(void *, const int *, int);
} SccGraph;

// Iterative Tarjan in row order. The first n of the 5n scratch entries retain discovery
// numbers (zero if unseen). Components close in reverse topological order. Return -1 on expiry.
static inline int red_scc(int n, SccGraph g, int *comp, int *idx) {
    int *low = idx + n, *stack = low + n, *call = stack + n, *it = call + n;
    int next = 0, sp = 0, nc = 0;
    uint64_t steps = 0;
    memset(idx, 0, (size_t)n * sizeof(int));
    for (int r = 0; r < n; r++) {
        if (idx[r] || (g.mark && g.mark[r] != g.live)) continue;
        if (g.skip_empty_roots && g.off[r] == g.off[r + 1]) continue;
        int depth = 1;
        call[0] = r;
        while (depth) {
            if (g.stop && g.stop(g.ctx, steps++)) return -1;
            int v = call[depth - 1];
            if (!idx[v]) {
                idx[v] = low[v] = ++next;
                it[v] = g.off[v]; stack[sp++] = v; comp[v] = -1;
            }
            if (it[v] < g.off[v + 1]) {
                int e = it[v]++;
                if ((g.skip && g.skip[e]) || (g.cap && g.cap[e] <= 0)) continue;
                int w = g.rows ? g.rows[v].a[e - g.off[v]] : g.adj[e];
                if (g.mark && g.mark[w] != g.live) continue;
                if (!idx[w]) call[depth++] = w;
                else if (comp[w] < 0 && idx[w] < low[v]) low[v] = idx[w];
                continue;
            }
            depth--;
            if (depth && low[v] < low[call[depth - 1]]) low[call[depth - 1]] = low[v];
            if (low[v] != idx[v]) continue;
            int end = sp;
            do sp--; while (stack[sp] != v);
            int label = g.label ? g.label(g.ctx, stack + sp, end - sp) : nc;
            for (int i = sp; i < end; i++) comp[stack[i]] = label;
            nc++;
        }
    }
    return nc;
}

// Undirected DFS on the selected vertices, using parent links to unwind. Removing a parent
// cuts off each child subtree reaching no higher. The root is a cut only with two or more children.
typedef struct { int *disc, *low, *par, *pre, *sub, *sum, *big; char *cut; } LowLink;
#define LOW_LINK(name, Offset, Mark) \
static inline long name(const Offset *off, const int *adj, const Mark *in, int live, Offset *it, \
                        const int *v, int n, int root, LowLink d, int *reached) { \
    long work = 0; int t = 0, children = 0; \
    for (int i = 0; i < n; i++) { d.disc[v[i]] = -1; if (d.cut) d.cut[v[i]] = 0; } \
    d.par[root] = -1; \
    for (int u = root; u >= 0;) { \
        int p = d.par[u]; \
        if (d.disc[u] < 0) { \
            if (d.pre) d.pre[t] = u; \
            if (d.sub) d.sub[u] = 1; \
            if (d.sum) d.sum[u] = d.big[u] = 0; \
            d.disc[u] = d.low[u] = t++; it[u] = off[u]; \
        } \
        if (it[u] < off[u + 1]) { \
            int w = adj[it[u]++]; \
            if (in[w] != live) continue; \
            if (d.disc[w] < 0) { children += u == root; d.par[w] = u; u = w; } \
            else if (w != p && d.disc[w] < d.low[u]) d.low[u] = d.disc[w]; \
            continue; \
        } \
        work += off[u + 1] - off[u]; \
        if (p < 0) break; \
        if (d.sub) d.sub[p] += d.sub[u]; \
        if (d.low[u] < d.low[p]) d.low[p] = d.low[u]; \
        if (d.low[u] >= d.disc[p]) { \
            if (d.cut) d.cut[p] = 1; \
            if (d.sum) { d.sum[p] += d.sub[u]; if (d.sub[u] > d.big[p]) d.big[p] = d.sub[u]; } \
        } \
        u = p; \
    } \
    if (d.cut) d.cut[root] = children > 1; \
    if (reached) *reached = t; \
    return work; \
}
LOW_LINK(red_low32, int, int)
LOW_LINK(red_low64, int64_t, char)
#undef LOW_LINK

// Each rule stores just the ids needed to undo a change. A trailing length lets the same log hold variable
// sized records. Replay is read-only so more than one solution of the kernel can be lifted.
typedef struct { int *a; size_t len, cap; } RedUndo;

static int *red_record(RedUndo *u, int n) {
    size_t start = u->len;
    u->len += (size_t)n + 1;
    if (u->len > u->cap) { u->cap = 2 * u->len + 32; u->a = realloc(u->a, u->cap * sizeof(int)); }
    u->a[u->len - 1] = n;
    return u->a + start;
}

// Variable-size witnesses need the payload length during restoration.
static inline const int *red_take(RedUndo *u, int *n) {
    *n = u->a[u->len - 1];
    u->len -= (size_t)*n + 1;
    return u->a + u->len;
}

// Pop a copy to edit the last record without consuming it.
static inline int *red_last(RedUndo u) {
    int n;
    red_take(&u, &n);
    return u.a + u.len;
}

// A failed restoration leaves that record at the top for the next slice.
static inline int red_unwind(RedUndo *u, void *solution, void (*restore)(void *, const int *), const int *failed) {
    while (u->len) {
        RedUndo next = *u;
        int n;
        restore(solution, red_take(&next, &n));
        if (failed && *failed) return 0;
        u->len = next.len;
    }
    return 1;
}
static void red_lift(const RedUndo *u, void *solution, void (*restore)(void *, const int *)) {
    RedUndo copy = *u;
    red_unwind(&copy, solution, restore, NULL);
}

// Reversible labels. Record the edge and its predecessor at update time so a witness remains
// valid across subsequent updates. Each id counts whole records in this uniform log.
typedef struct { RedUndo log; int *last; int64_t *value; } RedPaths;
enum { RED_EDGE, RED_PREV, RED_TO, RED_OLD, RED_VALUE, RED_STRIDE = RED_VALUE + sizeof(int64_t) / sizeof(int) + 1 };
static inline const int *red_path(const RedPaths *r, int id) { return r->log.a + (size_t)id * RED_STRIDE; }
static inline void red_extend(RedPaths *r, int src, int dst, int edge, int64_t value) {
    int id = r->log.len / RED_STRIDE;
    int *p = red_record(&r->log, RED_STRIDE - 1);
    p[RED_EDGE] = edge; p[RED_PREV] = r->last[src]; p[RED_TO] = dst; p[RED_OLD] = r->last[dst];
    memcpy(p + RED_VALUE, r->value + dst, sizeof(value));
    r->last[dst] = id; r->value[dst] = value;
}
static void red_restore_path(void *ctx, const int *p) {
    RedPaths *r = ctx;
    r->last[p[RED_TO]] = p[RED_OLD];
    memcpy(r->value + p[RED_TO], p + RED_VALUE, sizeof(int64_t));
}
static inline void red_rewind(RedPaths *r, size_t mark) {
    if (mark == r->log.len) return;
    RedUndo suffix = {.a = r->log.a + mark, .len = r->log.len - mark};
    red_lift(&suffix, r, red_restore_path);
    r->log.len = mark;
}
static inline void red_explain(const RedPaths *r, int id, void *ctx, void (*emit)(void *, int)) {
    while (id >= 0) { const int *p = red_path(r, id); emit(ctx, p[RED_EDGE]); id = p[RED_PREV]; }
}

// Scatter backwards from row ends to preserve input order and leave row starts in off.
// Edges normally contribute consecutive arcs. Split order puts all forward arcs before
// all reverse arcs, with the optional permutation for gathering per-arc data.
typedef struct {
    const uint8_t *keep;
    int *id, *slot;
    const int64_t *weight;
    int64_t *cost;
    int split, *order;
} CsrData;

#define CSR_ROWS(name, T) \
static inline void name(int n, T m, const int *u, const int *v, T *off, int *adj, CsrData d) { \
    memset(off, 0, ((size_t)n + 1) * sizeof *off); \
    for (T e = 0; e < m; e++) if (!d.keep || d.keep[e]) { off[u[e]]++; off[v[e]]++; } \
    for (int i = 0; i < n; i++) off[i + 1] += off[i]; \
    for (int64_t i = 2L * m; i-- > 0;) { \
        int rev = d.split ? i >= m : i & 1; \
        T e = d.split ? i - rev * m : i / 2; \
        if (d.keep && !d.keep[e]) continue; \
        T k = --off[rev ? v[e] : u[e]]; \
        adj[k] = rev ? u[e] : v[e]; \
        if (d.id) d.id[k] = e; \
        if (d.slot) d.slot[i] = k; \
        if (d.cost) d.cost[k] = d.weight[e]; \
        if (d.order) d.order[k] = i; \
    } \
}
CSR_ROWS(csr32, int)
CSR_ROWS(csr64, int64_t)
#undef CSR_ROWS

static void csr_new(int n, int m, const int *u, const int *v, int **off, int **adj, CsrData d) {
    *off = malloc(((size_t)n + 1) * sizeof(int)); *adj = malloc((2L * m + 1) * sizeof(int));
    csr32(n, m, u, v, *off, *adj, d);
}

void uhps_csr_split(int n, int m, const int *u, const int *v, int *off, int *adj, int *order) {
    csr32(n, m, u, v, off, adj, (CsrData){.split = 1, .order = order});
}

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
    if (pairs && n <= 30000) {
        g.words = (n + 63) / 64; g.bits = calloc((size_t)n * g.words, sizeof(uint64_t));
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

static inline void red_packed(int *set, int *pos, int *size, int v, int d) {
    if (d > 0) { pos[v] = *size; set[(*size)++] = v; }
    else {
        int p = pos[v], last = set[--*size];
        set[p] = last; pos[last] = p; pos[v] = -1;
    }
}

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
            if (!fits(ctx, (int64_t)ns * k)) return -1;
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
            if (!fits(ctx, g->n)) return -1;
            for (int v = 0; v < g->n; v++) if (g->pos[v] < 0) g->cand[n++] = v;
            *g->work += g->n;
            return n;
        }
    }
    for (int i = 0; i < ns; i++) {
        int v = s[i];
        if (fits && !fits(ctx, red_deg(g, v))) return -1;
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
    } else if (!nq) return;
    g->count = 0;
    for (int i = 0; i < n; i++) {
        int v = g->live[i];
        if (d[v] < 0) continue;
        g->live[g->count++] = v;
        if (minimum && d[v] < *minimum) *minimum = d[v];
    }
}

// Threshold peeling. A deletion lowers each surviving neighbour's bound by its weight (unit by default).
// Peel when the resulting bound is at most the cutoff.
typedef struct {
    const int64_t *off, *weight;
    const int *adj;
    int64_t *bound, cutoff;
    int *keep;
    RedQueue q;
} RedCore;

static void red_peel(void *state, int v) {
    RedCore *s = state;
    s->keep[v] = 0;
    int64_t loss = s->weight ? s->weight[v] : 1;
    for (int64_t i = s->off[v]; i < s->off[v + 1]; i++) {
        int u = s->adj[i];
        if (s->keep[u] && (s->bound[u] -= loss) <= s->cutoff) red_push(&s->q, u);
    }
}

static void red_core(int n, const int64_t *off, const int *adj, const int64_t *weight,
                     int64_t *bound, int64_t cutoff, int *keep) {
    RedCore s = {off, weight, adj, bound, cutoff, keep, red_queue(n, RED_FIFO)};
    for (int v = 0; v < n; v++) if (keep[v] && bound[v] <= cutoff) red_push(&s.q, v);
    red_fixpoint(&s, &s.q, red_peel, NULL, 0);
}

// Minimum-degree peeling on a simple graph. Linked buckets break ties by last insertion.
static int *red_degree_scratch(int n) { return malloc((4L * n + 1) * sizeof(int)); }
static inline void red_bucket_push(int *head, int *nx, int *pv, int d, int v) {
    nx[v] = head[d]; pv[v] = -1;
    if (head[d] >= 0) pv[head[d]] = v;
    head[d] = v;
}

// Save the first suffix within budget, stopping there for a positive floor. Core-only
// orders use packed buckets initialized in vertex order (Batagelj and Zaversnik).
// Ties determine greedy starts. Suffix edge counts always require the true degree.
typedef struct { const int64_t *budget; int *order, *set, floor, size, *cores; } RedSuffix;

static int red_degeneracy(int n, const int *off, const int64_t *wide, const int *adj, int *scratch, RedSuffix *s) {
    int *d = scratch, *nx = d + n, *pv = nx + n, *head = pv + n, cur = 0, core = 0;
    int64_t m = (wide ? wide[n] : off[n]) / 2;
    int *packed = s && s->cores && !s->budget ? s->order : NULL;
    for (int i = 0; i <= n; i++) head[i] = packed ? 0 : -1;
    for (int v = 0; v < n; v++) {
        d[v] = wide ? wide[v + 1] - wide[v] : off[v + 1] - off[v];
        if (packed) head[d[v]]++; else red_bucket_push(head, nx, pv, d[v], v);
    }
    if (packed) {
        for (int i = 1; i <= n; i++) head[i] += head[i - 1];
        for (int v = n; v-- > 0;) packed[pv[v] = --head[d[v]]] = v;
    }
    for (int i = 0; i < n; i++) {
        int64_t left = n - i;
        if (s && left < s->floor) break;
        if (s && s->budget && !s->size && left * (left - 1) / 2 - m <= s->budget[left]) {
            for (int v = 0; v < n; v++) if (d[v] >= 0) s->set[s->size++] = v;
            if (s->floor) break;
        }
        int v;
        if (packed) v = packed[i];
        else {
            while (head[cur] < 0) cur++;
            v = head[cur];
            head[cur] = nx[v]; if (nx[v] >= 0) pv[nx[v]] = -1;
            if (s && s->order) s->order[i] = v;
        }
        if (d[v] > core) core = d[v];
        if (s && s->cores) s->cores[v] = core;
        m -= d[v]; d[v] = -1;
        int64_t q = wide ? wide[v] : off[v], end = wide ? wide[v + 1] : off[v + 1];
        for (; q < end; q++) {
            int u = adj[q]; if (d[u] < 0) continue;
            if (packed) {
                if (d[u] <= core) continue;
                int j = pv[u], k = head[d[u]]++, w = packed[k];
                packed[pv[w] = j] = w; packed[pv[u] = k] = u;
                d[u]--;
                continue;
            }
            if (pv[u] >= 0) nx[pv[u]] = nx[u]; else head[d[u]] = nx[u];
            if (nx[u] >= 0) pv[nx[u]] = pv[u];
            red_bucket_push(head, nx, pv, --d[u], u);
            if (d[u] < cur) cur = d[u];
        }
    }
    return core;
}

// Identical nonempty rows of sorted CSR (closed neighbourhoods for critical cliques, open for crossing
// minimisation). Compare every hit exactly. The class map lifts labels directly and also groups an order.
typedef struct {
    const int64_t *off;
    const int *adj;
    int *head, *next, *cls, n, k;
} RedTwins;

static void red_twin(void *state, int v) {
    RedTwins *s = state;
    const int64_t *off = s->off;
    int64_t d = off[v + 1] - off[v];
    if (!d) { s->cls[v] = -1; return; }
    uint64_t h = 0;
    for (int64_t i = off[v]; i < off[v + 1]; i++) h = h * 0x9e3779b97f4a7c15ULL + s->adj[i] + 1;
    int b = h % s->n;
    for (int u = s->head[b]; u >= 0; u = s->next[u])
        if (off[u + 1] - off[u] == d && !memcmp(s->adj + off[u], s->adj + off[v], d * sizeof(int))) {
            s->cls[v] = s->cls[u]; return;
        }
    s->next[v] = s->head[b]; s->head[b] = v; s->cls[v] = s->k++;
}

int uhps_twins(int n, const int64_t *off, const int *adj, int *cls) {
    RedTwins s = {off, adj, malloc(n * sizeof(int)), malloc(n * sizeof(int)), cls, n, 0};
    RedQueue q = red_queue(n, RED_STACK);
    for (int v = n - 1; v >= 0; v--) { s.head[v] = -1; red_push(&q, v); }
    red_fixpoint(&s, &q, red_twin, NULL, 0);
    free(s.head); free(s.next);
    return s.k;
}

// A clique prefix can still take at most the sum of its remaining neighbours' weights.
// Keep one continuation per depth. Pushing it before the child tries inclusion first.
typedef struct { uint64_t chosen, left; double sum, room; } RedPrefix;
typedef struct {
    RedQueue q; int budget;
    double w[64]; uint64_t adj[64], mask;
    RedPrefix path[65]; Choice best;
} RedClique;

static void red_extend_clique(void *state, int depth) {
    RedClique *c = state;
    RedPrefix *p = c->path + depth;
    if (p->sum + p->room <= -c->best.cost + 1e-9) return;
    if (--c->budget <= 0) { c->q.items.len = 0; return; }
    int v = __builtin_ctzll(p->left);
    p->left &= p->left - 1; p->room -= c->w[v];
    if (p->left) red_push(&c->q, depth);
    RedPrefix *child = p + 1;
    *child = (RedPrefix){p->chosen | (1ULL << v), p->left & c->adj[v], p->sum + c->w[v], 0};
    if (choice_price(&c->best, v, depth, -child->sum, 0, NULL, 0, NULL)) c->mask = child->chosen;
    for (uint64_t q = child->left; q; q &= q - 1) child->room += c->w[__builtin_ctzll(q)];
    if (child->left) red_push(&c->q, depth + 1);
}

// Separate a conflict clique around a seed in sorted (-weight, vertex) pairs.
// Weights are positive. Common neighbours of out are written after the n pairs
// in lifting order. Only forward edges matter since each prefix grows in order.
static inline int red_clique(void *ctx, int (*meet)(void *, int, int), int (*common)(void *, int, double *),
                             double *order, int n, int seed, int budget, double target, int *out, int64_t *work) {
    RedClique c = {.q = red_queue(64, RED_STACK), .budget = budget};
    int nb[64], k = 0, root = (int)order[2 * seed + 1];
    for (int i = 0; i < n && k < 64; i++) {
        int v = (int)order[2 * i + 1];
        if (v == root || !meet(ctx, root, v)) continue;
        nb[k] = v; c.w[k] = -order[2 * i];
        c.path[0].room += c.w[k]; c.path[0].left |= 1ULL << k; k++;
    }
    for (int i = 0; i < k; i++) for (int j = i + 1; j < k; j++)
        if (meet(ctx, nb[i], nb[j])) c.adj[i] |= 1ULL << j;
    *work += 16 * (int64_t)(n + k * k);
    if (k) red_push(&c.q, 0);
    red_fixpoint(&c, &c.q, red_extend_clique, NULL, 0);
    if (-order[2 * seed] - c.best.cost <= target) return 0;
    int size = 1;
    out[0] = root;
    for (uint64_t q = c.mask; q; q &= q - 1) out[size++] = nb[__builtin_ctzll(q)];
    int core = size;
    double *extra = order + 2 * n;
    int count = common(ctx, core, extra);
    for (int t = 0; t < count; t++) {
        int v = (int)extra[2 * t + 1], u = core;
        while (u < size && meet(ctx, v, out[u])) u++;
        if (u == size) out[size++] = v;
    }
    *work += 16 * (int64_t)count * (size - core + 1);
    return size;
}
#endif
