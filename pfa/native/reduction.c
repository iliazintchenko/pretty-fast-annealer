// A local rule consumes a candidate, checks that it is still eligible and schedules affected candidates.
// After the worklist empties a pass may run global rules and request another round (zero limit: no cap).
// Order is part of the rule: FIFO and LIFO suppress duplicates, STACK retains them, including stale entries.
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

static inline void red_push(RedQueue *q, int v) {
    if (q->queued && q->queued[v]) return;
    if (q->queued) q->queued[v] = 1;
    RedList *l = &q->items;
    if (q->mode == RED_FIFO && q->head) l->a[((size_t)q->head + l->len++) % l->cap] = v;
    else red_append(l, v);
}

static inline int red_pop(RedQueue *q) {
    int i = --q->items.len;
    if (q->mode == RED_FIFO) {
        i = q->head++;
        if (!q->items.len || q->head == q->items.cap) q->head = 0;
    }
    int v = q->items.a[i];
    if (q->queued) q->queued[v] = 0;
    return v;
}

// A budget refusal leaves the unread suffix in the queue, including the refused item.
static inline void red_drain(void *state, RedQueue *q, RedRule rule, int (*ready)(void *)) {
    while (q->items.len && (!ready || ready(state))) rule(state, red_pop(q));
}

static void red_free(RedQueue *q) { free(q->items.a); free(q->queued); }

static void red_fixpoint(void *state, RedQueue *q, RedRule rule, RedPass pass, int limit) {
    for (int round = 0; !limit || round < limit; round++) {
        red_drain(state, q, rule, NULL);
        if (!pass || !pass(state, round)) break;
    }
    red_free(q);
}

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

// A failed restoration leaves that record at the top for the next slice.
static inline int red_unwind(RedUndo *u, void *solution, void (*restore)(void *, const int *), const int *failed) {
    while (u->len) {
        size_t i = u->len - u->a[u->len - 1] - 1;
        restore(solution, u->a + i);
        if (failed && *failed) return 0;
        u->len = i;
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

int pfa_twins(int n, const int64_t *off, const int *adj, int *cls) {
    RedTwins s = {off, adj, malloc(n * sizeof(int)), malloc(n * sizeof(int)), cls, n, 0};
    RedQueue q = red_queue(n, RED_STACK);
    for (int v = n - 1; v >= 0; v--) { s.head[v] = -1; red_push(&q, v); }
    red_fixpoint(&s, &q, red_twin, NULL, 0);
    free(s.head); free(s.next);
    return s.k;
}
