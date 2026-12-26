// Population management. The solver owns the states and the random stream. Draw in slot order,
// optionally by binary tournament. A missing parent is -1 (no draws for it).
#include "common.c"
#include "fold_one.c"
#include <math.h>
#include <string.h>

typedef struct { int a, b; } PopPair;
static PopPair pop_parents(uint64_t *rng, int count, int (*draw)(uint64_t *, int), int distinct, const double *score) {
    int p[2] = {-1, -1};
    for (int k = 0; k < 2 && count > k * distinct; k++) do {
        p[k] = draw(rng, count);
        if (score) { int i = draw(rng, count); if (score[i] < score[p[k]]) p[k] = i; }
    } while (k && distinct && p[k] == p[0]);
    return (PopPair){p[0], p[1]};
}

// Recombine by ordered blocks. The first block to offer an item owns it. Keep the
// order within each block, even when the parents overlap. The caller chooses the
// next block from the partial child and repairs the unclaimed items in its own model.
// A null sequence visits items by number. A key restricts a block to [lo, hi).
typedef struct { const int *seq; int len; const int *key; int lo, hi, reverse; } PopBlock;
typedef struct { int n, *order; unsigned char *taken; int size, start; } PopChild;
static PopChild pop_child(int n, int *order, unsigned char *taken) {
    if (n > 0) memset(taken, 0, n);
    return (PopChild){n, order, taken};
}
// Stop at a child size, not a source position. A nonzero start writes a circular order.
static inline void pop_take(PopChild *c, PopBlock b, int stop) {
    for (int i = 0; i < b.len && c->size < stop; i++) {
        int x = b.seq ? b.seq[b.reverse ? b.len - 1 - i : i] : i;
        if ((unsigned)x >= (unsigned)c->n || c->taken[x]) continue;   // skip separators
        if (b.key && (b.key[x] < b.lo || b.key[x] >= b.hi)) continue;
        c->taken[x] = 1;
        int j = c->start + c->size++;
        c->order[j < c->n ? j : j - c->n] = x;
    }
}
// Finish a linear child in repair order. Return the first item needing repair.
static int pop_complete(PopChild *c, const int *order) {
    int kept = c->size;
    pop_take(c, (PopBlock){order, c->n}, c->n);
    return kept;
}
static PopPair pop_cuts(uint64_t *rng, int n) {
    PopPair q = pop_parents(rng, n, rng_mod, 0, NULL);
    return q.a < q.b ? q : (PopPair){q.b, q.a};
}

// Ordered partitions. A block's slot identifies the resource it came from.
// For overlapping selections A has priority. Remap the spans to the child
// while keeping the source sequences for repair.
typedef struct { int nr, *start, *len, *seq, *rof, *slot; double *cost; unsigned char *pick; } PopBlocks;
static int pop_inherit(PopChild *z, PopBlocks *A, PopBlocks *B) {
    int split = 0;
    for (PopBlocks *G = A; G; G = G == A ? B : NULL) {
        for (int r = 0; r < G->nr; r++) {
            int i = z->size;
            if (G->pick[r] == (G == A)) pop_take(z, (PopBlock){G->seq + G->start[r], G->len[r]}, z->n);
            G->start[r] = i; G->len[r] = z->size - i;
        }
        if (G == A) split = z->size;
    }
    return split;
}

// Complete, feasible partitions can also exchange whole connected components.
// Each block links its items. Charge its cost and slot once to the component.
typedef struct { double cost; int count, take; } PopDelta;
typedef struct { PopBlocks *a, *b; PopDelta *delta; uint32_t *stamp; } PopFold;
static void pop_terms(void *ctx, int32_t v, UhpsFold *F) {
    PopFold *x = ctx;
    for (PopBlocks *G = x->a; G; G = G == x->a ? x->b : NULL) {
        int r = G->rof[v], t = G == x->a ? r : x->a->nr + r;
        uhps_fold_term_once(F, G->seq + G->start[r], G->len[r], 0, t, x->stamp + t);
    }
}
static void pop_charge(void *ctx, int64_t t, int32_t root, int32_t u) {
    (void)u;
    PopFold *x = ctx;
    PopDelta *d = x->delta + root;
    if (t < x->a->nr) { d->cost -= x->a->cost[t]; d->count--; }
    else { d->cost += x->b->cost[t - x->a->nr]; d->count++; }
}

// Minimise the loss for releasing at least j slots. Either parent fits,
// so reverting every choice that used extra slots always suffices.
static double pop_release(PopDelta *d, int *roots, int groups, int extra, int *taken) {
    int width = extra + 1;
    unsigned char *undo = calloc(groups, width);
    double *cost = malloc(sizeof(double) * width);
    cost[0] = 0;
    for (int j = 1; j <= extra; j++) cost[j] = INFINITY;
    for (int i = 0; i < groups; i++) {
        PopDelta *g = d + roots[i];
        if (!g->take) g->count = -g->count;
        if (g->count <= 0) continue;
        double loss = g->take ? -g->cost : g->cost;
        for (int j = extra; j > 0; j--) {
            double v = cost[j > g->count ? j - g->count : 0] + loss;
            if (v < cost[j]) { cost[j] = v; undo[i * width + j] = 1; }
        }
    }
    double loss = cost[extra];
    for (int i = groups - 1; i >= 0 && extra > 0; i--) if (undo[i * width + extra]) {
        PopDelta *g = d + roots[i];
        *taken += g->take ? -1 : 1;
        g->take ^= 1;
        extra -= g->count;
    }
    free(undo); free(cost);
    return loss;
}

typedef struct { const int *seq; int len, slot; double cost; } PopSlot;
typedef struct {
    int n, m, directed;
    size_t repair;   // maximum cells for trading savings against the block count
    const int *owner, *begin;   // positional slots have contiguous ranges per owner
    int (*fits)(const void *, const PopSlot *);
} PopResources;

// With named slots reserve all uncontested names before relocating conflicts.
// With positional slots the first claim wins immediately, including replacements.
static int pop_place(const PopResources *p, UhpsFold *F, PopSlot *out) {
    PopFold *x = F->ctx;
    int m = p->m, n = 0;
    const int *owner = p->owner;
    for (PopBlocks *G = x->a; G; G = G == x->a ? x->b : NULL) for (int r = 0; r < G->nr; r++) {
        const int *s = G->seq + G->start[r];
        int take = F->par[*s] != UHPS_FOLD_NONE && x->delta[uhps_fold_root(F, *s)].take;
        if (take == (G == x->b)) out[n++] = (PopSlot){s, G->len[r], G->slot[r], G->cost[r]};
    }
    memset(out + n, 0, (m - n) * sizeof(*out));
    if (!owner) return 1;
    int *at = calloc(m, sizeof(int));
    if (!p->begin) for (int i = 0; i < n; i++) if (!at[out[i].slot]) at[out[i].slot] = i + 1;
    for (int i = 0; i < n; i++) {
        int q = out[i].slot;
        if (at[q] && at[q] != i + 1) {
            int v = owner[q], end = p->begin ? p->begin[v + 1] : m;
            q = p->begin ? p->begin[v] : 0;
            while (q < end && (at[q] || owner[q] != v)) q++;
            if (q == end) { free(at); return 0; }
            out[i].slot = q;
        }
        at[q] = i + 1;
    }
    for (int q = 0; q < m; q++) if (!at[q]) out[n++].slot = q;
    free(at);
    if (p->begin) for (int i = 0; i < m; i++) while (out[i].slot != i) {
        PopSlot b = out[i]; out[i] = out[b.slot]; out[b.slot] = b;
    }
    return 1;
}

// Equal blocks stay with A, including its slot. Only the order within a block
// matters for opening a component. A different slot constrains placement.
static int pop_same(const int *s, const int *t, int len, int directed) {
    if (!memcmp(s, t, sizeof(int) * len)) return 1;
    if (directed) return 0;
    for (int i = 0; i < len; i++) if (s[i] != t[len - 1 - i]) return 0;
    return 1;
}
// Both partitions cover the same n items exactly once. A rejected combination
// returns A's price and zero taken. Otherwise out holds all m slots, including empties.
static double pop_recombine(const PopResources *p, const void *ctx, PopBlocks *A, PopBlocks *B,
                            PopSlot *out, int *taken, int *groups) {
    static const UhpsFoldClass terms = {pop_terms, pop_charge, NULL};
    int n = p->n, nd = 0, count = A->nr;
    int32_t *dv = malloc(sizeof(int32_t) * n);
    double total = 0, won = 0;
    for (int r = 0; r < A->nr; r++) {
        total += A->cost[r];
        const int *s = A->seq + A->start[r];
        int b = B->rof[*s];
        A->pick[r] = A->len[r] != B->len[b] || !pop_same(s, B->seq + B->start[b], A->len[r], p->directed);
    }
    for (int i = 0; i < n; i++) if (A->pick[A->rof[i]]) dv[nd++] = i;
    *taken = *groups = 0;
    if (nd) {
        UhpsFold *F = uhps_fold_new(n);
        PopDelta *d = calloc(n, sizeof(*d));
        PopFold x = {A, B, d, calloc(A->nr + B->nr, sizeof(uint32_t))};
        uhps_fold(F, &terms, &x, dv, nd);
        for (int i = 0; i < nd; i++) {
            int v = dv[i];
            if (F->par[v] != (uint32_t)v) continue;
            dv[(*groups)++] = v;
            if (d[v].cost < -1e-9) {
                d[v].take = 1; (*taken)++; won -= d[v].cost; count += d[v].count;
            }
        }
        if (count > p->m) {
            int extra = count - p->m;
            if ((size_t)*groups * (extra + 1) > p->repair) *taken = 0;
            else if ((won -= pop_release(d, dv, *groups, extra, taken)) <= 1e-9) *taken = 0;
        }
        if (*taken && (!pop_place(p, F, out) || (p->fits && !p->fits(ctx, out)))) *taken = 0;
        uhps_fold_free(F); free(x.stamp); free(d);
    }
    free(dv);
    return *taken ? total - won : total;
}

typedef struct { void *data; size_t width; } PopColumn;
static void *pop_row(PopColumn c, int i) { return (char *)c.data + i * c.width; }

// One exact-cost offer to a ranked pool. An elite is a single slot with selectable tie policy.
static int pop_insert(PopColumn rows, long *cost, int held, int cap, const int *x, long value, int ties) {
    int end = held < cap ? held : cap - 1, i = end;
    if (held == cap && (value > cost[end] || (!ties && value == cost[end]))) return 0;
    while (i && cost[i - 1] > value) i--;
    for (int j = i - 1; j >= 0 && cost[j] == value; j--)
        if (!memcmp(pop_row(rows, j), x, rows.width)) return 0;
    if (i < end) {
        memmove(cost + i + 1, cost + i, (end - i) * sizeof(long));
        memmove(pop_row(rows, i + 1), pop_row(rows, i), (end - i) * rows.width);
    }
    memcpy(pop_row(rows, i), x, rows.width); cost[i] = value;
    return 1;
}
static int pop_keep(int *state, long *cost, const int *x, long value, size_t width, int ties) {
    return pop_insert((PopColumn){state, width}, cost, 1, 1, x, value, ties);
}

// Promote the alternate elite to a random parent, preferring the one too close to it.
// Its old slot loses its price but still participates in the diversity check.
typedef struct {
    PopColumn rows; int scale, threshold, *scratch;
    int (*proximity)(int, int, const int *, const int *, int *);
} PopSimilarity;
static int pop_similar(PopSimilarity p, int i, int j) {
    return p.proximity(p.rows.width / sizeof(int), p.scale, pop_row(p.rows, i), pop_row(p.rows, j), p.scratch) >= p.threshold;
}
static int pop_clustered(PopSimilarity p, int n) {
    for (int i = 1; i < n; i++) if (!pop_similar(p, 0, i)) return 0;
    return 1;
}
static int pop_promote(PopSimilarity p, long *cost, int elite, uint64_t *rng) {
    int i = rng_below(rng, 2);
    if (pop_similar(p, i ^ 1, elite)) i ^= 1;
    memcpy(pop_row(p.rows, i), pop_row(p.rows, elite), p.rows.width);
    cost[i] = cost[elite]; cost[elite] = 1L << 60;
    return i;
}

// Batch survival for stored members or proposed moves. Keep exact integer costs
// for stored rows. A proposal keeps its unperturbed price until materialisation.
typedef struct {
    union { long cost; double key; };
    double price;
    int i, move;
    uint32_t tie;
} PopRank;
static inline int pop_less(PopRank a, PopRank b, int exact) {
    if (exact) return a.cost == b.cost ? a.tie < b.tie : a.cost < b.cost;
    if (a.key != b.key) return a.key < b.key;
    if (a.tie != b.tie) return a.tie < b.tie;
    return a.i != b.i ? a.i < b.i : a.move < b.move;
}
static int pop_rank(const void *a, const void *b) {
    const PopRank *x = a, *y = b;
    return pop_less(*y, *x, 1) - pop_less(*x, *y, 1);
}
static int pop_proposal_cmp(const void *a, const void *b) {
    const PopRank *x = a, *y = b;
    return pop_less(*y, *x, 0) - pop_less(*x, *y, 0);
}
static inline void pop_exchange(PopRank *a, PopRank *b) {
    PopRank t = *a; *a = *b; *b = t;
}
// Partition around the last survivor. Only ordered pools need to sort the survivors.
static inline long pop_limit(PopRank *r, long total, long cap, int exact) {
    long lo = 0, hi = total - 1, keep = total < cap ? total : cap;
    while (total > cap && hi > lo) {
        long mid = lo + (hi - lo) / 2, i = lo, j = hi;
        if (pop_less(r[mid], r[lo], exact)) pop_exchange(r + mid, r + lo);
        if (pop_less(r[hi], r[lo], exact)) pop_exchange(r + hi, r + lo);
        if (pop_less(r[hi], r[mid], exact)) pop_exchange(r + hi, r + mid);
        PopRank pivot = r[mid];
        while (i <= j) {
            while (pop_less(r[i], pivot, exact)) i++;
            while (pop_less(pivot, r[j], exact)) j--;
            if (i <= j) pop_exchange(r + i++, r + j--);
        }
        if (keep - 1 <= j) hi = j; else if (keep - 1 >= i) lo = i; else break;
    }
    if (exact) qsort(r, keep, sizeof(*r), pop_rank);
    return keep;
}
// Deduplicate in tie order, starting at first. The first 'keys' columns
// identify a state at a given cost. Gather all columns in lockstep.
static int pop_survive(int cap, int total, int first, PopColumn cost, PopColumn *fields, int keys, int columns) {
    int keep = 0, size = 4;
    while (size < 2 * total) size *= 2;
    int *tab = calloc(size, sizeof(int));
    PopRank *r = malloc(sizeof(*r) * total);
    for (int t = 0; t < total; t++) {
        int i = (first + t) % total;
        long v = cost.width == sizeof(int) ? ((int *)cost.data)[i] : ((long *)cost.data)[i];
        uint64_t h = 0xCBF29CE484222325ULL ^ v;
        for (int k = 0; k < keys; k++) {   // FNV-1a over integer keys, collisions checked in full
            const int *x = pop_row(fields[k], i);
            for (size_t j = 0; j < fields[k].width / sizeof(int); j++) h = (h ^ (uint32_t)x[j]) * 0x100000001B3ULL;
        }
        int q = (int)(h >> 7) & (size - 1);
        while (tab[q]) {
            PopRank a = r[tab[q] - 1];
            int same = a.cost == v;
            for (int k = 0; k < keys && same; k++)
                same = !memcmp(pop_row(fields[k], a.i), pop_row(fields[k], i), fields[k].width);
            if (same) break;
            q = (q + 1) & (size - 1);
        }
        if (!tab[q]) { r[keep++] = (PopRank){.cost=v, .i=i, .tie=t}; tab[q] = keep; }
    }
    keep = pop_limit(r, keep, cap, 1);
    for (int k = -1; k < columns; k++) {
        PopColumn c = k < 0 ? cost : fields[k], tmp = {malloc(c.width * keep), c.width};
        for (int i = 0; i < keep; i++) memcpy(pop_row(tmp, i), pop_row(c, r[i].i), c.width);
        memcpy(c.data, tmp.data, keep * c.width); free(tmp.data);
    }
    free(tab); free(r);
    return keep;
}

// Count unchanged means cumulatively, retaining the last mean across renewals.
static int pop_renew(const long *cost, int held, double *mean, int *still, int patience) {
    double m = 0;
    for (int i = 0; i < held; i++) m += cost[i];
    m /= held;
    if (fabs(m - *mean) < 1e-6) (*still)++; else *mean = m;
    if (*still <= patience) return 0;
    *still = 0;
    return 1;
}

static int pool_best(int n, const double *cost) {
    int b = 0;
    for (int i = 1; i < n; i++) if (cost[i] < cost[b]) b = i;
    return b;
}

// Grow partial members by one move per generation. Draw noisy ranks for
// all proposals but decode only survivors. Return the cheapest final member.
typedef struct {
    size_t size;
    int depth, maxkids;
    int (*kids)(void *, const void *, int *, double *);
    void (*make)(void *, const void *, int, void *);
} PopGrowth;
static double pop_grow(const PopGrowth *g, void *ctx, const void *root, long cap, double sigma,
                       uint64_t *rng, void *best, long *work) {
    PopColumn cur = {malloc(g->size * cap), g->size}, next = {malloc(g->size * cap), g->size};
    PopRank *r = malloc(sizeof(*r) * cap * g->maxkids);
    int *mv = malloc(sizeof(int) * g->maxkids), held = 1;
    double *price = malloc(sizeof(double) * g->maxkids), *cost = malloc(sizeof(double) * cap);
    memcpy(cur.data, root, g->size); cost[0] = 0;
    for (int d = 0; d < g->depth && held; d++) {
        long n = 0;
        for (int i = 0; i < held; i++) {
            int count = g->kids(ctx, pop_row(cur, i), mv, price);
            for (int k = 0; k < count; k++) {
                uint64_t u = rng_next(rng);
                double z = (double)(u >> 32) + (double)(uint32_t)u - 4294967295.0;
                r[n++] = (PopRank){.key=price[k] + sigma * 2.449489742783178 * z / 4294967296.0,
                                   .price=price[k], .i=i, .move=mv[k], .tie=rng_next(rng) >> 32};
            }
        }
        int kept = pop_limit(r, n, cap, 0);
        for (int j = 0; j < kept; j++) {
            g->make(ctx, pop_row(cur, r[j].i), r[j].move, pop_row(next, j));
            cost[j] = r[j].price;
        }
        *work += held + kept; held = kept;
        PopColumn tmp = cur; cur = next; next = tmp;
    }
    int i = pool_best(held, cost);
    double value = held ? cost[i] : INFINITY;
    if (value < INFINITY) memcpy(best, pop_row(cur, i), g->size);
    free(cur.data); free(next.data); free(r); free(mv); free(price); free(cost);
    return value;
}

// Biased fitness. Rank the newcomer too, protect the cheapest, break ties by slot.
// Sum equal distances in one product to preserve the rounding of the nearest-five mean.
static double pop_near(const double *row, int n, int skip) {
    int close = n > 5 ? 5 : n - 1, taken = 0;
    double s = 0, last = -1;
    while (taken < close) {
        double lo = INFINITY; int k = 0;
        for (int j = 0; j < n; j++) if (j != skip && row[j] > last) {
            if (row[j] < lo) { lo = row[j]; k = 1; } else if (row[j] == lo) k++;
        }
        if (!k) break;   // the rest are NaN: no distance above the last
        if (k > close - taken) k = close - taken;
        s += k * lo; taken += k; last = lo;
    }
    return s / close;
}
static int pop_biased(int n, const double *cost, const double *D) {
    double div[n], high = -INFINITY;
    int best = pool_best(n, cost), worst = -1;
    for (int i = 0; i < n; i++) div[i] = pop_near(D + i * n, n, i);
    for (int i = 0; i < n; i++) if (i != best) {
        int r = 0, d = 0;
        for (int j = 0; j < n; j++) {
            r += cost[j] < cost[i] || (cost[j] == cost[i] && j < i);
            d += div[j] > div[i] || (div[j] == div[i] && j < i);
        }
        double f = (double)r / (n - 1) + (1.0 - 4.0 / n) * d / (n - 1);
        if (f > high) { high = f; worst = i; }
    }
    return worst == n - 1 ? -1 : worst;
}

// A parent contest distinguishes improvements, level offspring and losses.
// The pool requires a strict win against the worst but accepts ties with a neighbour.
int uhps_pop_contest(double parent, double child, double eps) {
    return child < parent - eps ? 1 : child <= parent + eps ? 0 : -1;
}

// A live pool. INFINITY marks vacancies. Reject duplicates even when there is room.
// Without a diversity matrix replace the first worst, or the nearest no better member
// if distances are supplied. The candidate must strictly beat the worst in either case.
static int pop_slot(int n, const double *cost, double value, const double *dist, const double *D) {
    int worst = 0, near = -1;
    for (int i = 0; i < n; i++) {
        if (cost[i] > cost[worst]) worst = i;
        if (!dist || cost[i] == INFINITY) continue;
        if (dist[i] == 0) return -1;
        if (uhps_pop_contest(cost[i], value, 0) >= 0 && (near < 0 || dist[i] < dist[near])) near = i;
    }
    if (!n || cost[worst] == INFINITY) return n ? worst : -1;
    if (!D) return uhps_pop_contest(cost[worst], value, 0) > 0 ? (dist ? near : worst) : -1;
    double all[n + 1];
    memcpy(all, cost, n * sizeof(double)); all[n] = value;
    return pop_biased(n + 1, all, D);
}
int uhps_pop_nearest(int n, const double *cost, double value, const double *dist) {
    return pop_slot(n, cost, value, dist, NULL);
}

typedef struct {
    int cap, held; size_t width; void *rows; double *cost, *ex, *warp;
    int *cnt, *key, dim; double *D;   // optional diversity cache with one extra slot for the newcomer
    void (*encode)(int, int, const int *, int *);
    double (*distance)(int, const int *, const int *);
    double best, *score; int *id; unsigned char *used;   // pre-replacement scores and eligible slots
    int *incumbent; double *minimum;   // optional answer kept independently of the parents
} Population;
static void *pop_member(const Population *p, int i) { return pop_row((PopColumn){p->rows, p->width}, i); }
static const void *pop_parent(const Population *p, const Population *other, int i) {
    if (i < 0) return NULL;
    return i < p->cap ? pop_member(p, i) : pop_member(other, i - p->cap);
}
static int *pop_key(Population *p, int i) { return p->key + (long)p->dim * i; }
static void pop_encode(Population *p, int i, const int *x) {
    p->encode(p->dim, p->width / sizeof(int), x, pop_key(p, i));
}
static Population pop_open(int cap, int n, int *rows, double *cost, int *cnt, int dim,
                           void (*encode)(int, int, const int *, int *), double (*distance)(int, const int *, const int *)) {
    int m = cap + 1;
    Population p = {.cap=cap, .width=n * sizeof(int), .rows=rows, .cost=cost, .cnt=cnt, .dim=dim, .encode=encode,
                    .distance=distance, .key=malloc(sizeof(int) * dim * m), .D=malloc(sizeof(double) * m * m), .used=malloc(cap)};
    for (int i = 0; i < cap; i++) if (cost[i] < INFINITY) {
        p.held++; pop_encode(&p, i, pop_member(&p, i));
        for (int j = 0; j < i; j++) if (cost[j] < INFINITY)
            p.D[j*m+i] = p.D[i*m+j] = distance(dim, pop_key(&p, j), pop_key(&p, i));
    }
    return p;
}
static void pop_close(Population *p) { free(p->key); free(p->D); free(p->score); free(p->id); free(p->used); }

static void pop_put(Population *p, int i, const void *x, double c) {
    memcpy(pop_member(p, i), x, p->width);
    p->held += p->cost[i] == INFINITY; p->cost[i] = c;
    if (p->cnt) p->cnt[2*i] = p->cnt[2*i+1] = 0;
}
static void pop_offer_scored(Population *p, const void *x, double c, double total) {
    if (p->incumbent && total < *p->minimum) {
        memcpy(p->incumbent, x, p->width);
        *p->minimum = total;
    }
    int n = p->cap, m = n + 1;
    double *d = p->D ? p->D + n*m : NULL;
    for (int i = 0; i < n; i++) {
        if (d && fabs(p->cost[i] - c) < 1e-9) return;
        if (!d && p->cost[i] == c && !memcmp(pop_member(p, i), x, p->width)) return;
    }
    if (d) {
        pop_encode(p, n, x);
        for (int i = 0; i < n; i++) if (p->cost[i] < INFINITY)
            p->D[i*m+n] = d[i] = p->distance(p->dim, pop_key(p, n), pop_key(p, i));
    }
    int slot = pop_slot(n, p->cost, c, d, p->D);
    if (slot < 0) return;
    pop_put(p, slot, x, c);
    if (d) {
        memcpy(pop_key(p, slot), pop_key(p, n), sizeof(int) * p->dim);
        for (int i = 0; i < n; i++) if (i != slot && p->cost[i] < INFINITY) p->D[slot*m+i] = p->D[i*m+slot] = d[i];
    }
}

static void pop_offer(Population *p, const void *x, double c) { pop_offer_scored(p, x, c, c); }

static double pop_price(const Population *p, int i, double a, double b) {
    double v = p->cost[i] + a * p->ex[i];
    return p->warp ? v + b * p->warp[i] : v;
}
// The same prices as for the tournament, even if a new penalty is now due.
static void pop_infeasible(Population *p, const Population *primary, const int *x, double c, double ex, double warp, double a, double b) {
    for (int i = 0; i < p->cap; i++)
        if (fabs(p->cost[i] - c) < 1e-9 && p->ex[i] == ex && (!p->warp || p->warp[i] == warp)) return;
    int j = pop_slot(p->cap, primary->score + primary->cap, c + a * ex + (p->warp ? b * warp : 0), NULL, NULL);
    if (j < 0) return;
    pop_put(p, j, x, c); p->ex[j] = ex;
    if (p->warp) p->warp[j] = warp;
}

// Open a restart only to parents once the primary pool has a member. Draw across both
// pools at current prices. Save the initial scores to credit only members still present.
static int pop_start(Population *p, const Population *other, double a, double b, uint64_t *rng, int *j, int *k) {
    int n = p->cap, total = n + (other ? other->cap : 0), count = 0;
    if (!p->score) { p->score = malloc(2 * sizeof(double) * total); p->id = malloc(sizeof(int) * total); }
    double *score = p->score + total;   // compact draw order after the slot-indexed scores
    memset(p->used, 0, n);
    for (int i = 0; i < total; i++) {
        double c = p->score[i] = i < n ? p->cost[i] : pop_price(other, i - n, a, b);
        if (c < INFINITY) { p->id[count] = i; score[count++] = c; }
    }
    p->best = p->cost[pool_best(n, p->cost)];
    PopPair pair = pop_parents(rng, p->held ? count : 0, rng_mod, 1, score);
    *j = pair.a < 0 ? -1 : p->id[pair.a]; *k = pair.b < 0 ? -1 : p->id[pair.b];
    return p->held;
}
static int pop_finish(Population *p, int j, int k) {
    int n = p->cap, fell = p->cost[pool_best(n, p->cost)] < p->best - 1e-9;
    for (int i = 0; i < n; i++) if ((i == j || i == k || p->used[i]) && p->cost[i] == p->score[i]) {
        p->cnt[2*i]++; p->cnt[2*i+1] += fell;
    }
    return fell;
}
