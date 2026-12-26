// Complete one item against the residual assignment. The model streams its feasible
// (value, detail) alternatives in order, without materialising a product of domains.
// The first pass is greedy. Only an empty row opens the next pass (e.g. displace
// conflicting assignments). Failure leaves value = -1 and consumes no resource.
#ifndef UHPS_CHOICE_C
#define UHPS_CHOICE_C
#include "common.c"
#include <math.h>
#include <stdlib.h>

typedef struct {
    int value, detail, pass, ties;
    int *left;                  // optional remaining copies per value
    double cost;
    long key;                   // integral prices must retain all their low bits
} Choice;
#define CHOICE_EMPTY ((Choice){.value = -1, .cost = INFINITY, .key = LONG_MAX})

// The caller stores the winning price, which can exceed a word after ejections.
static inline int choice_key(Choice *c, int value, int detail, __int128 key, __int128 best, uint64_t *rng,
                             int (*draw)(uint64_t *, int)) {
    if (c->left && c->left[value] <= 0) return 0;
    if (c->value < 0 || key < best) c->ties = 1;
    else if (!rng || key != best || draw(rng, ++c->ties)) return 0;
    c->value = value; c->detail = detail;
    return 1;
}

// A signed scan may end the current direction once its price has risen too far.
// The two directions can share one minimum and one reservoir, including the origin.
static inline int choice_step(Choice *c, int value, int detail, long key, long cut, uint64_t *rng) {
    if (cut && c->value >= 0 && key > c->key && (unsigned long)key - (unsigned long)c->key > (unsigned long)cut) return 0;
    if (choice_key(c, value, detail, key, c->key, rng, rng_below)) c->key = key;
    return 1;
}

static inline void choice_rank(Choice *c, int value, int detail, long key) {
    choice_step(c, value, detail, key, 0, NULL);
}

// Stable minimum by price then integral key. A draw on ties changes the selected
// alternative, retaining the price that started the current tolerance band.
static inline int choice_price(Choice *c, int value, int detail, double cost, long key, uint64_t *rng,
                               double eps, int (*draw)(uint64_t *, int)) {
    if ((!eps && cost == INFINITY) || (c->left && c->left[value] <= 0)) return 0;
    if (cost < c->cost - eps || (cost <= c->cost + eps && key < c->key)) { c->cost = cost; c->key = key; c->ties = 1; }
    else if (!rng || !(cost <= c->cost + eps) || key != c->key || draw(rng, ++c->ties)) return 0;
    c->value = value; c->detail = detail;
    return 1;
}
static inline void choice_offer(Choice *c, int value, int detail, double cost, uint64_t *rng) {
    choice_price(c, value, detail, cost, c->key, rng, 0, rng_below);
}

static inline Choice choice_complete(void *ctx, int item, int first, int end,
                                     void (*row)(void *, int, int, Choice *), int *left) {
    Choice c = CHOICE_EMPTY;
    c.left = left;
    for (c.pass = first; c.pass < end; c.pass++) {
        row(ctx, item, c.pass, &c);
        if (c.value < 0) continue;
        if (left) left[c.value]--;
        break;
    }
    return c;
}

// Complete a forest with priced joins (value, detail). Stream edges from a
// sorted queue, or request an outgoing join from the root or the lightest part.
// A requested row may stage a path in scratch and add its mass to its source.
enum { CHOICE_EDGES, CHOICE_ROOT, CHOICE_LIGHT };
typedef struct { int n, *parent, *mass, mode, reverse; double limit, eps, bound; } ChoiceForest;
static inline int choice_connect(ChoiceForest *f, void *ctx, void (*row)(void *, int, int, Choice *)) {
    int *p = f->parent, *m = f->mass;
    for (int i = 0; i < f->n; i++) { p[i] = i; if (f->mode == CHOICE_EDGES) m[i] = 1; }
    double spent = 0;
    for (int left = f->n - 1; left > 0; ) {
        Choice src = CHOICE_EMPTY;
        if (f->mode == CHOICE_ROOT) src.value = 0;
        if (f->mode == CHOICE_LIGHT) for (int i = 0; i < f->n; i++) {
            int j = f->reverse ? f->n - 1 - i : i;
            if (p[j] == j) choice_rank(&src, j, 0, m[j]);
        }
        f->bound = f->limit - spent - f->eps;
        Choice e = choice_complete(ctx, src.value, 0, 1, row, NULL);
        if (e.value < 0) return 0;
        int a = uf_find(p, e.value), b = uf_find(p, e.detail);
        if (a == b) { if (f->mode == CHOICE_EDGES) continue; return 0; }
        spent += e.cost;
        if (f->mode == CHOICE_EDGES) {
            if (spent >= f->limit) return 0;
            if (m[a] <= m[b]) { int t = a; a = b; b = t; }
        } else if (e.cost >= f->bound) return 0;
        p[b] = a; m[a] += m[b]; left--;
    }
    return 1;
}

// Repair a stack of unplaced items. Pass k displaces k items, written by put in
// stack order. Charge a failed direct placement even if no displacement works.
// Restart the stall counters on a new minimum. Close to completion only the
// absolute work limit applies alongside the step limit and deadline.
static inline int choice_chain(void *ctx, int *stack, int n, int passes, int *charge,
                               int *low, int cap, int near, const long *work, long limit, long patience,
                               int (*late)(void), void (*row)(void *, int, int, Choice *),
                               void (*put)(void *, int, Choice, int *), void (*kick)(void *)) {
    *low = n;
    long last = *work;
    for (int stall = 0; n && stall < cap && *work < limit && (*low <= near || *work - last < patience) && !late(); ) {
        int x = stack[--n];
        Choice c = choice_complete(ctx, x, 0, passes, row, NULL);
        if (c.value < 0) stack[n++] = x;
        else { put(ctx, x, c, stack + n); n += c.pass; }
        if (c.pass) { charge[x]++; stall++; kick(ctx); }
        if (n < *low) { *low = n; stall = 0; last = *work; }
    }
    return n;
}

// Vectorised models supply prices by row (infinity excludes an alternative).
typedef struct { const int *off; const double *cost; } ChoiceTable;
static void choice_row(void *ctx, int i, int pass, Choice *c) {
    const ChoiceTable *t = ctx;
    for (int j = t->off[i]; j < t->off[i + 1]; j++) choice_offer(c, j, 0, t->cost[j], NULL);
}
void uhps_choice_rows(int n, const int *off, const double *cost, int *out) {
    ChoiceTable table = {off, cost};
    for (int i = 0; i < n; i++) out[i] = choice_complete(&table, i, 0, 1, choice_row, NULL).value;
}

// Linked choices. Complete one row per possible next value, pricing a predecessor
// by the best prefix ending there plus the transition to the next value.
typedef struct {
    const double *prefix, *edge; long stride; int n;
    void *ctx; double (*price)(void *, int, int);   // on-demand transitions instead of a dense matrix
} ChoiceLinks;
static inline double choice_edge(const ChoiceLinks *p, int i, int j) {
    return p->price ? p->price(p->ctx, i, j) : p->edge[i * p->stride + j];
}
static inline void choice_prior(void *ctx, int j, int pass, Choice *c) {
    const ChoiceLinks *p = ctx;
    // Layers are nonempty. Seed with the first predecessor to keep first ties,
    // including the unreachable case, without testing every cost against infinity.
    c->cost = p->prefix[0] + choice_edge(p, 0, j); c->value = 0;
    for (int i = 1; i < p->n; i++) choice_offer(c, i, 0, p->prefix[i] + choice_edge(p, i, j), NULL);
}
static inline double choice_link(ChoiceLinks *links, int j, int *back) {
    Choice c = choice_complete(links, j, 0, 1, choice_prior, NULL);
    if (back) *back = c.value;
    return c.cost;
}
static inline void choice_layer(const double *cost, long stride, int a, int n, int b, int m,
                                const double *prefix, double *next, int *back) {
    ChoiceLinks links = {prefix, cost + a * stride + b, stride, n};
    for (int j = 0; j < m; j++) next[j] = choice_link(&links, j, back ? back + j : NULL);
}

// A fixed order of distinct items between two copies of state 0. Item x has
// states width*x + [0,width). Optional output by item, scratch width*len.
static inline double choice_path(const double *cost, long stride, int width, const int *order, int len, int *out, int *back) {
    if (!len) return 0.0;
    double f[width], g[width], total;
    f[0] = 0.0;
    int a = 0, last;
    for (int i = 0; i < len; i++) {
        int b = width * order[i];
        choice_layer(cost, stride, a, i ? width : 1, b, width, f, g, out ? back + i * width : NULL);
        for (int j = 0; j < width; j++) f[j] = g[j];
        a = b;
    }
    choice_layer(cost, stride, a, width, 0, 1, f, &total, &last);
    if (out) for (int i = len - 1; i >= 0; i--) {
        out[order[i]] = last;
        last = back[i * width + last];
    }
    return total;
}

double uhps_choice_path(const double *cost, long stride, int width, const int *order, int len, int *out, int *back) {
    return choice_path(cost, stride, width, order, len, out, back);
}

// Learn a cutoff per row from the marks of its winning alternatives. The first
// walk to finish training supplies the initial cutoffs for the others.
typedef struct { long cut, *sample; int n, cap; } ChoiceFilter;
static void choice_fit(ChoiceFilter *f, int n, double q, int64_t *cache, int (*cmp)(const void *, const void *)) {
    for (int i = 0; i < n; i++, f++) {
        if (!cache[n]) {
            int t = (int)(q * f->n);
            if (f->n) qsort(f->sample, f->n, sizeof(long), cmp);
            cache[i] = f->n ? f->sample[t > 0 ? t - 1 : 0] : LONG_MAX;
        }
        f->cut = cache[i];
        free(f->sample); f->sample = NULL;
    }
    cache[n] = 1;
}

typedef struct {
    ChoiceFilter *f; uint64_t *rng; int *order;
    int trained, v, open, stop; long mark;
} ChoiceWalk;

// Draw a row without replacement after the model checks its work limit.
static inline long choice_draw(ChoiceWalk *w, int n, int pass) {
    int q = rng_below(w->rng, n - pass);
    w->v = w->order[q]; w->order[q] = w->order[n - pass - 1];
    return w->trained && !w->open ? w->f[w->v].cut : LONG_MAX;
}

// Embed ChoiceWalk first in the model. Each pass calls choice_draw and ranks
// negative changes, saving the winner's mark. Set stop to discard a partial row.
// Reopen all rows on a gain and verify a new best without filtering.
static inline void choice_descend(ChoiceWalk *w, int n, long *cost, long verify,
                                  void (*row)(void *, int, int, Choice *), void (*apply)(void *, Choice, long)) {
    while (*cost > 0) {
        for (int i = 0; i < n; i++) w->order[i] = i;
        Choice c = choice_complete(w, n, 0, n, row, NULL);
        if (w->stop) return;
        if (c.value < 0) {
            if (w->open || !w->trained || *cost >= verify) return;
            w->open = 1; continue;
        }
        ChoiceFilter *f = &w->f[w->v];
        if (!w->trained) {
            if (f->n == f->cap) {
                f->cap = f->cap ? 2 * f->cap : 64;
                f->sample = realloc(f->sample, sizeof(long) * f->cap);
                if (!f->sample) abort();
            }
            f->sample[f->n++] = w->mark;
        } else if (w->mark > f->cut) f->cut = w->mark;
        *cost += c.key;
        apply(w, c, *cost);
    }
}
#endif
