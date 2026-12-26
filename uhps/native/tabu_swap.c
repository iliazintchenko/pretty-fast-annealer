// Hard tabu on exchanges. Scan products of endpoint lists in the model's order,
// retaining one winner across blocks. Sparse scans can offer isolated pairs or flips.
#ifndef UHPS_TABU_SWAP_C
#define UHPS_TABU_SWAP_C
#include "common.c"

// A ban can be on the last exchange itself (a, b) or run to a step per return
// attribute. The model chooses whether the stamped step is the last banned or first free.
typedef struct { int64_t *stamp; long step, a, b; } TabuWalk;
static inline int tabu_active(const TabuWalk *w, long i, int inclusive) {
    return inclusive ? w->step <= w->stamp[i] : w->step < w->stamp[i];
}

// Keep integral and floating changes in their own precision, the unused part zero.
typedef struct { int64_t key; double delta; int blocked, record; } TabuPrice;
typedef struct { int a, b, block; long ties; TabuPrice best; } TabuMove;
#define TABU_EMPTY ((TabuMove){.a = -1, .b = -1, .best = {INT64_MAX, INFINITY}})
typedef int (*TabuTie)(void *, int, int, const TabuMove *);

// Only a strict record can override a ban. With no tie rule keep the first minimum.
static inline void tabu_offer(TabuMove *m, int a, int b, int block, TabuPrice p, void *ctx, TabuTie prefer) {
    if (p.key != m->best.key ? p.key > m->best.key : p.delta > m->best.delta) return;
    if (p.blocked && !p.record) return;
    if (p.key < m->best.key || p.delta < m->best.delta) { m->best = p; m->ties = 1; }
    else { m->ties++; if (!prefer || !prefer(ctx, a, b, m)) return; }
    m->a = a; m->b = b; m->block = block;
}

static inline void tabu_scan(TabuMove *m, const int *A, int na, const int *B, int nb, int block,
                             void *ctx, TabuPrice (*price)(void *, int, int), TabuTie prefer) {
    for (int i = 0; i < na; i++) for (int j = 0; j < nb; j++)
        tabu_offer(m, A[i], B[j], block, price(ctx, A[i], B[j]), ctx, prefer);
}

// Stamp the return attributes and advance the walk only after both changes fit.
// Zero tenure stores the step itself. A negative second index denotes a flip.
static inline TabuWalk tabu_commit(TabuWalk w, long a, long b, long ta, long tb) {
    w.stamp[a] = w.step + ta;
    if (b >= 0) w.stamp[b] = w.step + tb;
    return (TabuWalk){w.stamp, w.step + 1, a, b};
}

// Integral prices with SplitMix ties. An optional second distinct price keeps
// its own reservoir, inheriting the entire first one when a new price wins.
static int tabu_draw(void *rng, int a, int b, const TabuMove *m) {
    return split_next(rng) % (uint64_t)m->ties == 0;
}
static inline void tabu_rank(TabuMove *m, TabuMove *second, int a, int b, TabuPrice p, uint64_t *rng) {
    if (second && (!p.blocked || p.record)) {
        if (p.key < m->best.key) *second = *m;
        else if (p.key > m->best.key) m = second;
    }
    tabu_offer(m, a, b, 0, p, rng, tabu_draw);
}
#endif
