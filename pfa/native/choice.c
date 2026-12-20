// Complete one item against the residual assignment. The model streams its feasible
// (value, detail) alternatives in order, without materialising a product of domains.
// The first pass is greedy. Only an empty row opens the next pass (e.g. displace
// conflicting assignments). Failure leaves value = -1 and consumes no resource.
#include "common.c"
#include <math.h>

typedef struct {
    int value, detail, pass, ties;
    int *left;                  // optional remaining copies per value
    double cost;
    long key;                   // integral prices must retain all their low bits
} Choice;
#define CHOICE_EMPTY ((Choice){.value = -1, .cost = INFINITY, .key = LONG_MAX})

static inline void choice_rank(Choice *c, int value, int detail, long key) {
    if ((c->value < 0 || key < c->key) && (!c->left || c->left[value] > 0)) {
        c->key = key; c->value = value; c->detail = detail;
    }
}

// Stable minimum, or a uniform draw on ties. The first minimum consumes no draw.
static inline void choice_offer(Choice *c, int value, int detail, double cost, uint64_t *rng) {
    if (c->left && c->left[value] <= 0) return;
    if (cost < c->cost) { c->cost = cost; c->ties = 1; }
    else if (!rng || cost == INFINITY || cost != c->cost || rng_below(rng, ++c->ties)) return;
    c->value = value; c->detail = detail;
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

// Vectorised models supply prices by row (infinity excludes an alternative).
typedef struct { const int *off; const double *cost; } ChoiceTable;
static void choice_row(void *ctx, int i, int pass, Choice *c) {
    const ChoiceTable *t = ctx;
    for (int j = t->off[i]; j < t->off[i + 1]; j++) choice_offer(c, j, 0, t->cost[j], NULL);
}
void pfa_choice_rows(int n, const int *off, const double *cost, int *out) {
    ChoiceTable table = {off, cost};
    for (int i = 0; i < n; i++) out[i] = choice_complete(&table, i, 0, 1, choice_row, NULL).value;
}
