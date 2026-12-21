// Ruin and recreate. A batch holds the items pending repair in caller storage. A take
// may also place its item immediately (exchange or relocation), leaving it to be
// released for descent at rebuild. The model owns the partial solution and its cost.
#include "common.c"
#include <string.h>

typedef struct { int *item, n, *site; } Ruin;

// Draw from a shrinking sequence, or with replacement when also drawing destinations.
// n = 0 lets the model pick. A skipped draw counts, a stop preserves the completed prefix.
enum { RUIN_SKIP = -1, RUIN_STOP = -2 };
static inline Ruin ruin_draw(Ruin b, int count, int n, int sites, uint64_t *rng, void *model,
                             int (*take)(void *, int, int)) {
    for (int i = 0; i < count; i++) {
        int x = n ? rng_below(rng, sites ? n : n - b.n) : -1;
        int y = sites ? rng_below(rng, sites) : -1;
        int v = take(model, x, y);
        if (v == RUIN_STOP) break;
        if (v == RUIN_SKIP) continue;
        if (b.site) b.site[b.n] = y;
        b.item[b.n++] = v;
    }
    return b;
}

// Seed and nearest neighbours, optionally continuing breadth first. Rows start at item 1.
static Ruin ruin_near(int *out, int *seen, int seed, int want, const int *nn, int K, int expand) {
    Ruin b = {out, 1};
    out[0] = seed; seen[seed] = 1;
    for (int i = 0; i < (expand ? b.n : 1) && b.n < want; i++)
        for (int j = 0; j < K && b.n < want; j++) {
            int x = nn[(size_t)(out[i] - 1) * K + j];
            if (!seen[x]) { seen[x] = 1; out[b.n++] = x; }
        }
    return b;
}

// Adjacent strings through the seed and its neighbours. find returns the length of
// the next uncut row at or after r (zero if none). With a length limit count strings,
// otherwise count visits. cut handles linked items and the order of removal.
static inline void ruin_strings(int seed, const int *nn, int K, int left, int limit, uint64_t *rng,
                                int (*draw)(uint64_t *, int), void *model,
                                int (*find)(void *, int, int *, int *), void (*cut)(void *, int, int, int)) {
    for (int k = -1; k < K && left; k++) {
        int x = k < 0 ? seed : nn[k], pos, len;
        for (int r = 0; left && (len = find(model, x, &r, &pos)); r++) {
            int max = limit ? limit : left, n = 1 + draw(rng, len < max ? len : max);
            int a = pos - draw(rng, n);
            cut(model, r, a < 0 ? 0 : a > len - n ? len - n : a, n);
            left -= limit ? 1 : n;
        }
    }
}

// Permute a uniformly positioned string, or the whole batch without a start draw.
// Rebuild visits changed items in the resulting order.
static inline Ruin ruin_block(int *a, int n, int width, uint64_t *rng, int (*draw)(uint64_t *, int)) {
    int k = width && width < n ? width : n;
    if (width) a += draw(rng, n - k + 1);
    for (int i = k - 1; i > 0; i--) { int j = draw(rng, i + 1), t = a[i]; a[i] = a[j]; a[j] = t; }
    return (Ruin){a, k};
}
static void ruin_shuffle(int *a, int n, uint64_t *rng) { ruin_block(a, n, 0, rng, rng_mod); }

// Select a prefix by increasing key. Swap out each winner for partial selection
// or shift the intervening items to preserve tie order. Keys follow the items.
static void ruin_rank(int *item, double *key, int n, int count, int stable) {
    for (int i = 0; i < count; i++) {
        int j = i;
        for (int t = i + 1; t < n; t++) if (key[t] < key[j]) j = t;
        if (j == i) continue;
        int x = item[j]; double k = key[j];
        if (stable) {
            memmove(item + i + 1, item + i, sizeof(int) * (j - i));
            memmove(key + i + 1, key + i, sizeof(double) * (j - i));
        } else { item[j] = item[i]; key[j] = key[i]; }
        item[i] = x; key[i] = k;
    }
}

// Regret-k (Ropke and Pisinger). Offer infinity for an unavailable place, omit
// inactive alternatives. Keep the first cheapest site and up to k ascending costs.
#define RUIN_KMAX 8
typedef struct { int k, n, site; double top[RUIN_KMAX]; } RuinCosts;
static inline void ruin_offer(RuinCosts *c, int site, double price) {
    int z = c->n < c->k ? c->n++ : c->k;
    for (; z && c->top[z - 1] > price; z--) if (z < c->k) c->top[z] = c->top[z - 1];
    if (z < c->k) c->top[z] = price;
    if (!z && price < INFINITY) c->site = site;
}

typedef struct { int k, strict; int (*late)(void); void (*offers)(void *, int, RuinCosts *); } Regret;
// Rebuild in order, or retire the item of largest regret by swapping it with the
// last pending item. Strict repair fails on an empty domain or an expired deadline.
static inline int ruin_rebuild(Ruin b, void *model, int (*put)(void *, int, int), const Regret *g) {
    while (g && g->k >= 2 && b.n) {
        if (g->late && g->late()) { if (g->strict) return 0; break; }
        int best = 0, site = -1;
        double high = -1;
        for (int i = 0; i < b.n; i++) {
            RuinCosts c = {.k = g->k < RUIN_KMAX ? g->k : RUIN_KMAX, .site = -1};
            g->offers(model, b.item[i], &c);
            if (g->strict && c.site < 0) return 0;
            double regret = 0;
            for (int z = 1; z < c.n; z++) regret += c.top[z] - c.top[0];
            if (regret > high) { high = regret; best = i; site = c.site; }
        }
        int x = b.item[best];
        if (!put(model, x, site)) return 0;
        b.item[best] = b.item[--b.n]; b.item[b.n] = x;
    }
    for (int i = 0; i < b.n; i++) if (!put(model, b.item[i], b.site ? b.site[i] : -1)) return 0;
    return 1;
}
