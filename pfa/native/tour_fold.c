// Edge assembly between two tours (included by pfa.c): Nagata's EAX in its single-cycle form. The differing edges of
// two tours form a graph in which every city has as many edges of one tour as of the other, and it decomposes into
// AB-cycles, cycles alternating an
// edge of A and an edge of B. Removing a cycle's A-edges from A and adding its B-edges gives a 2-regular graph, a set
// of subtours, merged into one tour by the cheapest 2-exchange between the smallest subtour and any other (the
// exchange's first edge at a candidate pair), repeatedly. Each AB-cycle gives one child, both ways round (B's edges
// into A, A's into B); the shortest child is returned. The AB-cycles are walked by alternating.c from the cities in a
// random order.
#include "alternating.c"

typedef struct {
    int n, K, round_mode;
    const double *x, *y;
    const int *nn;
    int *label, *size, *member, *id;      // subtours: per city its subtour's id; in the order of their least city, each
                                          // one's size, least city and id
    int *adj;                             // 2n, the child under construction
    double best;
    int *best_adj;
    const int *base;                      // the walk's: A's adjacency, and the edges of A not in B and of B not in A
    const PfaEdge *G[2];
} Fold;

static inline void fold_replace(int *adj, int v, int from, int to) { if (adj[2 * v] == from) adj[2 * v] = to; else adj[2 * v + 1] = to; }

// the subtours of adj: returns their number
static int fold_subtours(Fold *F) {
    const int n = F->n;
    for (int v = 0; v < n; v++) F->label[v] = -1;
    int cnt = 0;
    for (int s = 0; s < n; s++) {
        if (F->label[s] >= 0) continue;
        int prev = -1, cur = s, sz = 0;
        F->member[cnt] = s; F->id[cnt] = cnt;
        for (;;) {
            F->label[cur] = cnt; sz++;
            int a = F->adj[2 * cur], b = F->adj[2 * cur + 1], nxt = a != prev ? a : b;
            if (nxt == s || F->label[nxt] >= 0) break;
            prev = cur; cur = nxt;
        }
        F->size[cnt++] = sz;
    }
    return cnt;
}

// merges the subtours of adj into one tour
static int fold_merge(Fold *F) {
    const int K = F->K;
    const double *x = F->x, *y = F->y;
    const int rm = F->round_mode;
    int cnt = fold_subtours(F);
    while (cnt > 1) {
        if (tour_late()) return 0;
        int s = 0;
        for (int i = 1; i < cnt; i++) if (F->size[i] < F->size[s]) s = i;
        const int ls = F->id[s];
        double best = INFINITY;
        int bu = -1, bv = -1, bp = -1, bq = -1;
        int prev = -1, u = F->member[s];
        for (int q = 0; q < F->size[s]; q++) {   // every edge (u, v) of the smallest subtour once, as it is walked
            int a = F->adj[2 * u], b = F->adj[2 * u + 1], v = a != prev ? a : b;
            for (int k = 0; k < K; k++) {
                int p = F->nn[u * K + k];
                if (F->label[p] == ls) continue;
                for (int j = 0; j < 2; j++) {
                    int qq = F->adj[2 * p + j];
                    double base = -tour_dist(x, y, rm, u, v) - tour_dist(x, y, rm, p, qq);
                    double d1 = tour_dist(x, y, rm, u, p) + tour_dist(x, y, rm, v, qq) + base;
                    double d2 = tour_dist(x, y, rm, u, qq) + tour_dist(x, y, rm, v, p) + base;
                    if (d1 < best) { best = d1; bu = u; bv = v; bp = p; bq = qq; }
                    if (d2 < best) { best = d2; bu = u; bv = v; bp = qq; bq = p; }
                }
            }
            prev = u; u = v;
        }
        if (bu < 0) {   // no candidate reaches another subtour: any edge of another subtour
            int other = s == 0 ? 1 : 0;
            bu = F->member[s]; bv = F->adj[2 * bu]; bp = F->member[other]; bq = F->adj[2 * bp];
        }
        // s joins bp's subtour t: its cities take t's id, the earlier of the two places keeps the joined subtour
        int t = 0;
        while (F->id[t] != F->label[bp]) t++;
        for (int q = 0, prev = -1, u = F->member[s]; q < F->size[s]; q++) {
            int a = F->adj[2 * u], b = F->adj[2 * u + 1], v = a != prev ? a : b;
            F->label[u] = F->id[t]; prev = u; u = v;
        }
        const int lo = s < t ? s : t, hi = s < t ? t : s;
        F->size[lo] = F->size[s] + F->size[t]; F->id[lo] = F->id[t];
        for (int i = hi; i + 1 < cnt; i++) { F->size[i] = F->size[i + 1]; F->member[i] = F->member[i + 1]; F->id[i] = F->id[i + 1]; }
        cnt--;
        // remove (bu, bv) and (bp, bq), add (bu, bp) and (bv, bq)
        fold_replace(F->adj, bu, bv, bp); fold_replace(F->adj, bv, bu, bq);
        fold_replace(F->adj, bp, bq, bu); fold_replace(F->adj, bq, bp, bv);
    }
    return 1;
}

// the child of an AB-cycle with A as the base: its A-edges removed, its B-edges added, the subtours merged
static void fold_child(void *ctx, const int *es, int from, int len) {
    Fold *F = ctx;
    if (tour_late()) return;
    const int n = F->n;
    memcpy(F->adj, F->base, sizeof(int) * 2 * n);
    for (int i = from; i < len; i++) if (i % 2 == 0) { PfaEdge E = F->G[0][es[i]]; fold_replace(F->adj, E.a, E.b, -1); fold_replace(F->adj, E.b, E.a, -1); }
    for (int i = from; i < len; i++) if (i % 2 == 1) { PfaEdge E = F->G[1][es[i]]; fold_replace(F->adj, E.a, -1, E.b); fold_replace(F->adj, E.b, -1, E.a); }
    if (!fold_merge(F)) return;
    double L = 0.0;
    for (int z = 0; z < n; z++) L += tour_dist(F->x, F->y, F->round_mode, z, F->adj[2 * z]) + tour_dist(F->x, F->y, F->round_mode, z, F->adj[2 * z + 1]);
    L *= 0.5;
    if (L < F->best) { F->best = L; memcpy(F->best_adj, F->adj, sizeof(int) * 2 * n); }
}

// a, b: two tours as the city at each position; out: the shortest child as the same, when one exists. Returns its
// length, or infinity when the tours share every edge.
double pfa_tour_fold(int n, const double *x, const double *y, int round_mode, int K, const int *nn, const int *a,
                     const int *b, int *out, uint64_t seed) {
    int *adjA = malloc(sizeof(int) * 2 * n), *adjB = malloc(sizeof(int) * 2 * n);
    for (int p = 0; p < n; p++) {
        int pa = a[p == 0 ? n - 1 : p - 1], na_ = a[p + 1 == n ? 0 : p + 1], pb = b[p == 0 ? n - 1 : p - 1], nb_ = b[p + 1 == n ? 0 : p + 1];
        adjA[2 * a[p]] = pa; adjA[2 * a[p] + 1] = na_;
        adjB[2 * b[p]] = pb; adjB[2 * b[p] + 1] = nb_;
    }
    Fold F = {n, K, round_mode, x, y, nn, malloc(sizeof(int) * n), malloc(sizeof(int) * n), malloc(sizeof(int) * n),
              malloc(sizeof(int) * n), malloc(sizeof(int) * 2 * n), INFINITY, malloc(sizeof(int) * 2 * n)};
    PfaEdge *GA = malloc(sizeof(PfaEdge) * n), *GB = malloc(sizeof(PfaEdge) * n);
    int na = 0, nb = 0, *order = malloc(sizeof(int) * n);
    for (int v = 0; v < n; v++)
        for (int j = 0; j < 2; j++) {
            int a_ = adjA[2 * v + j], b_ = adjB[2 * v + j];
            if (v < a_ && a_ != adjB[2 * v] && a_ != adjB[2 * v + 1]) GA[na++] = (PfaEdge){v, a_};
            if (v < b_ && b_ != adjA[2 * v] && b_ != adjA[2 * v + 1]) GB[nb++] = (PfaEdge){v, b_};
        }
    uint64_t rng = seed | 1;
    for (int v = 0; v < n; v++) order[v] = v;
    for (int k = 0; k < 2; k++) {   // B's edges into A, then A's into B
        for (int i = n - 1; i > 0; i--) { int j = (int)((rng_next(&rng) >> 32) % (uint64_t)(i + 1)), t = order[i]; order[i] = order[j]; order[j] = t; }
        F.base = k ? adjB : adjA; F.G[0] = k ? GB : GA; F.G[1] = k ? GA : GB;
        pfa_alternating(n, F.G, (const int[2]){k ? nb : na, k ? na : nb}, order, n, fold_child, &F);
    }
    if (F.best < INFINITY) {
        int prev = -1, cur = 0;
        for (int p = 0; p < n; p++) {
            out[p] = cur;
            int x0 = F.best_adj[2 * cur], x1 = F.best_adj[2 * cur + 1], nxt = x0 != prev ? x0 : x1;
            prev = cur; cur = nxt;
        }
    }
    double best = F.best;
    free(adjA); free(adjB); free(GA); free(GB); free(order); free(F.label); free(F.size); free(F.member); free(F.id); free(F.adj); free(F.best_adj);
    return best;
}
