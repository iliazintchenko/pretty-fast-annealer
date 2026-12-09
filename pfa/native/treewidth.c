// Treewidth by elimination orderings: the state is an order of the vertices; eliminating a vertex makes its remaining
// neighbours a clique, and the width is the largest such neighbourhood. The cost is the decision form (pmsetup's and
// p-center's): with the target one below the best width found, the count of vertices whose neighbourhood at elimination
// exceeds it, then the sum of the excess; a state at count zero is a new best and the target drops. The walk is iterated
// greedy on the order: a kick draws a vertex over the target, steps back a random number of positions, replays the order
// up to there and rebuilds from there by the greedy (min fill over the lowest-degree vertices, the first pick at random
// among them), a window of positions or the whole suffix; the rest keep their relative order. Accepted at a constant temperature
// on the count. The degeneracy is a lower bound: a walk at it stops. The caller's work cap and CPU deadline are read
// before every elimination; a pass past either leaves its uneliminated vertices as one bag. pfa_tw_*().
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "common.c"

typedef struct {
    int n;
    const int *off, *adj;        // the graph, CSR
    int **nb, *dg, *cap;         // the elimination graph: live neighbours of each vertex
    int *mark, st;               // stamps
    int *alive;
    int *bn, *bp, *bh, mind;     // degree buckets: next, previous, heads; the least degree with a vertex (a bound)
    int *cur, *best, *tmp, *clq, *tclq, *inw;
    long cv, cs;                 // cur's count over the target and its excess
    int bw, T, lb;               // the best width, the target, the lower bound
    int C, back;                 // candidates priced per greedy step; the kick's farthest step back
    double win, Tp;              // the share of kicks rebuilding a window (else the suffix); the acceptance's temperature
    uint64_t rng;
    long work, kicks, accepted, improved;
    long wcap;                   // the work cap
    double cpu_end;              // the CPU deadline (process CPU seconds; 0: none)
    int late;                    // past either: every pass ends
} Td;

static void td_bucket_in(Td *W, int v) {
    int d = W->dg[v];
    W->bp[v] = -1; W->bn[v] = W->bh[d];
    if (W->bh[d] >= 0) W->bp[W->bh[d]] = v;
    W->bh[d] = v;
    if (d < W->mind) W->mind = d;
}

static void td_bucket_out(Td *W, int v) {
    if (W->bp[v] >= 0) W->bn[W->bp[v]] = W->bn[v]; else W->bh[W->dg[v]] = W->bn[v];
    if (W->bn[v] >= 0) W->bp[W->bn[v]] = W->bp[v];
}

static void td_push(Td *W, int u, int w) {
    if (W->dg[u] == W->cap[u]) { W->cap[u] = W->cap[u] * 2 + 4; W->nb[u] = realloc(W->nb[u], sizeof(int) * W->cap[u]); }
    W->nb[u][W->dg[u]++] = w;
}

// the elimination graph <- the input graph, every vertex alive; buckets when bk
static void td_reset(Td *W, int bk) {
    int n = W->n;
    for (int v = 0; v < n; v++) {
        int d = W->off[v + 1] - W->off[v];
        if (W->cap[v] < d) { W->cap[v] = d; W->nb[v] = realloc(W->nb[v], sizeof(int) * d); }
        memcpy(W->nb[v], W->adj + W->off[v], sizeof(int) * d);
        W->dg[v] = d; W->alive[v] = 1;
    }
    W->work += n + W->off[n];
    if (!bk) return;
    for (int d = 0; d < n; d++) W->bh[d] = -1;
    W->mind = n;
    for (int v = 0; v < n; v++) td_bucket_in(W, v);
}

// past the work cap or the CPU deadline (CLOCK_PROCESS_CPUTIME_ID, Python's time.process_time)
static int td_late(Td *W) {
    if (W->late) return 1;
    if (W->work >= W->wcap) return W->late = 1;
    if (W->cpu_end == 0) return 0;
    struct timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
    return W->late = t.tv_sec + 1e-9 * t.tv_nsec >= W->cpu_end;
}

// v eliminated: its live neighbours made a clique; returns its degree then
static int td_elim(Td *W, int v, int bk) {
    int d = W->dg[v], *nv = W->nb[v];
    W->alive[v] = 0;
    if (bk) td_bucket_out(W, v);
    for (int i = 0; i < d; i++) {
        int u = nv[i];
        if (bk) td_bucket_out(W, u);
        int *nu = W->nb[u], k = W->dg[u];
        for (int j = 0; j < k; j++) if (nu[j] == v) { nu[j] = nu[--k]; break; }
        W->dg[u] = k;
        W->work += k;
    }
    for (int i = 0; i < d; i++) {
        int u = nv[i];
        int st = ++W->st;
        for (int j = 0; j < W->dg[u]; j++) W->mark[W->nb[u][j]] = st;
        for (int j = 0; j < d; j++) { int w = nv[j]; if (w != u && W->mark[w] != st) td_push(W, u, w); }
        W->work += W->dg[u] + d;
        if (bk) td_bucket_in(W, u);
    }
    return d;
}

// the fill of eliminating u, stopping once over lim
static long td_fill(Td *W, int u, long lim) {
    int d = W->dg[u], *nu = W->nb[u];
    long f = 0;
    for (int i = 0; i < d && f <= lim; i++) {
        int a = nu[i], st = ++W->st;
        for (int j = 0; j < W->dg[a]; j++) W->mark[W->nb[a][j]] = st;
        for (int j = i + 1; j < d; j++) if (W->mark[nu[j]] != st) f++;
        W->work += W->dg[a] + d - i;
    }
    return f;
}

// the greedy's next vertex: of the C lowest-degree vertices, the least fill, then the least degree, ties at random;
// noise: a random one of them
static int td_pick(Td *W, int noise) {
    while (W->bh[W->mind] < 0) W->mind++;
    int cand[64], c = 0;
    for (int d = W->mind; d < W->n && c < W->C; d++)
        for (int v = W->bh[d]; v >= 0 && c < W->C; v = W->bn[v]) cand[c++] = v;
    if (noise) return cand[rng_below(&W->rng, c)];
    int bv = -1, ties = 0;
    long bf = 0;
    for (int i = 0; i < c; i++) {
        int v = cand[i];
        long f = td_fill(W, v, bv < 0 ? (long)1 << 60 : bf);
        if (bv < 0 || f < bf || (f == bf && W->dg[v] < W->dg[bv])) { bv = v; bf = f; ties = 1; }
        else if (f == bf && W->dg[v] == W->dg[bv] && rng_below(&W->rng, ++ties) == 0) bv = v;
        if (bf == 0 && W->dg[bv] <= W->mind) break;
    }
    return bv;
}

static void td_count(const Td *W, const int *clq, long *v, long *s) {
    *v = 0; *s = 0;
    for (int i = 0; i < W->n; i++) if (clq[i] > W->T) { (*v)++; *s += clq[i] - W->T; }
}

static int td_max(const int *clq, int n) { int m = 0; for (int i = 0; i < n; i++) if (clq[i] > m) m = clq[i]; return m; }

// tmp <- ord[0 .. start) replayed, then `len` greedy positions (the first at random among the candidates when noise),
// then the rest in ord's relative order; tclq the degrees at elimination. Past the budget the vertices still alive follow
// in ord's order as one bag, each counted at their number less one.
static void td_build(Td *W, const int *ord, int start, int len, int noise) {
    int n = W->n, k = 0;
    td_reset(W, 0);
    for (; k < start && !td_late(W); k++) { W->tmp[k] = ord[k]; W->tclq[k] = td_elim(W, ord[k], 0); }
    if (k == start) {
        for (int d = 0; d < n; d++) W->bh[d] = -1;
        W->mind = n;
        for (int v = 0; v < n; v++) if (W->alive[v]) td_bucket_in(W, v);
        int end = start + len < n ? start + len : n;
        for (; k < end && !td_late(W); k++) {
            int v = td_pick(W, noise && k == start);
            W->tmp[k] = v;
            W->tclq[k] = td_elim(W, v, 1);
        }
        for (int i = start; i < n && k < n && !td_late(W); i++) {
            int v = ord[i];
            if (!W->alive[v]) continue;
            W->tmp[k] = v;
            W->tclq[k++] = td_elim(W, v, 0);
        }
    }
    int r = n - k;
    for (int i = 0; i < n && k < n; i++) if (W->alive[ord[i]]) { W->tmp[k] = ord[i]; W->tclq[k++] = r - 1; }
}

static void td_cur(Td *W) {   // cur <- tmp
    memcpy(W->cur, W->tmp, sizeof(int) * W->n);
    memcpy(W->clq, W->tclq, sizeof(int) * W->n);
}

// a new width below the best: recorded, the target dropped below it, cur's count read again
static void td_check(Td *W) {
    int w = td_max(W->clq, W->n);
    if (w < W->bw) {
        W->bw = w; W->improved++;
        memcpy(W->best, W->cur, sizeof(int) * W->n);
        W->T = w - 1;
    }
    td_count(W, W->clq, &W->cv, &W->cs);
}

// the degeneracy: the largest least degree met when removing a least-degree vertex at a time
static int td_degeneracy(Td *W) {
    int n = W->n, lb = 0;
    td_reset(W, 1);
    for (int r = 0; r < n; r++) {
        while (W->bh[W->mind] < 0) W->mind++;
        int v = W->bh[W->mind];
        if (W->mind > lb) lb = W->mind;
        td_bucket_out(W, v);
        W->alive[v] = 0;
        for (int i = W->off[v]; i < W->off[v + 1]; i++) {
            int u = W->adj[i];
            if (!W->alive[u]) continue;
            td_bucket_out(W, u); W->dg[u]--; td_bucket_in(W, u);
        }
    }
    W->work += n + W->off[n];
    return lb;
}

void *pfa_tw_new(int n, const int *off, const int *adj, uint64_t seed, int C, int back, double win, double Tp,
                 double cpu_end, long wcap) {
    Td *W = calloc(1, sizeof(Td));
    W->n = n; W->off = off; W->adj = adj; W->C = C < 1 ? 1 : C > 64 ? 64 : C; W->win = win; W->Tp = Tp;
    W->back = back < 1 ? 1 : back;
    W->cpu_end = cpu_end; W->wcap = wcap;
    W->rng = seed * 2 + 1;
    for (int i = 0; i < 4; i++) rng_next(&W->rng);
    W->nb = calloc(n, sizeof(int *)); W->dg = calloc(n, sizeof(int)); W->cap = calloc(n, sizeof(int));
    W->mark = calloc(n, sizeof(int)); W->alive = calloc(n, sizeof(int));
    W->bn = malloc(sizeof(int) * n); W->bp = malloc(sizeof(int) * n); W->bh = malloc(sizeof(int) * (n + 1));
    W->cur = malloc(sizeof(int) * n); W->best = malloc(sizeof(int) * n); W->tmp = malloc(sizeof(int) * n);
    W->clq = malloc(sizeof(int) * n); W->tclq = malloc(sizeof(int) * n); W->inw = malloc(sizeof(int) * n);
    W->lb = td_degeneracy(W);
    W->T = n;
    W->bw = n + 1;
    for (int i = 0; i < n; i++) W->inw[i] = i;
    rng_shuffle(&W->rng, W->inw, n);
    td_build(W, W->inw, 0, n, 0);
    td_cur(W);
    td_check(W);
    return W;
}

void pfa_tw_free(void *h) {
    Td *W = h;
    for (int v = 0; v < W->n; v++) free(W->nb[v]);
    free(W->nb); free(W->dg); free(W->cap); free(W->mark); free(W->alive); free(W->bn); free(W->bp); free(W->bh);
    free(W->cur); free(W->best); free(W->tmp); free(W->clq); free(W->tclq); free(W->inw);
    free(W);
}

long pfa_tw_work(void *h) { return ((Td *)h)->work; }

// books: kicks, accepted, new bests, work, the lower bound
void pfa_tw_books(void *h, int64_t *out) {
    Td *W = h;
    out[0] = W->kicks; out[1] = W->accepted; out[2] = W->improved; out[3] = W->work; out[4] = W->lb;
}

long pfa_tw_best(void *h, int *out) {
    Td *W = h;
    memcpy(out, W->best, sizeof(int) * W->n);
    return W->bw;
}

// kicks until `left` more counted work, the width at the lower bound or the budget; returns the best width
long pfa_tw_slice(void *h, long left) {
    Td *W = h;
    int n = W->n;
    long until = W->work + (left > 0 ? left : 1);
    while (W->work < until && W->bw > W->lb && !td_late(W)) {
        int p = -1, c = 0;
        for (int i = 0; i < n; i++) if (W->clq[i] > W->T && rng_below(&W->rng, ++c) == 0) p = i;   // a uniform violator
        int b = 1 + rng_below(&W->rng, W->back), start = p - b < 0 ? 0 : p - b;
        int len = rng_unit(&W->rng) < W->win ? 2 * (p - start) + 1 : n - start;
        td_build(W, W->cur, start, len, 1);
        W->kicks++;
        long v, s;
        td_count(W, W->tclq, &v, &s);
        double dv = (double)(v - W->cv) + (double)(s - W->cs) / (n + 1.0);
        if (dv <= 0 || exp(-dv / W->Tp) > rng_unit(&W->rng)) {
            td_cur(W); W->accepted++;
            W->cv = v; W->cs = s;
            if (v == 0) td_check(W);
        }
    }
    return W->bw;
}

// cur <- x when its width w is below the walk's best; returns whether taken
int pfa_tw_take(void *h, const int *x, long w) {
    Td *W = h;
    if (w >= W->bw) return 0;
    td_build(W, x, W->n, 0, 0);
    td_cur(W);
    td_check(W);
    return 1;
}
