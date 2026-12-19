// Treewidth by elimination orderings: the state is an order of the vertices; eliminating a vertex makes its remaining
// neighbours a clique, and the width is the largest such neighbourhood. The cost is the decision form (pmsetup's and
// p-center's): with the target one below the best width found, the count of vertices whose neighbourhood at elimination
// exceeds it, then the sum of the excess; a state at count zero is a new best and the target drops. The walk is iterated
// greedy on the order: a kick draws a vertex over the target, steps back a random number of positions, replays the order
// up to there and rebuilds from there by the greedy (min fill over the lowest-degree vertices, the first pick at random
// among them), a window of positions or the whole suffix; the rest keep their relative order. Accepted at a constant temperature
// on the count. The degeneracy is a lower bound: a walk at it stops. The caller's work cap and CPU deadline are read
// before every elimination. A cut pass bounds its suffix by one bag and scores a winning order by its elimination tree.
// A kick or region move that would pass the run's end (common.c's cap) is dropped and the slice returns.
// Nested dissection (tdepth.c's separators: minimum vertex cuts between narrow to wide BFS ends, priced by size over the
// drop of the part size^0.5) gives a second start on the whole graph and the region move: from a step before a vertex
// over the target, the elimination graph's ball about that vertex is dissected (separators after their parts, parts of
// at most `leaf` vertices left whole), and its vertices take their old positions in that order, each block (a leaf or a
// separator) by the greedy among its own vertices; kept when the count over the target does not rise. pfa_tw_*().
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
    int *elig, *inb;             // a vertex may enter the buckets; is in them
    Dp *D;                       // nested dissection's separators, on a local graph
    int *loff, *ladj, lcap;      // the local graph (CSR) of a region of the elimination graph
    int *gl, *lg, *lo, *bst, *scr, nr;   // global -> local, local -> global (v in the region when lg[gl[v]] == v, gl[v] < nr),
                                         // the local order, block starts, scratch; the region's size
    double nd;                   // the share of region moves
    int leaf, rmin;              // parts of at most leaf vertices left whole; the region's least size
    long nds, ndacc;             // region moves, kept
    long end;                    // a slice's end in counted work (common.c's cap; LONG_MAX outside a slice)
    int capped;                  // a step refused at end: the call unwinds, charging nothing more
} Td;

// cost more counted work fits under end; a refusal sets capped, and every check after it in the call fails
static inline int tw_fits(Td *W, long cost) {
    if (W->capped) return 0;
    if (cap_fits(W->work, cost, W->end)) return 1;
    W->capped = 1;
    return 0;
}

static void td_bucket_in(Td *W, int v) {
    if (!W->elig[v]) return;
    W->inb[v] = 1;
    int d = W->dg[v];
    W->bp[v] = -1; W->bn[v] = W->bh[d];
    if (W->bh[d] >= 0) W->bp[W->bh[d]] = v;
    W->bh[d] = v;
    if (d < W->mind) W->mind = d;
}

static void td_bucket_out(Td *W, int v) {
    if (!W->inb[v]) return;
    W->inb[v] = 0;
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
        if (d) memcpy(W->nb[v], W->adj + W->off[v], sizeof(int) * d);
        W->dg[v] = d; W->alive[v] = 1; W->elig[v] = 1; W->inb[v] = 0;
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
    return W->late = cpu_now() >= W->cpu_end;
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

// what td_elim(v) counts at most: each neighbour's list read twice, grown by less than v's degree
static int td_elim_fits(Td *W, int v) {
    if (W->end == LONG_MAX && !W->capped) return 1;
    int d = W->dg[v];
    long s = 0;
    for (int i = 0; i < d; i++) s += W->dg[W->nb[v][i]];
    return tw_fits(W, 2 * s + 2L * d * d);
}

// the fill of eliminating u, stopping once over lim (or capped)
static long td_fill(Td *W, int u, long lim) {
    int d = W->dg[u], *nu = W->nb[u];
    long f = 0;
    for (int i = 0; i < d && f <= lim; i++) {
        if (!tw_fits(W, W->dg[nu[i]] + d - i)) return f;
        int a = nu[i], st = ++W->st;
        for (int j = 0; j < W->dg[a]; j++) W->mark[W->nb[a][j]] = st;
        for (int j = i + 1; j < d; j++) if (W->mark[nu[j]] != st) f++;
        W->work += W->dg[a] + d - i;
    }
    return f;
}

// the greedy's next vertex: of the C lowest-degree vertices, the least fill, then the least degree, ties at random;
// noise: a random one of them. -1 when capped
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
        if (W->capped) return -1;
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

// Exact width of cur without materializing fill. In the elimination forest a vertex v is a later neighbour of
// every vertex on the paths from its original earlier neighbours up to (excluding) v. Count their union by
// differences on the tree, using the finished pass's scratch. Two scans of the edges and O(n) space.
static int td_width(Td *W) {
    int n = W->n, *rank = W->lo, *parent = W->bp, *child = W->bh, *next = W->bn;
    int *root = W->scr, *last = W->elig, *degree = W->dg;
    for (int i = 0; i < n; i++) {
        rank[W->cur[i]] = i;
        parent[i] = child[i] = last[i] = -1;
        degree[i] = 0;
    }
    // Each component of the eliminated prefix adjacent to v has its root's first later neighbour at v.
    for (int i = 0; i < n; i++) {
        int v = W->cur[i];
        root[v] = v;
        for (int e = W->off[v]; e < W->off[v + 1]; e++) {
            int u = W->adj[e];
            if (rank[u] >= i) continue;
            int r = uf_find(root, u);
            if (r == v) continue;
            root[r] = parent[r] = v;
            next[r] = child[v]; child[v] = r;
        }
    }
    for (int v = 0; v < n; v++) root[v] = v;
    int width = 0;
    for (int r = 0; r < n; r++) if (parent[r] < 0) {
        int u = r;
        while (u >= 0) {
            if (child[u] >= 0) {
                int c = child[u]; child[u] = next[c]; u = c;
                continue;
            }
            // In postorder the first overlap with v's previous paths is the lowest common ancestor of u
            // and its preceding neighbour. Its finished subtree has already been merged up to that ancestor.
            for (int e = W->off[u]; e < W->off[u + 1]; e++) {
                int v = W->adj[e];
                if (rank[v] <= rank[u]) continue;
                degree[u]++;
                degree[last[v] < 0 ? v : uf_find(root, last[v])]--;
                last[v] = u;
            }
            if (degree[u] > width) width = degree[u];
            int p = parent[u];
            if (p >= 0) { degree[p] += degree[u]; root[u] = p; }
            u = p;
        }
    }
    return width;
}

// tmp <- ord[0 .. start) replayed, then `len` greedy positions (the first at random among the candidates when noise),
// then the rest in ord's relative order; tclq the degrees at elimination. Past the budget the vertices still alive follow
// in ord's order as one bag, each counted at their number less one. Capped: returns, tmp unfinished
static void td_build(Td *W, const int *ord, int start, int len, int noise) {
    int n = W->n, k = 0;
    if (!tw_fits(W, n + W->off[n])) return;
    td_reset(W, 0);
    for (; k < start && !td_late(W); k++) {
        if (!td_elim_fits(W, ord[k])) return;
        W->tmp[k] = ord[k]; W->tclq[k] = td_elim(W, ord[k], 0);
    }
    if (k == start) {
        for (int d = 0; d < n; d++) W->bh[d] = -1;
        for (int v = 0; v < n; v++) W->inb[v] = 0;
        W->mind = n;
        for (int v = 0; v < n; v++) if (W->alive[v]) td_bucket_in(W, v);
        int end = start + len < n ? start + len : n;
        for (; k < end && !td_late(W); k++) {
            int v = td_pick(W, noise && k == start);
            if (W->capped || !td_elim_fits(W, v)) return;
            W->tmp[k] = v;
            W->tclq[k] = td_elim(W, v, 1);
        }
        for (int i = start; i < n && k < n && !td_late(W); i++) {
            int v = ord[i];
            if (!W->alive[v]) continue;
            if (!td_elim_fits(W, v)) return;
            W->tmp[k] = v;
            W->tclq[k++] = td_elim(W, v, 0);
        }
    }
    int r = n - k;
    for (int i = 0; i < n && k < n; i++) if (W->alive[ord[i]]) { W->tmp[k] = ord[i]; W->tclq[k++] = r - 1; }
}

// the local graph's k vertices (W->loff, W->ladj) by nested dissection: lo the elimination order, separators after
// their parts; bst[i] set where a block starts (a part of at most leaf vertices, or a separator). The dissection's
// steps are capped in D's count (W->capped set when one is refused)
static void td_nd(Td *W, int k) {
    Dp *D = W->D;
    D->off = W->loff; D->adj = W->ladj;
    int *buf = W->lo, *job = D->job, nj = 0, *tmp = W->scr;
    long w0 = D->work;
    D->cend = W->end == LONG_MAX ? LONG_MAX : D->work + (W->end - W->work); D->capped = 0;
    for (int i = 0; i < k; i++) { buf[i] = i; W->bst[i] = 0; }
    job[0] = 0; job[1] = k; job[2] = 0; nj = 1;
    while (nj) {
        nj--;
        int s = job[3 * nj], c = job[3 * nj + 1], conn = job[3 * nj + 2], *v = buf + s;
        D->ist++;
        for (int i = 0; i < c; i++) D->in[v[i]] = D->ist;
        if (!conn) {   // split into parts, each a job
            int st0 = D->sst + 1, t = 0;
            for (int i = 0; i < c; i++) {
                int u = v[i];
                if (D->seen[u] >= st0 && D->seen[u] <= D->sst) continue;
                int b = dp_bfs(D, u, -1);
                if (D->capped) break;
                memcpy(tmp + t, D->q, sizeof(int) * b);
                job[3 * nj] = s + t; job[3 * nj + 1] = b; job[3 * nj + 2] = 1; nj++;
                t += b;
            }
            if (D->capped) break;
            memcpy(v, tmp, sizeof(int) * c);
            continue;
        }
        if (c <= W->leaf || td_late(W)) { W->bst[s] = 1; continue; }
        int m = dp_separator(D, v, c);   // written first in v: moved to the end
        if (D->capped) break;
        memcpy(tmp, v, sizeof(int) * m);
        memmove(v, v + m, sizeof(int) * (c - m));
        memcpy(v + c - m, tmp, sizeof(int) * m);
        W->bst[s + c - m] = 1;
        if (c > m) { job[3 * nj] = s; job[3 * nj + 1] = c - m; job[3 * nj + 2] = 0; nj++; }
        W->work += D->work - w0; w0 = D->work;
    }
    W->work += D->work - w0;
    W->capped |= D->capped;
    D->cend = LONG_MAX; D->capped = 0;
}

// tmp <- ord[0 .. start) replayed, then ord's later positions in turn: a vertex outside the region (lg[0 .. k)) as it is,
// a region's position by the greedy among the vertices of the dissection's current block; tclq as td_build's. The
// region's vertices are alive after the replay; W->lo and W->bst hold its dissection. Returns 0, stopping, once a
// vertex's degree at elimination exceeds bound, or capped.
static int td_inr(const Td *W, int v) { int l = W->gl[v]; return l >= 0 && l < W->nr && W->lg[l] == v; }

static int td_place(Td *W, const int *ord, int start, int k, int bound) {
    int n = W->n, q = start, b = 0, left = 0;
    for (int v = 0; v < n; v++) { W->elig[v] = 0; W->inb[v] = 0; }
    for (int d = 0; d < n; d++) W->bh[d] = -1;
    W->mind = n;
    for (int i = start; i < n && !td_late(W); i++) {
        int v = ord[i];
        if (!td_inr(W, v)) {
            if (!td_elim_fits(W, v)) return 0;
            W->tmp[q] = v; if ((W->tclq[q++] = td_elim(W, v, 1)) > bound) return 0;
            continue;
        }
        if (!left) {   // the next block's vertices enter the buckets
            int e = b + 1;
            while (e < k && !W->bst[e]) e++;
            for (int j = b; j < e; j++) { int u = W->lg[W->lo[j]]; W->elig[u] = 1; td_bucket_in(W, u); }
            left = e - b; b = e;
        }
        int u = td_pick(W, 0);
        if (W->capped || !td_elim_fits(W, u)) return 0;
        W->tmp[q] = u;
        if ((W->tclq[q++] = td_elim(W, u, 1)) > bound) return 0;
        left--;
    }
    int r = n - q;
    for (int i = 0; i < n && q < n; i++) if (W->alive[ord[i]]) { W->tmp[q] = ord[i]; W->tclq[q++] = r - 1; }
    return r <= 1 || r - 1 <= bound;
}

// the region: the ball of the elimination graph about x of up to R alive vertices (BFS), as the local graph (cut short
// when capped)
static int td_region(Td *W, int x, int R) {
    int k = 1, h = 0, m = 0;
    W->gl[x] = 0; W->lg[0] = x;
    while (h < k && k < R) {
        int v = W->lg[h++];
        if (!tw_fits(W, W->dg[v])) return k;
        for (int j = 0; j < W->dg[v] && k < R; j++) {
            int u = W->nb[v][j];
            W->nr = k;
            if (td_inr(W, u)) continue;
            W->gl[u] = k; W->lg[k++] = u;
        }
        W->work += W->dg[v];
    }
    W->nr = k;
    W->loff[0] = 0;
    for (int l = 0; l < k; l++) {
        int v = W->lg[l];
        if (!tw_fits(W, W->dg[v])) return k;
        for (int j = 0; j < W->dg[v]; j++) {
            int u = W->nb[v][j];
            if (!td_inr(W, u)) continue;
            if (m == W->lcap) { W->lcap = 2 * W->lcap + 16; W->ladj = realloc(W->ladj, sizeof(int) * W->lcap); }
            W->ladj[m++] = W->gl[u];
        }
        W->loff[l + 1] = m;
        W->work += W->dg[v];
    }
    return k;
}

static void td_cur(Td *W) {   // cur <- tmp
    memcpy(W->cur, W->tmp, sizeof(int) * W->n);
    memcpy(W->clq, W->tclq, sizeof(int) * W->n);
}

// a new width below the best: recorded, the target dropped below it, cur's count read again
static void td_check(Td *W) {
    int w = td_max(W->clq, W->n);
    if (w < W->bw) {
        if (W->late) w = td_width(W);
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

// the region move: ord[0 .. start) replayed, the ball of up to R vertices about x dissected and placed (td_place)
static void td_ndmove(Td *W, const int *ord, int start, int x, int R) {
    if (!tw_fits(W, W->n + W->off[W->n])) return;
    td_reset(W, 0);
    int k = 0;
    for (; k < start && !td_late(W); k++) {
        if (!td_elim_fits(W, ord[k])) return;
        W->tmp[k] = ord[k]; W->tclq[k] = td_elim(W, ord[k], 0);
    }
    if (k < start) { td_build(W, ord, start, 0, 0); return; }   // past the budget: the rest one bag
    int nr = td_region(W, x, R);
    if (W->capped) return;
    td_nd(W, nr);
    if (W->capped) return;
    td_place(W, ord, start, nr, W->n);
}

void *pfa_tw_new(int n, const int *off, const int *adj, uint64_t seed, int C, int back, double win, double Tp,
                 double nd, int leaf, int rmin, double cpu_end, long wcap) {
    Td *W = calloc(1, sizeof(Td));
    W->end = LONG_MAX;
    W->n = n; W->off = off; W->adj = adj; W->C = C < 1 ? 1 : C > 64 ? 64 : C; W->win = win; W->Tp = Tp;
    W->back = back < 1 ? 1 : back;
    W->cpu_end = cpu_end; W->wcap = wcap;
    W->nd = nd; W->leaf = leaf < 1 ? 1 : leaf; W->rmin = rmin < 2 ? 2 : rmin;
    W->rng = seed * 2 + 1;
    for (int i = 0; i < 4; i++) rng_next(&W->rng);
    W->elig = calloc(n, sizeof(int)); W->inb = calloc(n, sizeof(int));
    W->D = dp_open(n, off, adj, seed ^ 0x9e3779b97f4a7c15ull, 1, 0, 0.1, 0.5, 4, 16384);
    W->loff = malloc(sizeof(int) * (n + 1)); W->gl = malloc(sizeof(int) * n); W->lg = malloc(sizeof(int) * n);
    W->lo = malloc(sizeof(int) * n); W->bst = malloc(sizeof(int) * (n + 1)); W->scr = malloc(sizeof(int) * n);
    for (int v = 0; v < n; v++) W->gl[v] = -1;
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
    // the second start: the whole graph by nested dissection, taken when no wider (none past the CPU deadline)
    W->lcap = off[n] > 16 ? off[n] : 16; W->ladj = malloc(sizeof(int) * W->lcap);
    if (W->late || (cpu_end > 0 && cpu_now() >= cpu_end)) return W;
    td_reset(W, 0);
    memcpy(W->loff, off, sizeof(int) * (n + 1)); memcpy(W->ladj, adj, sizeof(int) * off[n]);
    for (int v = 0; v < n; v++) { W->gl[v] = v; W->lg[v] = v; }
    W->nr = n;
    td_nd(W, n);
    if (td_place(W, W->inw, 0, n, td_max(W->clq, n))) { td_cur(W); td_check(W); }   // stopped once wider than the greedy's
    return W;
}

void pfa_tw_free(void *h) {
    Td *W = h;
    for (int v = 0; v < W->n; v++) free(W->nb[v]);
    free(W->nb); free(W->dg); free(W->cap); free(W->mark); free(W->alive); free(W->bn); free(W->bp); free(W->bh);
    free(W->cur); free(W->best); free(W->tmp); free(W->clq); free(W->tclq); free(W->inw);
    free(W->elig); free(W->inb); dp_free(W->D); free(W->loff); free(W->ladj); free(W->gl); free(W->lg); free(W->lo);
    free(W->bst); free(W->scr);
    free(W);
}

long pfa_tw_work(void *h) { return ((Td *)h)->work; }

// books: kicks, accepted, new bests, work, the lower bound, region moves, kept
void pfa_tw_books(void *h, int64_t *out) {
    Td *W = h;
    out[0] = W->kicks; out[1] = W->accepted; out[2] = W->improved; out[3] = W->work; out[4] = W->lb;
    out[5] = W->nds; out[6] = W->ndacc;
}

long pfa_tw_best(void *h, int *out) {
    Td *W = h;
    memcpy(out, W->best, sizeof(int) * W->n);
    return W->bw;
}

// kicks until `left` more counted work, the width at the lower bound or the budget; returns the best width. No step
// past the run's end (common.c's cap): a move that would pass it is dropped and the slice returns
long pfa_tw_slice(void *h, long left) {
    Td *W = h;
    int n = W->n;
    long until = W->work + (left > 0 ? left : 1), w0 = W->work;
    W->end = cap_open(W->work); W->capped = 0;
    while (W->work < until && W->bw > W->lb && !td_late(W)) {
        int p = -1, c = 0;
        for (int i = 0; i < n; i++) if (W->clq[i] > W->T && rng_below(&W->rng, ++c) == 0) p = i;   // a uniform violator
        int b = 1 + rng_below(&W->rng, W->back), start = p - b < 0 ? 0 : p - b;
        if (rng_unit(&W->rng) < W->nd) {   // the region move
            double R = W->rmin * exp(rng_unit(&W->rng) * log((double)(n - start) / W->rmin + 1.0));
            td_ndmove(W, W->cur, start, W->cur[p], R < n - start ? (int)R : n - start);
            if (W->capped) break;
            W->nds++;
            long v, s;
            td_count(W, W->tclq, &v, &s);
            if (v <= W->cv) {
                td_cur(W); W->ndacc++;
                W->cv = v; W->cs = s;
                if (v == 0) td_check(W);
            }
            continue;
        }
        int len = rng_unit(&W->rng) < W->win ? 2 * (p - start) + 1 : n - start;
        td_build(W, W->cur, start, len, 1);
        if (W->capped) break;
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
    cap_close(W->work - w0);
    W->end = LONG_MAX; W->capped = 0;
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
