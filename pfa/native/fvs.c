// Undirected feedback vertex set: the fewest vertices whose removal leaves a multigraph a forest. pfa_fvs_*().
// Reductions: a self-loop puts its vertex in the set; a vertex of degree at most 1 leaves; one of degree 2 is
// bypassed (its two edges become one edge between its neighbours, a self-loop when they are one vertex); an edge's
// multiplicity is capped at 2.
// The search keeps the vertices outside the set as a forest of rooted trees (a parent pointer each). A move takes a
// vertex v of the set into the forest as the root of a new tree: of its forest neighbours, one per tree (a root found
// by walking up) is kept, re-rooted and hung below v, the others (and any neighbour joined to v by two edges) leave
// for the set. The change of size is their count less one, accepted at a temperature lowered by a factor after each
// stage of moves. A cycle of the walk ends after `fails` stages without a size below the cycle's own smallest, and the
// next starts from an empty forest at the first temperature (SALS's runs, Qin and Zhou 2014, import).
// A decimating walk (bpd) starts each cycle from belief-propagation-guided decimation instead (Zhou 2013, the rules of
// the authors' FVSbpdV01, import): messages of the cavity model at re-weighting X, damped 0.9, are iterated (500
// sweeps or a change of 1e-15 at most, then rounds of 50 sweeps or 1e-7), each round puts 1 % of the active vertices
// of largest empty probability (bins of 0.01) in the set and peels the vertices left with at most one active
// neighbour into the forest; its set (fixed and active vertices) is the walk's best where smaller. The cycle then
// walks from the decimation's forest at the temperature Tb.
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

typedef struct { int *a; int len, cap; } FvVec;

static void fvvec_push(FvVec *v, int x) {
    if (v->len == v->cap) { v->cap = v->cap ? 2 * v->cap : 4; v->a = realloc(v->a, sizeof(int) * v->cap); }
    v->a[v->len++] = x;
}

typedef struct {
    int n;
    FvVec *adj;
    char *alive, *forced, *inq;
    int *cnt, *q, qh, qn;
} FvRed;

static void fvred_push(FvRed *R, int v) {
    if (!R->alive[v] || R->inq[v]) return;
    R->inq[v] = 1; R->q[(R->qh + R->qn++) % R->n] = v;
}

// v's list without dead vertices, each neighbour at most twice; returns whether v holds a self-loop
static int fvred_compact(FvRed *R, int v) {
    FvVec *L = &R->adj[v];
    int k = 0, self = 0;
    for (int i = 0; i < L->len; i++) {
        int w = L->a[i];
        if (!R->alive[w]) continue;
        if (w == v) { self = 1; continue; }
        if (R->cnt[w] < 2) { R->cnt[w]++; L->a[k++] = w; }
    }
    L->len = k;
    for (int i = 0; i < k; i++) R->cnt[L->a[i]] = 0;
    return self;
}

static void fvred_kill(FvRed *R, int v) {
    R->alive[v] = 0;
    for (int i = 0; i < R->adj[v].len; i++) fvred_push(R, R->adj[v].a[i]);
    free(R->adj[v].a);
    memset(&R->adj[v], 0, sizeof(FvVec));
}

static void fvred_examine(FvRed *R, int v) {
    if (!R->alive[v]) return;
    if (fvred_compact(R, v)) { R->forced[v] = 1; fvred_kill(R, v); return; }
    FvVec *L = &R->adj[v];
    if (L->len <= 1) { fvred_kill(R, v); return; }
    if (L->len == 2) {
        int a = L->a[0], b = L->a[1];
        fvvec_push(&R->adj[a], b);   // a == b: a self-loop on a
        if (a != b) fvvec_push(&R->adj[b], a);
        fvred_kill(R, v);
    }
}

// mark[v]: 1 in the set, 0 left out, 2 kept for the search; the kept graph's edges in ou, ov (u < v, a double edge
// twice)
int pfa_fvs_reduce(int n, int m, const int *u, const int *v, int *mark, int *ou, int *ov) {
    FvRed R = {0};
    R.n = n;
    R.adj = calloc(n, sizeof(FvVec));
    R.alive = malloc(n); R.forced = calloc(n, 1); R.inq = calloc(n, 1);
    R.cnt = calloc(n, sizeof(int)); R.q = malloc(sizeof(int) * n);
    memset(R.alive, 1, n);
    for (int i = 0; i < m; i++) { fvvec_push(&R.adj[u[i]], v[i]); if (u[i] != v[i]) fvvec_push(&R.adj[v[i]], u[i]); }
    for (int x = 0; x < n; x++) fvred_push(&R, x);
    while (R.qn) {
        int x = R.q[R.qh];
        R.qh = (R.qh + 1) % R.n; R.qn--; R.inq[x] = 0;
        fvred_examine(&R, x);
    }
    int k = 0;
    for (int x = 0; x < n; x++) {
        mark[x] = R.alive[x] ? 2 : R.forced[x];
        if (R.alive[x]) {
            fvred_compact(&R, x);
            for (int i = 0; i < R.adj[x].len; i++) if (x < R.adj[x].a[i]) { ou[k] = x; ov[k] = R.adj[x].a[i]; k++; }
        }
        free(R.adj[x].a);
    }
    free(R.adj); free(R.alive); free(R.forced); free(R.inq); free(R.cnt); free(R.q);
    return k;
}

// whether the multigraph (edges u, v) without the vertices with removed[v] is a forest
int pfa_fvs_forest(int n, int m, const int *u, const int *v, const int *removed) {
    int *p = malloc(sizeof(int) * n), ok = 1;
    for (int x = 0; x < n; x++) p[x] = x;
    for (int i = 0; i < m && ok; i++) {
        int a = u[i], b = v[i];
        if (removed[a] || removed[b]) continue;
        while (p[a] != a) { p[a] = p[p[a]]; a = p[a]; }
        while (p[b] != b) { p[b] = p[p[b]]; b = p[b]; }
        if (a == b) ok = 0; else p[a] = b;
    }
    free(p);
    return ok;
}

typedef struct {
    int n;
    const int *off, *adj;
    char *in;                 // in the forest
    int *par;                 // a forest vertex's parent, -1 at a root
    int *rem, *ri, nr;        // the set and each one's index in rem, -1 in the forest
    char *bk, *dirty;
    int *dl, nd;
    long bc;
    int *cnt, *rt, *st, sst;  // per move: a neighbour's edges to v, a vertex's root; stamps
    int *path, *out, *keep, *rs;   // scratch
    double T0, T, alpha;
    long stage, in_stage;
    int fails, max_fail, stage_fell, cmin;   // cmin: the cycle's smallest size
    uint64_t rng;
    long work, moves, accepted, restarts;
    WorkLimit limit;
    // decimation: q0, qr the message into entry e's owner from adj[e] (empty, root), rev[e] the entry back
    int bpd, bp_phase, bp_sweeps, nact, nperm, maxfix, minr;
    double *q0, *qr, *pa, *pb, *pl, bpX, bpC, Tb;
    int *rev, *bdeg, *bperm, *bidx, *cand, *csz, *bstk;
    char *bst;                // 0 active, 1 fixed to the set, 2 peeled to the forest
    long decimations;
} Fvs;

static void fv_flip(Fvs *F, int v) { if (!F->dirty[v]) { F->dirty[v] = 1; F->dl[F->nd++] = v; } }

// x's root, the walk stopped at a vertex already rooted in this move
static int fv_root(Fvs *F, int x) {
    int k = 0, r;
    WORK_ADD(F, 1);
    while (F->st[x] != F->sst && F->par[x] >= 0) { WORK_ADD(F, 1); F->path[k++] = x; x = F->par[x]; }
    r = F->st[x] == F->sst ? F->rt[x] : x;
    F->st[x] = F->sst; F->rt[x] = r;
    for (int i = 0; i < k; i++) { F->st[F->path[i]] = F->sst; F->rt[F->path[i]] = r; }
    return r;
}

// v's forest neighbours split into kept (one per tree) and out; returns the out count
static int fv_price(Fvs *F, int v, int *nk) {
    int a = F->off[v], d = F->off[v + 1] - a, no = 0, k = 0;
    WORK_ADD(F, d);
    for (int i = 0; i < d; i++) { int w = F->adj[a + i]; if (F->in[w]) F->cnt[w]++; }
    F->sst++;
    int s = d ? rng_below(&F->rng, d) : 0;
    for (int j = 0; j < d; j++) {
        int w = F->adj[a + (s + j) % d];
        if (!F->in[w] || !F->cnt[w]) continue;
        if (F->cnt[w] >= 2) { F->out[no++] = w; F->cnt[w] = 0; continue; }
        F->cnt[w] = 0;
        int r = fv_root(F, w);
        if (F->rs[r] == F->sst) F->out[no++] = w; else { F->rs[r] = F->sst; F->keep[k++] = w; }
    }
    *nk = k;
    return no;
}

static void fv_leave(Fvs *F, int x) {   // x from the forest to the set; its children become roots
    WORK_ADD(F, F->off[x + 1] - F->off[x]);
    for (int e = F->off[x]; e < F->off[x + 1]; e++) {
        int c = F->adj[e];
        if (F->in[c] && F->par[c] == x) F->par[c] = -1;
    }
    F->in[x] = 0; F->par[x] = -1;
    F->ri[x] = F->nr; F->rem[F->nr++] = x;
    fv_flip(F, x);
}

static void fv_apply(Fvs *F, int v, int no, int nk) {
    for (int i = 0; i < no; i++) fv_leave(F, F->out[i]);
    for (int i = 0; i < nk; i++) {   // re-root the kept neighbour's tree at it, hang it below v
        int prev = v, cur = F->keep[i];
        while (cur >= 0) { WORK_ADD(F, 1); int nx = F->par[cur]; F->par[cur] = prev; prev = cur; cur = nx; }
    }
    int j = F->ri[v], last = F->rem[--F->nr];
    F->rem[j] = last; F->ri[last] = j; F->ri[v] = -1;
    F->in[v] = 1; F->par[v] = -1;
    fv_flip(F, v);
}

static void fv_save(Fvs *F) {
    for (int i = 0; i < F->nd; i++) { int v = F->dl[i]; F->bk[v] = !F->in[v]; F->dirty[v] = 0; }
    F->nd = 0; F->bc = F->nr;
}

// the forest <- the vertices with x[v] == 0, parents by BFS; returns 0 when they hold a cycle
static int fv_load(Fvs *F, const char *x) {
    int n = F->n, *q = F->path, ok = 1;
    for (int v = 0; v < n; v++) { F->in[v] = 0; F->par[v] = -2; }
    for (int r = 0; r < n && ok; r++) {
        if (x[r] || F->par[r] != -2) continue;
        int qn = 0, h = 0;
        F->par[r] = -1; q[qn++] = r;
        while (h < qn && ok) {
            int u = q[h++], skip = 1;   // the edge to the parent read once
            for (int e = F->off[u]; e < F->off[u + 1]; e++) {
                int w = F->adj[e];
                if (x[w]) continue;
                if (w == F->par[u] && skip) { skip = 0; continue; }
                if (F->par[w] != -2) { ok = 0; break; }
                F->par[w] = u; q[qn++] = w;
            }
        }
    }
    F->work += (long)n + F->off[n];
    if (!ok) return 0;
    F->nr = 0;
    for (int v = 0; v < n; v++) {
        if (x[v]) { F->par[v] = -1; F->ri[v] = F->nr; F->rem[F->nr++] = v; } else { F->in[v] = 1; F->ri[v] = -1; }
    }
    for (int i = 0; i < F->nd; i++) F->dirty[F->dl[i]] = 0;
    F->nd = 0;
    return 1;
}

static void bp_init(Fvs *F);
static void bp_start(Fvs *F);

// bpd: a decimating walk (X its re-weighting, Tb its walk's temperature)
void *pfa_fvs_new(int n, const int *off, const int *adj, uint64_t seed, double T0, double alpha, double stage,
                  int max_fail, int bpd, double X, double Tb) {
    Fvs *F = calloc(1, sizeof(Fvs));
    F->n = n; F->off = off; F->adj = adj;
    F->bk = malloc(n); memset(F->bk, 1, n); F->bc = n;
    if (!pfa_cap_fits(n)) return F;
    cap_close(n);
    F->work = n;
    F->in = calloc(n, 1); F->par = malloc(sizeof(int) * n);
    F->rem = malloc(sizeof(int) * n); F->ri = malloc(sizeof(int) * n);
    F->dirty = calloc(n, 1); F->dl = malloc(sizeof(int) * n);
    F->cnt = calloc(n, sizeof(int)); F->rt = malloc(sizeof(int) * n);
    F->st = calloc(n, sizeof(int)); F->rs = calloc(n, sizeof(int));
    F->path = malloc(sizeof(int) * n);
    int dmax = 1;
    F->nr = n;
    for (int v = 0; v < n; v++) {
        F->rem[v] = F->ri[v] = v; F->par[v] = -1;
        if (off[v + 1] - off[v] > dmax) dmax = off[v + 1] - off[v];
    }
    F->out = malloc(sizeof(int) * dmax); F->keep = malloc(sizeof(int) * dmax);
    F->rng = seed * 2 + 1;
    for (int i = 0; i < 4; i++) rng_next(&F->rng);
    F->T0 = F->T = T0; F->alpha = alpha; F->stage = (long)(stage * n) > 1 ? (long)(stage * n) : 1;
    F->max_fail = max_fail; F->cmin = n;
    if (bpd) {
        F->bpd = 1; F->bpX = X; F->bpC = exp(-X); F->Tb = Tb;
        bp_init(F); bp_start(F);
    }
    return F;
}

void pfa_fvs_free(void *h) {
    Fvs *F = h;
    free(F->q0); free(F->qr); free(F->pa); free(F->pb); free(F->pl); free(F->bidx); free(F->rev); free(F->bdeg);
    free(F->bperm); free(F->bst); free(F->bstk); free(F->cand); free(F->csz);
    free(F->in); free(F->par); free(F->rem); free(F->ri); free(F->bk); free(F->dirty); free(F->dl);
    free(F->cnt); free(F->rt); free(F->st); free(F->rs); free(F->path); free(F->out); free(F->keep); free(F);
}

long pfa_fvs_work(void *h) { return ((Fvs *)h)->work; }

// books: moves, accepted, restarts, work, decimations (ended)
void pfa_fvs_books(void *h, int64_t *out) {
    Fvs *F = h;
    out[0] = F->moves; out[1] = F->accepted; out[2] = F->restarts; out[3] = F->work; out[4] = F->decimations;
}

long pfa_fvs_best(void *h, int *out) {
    Fvs *F = h;
    for (int v = 0; v < F->n; v++) out[v] = F->bk[v];
    return F->bc;
}

static void bp_peel(Fvs *F, int v);

static void bp_init(Fvs *F) {   // the decimation's arrays; rev by two counting sorts of the entries on their ends
    int n = F->n, M = F->off[n], dmax = 1;
    for (int v = 0; v < n; v++) if (F->off[v + 1] - F->off[v] > dmax) dmax = F->off[v + 1] - F->off[v];
    F->q0 = malloc(sizeof(double) * (M + 1)); F->qr = malloc(sizeof(double) * (M + 1));
    F->pa = malloc(sizeof(double) * (dmax + 1)); F->pb = malloc(sizeof(double) * (dmax + 1));
    F->pl = malloc(sizeof(double) * (dmax + 1)); F->bidx = malloc(sizeof(int) * (dmax + 1));
    F->rev = malloc(sizeof(int) * (M + 1)); F->bdeg = malloc(sizeof(int) * n); F->bperm = malloc(sizeof(int) * n);
    F->bst = malloc(n); F->bstk = malloc(sizeof(int) * n);
    F->cand = malloc(sizeof(int) * 101 * (n / 100 + 1)); F->csz = malloc(sizeof(int) * 101);
    int *own = malloc(sizeof(int) * (M + 1)), *o1 = malloc(sizeof(int) * (M + 1)), *o2 = malloc(sizeof(int) * (M + 1));
    int *c = calloc(n + 1, sizeof(int));
    for (int v = 0; v < n; v++) for (int e = F->off[v]; e < F->off[v + 1]; e++) own[e] = v;
#define LO(e) (own[e] < F->adj[e] ? own[e] : F->adj[e])
#define HI(e) (own[e] < F->adj[e] ? F->adj[e] : own[e])
    for (int e = 0; e < M; e++) c[LO(e) + 1]++;
    for (int v = 0; v < n; v++) c[v + 1] += c[v];
    for (int e = 0; e < M; e++) o1[c[LO(e)]++] = e;
    memset(c, 0, sizeof(int) * (n + 1));
    for (int e = 0; e < M; e++) c[HI(e) + 1]++;
    for (int v = 0; v < n; v++) c[v + 1] += c[v];
    for (int i = 0; i < M; i++) { int e = o1[i]; o2[c[HI(e)]++] = e; }
    for (int i = 0; i < M;) {   // an edge's entries (two of each end for a double edge) paired in order
        int j = i, a[2], b[2], na = 0, nb = 0;
        while (j < M && LO(o2[j]) == LO(o2[i]) && HI(o2[j]) == HI(o2[i])) {
            int e = o2[j++];
            if (own[e] == LO(e)) a[na++] = e; else b[nb++] = e;
        }
        for (int t = 0; t < na; t++) { F->rev[a[t]] = b[t]; F->rev[b[t]] = a[t]; }
        i = j;
    }
#undef LO
#undef HI
    free(own); free(o1); free(o2); free(c);
    F->work += 4L * M + n;
}

// a new decimation: every vertex active, messages out of v at 1 / (its degree + 2) each, leaves peeled
static void bp_start(Fvs *F) {
    int n = F->n;
    for (int v = 0; v < n; v++) {
        int d = F->off[v + 1] - F->off[v];
        F->bst[v] = 0; F->bdeg[v] = d;
        for (int e = F->off[v]; e < F->off[v + 1]; e++) F->q0[F->rev[e]] = F->qr[F->rev[e]] = 1.0 / (d + 2.0);
        F->bperm[v] = v;
    }
    F->nact = F->nperm = n;
    F->bp_phase = 1; F->bp_sweeps = 0;
    F->work += (long)n + F->off[n];
    for (int v = 0; v < n; v++) if (!F->bst[v] && F->bdeg[v] <= 1) { F->bst[v] = 2; F->nact--; bp_peel(F, v); }
}

static void bp_peel(Fvs *F, int v) {   // v has left the active graph; the vertices left a leaf go to the forest
    int sp = 0;
    F->bstk[sp++] = v;
    while (sp) {
        int x = F->bstk[--sp];
        F->work += F->off[x + 1] - F->off[x];
        for (int e = F->off[x]; e < F->off[x + 1]; e++) {
            int w = F->adj[e];
            if (--F->bdeg[w] <= 1 && !F->bst[w]) { F->bst[w] = 2; F->nact--; F->bstk[sp++] = w; }
        }
    }
}

// pairs over v's active neighbours in order (pa: each empty or a root, pb: one of them neither), scaled by e^pl
static int bp_prefix(Fvs *F, int v) {
    int k = 0;
    F->pa[0] = 1; F->pb[0] = 0; F->pl[0] = 0;
    for (int e = F->off[v]; e < F->off[v + 1]; e++) {
        if (F->bst[F->adj[e]]) continue;
        double r = F->q0[e] + F->qr[e], a = F->pa[k] * r, b = F->pa[k] * (1 - F->q0[e]) + F->pb[k] * r, l = F->pl[k];
        if (a < 1e-150 && b < 1e-150) { a *= 1e150; b *= 1e150; l -= 345.38776394910684; }
        F->bidx[k++] = e;
        F->pa[k] = a; F->pb[k] = b; F->pl[k] = l;
    }
    return k;
}

static inline double bp_empty(double A, double B, double l, double C, double X) {   // C / (A + B + C), A, B by e^l
    double S = A + B;
    if (S <= 0) return 1;
    if (l == 0) return C / (S + C);
    double t = log(S) + l + X;
    return t > 700 ? exp(-t) : 1 / (1 + exp(t));
}

static double bp_update(Fvs *F, int v) {   // v's messages out (each neighbour left out by prefix and suffix pairs)
    int k = bp_prefix(F, v);
    double sa = 1, sb = 0, sl = 0, md = 0;
    WORK_ADD(F, 2 * (F->off[v + 1] - F->off[v]) + 1);
    for (int t = k - 1; t >= 0; t--) {
        int e = F->bidx[t], re = F->rev[e];
        double A = F->pa[t] * sa, B = F->pa[t] * sb + F->pb[t] * sa;
        double q0 = bp_empty(A, B, F->pl[t] + sl, F->bpC, F->bpX), qr = A + B > 0 ? A / (A + B) * (1 - q0) : 0;
        double d0 = q0 - F->q0[re], dr = qr - F->qr[re];
        if (fabs(d0) + fabs(dr) > md) md = fabs(d0) + fabs(dr);
        F->q0[re] += 0.9 * d0; F->qr[re] += 0.9 * dr;
        double r = F->q0[e] + F->qr[e], a = sa * r, b = sa * (1 - F->q0[e]) + sb * r;
        if (a < 1e-150 && b < 1e-150) { a *= 1e150; b *= 1e150; sl -= 345.38776394910684; }
        sa = a; sb = b;
    }
    return md;
}

static int bp_compact(Fvs *F) {   // bperm <- its active vertices
    int na = 0;
    for (int i = 0; i < F->nperm; i++) if (!F->bst[F->bperm[i]]) F->bperm[na++] = F->bperm[i];
    F->work += F->nperm;
    return F->nperm = na;
}

static double bp_sweep(Fvs *F) {   // the active vertices' messages in a random order; the largest change
    double md = 0;
    for (int q = bp_compact(F); q > 0; q--) {
        int i = (int)(q * rng_unit(&F->rng)), v = F->bperm[i];
        F->bperm[i] = F->bperm[q - 1]; F->bperm[q - 1] = v;
        double d = bp_update(F, v);
        if (d > md) md = d;
    }
    return md;
}

static void bp_fix(Fvs *F) {   // 1 % of the active vertices, by bins of empty probability from the top, to the set
    int na = bp_compact(F), seen = 0;
    F->maxfix = F->nact / 100 > 0 ? F->nact / 100 : 1;
    for (int r = 0; r <= 100; r++) F->csz[r] = 0;
    F->minr = 0;
    for (int i = 0; i < na; i++) {
        int v = F->bperm[i], k = bp_prefix(F, v);
        int r = (int)(bp_empty(F->pa[k], F->pb[k], F->pl[k], F->bpC, F->bpX) * 100);
        F->work += F->off[v + 1] - F->off[v];
        if (r >= F->minr) {
            if (F->csz[r] < F->maxfix) F->cand[r * F->maxfix + F->csz[r]++] = v; else F->minr = r;
        }
    }
    for (int r = 100; r >= 0 && seen < F->maxfix && F->nact > 0; r--)
        for (int i = 0; i < F->csz[r] && seen < F->maxfix; i++) {
            int v = F->cand[r * F->maxfix + i];
            seen++;
            if (F->bst[v]) continue;
            F->bst[v] = 1; F->nact--;
            bp_peel(F, v);
        }
}

static void bp_publish(Fvs *F) {   // the decimation's set (fixed and active vertices) as the best where smaller
    long s = 0;
    for (int v = 0; v < F->n; v++) s += F->bst[v] != 2;
    F->work += F->n;
    if (s >= F->bc) return;
    for (int v = 0; v < F->n; v++) F->bk[v] = F->bst[v] != 2;
    F->bc = s;
}

static void bp_finish(Fvs *F) {   // the walk <- the decimation's forest, at Tb
    char *x = (char *)F->bstk;   // n bytes of scratch
    for (int v = 0; v < F->n; v++) x[v] = F->bst[v] != 2;
    fv_load(F, x);   // a forest: each peeled vertex had at most one neighbour left
    for (int v = 0; v < F->n; v++) if (F->bk[v] != !F->in[v]) fv_flip(F, v);
    if (F->nr < F->bc) fv_save(F);
    F->bp_phase = 0; F->decimations++;
    F->T = F->Tb; F->fails = 0; F->in_stage = 0; F->stage_fell = 0; F->cmin = F->nr;
}

static void bp_run(Fvs *F, long until) {   // the decimation's sweeps and rounds until `until` or its end
    while (F->work < until && F->bp_phase) {
        double md = F->nact ? bp_sweep(F) : 0;
        F->bp_sweeps++;
        if (F->bp_phase == 1) {
            if (md <= 1e-15 || F->bp_sweeps >= 500) { F->bp_phase = 2; F->bp_sweeps = 0; }
        } else if (md <= 1e-7 || F->bp_sweeps >= 50) {
            if (F->nact) bp_fix(F);
            F->bp_sweeps = 0;
            bp_publish(F);
            if (!F->nact) bp_finish(F);
        }
    }
}

static void fv_empty(Fvs *F) {   // every vertex to the set
    F->nr = 0;
    for (int v = 0; v < F->n; v++) {
        if (F->in[v]) fv_flip(F, v);
        F->in[v] = 0; F->par[v] = -1; F->ri[v] = F->nr; F->rem[F->nr++] = v;
    }
    F->work += F->n;
}

static void fv_anneal(Fvs *F, long until) {   // until `until`, or a cycle's end in a decimating walk
    while (F->work < until && F->bc > 0) {
        int v = F->rem[rng_below(&F->rng, F->nr)], nk;
        int c = fv_price(F, v, &nk);
        F->moves++;
        if (c <= 1 || (F->T > 0 && exp(-(double)(c - 1) / F->T) > rng_unit(&F->rng))) {
            fv_apply(F, v, c, nk);
            F->accepted++;
            if (F->nr < F->bc) fv_save(F);
            if (F->nr < F->cmin) { F->cmin = F->nr; F->stage_fell = 1; }
        }
        if (++F->in_stage >= F->stage) {
            F->in_stage = 0; F->T *= F->alpha;
            F->fails = F->stage_fell ? 0 : F->fails + 1;
            F->stage_fell = 0;
            if (F->fails >= F->max_fail) {   // the cycle's end: a new decimation, or an empty forest reheated
                F->restarts++;
                if (F->bpd) { bp_start(F); return; }
                fv_empty(F);
                F->T = F->T0; F->fails = 0; F->cmin = F->n + 1;
            }
        }
    }
}

static void fv_walk(Fvs *F, long until) {
    while (F->work < until && F->bc > 0) {
        if (F->bp_phase) bp_run(F, until); else fv_anneal(F, until);
    }
}

// The saved set changes only after a complete move, even if the budget cuts a parent walk short.
long pfa_fvs_slice(void *h, long left) {
    Fvs *F = h;
    long w0 = F->work;
    F->limit.end = cap_open(w0);
    if (setjmp(F->limit.stop)) pfa_cap_refuse();
    else fv_walk(F, w0 + (left > 0 ? left : 1));
    cap_close(F->work - w0);
    return F->bc;
}

// the walk <- x (a set of size s, 1 in it) when s is below the walk's current size; returns whether taken
int pfa_fvs_take(void *h, const int *x, long s) {
    Fvs *F = h;
    if (s >= F->nr) return 0;
    long load = (long)F->n + F->off[F->n];
    if (!pfa_cap_fits(load)) return 0;
    cap_close(load);
    char *c = malloc(F->n);
    for (int v = 0; v < F->n; v++) c[v] = x[v] != 0;
    int ok = fv_load(F, c);
    free(c);
    if (!ok) return 0;
    for (int v = 0; v < F->n; v++) if (F->bk[v] != !F->in[v]) fv_flip(F, v);
    if (F->nr < F->bc) fv_save(F);
    return 1;
}
