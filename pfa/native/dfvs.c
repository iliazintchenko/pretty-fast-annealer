// Directed feedback vertex set: the fewest vertices whose removal leaves a directed graph acyclic. pfa_dfvs_*().
// Reductions (Levy and Low, Lin and Jou): a self-loop puts its vertex in the set; a vertex of in- or out-degree 0
// leaves; one of in-degree 1 (out-degree 1) is contracted into its only predecessor (successor); arcs between strongly
// connected components, and arcs on no 2-cycle between the components of the graph without its 2-cycles (PIE), are
// dropped, as are dominated arcs (DOME); a vertex all of whose arcs are on 2-cycles with a clique of 2-cycles leaves,
// its neighbours in (CORE). The search (TRSA's closing walk, an import, below) keeps the other vertices in a
// topological order, a linked list with integer labels, relabelled locally when a gap closes.
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

typedef struct { int *a; int len, cap; } DfVec;

static void dfvec_push(DfVec *v, int x) {
    if (v->len == v->cap) { v->cap = v->cap ? 2 * v->cap : 4; v->a = realloc(v->a, sizeof(int) * v->cap); }
    v->a[v->len++] = x;
}

typedef struct {
    int n;
    DfVec *out, *in;
    char *alive, *forced, *inq;
    int *stamp, st, *q, qh, qn;
    int *stamp2, st2;
    int core;                // CORE on vertices of at most this many neighbours, all on 2-cycles; 0 off
    double end; int tick;    // the deadline in process CPU seconds (0: none), and reads skipped since the last
} DfRed;

static int dfred_late(DfRed *R, int every) {   // past the deadline, read on every `every`-th call (a power of two)
    return R->end > 0 && !(++R->tick & (every - 1)) && cpu_now() >= R->end;
}

static void dfred_push(DfRed *R, int v) {
    if (!R->alive[v] || R->inq[v]) return;
    R->inq[v] = 1; R->q[(R->qh + R->qn++) % R->n] = v;
}

// L without dead vertices, repeats and v itself; returns whether v was in it
static int dfred_compact(DfRed *R, DfVec *L, int v) {
    int k = 0, self = 0;
    R->st++;
    for (int i = 0; i < L->len; i++) {
        int w = L->a[i];
        if (!R->alive[w]) continue;
        if (w == v) { self = 1; continue; }
        if (R->stamp[w] == R->st) continue;
        R->stamp[w] = R->st; L->a[k++] = w;
    }
    L->len = k;
    return self;
}

static void dfred_kill(DfRed *R, int v) {
    R->alive[v] = 0;
    for (int i = 0; i < R->out[v].len; i++) dfred_push(R, R->out[v].a[i]);
    for (int i = 0; i < R->in[v].len; i++) dfred_push(R, R->in[v].a[i]);
    free(R->out[v].a); free(R->in[v].a);
    memset(&R->out[v], 0, sizeof(DfVec)); memset(&R->in[v], 0, sizeof(DfVec));
}

static void dfred_examine(DfRed *R, int v) {
    if (!R->alive[v]) return;
    int s1 = dfred_compact(R, &R->out[v], v), s2 = dfred_compact(R, &R->in[v], v);
    if (s1 || s2) { R->forced[v] = 1; dfred_kill(R, v); return; }
    DfVec *O = &R->out[v], *I = &R->in[v];
    if (!O->len || !I->len) { dfred_kill(R, v); return; }
    if (I->len == 1) {
        int u = I->a[0];
        for (int i = 0; i < O->len; i++) { dfvec_push(&R->out[u], O->a[i]); dfvec_push(&R->in[O->a[i]], u); }
        dfred_push(R, u);
        dfred_kill(R, v);
    } else if (O->len == 1) {
        int w = O->a[0];
        for (int i = 0; i < I->len; i++) { dfvec_push(&R->in[w], I->a[i]); dfvec_push(&R->out[I->a[i]], w); }
        dfred_push(R, w);
        dfred_kill(R, v);
    } else if (O->len == I->len && O->len <= R->core) {   // CORE: every arc on a 2-cycle, the neighbours a 2-cycle clique
        R->st2++;
        for (int i = 0; i < I->len; i++) R->stamp2[I->a[i]] = R->st2;
        for (int i = 0; i < O->len; i++) if (R->stamp2[O->a[i]] != R->st2) return;
        for (int i = 0; i < O->len; i++) {
            int a = O->a[i], c = 0;
            R->st++;
            for (int j = 0; j < R->out[a].len; j++) R->stamp[R->out[a].a[j]] = R->st;
            for (int j = 0; j < R->in[a].len; j++) { int b = R->in[a].a[j]; c += R->alive[b] && R->stamp[b] == R->st && R->stamp2[b] == R->st2; }
            if (c < O->len - 1) return;   // repeats among a's lists only overcount when a is not compacted
        }
        for (int i = 0; i < O->len; i++) {   // exact check, a's lists compacted
            int a = O->a[i], c = 0;
            if (dfred_compact(R, &R->out[a], a) | dfred_compact(R, &R->in[a], a)) { R->forced[a] = 1; dfred_kill(R, a); return; }
            R->st++;
            for (int j = 0; j < R->out[a].len; j++) R->stamp[R->out[a].a[j]] = R->st;
            for (int j = 0; j < R->in[a].len; j++) { int b = R->in[a].a[j]; c += R->stamp[b] == R->st && R->stamp2[b] == R->st2; }
            if (c < O->len - 1) return;
        }
        int d = O->len, *nb = malloc(sizeof(int) * d);
        memcpy(nb, O->a, sizeof(int) * d);
        for (int i = 0; i < d; i++) if (R->alive[nb[i]]) { R->forced[nb[i]] = 1; dfred_kill(R, nb[i]); }
        dfred_kill(R, v);
        free(nb);
    }
}

static void dfvec_drop(DfVec *L, int x) {   // the first x out of L
    for (int i = 0; i < L->len; i++) if (L->a[i] == x) { L->a[i] = L->a[--L->len]; return; }
}

// DOME (Lin and Jou): an arc u -> v on no 2-cycle is dropped when every predecessor of u not on a 2-cycle with u is a
// predecessor of v, or every successor of v not on a 2-cycle with v is a successor of u; one at a time, on the graph
// as it stands, skipping pairs whose lists exceed cap. Returns the arcs dropped (none when past the deadline at the start).
static long dfred_dome(DfRed *R, int cap) {
    int n = R->n;
    if (dfred_late(R, 1)) return 0;
    long dropped = 0;
    for (int v = 0; v < n; v++) if (R->alive[v]) { dfred_compact(R, &R->out[v], v); dfred_compact(R, &R->in[v], v); }
    for (int u = 0; u < n && !dfred_late(R, 1024); u++) {
        if (!R->alive[u] || R->in[u].len + R->out[u].len > cap) continue;
        for (int i = 0; i < R->out[u].len;) {
            int v = R->out[u].a[i];
            if (R->in[v].len + R->out[v].len > cap) { i++; continue; }
            R->st2++;   // B: out[u]
            for (int j = 0; j < R->out[u].len; j++) R->stamp2[R->out[u].a[j]] = R->st2;
            R->st++;    // A: in[v]
            for (int j = 0; j < R->in[v].len; j++) R->stamp[R->in[v].a[j]] = R->st;
            if (R->stamp[u] != R->st) { i++; continue; }
            int pie = 0;
            for (int j = 0; j < R->in[u].len; j++) if (R->in[u].a[j] == v) pie = 1;
            if (pie) { i++; continue; }
            int dom = 1;
            for (int j = 0; j < R->in[u].len && dom; j++) { int x = R->in[u].a[j]; if (R->stamp2[x] != R->st2 && R->stamp[x] != R->st) dom = 0; }
            if (!dom) {
                dom = 1;
                for (int j = 0; j < R->out[v].len && dom; j++) { int y = R->out[v].a[j]; if (R->stamp[y] != R->st && R->stamp2[y] != R->st2) dom = 0; }
            }
            if (dom) { R->out[u].a[i] = R->out[u].a[--R->out[u].len]; dfvec_drop(&R->in[v], u); dropped++; }
            else i++;
        }
    }
    return dropped;
}

static void dfred_run(DfRed *R) {
    while (R->qn && !dfred_late(R, 1024)) {
        int v = R->q[R->qh];
        R->qh = (R->qh + 1) % R->n; R->qn--; R->inq[v] = 0;
        dfred_examine(R, v);
    }
}

// arcs between strongly connected components dropped (pie: of the graph without its 2-cycles, 2-cycle arcs kept);
// returns the arcs dropped (none when the deadline cuts the search of components)
static long dfred_scc(DfRed *R, int pie) {
    int n = R->n;
    if (dfred_late(R, 1)) return 0;
    for (int v = 0; v < n; v++) if (R->alive[v]) { dfred_compact(R, &R->out[v], v); dfred_compact(R, &R->in[v], v); }
    long m = 0;
    int *off = malloc(sizeof(int) * (n + 1));
    for (int v = 0; v < n; v++) { off[v] = (int)m; m += R->out[v].len; }
    off[n] = (int)m;
    char *bi = calloc(m ? m : 1, 1);
    if (pie)
        for (int v = 0; v < n; v++) {
            if (!R->alive[v]) continue;
            R->st++;
            for (int i = 0; i < R->in[v].len; i++) R->stamp[R->in[v].a[i]] = R->st;
            for (int i = 0; i < R->out[v].len; i++) bi[off[v] + i] = R->stamp[R->out[v].a[i]] == R->st;
        }
    int *idx = malloc(sizeof(int) * n), *low = malloc(sizeof(int) * n), *it = malloc(sizeof(int) * n);
    int *stk = malloc(sizeof(int) * n), *call = malloc(sizeof(int) * n), *comp = malloc(sizeof(int) * n);
    char *on = calloc(n, 1);
    for (int v = 0; v < n; v++) idx[v] = -1;
    int cnt = 0, nc = 0, sp = 0, cut = 0;
    for (int s = 0; s < n && !cut; s++) {
        if (!R->alive[s] || idx[s] >= 0) continue;
        int cs = 0;
        idx[s] = low[s] = cnt++; stk[sp++] = s; on[s] = 1; it[s] = 0; call[cs++] = s;
        while (cs && !(cut = dfred_late(R, 1 << 16))) {
            int v = call[cs - 1];
            if (it[v] < R->out[v].len) {
                int e = it[v]++;
                if (bi[off[v] + e]) continue;
                int w = R->out[v].a[e];
                if (idx[w] < 0) { idx[w] = low[w] = cnt++; stk[sp++] = w; on[w] = 1; it[w] = 0; call[cs++] = w; }
                else if (on[w] && idx[w] < low[v]) low[v] = idx[w];
            } else {
                cs--;
                if (low[v] == idx[v]) {
                    int w;
                    do { w = stk[--sp]; on[w] = 0; comp[w] = nc; } while (w != v);
                    nc++;
                }
                if (cs && low[v] < low[call[cs - 1]]) low[call[cs - 1]] = low[v];
            }
        }
    }
    long dropped = 0;
    for (int v = 0; v < n && !cut; v++) {
        if (!R->alive[v]) continue;
        DfVec *O = &R->out[v];
        int k = 0;
        for (int i = 0; i < O->len; i++) {
            int w = O->a[i];
            if (comp[w] == comp[v] || bi[off[v] + i]) O->a[k++] = w; else dropped++;
        }
        O->len = k;
    }
    if (dropped) {   // in-lists rebuilt from the out-lists
        for (int v = 0; v < n; v++) R->in[v].len = 0;
        for (int v = 0; v < n; v++) if (R->alive[v]) for (int i = 0; i < R->out[v].len; i++) dfvec_push(&R->in[R->out[v].a[i]], v);
    }
    free(off); free(bi); free(idx); free(low); free(it); free(stk); free(call); free(comp); free(on);
    return dropped;
}

// the reductions on arcs src[i] -> dst[i]: mark[v] 0 out of the set, 1 in it, 2 left for the search; the arcs left
// among the vertices marked 2 written to osrc, odst (at most m); returns their count. end > 0: the reductions stop at
// that process CPU time, a vertex then left on a loop put in the set
int pfa_dfvs_reduce(int n, int m, const int *src, const int *dst, int core, int dome, double end, int *mark, int *osrc,
                    int *odst) {
    DfRed R = {0};
    R.n = n; R.core = core; R.end = end; R.stamp2 = calloc(n, sizeof(int));
    R.out = calloc(n, sizeof(DfVec)); R.in = calloc(n, sizeof(DfVec));
    R.alive = malloc(n); R.forced = calloc(n, 1); R.inq = calloc(n, 1);
    R.stamp = calloc(n, sizeof(int)); R.q = malloc(sizeof(int) * n);
    memset(R.alive, 1, n);
    for (int i = 0; i < m; i++) { dfvec_push(&R.out[src[i]], dst[i]); dfvec_push(&R.in[dst[i]], src[i]); }
    for (int v = 0; v < n; v++) dfred_push(&R, v);
    for (;;) {
        dfred_run(&R);
        long d = dfred_scc(&R, 0);
        d += dfred_scc(&R, 1);
        if (!d && dome) { d = dfred_dome(&R, dome); if (d) d += dfred_scc(&R, 0) + dfred_scc(&R, 1); }
        if (!d || dfred_late(&R, 1)) break;
        for (int v = 0; v < n; v++) dfred_push(&R, v);
    }
    if (end > 0)   // a vertex the deadline left on a loop (on its own out-list) goes in the set
        for (int v = 0; v < n; v++)
            for (int i = 0; R.alive[v] && i < R.out[v].len; i++)
                if (R.out[v].a[i] == v) { R.forced[v] = 1; R.alive[v] = 0; }
    int k = 0;
    for (int v = 0; v < n; v++) {
        mark[v] = R.alive[v] ? 2 : R.forced[v];
        if (R.alive[v]) {
            dfred_compact(&R, &R.out[v], v);
            for (int i = 0; i < R.out[v].len; i++) { osrc[k] = v; odst[k] = R.out[v].a[i]; k++; }
        }
        free(R.out[v].a); free(R.in[v].a);
    }
    free(R.out); free(R.in); free(R.alive); free(R.forced); free(R.inq); free(R.stamp); free(R.stamp2); free(R.q);
    return k;
}

// whether the graph (CSR) without the vertices with removed[v] is acyclic
int pfa_dfvs_acyclic(int n, const int *off, const int *adj, const int *removed) {
    int *deg = calloc(n, sizeof(int)), *q = malloc(sizeof(int) * (n ? n : 1)), qn = 0, done = 0, kept = 0;
    for (int v = 0; v < n; v++) if (!removed[v]) for (int e = off[v]; e < off[v + 1]; e++) if (!removed[adj[e]]) deg[adj[e]]++;
    for (int v = 0; v < n; v++) if (!removed[v]) { kept++; if (!deg[v]) q[qn++] = v; }
    while (done < qn) {
        int v = q[done++];
        for (int e = off[v]; e < off[v + 1]; e++) { int w = adj[e]; if (!removed[w] && !--deg[w]) q[qn++] = w; }
    }
    free(deg); free(q);
    return qn == kept;
}

#define DF_TOP (1L << 62)

typedef struct {
    int n;
    const int *off, *adj, *ioff, *iadj;
    long *lab;                // a kept vertex's label, increasing along the order; the head (index n) 0
    int *nx, *pv;             // the order as a circular list through the head n
    int *rem, *ri, nr;        // the set (removed vertices) and each one's index in rem, -1 when kept
    char *bk, *dirty;         // the best's set; vertices flipped since the best was written
    int *dl, nd;
    long bc;
    int *ord, *deg;           // scratch of df_load
    long *fl;                 // scratch: (key, vertex) pairs sorted
    uint64_t rng;
    long work, moves, accepted;
    WorkLimit limit;
    int *poff, *padj, *dg;            // 2-cycle neighbours (CSR), degrees
    char *tx;                         // kept vertices opened in the closing tried
    int *ms, mss, *vs, vss;           // stamps: u's kept predecessors; searched
    int *dstk, *dit, *cyc, ncyc, *rch, nrch, *op, nop, *vc;
    int *fpd, *fsc, *fst, fses, *vin, *vout, fvis, *fpar, *fstk, *path;   // the augmenting paths' flow and search
    int *posc, *posst, poss, *offv, offs, *ost, *onf, onst; char *iscut;
    int *ps, nps, ips, it, unimp, init, *pool, *pos, npool, *bydeg, dp; char *tried;
    long fstar;
    double tv, cT, tend, tlen, wbud;
} Dfvs;

static void df_flip(Dfvs *D, int v) { if (!D->dirty[v]) { D->dirty[v] = 1; D->dl[D->nd++] = v; } }

static void df_unlink(Dfvs *D, int v) {
    D->nx[D->pv[v]] = D->nx[v]; D->pv[D->nx[v]] = D->pv[v];
    D->ri[v] = D->nr; D->rem[D->nr++] = v;
    df_flip(D, v);
}

static void df_relabel(Dfvs *D, int a) {   // spread the labels after a until the gap after a is at least 2
    int n = D->n, x = D->nx[a];
    long base = D->lab[a], j = 1;
    WORK_ADD(D, 1);
    while (x != n && D->lab[x] - base <= j * j) { WORK_ADD(D, 1); x = D->nx[x]; j++; }
    long gap = ((x == n ? DF_TOP : D->lab[x]) - base) / j;
    if (x == n && gap > (1L << 32)) gap = 1L << 32;
    int y = D->nx[a];
    for (long i = 1; i < j; i++) { D->lab[y] = base + i * gap; y = D->nx[y]; }
}

static void df_spread(Dfvs *D) {   // every label respaced
    int n = D->n;
    long i = 0;
    for (int v = D->nx[n]; v != n; v = D->nx[v]) { WORK_ADD(D, 1); D->lab[v] = ++i << 32; }
}

static void df_insert_after(Dfvs *D, int a, int v) {   // v, of the set, into the order after a
    int n = D->n, b = D->nx[a];
    if (b == n && D->lab[a] > DF_TOP / 2) df_spread(D);
    long top = b == n ? D->lab[a] + 2 * (1L << 32) : D->lab[b];
    if (top - D->lab[a] < 2) { df_relabel(D, a); b = D->nx[a]; top = b == n ? D->lab[a] + 2 * (1L << 32) : D->lab[b]; }
    D->lab[v] = D->lab[a] + (top - D->lab[a]) / 2;
    D->nx[a] = v; D->pv[v] = a; D->nx[v] = b; D->pv[b] = v;
    int i = D->ri[v], last = D->rem[--D->nr];
    D->rem[i] = last; D->ri[last] = i; D->ri[v] = -1;
    df_flip(D, v);
}

static int df_cmp(const void *a, const void *b) {
    long x = *(const long *)a, y = *(const long *)b;
    return (x > y) - (x < y);
}

static void df_save(Dfvs *D) {
    for (int i = 0; i < D->nd; i++) { int v = D->dl[i]; D->bk[v] = D->ri[v] >= 0; D->dirty[v] = 0; }
    D->nd = 0; D->bc = D->nr;
}

// the order <- a topological order of the vertices with x[v] == 0 (the set: x[v] == 1); returns 0 when they hold a cycle
static int df_load(Dfvs *D, const char *x) {
    int n = D->n, *deg = D->deg, *q = D->ord, qn = 0, done = 0, kept = 0;
    for (int v = 0; v < n; v++) deg[v] = 0;
    for (int v = 0; v < n; v++) if (!x[v]) for (int e = D->off[v]; e < D->off[v + 1]; e++) if (!x[D->adj[e]]) deg[D->adj[e]]++;
    for (int v = 0; v < n; v++) if (!x[v]) { kept++; if (!deg[v]) q[qn++] = v; }
    while (done < qn) {
        int v = q[done++];
        for (int e = D->off[v]; e < D->off[v + 1]; e++) { int w = D->adj[e]; if (!x[w] && !--deg[w]) q[qn++] = w; }
    }
    D->work += n + D->off[n];
    if (qn != kept) return 0;
    D->nx[n] = D->pv[n] = n; D->lab[n] = 0; D->nr = 0;
    for (int v = 0; v < n; v++) if (x[v]) { D->ri[v] = D->nr; D->rem[D->nr++] = v; }
    int prev = n;
    for (int i = 0; i < qn; i++) {
        int v = q[i];
        D->ri[v] = -1; D->lab[v] = (long)(i + 1) << 32;
        D->nx[prev] = v; D->pv[v] = prev; prev = v;
    }
    D->nx[prev] = n; D->pv[n] = prev;
    for (int i = 0; i < D->nd; i++) D->dirty[D->dl[i]] = 0;
    D->nd = 0;
    return 1;
}

// The closing walk (an import: Zhang, Du, Su, Li, Xu, Chen and Lu's threshold-based responsive simulated
// annealing, TRSA, AAAI 2024; its move made exact and polynomial). A closing takes u out of the set: its kept 2-cycle
// neighbours open (join the set), then further kept vertices open until no cycle runs through u, at most l in all. The
// openings past the 2-cycle neighbours are those of a depth-first backtracking over the vertices of each cycle found
// (in a drawn order: shuffled, or by descending degree), decided by the minimum vertex cut between u's successors and
// predecessors (unit-capacity augmenting paths), so the backtracking never searches. u then goes in right after its
// last kept predecessor, the vertices it reaches below that one right after it, in their order. Passes over the set
// (shuffled, or by ascending degree): l is 1 while the size is at or above the threshold tv = best + DF_CL +
// (DF_CTA + DF_CTB best) x the budget's fraction left, else the largest c in DF_CL .. 1 with e^-(c - 1)/T above a
// uniform draw; after each DF_CITER passes T falls by DF_CALPHA when the best fell, and rises by DF_CALPHA^-DF_CGAMMA
// after DF_CUNIMP such rounds without. The first state: each vertex tried once (drawn at random or by ascending degree,
// half each) and closed when no cycle runs through it.
#define DF_CL 5
#define DF_CITER 20
#define DF_CUNIMP 50
#define DF_CGAMMA 5
#define DF_CALPHA 0.99
#define DF_CTA 30.0
#define DF_CTB 0.004

static int df_bump(int *a, int *s, int n) {   // a's next stamp (a cleared when it would overflow)
    if (++*s == 0x7fffffff) { memset(a, 0, sizeof(int) * n); *s = 1; }
    return *s;
}

static inline int df_out(Dfvs *D, int w) { return D->ri[w] >= 0 || D->tx[w]; }   // in the set or opened

// u's kept predecessors stamped (ms == mss); returns the largest of their labels, -1 when none
static long df_marks(Dfvs *D, int u) {
    WORK_ADD(D, D->ioff[u + 1] - D->ioff[u] + 1L);
    int s = df_bump(D->ms, &D->mss, D->n);
    long R = -1;
    for (int e = D->ioff[u]; e < D->ioff[u + 1]; e++) {
        int w = D->iadj[e];
        if (!df_out(D, w)) { D->ms[w] = s; if (D->lab[w] > R) R = D->lab[w]; }
    }
    return R;
}

// a cycle through u (u's set membership ignored): depth first from u over kept vertices labelled up to R, the largest
// label of u's kept predecessors; cyc = u, ..., a predecessor (ncyc) and 1, else 0 with rch the vertices searched (want)
static int df_cycle(Dfvs *D, int u, int want) {
    long R = df_marks(D, u);
    D->ncyc = D->nrch = 0;
    if (R < 0) return 0;
    int s = df_bump(D->vs, &D->vss, D->n), sp = 0;
    D->dstk[sp] = u; D->dit[sp++] = D->off[u]; D->vs[u] = s;
    while (sp) {
        int v = D->dstk[sp - 1];
        if (D->dit[sp - 1] == D->off[v + 1]) { sp--; continue; }
        WORK_ADD(D, 1);
        int w = D->adj[D->dit[sp - 1]++];
        if (w == u || df_out(D, w) || D->vs[w] == s || D->lab[w] > R) continue;
        D->vs[w] = s;
        if (D->ms[w] == D->mss) { memcpy(D->cyc, D->dstk, sizeof(int) * sp); D->cyc[sp] = w; D->ncyc = sp + 1; return 1; }
        if (want) D->rch[D->nrch++] = w;
        D->dstk[sp] = w; D->dit[sp++] = D->off[w];
    }
    return 0;
}

static void df_draw(Dfvs *D, const int *c, int m) {   // vc <- c shuffled, or (half the time) by descending degree, stable
    if (rng_below(&D->rng, 2)) { memcpy(D->vc, c, sizeof(int) * m); rng_shuffle(&D->rng, D->vc, m); return; }
    WORK_ADD(D, m);
    for (int i = 0; i < m; i++) { D->fl[2 * i] = -(long)D->dg[c[i]] * m + i; D->fl[2 * i + 1] = c[i]; }
    qsort(D->fl, m, 2 * sizeof(long), df_cmp);
    for (int i = 0; i < m; i++) D->vc[i] = (int)D->fl[2 * i + 1];
}

static void df_open(Dfvs *D, int v) { D->tx[v] = 1; D->op[D->nop++] = v; }
static void df_unopen(Dfvs *D, int v) { D->tx[v] = 0; D->nop--; }

#define DF_SRC (-2)
#define DF_SNK (-3)
static inline int df_fp(Dfvs *D, int v) { return D->fst[v] == D->fses ? D->fpd[v] : -1; }
static inline int df_fs(Dfvs *D, int v) { return D->fst[v] == D->fses ? D->fsc[v] : -1; }
static inline void df_fset(Dfvs *D, int v) { if (D->fst[v] != D->fses) { D->fst[v] = D->fses; D->fpd[v] = D->fsc[v] = -1; } }

// vertex-disjoint cycles through u (paths from u's successors to its predecessors over kept vertices labelled up to
// R, vertex capacities 1, split in and out states): their number, at most cap; the flow readable (df_fp) after
static int df_flow(Dfvs *D, int u, int cap) {
    df_bump(D->fst, &D->fses, D->n);
    long R = df_marks(D, u);
    if (R < 0) return 0;
    int mk = D->mss;
    for (int paths = 0; paths < cap; paths++) {
        if (++D->fvis == 0x7fffffff) { memset(D->vin, 0, sizeof(int) * D->n); memset(D->vout, 0, sizeof(int) * D->n); D->fvis = 1; }
        int vs = D->fvis, sp = 0, end = -1;
        WORK_ADD(D, D->off[u + 1] - D->off[u]);
        for (int e = D->off[u]; e < D->off[u + 1]; e++) {
            int w = D->adj[e];
            if (w == u || df_out(D, w) || D->lab[w] > R || df_fp(D, w) == DF_SRC || D->vin[w] == vs) continue;
            D->vin[w] = vs; D->fpar[2 * w] = -1; D->fstk[sp++] = 2 * w;
        }
        while (sp && end < 0) {
            int st = D->fstk[--sp], v = st >> 1;
            if (!(st & 1)) {   // v in: to v out, or back along the flow into v
                int p = df_fp(D, v);
                if (p == -1) { if (D->vout[v] != vs) { D->vout[v] = vs; D->fpar[2 * v + 1] = st; D->fstk[sp++] = 2 * v + 1; } }
                else if (p >= 0 && D->vout[p] != vs) { D->vout[p] = vs; D->fpar[2 * p + 1] = st; D->fstk[sp++] = 2 * p + 1; }
            } else {           // v out: the sink, a successor's in, or back to v in when v carries flow
                int f = df_fs(D, v);
                if (D->ms[v] == mk && f != DF_SNK) { end = st; break; }
                WORK_ADD(D, D->off[v + 1] - D->off[v]);
                for (int e = D->off[v]; e < D->off[v + 1]; e++) {
                    int w = D->adj[e];
                    if (w == u || df_out(D, w) || D->lab[w] > R || w == f || D->vin[w] == vs) continue;
                    D->vin[w] = vs; D->fpar[2 * w] = st; D->fstk[sp++] = 2 * w;
                }
                if (df_fp(D, v) != -1 && D->vin[v] != vs) { D->vin[v] = vs; D->fpar[2 * v] = st; D->fstk[sp++] = 2 * v; }
            }
        }
        if (end < 0) return paths;
        int np = 0;
        for (int st = end; st != -1; st = D->fpar[st]) D->path[np++] = st;
        int s0 = D->path[np - 1] >> 1;
        df_fset(D, s0); D->fpd[s0] = DF_SRC;
        for (int i = np - 1; i > 0; i--) {   // the path from the source side
            int a = D->path[i], c = D->path[i - 1], va = a >> 1, vc = c >> 1;
            if (va == vc) continue;   // v in <-> v out
            if ((a & 1) && !(c & 1)) { df_fset(D, va); D->fsc[va] = vc; df_fset(D, vc); D->fpd[vc] = va; }   // arc va -> vc
            else if (!(a & 1) && (c & 1)) {   // the flow on vc -> va cancelled
                if (df_fp(D, va) == vc) { df_fset(D, va); D->fpd[va] = -1; }
                if (df_fs(D, vc) == va) { df_fset(D, vc); D->fsc[vc] = -1; }
            }
        }
        df_fset(D, end >> 1); D->fsc[end >> 1] = DF_SNK;
    }
    return cap;
}

// k opened, c the cut through u (<= l - k): opens the backtracking's vertices; returns 1 (c is never above the budget)
static int df_descend(Dfvs *D, int u, int l, int k, int c) {
    if (!c) return 1;
    df_cycle(D, u, 0);
    int m = D->ncyc - 1, r = l - k;
    df_draw(D, D->cyc + 1, m);
    if (c < r) {   // any vertex of the cycle leaves a cut within the budget less one
        df_open(D, D->vc[0]);
        return df_descend(D, u, l, k + 1, df_flow(D, u, r));
    }
    int my = df_bump(D->onf, &D->onst, D->n);   // at the budget: only a vertex on the flow's paths can lower the cut
    for (int i = 0; i < m; i++) if (df_fp(D, D->vc[i]) != -1) D->onf[D->vc[i]] = my;
    for (int i = 0; i < m; i++) {
        int v = D->vc[i];
        if (D->onf[v] != my) continue;
        df_open(D, v);
        int c2 = df_flow(D, u, r);
        if (c2 <= r - 1) return df_descend(D, u, l, k + 1, c2);
        df_unopen(D, v);
    }
    return 0;
}

// one opening left: the cycle u, p1 .. pm found holds every vertex whose opening alone breaks all cycles through u;
// p_i is one iff no detour from u, p1 .. p(i-1) off the cycle reaches a vertex beyond p_i or a predecessor of u. The
// first in the drawn order opens; returns whether u closes
static int df_one(Dfvs *D, int u) {
    if (!df_cycle(D, u, 0)) return 1;
    int m = D->ncyc - 1, *cyc = D->cyc;
    int ps = df_bump(D->posst, &D->poss, D->n), os = df_bump(D->offv, &D->offs, D->n);
    for (int i = 1; i <= m; i++) { D->posc[cyc[i]] = i; D->posst[cyc[i]] = ps; }
    long R = df_marks(D, u);
    int reach = 0, ncut = 0;
    for (int i = 0; i <= m; i++) {
        if (i >= 1) {
            D->iscut[i] = reach <= i; ncut += D->iscut[i];
            if (reach > m) { for (int j = i + 1; j <= m; j++) D->iscut[j] = 0; break; }
        }
        int sp = 0;
        if (i >= 1 && D->ms[cyc[i]] == D->mss && reach < m + 1) reach = m + 1;
        D->ost[sp++] = cyc[i];
        while (sp && reach <= m) {
            int v = D->ost[--sp];
            WORK_ADD(D, D->off[v + 1] - D->off[v]);
            for (int e = D->off[v]; e < D->off[v + 1]; e++) {
                int w = D->adj[e];
                if (w == u || df_out(D, w) || D->lab[w] > R) continue;
                if (D->posst[w] == ps) { if (D->posc[w] > reach) reach = D->posc[w]; continue; }
                if (D->ms[w] == D->mss) { reach = m + 1; break; }
                if (D->offv[w] == os) continue;
                D->offv[w] = os; D->ost[sp++] = w;
            }
        }
    }
    if (!ncut) return 0;
    df_draw(D, cyc + 1, m);
    for (int i = 0; i < m; i++) if (D->iscut[D->posc[D->vc[i]]]) { df_open(D, D->vc[i]); return 1; }
    return 0;
}

// u (of the set) into the order right after its last kept predecessor (first without one), the kept vertices it
// reaches below that one moved, in their order, to right after it
static void df_place(Dfvs *D, int u, int searched) {   // searched: rch holds the search of u (df_cycle) as it stands
    int n = D->n, a = n;
    long R = -1;
    if (!searched) df_cycle(D, u, 1);
    for (int e = D->ioff[u]; e < D->ioff[u + 1]; e++) { int w = D->iadj[e]; if (D->ri[w] < 0 && D->lab[w] > R) { R = D->lab[w]; a = w; } }
    int k = D->nrch;
    WORK_ADD(D, k + 1);
    for (int i = 0; i < k; i++) { D->fl[2 * i] = D->lab[D->rch[i]]; D->fl[2 * i + 1] = D->rch[i]; }
    if (k > 1) qsort(D->fl, k, 2 * sizeof(long), df_cmp);
    for (int i = 0; i < k; i++) { int x = (int)D->fl[2 * i + 1]; D->nx[D->pv[x]] = D->nx[x]; D->pv[D->nx[x]] = D->pv[x]; }
    df_insert_after(D, a, u);
    for (int i = 0, b = u; i < k; i++) {   // back in after u, as kept vertices
        int x = (int)D->fl[2 * i + 1];
        D->ri[x] = D->nr; D->rem[D->nr++] = x;
        df_insert_after(D, b, x);
        b = x;
    }
}

// a closing of u with at most l openings; made when it succeeds (returns 1)
static int df_close(Dfvs *D, int u, int l) {
    int np = 0;
    for (int e = D->poff[u]; e < D->poff[u + 1]; e++) np += D->ri[D->padj[e]] < 0;
    if (np > l) return 0;
    D->nop = 0;
    for (int e = D->poff[u]; e < D->poff[u + 1]; e++) if (D->ri[D->padj[e]] < 0) df_open(D, D->padj[e]);
    int ok, c;
    if (l - np == 1) ok = df_one(D, u);
    else { c = df_flow(D, u, l - np + 1); ok = c <= l - np && df_descend(D, u, l, np, c); }
    D->moves++;
    for (int i = 0; i < D->nop; i++) D->tx[D->op[i]] = 0;
    if (!ok) return 0;
    for (int i = 0; i < D->nop; i++) df_unlink(D, D->op[i]);
    df_place(D, u, 0);
    D->accepted++;
    if (D->nr < D->bc) df_save(D);
    return 1;
}

static double df_left(Dfvs *D) {   // the budget's fraction left: the CPU limit's, the counted work's, the smaller
    double f = 1.0;
    if (D->tend > 0) f = (D->tend - cpu_now()) / D->tlen;
    if (D->wbud > 0 && 1.0 - D->work / D->wbud < f) f = 1.0 - D->work / D->wbud;
    return f < 0 ? 0 : f > 1 ? 1 : f;
}

static void df_pass(Dfvs *D) {   // the next pass: its threshold and its order of the set
    work_check(&D->limit, D->work, D->n);
    if (D->it == DF_CITER) {
        D->it = 0;
        if (D->bc < D->fstar) { D->fstar = D->bc; D->cT *= DF_CALPHA; D->unimp = 0; }
        else if (++D->unimp >= DF_CUNIMP) { D->cT *= pow(DF_CALPHA, -DF_CGAMMA); D->unimp = 0; }
    }
    D->it++;
    D->tv = D->bc + DF_CL + (DF_CTA + DF_CTB * D->bc) * df_left(D);
    D->nps = D->ips = 0;
    if (rng_below(&D->rng, 2)) {
        for (int i = 0; i < D->nr; i++) D->ps[D->nps++] = D->rem[i];
        rng_shuffle(&D->rng, D->ps, D->nps);
    } else for (int i = 0; i < D->n; i++) if (D->ri[D->bydeg[i]] >= 0) D->ps[D->nps++] = D->bydeg[i];
    D->work += D->n;
}

// closings until the counted work reaches until
static void df_close_slice(Dfvs *D, long until) {
    while (D->work < until && D->bc > 0) {
        if (D->init) {   // the first state: the next vertex drawn closes when no cycle runs through it
            int u;
            if (rng_below(&D->rng, 2)) u = D->pool[rng_below(&D->rng, D->npool)];
            else { while (D->tried[D->bydeg[D->dp]]) D->dp++; u = D->bydeg[D->dp]; }
            D->tried[u] = 1;
            int i = D->pos[u], last = D->pool[--D->npool];
            D->pool[i] = last; D->pos[last] = i;
            if (!df_cycle(D, u, 1)) { df_place(D, u, 1); if (D->nr < D->bc) df_save(D); }
            if (!D->npool) { D->init = 0; D->fstar = D->bc; D->ips = D->nps = 0; }
            continue;
        }
        if (D->ips == D->nps) df_pass(D);
        int u = D->ps[D->ips++];
        if (D->ri[u] < 0) continue;
        int l = 1;
        if (D->nr < D->tv) {
            double p = 1.0 - rng_unit(&D->rng);
            for (int c = DF_CL; c > 1; c--) if (exp(-(c - 1.0) / D->cT) > p) { l = c; break; }
        }
        df_close(D, u, l);
    }
}

// a closing walk on the graph (off, adj; ioff, iadj its reverse) from T0; tend > 0: the CPU deadline of a budget of tlen
// seconds, wbud > 0: of wbud counted work (the threshold reads the fraction left, the smaller)
void *pfa_dfvs_new(int n, const int *off, const int *adj, const int *ioff, const int *iadj, uint64_t seed, double T0,
                   double tend, double tlen, double wbud) {
    Dfvs *D = calloc(1, sizeof(Dfvs));
    D->n = n; D->off = off; D->adj = adj; D->ioff = ioff; D->iadj = iadj;
    D->bk = malloc(n); memset(D->bk, 1, n); D->bc = n;
    long setup = n + 2L * off[n];
    if (!pfa_cap_fits(setup)) return D;
    cap_close(setup);
    D->work = setup;
    D->lab = malloc(sizeof(long) * (n + 1)); D->nx = malloc(sizeof(int) * (n + 1)); D->pv = malloc(sizeof(int) * (n + 1));
    D->rem = malloc(sizeof(int) * n); D->ri = malloc(sizeof(int) * n);
    D->dirty = calloc(n, 1); D->dl = malloc(sizeof(int) * n);
    D->ord = malloc(sizeof(int) * n); D->deg = malloc(sizeof(int) * n); D->fl = malloc(sizeof(long) * 2 * n);
    D->rng = seed * 2 + 1;
    for (int i = 0; i < 4; i++) rng_next(&D->rng);
    D->cT = T0; D->tend = tend; D->tlen = tlen; D->wbud = wbud;
    D->nx[n] = D->pv[n] = n; D->lab[n] = 0; D->nr = n;
    D->dg = malloc(sizeof(int) * n); D->poff = malloc(sizeof(int) * (n + 1));
    D->tx = calloc(n, 1); D->ms = calloc(n, sizeof(int)); D->vs = calloc(n, sizeof(int));
    D->dstk = malloc(sizeof(int) * n); D->dit = malloc(sizeof(int) * n); D->cyc = malloc(sizeof(int) * (n + 1));
    D->rch = malloc(sizeof(int) * n); D->op = malloc(sizeof(int) * n); D->vc = malloc(sizeof(int) * n);
    D->fpd = malloc(sizeof(int) * n); D->fsc = malloc(sizeof(int) * n); D->fst = calloc(n, sizeof(int));
    D->vin = calloc(n, sizeof(int)); D->vout = calloc(n, sizeof(int));
    D->fpar = malloc(sizeof(int) * 2 * n); D->fstk = malloc(sizeof(int) * 2 * n); D->path = malloc(sizeof(int) * 2 * n);
    D->posc = malloc(sizeof(int) * n); D->posst = calloc(n, sizeof(int)); D->offv = calloc(n, sizeof(int));
    D->ost = malloc(sizeof(int) * n); D->onf = calloc(n, sizeof(int)); D->iscut = malloc(n + 2);
    D->ps = malloc(sizeof(int) * n); D->pool = malloc(sizeof(int) * n); D->pos = malloc(sizeof(int) * n);
    D->bydeg = malloc(sizeof(int) * n); D->tried = calloc(n, 1);
    D->padj = malloc(sizeof(int) * (off[n] ? off[n] : 1));
    int np = 0, s = 0;
    for (int v = 0; v < n; v++) {   // 2-cycle neighbours: out-neighbours that are in-neighbours
        D->rem[v] = D->ri[v] = v;
        D->poff[v] = np; s = df_bump(D->ms, &D->mss, n);
        for (int e = D->ioff[v]; e < D->ioff[v + 1]; e++) D->ms[D->iadj[e]] = s;
        for (int e = D->off[v]; e < D->off[v + 1]; e++) if (D->ms[D->adj[e]] == s) { D->ms[D->adj[e]] = 0; D->padj[np++] = D->adj[e]; }
        D->dg[v] = D->off[v + 1] - D->off[v] + D->ioff[v + 1] - D->ioff[v];
    }
    D->poff[n] = np;
    for (int v = 0; v < n; v++) { D->fl[2 * v] = (long)D->dg[v] * n + v; D->fl[2 * v + 1] = v; }   // ascending degree, stable
    qsort(D->fl, n, 2 * sizeof(long), df_cmp);
    for (int v = 0; v < n; v++) { D->bydeg[v] = (int)D->fl[2 * v + 1]; D->pool[v] = D->pos[v] = v; }
    D->npool = n; D->init = n > 0;
    return D;
}

void pfa_dfvs_free(void *h) {
    Dfvs *D = h;
    free(D->lab); free(D->nx); free(D->pv); free(D->rem); free(D->ri); free(D->bk); free(D->dirty); free(D->dl);
    free(D->ord); free(D->deg); free(D->fl);
    {
        void *c[] = {D->dg, D->poff, D->padj, D->tx, D->ms, D->vs, D->dstk, D->dit, D->cyc, D->rch, D->op, D->vc, D->fpd,
                     D->fsc, D->fst, D->vin, D->vout, D->fpar, D->fstk, D->path, D->posc, D->posst, D->offv, D->ost, D->onf,
                     D->iscut, D->ps, D->pool, D->pos, D->bydeg, D->tried};
        for (size_t i = 0; i < sizeof c / sizeof *c; i++) free(c[i]);
    }
    free(D);
}

long pfa_dfvs_work(void *h) { return ((Dfvs *)h)->work; }

// books: closings tried, closings made, work
void pfa_dfvs_books(void *h, int64_t *out) {
    Dfvs *D = h;
    out[0] = D->moves; out[1] = D->accepted; out[2] = D->work;
}

long pfa_dfvs_best(void *h, int *out) {
    Dfvs *D = h;
    for (int v = 0; v < D->n; v++) out[v] = D->bk[v];
    return D->bc;
}

// closings until `left` more counted work; returns the best size
long pfa_dfvs_slice(void *h, long left) {
    Dfvs *D = h;
    long w0 = D->work;
    D->limit.end = cap_open(w0);
    if (setjmp(D->limit.stop)) pfa_cap_refuse();
    else df_close_slice(D, w0 + (left > 0 ? left : 1));
    cap_close(D->work - w0);
    return D->bc;
}

// the walk <- x (a set of size s, 1 in it) when s is below the walk's current size; returns whether taken
int pfa_dfvs_take(void *h, const int *x, long s) {
    Dfvs *D = h;
    if (s >= D->nr) return 0;
    long load = (long)D->n + D->off[D->n];
    if (!pfa_cap_fits(load)) return 0;
    cap_close(load);
    char *c = malloc(D->n);
    for (int v = 0; v < D->n; v++) c[v] = x[v] != 0;
    int ok = df_load(D, c);
    free(c);
    if (!ok) return 0;
    for (int v = 0; v < D->n; v++) if (D->bk[v] != (D->ri[v] >= 0)) df_flip(D, v);   // the flips since the best
    if (D->nr < D->bc) df_save(D);
    if (D->init) { D->init = 0; D->fstar = D->bc; }   // the first state given up for x
    D->ips = D->nps = 0;
    return 1;
}
