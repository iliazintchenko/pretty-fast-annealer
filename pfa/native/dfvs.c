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

// Both feedback vertex sets. The marks returned to the caller also track the live graph. A vertex settled by
// either set of rules needs only its mark for reconstruction, independently of all later choices.
enum { FV_OUT, FV_FORCED, FV_LIVE };
typedef struct {
    int n, *mark;
    RedQueue q;
    RedList *out, *in;       // in == NULL in fvs.c, with both directions in out
    int *stamp, st;
    int *stamp2, st2;
    int core, dome;          // degree caps on CORE and DOME, 0 off
    double end; int tick;    // the deadline in process CPU seconds (0: none), and reads skipped since the last
} FvRed;

static void fvred_add(FvRed *R, int a, int b) {
    red_append(&R->out[a], b);
    if (R->in) red_append(&R->in[b], a);
    else if (a != b) red_append(&R->out[b], a);
}

static FvRed fvred_open(int n, int m, const int *u, const int *v, int *mark, int directed) {
    FvRed R = {.n = n, .mark = mark, .q = red_queue(n, RED_FIFO)};
    R.out = calloc(n, sizeof(RedList)); R.stamp = calloc(n, sizeof(int));
    if (directed) { R.in = calloc(n, sizeof(RedList)); R.stamp2 = calloc(n, sizeof(int)); }
    for (int i = 0; i < m; i++) fvred_add(&R, u[i], v[i]);
    for (int x = 0; x < n; x++) { mark[x] = FV_LIVE; red_push(&R.q, x); }
    return R;
}

// Stable compaction. Stamps keep one copy per arc, counts up to two copies per undirected edge.
// In both cases drop dead vertices and self-loops, reporting whether we saw a loop.
static int fvred_compact(FvRed *R, RedList *L, int v) {
    int k = 0, self = 0, limit = R->in ? ++R->st : 2;
    for (int i = 0; i < L->len; i++) {
        int w = L->a[i];
        if (R->mark[w] != FV_LIVE) continue;
        if (w == v) { self = 1; continue; }
        if (R->stamp[w] == limit) continue;
        R->stamp[w] = R->in ? limit : R->stamp[w] + 1;
        L->a[k++] = w;
    }
    if (!R->in) for (int i = 0; i < k; i++) R->stamp[L->a[i]] = 0;
    L->len = k;
    return self;
}

static void fvred_kill(FvRed *R, int v, int mark) {
    R->mark[v] = mark;
    for (int d = 0; d < (R->in ? 2 : 1); d++) {
        RedList *L = d ? &R->in[v] : &R->out[v];
        for (int i = 0; i < L->len; i++) if (R->mark[L->a[i]] == FV_LIVE) red_push(&R->q, L->a[i]);
        free(L->a); *L = (RedList){0};
    }
}

static int fvred_export(FvRed *R, int *u, int *w) {
    int k = 0;
    for (int v = 0; v < R->n; v++) {
        RedList *L = &R->out[v];
        if (R->mark[v] == FV_LIVE) {
            fvred_compact(R, L, v);
            for (int i = 0; i < L->len; i++) if (R->in || v < L->a[i]) { u[k] = v; w[k++] = L->a[i]; }
        }
        free(L->a);
        if (R->in) free(R->in[v].a);
    }
    free(R->out); free(R->in); free(R->stamp); free(R->stamp2);
    return k;
}

static int dfred_late(FvRed *R, int every) {   // past the deadline, read on every `every`-th call (a power of two)
    return R->end > 0 && !(++R->tick & (every - 1)) && cpu_now() >= R->end;
}

static void dfred_examine(void *state, int v) {
    FvRed *R = state;
    if (dfred_late(R, 1024)) { R->q.items.len = 0; return; }
    if (R->mark[v] != FV_LIVE) return;
    RedList *O = &R->out[v], *I = &R->in[v];
    int loop = fvred_compact(R, O, v);
    if (fvred_compact(R, I, v) || loop) { fvred_kill(R, v, FV_FORCED); return; }
    if (!O->len || !I->len) { fvred_kill(R, v, FV_OUT); return; }
    if (I->len == 1 || O->len == 1) {
        for (int j = 0; j < I->len; j++) for (int i = 0; i < O->len; i++) fvred_add(R, I->a[j], O->a[i]);
        red_push(&R->q, I->len == 1 ? I->a[0] : O->a[0]);
        fvred_kill(R, v, FV_OUT);
    } else if (O->len == I->len && O->len <= R->core) {   // CORE: every arc on a 2-cycle, the neighbours a 2-cycle clique
        R->st2++;
        for (int i = 0; i < I->len; i++) R->stamp2[I->a[i]] = R->st2;
        for (int i = 0; i < O->len; i++) if (R->stamp2[O->a[i]] != R->st2) return;
        // First a cheap upper bound (repeats can overcount), then an exact check on compacted lists.
        for (int exact = 0; exact <= 1; exact++) for (int i = 0; i < O->len; i++) {
            int a = O->a[i], c = 0;
            if (exact && (fvred_compact(R, &R->out[a], a) | fvred_compact(R, &R->in[a], a))) {
                fvred_kill(R, a, FV_FORCED); return;
            }
            R->st++;
            for (int j = 0; j < R->out[a].len; j++) R->stamp[R->out[a].a[j]] = R->st;
            for (int j = 0; j < R->in[a].len; j++) { int b = R->in[a].a[j]; c += R->stamp[b] == R->st && R->stamp2[b] == R->st2; }
            if (c < O->len - 1) return;
        }
        for (int i = 0; i < O->len; i++) fvred_kill(R, O->a[i], FV_FORCED);
        fvred_kill(R, v, FV_OUT);
    }
}

static void dfvec_drop(RedList *L, int x) {   // the first x out of L
    for (int i = 0; i < L->len; i++) if (L->a[i] == x) { L->a[i] = L->a[--L->len]; return; }
}

static void dfred_compact_all(FvRed *R) {
    for (int v = 0; v < R->n; v++) if (R->mark[v] == FV_LIVE) {
        fvred_compact(R, &R->out[v], v); fvred_compact(R, &R->in[v], v);
    }
}

// DOME (Lin and Jou): an arc u -> v on no 2-cycle is dropped when every predecessor of u not on a 2-cycle with u is a
// predecessor of v, or every successor of v not on a 2-cycle with v is a successor of u; one at a time, on the graph
// as it stands, skipping pairs whose lists exceed cap. Returns the arcs dropped (none when past the deadline at the start).
static long dfred_dome(FvRed *R, int cap) {
    int n = R->n;
    if (dfred_late(R, 1)) return 0;
    long dropped = 0;
    dfred_compact_all(R);
    for (int u = 0; u < n && !dfred_late(R, 1024); u++) {
        if (R->mark[u] != FV_LIVE || R->in[u].len + R->out[u].len > cap) continue;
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

// arcs between strongly connected components dropped (pie: of the graph without its 2-cycles, 2-cycle arcs kept);
// returns the arcs dropped (none when the deadline cuts the search of components)
static long dfred_scc(FvRed *R, int pie) {
    int n = R->n;
    if (dfred_late(R, 1)) return 0;
    dfred_compact_all(R);
    long m = 0;
    int *off = malloc(sizeof(int) * (n + 1));
    for (int v = 0; v < n; v++) { off[v] = (int)m; m += R->out[v].len; }
    off[n] = (int)m;
    char *bi = calloc(m ? m : 1, 1);
    if (pie)
        for (int v = 0; v < n; v++) {
            if (R->mark[v] != FV_LIVE) continue;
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
        if (R->mark[s] != FV_LIVE || idx[s] >= 0) continue;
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
        if (R->mark[v] != FV_LIVE) continue;
        RedList *O = &R->out[v];
        int k = 0;
        for (int i = 0; i < O->len; i++) {
            int w = O->a[i];
            if (comp[w] == comp[v] || bi[off[v] + i]) O->a[k++] = w; else dropped++;
        }
        O->len = k;
    }
    if (dropped) {   // in-lists rebuilt from the out-lists
        for (int v = 0; v < n; v++) R->in[v].len = 0;
        for (int v = 0; v < n; v++) for (int i = 0; i < R->out[v].len; i++) red_append(&R->in[R->out[v].a[i]], v);
    }
    free(off); free(bi); free(idx); free(low); free(it); free(stk); free(call); free(comp); free(on);
    return dropped;
}

// Exhaust the component tests before DOME. A deletion in either pass restarts the vertex rules.
static int dfred_pass(void *state, int round) {
    FvRed *R = state;
    (void)round;
    long d = dfred_scc(R, 0);
    d += dfred_scc(R, 1);
    if (!d) {
        if (!R->dome || !dfred_dome(R, R->dome)) return 0;
        dfred_scc(R, 0); dfred_scc(R, 1);
    }
    if (dfred_late(R, 1)) return 0;
    for (int v = 0; v < R->n; v++) if (R->mark[v] == FV_LIVE) red_push(&R->q, v);
    return 1;
}

// the reductions on arcs src[i] -> dst[i]: mark[v] 0 out of the set, 1 in it, 2 left for the search; the arcs left
// among the vertices marked 2 written to osrc, odst (at most m); returns their count. end > 0: the reductions stop at
// that process CPU time, a vertex then left on a loop put in the set
int pfa_dfvs_reduce(int n, int m, const int *src, const int *dst, int core, int dome, double end, int *mark, int *osrc,
                    int *odst) {
    FvRed R = fvred_open(n, m, src, dst, mark, 1);
    R.core = core; R.dome = dome; R.end = end;
    red_fixpoint(&R, &R.q, dfred_examine, dfred_pass, 0);
    if (end > 0)   // a vertex the deadline left on a loop (on its own out-list) goes in the set
        for (int v = 0; v < n; v++)
            for (int i = 0; mark[v] == FV_LIVE && i < R.out[v].len; i++)
                if (R.out[v].a[i] == v) mark[v] = FV_FORCED;
    return fvred_export(&R, osrc, odst);
}

// Topological order after the removals, or -1 for a cycle.
static int df_topo(int n, const int *off, const int *adj, const int *removed, int *deg, int *q) {
    int qn = 0, done = 0, kept = 0;
    memset(deg, 0, sizeof(int) * n);
    for (int v = 0; v < n; v++) if (!removed[v]) for (int e = off[v]; e < off[v + 1]; e++) if (!removed[adj[e]]) deg[adj[e]]++;
    for (int v = 0; v < n; v++) if (!removed[v]) { kept++; if (!deg[v]) q[qn++] = v; }
    while (done < qn) {
        int v = q[done++];
        for (int e = off[v]; e < off[v + 1]; e++) { int w = adj[e]; if (!removed[w] && !--deg[w]) q[qn++] = w; }
    }
    return qn == kept ? qn : -1;
}

int pfa_dfvs_acyclic(int n, const int *off, const int *adj, const int *removed) {
    int *d = malloc(sizeof(int) * 2 * (n ? n : 1));
    int ok = df_topo(n, off, adj, removed, d, d + n) >= 0;
    free(d);
    return ok;
}

#define DF_TOP (1L << 62)
#define DF_CL 5

typedef struct {
    int n;
    const int *off, *adj, *ioff, *iadj;
    long *lab;                // positive in order, negated for tentative openings, zero for the head and the set
    int *nx, *pv;             // the order as a circular list through the head n
    int *rem, *ri, nr;        // the set (removed vertices) and each one's index in rem, -1 when kept
    char *bk, *dirty;         // the best's set; vertices flipped since the best was written
    int *dl, nd;
    long bc;
    long *fl;                 // scratch: (key, vertex) pairs sorted
    uint64_t rng;
    long work, moves, accepted;
    WorkLimit limit;
    int *poff, *padj, *dg;            // 2-cycle neighbours (CSR), degrees
    int *ms, mss, *vs, vss;           // stamps: u's kept predecessors; searched
    int *dit, *cyc, ncyc, *rch, nrch, last, *posc;
    int *fpd, *fsc, *fst, fses, *vis, fvis, *fpar, *fstk;   // the augmenting paths' flow and search
    char *iscut;
    int *ps, nps, ips, it, unimp, init, *pool, *pos, npool, *bydeg, dp; char *tried;
    long fstar;
    double tv, cT, tend, tlen, wbud, prob[DF_CL + 1];
} Dfvs;

static void df_flip(Dfvs *D, int v) { if (!D->dirty[v]) { D->dirty[v] = 1; D->dl[D->nd++] = v; } }

static int df_unlink(void *ctx, int v, int site) {
    Dfvs *D = ctx;
    D->nx[D->pv[v]] = D->nx[v]; D->pv[D->nx[v]] = D->pv[v];
    D->ri[v] = D->nr; D->rem[D->nr++] = v; D->lab[v] = 0;
    df_flip(D, v);
    return 1;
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
static int df_load(Dfvs *D, const int *x) {
    int n = D->n, *q = D->rch, qn = df_topo(n, D->off, D->adj, x, D->dit, q);
    D->work += n + D->off[n];
    if (qn < 0) return 0;
    D->nx[n] = D->pv[n] = n; D->lab[n] = 0; D->nr = 0;
    for (int v = 0; v < n; v++) if (x[v]) { D->ri[v] = D->nr; D->rem[D->nr++] = v; D->lab[v] = 0; }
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
// remaining batch is drawn by constrained choice, one vertex per cycle in shuffled or descending degree order.
// The price of each choice is the minimum cut still needed between u's successors and predecessors.
// Only the complete batch leaves the order. u then goes in right after its
// last kept predecessor, the vertices it reaches below that one right after it, in their order. Passes over the set
// (shuffled, or by ascending degree): l is 1 while the size is at or above the threshold tv = best + DF_CL +
// (DF_CTA + DF_CTB best) x the budget's fraction left, else the largest c in DF_CL .. 1 with e^-(c - 1)/T above a
// uniform draw; after each DF_CITER passes T falls by DF_CALPHA when the best fell, and rises by DF_CALPHA^-DF_CGAMMA
// after DF_CUNIMP such rounds without. The first state: each vertex tried once (drawn at random or by ascending degree,
// half each) and closed when no cycle runs through it.
#define DF_CITER 20
#define DF_CUNIMP 50
#define DF_CGAMMA 5
#define DF_CALPHA 0.99
#define DF_CTA 30.0
#define DF_CTB 0.004

static int df_bump(int *a, int *s, size_t n) {   // a's next stamp (a cleared when it would overflow)
    if (++*s == 0x7fffffff) { memset(a, 0, sizeof(int) * n); *s = 1; }
    return *s;
}

static inline int df_prefix(Dfvs *D, int w, long R) { return (unsigned long)D->lab[w] - 1 < (unsigned long)R; }

// Stamp u's kept predecessors and remember the last one for insertion.
static long df_marks(Dfvs *D, int u) {
    WORK_ADD(D, D->ioff[u + 1] - D->ioff[u] + 1L);
    int s = df_bump(D->ms, &D->mss, D->n);
    long R = 0;
    D->last = D->n;
    for (int e = D->ioff[u]; e < D->ioff[u + 1]; e++) {
        int w = D->iadj[e];
        if (D->lab[w] > 0) { D->ms[w] = s; if (D->lab[w] > R) { D->last = w; R = D->lab[w]; } }
    }
    return R;
}

// Search up to the last predecessor. Keep the DFS stack for detours or the reachable prefix for insertion.
static int df_cycle(Dfvs *D, int u) {
    long R = df_marks(D, u);
    D->ncyc = D->nrch = 0;
    if (!R) return 0;
    int s = df_bump(D->vs, &D->vss, D->n), sp = 1;
    D->cyc[0] = u; D->dit[0] = D->off[u];
    while (sp) {
        int end = D->off[D->cyc[sp - 1] + 1], e = D->dit[sp - 1], w = -1;
        while (e < end) {
            int x = D->adj[e++];
            if (df_prefix(D, x, R) && D->vs[x] != s) { w = x; break; }
        }
        WORK_ADD(D, e - D->dit[sp - 1]);
        if (w < 0) { sp--; continue; }
        D->dit[sp - 1] = e;
        D->vs[w] = s;
        D->cyc[sp] = w;
        if (D->ms[w] == D->mss) { D->ncyc = sp; return 1; }
        D->rch[D->nrch++] = w;
        D->dit[sp++] = D->off[w];
    }
    return 0;
}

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
    if (!R) return 0;
    int mk = D->mss;
    for (int paths = 0; paths < cap; paths++) {
        int vs = df_bump(D->vis, &D->fvis, 2L * D->n), sp = 0, end = -1;
        int *in = D->vis, *out = in + D->n;
        WORK_ADD(D, D->off[u + 1] - D->off[u]);
        for (int e = D->off[u]; e < D->off[u + 1]; e++) {
            int w = D->adj[e];
            if (!df_prefix(D, w, R) || df_fp(D, w) == DF_SRC || in[w] == vs) continue;
            in[w] = vs; D->fpar[2 * w] = -1; D->fstk[sp++] = 2 * w;
        }
        while (sp && end < 0) {
            int st = D->fstk[--sp], v = st >> 1;
            if (!(st & 1)) {   // v in: to v out, or back along the flow into v
                int p = df_fp(D, v);
                if (p == -1) p = v;
                if (p >= 0 && out[p] != vs) { out[p] = vs; D->fpar[2 * p + 1] = st; D->fstk[sp++] = 2 * p + 1; }
            } else {           // v out: the sink, a successor's in, or back to v in when v carries flow
                int f = df_fs(D, v);
                if (D->ms[v] == mk && f != DF_SNK) { end = st; break; }
                WORK_ADD(D, D->off[v + 1] - D->off[v]);
                for (int e = D->off[v]; e < D->off[v + 1]; e++) {
                    int w = D->adj[e];
                    if (!df_prefix(D, w, R) || w == f || in[w] == vs) continue;
                    in[w] = vs; D->fpar[2 * w] = st; D->fstk[sp++] = 2 * w;
                }
                if (df_fp(D, v) != -1 && in[v] != vs) { in[v] = vs; D->fpar[2 * v] = st; D->fstk[sp++] = 2 * v; }
            }
        }
        if (end < 0) return paths;
        df_fset(D, end >> 1); D->fsc[end >> 1] = DF_SNK;
        for (; D->fpar[end] != -1; end = D->fpar[end]) {   // augment back to the source
            int a = D->fpar[end], va = a >> 1, vc = end >> 1;
            if (va == vc) continue;   // v in <-> v out
            if (a & 1) { df_fset(D, va); D->fsc[va] = vc; df_fset(D, vc); D->fpd[vc] = va; }   // arc va -> vc
            else {   // the flow on vc -> va cancelled
                if (df_fp(D, va) == vc) D->fpd[va] = -1;
                if (df_fs(D, vc) == va) D->fsc[vc] = -1;
            }
        }
        df_fset(D, end >> 1); D->fpd[end >> 1] = DF_SRC;
    }
    return cap;
}

// One opening left. A path vertex cuts all cycles iff no earlier detour bypasses it.
// Resume each DFS row after its path arc. Completed subtrees reach no predecessor.
static int df_one(Dfvs *D) {
    int m = D->ncyc, s = D->vss, reach = 0, ncut = 0;
    long R = D->lab[D->last];
    for (int i = 1; i <= m; i++) { D->posc[D->cyc[i]] = i; D->vs[D->cyc[i]] = -s; }
    for (int i = 0; i < m; i++) {
        int v = D->cyc[i], e = D->dit[i], sp = 0;
        for (;;) {
            int end = D->off[v + 1];
            WORK_ADD(D, end - e);
            for (; e < end; e++) {
                int w = D->adj[e];
                if (!df_prefix(D, w, R) || D->vs[w] == s) continue;
                if (D->vs[w] == -s) { if (D->posc[w] > reach) reach = D->posc[w]; continue; }
                if (D->ms[w] == D->mss) { memset(D->iscut + i + 1, 0, m - i); return ncut; }
                D->vs[w] = s; D->rch[sp++] = w;
            }
            if (!sp) break;
            v = D->rch[--sp]; e = D->off[v];
        }
        ncut += (D->iscut[i + 1] = reach <= i + 1);
    }
    return ncut;
}

typedef struct { Dfvs *D; int u, left, tight, shuffle; } DfCut;
// With slack every opening fits. At a tight budget, try the next choice if the cut does not shrink.
static void df_offer(void *ctx, int u, int pass, Choice *c) {
    DfCut *p = ctx;
    Dfvs *D = p->D;
    for (int i = 1; i <= D->ncyc; i++) {
        int v = D->cyc[i];
        if (v < 0 || (p->left == 1 && !D->iscut[D->posc[v]])) continue;
        choice_rank(c, v, i, p->shuffle ? i : -D->dg[v]);
        if (p->shuffle) break;
    }
    int v = c->value;
    if (v < 0) return;
    D->lab[v] = -D->lab[v];
    if (p->tight && df_flow(D, u, p->left) >= p->left) {
        D->lab[v] = -D->lab[v];
        D->cyc[c->detail] = c->value = -1;
    }
}

static int df_take(void *ctx, int x, int y) {
    DfCut *p = ctx;
    Dfvs *D = p->D;
    int m = D->ncyc;
    if (!m) return RUIN_STOP;
    if (p->left == 1) {
        if (!df_one(D)) return RUIN_STOP;
        p->tight = 0;
    } else {
        int cut = df_flow(D, p->u, p->left + 1);
        if (cut > p->left) return RUIN_STOP;
        p->tight = cut == p->left;
        // Only a flow vertex can lower the cut. Filter before repricing changes the flow.
        if (p->tight) for (int i = 1; i <= m; i++) if (df_fp(D, D->cyc[i]) == -1) D->cyc[i] = -1;
    }
    p->shuffle = rng_below(&D->rng, 2);
    if (p->shuffle) ruin_block(D->cyc + 1, m, 0, &D->rng, rng_below);
    else WORK_ADD(D, m);
    Choice c = choice_complete(p, p->u, 0, m, df_offer, NULL);
    if (c.value < 0) return RUIN_STOP;
    p->left--;
    df_cycle(D, p->u);
    return c.value;
}

// u (of the set) into the order right after its last kept predecessor (first without one), the kept vertices it
// reaches below that one moved, in their order, to right after it
static void df_place(Dfvs *D, int u) {
    int k = D->nrch;
    WORK_ADD(D, k + 1);
    for (int i = 0; i < k; i++) { D->fl[2 * i] = D->lab[D->rch[i]]; D->fl[2 * i + 1] = D->rch[i]; }
    if (k > 1) qsort(D->fl, k, 2 * sizeof(long), df_cmp);
    for (int i = 0; i < k; i++) { int x = (int)D->fl[2 * i + 1]; D->nx[D->pv[x]] = D->nx[x]; D->pv[D->nx[x]] = D->pv[x]; }
    df_insert_after(D, D->last, u);
    for (int i = 0, b = u; i < k; i++) {   // back in after u, as kept vertices
        int x = (int)D->fl[2 * i + 1];
        D->ri[x] = D->nr; D->rem[D->nr++] = x;
        df_insert_after(D, b, x);
        b = x;
    }
}

// a closing of u with at most l openings; made when it succeeds (returns 1)
static int df_close(Dfvs *D, int u, int l) {
    int opened[DF_CL];
    Ruin b = {opened};
    for (int e = D->poff[u]; e < D->poff[u + 1]; e++) if (D->ri[D->padj[e]] < 0) {
        if (b.n == l) return 0;
        b.item[b.n++] = D->padj[e];
    }
    D->moves++;
    for (int i = 0; i < b.n; i++) D->lab[opened[i]] = -D->lab[opened[i]];
    if (df_cycle(D, u)) {
        DfCut p = {D, u, l - b.n};
        b = ruin_draw(b, p.left, 0, 0, &D->rng, &p, df_take);
        if (D->ncyc) {
            for (int i = 0; i < b.n; i++) D->lab[opened[i]] = -D->lab[opened[i]];
            return 0;
        }
    }
    ruin_rebuild(b, D, df_unlink, NULL);
    df_place(D, u);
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
    if (!D->it) for (int c = 2; c <= DF_CL; c++) D->prob[c] = exp(-(c - 1.0) / D->cT);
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
            if (!df_cycle(D, u)) { df_place(D, u); if (D->nr < D->bc) df_save(D); }
            if (!D->npool) { D->init = 0; D->fstar = D->bc; D->ips = D->nps = 0; }
            continue;
        }
        if (D->ips == D->nps) df_pass(D);
        int u = D->ps[D->ips++];
        if (D->ri[u] < 0) continue;
        int l = 1;
        if (D->nr < D->tv) {
            double p = 1.0 - rng_unit(&D->rng);
            for (int c = DF_CL; c > 1; c--) if (D->prob[c] > p) { l = c; break; }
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
    D->lab = calloc(n + 1, sizeof(long)); D->nx = malloc(sizeof(int) * (n + 1)); D->pv = malloc(sizeof(int) * (n + 1));
    D->rem = malloc(sizeof(int) * n); D->ri = malloc(sizeof(int) * n);
    D->dirty = calloc(n, 1); D->dl = malloc(sizeof(int) * n);
    D->fl = malloc(sizeof(long) * 2 * n);
    D->rng = seed * 2 + 1;
    for (int i = 0; i < 4; i++) rng_next(&D->rng);
    D->cT = T0; D->tend = tend; D->tlen = tlen; D->wbud = wbud;
    D->nx[n] = D->pv[n] = n; D->lab[n] = 0; D->nr = n;
    D->dg = malloc(sizeof(int) * n); D->poff = malloc(sizeof(int) * (n + 1));
    D->ms = calloc(n, sizeof(int)); D->vs = calloc(n, sizeof(int));
    D->rch = malloc(sizeof(int) * n); D->dit = malloc(sizeof(int) * n); D->cyc = malloc(sizeof(int) * n);
    D->fpd = malloc(sizeof(int) * n); D->fsc = malloc(sizeof(int) * n); D->fst = calloc(n, sizeof(int));
    D->vis = calloc(2L * n, sizeof(int));
    D->fpar = malloc(sizeof(int) * 2 * n); D->fstk = malloc(sizeof(int) * 2 * n);
    D->posc = malloc(sizeof(int) * n); D->iscut = malloc(n);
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
    void *c[] = {D->lab, D->nx, D->pv, D->rem, D->ri, D->bk, D->dirty, D->dl, D->fl,
                 D->dg, D->poff, D->padj, D->ms, D->vs, D->dit, D->cyc, D->rch, D->fpd,
                 D->fsc, D->fst, D->vis, D->fpar, D->fstk, D->posc, D->iscut,
                 D->ps, D->pool, D->pos, D->bydeg, D->tried};
    for (size_t i = 0; i < sizeof c / sizeof *c; i++) free(c[i]);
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
    if (!df_load(D, x)) return 0;
    for (int v = 0; v < D->n; v++) if (D->bk[v] != (D->ri[v] >= 0)) df_flip(D, v);   // the flips since the best
    if (D->nr < D->bc) df_save(D);
    if (D->init) { D->init = 0; D->fstar = D->bc; }   // the first state given up for x
    D->ips = D->nps = 0;
    return 1;
}
