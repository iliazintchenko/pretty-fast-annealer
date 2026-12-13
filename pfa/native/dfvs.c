// Directed feedback vertex set: the fewest vertices whose removal leaves a directed graph acyclic. pfa_dfvs_*().
// Reductions (Levy and Low, Lin and Jou): a self-loop puts its vertex in the set; a vertex of in- or out-degree 0
// leaves; one of in-degree 1 (out-degree 1) is contracted into its only predecessor (successor); arcs between strongly
// connected components, and arcs on no 2-cycle between the components of the graph without its 2-cycles (PIE), are
// dropped, as are dominated arcs (DOME); a vertex all of whose arcs are on 2-cycles with a clique of 2-cycles leaves,
// its neighbours in (CORE). The search (Galinier, Lemamou and Bouzidi's simulated annealing) keeps the other vertices
// in a topological order: a move inserts a vertex of the set into the order at one of Galinier's two positions (after
// its last predecessor or before its first successor), the neighbours against the order leave for the set; the change
// of size is their count less one, accepted at a temperature lowered by a factor after each stage of moves. With
// free_cap, a vertex that would push neighbours out first tries to go in free by moving the vertices its successors
// reach below its last predecessor to right after it. After `fails` stages without a smaller best, the walk goes back
// to its best and reheats. The order is a linked list with integer labels, relabelled locally when a gap closes.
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
    long *sl; int *sv;        // scratch: kept neighbours' labels, vertices
    int *ord, *deg;
    double T0, T, alpha;
    long stage, in_stage;
    int fails, max_fail, stage_fell;
    int free_cap, *vis, vst, *fs, *stk;
    long *fl;   // the free insertion: nodes searched at most; stamps; reached; stack
    uint64_t rng;
    long work, moves, accepted, restarts, frees;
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
    while (x != n && D->lab[x] - base <= j * j) { x = D->nx[x]; j++; }
    long gap = ((x == n ? DF_TOP : D->lab[x]) - base) / j;
    if (x == n && gap > (1L << 32)) gap = 1L << 32;
    int y = D->nx[a];
    for (long i = 1; i < j; i++) { D->lab[y] = base + i * gap; y = D->nx[y]; }
    D->work += j;
}

static void df_spread(Dfvs *D) {   // every label respaced
    int n = D->n;
    long i = 0;
    for (int v = D->nx[n]; v != n; v = D->nx[v]) D->lab[v] = ++i << 32;
    D->work += i;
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

// v's insertion: the neighbours against the order at the chosen position (returned) and the vertex to insert after
static int df_price(Dfvs *D, int v, int *after) {
    int n = D->n, k = 0;
    long *sl = D->sl;
    for (int e = D->ioff[v]; e < D->ioff[v + 1]; e++) {
        int u = D->iadj[e];
        if (D->ri[u] < 0) { sl[2 * k] = D->lab[u]; sl[2 * k + 1] = ((long)u << 1) | 1; k++; }
    }
    for (int e = D->off[v]; e < D->off[v + 1]; e++) {
        int w = D->adj[e];
        if (D->ri[w] < 0) { sl[2 * k] = D->lab[w]; sl[2 * k + 1] = (long)w << 1; k++; }
    }
    D->work += D->ioff[v + 1] - D->ioff[v] + D->off[v + 1] - D->off[v] + 1;
    if (!k) { *after = D->pv[n]; return 0; }
    if (k > 1) { qsort(sl, k, 2 * sizeof(long), df_cmp); D->work += k; }
    // gap g (0 .. k): after the first g neighbours; after the last predecessor, or before the first successor
    int lastin = 0, firstout = -1;
    for (int g = 1; g <= k; g++) {
        if (sl[2 * g - 1] & 1) lastin = g;
        else if (firstout < 0) firstout = g - 1;
    }
    if (firstout < 0) firstout = k;
    int bg = rng_below(&D->rng, 2) ? lastin : firstout;
    while (bg > 0 && bg < k && sl[2 * bg] == sl[2 * bg - 2]) bg++;   // not between a 2-cycle's two arcs
    int best = 0;   // conflicts: predecessors after the gap + successors before it
    for (int i = 0; i < k; i++) best += (sl[2 * i + 1] & 1) ? i >= bg : i < bg;
    // within the gap: right after its left neighbour, or right before its right neighbour
    int left = bg ? (int)(sl[2 * bg - 1] >> 1) : -1, right = bg < k ? (int)(sl[2 * bg + 1] >> 1) : -1;
    if (left < 0) *after = rng_below(&D->rng, 2) || right < 0 ? n : D->pv[right];
    else if (right < 0) *after = rng_below(&D->rng, 2) ? left : D->pv[n];
    else *after = rng_below(&D->rng, 2) ? left : D->pv[right];
    return best;
}

static void df_apply(Dfvs *D, int v, int after) {
    df_insert_after(D, after, v);
    long lv = D->lab[v];
    for (int e = D->ioff[v]; e < D->ioff[v + 1]; e++) { int u = D->iadj[e]; if (D->ri[u] < 0 && D->lab[u] > lv) df_unlink(D, u); }
    for (int e = D->off[v]; e < D->off[v + 1]; e++) { int w = D->adj[e]; if (D->ri[w] < 0 && D->lab[w] < lv) df_unlink(D, w); }
}

// v (of the set) into the order with no neighbour leaving, when the order can be changed so: the kept vertices reached
// from v's successors through labels up to its last predecessor's (none of them a predecessor) move, in their order,
// to right after v, placed after its last predecessor. Searches at most free_cap vertices; returns whether done.
static int df_free(Dfvs *D, int v) {
    int n = D->n, last = -1, k = 0, sp = 0;
    long hi = -1;
    for (int e = D->ioff[v]; e < D->ioff[v + 1]; e++) { int u = D->iadj[e]; if (D->ri[u] < 0 && D->lab[u] > hi) { hi = D->lab[u]; last = u; } }
    if (last < 0) return 0;
    if (++D->vst == 0x7fffffff) { memset(D->vis, 0, sizeof(int) * n); D->vst = 1; }
    for (int e = D->ioff[v]; e < D->ioff[v + 1]; e++) { int u = D->iadj[e]; if (D->ri[u] < 0) D->vis[u] = -D->vst; }   // predecessors
    for (int e = D->off[v]; e < D->off[v + 1]; e++) {
        int w = D->adj[e];
        if (D->ri[w] >= 0) continue;
        if (D->vis[w] == -D->vst) return 0;
        if (D->lab[w] < hi) {
            if (D->vis[w] != D->vst) { D->vis[w] = D->vst; D->stk[sp++] = w; D->fs[k++] = w; }
        }
    }
    while (sp) {
        int x = D->stk[--sp];
        D->work += D->off[x + 1] - D->off[x] + 1;
        for (int e = D->off[x]; e < D->off[x + 1]; e++) {
            int w = D->adj[e];
            if (D->ri[w] >= 0 || D->vis[w] == D->vst) continue;
            if (D->vis[w] == -D->vst) return 0;
            if (D->lab[w] >= hi) continue;
            if (k >= D->free_cap) return 0;
            D->vis[w] = D->vst; D->stk[sp++] = w; D->fs[k++] = w;
        }
    }
    for (int i = 0; i < k; i++) { D->fl[2 * i] = D->lab[D->fs[i]]; D->fl[2 * i + 1] = D->fs[i]; }
    qsort(D->fl, k, 2 * sizeof(long), df_cmp);
    for (int i = 0; i < k; i++) D->fs[i] = (int)D->fl[2 * i + 1];
    D->work += k;
    for (int i = 0; i < k; i++) { int x = D->fs[i]; D->nx[D->pv[x]] = D->nx[x]; D->pv[D->nx[x]] = D->pv[x]; }
    df_insert_after(D, last, v);
    int a = v;
    for (int i = 0; i < k; i++) {   // back in, after v, as kept vertices
        int x = D->fs[i];
        D->ri[x] = D->nr; D->rem[D->nr++] = x;
        df_insert_after(D, a, x);
        a = x;
    }
    D->frees++;
    return 1;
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

void *pfa_dfvs_new(int n, const int *off, const int *adj, const int *ioff, const int *iadj, uint64_t seed,
                   double T0, double alpha, double stage, int max_fail, int free_cap) {
    Dfvs *D = calloc(1, sizeof(Dfvs));
    D->n = n; D->off = off; D->adj = adj; D->ioff = ioff; D->iadj = iadj;
    D->lab = malloc(sizeof(long) * (n + 1)); D->nx = malloc(sizeof(int) * (n + 1)); D->pv = malloc(sizeof(int) * (n + 1));
    D->rem = malloc(sizeof(int) * n); D->ri = malloc(sizeof(int) * n);
    D->bk = malloc(n); D->dirty = calloc(n, 1); D->dl = malloc(sizeof(int) * n);
    D->ord = malloc(sizeof(int) * n); D->deg = malloc(sizeof(int) * n);
    int dmax = 1;
    for (int v = 0; v < n; v++) {
        int d = off[v + 1] - off[v] + ioff[v + 1] - ioff[v];
        if (d > dmax) dmax = d;
    }
    D->sl = malloc(sizeof(long) * 2 * dmax);
    D->rng = seed * 2 + 1;
    for (int i = 0; i < 4; i++) rng_next(&D->rng);
    D->T0 = D->T = T0; D->alpha = alpha; D->stage = (long)(stage * n) > 1 ? (long)(stage * n) : 1;
    D->max_fail = max_fail; D->free_cap = free_cap;
    D->vis = calloc(n, sizeof(int)); D->fs = malloc(sizeof(int) * n); D->stk = malloc(sizeof(int) * n); D->fl = malloc(sizeof(long) * 2 * n);
    memset(D->bk, 1, n);
    df_load(D, D->bk);   // every vertex in the set
    D->bc = n;
    return D;
}

void pfa_dfvs_free(void *h) {
    Dfvs *D = h;
    free(D->lab); free(D->nx); free(D->pv); free(D->rem); free(D->ri); free(D->bk); free(D->dirty); free(D->dl);
    free(D->ord); free(D->deg); free(D->sl); free(D->vis); free(D->fs); free(D->stk); free(D->fl); free(D);
}

long pfa_dfvs_work(void *h) { return ((Dfvs *)h)->work; }

// books: moves, accepted, restarts, work, free insertions
void pfa_dfvs_books(void *h, int64_t *out) {
    Dfvs *D = h;
    out[0] = D->moves; out[1] = D->accepted; out[2] = D->restarts; out[3] = D->work; out[4] = D->frees;
}

long pfa_dfvs_best(void *h, int *out) {
    Dfvs *D = h;
    for (int v = 0; v < D->n; v++) out[v] = D->bk[v];
    return D->bc;
}

// annealing moves until `left` more counted work; returns the best size
long pfa_dfvs_slice(void *h, long left) {
    Dfvs *D = h;
    long until = D->work + (left > 0 ? left : 1);
    if (!D->bc) { D->work = until; return 0; }
    while (D->work < until && D->bc > 0) {
        int v = D->rem[rng_below(&D->rng, D->nr)], after;
        int c = df_price(D, v, &after);
        D->moves++;
        if (c && D->free_cap && df_free(D, v)) {
            D->accepted++;
            if (D->nr < D->bc) { df_save(D); D->stage_fell = 1; }
        } else if (c <= 1 || exp(-(double)(c - 1) / D->T) > rng_unit(&D->rng)) {
            df_apply(D, v, after);
            D->accepted++;
            if (D->nr < D->bc) { df_save(D); D->stage_fell = 1; }
        }
        if (++D->in_stage >= D->stage) {
            D->in_stage = 0; D->T *= D->alpha;
            D->fails = D->stage_fell ? 0 : D->fails + 1;
            D->stage_fell = 0;
            if (D->fails >= D->max_fail) {   // back to the best, reheated
                df_load(D, D->bk);
                D->T = D->T0; D->fails = 0; D->restarts++;
            }
        }
    }
    return D->bc;
}

// the walk <- x (a set of size s, 1 in it) when s is below the walk's current size; returns whether taken
int pfa_dfvs_take(void *h, const int *x, long s) {
    Dfvs *D = h;
    if (s >= D->nr) return 0;
    char *c = malloc(D->n);
    for (int v = 0; v < D->n; v++) c[v] = x[v] != 0;
    int ok = df_load(D, c);
    free(c);
    if (!ok) return 0;
    for (int v = 0; v < D->n; v++) if (D->bk[v] != (D->ri[v] >= 0)) df_flip(D, v);   // the flips since the best
    if (D->nr < D->bc) df_save(D);
    return 1;
}
