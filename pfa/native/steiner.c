// Steiner trees in graphs: a reduction presolve, pfa_steiner_reduce(); walks of local search, pfa_steiner_*().
// The state is the set of tree vertices (the terminals and the Steiner nodes); the tree is the minimum spanning tree of
// the subgraph they induce, with non-terminal leaves pruned. The moves, as in the literature (Uchoa and Werneck's local
// searches; key paths and key vertices as Duin and Voss define them):
//   key-path exchange    a key path (between key vertices, through Steiner nodes of degree 2) is removed and the two
//                        parts are joined again by the shortest path between them, when shorter
//   key-vertex elimination  a Steiner node of degree 3 or more and its key paths are removed and the parts joined again
//                        by shortest paths, one at a time from the first part, when the sum is shorter
//   Steiner-node insertion  a vertex outside with two or more tree neighbours is added, when the new spanning tree is
//                        shorter (Kruskal over the tree's edges and its own)
// A walk descends with the three until none gains, then kicks from its best: a local kick (key paths replaced, then a
// descent reading only candidates near a change), or a descent under weights drawn with noise (each edge times
// 1 + U(0, sigma)) and again under the true weights. A descent cut at a slice's end goes on at the next. The first state is
// Mehlhorn's distance-network tree (one Dijkstra from every terminal), with noise on every lane but the first.
// The fold: the union of two vertex sets, its spanning tree, pruned, then the descent.
// The work clock counts heap operations and edges scanned.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

typedef struct { double d; int v; } StH;

typedef struct {
    int n, m, nt;
    int *off, *to, *eid;          // adjacency, 2 m entries
    int *eu, *ev; double *w;      // the edges, their true weights
    uint8_t *term; int *terms;
    uint64_t rng, work, stop;
    double *wt, *noisy;           // the weights the search reads now (w or noisy)
    // the state and its tree
    uint8_t *in; int *vl, k;      // tree vertices: mask, list, count
    int *loc;                     // a tree vertex's index in vl
    int *te, nte; double cost;    // tree edges, their count, their weight under wt
    int *toff, *tnb, *ted;        // the tree's adjacency, local indices
    int *par, *pe, *tin, *tout, *pre;   // rooted at terms[0]: parent, parent edge, preorder index and last of its subtree, preorder list
    // the walk's best
    uint8_t *bin; double bcost; int has;
    // scratch
    double *dist; int *pred, *st; int stamp;
    StH *heap; int hn, hcap;
    int *mk; int mks;
    int *uf, *cand, *lst, *lst2, *comp;
    int kb_lo, kb_hi, srcB;
    double *tw; int *ord;
    double sigma;
    uint8_t *dirty; int *dq, ndq, dl, force;   // don't-look bits: vertices near a change; the passes read only candidates touching one (dl)
    int local, moves, phase;
    int pkind, ppos, pn, pany; // the descent under way: the move of its pass, the next candidate, their count, a gain in this round   // phase: 0 a kick (or the first state) next; 1 the descent under noise; 2 under the true weights; 3 after a local kick          // the share of local kicks in 1/1000; the moves on (bit 0 key paths, 1 key vertices, 2 insertion)
    long steps, kicks, gains[3];
} StW;

static inline int st_over(StW *W) { return W->work >= W->stop; }
static inline double st_eps(double c) { return 1e-9 * (c > 1 ? c : 1); }

static void st_push(StW *W, double d, int v) {
    if (W->hn == W->hcap) { W->hcap *= 2; W->heap = realloc(W->heap, sizeof(StH) * W->hcap); if (!W->heap) abort(); }
    int i = W->hn++;
    while (i > 0) { int p = (i - 1) >> 1; if (W->heap[p].d <= d) break; W->heap[i] = W->heap[p]; i = p; }
    W->heap[i].d = d; W->heap[i].v = v; W->work++;
}
static StH st_pop(StW *W) {
    StH top = W->heap[0], x = W->heap[--W->hn]; int i = 0, n = W->hn;
    while (1) { int c = 2 * i + 1; if (c >= n) break; if (c + 1 < n && W->heap[c + 1].d < W->heap[c].d) c++; if (W->heap[c].d >= x.d) break; W->heap[i] = W->heap[c]; i = c; }
    if (n) W->heap[i] = x;
    W->work++;
    return top;
}
static inline int uf_find(int *uf, int x) { while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; } return x; }

// The tree of the state: Prim over the subgraph `in` induces, from terms[0]; vertices it cannot reach leave the
// state; non-terminal leaves are pruned; then the tree's adjacency and its rooting.
static void st_rebuild(StW *W) {
    int n = W->n, r = W->terms[0];
    int s = ++W->stamp; W->hn = 0;
    W->dist[r] = 0; W->st[r] = s; W->pred[r] = -1; st_push(W, 0, r);
    int k = 0;
    while (W->hn) {
        StH h = st_pop(W); int v = h.v;
        if (W->st[v] != s || h.d > W->dist[v]) continue;
        W->st[v] = -s; W->vl[k++] = v;   // -s: done
        for (int a = W->off[v]; a < W->off[v + 1]; a++) {
            int u = W->to[a]; W->work++;
            if (!W->in[u] || W->st[u] == -s) continue;
            double c = W->wt[W->eid[a]];
            if (W->st[u] != s || c < W->dist[u]) { W->st[u] = s; W->dist[u] = c; W->pred[u] = W->eid[a]; st_push(W, c, u); }
        }
    }
    for (int i = 0; i < W->nt; i++) if (W->st[W->terms[i]] != -s) abort();   // the terminals are always joined
    for (int i = 0; i < k; i++) W->mk[W->vl[i]] = 0;
    // the in-mask is the vertices reached; degrees from the parent edges
    for (int i = 0; i < k; i++) { int v = W->vl[i]; if (W->pred[v] >= 0) { W->mk[W->eu[W->pred[v]]]++; W->mk[W->ev[W->pred[v]]]++; } }
    int kk = 0;
    for (int v = 0; v < n; v++) if (W->in[v] && W->st[v] != -s) W->in[v] = 0;
    // prune: a queue of non-terminal leaves; a removed vertex's tree edge is its pred or a child's pred
    int *q = W->cand, qh = 0, qt = 0;
    for (int i = 0; i < k; i++) { int v = W->vl[i]; if (!W->term[v] && W->mk[v] <= 1) q[qt++] = v; }
    while (qh < qt) {
        int v = q[qh++]; if (!W->in[v]) continue;
        W->in[v] = 0;
        // its one remaining tree neighbour: its parent if its pred edge stands, else the child whose pred is to v
        for (int a = W->off[v]; a < W->off[v + 1]; a++) {
            int u = W->to[a], e = W->eid[a]; W->work++;
            if (!W->in[u]) continue;
            if (W->pred[v] == e || W->pred[u] == e) { if (--W->mk[u] <= 1 && !W->term[u]) q[qt++] = u; }
        }
    }
    for (int i = 0; i < k; i++) if (W->in[W->vl[i]]) W->vl[kk++] = W->vl[i];
    W->k = k = kk;
    for (int i = 0; i < k; i++) W->loc[W->vl[i]] = i;
    // tree edges: each kept vertex's pred whose other end is kept
    W->nte = 0; W->cost = 0;
    int *deg = W->tout;   // scratch for degrees
    for (int i = 0; i <= k; i++) W->toff[i] = 0;
    for (int i = 0; i < k; i++) {
        int v = W->vl[i], e = W->pred[v];
        if (e < 0) continue;
        W->te[W->nte++] = e; W->cost += W->wt[e];
        W->toff[W->loc[W->eu[e]] + 1]++; W->toff[W->loc[W->ev[e]] + 1]++;
    }
    for (int i = 0; i < k; i++) W->toff[i + 1] += W->toff[i];
    for (int i = 0; i < k; i++) deg[i] = W->toff[i];
    for (int j = 0; j < W->nte; j++) {
        int e = W->te[j], a = W->loc[W->eu[e]], b = W->loc[W->ev[e]];
        W->tnb[deg[a]] = b; W->ted[deg[a]++] = e; W->tnb[deg[b]] = a; W->ted[deg[b]++] = e;
    }
    // rooting: preorder by an explicit stack
    int *stk = W->cand, sp = 0, t = 0;
    int r0 = W->loc[r]; W->par[r0] = -1; W->pe[r0] = -1; stk[sp++] = r0;
    while (sp) {
        int i = stk[--sp]; W->tin[i] = t; W->pre[t++] = i;
        for (int a = W->toff[i]; a < W->toff[i + 1]; a++) { int j = W->tnb[a]; if (j == W->par[i]) continue; W->par[j] = i; W->pe[j] = W->ted[a]; stk[sp++] = j; }
    }
    if (t != k) abort();
    for (int p = k - 1; p >= 0; p--) { int i = W->pre[p]; W->tout[i] = W->tin[i]; }
    for (int p = k - 1; p >= 0; p--) { int i = W->pre[p], j = W->par[i]; if (j >= 0 && W->tout[i] > W->tout[j]) W->tout[j] = W->tout[i]; }
    W->work += 4 * (uint64_t)k;
}

static inline int st_tdeg(StW *W, int i) { return W->toff[i + 1] - W->toff[i]; }
static inline int st_key(StW *W, int i) { return W->term[W->vl[i]] || st_tdeg(W, i) >= 3; }
static double st_true_cost(StW *W) { double c = 0; for (int j = 0; j < W->nte; j++) c += W->w[W->te[j]]; return c; }

// Dijkstra from the vertices marked source (mk == s) to the first vertex `target` accepts, under bound; returns the
// distance (INFINITY: none below bound) and the vertex in *hit; pred holds the path.
static double st_dijkstra(StW *W, const int *src, int ns, int (*target)(StW *, int), double bound, int *hit) {
    int s = ++W->stamp; W->hn = 0;
    for (int i = 0; i < ns; i++) { int v = src[i]; W->st[v] = s; W->dist[v] = 0; W->pred[v] = -1; st_push(W, 0, v); }
    while (W->hn) {
        StH h = st_pop(W); int v = h.v;
        if (h.d > W->dist[v] || W->st[v] != s) continue;
        if (h.d >= bound) break;
        if (target(W, v)) { *hit = v; return h.d; }
        W->st[v] = s; W->dist[v] = h.d;
        for (int a = W->off[v]; a < W->off[v + 1]; a++) {
            int u = W->to[a]; double d = h.d + W->wt[W->eid[a]]; W->work++;
            if (d >= bound || (W->force && W->mk[u] == W->mks - 1)) continue;
            if (W->st[u] != s || d < W->dist[u]) { W->st[u] = s; W->dist[u] = d; W->pred[u] = v; st_push(W, d, u); }
        }
    }
    return INFINITY;
}

// the marks of a candidate: mk[v] = mks + c for a tree vertex v in part c (0 the sources), mks - 1 for a removed one
static int st_tgt_other(StW *W, int v) { return W->in[v] && W->mk[v] > W->mks; }
// key-path exchange's target: a tree vertex, not removed, on the side other than the sources' (B: subtree of lo .. hi)
static int st_tgt_side(StW *W, int v) {
    if (!W->in[v] || W->mk[v] == W->mks - 1) return 0;
    int t = W->tin[W->loc[v]], inB = t >= W->kb_lo && t <= W->kb_hi;
    return inB != W->srcB;
}
static void st_path_in(StW *W, int v) { while (v >= 0) { W->in[v] = 1; v = W->pred[v]; } }   // the path from v back to a source into the state
static int st_newmark(StW *W, int step) { W->mks += step; if (W->mks > 0x3fffffff || W->mks < 64) W->mks = 64; return W->mks; }
static void st_touch(StW *W, int v) {   // v and its neighbours are near a change
    if (!W->dirty[v]) { W->dirty[v] = 1; W->dq[W->ndq++] = v; }
    for (int a = W->off[v]; a < W->off[v + 1]; a++) { int u = W->to[a]; if (!W->dirty[u]) { W->dirty[u] = 1; W->dq[W->ndq++] = u; } }
    W->work += W->off[v + 1] - W->off[v];
}
static void st_clean(StW *W) { for (int i = 0; i < W->ndq; i++) W->dirty[W->dq[i]] = 0; W->ndq = 0; }
static void st_shuffle(StW *W, int *a, int n) { for (int i = n - 1; i > 0; i--) { int j = rng_below(&W->rng, i + 1), t = a[i]; a[i] = a[j]; a[j] = t; } }

// Key-path exchange for the key path whose bottom is tree vertex v (global index); 1 if made.
static int st_try_keypath(StW *W, int v) {
    if (!W->in[v]) return 0;
    int b = W->loc[v], k = W->k;
    if (W->par[b] < 0 || !st_key(W, b)) return 0;
    int j = b, ni = 0; double c = W->wt[W->pe[j]]; j = W->par[j];
    while (!st_key(W, j)) { W->cand[ni++] = j; c += W->wt[W->pe[j]]; j = W->par[j]; }
    int sizeB = W->tout[b] - W->tin[b] + 1, sizeA = k - sizeB - ni;
    int s = st_newmark(W, 64), ns = 0;
    for (int q = 0; q < ni; q++) W->mk[W->vl[W->cand[q]]] = s - 1;
    W->kb_lo = W->tin[b]; W->kb_hi = W->tout[b]; W->srcB = sizeB <= sizeA;
    if (W->srcB) for (int p = W->kb_lo; p <= W->kb_hi; p++) W->comp[ns++] = W->vl[W->pre[p]];
    else for (int p = 0; p < k; p++) { if (p == W->kb_lo) { p = W->kb_hi; continue; } int u = W->vl[W->pre[p]]; if (W->mk[u] != s - 1) W->comp[ns++] = u; }
    W->work += ns;
    int hit;
    double d = st_dijkstra(W, W->comp, ns, st_tgt_side, W->force ? INFINITY : c - st_eps(W->cost), &hit);
    if (d == INFINITY) return 0;
    for (int q = 0; q < ni; q++) { int u = W->vl[W->cand[q]]; W->in[u] = 0; st_touch(W, u); }
    st_touch(W, v); st_touch(W, W->vl[j]);
    for (int u = hit; u >= 0; u = W->pred[u]) { W->in[u] = 1; st_touch(W, u); }
    double c0 = W->cost; st_rebuild(W);
    if (W->force) return 1;
    if (!(W->cost < c0 - st_eps(c0))) abort();   // a shorter join always gives a shorter tree
    W->gains[0]++;
    return 1;
}

// Key-vertex elimination of tree vertex v (global index); 1 if made.
static int st_try_keyvertex(StW *W, int v) {
    if (!W->in[v] || W->term[v]) return 0;
    int x = W->loc[v], k = W->k;
    if (st_tdeg(W, x) < 3) return 0;
    int s = st_newmark(W, 64), nb = 0, ni = 0; double c = 0;
    // removed: x, the interior of its paths up and down; parts: above, and each subtree at a down path's bottom
    W->cand[ni++] = x;
    int j = x;
    c += W->wt[W->pe[j]]; j = W->par[j];
    while (!st_key(W, j)) { W->cand[ni++] = j; c += W->wt[W->pe[j]]; j = W->par[j]; }
    int top = W->cand[ni - 1];   // the vertex below the upper key vertex: above = outside subtree(top)
    int *bot = W->ord;
    for (int a = W->toff[x]; a < W->toff[x + 1]; a++) {
        int y = W->tnb[a]; if (y == W->par[x]) continue;
        c += W->wt[W->ted[a]];
        while (!st_key(W, y)) { W->cand[ni++] = y; int z = -1; for (int b2 = W->toff[y]; b2 < W->toff[y + 1]; b2++) if (W->tnb[b2] != W->par[y]) { z = W->tnb[b2]; c += W->wt[W->ted[b2]]; } y = z; }
        bot[nb++] = y;
    }
    if (nb + 1 > 60) return 0;
    for (int q = 0; q < ni; q++) W->mk[W->vl[W->cand[q]]] = s - 1;
    int ns = 0;
    for (int p = 0; p < k; p++) {
        int i = W->pre[p], u = W->vl[i];
        if (p >= W->tin[top] && p <= W->tout[top]) {
            if (W->mk[u] == s - 1) continue;
            int part = 0;
            for (int q = 0; q < nb; q++) if (p >= W->tin[bot[q]] && p <= W->tout[bot[q]]) { part = q + 1; break; }
            if (!part) abort();
            W->mk[u] = s + part;
        } else { W->mk[u] = s; W->comp[ns++] = u; }
    }
    W->work += (uint64_t)k;
    // join the parts one at a time, each by the shortest path from all joined so far
    double spent = 0; int added = 0;
    int *path = W->uf;   // vertices put in
    for (int r = 0; r < nb; r++) {
        int hit; double d = st_dijkstra(W, W->comp, ns, st_tgt_other, c - spent - st_eps(W->cost), &hit);
        if (d == INFINITY) return 0;
        spent += d;
        int part = W->mk[hit] - s, b = bot[part - 1];
        for (int u = W->pred[hit]; u >= 0; u = W->pred[u]) {
            if (W->mk[u] == s && W->in[u]) continue;
            if (!W->in[u] || W->mk[u] == s - 1) path[added++] = u;
            if (W->mk[u] != s) { W->mk[u] = s; W->comp[ns++] = u; }
        }
        for (int p = W->tin[b]; p <= W->tout[b]; p++) { int u = W->vl[W->pre[p]]; W->mk[u] = s; W->comp[ns++] = u; }
        W->work += W->tout[b] - W->tin[b] + 1;
    }
    for (int q = 0; q < ni; q++) { int u = W->vl[W->cand[q]]; W->in[u] = 0; st_touch(W, u); }
    for (int q = 0; q < added; q++) { W->in[path[q]] = 1; st_touch(W, path[q]); }
    double c0 = W->cost; st_rebuild(W);
    if (!(W->cost < c0 - st_eps(c0))) abort();
    W->gains[1]++;
    return 1;
}

// the tree's edges by weight into ord (heap sort)
static void st_sort_tree(StW *W) {
    int n = W->nte; int *a = W->ord; double *wt = W->wt;
    memcpy(a, W->te, sizeof(int) * n);
    for (int i = n / 2 - 1; i >= 0; i--) { int r = i; while (1) { int c = 2 * r + 1; if (c >= n) break; if (c + 1 < n && wt[a[c + 1]] > wt[a[c]]) c++; if (wt[a[c]] <= wt[a[r]]) break; int t = a[c]; a[c] = a[r]; a[r] = t; r = c; } }
    for (int e = n - 1; e > 0; e--) { int t = a[0]; a[0] = a[e]; a[e] = t; int r = 0; while (1) { int c = 2 * r + 1; if (c >= e) break; if (c + 1 < e && wt[a[c + 1]] > wt[a[c]]) c++; if (wt[a[c]] <= wt[a[r]]) break; t = a[c]; a[c] = a[r]; a[r] = t; r = c; } }
    W->work += (uint64_t)n * 8;
}

// Steiner-node insertion of vertex u outside the tree (ord holds the tree's edges by weight); 1 if made.
static int st_try_insert(StW *W, int u) {
    if (W->in[u]) return 0;
    int k = W->k, d = 0;
    for (int a = W->off[u]; a < W->off[u + 1]; a++) if (W->in[W->to[a]]) { W->comp[d] = W->loc[W->to[a]]; W->tw[d++] = W->wt[W->eid[a]]; }
    W->work += W->off[u + 1] - W->off[u];
    if (d < 2) return 0;
    for (int i = 1; i < d; i++) { double x = W->tw[i]; int y = W->comp[i], j = i - 1; while (j >= 0 && W->tw[j] > x) { W->tw[j + 1] = W->tw[j]; W->comp[j + 1] = W->comp[j]; j--; } W->tw[j + 1] = x; W->comp[j + 1] = y; }
    // a gain needs some r >= 2 with the r lightest own edges under r - 1 times the heaviest tree edge
    double maxw = W->wt[W->ord[W->nte - 1]], sum = W->tw[0]; int hope = 0;
    for (int r = 2; r <= d; r++) { sum += W->tw[r - 1]; if (sum < (r - 1) * maxw) { hope = 1; break; } }
    if (!hope) return 0;
    int *uf = W->uf;   // Kruskal over the tree's edges and u's (u is local index k)
    for (int i = 0; i <= k; i++) uf[i] = i;
    double c = 0; int ia = 0, ib = 0, joined = 0;
    while (joined < k) {
        int fromu = ib < d && (ia >= W->nte || W->tw[ib] < W->wt[W->ord[ia]]);
        int a, b; double x;
        if (fromu) { a = k; b = W->comp[ib]; x = W->tw[ib++]; }
        else { int e = W->ord[ia++]; a = W->loc[W->eu[e]]; b = W->loc[W->ev[e]]; x = W->wt[e]; }
        int ra = uf_find(uf, a), rb = uf_find(uf, b);
        if (ra == rb) continue;
        uf[ra] = rb; c += x; joined++;
        if (c >= W->cost - st_eps(W->cost)) break;
    }
    W->work += (uint64_t)(ia + ib) * 2 + k;
    if (joined < k || !(c < W->cost - st_eps(W->cost))) return 0;
    W->in[u] = 1; st_touch(W, u);
    double c0 = W->cost; st_rebuild(W);
    if (!(W->cost < c0 - st_eps(c0))) abort();
    W->gains[2]++;
    st_sort_tree(W);
    return 1;
}

// A pass of a move: its candidates, collected once in a random order into lst2 (each checked again when its turn
// comes).
static int st_collect(StW *W, int kind) {
    int nc = 0, k = W->k;
    if (kind == 0) { for (int i = 0; i < k; i++) if (W->par[i] >= 0 && st_key(W, i)) W->lst[nc++] = W->vl[i]; }
    else if (kind == 1) { for (int i = 0; i < k; i++) if (!W->term[W->vl[i]] && st_tdeg(W, i) >= 3) W->lst[nc++] = W->vl[i]; }
    else {
        int s = ++W->stamp;
        for (int i = 0; i < k; i++) {
            int v = W->vl[i];
            for (int a = W->off[v]; a < W->off[v + 1]; a++) {
                int u = W->to[a];
                if (W->in[u]) continue;
                if (W->st[u] != s) { W->st[u] = s; W->pred[u] = 0; }
                if (++W->pred[u] == 2) W->lst[nc++] = u;
            }
            W->work += W->off[v + 1] - W->off[v];
        }
    }
    W->work += k;
    if (W->dl) {   // only candidates touching a vertex near a change
        int c2 = 0;
        for (int p = 0; p < nc; p++) {
            int v = W->lst[p], hot = W->dirty[v];
            if (!hot && kind < 2) {
                int i = W->loc[v];
                if (kind == 0 || W->par[i] >= 0) { int j = W->par[i]; while (!hot) { hot = W->dirty[W->vl[j]]; if (st_key(W, j)) break; j = W->par[j]; } }
                if (kind == 1) for (int a = W->toff[i]; a < W->toff[i + 1] && !hot; a++) {
                    int y = W->tnb[a]; if (y == W->par[i]) continue;
                    while (!hot) { hot = W->dirty[W->vl[y]]; if (st_key(W, y)) break; int z = -1; for (int b2 = W->toff[y]; b2 < W->toff[y + 1]; b2++) if (W->tnb[b2] != W->par[y]) z = W->tnb[b2]; y = z; }
                }
            }
            if (hot) W->lst[c2++] = v;
        }
        W->work += nc; nc = c2;
    }
    st_shuffle(W, W->lst, nc);
    memcpy(W->lst2, W->lst, sizeof(int) * nc);
    return nc;
}

static void st_descent_new(StW *W) { W->pkind = 0; W->pn = -1; W->ppos = 0; W->pany = 0; }

// The descent: passes of the moves in turn until a round of the three gains nothing. A descent cut at the slice's end
// goes on from the candidate it reached. Returns 1 when it is done.
static int st_descend(StW *W) {
    while (!st_over(W)) {
        if (W->pkind == 3) {
            if (!W->pany) { st_clean(W); return 1; }
            W->pkind = 0; W->pany = 0;
        }
        if (W->pn < 0) {
            if (!(W->moves >> W->pkind & 1)) { W->pkind++; continue; }
            W->pn = st_collect(W, W->pkind); W->ppos = 0;
            if (W->pkind == 2 && W->pn && W->nte) st_sort_tree(W);
        }
        if (W->ppos < W->pn) {
            int v = W->lst2[W->ppos++];
            W->pany |= W->pkind == 0 ? st_try_keypath(W, v) : W->pkind == 1 ? st_try_keyvertex(W, v) : st_try_insert(W, v);
        }
        if (W->ppos >= W->pn) { W->pkind++; W->pn = -1; }
    }
    return 0;
}

// Mehlhorn's tree: one Dijkstra from every terminal under wt, the distance network's spanning tree by Kruskal over
// the edges between Voronoi regions, its paths put in the state.
static void st_mehlhorn(StW *W) {
    int n = W->n, m = W->m, s = ++W->stamp; W->hn = 0;
    int *base = W->comp;
    for (int i = 0; i < W->nt; i++) { int v = W->terms[i]; W->st[v] = s; W->dist[v] = 0; W->pred[v] = -1; base[v] = i; st_push(W, 0, v); }
    while (W->hn) {
        StH h = st_pop(W); int v = h.v;
        if (h.d > W->dist[v]) continue;
        for (int a = W->off[v]; a < W->off[v + 1]; a++) {
            int u = W->to[a]; double d = h.d + W->wt[W->eid[a]]; W->work++;
            if (W->st[u] != s || d < W->dist[u]) { W->st[u] = s; W->dist[u] = d; W->pred[u] = v; base[u] = base[v]; st_push(W, d, u); }
        }
    }
    int nb = 0; int *be = W->lst;
    for (int e = 0; e < m; e++) if (W->st[W->eu[e]] == s && W->st[W->ev[e]] == s && base[W->eu[e]] != base[W->ev[e]]) { be[nb] = e; W->tw[nb++] = W->dist[W->eu[e]] + W->wt[e] + W->dist[W->ev[e]]; }
    // sort the boundary edges by their path length (heap sort on an index)
    int *a = W->ord; for (int i = 0; i < nb; i++) a[i] = i;
    double *x = W->tw;
    for (int i = nb / 2 - 1; i >= 0; i--) { int r = i; while (1) { int c = 2 * r + 1; if (c >= nb) break; if (c + 1 < nb && x[a[c + 1]] > x[a[c]]) c++; if (x[a[c]] <= x[a[r]]) break; int t = a[c]; a[c] = a[r]; a[r] = t; r = c; } }
    for (int e = nb - 1; e > 0; e--) { int t = a[0]; a[0] = a[e]; a[e] = t; int r = 0; while (1) { int c = 2 * r + 1; if (c >= e) break; if (c + 1 < e && x[a[c + 1]] > x[a[c]]) c++; if (x[a[c]] <= x[a[r]]) break; t = a[c]; a[c] = a[r]; a[r] = t; r = c; } }
    W->work += (uint64_t)m + (uint64_t)nb * 8;
    memset(W->in, 0, n);
    for (int i = 0; i < W->nt; i++) { W->uf[i] = i; W->in[W->terms[i]] = 1; }
    int joined = 0;
    for (int i = 0; i < nb && joined < W->nt - 1; i++) {
        int e = be[a[i]], u = W->eu[e], v = W->ev[e];
        int ru = uf_find(W->uf, base[u]), rv = uf_find(W->uf, base[v]);
        if (ru == rv) continue;
        W->uf[ru] = rv; joined++;
        for (int y = u; y >= 0; y = W->pred[y]) W->in[y] = 1;
        for (int y = v; y >= 0; y = W->pred[y]) W->in[y] = 1;
    }
    if (joined != W->nt - 1) abort();
}

static void st_noise(StW *W, double sigma) {
    for (int e = 0; e < W->m; e++) W->noisy[e] = W->w[e] * (1.0 + sigma * ((rng_next(&W->rng) >> 11) * 0x1.0p-53));
    W->work += W->m;
    W->wt = W->noisy;
}

static void st_keep(StW *W) {   // the state, under the true weights, to the walk's best if lower
    double c = st_true_cost(W);
    if (!W->has || c < W->bcost - st_eps(W->bcost)) { W->bcost = c; memcpy(W->bin, W->in, W->n); W->has = 1; }
}

// The local kick: from the walk's best, 1 to 3 key paths drawn at random are each replaced by the shortest path
// that avoids their interior, longer or not; the descent that follows reads only candidates near the changes.
static void st_kick_local(StW *W) {
    memcpy(W->in, W->bin, W->n); W->wt = W->w; st_rebuild(W); st_clean(W);
    int r = 1 + rng_below(&W->rng, 3);
    for (int t = 0; t < r && W->k > 1; t++) {
        int i = rng_below(&W->rng, W->k), tries = 0;
        while ((W->par[i] < 0 || !st_key(W, i)) && tries++ < 64) i = rng_below(&W->rng, W->k);
        if (W->par[i] < 0 || !st_key(W, i)) break;
        W->force = 1; double c = W->cost;
        W->cost = INFINITY;   // no bound: the join is made however long
        if (!st_try_keypath(W, W->vl[i])) W->cost = c;
        W->force = 0;
    }
}

StW *pfa_steiner_new(int n, int m, const int *eu, const int *ev, const double *w, const uint8_t *term, uint64_t seed, double sigma) {
    StW *W = calloc(1, sizeof *W); if (!W) abort();
    W->n = n; W->m = m; W->rng = seed * 0x9E3779B97F4A7C15ULL + 0x2545F4914F6CDD1DULL; if (!W->rng) W->rng = 1;
    W->sigma = sigma;
    W->off = calloc(n + 1, sizeof(int)); W->to = malloc(sizeof(int) * 2 * (size_t)m + 1); W->eid = malloc(sizeof(int) * 2 * (size_t)m + 1);
    W->eu = malloc(sizeof(int) * (size_t)m + 1); W->ev = malloc(sizeof(int) * (size_t)m + 1); W->w = malloc(sizeof(double) * (size_t)m + 1);
    W->noisy = malloc(sizeof(double) * (size_t)m + 1);
    W->term = malloc(n); W->terms = malloc(sizeof(int) * n);
    memcpy(W->eu, eu, sizeof(int) * m); memcpy(W->ev, ev, sizeof(int) * m); memcpy(W->w, w, sizeof(double) * m); memcpy(W->term, term, n);
    for (int e = 0; e < m; e++) { W->off[eu[e] + 1]++; W->off[ev[e] + 1]++; }
    for (int v = 0; v < n; v++) W->off[v + 1] += W->off[v];
    int *f = malloc(sizeof(int) * (n + 1)); memcpy(f, W->off, sizeof(int) * (n + 1));
    for (int e = 0; e < m; e++) { W->to[f[eu[e]]] = ev[e]; W->eid[f[eu[e]]++] = e; W->to[f[ev[e]]] = eu[e]; W->eid[f[ev[e]]++] = e; }
    free(f);
    for (int v = 0; v < n; v++) if (term[v]) W->terms[W->nt++] = v;
    if (W->nt < 2) abort();
    size_t N = (size_t)n + 1, M = (size_t)(m > n ? m : n) + 1;
    W->in = calloc(N, 1); W->bin = calloc(N, 1);
    W->vl = malloc(sizeof(int) * N); W->loc = malloc(sizeof(int) * N); W->te = malloc(sizeof(int) * N);
    W->toff = malloc(sizeof(int) * (N + 1)); W->tnb = malloc(sizeof(int) * 2 * N); W->ted = malloc(sizeof(int) * 2 * N);
    W->par = malloc(sizeof(int) * N); W->pe = malloc(sizeof(int) * N); W->tin = malloc(sizeof(int) * N); W->tout = malloc(sizeof(int) * N); W->pre = malloc(sizeof(int) * N);
    W->dist = malloc(sizeof(double) * N); W->pred = malloc(sizeof(int) * N); W->st = calloc(N, sizeof(int));
    W->mk = calloc(N, sizeof(int)); W->uf = malloc(sizeof(int) * N); W->cand = malloc(sizeof(int) * N); W->comp = malloc(sizeof(int) * M);
    W->lst = malloc(sizeof(int) * M); W->lst2 = malloc(sizeof(int) * M); W->ord = malloc(sizeof(int) * M); W->tw = malloc(sizeof(double) * M);
    W->hcap = 1024; W->heap = malloc(sizeof(StH) * W->hcap);
    if (!W->heap || !W->tw || !W->ord || !W->lst || !W->comp) abort();
    W->dirty = calloc(N, 1); W->dq = malloc(sizeof(int) * N);
    W->wt = W->w; W->mks = 64; W->local = 0; W->moves = 7;
    return W;
}

void pfa_steiner_free(StW *W) {
    void *p[] = {W->off, W->to, W->eid, W->eu, W->ev, W->w, W->noisy, W->term, W->terms, W->in, W->bin, W->vl, W->loc, W->te, W->toff, W->tnb,
                 W->ted, W->par, W->pe, W->tin, W->tout, W->pre, W->dist, W->pred, W->st, W->mk, W->uf, W->cand, W->comp, W->lst, W->lst2, W->ord, W->tw, W->heap, W->dirty, W->dq};
    for (size_t i = 0; i < sizeof p / sizeof *p; i++) free(p[i]);
    free(W);
}

// The walk for `left` counted work (a step in progress is cut at the slice's end, its state kept): the first state
// (Mehlhorn's tree, under noise when `noise`), then descents and kicks. Returns the walk's best (true weights).
double pfa_steiner_slice(StW *W, long left, int noise) {
    W->stop = W->work + (uint64_t)(left > 0 ? left : 1);
    while (!st_over(W)) {
        switch (W->phase) {
        case 0:
            if (!W->has) {
                W->wt = W->w;
                if (noise) st_noise(W, W->sigma);
                st_mehlhorn(W); st_rebuild(W); W->phase = noise ? 1 : 2;
            } else if (rng_below(&W->rng, 1000) < W->local) {
                st_kick_local(W); W->phase = 3;
            } else {
                memcpy(W->in, W->bin, W->n);
                st_noise(W, W->sigma * ((rng_next(&W->rng) >> 11) * 0x1.0p-53));
                st_rebuild(W); W->phase = 1;
            }
            st_descent_new(W);
            break;
        case 1:
            if (!st_descend(W)) break;
            W->wt = W->w; st_rebuild(W); W->phase = 2; st_descent_new(W);
            break;
        default: {
            W->dl = W->phase == 3; int done = st_descend(W); W->dl = 0;
            int had = W->has;
            st_keep(W);
            if (!done) break;
            W->kicks += had;
            W->phase = 0;
            break;
        }
        }
    }
    if (!W->has) {   // a slice too short for the first descent still leaves a state: the tree under the true weights
        W->wt = W->w; st_rebuild(W); st_keep(W); W->phase = 2; st_descent_new(W);
    }
    return W->bcost;
}

// The fold: the union of the two sets, its tree under the true weights, the descent, for at most `left` work.
double pfa_steiner_fold(StW *W, const uint8_t *a, const uint8_t *b, long left) {
    W->stop = W->work + (uint64_t)(left > 0 ? left : 1);
    W->phase = 0; st_clean(W);
    for (int v = 0; v < W->n; v++) W->in[v] = a[v] | b[v] | W->term[v];
    W->wt = W->w; st_rebuild(W);
    st_descent_new(W); st_descend(W);
    double c = st_true_cost(W);
    st_keep(W);
    return c;
}

// The state now (after a fold) or the walk's best, as a 0/1 mask; returns its true cost.
double pfa_steiner_state(StW *W, uint8_t *out) { memcpy(out, W->in, W->n); return st_true_cost(W); }
double pfa_steiner_best(StW *W, uint8_t *out) { if (!W->has) return INFINITY; memcpy(out, W->bin, W->n); return W->bcost; }
void pfa_steiner_mode(StW *W, int local, int moves) { W->local = local; W->moves = moves; }
uint64_t pfa_steiner_work(StW *W) { return W->work; }
void pfa_steiner_books(StW *W, int64_t *out) { out[0] = W->kicks; out[1] = W->gains[0]; out[2] = W->gains[1]; out[3] = W->gains[2]; out[4] = (int64_t)W->work; }
// The tree of a vertex set under the true weights: its edges into out (at most n - 1); returns their count.
int pfa_steiner_tree(StW *W, const uint8_t *mask, int *out) {
    for (int v = 0; v < W->n; v++) W->in[v] = mask[v] | W->term[v];
    W->wt = W->w; st_rebuild(W);
    memcpy(out, W->te, sizeof(int) * W->nte);
    return W->nte;
}

// ---- the presolve ----
// On a simple graph (no loops, no parallel edges): a non-terminal of degree 0 or 1 is deleted; one of degree 2 is
// replaced by an edge joining its neighbours (the lighter of it and an edge already there is kept); an edge with a
// path no longer than it between its ends that avoids it (a bounded Dijkstra of at most `probe` settled vertices) is
// deleted. Rounds until nothing changes. Each edge left keeps the list of input edges it stands for.
// Out: vmap (n: the new index, -1 deleted), the edges left (ru, rv, rw) and their lists (coff, m + 1; cids); returns
// the number of vertices left and puts the number of edges left in *mout.
int pfa_steiner_reduce(int n, int m, const int *eu0, const int *ev0, const int64_t *w0, const uint8_t *term, int probe, int rounds,
                       int *vmap, int *ru, int *rv, int64_t *rw, int *coff, int *cids, int *mout) {
    // edges: a pool of m + merges; each with ends, weight, alive, its list as a linked list of input ids
    int cap = m + n + 2;
    int *eu = malloc(sizeof(int) * cap), *ev = malloc(sizeof(int) * cap), *hd = malloc(sizeof(int) * cap), *tl = malloc(sizeof(int) * cap);
    int64_t *w = malloc(sizeof(int64_t) * cap); uint8_t *al = calloc(cap, 1);
    int *nx = malloc(sizeof(int) * (m + 1));
    int ne = m;
    for (int e = 0; e < m; e++) { eu[e] = eu0[e]; ev[e] = ev0[e]; w[e] = w0[e]; al[e] = 1; hd[e] = tl[e] = e; nx[e] = -1; }
    // adjacency as growable lists of edge ids (dead ones skipped lazily)
    int *dg = calloc(n, sizeof(int)), *ac = calloc(n, sizeof(int)), *an = calloc(n, sizeof(int)); int **al_ = calloc(n, sizeof(int *));
    uint8_t *va = malloc(n); memset(va, 1, n);
    for (int e = 0; e < m; e++) { ac[eu[e]]++; ac[ev[e]]++; }
    for (int v = 0; v < n; v++) { ac[v] = ac[v] < 4 ? 4 : ac[v]; al_[v] = malloc(sizeof(int) * ac[v]); }
    #define ADDE(v, e) do { if (an[v] == ac[v]) { ac[v] *= 2; al_[v] = realloc(al_[v], sizeof(int) * ac[v]); } al_[v][an[v]++] = (e); dg[v]++; } while (0)
    for (int e = 0; e < m; e++) { ADDE(eu[e], e); ADDE(ev[e], e); }
    int *q = malloc(sizeof(int) * ((size_t)n * 3 + 3)), qn;
    // Dijkstra scratch
    int64_t *dist = malloc(sizeof(int64_t) * n); int *st = calloc(n, sizeof(int)), stamp = 0;
    int hcap = 1024; struct { int64_t d; int v; } *hp = malloc(sizeof(*hp) * hcap); int hn;
    for (int round = 0; round < rounds; round++) {
        int changed = 0;
        // degree tests to a fixed point
        qn = 0; for (int v = 0; v < n; v++) if (va[v] && !term[v] && dg[v] <= 2) q[qn++] = v;
        while (qn) {
            int v = q[--qn];
            if (!va[v] || term[v] || dg[v] > 2) continue;
            int es[2], ne2 = 0;
            for (int i = 0; i < an[v]; i++) { int e = al_[v][i]; if (al[e]) es[ne2++] = e; }
            if (ne2 != dg[v]) abort();
            if (ne2 <= 1) {
                va[v] = 0; changed = 1;
                if (ne2 == 1) { int e = es[0], u = eu[e] == v ? ev[e] : eu[e]; al[e] = 0; dg[u]--; dg[v]--; if (!term[u] && dg[u] <= 2) q[qn++] = u; }
                continue;
            }
            int e1 = es[0], e2 = es[1], a = eu[e1] == v ? ev[e1] : eu[e1], b = eu[e2] == v ? ev[e2] : eu[e2];
            al[e1] = al[e2] = 0; dg[a]--; dg[b]--; dg[v] = 0; va[v] = 0; changed = 1;
            if (a == b) { if (!term[a] && dg[a] <= 2) q[qn++] = a; continue; }
            int64_t nw = w[e1] + w[e2];
            // an edge a-b already there: keep the lighter
            int x = dg[a] <= dg[b] ? a : b, y = x == a ? b : a, old = -1;
            for (int i = 0; i < an[x]; i++) { int e = al_[x][i]; if (al[e] && (eu[e] == y || ev[e] == y)) { old = e; break; } }
            if (old >= 0 && w[old] <= nw) {
                // the old edge stays; drop the merged lists
            } else {
                if (old >= 0) { al[old] = 0; dg[a]--; dg[b]--; }
                if (ne == cap) abort();
                int e = ne++; eu[e] = a; ev[e] = b; w[e] = nw; al[e] = 1;
                hd[e] = hd[e1]; nx[tl[e1]] = hd[e2]; tl[e] = tl[e2];
                ADDE(a, e); ADDE(b, e);
            }
            if (!term[a] && dg[a] <= 2) q[qn++] = a;
            if (!term[b] && dg[b] <= 2) q[qn++] = b;
            // compact a list grown long with dead entries
            for (int z = 0; z < 2; z++) { int u = z ? b : a; if (an[u] > 2 * dg[u] + 8) { int c = 0; for (int i = 0; i < an[u]; i++) if (al[al_[u][i]]) al_[u][c++] = al_[u][i]; an[u] = c; } }
        }
        if (round == rounds - 1) break;
        // the long-edge test
        int removed = 0;
        for (int e = 0; e < ne && probe > 0; e++) {
            if (!al[e]) continue;
            int s = eu[e], t = ev[e]; int64_t bound = w[e];
            int sm = ++stamp; hn = 0; dist[s] = 0; st[s] = sm;
            hp[hn].d = 0; hp[hn++].v = s;
            int settled = 0, found = 0;
            while (hn && settled < probe) {
                // pop min
                int64_t d = hp[0].d; int v = hp[0].v; hn--;
                { int i = 0; while (1) { int c = 2 * i + 1; if (c >= hn) break; if (c + 1 < hn && hp[c + 1].d < hp[c].d) c++; if (hp[c].d >= hp[hn].d) break; hp[i] = hp[c]; i = c; } hp[i] = hp[hn]; }
                if (d > dist[v]) continue;
                if (d > bound) break;
                if (v == t) { found = 1; break; }
                settled++;
                for (int i = 0; i < an[v]; i++) {
                    int f = al_[v][i]; if (!al[f] || f == e) continue;
                    int u = eu[f] == v ? ev[f] : eu[f]; int64_t nd = d + w[f];
                    if (nd > bound) continue;
                    if (st[u] != sm || nd < dist[u]) {
                        st[u] = sm; dist[u] = nd;
                        if (hn == hcap) { hcap *= 2; hp = realloc(hp, sizeof(*hp) * hcap); }
                        int j = hn++; while (j > 0 && hp[(j - 1) >> 1].d > nd) { hp[j] = hp[(j - 1) >> 1]; j = (j - 1) >> 1; } hp[j].d = nd; hp[j].v = u;
                    }
                }
            }
            if (found) { al[e] = 0; dg[s]--; dg[t]--; removed++; }
        }
        if (removed) changed = 1;
        if (!changed) break;
    }
    // the reduced graph: vertices with an edge, or terminals
    int nn = 0;
    for (int v = 0; v < n; v++) vmap[v] = va[v] && (dg[v] > 0 || term[v]) ? nn++ : -1;
    int mm = 0, nc = 0; coff[0] = 0;
    for (int e = 0; e < ne; e++) {
        if (!al[e]) continue;
        ru[mm] = vmap[eu[e]]; rv[mm] = vmap[ev[e]]; rw[mm] = w[e];
        for (int i = hd[e]; ; i = nx[i]) { cids[nc++] = i; if (i == tl[e]) break; }
        coff[++mm] = nc;
    }
    *mout = mm;
    for (int v = 0; v < n; v++) free(al_[v]);
    free(al_); free(dg); free(ac); free(an); free(va); free(q); free(dist); free(st); free(hp);
    free(eu); free(ev); free(hd); free(tl); free(w); free(al); free(nx);
    #undef ADDE
    return nn;
}
