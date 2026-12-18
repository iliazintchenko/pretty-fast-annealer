// Steiner trees in graphs: a reduction presolve, pfa_steiner_reduce(); walks of local search, pfa_steiner_*().
// The state is the set of tree vertices (the terminals and the Steiner nodes); the tree is the minimum spanning tree of
// the subgraph they induce, with non-terminal leaves pruned. The moves, as in the literature (Uchoa and Werneck's local
// searches; key paths and key vertices as Duin and Voss define them):
//   key-path exchange    a key path (between key vertices, through Steiner nodes of degree 2) is removed and the two
//                        parts are joined again by the shortest path between them, when shorter
//   key-vertex elimination  a Steiner node of degree 3 or more and its key paths are removed and the parts joined again
//                        by shortest paths, one at a time from the first part, when the sum is shorter
//   Steiner-node insertion  a vertex outside with two or more tree neighbours is added, when the new spanning tree is
//                        shorter (Kruskal over the tree's edges and its own); with prizes, with one or more, its
//                        outside neighbours whose prize exceeds their edge coming along, priced in
// A walk descends with the three until none gains, then kicks from its best: a local kick (key paths replaced, then a
// descent reading only candidates near a change), or a descent under weights drawn with noise (each edge times
// 1 + U(0, sigma)) and again under the true weights. A descent cut at a slice's end goes on at the next. The first state is
// Mehlhorn's distance-network tree (one Dijkstra from every terminal), with noise on every lane but the first.
// On a large tree (a rebuild above ST_LARGE work) a key-path exchange updates the tree in place, the spanning tree
// rebuilt at each pass's start and when a state is kept; there and with prizes key-vertex elimination joins the parts
// smallest first.
// The fold: the union of two vertex sets, its spanning tree, pruned, then the descent.
// With prizes (pz; the prize-collecting tree): a vertex left out costs its prize. The tree is Prim's forest over
// the state, then the subtree of most prize less weight in it (strong pruning); key vertices are also leaves and
// the root; a removed path's prizes are its loss, a new path's vertices pay their prizes back (an edge into one
// costs its weight less the prize, at least 0); a vertex with one tree neighbour may go in; the first state is
// Mehlhorn's tree over the prized vertices (on noisy lanes those above a random share of the largest prize); a state
// level with the walk's best replaces it; the descents under the true weights read the weights and prizes times
// 1 + U(0, ST_TIE), so ties go either way at random (a level path, or a branch worth exactly its edge, kept or
// not); a share of the kicks are region kicks (a ball of the best re-solved by a walk on the sub-graph, the tree
// outside contracted); before its first kick a walk may build trees anew (the shortest-path construction under
// noise from a random prized root, then the descent), its best kept; the polish of a final tree alternates the descent
// with the hub pass (a tree path re-routed through an outside vertex that carries the prized subtree hanging from it,
// the subtree of most prize less weight in its shortest-path tree over the vertices outside); the plateau walk is a
// tabu search over single vertices added or dropped, each set priced by its minimum spanning tree.
// Reductions by dual ascent (with prizes): the prized vertices in every optimal tree (pfa_steiner_fix_pc), then Wong's
// dual ascent on the arborescence rooted at one of them and its reduced-cost tests at a bound (pfa_steiner_da_pc);
// with none fixed, the ascent rooted at each prized vertex in turn, the ones before it left out (pfa_steiner_da_roots).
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
    WorkLimit limit;   // the run's end, independent of the resumable slice's stop
    double *wt, *noisy;           // the weights the search reads now (w or noisy)
    double *wa, *wan, *wat;       // the same by arc, in adjacency order: true, noisy, read now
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
    double *tw; int *ord, *usz;
    double sigma;
    uint8_t *dirty; int *dq, ndq, dl, force;   // don't-look bits: vertices near a change; the passes read only candidates touching one (dl)
    double *pz, *pzt, *pzn;               // prizes (NULL: plain Steiner); those read now (pz, or pzn: noisy)
    double ptot, ecost, *sub, *tot;       // the prizes' sum, the tree's weight under wt; the pruning's scratch
    uint8_t *kp; int root, pbest;
    int region, ball; double rwork;   // the share of region kicks in 1/1000, the ball's vertices, its walk's work per sub-graph edge
    int nbuild, built;                // with prizes, the trees built anew before the first kick; built so far
    int local, phase;          // the share of local kicks in 1/1000;
                               // phase: 0 a kick (or the first state) next, 1 the descent under noise, 2 under the true weights, 3 after a local kick
    int pkind, ppos, pn, pany; // the descent under way: the move of its pass, the next candidate, their count, a gain in this round
    long steps, kicks, gains[3];
    int stale; uint64_t rbw;   // the tree is not the state's spanning tree (an exchange made in place); the last rebuild's work
    int kvc, kvtop, kvnb, kvp[64], kvs[64];   // key-vertex elimination on a large tree: the part joining, the parts' union-find and sizes,
    uint8_t kvok[64], *onj;                   // the parts not yet joined to it, the vertices on its joins made
    int *kvst, *kvl, kvn;                     // and each tree vertex's part, kept for the elimination kvn (kvst[v] == kvn)
    double *hd[2], *hval, *hw; int *hp[2], *hs[2], *hvs, *hord, *hpr, hgen;   // with prizes, the hub pass: its sides' searches, the hangs
    uint8_t *hsave;
    struct StP *pw;   // with prizes, the plateau walk's state (made on its first call)
    double cend;      // the polish's end in process CPU (0: none)
    double send, sread, sgap; uint64_t stick; int slate;   // a slice's CPU end (0: none), read once the work passes
                      // stick: the last read, the longest gap between reads; slate: a slice ended by it
} StW;

#define ST_LARGE 100000   // a large tree: its rebuild costs more counted work (about 1 ms)
#define ST_TICK 65536     // a slice's work between reads of its CPU end

// a slice's read of its CPU end: past it less the longest gap between two reads in a slice so far (a step that cannot
// be cut, as a rebuild, ends within one), the slice ends (the stop moved here)
static int st_tick(StW *W) {
    double now = cpu_now();
    W->stick = W->work + ST_TICK;
    if (W->sread > 0 && now - W->sread > W->sgap) W->sgap = now - W->sread;
    W->sread = now;
    if (now + W->sgap < W->send) return 0;
    W->stop = W->work; W->slate = 1;
    return 1;
}

static inline int st_over(StW *W) {   // past the work's stop or, in a slice, its CPU end
    if (W->work >= W->stop) return 1;
    return W->send > 0 && W->work >= W->stick && st_tick(W);
}
static inline double st_eps(double c) { return 1e-9 * (c > 1 ? c : 1); }
// the rounding a rebuilt cost may carry (with prizes, ecost + ptot less the prizes taken cancels to ~k ulps of ptot)
static inline double st_slack(StW *W) { return W->pz ? 1e-15 * W->ptot * (W->k + 2) : 0; }

static void st_push(StW *W, double d, int v) {
    WORK_ADD(W, 1);
    if (W->hn == W->hcap) { W->hcap *= 2; W->heap = realloc(W->heap, sizeof(StH) * W->hcap); if (!W->heap) abort(); }
    int i = W->hn++;
    while (i > 0) { int p = (i - 1) >> 1; if (W->heap[p].d <= d) break; W->heap[i] = W->heap[p]; i = p; }
    W->heap[i].d = d; W->heap[i].v = v;
}
static StH st_pop(StW *W) {
    WORK_ADD(W, 1);
    StH *H = W->heap, top = H[0], x = H[--W->hn]; int i = 0, n = W->hn;
    while (i < n / 2) {
        int c = 2 * i + 1;
        // A missing right child is the vacated slot holding x. Selecting it ends the sift.
        c += H[c + 1].d < H[c].d;
        if (H[c].d >= x.d) break;
        H[i] = H[c]; i = c;
    }
    if (n) H[i] = x;
    return top;
}

static void st_shape(StW *W, int r);
static void st_frame(StW *W, int r);
static void st_rebuild_pc(StW *W);
// The tree of the state: Prim over the subgraph `in` induces, from terms[0]; vertices it cannot reach leave the
// state; non-terminal leaves are pruned; then the tree's adjacency and its rooting.
static void st_rebuild(StW *W) {
    W->stale = 0;
    if (W->pz) { st_rebuild_pc(W); return; }
    uint64_t w0 = W->work;
    int n = W->n, r = W->terms[0];
    int s = ++W->stamp; W->hn = 0;
    W->dist[r] = 0; W->st[r] = s; W->pred[r] = -1; st_push(W, 0, r);
    int k = 0;
    while (W->hn) {
        StH h = st_pop(W); int v = h.v;
        if (W->st[v] != s || h.d > W->dist[v]) continue;
        W->st[v] = -s; W->vl[k++] = v;   // -s: done
        WORK_ADD(W, W->off[v + 1] - W->off[v]);
        for (int a = W->off[v]; a < W->off[v + 1]; a++) {
            int u = W->to[a];
            if (!W->in[u] || W->st[u] == -s) continue;
            double c = W->wat[a];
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
        WORK_ADD(W, W->off[v + 1] - W->off[v]);
        for (int a = W->off[v]; a < W->off[v + 1]; a++) {
            int u = W->to[a], e = W->eid[a];
            if (!W->in[u]) continue;
            if (W->pred[v] == e || W->pred[u] == e) { if (--W->mk[u] <= 1 && !W->term[u]) q[qt++] = u; }
        }
    }
    for (int i = 0; i < k; i++) if (W->in[W->vl[i]]) W->vl[kk++] = W->vl[i];
    W->k = kk;
    st_shape(W, r);
    W->rbw = W->work - w0;
}

// The tree's edges (each kept vertex's pred whose other end is kept), then st_frame.
static void st_shape(StW *W, int r) {
    W->nte = 0;
    for (int i = 0; i < W->k; i++) {
        int v = W->vl[i], e = W->pred[v];
        if (e >= 0 && W->in[W->eu[e] ^ W->ev[e] ^ v]) W->te[W->nte++] = e;
    }
    st_frame(W, r);
}

// The tree of the vertices vl and the edges te: its cost, adjacency and rooting at r.
static void st_frame(StW *W, int r) {
    int k = W->k;
    WORK_ADD(W, 4 * (uint64_t)k);
    for (int i = 0; i < k; i++) W->loc[W->vl[i]] = i;
    W->cost = 0;
    int *deg = W->tout;   // scratch for degrees
    for (int i = 0; i <= k; i++) W->toff[i] = 0;
    for (int j = 0; j < W->nte; j++) {
        int e = W->te[j]; W->cost += W->wt[e];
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
    W->ecost = W->cost;
    if (W->pz) { W->cost += W->ptot; for (int i = 0; i < k; i++) W->cost -= W->pzt[W->vl[i]]; }
    // A hard stop can interrupt the next candidate. Keep only complete, true-weight spanning trees.
    if (W->limit.end && !W->force && !W->stale && W->wt == W->w &&
        (!W->has || W->cost < W->bcost - st_eps(W->bcost))) {
        W->bcost = W->cost;
        memcpy(W->bin, W->in, W->n);
    }
}

// With prizes: Prim's forest over `in` (the root's part first), each vertex's best subtree below it (sub: its prize
// and its children's gains above their edges), then through its parent (tot); the subtree about the vertex of the
// greatest tot kept, rooted at its top.
static void st_rebuild_pc(StW *W) {
    int n = W->n, s = ++W->stamp, k = 0, r = W->root;
    if (r < 0 || !W->in[r]) {
        r = -1;
        for (int v = 0; v < n; v++) if (W->in[v] && (r < 0 || W->pzt[v] > W->pzt[r])) r = v;
    }
    if (r < 0) { r = W->pbest; W->in[r] = 1; }
    for (int v0 = r, scan = 0; ; ) {
        W->hn = 0; W->dist[v0] = 0; W->st[v0] = s; W->pred[v0] = -1; st_push(W, 0, v0);
        while (W->hn) {
            StH h = st_pop(W); int v = h.v;
            if (W->st[v] != s || h.d > W->dist[v]) continue;
            W->st[v] = -s; W->vl[k++] = v;
            for (int a = W->off[v]; a < W->off[v + 1]; a++) {
                int u = W->to[a]; W->work++;
                if (!W->in[u] || W->st[u] == -s) continue;
                double c = W->wat[a];
                if (W->st[u] != s || c < W->dist[u]) {
                    W->st[u] = s; W->dist[u] = c; W->pred[u] = W->eid[a]; st_push(W, c, u);
                }
            }
        }
        while (scan < n && !(W->in[scan] && W->st[scan] != -s)) scan++;
        if (scan == n) break;
        v0 = scan;
    }
    W->work += n;
    double *sub = W->sub, *tot = W->tot; uint8_t *kp = W->kp;
    for (int i = 0; i < k; i++) { int v = W->vl[i]; sub[v] = W->pzt[v]; kp[v] = 0; }
    for (int i = k - 1; i >= 0; i--) {
        int v = W->vl[i], e = W->pred[v]; if (e < 0) continue;
        double g = sub[v] - W->wt[e]; if (g > 0) sub[W->eu[e] ^ W->ev[e] ^ v] += g;
    }
    int b = W->vl[0];
    for (int i = 0; i < k; i++) {
        int v = W->vl[i], e = W->pred[v];
        if (e < 0) tot[v] = sub[v];
        else {
            double g = sub[v] - W->wt[e], up = tot[W->eu[e] ^ W->ev[e] ^ v] - (g > 0 ? g : 0) - W->wt[e];
            tot[v] = sub[v] + (up > 0 ? up : 0);
        }
        if (tot[v] > tot[b]) b = v;
    }
    int top = b; kp[b] = 2;   // 2: b and the ancestors kept for what lies above them
    for (int u = b; W->pred[u] >= 0; ) {
        int e = W->pred[u], p = W->eu[e] ^ W->ev[e] ^ u; double g = sub[u] - W->wt[e];
        if (!(tot[p] - (g > 0 ? g : 0) - W->wt[e] > 0)) break;
        kp[p] = 2; top = p; u = p;
    }
    int kk = 0;
    for (int i = 0; i < k; i++) {
        int v = W->vl[i], e = W->pred[v];
        if (!kp[v] && e >= 0 && kp[W->eu[e] ^ W->ev[e] ^ v] && sub[v] - W->wt[e] > 0) kp[v] = 1;
        if (kp[v]) W->vl[kk++] = v; else W->in[v] = 0;
    }
    W->work += 3 * (uint64_t)k;
    W->k = kk; W->root = top;
    st_shape(W, top);
}

static inline int st_tdeg(StW *W, int i) { return W->toff[i + 1] - W->toff[i]; }
static inline int st_key(StW *W, int i) {
    return W->term[W->vl[i]] || st_tdeg(W, i) >= 3 || (W->pz && (st_tdeg(W, i) <= 1 || W->par[i] < 0));
}
static double st_true_cost(StW *W) {
    double c = 0; for (int j = 0; j < W->nte; j++) c += W->w[W->te[j]];
    if (W->pz) { c += W->ptot; for (int i = 0; i < W->k; i++) c -= W->pz[W->vl[i]]; }
    return c;
}

// Dijkstra from the vertices marked source (mk == s) to the first vertex `target` accepts, under bound; returns the
// distance (INFINITY: none below bound) and the vertex in *hit; pred holds the path. Inlined: one copy per target.
static inline __attribute__((always_inline)) double st_dijkstra(StW *W, const int *src, int ns,
                                                                int (*target)(StW *, int), double bound, int *hit) {
    int s = ++W->stamp, *st = W->st, *pred = W->pred, rm = W->force ? W->mks - 1 : -1;
    const int *off = W->off, *to = W->to, *mk = W->mk; const double *wa = W->wat, *pzt = W->pz ? W->pzt : NULL;
    double *dist = W->dist;
    W->hn = 0;
    for (int i = 0; i < ns; i++) { int v = src[i]; st[v] = s; dist[v] = 0; pred[v] = -1; st_push(W, 0, v); }
    while (W->hn) {
        StH h = st_pop(W); int v = h.v;
        if (h.d > dist[v] || st[v] != s) continue;
        if (h.d >= bound) break;
        if (target(W, v)) { *hit = v; return h.d; }
        WORK_ADD(W, off[v + 1] - off[v]);
        for (int a = off[v]; a < off[v + 1]; a++) {
            int u = to[a]; double d = h.d + wa[a];
            if (pzt && pzt[u] > 0 && !target(W, u)) { d -= pzt[u]; if (d < h.d) d = h.d; }
            if (d >= bound || mk[u] == rm) continue;
            if (st[u] != s || d < dist[u]) { st[u] = s; dist[u] = d; pred[u] = v; st_push(W, d, u); }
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
// a fresh band of marks; on wrapping, every mark cleared first (a stale one would read as this band's)
static int st_newmark(StW *W, int step) {
    W->mks += step;
    if (W->mks > 0x3fffffff || W->mks < 64) { W->mks = 64; memset(W->mk, 0, sizeof(int) * ((size_t)W->n + 1)); }
    return W->mks;
}
static void st_touch(StW *W, int v) {   // v and its neighbours are near a change
    WORK_ADD(W, W->off[v + 1] - W->off[v]);
    if (!W->dirty[v]) { W->dirty[v] = 1; W->dq[W->ndq++] = v; }
    for (int a = W->off[v]; a < W->off[v + 1]; a++) { int u = W->to[a]; if (!W->dirty[u]) { W->dirty[u] = 1; W->dq[W->ndq++] = u; } }
}
static void st_clean(StW *W) { for (int i = 0; i < W->ndq; i++) W->dirty[W->dq[i]] = 0; W->ndq = 0; }

// Key-path exchange for the key path whose bottom is tree vertex v (global index); 1 if made.
static int st_try_keypath(StW *W, int v) {
    if (!W->in[v]) return 0;
    int b = W->loc[v], k = W->k;
    if (W->par[b] < 0 || !st_key(W, b)) return 0;
    int j = b, ni = 0; double c = W->wt[W->pe[j]]; j = W->par[j];
    while (!st_key(W, j)) { W->cand[ni++] = j; c += W->wt[W->pe[j]]; j = W->par[j]; }
    if (W->pz) for (int q = 0; q < ni; q++) c -= W->pzt[W->vl[W->cand[q]]];   // the interior's prizes are lost
    int sizeB = W->tout[b] - W->tin[b] + 1, sizeA = k - sizeB - ni;
    int s = st_newmark(W, 64), ns = 0;
    for (int q = 0; q < ni; q++) W->mk[W->vl[W->cand[q]]] = s - 1;
    W->kb_lo = W->tin[b]; W->kb_hi = W->tout[b]; W->srcB = sizeB <= sizeA;
    WORK_ADD(W, W->srcB ? sizeB : sizeA);
    if (W->srcB) for (int p = W->kb_lo; p <= W->kb_hi; p++) W->comp[ns++] = W->vl[W->pre[p]];
    else for (int p = 0; p < k; p++) { if (p == W->kb_lo) { p = W->kb_hi; continue; } int u = W->vl[W->pre[p]]; if (W->mk[u] != s - 1) W->comp[ns++] = u; }
    int hit;
    double d = st_dijkstra(W, W->comp, ns, st_tgt_side, W->force ? INFINITY : c - st_eps(W->cost), &hit);
    if (d == INFINITY) return 0;
    int place = !W->pz && !W->force && W->rbw > ST_LARGE, nn = 0;
    if (place) for (int u = W->pred[hit]; W->pred[u] >= 0; u = W->pred[u]) if (!W->in[u]) W->uf[nn++] = u;
    for (int q = 0; q < ni; q++) { int u = W->vl[W->cand[q]]; W->in[u] = 0; st_touch(W, u); }
    st_touch(W, v); st_touch(W, W->vl[j]);
    for (int u = hit; u >= 0; u = W->pred[u]) { W->in[u] = 1; st_touch(W, u); }
    double c0 = W->cost;
    if (place) {   // the tree less the key path's edges, with the join's: the vertices outside before put in
        int nte = 0, kk = 0;
        W->pe[b] = -1; for (int q = 0; q < ni; q++) W->pe[W->cand[q]] = -1;
        for (int i = 0; i < k; i++) if (W->pe[i] >= 0) W->te[nte++] = W->pe[i];
        for (int i = 0; i < k; i++) if (W->in[W->vl[i]]) W->vl[kk++] = W->vl[i];
        for (int q = 0; q < nn; q++) W->vl[kk++] = W->uf[q];
        for (int u = hit; W->pred[u] >= 0; u = W->pred[u]) {
            int p = W->pred[u], f = -1;
            WORK_ADD(W, W->off[u + 1] - W->off[u]);
            for (int a = W->off[u]; a < W->off[u + 1]; a++) if (W->to[a] == p && (f < 0 || W->wt[W->eid[a]] < W->wt[f])) f = W->eid[a];
            W->te[nte++] = f;
        }
        W->k = kk; W->nte = nte; W->stale = 1;
        st_frame(W, W->terms[0]);
    } else st_rebuild(W);
    if (W->force) return 1;
    if (!(W->cost < c0 - st_eps(c0) + st_slack(W))) abort();   // a shorter join always gives a shorter tree
    W->gains[0]++;
    return 1;
}

// On a large tree, key-vertex elimination's parts (0 the part above, q + 1 the subtree at bot[q] = ord[q]) by preorder
// ranges, no marks on the tree (a vertex's part kept once found); a vertex on a join made (onj) has mk = mks + the
// part it joined.
static int st_kv_part(StW *W, int v) {
    if (W->kvst[v] == W->kvn) return W->kvl[v];
    int t = W->tin[W->loc[v]], p = 0;
    if (t >= W->tin[W->kvtop] && t <= W->tout[W->kvtop]) {
        while (p < W->kvnb && !(t >= W->tin[W->ord[p]] && t <= W->tout[W->ord[p]])) p++;
        if (p++ == W->kvnb) abort();
    }
    W->kvst[v] = W->kvn; W->kvl[v] = p;
    return p;
}
static int st_kv_find(StW *W, int p) { while (W->kvp[p] != p) p = W->kvp[p]; return p; }
static int st_kv_label(StW *W, int v) {   // the part of v (a tree vertex not removed, or on a join), -1 if neither
    if (W->onj[v]) return W->mk[v] - W->mks;
    return W->in[v] && W->mk[v] != W->mks - 1 ? st_kv_part(W, v) : -1;
}
static int st_tgt_kv(StW *W, int v) { int p = st_kv_label(W, v); return p >= 0 && W->kvok[p]; }

// Key-vertex elimination on a large tree or with prizes: the parts joined one at a time, each by the shortest path
// from the smallest joined set to any other (the sources a small set, not the whole part above); 1 if made.
static int st_keyvertex_small(StW *W, int s, int top, int nb, int ni, double c) {
    int k = W->k, *bot = W->ord, *path = W->uf, added = 0;
    W->kvtop = top; W->kvnb = nb;
    if (++W->kvn == 0x7fffffff) { memset(W->kvst, 0, sizeof(int) * W->n); W->kvn = 1; }
    W->kvp[0] = 0; W->kvs[0] = k - (W->tout[top] - W->tin[top] + 1);
    for (int q = 0; q < nb; q++) { W->kvp[q + 1] = q + 1; W->kvs[q + 1] = W->tout[bot[q]] - W->tin[bot[q]] + 1; }
    double spent = 0;
    for (int r = 0; r < nb; r++) {
        int C = -1, ns = 0, hit;
        for (int p = 0; p <= nb; p++) if (W->kvp[p] == p && (C < 0 || W->kvs[p] < W->kvs[C])) C = p;
        WORK_ADD(W, W->kvs[C] + nb);
        for (int p = 0; p <= nb; p++) {
            if (st_kv_find(W, p) != C) continue;
            if (p == 0) { for (int t = 0; t < k; t++) { if (t == W->tin[top]) { t = W->tout[top]; continue; } W->comp[ns++] = W->vl[W->pre[t]]; } }
            else for (int t = W->tin[bot[p - 1]]; t <= W->tout[bot[p - 1]]; t++) W->comp[ns++] = W->vl[W->pre[t]];
        }
        for (int q = 0; q < added; q++) if (st_kv_find(W, W->mk[path[q]] - s) == C) W->comp[ns++] = path[q];
        W->kvc = C;
        for (int p = 0; p <= nb; p++) W->kvok[p] = st_kv_find(W, p) != C;
        double d = st_dijkstra(W, W->comp, ns, st_tgt_kv, c - spent - st_eps(W->cost), &hit);
        if (d == INFINITY) { for (int q = 0; q < added; q++) W->onj[path[q]] = 0; return 0; }
        spent += d;
        int D = st_kv_find(W, st_kv_label(W, hit));
        for (int u = W->pred[hit]; W->pred[u] >= 0; u = W->pred[u]) { W->mk[u] = s + C; W->onj[u] = 1; path[added++] = u; W->kvs[C]++; }
        W->kvp[D] = C; W->kvs[C] += W->kvs[D];
    }
    for (int q = 0; q < ni; q++) { int u = W->vl[W->cand[q]]; W->in[u] = 0; st_touch(W, u); }
    for (int q = 0; q < added; q++) { W->in[path[q]] = 1; W->onj[path[q]] = 0; st_touch(W, path[q]); }
    double c0 = W->cost; st_rebuild(W);
    if (!(W->cost < c0 - st_eps(c0) + st_slack(W))) abort();
    W->gains[1]++;
    return 1;
}

// Key-vertex elimination of tree vertex v (global index); 1 if made.
static int st_try_keyvertex(StW *W, int v) {
    if (!W->in[v] || W->term[v]) return 0;
    int x = W->loc[v], k = W->k;
    if (st_tdeg(W, x) < 3 || W->par[x] < 0) return 0;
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
    if (W->pz) for (int q = 0; q < ni; q++) c -= W->pzt[W->vl[W->cand[q]]];
    for (int q = 0; q < ni; q++) W->mk[W->vl[W->cand[q]]] = s - 1;
    if (W->pz || W->rbw > ST_LARGE) return st_keyvertex_small(W, s, top, nb, ni, c);
    int ns = 0;
    WORK_ADD(W, k);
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
        WORK_ADD(W, W->tout[b] - W->tin[b] + 1);
        for (int p = W->tin[b]; p <= W->tout[b]; p++) { int u = W->vl[W->pre[p]]; W->mk[u] = s; W->comp[ns++] = u; }
    }
    for (int q = 0; q < ni; q++) { int u = W->vl[W->cand[q]]; W->in[u] = 0; st_touch(W, u); }
    for (int q = 0; q < added; q++) { W->in[path[q]] = 1; st_touch(W, path[q]); }
    double c0 = W->cost; st_rebuild(W);
    if (!(W->cost < c0 - st_eps(c0) + st_slack(W))) abort();
    W->gains[1]++;
    return 1;
}

// the tree's edges by weight into ord (heap sort)
static void st_sort_tree(StW *W) {
    int n = W->nte; int *a = W->ord; double *wt = W->wt;
    WORK_ADD(W, (uint64_t)n * 8);
    memcpy(a, W->te, sizeof(int) * n);
    for (int i = n / 2 - 1; i >= 0; i--) { int r = i; while (1) { int c = 2 * r + 1; if (c >= n) break; if (c + 1 < n && wt[a[c + 1]] > wt[a[c]]) c++; if (wt[a[c]] <= wt[a[r]]) break; int t = a[c]; a[c] = a[r]; a[r] = t; r = c; } }
    for (int e = n - 1; e > 0; e--) { int t = a[0]; a[0] = a[e]; a[e] = t; int r = 0; while (1) { int c = 2 * r + 1; if (c >= e) break; if (c + 1 < e && wt[a[c + 1]] > wt[a[c]]) c++; if (wt[a[c]] <= wt[a[r]]) break; t = a[c]; a[c] = a[r]; a[r] = t; r = c; } }
}

// Steiner-node insertion of vertex u outside the tree (ord holds the tree's edges by weight); 1 if made.
static int st_try_insert(StW *W, int u) {
    if (W->in[u]) return 0;
    int k = W->k, d = 0; double pu = W->pz ? W->pzt[u] : 0;
    WORK_ADD(W, W->off[u + 1] - W->off[u]);
    for (int a = W->off[u]; a < W->off[u + 1]; a++) {
        int y = W->to[a]; double x = W->wat[a];
        if (W->in[y]) { W->comp[d] = W->loc[y]; W->tw[d++] = x; }
        else if (W->pz && W->pzt[y] > x) pu += W->pzt[y] - x;   // an outside neighbour worth its edge comes along
    }
    if (d < 1 + !W->pz) return 0;
    for (int i = 1; i < d; i++) { double x = W->tw[i]; int y = W->comp[i], j = i - 1; while (j >= 0 && W->tw[j] > x) { W->tw[j + 1] = W->tw[j]; W->comp[j + 1] = W->comp[j]; j--; } W->tw[j + 1] = x; W->comp[j + 1] = y; }
    // a gain needs some r >= 2 with the r lightest own edges under r - 1 times the heaviest tree edge
    double maxw = W->nte ? W->wt[W->ord[W->nte - 1]] : 0, sum = W->tw[0];
    int hope = W->tw[0] < pu;
    for (int r = 2; r <= d && !hope; r++) { sum += W->tw[r - 1]; if (sum - pu < (r - 1) * maxw) { hope = 1; break; } }
    if (!hope) return 0;
    int *uf = W->uf, *sz = W->usz;   // Kruskal over the tree's edges and u's (u is local index k), union by size
    WORK_ADD(W, k);
    for (int i = 0; i <= k; i++) { uf[i] = i; sz[i] = 1; }
    double c = 0; int ia = 0, ib = 0, joined = 0;
    while (joined < k) {
        WORK_ADD(W, 2);
        int fromu = ib < d && (ia >= W->nte || W->tw[ib] < W->wt[W->ord[ia]]);
        int a, b; double x;
        if (fromu) { a = k; b = W->comp[ib]; x = W->tw[ib++]; }
        else { int e = W->ord[ia++]; a = W->loc[W->eu[e]]; b = W->loc[W->ev[e]]; x = W->wt[e]; }
        int ra = uf_find(uf, a), rb = uf_find(uf, b);
        if (ra == rb) continue;
        if (sz[ra] > sz[rb]) { int t = ra; ra = rb; rb = t; }
        uf[ra] = rb; sz[rb] += sz[ra]; c += x; joined++;
        if (c >= W->ecost + pu - st_eps(W->cost)) break;
    }
    if (joined < k || !(c < W->ecost + pu - st_eps(W->cost))) return 0;
    W->in[u] = 1; st_touch(W, u);
    if (W->pz) for (int a = W->off[u]; a < W->off[u + 1]; a++) {
        int y = W->to[a];
        if (!W->in[y] && W->pzt[y] > W->wat[a]) { W->in[y] = 1; st_touch(W, y); }
    }
    double c0 = W->cost; st_rebuild(W);
    if (!(W->cost < c0 - st_eps(c0) + st_slack(W))) abort();
    W->gains[2]++;
    st_sort_tree(W);
    return 1;
}

// A pass of a move: its candidates, collected once in a random order into lst2 (each checked again when its turn
// comes).
static int st_collect(StW *W, int kind) {
    int nc = 0, k = W->k;
    WORK_ADD(W, k);
    if (kind == 0) { for (int i = 0; i < k; i++) if (W->par[i] >= 0 && st_key(W, i)) W->lst[nc++] = W->vl[i]; }
    else if (kind == 1) {
        for (int i = 0; i < k; i++)
            if (!W->term[W->vl[i]] && st_tdeg(W, i) >= 3 && W->par[i] >= 0) W->lst[nc++] = W->vl[i];
    }
    else {
        int s = ++W->stamp;
        for (int i = 0; i < k; i++) {
            int v = W->vl[i];
            WORK_ADD(W, W->off[v + 1] - W->off[v]);
            for (int a = W->off[v]; a < W->off[v + 1]; a++) {
                int u = W->to[a];
                if (W->in[u]) continue;
                if (W->st[u] != s) { W->st[u] = s; W->pred[u] = 0; }
                if (++W->pred[u] == 2 - !!W->pz) W->lst[nc++] = u;
            }
        }
    }
    if (W->dl) {   // only candidates touching a vertex near a change
        WORK_ADD(W, nc);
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
        nc = c2;
    }
    rng_shuffle(&W->rng, W->lst, nc);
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
            if (W->stale) st_rebuild(W);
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
        WORK_ADD(W, W->off[v + 1] - W->off[v]);
        for (int a = W->off[v]; a < W->off[v + 1]; a++) {
            int u = W->to[a]; double d = h.d + W->wat[a];
            if (W->st[u] != s || d < W->dist[u]) { W->st[u] = s; W->dist[u] = d; W->pred[u] = v; base[u] = base[v]; st_push(W, d, u); }
        }
    }
    int nb = 0; int *be = W->lst;
    WORK_ADD(W, m);
    for (int e = 0; e < m; e++) if (W->st[W->eu[e]] == s && W->st[W->ev[e]] == s && base[W->eu[e]] != base[W->ev[e]]) { be[nb] = e; W->tw[nb++] = W->dist[W->eu[e]] + W->wt[e] + W->dist[W->ev[e]]; }
    // sort the boundary edges by their path length (heap sort on an index)
    WORK_ADD(W, (uint64_t)nb * 8);
    int *a = W->ord; for (int i = 0; i < nb; i++) a[i] = i;
    double *x = W->tw;
    for (int i = nb / 2 - 1; i >= 0; i--) { int r = i; while (1) { int c = 2 * r + 1; if (c >= nb) break; if (c + 1 < nb && x[a[c + 1]] > x[a[c]]) c++; if (x[a[c]] <= x[a[r]]) break; int t = a[c]; a[c] = a[r]; a[r] = t; r = c; } }
    for (int e = nb - 1; e > 0; e--) { int t = a[0]; a[0] = a[e]; a[e] = t; int r = 0; while (1) { int c = 2 * r + 1; if (c >= e) break; if (c + 1 < e && x[a[c + 1]] > x[a[c]]) c++; if (x[a[c]] <= x[a[r]]) break; t = a[c]; a[c] = a[r]; a[r] = t; r = c; } }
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
    if (joined != W->nt - 1 && !W->pz) abort();
}

// With prizes, the first state's terminals: the prized vertices, on noisy lanes those above a random share of the
// largest prize (never none); the root the most prized.
static void st_seeds(StW *W, int noise) {
    double thr = 0; if (noise) { double u = rng_unit(&W->rng); thr = u * u * W->pz[W->pbest]; }
    W->nt = 0;
    for (int v = 0; v < W->n; v++) if (W->pz[v] > thr) W->terms[W->nt++] = v;
    if (!W->nt) W->terms[W->nt++] = W->pbest;
    W->root = W->pbest; W->work += W->n;
}

// The shortest-path construction (with prizes; Takahashi and Matsuyama's heuristic as SCIP-Jack builds it for
// prizes, an import): from a random prized vertex, the nearest vertex outside whose prize exceeds its distance to the
// tree is joined by its path, until none does.
static void st_tm(StW *W) {
    int n = W->n, *tl = W->uf, k = 0, r = W->terms[rng_below(&W->rng, W->nt)];
    double pmax = 0;
    for (int v = 0; v < n; v++) if (W->pzt[v] > pmax) pmax = W->pzt[v];
    memset(W->in, 0, n); W->in[r] = 1; tl[k++] = r; W->work += n;
    while (1) {
        int s = ++W->stamp, hit = -1; W->hn = 0;
        for (int i = 0; i < k; i++) { int v = tl[i]; W->st[v] = s; W->dist[v] = 0; W->pred[v] = -1; st_push(W, 0, v); }
        while (W->hn) {
            StH h = st_pop(W); int v = h.v;
            if (h.d > W->dist[v]) continue;
            if (h.d >= pmax) break;
            if (!W->in[v] && W->pzt[v] > h.d) { hit = v; break; }
            for (int a = W->off[v]; a < W->off[v + 1]; a++) {
                int u = W->to[a]; double d = h.d + W->wat[a]; W->work++;
                if (d < pmax && (W->st[u] != s || d < W->dist[u])) { W->st[u] = s; W->dist[u] = d; W->pred[u] = v; st_push(W, d, u); }
            }
        }
        if (hit < 0) break;
        for (int u = hit; !W->in[u]; u = W->pred[u]) { W->in[u] = 1; tl[k++] = u; }
    }
}

static void st_noise(StW *W, double sigma) {
    WORK_ADD(W, W->m);
    for (int e = 0; e < W->m; e++) W->noisy[e] = W->w[e] * (1.0 + sigma * rng_unit(&W->rng));
    for (int a = 0; a < 2 * W->m; a++) W->wan[a] = W->noisy[W->eid[a]];
    W->wt = W->noisy; W->wat = W->wan;
    if (W->pz) {   // the prizes too
        for (int v = 0; v < W->n; v++) W->pzn[v] = W->pz[v] * (1.0 + sigma * rng_unit(&W->rng));
        W->work += W->n; W->pzt = W->pzn;
    }
}
static inline void st_true(StW *W) { W->wt = W->w; W->wat = W->wa; W->pzt = W->pz; }
#define ST_TIE 1e-5   // with prizes: the descents under the true weights read them (and the prizes) times 1 + U(0, ST_TIE)
static void st_tie(StW *W) { st_true(W); if (W->pz) st_noise(W, ST_TIE); }

// The state, under the true weights, to the walk's best if lower; with prizes also if level (the kicks' base drifts
// over a plateau).
static void st_keep(StW *W) {
    if (W->stale) st_rebuild(W);
    double c = st_true_cost(W);
    if (!W->has || c < W->bcost - st_eps(W->bcost)) { W->bcost = c; memcpy(W->bin, W->in, W->n); W->has = 1; }
    else if (W->pz && c <= W->bcost + st_eps(W->bcost)) memcpy(W->bin, W->in, W->n);
}

// The local kick: from the walk's best, 1 to 3 key paths drawn at random are each replaced by the shortest path
// that avoids their interior, longer or not; the descent that follows reads only candidates near the changes.
static void st_kick_local(StW *W) {
    memcpy(W->in, W->bin, W->n); st_tie(W); st_rebuild(W); st_clean(W);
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

#define ST_HUBSET 256   // the hang's search: vertices settled at most
// The hang of outside vertex v: the shortest-path tree from v over the vertices outside the tree (an edge into a prized
// vertex costs its weight less the prize, at least 0), at most ST_HUBSET settled, and in it the subtree rooted at v of
// most prize less weight (the strong pruning's sums); returns that value (v's prize included). With take, its
// vertices go in.
static double st_hang(StW *W, int v, int take) {
    int s = ++W->stamp, L = 0, *st = W->st, *pr = W->hpr, *ord = W->hord; double *d = W->dist, *sub = W->tot;
    W->hn = 0; st[v] = s; d[v] = 0; pr[v] = -1; st_push(W, 0, v);
    while (W->hn && L < ST_HUBSET) {
        StH h = st_pop(W); int u = h.v;
        if (st[u] != s || h.d > d[u]) continue;
        st[u] = -s; ord[L++] = u;
        W->work += W->off[u + 1] - W->off[u];
        for (int a = W->off[u]; a < W->off[u + 1]; a++) {
            int y = W->to[a];
            if (W->in[y] || st[y] == -s) continue;
            double x = h.d + W->wat[a] - W->pzt[y]; if (x < h.d) x = h.d;
            if (st[y] != s || x < d[y]) { st[y] = s; d[y] = x; pr[y] = u; W->hw[y] = W->wat[a]; st_push(W, x, y); }
        }
    }
    for (int i = 0; i < L; i++) sub[ord[i]] = W->pzt[ord[i]];
    for (int i = L - 1; i > 0; i--) { int u = ord[i]; double g = sub[u] - W->hw[u]; if (g > 0) sub[pr[u]] += g; }
    if (take) {
        uint8_t *kp = W->kp; for (int i = 0; i < L; i++) kp[ord[i]] = 0;
        kp[v] = 1; W->in[v] = 1;
        for (int i = 1; i < L; i++) { int u = ord[i]; if (kp[pr[u]] && sub[u] - W->hw[u] > 0) { kp[u] = 1; W->in[u] = 1; } }
    }
    W->work += 2 * (uint64_t)L;
    return sub[v];
}

// One side of a tree path for the hub pass: Dijkstra from the tree vertices of side t (0: outside the subtree lo .. hi,
// 1: inside it; the path's interior, marked rm, neither) over the vertices outside the tree, priced as the moves price
// a path, under bound; the outside vertices settled from side 0 listed in lst.
static int st_hub_side(StW *W, int t, int lo, int hi, int rm, double bound) {
    int s = ++W->stamp, *st = W->hs[t], *pr = W->hp[t], n0 = 0; double *d = W->hd[t];
    W->hn = 0;
    for (int p = 0; p < W->k; p++) {
        if ((p >= lo && p <= hi) != t) continue;
        int u = W->vl[W->pre[p]]; if (W->mk[u] == rm) continue;
        st[u] = s; d[u] = 0; pr[u] = -1; st_push(W, 0, u);
    }
    while (W->hn) {
        StH h = st_pop(W); int u = h.v;
        if (st[u] != s || h.d > d[u]) continue;
        if (h.d >= bound) break;
        st[u] = -s;
        if (!W->in[u] && !t) W->lst[n0++] = u;
        W->work += W->off[u + 1] - W->off[u];
        for (int a = W->off[u]; a < W->off[u + 1]; a++) {
            int y = W->to[a];
            if (W->in[y] || st[y] == -s) continue;
            double x = h.d + W->wat[a] - W->pzt[y]; if (x < h.d) x = h.d;
            if (x < bound && (st[y] != s || x < d[y])) { st[y] = s; d[y] = x; pr[y] = u; st_push(W, x, y); }
        }
    }
    return n0;
}

static inline int st_hkey(StW *W, int i) { return st_key(W, i) || W->pz[W->vl[i]] > 0; }
// The hub pass (with prizes): for each tree path between key or prized vertices (sides A and B once it is out, c its
// weight), the searches from A and from B bounded by c plus the largest prize, and the outside vertex v of least
// dA(v) + dB(v) + 2 p(v) - hang(v) below c (a path from each side to v, v's prize counted once, the hang's other
// vertices with it): the path re-routed through a new Steiner node that carries the prized subtree hanging from it.
// Made when the tree rebuilt is lower, else undone; 1 if made.
static inline int st_late(StW *W) { return W->cend > 0 && cpu_now() >= W->cend; }
static int st_hub(StW *W) {
    if (W->stale) st_rebuild(W);
    int k = W->k, nc = 0, *bl = W->lst2;
    for (int i = 0; i < k; i++) if (W->par[i] >= 0 && st_hkey(W, i)) bl[nc++] = W->vl[i];
    if (++W->hgen == 0x7fffffff) { memset(W->hvs, 0, sizeof(int) * W->n); W->hgen = 1; }
    W->work += k;
    for (int q0 = 0; q0 < nc && !st_over(W) && !st_late(W); q0++) {
        int b = W->loc[bl[q0]], j = b, ni = 0;
        double c = W->wt[W->pe[j]]; j = W->par[j];
        while (!st_hkey(W, j)) { W->cand[ni++] = j; c += W->wt[W->pe[j]]; j = W->par[j]; }
        int s = st_newmark(W, 64);
        for (int q = 0; q < ni; q++) W->mk[W->vl[W->cand[q]]] = s - 1;
        double bd = c + W->pz[W->pbest];
        int na = st_hub_side(W, 0, W->tin[b], W->tout[b], s - 1, bd);
        if (!na) continue;
        st_hub_side(W, 1, W->tin[b], W->tout[b], s - 1, bd);
        int best = -1, sB = W->hs[1][W->vl[b]]; double bv = c - st_eps(W->cost);
        for (int i = 0; i < na; i++) {
            int u = W->lst[i];
            if (W->hs[1][u] != sB) continue;
            double e = W->hd[0][u] + W->hd[1][u] + 2 * W->pzt[u];
            if (W->hvs[u] != W->hgen) { W->hvs[u] = W->hgen; W->hval[u] = st_hang(W, u, 0); }
            if (W->hval[u] > W->pzt[u] && e - W->hval[u] < bv) { bv = e - W->hval[u]; best = u; }
        }
        W->work += na;
        if (best < 0) continue;
        int r0 = W->root; double c0 = W->cost;
        memcpy(W->hsave, W->in, W->n); W->work += W->n;
        for (int q = 0; q < ni; q++) W->in[W->vl[W->cand[q]]] = 0;
        for (int t = 0; t < 2; t++) for (int u = W->hp[t][best]; u >= 0 && !W->in[u]; u = W->hp[t][u]) W->in[u] = 1;
        st_hang(W, best, 1);
        st_rebuild(W);
        if (W->cost < c0 - st_eps(c0) + st_slack(W)) return 1;
        memcpy(W->in, W->hsave, W->n); W->root = r0; st_rebuild(W);
    }
    return 0;
}


// The plateau walk's state: each vertex's tabu end (in moves) and tree neighbours; the candidates (the tree's vertices
// and the outside vertices with a tree neighbour) and each one's place; the edges among the tree's vertices by rank
// (true weight, then index); the tree's binary lifting (2^j-th ancestor, heaviest edge up to it); an add's scratch.
typedef struct StP {
    long *tabu; int *nb, *cv, *cpos, nc, *rank, *ie, *ie2, ni, L, *up, *dep, *vx, *vy, *vi, *vf, *vu, *vv, *vo;
    double *mx, *vw, wmax;   // wmax: the tree's heaviest edge
} StP;

#define ST_TENURE 10   // the plateau walk: a vertex moved stays put for ST_TENURE to 2 ST_TENURE - 1 moves

// the edges 0 .. m - 1 into ord by rising weight, then index: a stable radix sort on the bits of the weights (>= 0, so
// their bits rise with them) by bytes from the lowest, a byte on which every weight agrees skipped
static void st_pw_order(const double *w, int m, int *ord) {
    uint64_t *k = malloc(sizeof(uint64_t) * ((size_t)m + 1)), *k2 = malloc(sizeof(uint64_t) * ((size_t)m + 1));
    int *o2 = malloc(sizeof(int) * ((size_t)m + 1));
    size_t (*cnt)[256] = calloc(8, sizeof *cnt);
    if (!k || !k2 || !o2 || !cnt) abort();
    for (int e = 0; e < m; e++) {
        memcpy(&k[e], &w[e], sizeof(uint64_t)); ord[e] = e;
        for (int b = 0; b < 8; b++) cnt[b][(k[e] >> (8 * b)) & 255]++;
    }
    for (int b = 0; b < 8 && m > 0; b++) {
        if (cnt[b][(k[0] >> (8 * b)) & 255] == (size_t)m) continue;
        for (size_t d = 0, s = 0; d < 256; d++) { size_t c = cnt[b][d]; cnt[b][d] = s; s += c; }
        for (int i = 0; i < m; i++) { size_t at = cnt[b][(k[i] >> (8 * b)) & 255]++; k2[at] = k[i]; o2[at] = ord[i]; }
        memcpy(k, k2, sizeof(uint64_t) * m); memcpy(ord, o2, sizeof(int) * m);
    }
    free(k); free(k2); free(o2); free(cnt);
}
// a[0 .. n) by key[a[i]]: insertion below 16, else heap sort (one copy per key type)
#define ST_PW_SORT(name, T) \
static void name(int *a, int n, const T *key) { \
    if (n < 16) { for (int i = 1; i < n; i++) { int z = a[i], b = i - 1; T x = key[z]; while (b >= 0 && key[a[b]] > x) { a[b + 1] = a[b]; b--; } a[b + 1] = z; } return; } \
    for (int i = n / 2 - 1; i >= 0; i--) { int r = i; while (1) { int c = 2 * r + 1; if (c >= n) break; if (c + 1 < n && key[a[c + 1]] > key[a[c]]) c++; if (key[a[c]] <= key[a[r]]) break; int t = a[c]; a[c] = a[r]; a[r] = t; r = c; } } \
    for (int e = n - 1; e > 0; e--) { int t = a[0]; a[0] = a[e]; a[e] = t; int r = 0; while (1) { int c = 2 * r + 1; if (c >= e) break; if (c + 1 < e && key[a[c + 1]] > key[a[c]]) c++; if (key[a[c]] <= key[a[r]]) break; t = a[c]; a[c] = a[r]; a[r] = t; r = c; } } \
}
ST_PW_SORT(st_pw_sorti, int)
ST_PW_SORT(st_pw_sortd, double)
static inline int st_anc(StW *W, int a, int b) { return W->tin[a] <= W->tin[b] && W->tin[b] <= W->tout[a]; }
static int st_lca(StW *W, StP *P, int a, int b) {
    if (st_anc(W, a, b)) return a;
    if (st_anc(W, b, a)) return b;
    for (int j = P->L - 1; j >= 0; j--) { int c = P->up[j * W->k + a]; if (!st_anc(W, c, b)) a = c; }
    return P->up[a];
}
// the heaviest edge on the tree path from local vertex x up s levels
static double st_upmax(StW *W, StP *P, int x, int s) {
    double m = 0;
    for (int j = 0; s; j++, s >>= 1) if (s & 1) { if (P->mx[j * W->k + x] > m) m = P->mx[j * W->k + x]; x = P->up[j * W->k + x]; }
    return m;
}
static void st_pw_cand(StP *P, int v, int on) {   // v into or out of the candidates
    if (on && P->cpos[v] < 0) { P->cpos[v] = P->nc; P->cv[P->nc++] = v; }
    else if (!on && P->cpos[v] >= 0) { int q = P->cpos[v], z = P->cv[--P->nc]; P->cv[q] = z; P->cpos[z] = q; P->cpos[v] = -1; }
}
// The tree of the state: Kruskal over its edges by rank (the state is joined), framed from its first vertex, lifted.
static void st_pw_tree(StW *W, StP *P) {
    int k = W->k, *uf = W->uf; W->nte = 0;
    for (int i = 0; i < k; i++) uf[i] = i;
    for (int p = 0; p < P->ni && W->nte < k - 1; p++) {
        int e = P->ie[p], x = uf_find(uf, W->loc[W->eu[e]]), y = uf_find(uf, W->loc[W->ev[e]]);
        if (x != y) { uf[x] = y; W->te[W->nte++] = e; }
    }
    if (W->nte != k - 1) abort();
    W->work += (uint64_t)P->ni + k;
    st_frame(W, W->vl[0]);
    int L = 1; while ((1 << L) < k) L++;
    P->L = L;
    P->wmax = 0;
    for (int p = 0; p < k; p++) {
        int i = W->pre[p], q = W->par[i];
        if (q >= 0 && W->w[W->pe[i]] > P->wmax) P->wmax = W->w[W->pe[i]];
        P->dep[i] = q < 0 ? 0 : P->dep[q] + 1; P->up[i] = q < 0 ? i : q; P->mx[i] = q < 0 ? 0 : W->w[W->pe[i]];
    }
    for (int j = 1; j < L; j++)
        for (int i = 0; i < k; i++) {
            int h = P->up[(j - 1) * k + i]; double a = P->mx[(j - 1) * k + i], b = P->mx[(j - 1) * k + h];
            P->up[j * k + i] = P->up[(j - 1) * k + h]; P->mx[j * k + i] = a > b ? a : b;
        }
    W->work += (uint64_t)k * L;
}
// The price of dropping tree vertex i: its parts (children's subtrees, the rest) joined again by the lightest edges
// among the tree's other vertices, less its tree edges, plus its prize; INFINITY when they cannot be joined or above lim.
static double st_pw_drop(StW *W, StP *P, int i, double lim) {
    int v = W->vl[i], t = st_tdeg(W, i), nch = 0, *ch = P->vx, *uf = P->vi;
    double out = 0;
    for (int a = W->toff[i]; a < W->toff[i + 1]; a++) { out += W->w[W->ted[a]]; if (W->tnb[a] != W->par[i]) ch[nch++] = W->tnb[a]; }
    if (t == 1) return W->pz[v] - out;
    for (int a = 1; a < nch; a++) { int x = ch[a], b = a - 1; while (b >= 0 && W->tin[ch[b]] > W->tin[x]) { ch[b + 1] = ch[b]; b--; } ch[b + 1] = x; }
    for (int a = 0; a < t; a++) uf[a] = a;
    double top = out - W->pz[v] + lim, c = 0; int joined = 0, p = 0, lo = W->tin[i], hi = W->tout[i];
    for (; p < P->ni && joined < t - 1 && c <= top; p++) {
        int e = P->ie[p], x = W->loc[W->eu[e]], y = W->loc[W->ev[e]], px = nch, py = nch;
        if (x == i || y == i) continue;
        int tx = W->tin[x], ty = W->tin[y];
        if (tx >= lo && tx <= hi) { px = 0; while (px + 1 < nch && W->tin[ch[px + 1]] <= tx) px++; }
        if (ty >= lo && ty <= hi) { py = 0; while (py + 1 < nch && W->tin[ch[py + 1]] <= ty) py++; }
        if (px == py) continue;
        px = uf_find(uf, px); py = uf_find(uf, py);
        if (px == py) continue;
        uf[px] = py; c += W->w[e]; joined++;
    }
    W->work += (uint64_t)p + t;
    return joined == t - 1 && c <= top ? c - out + W->pz[v] : INFINITY;
}
// The price of adding outside vertex u: the spanning tree of the tree and u's edges into it, less the tree's, less u's
// prize; on the virtual tree of u's tree neighbours (them and their consecutive common ancestors, each virtual edge
// the heaviest of its tree path), Kruskal over its edges and u's.
static double st_pw_add(StW *W, StP *P, int u, double lim) {
    int d = 0, *y = P->vx, *x = P->vy, *ix = P->vi, *eu = P->vu, *ev = P->vv, *o = P->vo; double *ew = P->vw, cmin = INFINITY, sv = 0;
    for (int a = W->off[u]; a < W->off[u + 1]; a++) if (W->in[W->to[a]]) {
        double c = W->wa[a]; y[d] = W->loc[W->to[a]]; ew[d++] = c;
        if (c < cmin) cmin = c;
        if (c < P->wmax) sv += c - P->wmax;
    }
    W->work += W->off[u + 1] - W->off[u];
    if (!d) return INFINITY;
    if (d == 1) return ew[0] - W->pz[u];
    // each edge of u's past its lightest saves at most the tree's heaviest edge less its own weight
    if (cmin - W->pz[u] + sv - (cmin < P->wmax ? cmin - P->wmax : 0) > lim) return INFINITY;
    int nx = 0;   // the virtual tree's vertices by preorder: u's tree neighbours and their consecutive common ancestors
    for (int a = 0; a < d; a++) x[nx++] = y[a];
    st_pw_sorti(x, nx, W->tin);
    for (int a = 0; a + 1 < d; a++) x[nx++] = st_lca(W, P, x[a], x[a + 1]);
    st_pw_sorti(x, nx, W->tin);
    int m = 0, ne = 0, sp = 0, *stk = o; double vs = 0, c = 0;
    for (int a = 0; a < nx; a++) if (!m || x[m - 1] != x[a]) x[m++] = x[a];
    for (int a = 0; a < m; a++) ix[x[a]] = a;
    for (int a = 0; a < m; a++) {   // virtual edges by a stack of ancestors
        while (sp && !st_anc(W, x[stk[sp - 1]], x[a])) sp--;
        if (sp) { int t = stk[sp - 1]; double h = st_upmax(W, P, x[a], P->dep[x[a]] - P->dep[x[t]]); eu[ne] = t; ev[ne] = a; ew[d + ne] = h; vs += h; ne++; }
        stk[sp++] = a;
    }
    for (int a = 0; a < d; a++) { eu[ne + a] = m; ev[ne + a] = ix[y[a]]; }
    // u's edges sit at ew[0 .. d), the virtual ones at ew[d .. d + ne): an order of all by weight
    int nall = d + ne;
    for (int a = 0; a < nall; a++) o[a] = a;
    st_pw_sortd(o, nall, ew);
    int *uf = P->vf, joined = 0;
    for (int a = 0; a <= m; a++) uf[a] = a;
    for (int a = 0; a < nall && joined < m; a++) {
        int q = o[a], pu = q < d ? eu[ne + q] : eu[q - d], pv = q < d ? ev[ne + q] : ev[q - d];
        int rx = uf_find(uf, pu), ry = uf_find(uf, pv);
        if (rx == ry) continue;
        uf[rx] = ry; c += ew[q]; joined++;
    }
    W->work += (uint64_t)nall * (P->L + 4);
    return c - vs - W->pz[u];
}

// The plateau walk from the vertex set x (made on the first call; a joined set): its tree, the candidates, the edges.
static void st_pw_new(StW *W, const uint8_t *x) {
    int n = W->n, m = W->m, dmax = 1;
    StP *P = calloc(1, sizeof *P); if (!P) abort();
    W->pw = P;
    for (int v = 0; v < n; v++) if (W->off[v + 1] - W->off[v] > dmax) dmax = W->off[v + 1] - W->off[v];
    int lm = 1; while ((1 << lm) < n) lm++;
    size_t N = (size_t)n + 1, M = (size_t)m + 1, D = 3 * (size_t)dmax + 3, LK = (size_t)lm * N;
    P->tabu = calloc(N, sizeof(long)); P->nb = calloc(N, sizeof(int)); P->cv = malloc(sizeof(int) * N); P->cpos = malloc(sizeof(int) * N);
    P->rank = malloc(sizeof(int) * M); P->ie = malloc(sizeof(int) * M); P->ie2 = malloc(sizeof(int) * M);
    P->up = malloc(sizeof(int) * LK); P->mx = malloc(sizeof(double) * LK); P->dep = malloc(sizeof(int) * N); P->vi = malloc(sizeof(int) * N);
    P->vx = malloc(sizeof(int) * D); P->vy = malloc(sizeof(int) * D); P->vf = malloc(sizeof(int) * D); P->vu = malloc(sizeof(int) * D);
    P->vv = malloc(sizeof(int) * D); P->vo = malloc(sizeof(int) * D); P->vw = malloc(sizeof(double) * D);
    if (!P->tabu || !P->nb || !P->cv || !P->cpos || !P->rank || !P->ie || !P->ie2 || !P->up || !P->mx || !P->dep || !P->vi
        || !P->vx || !P->vy || !P->vf || !P->vu || !P->vv || !P->vo || !P->vw) abort();
    st_pw_order(W->w, m, P->ie2);   // the edges by rank
    for (int r = 0; r < m; r++) P->rank[P->ie2[r]] = r;
    W->work += (uint64_t)m * 20;
    st_true(W); W->k = 0;
    for (int v = 0; v < n; v++) { W->in[v] = x[v]; P->cpos[v] = -1; if (x[v]) { W->loc[v] = W->k; W->vl[W->k++] = v; } }
    for (int v = 0; v < n; v++) if (W->in[v]) for (int a = W->off[v]; a < W->off[v + 1]; a++) P->nb[W->to[a]]++;
    for (int v = 0; v < n; v++) if (W->in[v] || P->nb[v]) st_pw_cand(P, v, 1);
    P->ni = 0;   // the edges among the tree's vertices, by rank
    for (int r = 0; r < m; r++) { int e = P->ie2[r]; if (W->in[W->eu[e]] && W->in[W->ev[e]]) P->ie[P->ni++] = e; }
    W->work += 4 * (uint64_t)m + 2 * (uint64_t)W->off[n];
    st_pw_tree(W, P);
    W->bcost = W->cost; memcpy(W->bin, W->in, n); W->has = 1;
}

// Vertex v in or out of the state: the tree's list, its neighbours' counts and the candidates, the edges among the
// tree's vertices (v's merged in by rank, or dropped), then the tree.
static void st_pw_move(StW *W, StP *P, int v) {
    int on = !W->in[v], ni = 0, d = 0, *es = P->vx;
    W->in[v] = on;
    if (on) { W->loc[v] = W->k; W->vl[W->k++] = v; }
    else { int i = W->loc[v], z = W->vl[--W->k]; W->vl[i] = z; W->loc[z] = i; }
    for (int a = W->off[v]; a < W->off[v + 1]; a++) {
        int y = W->to[a]; P->nb[y] += on ? 1 : -1;
        if (!W->in[y]) st_pw_cand(P, y, P->nb[y] > 0);
        else if (on) {   // v's edges into the tree by rank
            int e = W->eid[a], b = d++; while (b > 0 && P->rank[es[b - 1]] > P->rank[e]) { es[b] = es[b - 1]; b--; } es[b] = e;
        }
    }
    st_pw_cand(P, v, on || P->nb[v] > 0);
    if (on) {
        for (int p = 0, q = 0; p < P->ni || q < d; )
            P->ie2[ni++] = q >= d || (p < P->ni && P->rank[P->ie[p]] < P->rank[es[q]]) ? P->ie[p++] : es[q++];
    } else {
        for (int p = 0; p < P->ni; p++) { int e = P->ie[p]; if (W->eu[e] != v && W->ev[e] != v) P->ie2[ni++] = e; }
    }
    int *t = P->ie; P->ie = P->ie2; P->ie2 = t; P->ni = ni;
    W->work += (uint64_t)(W->off[v + 1] - W->off[v]) + ni;
    st_pw_tree(W, P);
}

// The plateau walk (with prizes) until the work clock's stop or cpu_end (read before each move and every 64 candidates,
// the move then not made): single-vertex moves, the candidates read in a random order, the first not rising taken (a
// vertex added, or dropped with the rest still joined, priced by the spanning tree of the new set under the true
// weights less the prizes taken), else the least rising; a vertex moved is tabu for ST_TENURE to 2 ST_TENURE - 1 moves
// unless its move goes below the walk's best.
static void st_plateau(StW *W, double cpu_end) {
    StP *P = W->pw; long *tabu = P->tabu;
    while (!st_over(W) && !(cpu_end > 0 && cpu_now() >= cpu_end)) {
        int k = W->k, bv = -1, late = 0; long t = ++W->steps;
        double c0 = W->cost, eps = st_eps(W->bcost), bd = INFINITY; int q = 0;
        for (; q < P->nc; q++) {   // a random order, drawn as it is read
            if (cpu_end > 0 && (q & 63) == 63 && cpu_now() >= cpu_end) { late = 1; break; }
            int j = q + rng_below(&W->rng, P->nc - q), v = P->cv[j];
            P->cv[j] = P->cv[q]; P->cpos[P->cv[j]] = j; P->cv[q] = v; P->cpos[v] = q;
            double lim = bd < INFINITY ? bd + eps : INFINITY;
            double dv = W->in[v] ? (k > 1 ? st_pw_drop(W, P, W->loc[v], lim) : INFINITY) : st_pw_add(W, P, v, lim);
            if (dv == INFINITY) continue;
            int asp = c0 + dv < W->bcost - eps;
            if (tabu[v] > t && !asp) continue;
            if (asp || dv <= eps) { bv = v; break; }
            if (dv < bd) { bd = dv; bv = v; }
        }
        W->work += q;
        if (bv < 0 || late) break;
        tabu[bv] = t + ST_TENURE + rng_below(&W->rng, ST_TENURE);
        st_pw_move(W, P, bv);
        if (W->cost < W->bcost - eps) { W->bcost = W->cost; memcpy(W->bin, W->in, W->n); }
    }
}

static StW *st_new(int n, int m, const int *eu, const int *ev, const double *w, const uint8_t *term, const double *pz,
                   uint64_t seed, double sigma) {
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
    W->wa = malloc(sizeof(double) * 2 * (size_t)m + 1); W->wan = malloc(sizeof(double) * 2 * (size_t)m + 1);
    for (int a = 0; a < 2 * m; a++) W->wa[a] = w[W->eid[a]];
    for (int v = 0; v < n; v++) if (term[v]) W->terms[W->nt++] = v;
    if (W->nt < 2 && !pz) abort();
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
    W->dirty = calloc(N, 1); W->dq = malloc(sizeof(int) * N); W->onj = calloc(N, 1);
    W->kvst = calloc(N, sizeof(int)); W->kvl = malloc(sizeof(int) * N); W->usz = malloc(sizeof(int) * N);
    W->wt = W->w; W->wat = W->wa; W->mks = 64; W->local = 0; W->root = -1;
    if (pz) {
        W->pz = malloc(sizeof(double) * N); W->pzn = malloc(sizeof(double) * N); W->pzt = W->pz;
        W->sub = malloc(sizeof(double) * N); W->tot = malloc(sizeof(double) * N); W->kp = calloc(N, 1);
        memcpy(W->pz, pz, sizeof(double) * n);
        for (int v = 0; v < n; v++) { W->ptot += pz[v]; if (pz[v] > pz[W->pbest]) W->pbest = v; }
        for (int t = 0; t < 2; t++) {
            W->hd[t] = malloc(sizeof(double) * N); W->hp[t] = malloc(sizeof(int) * N); W->hs[t] = calloc(N, sizeof(int));
        }
        W->hval = malloc(sizeof(double) * N); W->hw = malloc(sizeof(double) * N); W->hvs = calloc(N, sizeof(int));
        W->hord = malloc(sizeof(int) * N); W->hpr = malloc(sizeof(int) * N); W->hsave = malloc(N);
    }
    return W;
}

StW *pfa_steiner_new(int n, int m, const int *eu, const int *ev, const double *w, const uint8_t *term, uint64_t seed,
                     double sigma) {
    StW *W = st_new(n, m, eu, ev, w, term, NULL, seed, sigma);
    W->bcost = INFINITY;
    return W;
}
// The prize-collecting tree: no terminals, each vertex's prize pz.
StW *pfa_steiner_new_pc(int n, int m, const int *eu, const int *ev, const double *w, const double *pz, uint64_t seed,
                        double sigma) {
    uint8_t *term = calloc(n + 1, 1); StW *W = st_new(n, m, eu, ev, w, term, pz, seed, sigma); free(term);
    return W;
}

void pfa_steiner_free(StW *W) {
    void *p[] = {W->off, W->to, W->eid, W->eu, W->ev, W->w, W->noisy, W->term, W->terms, W->in, W->bin, W->vl, W->loc, W->te, W->toff, W->tnb,
                 W->ted, W->par, W->pe, W->tin, W->tout, W->pre, W->dist, W->pred, W->st, W->mk, W->uf, W->cand,
                 W->comp, W->lst, W->lst2, W->ord, W->tw, W->heap, W->dirty, W->dq, W->pz, W->pzn, W->sub,
                 W->tot, W->kp, W->onj, W->wa, W->wan, W->kvst, W->kvl, W->usz, W->hd[0], W->hd[1], W->hp[0],
                 W->hp[1], W->hs[0], W->hs[1], W->hval, W->hw, W->hvs, W->hord, W->hpr, W->hsave};
    for (size_t i = 0; i < sizeof p / sizeof *p; i++) free(p[i]);
    if (W->pw) {
        StP *P = W->pw;
        void *q[] = {P->tabu, P->nb, P->cv, P->cpos, P->rank, P->ie, P->ie2, P->up, P->mx, P->dep, P->vi, P->vx, P->vy, P->vf,
                     P->vu, P->vv, P->vo, P->vw};
        for (size_t i = 0; i < sizeof q / sizeof *q; i++) free(q[i]);
        free(P);
    }
    free(W);
}

double pfa_steiner_slice(StW *W, long left, int noise, double cpu_end);
// The region kick (with prizes): a ball of `ball` vertices about a random vertex of the walk's best (breadth first),
// the best's tree outside it contracted to one vertex per part, joined to each ball vertex by its lightest edge into
// the part and prized above any tree of the sub-graph; a walk on the sub-graph from the best's
// restriction for rwork work per sub-graph edge; its best put back, then the descent near the changes.
static void st_kick_region(StW *W) {
    memcpy(W->in, W->bin, W->n); st_tie(W); st_rebuild(W); st_clean(W);
    int n = W->n, *id = malloc(sizeof(int) * n), *q = W->cand, qt = 0;
    for (int v = 0; v < n; v++) id[v] = -1;
    int c = W->vl[rng_below(&W->rng, W->k)];
    id[c] = qt; q[qt++] = c;
    for (int qh = 0; qh < qt && qt < W->ball; qh++)
        for (int a = W->off[q[qh]]; a < W->off[q[qh] + 1] && qt < W->ball; a++) { int u = W->to[a]; if (id[u] < 0) { id[u] = qt; q[qt++] = u; } }
    int b = qt, nb = b;
    for (int i = 0; i < W->k; i++) {   // the parts of the tree outside the ball
        if (id[W->vl[i]] >= 0) continue;
        int *s = W->uf, sp = 0; s[sp++] = i; id[W->vl[i]] = nb;
        while (sp) {
            int j = s[--sp];
            for (int a = W->toff[j]; a < W->toff[j + 1]; a++) { int y = W->tnb[a]; if (id[W->vl[y]] < 0) { id[W->vl[y]] = nb; s[sp++] = y; } }
        }
        nb++;
    }
    int cap = 1; for (int i = 0; i < b; i++) cap += W->off[q[i] + 1] - W->off[q[i]];
    int *su = malloc(sizeof(int) * cap), *sv = malloc(sizeof(int) * cap), *at = malloc(sizeof(int) * (nb + 1)), ms = 0;
    double *sw = malloc(sizeof(double) * cap), *spz = calloc(nb + 1, sizeof(double)), big = 1;
    for (int j = b; j < nb; j++) at[j] = -1;
    for (int i = 0; i < b; i++) {
        int v = q[i]; spz[i] = W->pz ? W->pz[v] : 0; big += spz[i];
        for (int a = W->off[v]; a < W->off[v + 1]; a++) {
            int u = W->to[a], j = id[u]; double x = W->w[W->eid[a]];
            if (j < 0 || (j < b && j <= i)) continue;
            if (j >= b && at[j] >= 0 && su[at[j]] == i) { if (x < sw[at[j]]) sw[at[j]] = x; continue; }
            if (j >= b) at[j] = ms;
            su[ms] = i; sv[ms] = j; sw[ms++] = x; big += x;
        }
    }
    W->work += (uint64_t)n + cap;
    for (int j = b; j < nb; j++) spz[j] = big;
    StW *S = pfa_steiner_new_pc(nb, ms, su, sv, sw, spz, W->rng ^ 0x5bd1e995u, W->sigma);
    rng_below(&W->rng, 2);
    S->local = W->local;
    for (int i = 0; i < b; i++) S->in[i] = W->in[q[i]];
    for (int j = b; j < nb; j++) S->in[j] = 1;
    st_rebuild(S); st_keep(S); S->phase = 2; st_descent_new(S);
    pfa_steiner_slice(S, (long)(W->rwork * ms) + 1, 0, 0);
    for (int i = 0; i < b; i++) if (W->in[q[i]] != S->bin[i]) { W->in[q[i]] = S->bin[i]; st_touch(W, q[i]); }
    W->work += S->work;
    pfa_steiner_free(S); free(id); free(su); free(sv); free(at); free(sw); free(spz);
    st_rebuild(W);
}

// The walk for `left` counted work or until cpu_end (process CPU, read every ST_TICK work once a first state is built,
// st_tick; 0: none; a step in progress is cut at the slice's end, its state kept): the first state (Mehlhorn's tree,
// under noise when `noise`), then descents and kicks. Returns the walk's best (true weights).
static double st_slice(StW *W, long left, int noise, double cpu_end) {
    W->stop = W->work + (uint64_t)(left > 0 ? left : 1);
    W->send = W->has ? cpu_end : 0; W->stick = W->work; W->sread = 0;
    while (!st_over(W)) {
        switch (W->phase) {
        case 0:
            if (W->has && W->built < W->nbuild) {   // a tree built anew: the shortest-path construction under noise
                st_true(W); st_noise(W, W->sigma); st_seeds(W, 0); st_tm(W);
                st_tie(W); st_rebuild(W); W->phase = 2;
            } else if (!W->has) {
                if (noise) { st_true(W); st_noise(W, W->sigma); } else st_tie(W);
                if (W->pz) st_seeds(W, noise);
                st_mehlhorn(W); st_rebuild(W); W->phase = noise ? 1 : 2;
                W->send = cpu_end; W->stick = W->work;
            } else if (W->pz && rng_below(&W->rng, 1000) < W->region) {
                st_kick_region(W); W->phase = 3;
            } else if (rng_below(&W->rng, 1000) < W->local) {
                st_kick_local(W); W->phase = 3;
            } else {
                memcpy(W->in, W->bin, W->n);
                st_noise(W, W->sigma * rng_unit(&W->rng));
                st_rebuild(W); W->phase = 1;
            }
            st_descent_new(W);
            break;
        case 1:
            if (!st_descend(W)) break;
            st_tie(W); st_rebuild(W); W->phase = 2; st_descent_new(W);
            break;
        default: {
            W->dl = W->phase == 3; int done = st_descend(W); W->dl = 0;
            int had = W->has;
            st_keep(W);
            if (!done) break;
            if (W->built < W->nbuild) W->built++;
            else W->kicks += had;
            W->phase = 0;
            break;
        }
        }
    }
    W->send = 0;
    if (!W->has) {   // a slice too short for the first descent still leaves a state: the tree under the true weights
        st_true(W); st_rebuild(W); st_keep(W); W->phase = 2; st_descent_new(W);
    }
    return W->bcost;
}

// The fold: the union of the two sets, its tree under the true weights, the descent, for at most `left` work.
static double st_fold(StW *W, const uint8_t *a, const uint8_t *b, long left) {
    W->stop = W->work + (uint64_t)(left > 0 ? left : 1);
    W->phase = 0; st_clean(W);
    for (int v = 0; v < W->n; v++) W->in[v] = a[v] | b[v] | W->term[v];
    st_tie(W); st_rebuild(W);
    st_descent_new(W); st_descend(W);
    st_keep(W);
    return st_true_cost(W);
}

// Walks and folds share the run's remaining work. A refusal ends the run with the last saved tree.
// All scratch storage of the plain tree belongs to the walk, including a partially filled heap.
static double st_bounded(StW *W, long left, int noise, double cpu_end, const uint8_t *a, const uint8_t *b) {
    const uint64_t start = W->work;
    if (!cap_left) { pfa_cap_refuse(); W->slate = 1; return W->bcost; }
    W->limit.end = cap_open(start);
    double cost;
    if (setjmp(W->limit.stop)) {
        pfa_cap_refuse();
        W->slate = 1;
        W->has = isfinite(W->bcost);
        cost = W->bcost;
    } else {
        cost = a ? st_fold(W, a, b, left) : st_slice(W, left, noise, cpu_end);
    }
    W->limit.end = 0;
    cap_close(W->work - start);
    return cost;
}

double pfa_steiner_slice(StW *W, long left, int noise, double cpu_end) {
    return W->pz ? st_slice(W, left, noise, cpu_end) : st_bounded(W, left, noise, cpu_end, NULL, NULL);
}

double pfa_steiner_fold(StW *W, const uint8_t *a, const uint8_t *b, long left) {
    return W->pz ? st_fold(W, a, b, left) : st_bounded(W, left, 0, 0, a, b);
}

// The polish (with prizes): a vertex set's tree under the true weights, the descent, then the hub pass and the descent
// again while it gains, for at most `left` work and, the hub pass, until cpu_end (process CPU; 0: none); returns the
// true cost of the state it ends in.
double pfa_steiner_polish(StW *W, const uint8_t *x, long left, double cpu_end) {
    W->stop = W->work + (uint64_t)(left > 0 ? left : 1); W->cend = cpu_end;
    W->phase = 0; st_clean(W);
    for (int v = 0; v < W->n; v++) W->in[v] = x[v] | W->term[v];
    st_tie(W); st_rebuild(W);
    st_descent_new(W); st_descend(W);
    while (!st_over(W) && !st_late(W) && st_hub(W)) { st_descent_new(W); st_descend(W); }
    if (W->stale) st_rebuild(W);
    W->cend = 0;
    return st_true_cost(W);
}

// The plateau walk (with prizes) for `left` counted work or until cpu_end (process CPU; 0: none): from the vertex set
// x on the first call, then on from where it stopped; returns the true cost of the lowest state seen (its spanning
// tree, unpruned), kept as the walk's best.
double pfa_steiner_plateau(StW *W, const uint8_t *x, long left, double cpu_end) {
    if (!W->pw) st_pw_new(W, x);
    W->stop = W->work + (uint64_t)(left > 0 ? left : 1);
    st_plateau(W, cpu_end);
    return W->bcost;
}

// Whether a slice has hit a hard end (CPU or the run's work budget).
int pfa_steiner_late(StW *W) { return W->slate; }
// The state now (after a fold or the polish) or the walk's best, as a 0/1 mask; returns its true cost.
double pfa_steiner_state(StW *W, uint8_t *out) { memcpy(out, W->in, W->n); return st_true_cost(W); }
double pfa_steiner_best(StW *W, uint8_t *out) { if (!W->has) return INFINITY; memcpy(out, W->bin, W->n); return W->bcost; }
void pfa_steiner_mode(StW *W, int local, int region, int ball, double rwork, int build) {
    W->local = local; W->region = region; W->ball = ball; W->rwork = rwork; W->nbuild = build;
}
uint64_t pfa_steiner_work(StW *W) { return W->work; }
void pfa_steiner_books(StW *W, int64_t *out) { out[0] = W->kicks; out[1] = W->gains[0]; out[2] = W->gains[1]; out[3] = W->gains[2]; out[4] = (int64_t)W->work; }
// The tree of a vertex set under the true weights: its edges into out (at most n - 1); returns their count.
int pfa_steiner_tree(StW *W, const uint8_t *mask, int *out) {
    const uint64_t spent = W->work;
    for (int v = 0; v < W->n; v++) W->in[v] = mask[v] | W->term[v];
    st_true(W); st_rebuild(W);
    if (!W->pz) W->work = spent;   // decoding the winning mask is outside the walk
    memcpy(out, W->te, sizeof(int) * W->nte);
    return W->nte;
}

// ---- the presolve ----
// On a simple graph (no loops, no parallel edges): a non-terminal of degree 0 or 1 is deleted; one of degree 2 is
// replaced by an edge joining its neighbours (the lighter of it and an edge already there is kept); an edge with a
// path no longer than it between its ends that avoids it (a bounded Dijkstra of at most `probe` settled vertices) is
// deleted. Rounds until nothing changes, or until cpu_end (process CPU, 0: none), read every 64 edges of the long-edge
// test: the graph as reduced then is kept. Each edge left keeps the list of input edges it stands for.
// With prizes (pz0, the terminals the prized vertices): a prized vertex of degree 1 whose edge is lighter than its
// prize joins its neighbour, which takes the prize less the edge and keeps the edge's list (a vertex's list: the
// input edges that come with it); a prized vertex of degree 0 stays. A tree within a joined part, without the
// vertex it joined, is then out of reach: the best of those (a part whole, of value its prize when it joined) is
// kept aside.
// Out: vmap (n: the new index, -1 deleted), the edges left (ru, rv, rw) and their lists (coff, m + 1; cids); returns
// the number of vertices left and puts the number of edges left in *mout. With prizes also each vertex's prize (rpz)
// and list (aoff, n + 1; aids), and the part kept aside: lost = (its value, its vertex, its list's length), its list
// lids.
static int st_reduce(int n, int m, const int *eu0, const int *ev0, const int64_t *w0, const uint8_t *term0,
                     const int64_t *pz0, const uint8_t *fixed0, int probe, int rounds, double cpu_end, int *vmap, int *ru, int *rv,
                     int64_t *rw, int *coff, int *cids, int *mout, int64_t *rpz, int *aoff, int *aids, int64_t *lost,
                     int *lids) {
    // edges: a pool of m + merges; each with ends, weight, alive, its list as a linked list of input ids
    int cap = m + n + 2;
    int *eu = malloc(sizeof(int) * cap), *ev = malloc(sizeof(int) * cap), *hd = malloc(sizeof(int) * cap), *tl = malloc(sizeof(int) * cap);
    int64_t *w = malloc(sizeof(int64_t) * cap); uint8_t *al = calloc(cap, 1);
    int *nx = malloc(sizeof(int) * (m + 1));
    int ne = m;
    uint8_t *term = malloc(n + 1); memcpy(term, term0, n);
    uint8_t *fx = NULL; if (fixed0) { fx = malloc(n + 1); memcpy(fx, fixed0, n); }
    int64_t *pz = NULL, lbest = -1; int *ah = NULL, *at = NULL, lv = -1, lh = -1, lt = -1;
    if (pz0) { pz = malloc(sizeof(int64_t) * n); ah = malloc(sizeof(int) * n); at = malloc(sizeof(int) * n);
               for (int v = 0; v < n; v++) { pz[v] = pz0[v]; ah[v] = at[v] = -1; } }
    #define ATTACH(u, h, t) do { if (ah[u] < 0) ah[u] = (h); else nx[at[u]] = (h); at[u] = (t); } while (0)
    #define RQ(v) ((!term[v] && dg[v] <= 2) || (pz && term[v] && dg[v] == 1))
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
    int late = 0;
    for (int round = 0; round < rounds && !late; round++) {
        int changed = 0;
        // degree tests to a fixed point
        qn = 0; for (int v = 0; v < n; v++) if (va[v] && RQ(v)) q[qn++] = v;
        while (qn) {
            int v = q[--qn];
            if (!va[v] || !RQ(v)) continue;
            int es[2], ne2 = 0;
            for (int i = 0; i < an[v]; i++) { int e = al_[v][i]; if (al[e]) es[ne2++] = e; }
            if (ne2 != dg[v]) abort();
            if (term[v]) {   // a prized leaf: joins its neighbour when its edge is lighter than its prize
                int e = es[0], u = eu[e] == v ? ev[e] : eu[e];
                if (w[e] >= pz[v]) continue;
                if (pz[v] > lbest) { lbest = pz[v]; lv = v; lh = ah[v]; lt = at[v]; }
                al[e] = 0; dg[u]--; dg[v] = 0; va[v] = 0; changed = 1;
                pz[u] += pz[v] - w[e]; term[u] = 1;
                ATTACH(u, hd[e], tl[e]);
                if (ah[v] >= 0) ATTACH(u, ah[v], at[v]);
                if (RQ(u)) q[qn++] = u;
                continue;
            }
            if (ne2 <= 1) {
                va[v] = 0; changed = 1;
                if (ne2 == 1) {
                    int e = es[0], u = eu[e] == v ? ev[e] : eu[e];
                    al[e] = 0; dg[u]--; dg[v]--; if (RQ(u)) q[qn++] = u;
                }
                continue;
            }
            int e1 = es[0], e2 = es[1], a = eu[e1] == v ? ev[e1] : eu[e1], b = eu[e2] == v ? ev[e2] : eu[e2];
            al[e1] = al[e2] = 0; dg[a]--; dg[b]--; dg[v] = 0; va[v] = 0; changed = 1;
            if (a == b) { if (RQ(a)) q[qn++] = a; continue; }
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
            if (RQ(a)) q[qn++] = a;
            if (RQ(b)) q[qn++] = b;
            // compact a list grown long with dead entries
            for (int z = 0; z < 2; z++) { int u = z ? b : a; if (an[u] > 2 * dg[u] + 8) { int c = 0; for (int i = 0; i < an[u]; i++) if (al[al_[u][i]]) al_[u][c++] = al_[u][i]; an[u] = c; } }
        }
        // with fixed vertices (in every tree below the bound), the nearest-vertex test: a fixed t's lightest edge
        // t-u (c1, the next lightest c2) is in some optimal tree when u is fixed or a path from u avoiding t reaches
        // another fixed vertex within c2 - c1; t then joins u (u takes t's other edges, the lighter of two parallel
        // ones kept, and t's prize less the edge)
        for (int t = 0; fx && t < n; t++) {
            if (!va[t] || !fx[t] || dg[t] < 2) continue;
            int e1 = -1; int64_t c1 = INT64_MAX, c2 = INT64_MAX;
            for (int i = 0; i < an[t]; i++) { int e = al_[t][i]; if (!al[e]) continue;
                if (w[e] < c1) { c2 = c1; c1 = w[e]; e1 = e; } else if (w[e] < c2) c2 = w[e]; }
            int u = eu[e1] == t ? ev[e1] : eu[e1], ok = fx[u];
            if (!ok) {   // a bounded Dijkstra from u, not through t, to a fixed vertex
                int64_t bound = c2 - c1; int sm = ++stamp, settled = 0; hn = 0; dist[u] = 0; st[u] = sm; hp[hn].d = 0; hp[hn++].v = u;
                st[t] = sm; dist[t] = -1;
                while (hn && settled < probe && !ok) {
                    int64_t d = hp[0].d; int v = hp[0].v; hn--;
                    { int i = 0; while (1) { int c = 2 * i + 1; if (c >= hn) break; if (c + 1 < hn && hp[c + 1].d < hp[c].d) c++; if (hp[c].d >= hp[hn].d) break; hp[i] = hp[c]; i = c; } hp[i] = hp[hn]; }
                    if (d > dist[v] || v == t) continue;
                    if (d > bound) break;
                    if (fx[v] && v != u) { ok = 1; break; }
                    settled++;
                    for (int i = 0; i < an[v]; i++) {
                        int f = al_[v][i]; if (!al[f]) continue;
                        int y = eu[f] == v ? ev[f] : eu[f]; int64_t nd = d + w[f];
                        if (y == t || nd > bound) continue;
                        if (st[y] != sm || nd < dist[y]) {
                            st[y] = sm; dist[y] = nd;
                            if (hn == hcap) { hcap *= 2; hp = realloc(hp, sizeof(*hp) * hcap); }
                            int j = hn++; while (j > 0 && hp[(j - 1) >> 1].d > nd) { hp[j] = hp[(j - 1) >> 1]; j = (j - 1) >> 1; } hp[j].d = nd; hp[j].v = y;
                        }
                    }
                }
            }
            if (!ok) continue;
            al[e1] = 0; dg[t]--; dg[u]--; changed = 1;
            pz[u] += pz[t] - w[e1]; term[u] = 1; fx[u] = 1;
            ATTACH(u, hd[e1], tl[e1]);
            if (ah[t] >= 0) ATTACH(u, ah[t], at[t]);
            for (int i = 0; i < an[t]; i++) {   // t's other edges to u
                int e = al_[t][i]; if (!al[e]) continue;
                int y = eu[e] == t ? ev[e] : eu[e], old = -1;
                for (int k = 0; k < an[u]; k++) { int f = al_[u][k]; if (al[f] && (eu[f] == y || ev[f] == y)) { old = f; break; } }
                if (old >= 0 && w[old] <= w[e]) { al[e] = 0; dg[y]--; continue; }
                if (old >= 0) { al[old] = 0; dg[u]--; dg[y]--; }
                if (eu[e] == t) eu[e] = u; else ev[e] = u;
                ADDE(u, e);
            }
            dg[t] = 0; va[t] = 0;
        }
        if (round == rounds - 1) break;
        // the long-edge test
        int removed = 0;
        for (int e = 0; e < ne && probe > 0; e++) {
            if (cpu_end > 0 && (e & 63) == 0 && cpu_now() >= cpu_end) { late = 1; break; }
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
    if (pz) {
        int na = 0; aoff[0] = 0;
        for (int v = 0; v < n; v++) {
            if (vmap[v] < 0) continue;
            rpz[vmap[v]] = pz[v];
            if (ah[v] >= 0) for (int i = ah[v]; ; i = nx[i]) { aids[na++] = i; if (i == at[v]) break; }
            aoff[vmap[v] + 1] = na;
        }
        int nl = 0;
        if (lh >= 0) for (int i = lh; ; i = nx[i]) { lids[nl++] = i; if (i == lt) break; }
        lost[0] = lbest; lost[1] = lv; lost[2] = nl;
        free(pz); free(ah); free(at);
    }
    free(term); free(fx);
    for (int v = 0; v < n; v++) free(al_[v]);
    free(al_); free(dg); free(ac); free(an); free(va); free(q); free(dist); free(st); free(hp);
    free(eu); free(ev); free(hd); free(tl); free(w); free(al); free(nx);
    #undef ADDE
    #undef ATTACH
    #undef RQ
    return nn;
}

int pfa_steiner_reduce(int n, int m, const int *eu0, const int *ev0, const int64_t *w0, const uint8_t *term,
                       int probe, int rounds, double cpu_end, int *vmap, int *ru, int *rv, int64_t *rw, int *coff,
                       int *cids, int *mout) {
    return st_reduce(n, m, eu0, ev0, w0, term, NULL, NULL, probe, rounds, cpu_end, vmap, ru, rv, rw, coff, cids, mout, NULL,
                     NULL, NULL, NULL, NULL);
}
// The presolve with prizes: terminals are the prized vertices.
int pfa_steiner_reduce_pc(int n, int m, const int *eu0, const int *ev0, const int64_t *w0, const int64_t *pz,
                          int probe, int rounds, double cpu_end, int *vmap, int *ru, int *rv, int64_t *rw, int *coff,
                          int *cids, int *mout, int64_t *rpz, int *aoff, int *aids, int64_t *lost, int *lids) {
    uint8_t *term = malloc(n + 1); for (int v = 0; v < n; v++) term[v] = pz[v] > 0;
    int nn = st_reduce(n, m, eu0, ev0, w0, term, pz, NULL, probe, rounds, cpu_end, vmap, ru, rv, rw, coff, cids, mout, rpz, aoff,
                       aids, lost, lids);
    free(term);
    return nn;
}

// ---- reductions by dual ascent (with prizes) ----
typedef struct { int64_t d; int v; } StHI;   // a binary heap of integer keys, the least first
typedef struct { StHI *h; int n, cap; } StHeapI;
static void sth_push(StHeapI *H, int64_t d, int v) {
    if (H->n == H->cap) { H->cap = H->cap ? 2 * H->cap : 1024; H->h = realloc(H->h, sizeof(StHI) * H->cap); if (!H->h) abort(); }
    int i = H->n++;
    while (i > 0) { int p = (i - 1) >> 1; if (H->h[p].d <= d) break; H->h[i] = H->h[p]; i = p; }
    H->h[i].d = d; H->h[i].v = v;
}
static StHI sth_pop(StHeapI *H) {
    StHI *h = H->h, top = h[0], x = h[--H->n]; int i = 0, n = H->n;
    while (1) { int c = 2 * i + 1; if (c >= n) break; if (c + 1 < n && h[c + 1].d < h[c].d) c++; if (h[c].d >= x.d) break; h[i] = h[c]; i = c; }
    if (n) h[i] = x;
    return top;
}
// The vertices in every optimal tree: a prized vertex whose prize exceeds its distance to every vertex (tried in
// order of prize, at most `tries`), then any prized vertex whose prize exceeds its distance to a vertex so fixed
// (strict; one Dijkstra from the fixed set, each vertex fixed when settled becoming a source). Out: fixed (n, 1 if
// fixed); returns their count.
int pfa_steiner_fix_pc(int n, int m, const int *eu, const int *ev, const int64_t *w, const int64_t *pz, int tries,
                       uint8_t *fixed) {
    int *off = calloc(n + 1, sizeof(int)), *to = malloc(sizeof(int) * (2 * (size_t)m + 1));
    int64_t *wa = malloc(sizeof(int64_t) * (2 * (size_t)m + 1)), *d = malloc(sizeof(int64_t) * (n + 1));
    int *ord = malloc(sizeof(int) * (n + 1)), no = 0, nf = 0;
    StHeapI H = {0};
    for (int e = 0; e < m; e++) { off[eu[e] + 1]++; off[ev[e] + 1]++; }
    for (int v = 0; v < n; v++) off[v + 1] += off[v];
    int *f = malloc(sizeof(int) * (n + 1)); memcpy(f, off, sizeof(int) * (n + 1));
    for (int e = 0; e < m; e++) { to[f[eu[e]]] = ev[e]; wa[f[eu[e]]++] = w[e]; to[f[ev[e]]] = eu[e]; wa[f[ev[e]]++] = w[e]; }
    free(f);
    memset(fixed, 0, n);
    for (int v = 0; v < n; v++) if (pz[v] > 0) ord[no++] = v;
    for (int i = 0; i < no && i < tries; i++) {   // the most prized first: selection, no sort of the rest
        int b = i; for (int j = i + 1; j < no; j++) if (pz[ord[j]] > pz[ord[b]] || (pz[ord[j]] == pz[ord[b]] && ord[j] < ord[b])) b = j;
        int t = ord[b]; ord[b] = ord[i]; ord[i] = t;
        for (int v = 0; v < n; v++) d[v] = INT64_MAX;
        d[t] = 0; H.n = 0; sth_push(&H, 0, t); int settled = 0;
        while (H.n) {
            StHI x = sth_pop(&H);
            if (x.d > d[x.v]) continue;
            if (x.d >= pz[t]) break;
            settled++;
            for (int a = off[x.v]; a < off[x.v + 1]; a++) { int64_t nd = x.d + wa[a]; if (nd < d[to[a]]) { d[to[a]] = nd; sth_push(&H, nd, to[a]); } }
        }
        if (settled == n) { fixed[t] = 1; nf = 1; break; }
    }
    if (nf) {   // distances to the fixed set, each prized vertex nearer than its prize fixed and a source
        for (int v = 0; v < n; v++) d[v] = fixed[v] ? 0 : INT64_MAX;
        H.n = 0; for (int v = 0; v < n; v++) if (fixed[v]) sth_push(&H, 0, v);
        while (H.n) {
            StHI x = sth_pop(&H);
            if (x.d > d[x.v]) continue;
            if (!fixed[x.v] && x.d < pz[x.v]) { fixed[x.v] = 1; nf++; d[x.v] = 0; sth_push(&H, 0, x.v); continue; }
            for (int a = off[x.v]; a < off[x.v + 1]; a++) { int64_t nd = x.d + wa[a]; if (nd < d[to[a]]) { d[to[a]] = nd; sth_push(&H, nd, to[a]); } }
        }
    }
    free(off); free(to); free(wa); free(d); free(ord); free(H.h);
    return nf;
}

// With a fixed set (fixed, nonempty), rooted at its most prized vertex r, the problem is a Steiner arborescence:
// each edge two arcs of its weight; each other fixed vertex a terminal; each prized vertex v not fixed a terminal v'
// with arcs v -> v' of cost 0 and r -> v' of cost its prize. Wong's dual ascent on it (the active terminal of the
// smallest cut first, by a lazy heap of the cuts' sizes last seen; a terminal is active while the vertices reaching it
// over arcs of reduced cost 0 do not hold r) gives a bound lb and reduced costs rc. A vertex v is in no tree holding r
// of cost at most ub when lb + dr(v) + dt(v) > ub (dr: the rc distance from r; dt: to the nearest terminal), an edge
// u-v when lb + dr(u) + rc(u, v) + dt(v) > ub both ways (or an end is out); then what the kept edges do not join to
// r. Out: vkeep (n), ekeep (m), 1 kept; returns lb. The ascent ends after `work` arcs read (its bound then valid).
// With sat, the vertices r reaches over arcs of reduced cost 0; with zdeg, each vertex's arcs of reduced cost 0 into
// it; with o, the branch and bound's ascent (StDaOpt); NULL: none.
#define ST_DA_OUT (INT64_MAX / 16)   // the reduced cost of an arc at a vertex left out: never saturated
// The branch and bound's ascent (dapcstp's, an import): a terminal's component grows on after each raise while its
// cut stays within `eager` times the least waiting, and with `guide` (an edge mask: a tree) a cut holding two or
// more of its arcs waits behind every plain one (the bound then leaves the tree's arcs at low reduced cost).
typedef struct { double eager; const uint8_t *guide; } StDaOpt;
static int64_t st_da(int n, int m, const int *eu, const int *ev, const int64_t *w, const int64_t *pz,
                     const uint8_t *fixed, int r, const uint8_t *excl, int64_t ub, int64_t work, uint8_t *vkeep,
                     uint8_t *ekeep, int64_t *used, uint8_t *sat, int *zdeg, const StDaOpt *o);
int64_t pfa_steiner_da_pc(int n, int m, const int *eu, const int *ev, const int64_t *w, const int64_t *pz,
                          const uint8_t *fixed, int64_t ub, int64_t work, uint8_t *vkeep, uint8_t *ekeep) {
    int r = -1;
    for (int v = 0; v < n; v++) if (fixed[v] && (r < 0 || pz[v] > pz[r])) r = v;
    return st_da(n, m, eu, ev, w, pz, fixed, r, NULL, ub, work, vkeep, ekeep, NULL, NULL, NULL, NULL);
}
// With no vertex fixed, every tree by its root (an import of dapcstp's root enumeration): the prized vertices by
// falling prize (then index), the tree rooted at the first of them it holds; root k's trees hold none of the vertices
// before it (left out, their prizes paid). The ascent rooted at each k in turn (as pfa_steiner_da_pc, at most `work`
// arcs read in all) bounds its trees; what a root's tests keep, over the roots whose bound is at most ub, is kept.
// Once the prizes left out reach ub, no later root holds a tree below it. Returns the least bound (with that of the
// roots not reached: the prizes left out then); vkeep, ekeep all 1 when the roots were not all settled in `work`.
// With pv (NULL: none), the roots whose bound is at most ub are counted in *np and what the first `most` of them keep
// is put in pv (most x n) and pe (most x m), in their order.
int64_t pfa_steiner_da_roots(int n, int m, const int *eu, const int *ev, const int64_t *w, const int64_t *pz,
                             int64_t ub, int64_t work, uint8_t *vkeep, uint8_t *ekeep, int most, uint8_t *pv,
                             uint8_t *pe, int *np) {
    int *ord = malloc(sizeof(int) * (n + 1)), no = 0;
    uint8_t *excl = calloc(n + 1, 1), *fixed = calloc(n + 1, 1), *vk = malloc(n + 1), *ek = malloc(m + 1);
    for (int v = 0; v < n; v++) if (pz[v] > 0) ord[no++] = v;
    for (int i = 1; i < no; i++) {   // by falling prize, then index (insertion: stable)
        int v = ord[i], j = i - 1;
        while (j >= 0 && pz[ord[j]] < pz[v]) { ord[j + 1] = ord[j]; j--; }
        ord[j + 1] = v;
    }
    memset(vkeep, 0, (size_t)n); memset(ekeep, 0, (size_t)m);
    if (pv) *np = 0;
    int64_t lb = INT64_MAX, paid = 0, read = 0; int i = 0;
    for (; i < no && paid < ub && read < work; i++) {
        int64_t used = 0, b = st_da(n, m, eu, ev, w, pz, fixed, ord[i], excl, ub, work - read, vk, ek, &used, NULL, NULL, NULL);
        read += used;
        if (b < lb) lb = b;
        if (b <= ub) {
            for (int v = 0; v < n; v++) vkeep[v] |= vk[v];
            for (int e = 0; e < m; e++) ekeep[e] |= ek[e];
            if (pv && *np < most) { memcpy(pv + (size_t)*np * n, vk, n); memcpy(pe + (size_t)*np * m, ek, m); }
            if (pv) ++*np;
        }
        excl[ord[i]] = 1; paid += pz[ord[i]];
    }
    if (i < no && paid < lb) lb = paid;
    int64_t all = 0; for (int v = 0; v < n; v++) all += pz[v];
    if (all < lb) lb = all;   // a tree holding no prized vertex pays every prize
    if (i < no && paid < ub) { memset(vkeep, 1, (size_t)n); memset(ekeep, 1, (size_t)m); }   // roots left unsettled: nothing out
    free(ord); free(excl); free(fixed); free(vk); free(ek);
    return lb;
}
static int64_t st_da(int n, int m, const int *eu, const int *ev, const int64_t *w, const int64_t *pz,
                     const uint8_t *fixed, int r, const uint8_t *excl, int64_t ub, int64_t work, uint8_t *vkeep,
                     uint8_t *ekeep, int64_t *used, uint8_t *sat, int *zdeg, const StDaOpt *o) {
    int q = 0; int64_t paid = 0;
    for (int v = 0; v < n; v++) {
        if (excl && excl[v]) { paid += pz[v]; continue; }
        if (pz[v] > 0 && !fixed[v] && v != r) q++;
    }
    int N = n + q, A = 2 * m + 2 * q;
    int *tl = malloc(sizeof(int) * (A + 1)), *hd = malloc(sizeof(int) * (A + 1));
    int64_t *rc = malloc(sizeof(int64_t) * (A + 1));
    for (int e = 0; e < m; e++) {
        tl[2 * e] = eu[e]; hd[2 * e] = ev[e]; tl[2 * e + 1] = ev[e]; hd[2 * e + 1] = eu[e];
        rc[2 * e] = rc[2 * e + 1] = excl && (excl[eu[e]] || excl[ev[e]]) ? ST_DA_OUT : w[e];
    }
    int *terms = malloc(sizeof(int) * (N + 1)), nt = 0;
    for (int v = 0, i = 0; v < n; v++) {
        if (excl && excl[v]) continue;
        if (fixed[v] && v != r) terms[nt++] = v;
        if (pz[v] > 0 && !fixed[v] && v != r) {
            int a = 2 * m + 2 * i; tl[a] = v; hd[a] = n + i; rc[a] = 0; tl[a + 1] = r; hd[a + 1] = n + i; rc[a + 1] = pz[v];
            terms[nt++] = n + i++;
        }
    }
    int *io = calloc(N + 1, sizeof(int)), *ia = malloc(sizeof(int) * (A + 1)), *oo = calloc(N + 1, sizeof(int)), *oa = malloc(sizeof(int) * (A + 1));
    for (int a = 0; a < A; a++) { io[hd[a] + 1]++; oo[tl[a] + 1]++; }
    for (int v = 0; v < N; v++) { io[v + 1] += io[v]; oo[v + 1] += oo[v]; }
    { int *fi = malloc(sizeof(int) * (N + 1)), *fo = malloc(sizeof(int) * (N + 1));
      memcpy(fi, io, sizeof(int) * (N + 1)); memcpy(fo, oo, sizeof(int) * (N + 1));
      for (int a = 0; a < A; a++) { ia[fi[hd[a]]++] = a; oa[fo[tl[a]]++] = a; }
      free(fi); free(fo); }
    // the ascent
    int *mk = calloc(N + 1, sizeof(int)), stamp = 0, *S = malloc(sizeof(int) * (N + 1)), *cut = malloc(sizeof(int) * (A + 1));
    int64_t lb = paid, read = 0;
    StHeapI H = {0};
    for (int i = 0; i < nt; i++) sth_push(&H, 0, terms[i]);
    while (o && H.n && read < work) {   // the component grown on after each raise
        StHI x = sth_pop(&H);
        int t = x.v, ns = 0, nc = 0, act = 1, done = 0; stamp++;
        mk[t] = stamp; S[ns++] = t;
        while (1) {
            for (; done < ns && act; done++)   // the in-arcs of the vertices joined: reduced cost 0 joins, else the cut
                for (int j = io[S[done]]; j < io[S[done] + 1]; j++) {
                    int a = ia[j], u = tl[a]; read++;
                    if (mk[u] == stamp) continue;
                    if (rc[a]) { cut[nc++] = a; continue; }
                    if (u == r) { act = 0; break; }
                    mk[u] = stamp; S[ns++] = u;
                }
            if (!act) break;   // joined to the root: inactive for good
            int k = 0, g = 0; int64_t dl = INT64_MAX;
            for (int i = 0; i < nc; i++) {
                int a = cut[i]; if (mk[tl[a]] == stamp) continue;
                cut[k++] = a; if (rc[a] < dl) dl = rc[a];
                if (o->guide && a < 2 * m && o->guide[a >> 1]) g++;
            }
            nc = k; read += nc;
            if (nc == 0) break;   // nothing reaches t: t left out
            if (dl >= ST_DA_OUT) { lb = ST_DA_OUT; H.n = 0; break; }
            int64_t key = nc + (g > 1 ? (int64_t)g * A : 0);
            if (H.n && (double)key > o->eager * (double)H.h[0].d) { sth_push(&H, key, t); break; }
            for (int i = 0; i < nc; i++) rc[cut[i]] -= dl;
            lb += dl;
            for (int i = 0; i < nc && act; i++) {   // the tails of the arcs saturated join
                int a = cut[i], u = tl[a];
                if (rc[a] || mk[u] == stamp) continue;
                if (u == r) { act = 0; break; }
                mk[u] = stamp; S[ns++] = u;
            }
            if (!act) break;
        }
    }
    while (!o && H.n && read < work) {
        StHI x = sth_pop(&H);
        int t = x.v, ns = 0, nc = 0, act = 1; stamp++;
        mk[t] = stamp; S[ns++] = t;
        for (int i = 0; i < ns && act; i++)   // the vertices reaching t over arcs of reduced cost 0
            for (int j = io[S[i]]; j < io[S[i] + 1]; j++) {
                int a = ia[j], u = tl[a]; read++;
                if (rc[a] || mk[u] == stamp) continue;
                if (u == r) { act = 0; break; }
                mk[u] = stamp; S[ns++] = u;
            }
        if (!act) continue;   // joined to the root: inactive for good
        int64_t dl = INT64_MAX;
        for (int i = 0; i < ns; i++)
            for (int j = io[S[i]]; j < io[S[i] + 1]; j++) { int a = ia[j]; read++; if (mk[tl[a]] != stamp) { cut[nc++] = a; if (rc[a] < dl) dl = rc[a]; } }
        if (nc == 0) continue;   // nothing reaches t: no tree holds r and t; t left out
        if (dl >= ST_DA_OUT) { lb = ST_DA_OUT; break; }   // t reached only through a vertex left out: no tree
        if (H.n && nc > H.h[0].d) { sth_push(&H, nc, t); continue; }   // no longer the smallest: seen again later
        for (int i = 0; i < nc; i++) rc[cut[i]] -= dl;
        lb += dl;
        sth_push(&H, nc, t);
    }
    if (used) *used = read;
    // the tests
    int64_t *dr = malloc(sizeof(int64_t) * (N + 1)), *dt = malloc(sizeof(int64_t) * (N + 1));
    for (int z = 0; z < 2; z++) {   // z 0: from r along arcs; 1: to the terminals against them
        int64_t *d = z ? dt : dr; H.n = 0;
        for (int v = 0; v < N; v++) d[v] = INT64_MAX / 4;
        if (z) for (int i = 0; i < nt; i++) { d[terms[i]] = 0; sth_push(&H, 0, terms[i]); }
        else { d[r] = 0; sth_push(&H, 0, r); }
        while (H.n) {
            StHI x = sth_pop(&H);
            if (x.d > d[x.v]) continue;
            int lo = z ? io[x.v] : oo[x.v], hi = z ? io[x.v + 1] : oo[x.v + 1];
            for (int j = lo; j < hi; j++) {
                int a = z ? ia[j] : oa[j], u = z ? tl[a] : hd[a]; int64_t nd = x.d + rc[a];
                if (nd < d[u]) { d[u] = nd; sth_push(&H, nd, u); }
            }
        }
    }
    if (sat) for (int v = 0; v < n; v++) sat[v] = dr[v] == 0;
    if (zdeg) for (int v = 0; v < n; v++) {   // the arcs into v of reduced cost 0
        zdeg[v] = 0;
        for (int j = io[v]; j < io[v + 1]; j++) zdeg[v] += rc[ia[j]] == 0;
    }
    for (int v = 0; v < n; v++) vkeep[v] = !(excl && excl[v]) && (fixed[v] || v == r || lb + dr[v] + dt[v] <= ub);
    for (int e = 0; e < m; e++) {
        int64_t b1 = lb + dr[eu[e]] + rc[2 * e] + dt[ev[e]], b2 = lb + dr[ev[e]] + rc[2 * e + 1] + dt[eu[e]];
        ekeep[e] = vkeep[eu[e]] && vkeep[ev[e]] && (b1 <= ub || b2 <= ub);
    }
    // what the kept edges no longer join to r is out too (every tree holding r lies in its part)
    for (int v = 0; v < n; v++) mk[v] = 0;
    int *eo = calloc(n + 1, sizeof(int)), *ea = malloc(sizeof(int) * (2 * (size_t)m + 1)), ns = 0;
    for (int e = 0; e < m; e++) if (ekeep[e]) { eo[eu[e] + 1]++; eo[ev[e] + 1]++; }
    for (int v = 0; v < n; v++) eo[v + 1] += eo[v];
    { int *fe = malloc(sizeof(int) * (n + 1)); memcpy(fe, eo, sizeof(int) * (n + 1));
      for (int e = 0; e < m; e++) if (ekeep[e]) { ea[fe[eu[e]]++] = ev[e]; ea[fe[ev[e]]++] = eu[e]; }
      free(fe); }
    mk[r] = 1; S[ns++] = r;
    for (int i = 0; i < ns; i++) for (int j = eo[S[i]]; j < eo[S[i] + 1]; j++) if (!mk[ea[j]]) { mk[ea[j]] = 1; S[ns++] = ea[j]; }
    for (int v = 0; v < n; v++) vkeep[v] = vkeep[v] && mk[v];
    for (int e = 0; e < m; e++) ekeep[e] = ekeep[e] && mk[eu[e]];
    free(eo); free(ea);
    free(tl); free(hd); free(rc); free(terms); free(io); free(ia); free(oo); free(oa); free(mk); free(S); free(cut);
    free(dr); free(dt); free(H.h);
    return lb;
}

// ---- branch and bound on the dual ascent (with prizes; dapcstp's scheme, an import) ----
// A node: the vertices fixed in and out, the edges out. At a node, up to ST_BB_DA times: the node's graph (its
// vertices and edges) presolved as pcstp()'s (degree tests, a prized leaf joined, the long-edge test) with the
// nearest-vertex test, each fixed vertex given a prize above every tree's weight (so in every tree below it); the
// ascent on what is left rooted at a fixed vertex (StDaOpt: grown on within ST_BB_EAGER; the first plain, then
// guided by the best tree and the pool's trees in turn), its bound with what the presolve took aside the node's
// bound; its reduced-cost tests at best - 1 and the presolve's deletions taken out for the subtree (a reduced edge or
// vertex out takes out what it stands for); again until the best tree and every pool tree have each guided one with
// nothing taken out and the bound not risen. A node whose bound reaches the best is closed. Its primal: the vertices
// the root reaches over arcs of reduced cost 0 (with what each stands for), their tree under the true weights
// descended (as the fold, at most ST_BB_DESC work), kept when lower. Branching: of the reduced vertices not fixed,
// the one whose children were closed most often, then with the most arcs of reduced cost 0 into it, then one of the
// best tree's; in (fixed) or out, depth first, the child that agrees with the best tree first. With every reduced
// vertex fixed the node is a spanning tree: its value is its minimum spanning tree's. With no vertex fixed at the
// start, the roots in turn as pfa_steiner_da_roots (the prized vertices by falling prize, root k's trees without the
// ones before it), until the prizes so left out reach the best.
#define ST_BB_DA 10
#define ST_BB_EAGER 1.25
#define ST_BB_DESC 1000000
#define ST_PROBE_BB 64
typedef struct { int bv; uint8_t *fx, *ex, *eon; } StBN;   // bv: the vertex its parent branched on
static void st_bn_free(StBN *b) { free(b->fx); free(b->ex); free(b->eon); }
static StBN st_bn_copy(const StBN *b, int n, int m) {
    StBN c = {b->bv, malloc(n + 1), malloc(n + 1), malloc(m + 1)};
    if (!c.fx || !c.ex || !c.eon) abort();
    memcpy(c.fx, b->fx, n); memcpy(c.ex, b->ex, n); memcpy(c.eon, b->eon, m);
    return c;
}
typedef struct {   // the branch and bound's graph, best, primal handle and node scratch
    int n, m; const int *eu, *ev; const int64_t *w, *pz;
    StW *H; int64_t best; uint8_t *x, *gm; int *prio; int64_t spent; const uint8_t *pool; int np;
    int *cid, *cv, *ce, *cu, *cvv, *vmap, *ru, *rv, *coff, *cids, *aoff, *aids, *lids, *zdeg, *orig;
    int64_t *cpz, *cw, *rw, *rpz; uint8_t *tm, *tm2, *term, *fxr, *vk, *ek, *sat, *cg, *mark;
} StBB;
// the state of H if lower than the best: the best, its vertices x and its tree's edges gm
static void st_bb_take(StBB *B) {
    StW *H = B->H; double c = st_true_cost(H);
    if (c >= (double)B->best - 0.5) return;
    B->best = (int64_t)llround(c); memcpy(B->x, H->in, H->n);
    memset(B->gm, 0, H->m); for (int i = 0; i < H->nte; i++) B->gm[H->te[i]] = 1;
}
static void st_bb_primal(StBB *B, const uint8_t *set) {   // the tree of a vertex set, descended
    uint64_t w0 = B->H->work;
    pfa_steiner_fold(B->H, set, set, ST_BB_DESC);
    B->spent += (int64_t)(B->H->work - w0);
    st_bb_take(B);
}
// the original edges a reduced edge (k) or a reduced vertex's list (k, vertex) stands for, as the node's edge ids
#define ST_BB_LIST(off, ids, k, body) for (int q_ = (off)[k]; q_ < (off)[(k) + 1]; q_++) { int e = B->ce[(ids)[q_]]; body; }
// Node b: its bound loop (see above); returns 1 when closed, else the reduced vertex to branch on in *bv (-1: none
// free, the node then solved).
static int st_bb_node(StBB *B, StBN *b, int *bv) {
    int n = B->n, m = B->m, *cid = B->cid, lnn = 0, lmm = 0, quiet = 0; int64_t nlb = INT64_MIN, loff = 0;
    for (int it = 0; it < ST_BB_DA; it++) {
        int cn = 0, cm = 0; int64_t big = 1, tot = 0, pex = 0;
        for (int v = 0; v < n; v++) { cid[v] = b->ex[v] ? -1 : cn; if (b->ex[v]) pex += B->pz[v]; else B->cv[cn++] = v; }
        for (int e = 0; e < m; e++)
            if (b->eon[e] && cid[B->eu[e]] >= 0 && cid[B->ev[e]] >= 0) {
                B->ce[cm] = e; B->cu[cm] = cid[B->eu[e]]; B->cvv[cm] = cid[B->ev[e]]; B->cw[cm] = B->w[e]; big += B->w[e]; cm++;
            }
        for (int i = 0; i < cn; i++) { int v = B->cv[i]; B->cpz[i] = b->fx[v] ? big : B->pz[v]; tot += B->cpz[i]; B->tm[i] = B->cpz[i] > 0; B->tm2[i] = b->fx[v]; }
        int mm = 0; int64_t lost[3];
        int nn = st_reduce(cn, cm, B->cu, B->cvv, B->cw, B->tm, B->cpz, B->tm2, ST_PROBE_BB, 4, 0.0, B->vmap, B->ru, B->rv, B->rw,
                           B->coff, B->cids, &mm, B->rpz, B->aoff, B->aids, lost, B->lids);
        B->spent += cm;
        int64_t sr = 0; int root = -1;
        for (int j = 0; j < nn; j++) { sr += B->rpz[j]; B->fxr[j] = B->rpz[j] >= big; if (B->fxr[j] && (root < 0 || B->rpz[j] > B->rpz[root])) root = j; }
        for (int i = 0; i < cn; i++) if (B->vmap[i] >= 0) B->orig[B->vmap[i]] = B->cv[i];
        int64_t off = tot - sr + pex, alt = lost[0] >= 0 ? tot + pex - lost[0] : INT64_MAX;
        lnn = nn; lmm = mm; loff = off;
        if (alt < B->best) {   // the part the presolve took aside, alone
            memset(B->mark, 0, n);
            if (lost[2]) for (int q = 0; q < lost[2]; q++) { int e = B->ce[B->lids[q]]; B->mark[B->eu[e]] = B->mark[B->ev[e]] = 1; }
            else B->mark[B->cv[lost[1]]] = 1;
            st_bb_primal(B, B->mark);
        }
        if (root < 0) return 1;   // no fixed vertex left: nothing below the best here
        for (int k = 0; k < mm; k++) B->cg[k] = 0;
        const uint8_t *g = B->gm;
        if (it && (it - 1) % (B->np + 1)) g = B->pool + (size_t)((it - 1) % (B->np + 1) - 1) * m;
        if (it) for (int k = 0; k < mm; k++) ST_BB_LIST(B->coff, B->cids, k, if (g[e]) B->cg[k] = 1)
        StDaOpt o = {ST_BB_EAGER, it ? B->cg : NULL};
        int64_t used = 0;
        int64_t lb = st_da(nn, mm, B->ru, B->rv, B->rw, B->rpz, B->fxr, root, NULL, B->best - 1 - off, INT64_MAX / 4,
                           B->vk, B->ek, &used, B->sat, B->zdeg, &o);
        B->spent += used;
        lb = lb >= ST_DA_OUT ? INT64_MAX : lb + off;
        if (alt < lb) lb = alt;
        int rose = lb > nlb; if (rose) nlb = lb;
        if (nlb >= B->best) return 1;
        // the primal: the saturated vertices with what they stand for
        memset(B->mark, 0, n);
        for (int j = 0; j < nn; j++) if (B->sat[j]) {
            B->mark[B->orig[j]] = 1;
            ST_BB_LIST(B->aoff, B->aids, j, B->mark[B->eu[e]] = B->mark[B->ev[e]] = 1)
        }
        for (int k = 0; k < mm; k++) if (B->sat[B->ru[k]] && B->sat[B->rv[k]]) ST_BB_LIST(B->coff, B->cids, k, B->mark[B->eu[e]] = B->mark[B->ev[e]] = 1)
        st_bb_primal(B, B->mark);
        if (nlb >= B->best) return 1;
        // what is kept: the reduced vertices and edges the tests keep, with what they stand for
        uint8_t *keepv = B->mark; memset(keepv, 0, n);
        uint8_t *keepe = B->term; memset(keepe, 0, m);
        int lostfx = 0;
        for (int j = 0; j < nn; j++) {
            if (!B->vk[j]) { if (B->fxr[j]) lostfx = 1; continue; }
            keepv[B->orig[j]] = 1;
            ST_BB_LIST(B->aoff, B->aids, j, { keepe[e] = 1; keepv[B->eu[e]] = keepv[B->ev[e]] = 1; })
        }
        if (lostfx) return 1;
        for (int k = 0; k < mm; k++) if (B->ek[k]) ST_BB_LIST(B->coff, B->cids, k, { keepe[e] = 1; keepv[B->eu[e]] = keepv[B->ev[e]] = 1; })
        int ch = 0;
        for (int v = 0; v < n; v++) if (!b->ex[v] && !keepv[v]) { b->ex[v] = 1; ch++; }
        for (int e = 0; e < m; e++) if (b->eon[e] && !keepe[e]) { b->eon[e] = 0; ch++; }
        quiet = ch || rose ? 0 : quiet + 1;
        if (it && quiet > B->np) break;
    }
    // the branching vertex: of the reduced vertices kept and not fixed (the last loop's)
    int c = -1;
    for (int v = 0; v < n; v++) {
        if (b->ex[v] || b->fx[v] || cid[v] < 0) continue;
        int j = B->vmap[cid[v]]; if (j < 0 || B->fxr[j] || !B->vk[j]) continue;
        if (c < 0 || B->prio[v] > B->prio[c] || (B->prio[v] == B->prio[c] && (B->zdeg[j] > B->zdeg[B->vmap[cid[c]]] ||
            (B->zdeg[j] == B->zdeg[B->vmap[cid[c]]] && B->x[v] > B->x[c])))) c = v;
    }
    *bv = c;
    if (c >= 0) return 0;
    // every reduced vertex kept is fixed: the node's best is the minimum spanning tree of what it keeps (Kruskal by
    // weight over the kept edges); when lower than the best, the vertices it stands for become the best
    int *uf = B->zdeg, *ord = B->lids, k2 = 0, parts = 0;
    for (int j = 0; j < lnn; j++) { uf[j] = j; parts += B->vk[j]; }
    for (int k = 0; k < lmm; k++) if (B->ek[k]) ord[k2++] = k;
    for (int i = 1; i < k2; i++) { int k = ord[i], j = i - 1; while (j >= 0 && B->rw[ord[j]] > B->rw[k]) { ord[j + 1] = ord[j]; j--; } ord[j + 1] = k; }
    int64_t val = loff; memset(B->mark, 0, n);
    for (int j = 0; j < lnn; j++) if (!B->vk[j]) val += B->rpz[j];   // left out: its prize
    for (int j = 0; j < lnn; j++) if (B->vk[j]) {
        B->mark[B->orig[j]] = 1;
        ST_BB_LIST(B->aoff, B->aids, j, B->mark[B->eu[e]] = B->mark[B->ev[e]] = 1)
    }
    for (int i = 0; i < k2; i++) {
        int k = ord[i], a = B->ru[k], c2 = B->rv[k];
        while (uf[a] != a) a = uf[a] = uf[uf[a]];
        while (uf[c2] != c2) c2 = uf[c2] = uf[uf[c2]];
        if (a == c2) continue;
        uf[a] = c2; parts--; val += B->rw[k];
        ST_BB_LIST(B->coff, B->cids, k, B->mark[B->eu[e]] = B->mark[B->ev[e]] = 1)
    }
    if (parts == 1 && val < B->best) {
        B->best = val; memcpy(B->x, B->mark, n);
        int *te = malloc(sizeof(int) * (n + 1)), nt = pfa_steiner_tree(B->H, B->x, te);
        memset(B->gm, 0, m); for (int i = 0; i < nt; i++) B->gm[te[i]] = 1;
        free(te);
    }
    return 1;
}
// On the graph (n, m, eu, ev, w; prizes pz) from the best tree's vertex set x of cost ub (edges plus prizes left
// out; x all 0 when there is none), pool np trees' edge masks (m each) guiding the ascents: fixed0 the vertices in
// every optimal tree (none: the roots in turn); the weights
// and prizes summed times n below 2^62. Ends after `work` (arcs the ascents read, edges presolved and the primal's
// work) or at cpu_end (process CPU; 0: none), read between nodes. Returns the best cost, its vertex set in x; out[0]
// 1 when the tree closed (the best optimal), out[1] the nodes, out[2] the work spent.
int64_t pfa_steiner_bb_pc(int n, int m, const int *eu, const int *ev, const int64_t *w, const int64_t *pz,
                          const uint8_t *fixed0, int64_t ub, uint8_t *x, const uint8_t *pool, int np, int64_t work,
                          double cpu_end, uint64_t seed, int64_t *out) {
    double *wd = malloc(sizeof(double) * (m + 1)), *pd = malloc(sizeof(double) * (n + 1));
    for (int e = 0; e < m; e++) wd[e] = (double)w[e];
    int64_t all = 0; for (int v = 0; v < n; v++) { pd[v] = (double)pz[v]; all += pz[v]; }
    StBB B = {n, m, eu, ev, w, pz, pfa_steiner_new_pc(n, m, eu, ev, wd, pd, seed, 0.0), ub, x, calloc(m + 1, 1),
              calloc(n + 1, sizeof(int)), 0, pool, np};
    size_t N = (size_t)n + 1, M = (size_t)m + 1;
    int **ip[] = {&B.cid, &B.cv, &B.vmap, &B.aoff, &B.zdeg, &B.orig}, **ipm[] = {&B.ce, &B.cu, &B.cvv, &B.ru, &B.rv, &B.coff, &B.cids, &B.aids, &B.lids};
    for (size_t i = 0; i < sizeof ip / sizeof *ip; i++) *ip[i] = malloc(sizeof(int) * (N + 1));
    for (size_t i = 0; i < sizeof ipm / sizeof *ipm; i++) *ipm[i] = malloc(sizeof(int) * (M + 1));
    B.cpz = malloc(sizeof(int64_t) * N); B.rpz = malloc(sizeof(int64_t) * N); B.cw = malloc(sizeof(int64_t) * M); B.rw = malloc(sizeof(int64_t) * M);
    B.term = malloc(M + N); B.tm = malloc(N); B.tm2 = malloc(N); B.fxr = malloc(N); B.vk = malloc(N); B.ek = malloc(M); B.sat = malloc(N); B.cg = malloc(M); B.mark = malloc(N);
    int any = 0; for (int v = 0; v < n; v++) any |= x[v];
    if (any) {   // the best tree's edges
        int *te = malloc(sizeof(int) * N), k = pfa_steiner_tree(B.H, x, te);
        for (int i = 0; i < k; i++) B.gm[te[i]] = 1;
        free(te);
    }
    int *ord = malloc(sizeof(int) * N), no = 0, nr = 0, nf = 0, cap = 64, sp = 0;
    StBN *stk = malloc(sizeof(StBN) * cap);
    int64_t nodes = 0, paid = 0; int stopped = 0;
    for (int v = 0; v < n; v++) nf += fixed0[v] != 0;
    for (int v = 0; v < n; v++) if (pz[v] > 0) ord[no++] = v;
    for (int i = 1; i < no; i++) {   // by falling prize, then index
        int v = ord[i], j = i - 1;
        while (j >= 0 && pz[ord[j]] < pz[v]) { ord[j + 1] = ord[j]; j--; }
        ord[j + 1] = v;
    }
    StBN base = {-1, calloc(N, 1), calloc(N, 1), malloc(M)};
    memset(base.eon, 1, m);
    if (nf) {
        memcpy(base.fx, fixed0, n);
        stk[sp++] = st_bn_copy(&base, n, m);
        nr = no;   // no roots to enumerate
    }
    while (1) {
        if (!sp) {   // the next root
            if (nr >= no || paid >= B.best) break;
            int k = ord[nr++];
            StBN b = st_bn_copy(&base, n, m); b.fx[k] = 1;
            stk[sp++] = b;
            base.ex[k] = 1; paid += pz[k];
            continue;
        }
        if (B.spent >= work || (cpu_end > 0 && cpu_now() >= cpu_end)) { stopped = 1; break; }
        StBN b = stk[--sp]; nodes++;
        int v = -1;
        if (st_bb_node(&B, &b, &v)) { if (b.bv >= 0) B.prio[b.bv]++; st_bn_free(&b); continue; }
        if (v < 0) {   // every reduced vertex fixed: the node's best is a spanning tree of what it keeps
            memset(B.mark, 0, n); for (int u = 0; u < n; u++) B.mark[u] = !b.ex[u];
            st_bb_primal(&B, B.mark);
            st_bn_free(&b); continue;
        }
        if (sp + 2 > cap) { cap *= 2; stk = realloc(stk, sizeof(StBN) * cap); if (!stk) abort(); }
        StBN c = st_bn_copy(&b, n, m);   // b: v in; c: v out
        b.fx[v] = 1; c.ex[v] = 1; b.bv = c.bv = v;
        if (B.x[v]) { stk[sp++] = c; stk[sp++] = b; } else { stk[sp++] = b; stk[sp++] = c; }
    }
    int proved = !stopped && !sp && B.best <= all;
    while (sp) st_bn_free(&stk[--sp]);
    st_bn_free(&base);
    out[0] = proved; out[1] = nodes; out[2] = B.spent;
    for (size_t i = 0; i < sizeof ip / sizeof *ip; i++) free(*ip[i]);
    for (size_t i = 0; i < sizeof ipm / sizeof *ipm; i++) free(*ipm[i]);
    void *f[] = {B.cpz, B.rpz, B.cw, B.rw, B.term, B.tm, B.tm2, B.fxr, B.vk, B.ek, B.sat, B.cg, B.mark, B.gm, B.prio, ord, stk, wd, pd};
    for (size_t i = 0; i < sizeof f / sizeof *f; i++) free(f[i]);
    pfa_steiner_free(B.H);
    return B.best;
}
