// Graph bandwidth as a sequence of decision versions: at k (the best layout's bandwidth less one) the edges longer than
// k are violated and their weights are minimised by swaps of two vertices' positions. A step takes a random violated
// edge. Each end is tried at positions drawn from the window its neighbours allow (from the last neighbour's
// position less k to the first's plus k) and, for wide bands, at short steps toward the other end.
// For an empty window use the neighbours' span until the walk stalls, then
// the interval minimising total excess on the two extreme edges. Each swap with the vertex there is priced in
// O(degree) by the change of the violated weight (then of the excess length); a vertex displaced within the tenure is
// not taken unless the step falls while the violated count is at its least at k. Each end outside its window is also
// tried as a rotation (of any length): the end moved to
// a position from its side of the window up to BW_ROT_IN inside it, the vertices between shifted one toward its
// place, every such target priced in one sweep over the shifted vertices; rotations are tried only once the walk has
// gone BW_ROT_STALL steps a vertex without a fall of k (while k falls, the swaps alone). The best is taken; at a
// step that does not lower the weight the violated edges' weights rise by one (cover()'s failure weights). At no edge
// violated the layout is the new best and k falls by one, the weights kept. uhps_bw_*().
#include <stdlib.h>
#include <string.h>

#define BW_CANDS 8      // positions tried per end of the chosen edge
#define BW_TENURE 10    // a displaced vertex stays put for BW_TENURE + a draw below BW_TENURE steps
#define BW_ROT_IN 4     // a rotation's target reaches this many positions inside the end's window
#define BW_ROT_STALL 100   // rotations are tried once the walk has made this many steps a vertex without a fall of k

// Cuthill-McKee from root, each further component from its first vertex in roots: breadth first, each vertex's
// unseen neighbours in adj's order. The adjacency rows and roots are in degree order (stable). order: the vertices
// in sequence; pos: each vertex's position
static void bw_cm(int n, const int *st, const int *adj, const int *roots, int root, int *order, int *pos) {
    memset(pos, -1, n * sizeof(int));
    int count = 0;
    for (int j = -1; j < n && count < n; j++) {
        int v = j < 0 ? root : roots[j];
        if (pos[v] >= 0) continue;
        int p = count;
        order[pos[v] = count++] = v;
        for (; p < count; p++) {
            int u = order[p];
            for (int i = st[u]; i < st[u + 1]; i++) { int z = adj[i]; if (pos[z] < 0) order[pos[z] = count++] = z; }
        }
    }
}

void uhps_bw_cm(int n, const int *st, const int *adj, const int *roots, int root, int *order) {
    int *pos = malloc(n * sizeof(int));
    bw_cm(n, st, adj, roots, root, order, pos);
    free(pos);
}

// Score the Cuthill-McKee sweep from every root by width, breaking ties by the fourth moment of edge lengths.
void uhps_bw_roots(int n, const int *st, const int *adj, const int *roots, double *score) {
    int *pos = malloc(n * sizeof(int)), *order = malloc(n * sizeof(int));
    for (int r = 0; r < n; r++) {
        bw_cm(n, st, adj, roots, r, order, pos);
        int b = 0;
        double sum = 0;
        for (int p = 0; p < n; p++) {
            int u = order[p];
            for (int i = st[u]; i < st[u + 1]; i++) {
                int d = pos[adj[i]] - p;
                if (d > b) b = d;
                double q = (double)d * d;
                sum += q * q;
            }
        }
        score[r] = b + sum / (st[n] * (double)b * b * b * b);
    }
    free(pos); free(order);
}

typedef struct {
    Decision goal;
    int n, m, k, nv, least;
    const int *st, *adj, *eid, *eu, *ev;
    int *pos, *at, *vl, *vi;   // vl: the violated edges; vi[e] its index there or -1
    int *left, *right;   // first and last positions of each component
    long *w, *last, work, steps, rises, fell;   // fell: the step of the last fall of k
    long anneal;   // step to switch from repair to total excess, zero to keep repairing
    int hot;       // the anneal's hotter, longer mixing schedule (for short repair phases)
    int slope, hub;
    long wmax, excess;
    WorkLimit limit;
    uint64_t rng;
} Bw;

static inline int bw_len(Bw *B, int e) { int d = B->pos[B->eu[e]] - B->pos[B->ev[e]]; return d < 0 ? -d : d; }

static void bw_set(Bw *B, int e) {   // e's place in the violated list follows its length
    int v = bw_len(B, e) > B->k;
    if (v && B->vi[e] < 0) { B->vi[e] = B->nv; B->vl[B->nv++] = e; }
    else if (!v && B->vi[e] >= 0) { int i = B->vi[e], f = B->vl[--B->nv]; B->vl[i] = f; B->vi[f] = i; B->vi[e] = -1; }
}

static void bw_level(Bw *B, int k) {   // the decision version at k: the violated list rebuilt
    WORK_ADD(B, B->m);
    B->k = k; B->nv = 0;
    for (int e = 0; e < B->m; e++) { B->vi[e] = -1; bw_set(B, e); }
    // Each level starts from a feasible layout at k+1. Each violation costs one.
    B->excess = B->least = B->nv;
}

static int bw_max(Bw *B, int opening) {
    WORK_ADD(B, B->m);
    int b = 0;
    for (int e = 0; e < B->m; e++) {
        int p = B->pos[B->eu[e]], q = B->pos[B->ev[e]];
        if (p > q) { int t = p; p = q; q = t; }
        if (q - p > b) b = q - p;
        if (opening && q > B->right[p]) B->right[p] = q;
    }
    // Cuthill-McKee packs components. A cut with no edge across it can stay closed:
    // deleting other components from an order can only shorten the remaining edges.
    if (opening) for (int l = 0, r = 0; l < B->n; l = r + 1) {
        for (int i = r = l; i <= r; i++) if (B->right[i] > r) r = B->right[i];
        for (int i = l; i <= r; i++) { B->left[i] = l; B->right[i] = r; }
    }
    return b;
}

// Wide windows let a cheap broken edge grow arbitrarily long. Give a
// repeatedly broken edge a slope as well as a fixed cost at the threshold.
static inline void bw_acc(Bw *B, int l0, int l1, long wt, long *w, long *x) {
    long a = l0 - B->k, b = l1 - B->k;
    if (a > 0) { *w -= wt * (B->slope ? 32 + a : 1); *x -= a; }
    if (b > 0) { *w += wt * (B->slope ? 32 + b : 1); *x += b; }
}

// the change of (violated weight, excess length) when u goes to position q and the vertex z there to u's position
static inline void bw_price(Bw *B, int u, int q, long *dw, long *dx) {
    int z = B->at[q], pu = B->pos[u];
    long w = 0, x = 0;
    for (int s = 0; s < 2; s++) {
        int a = s ? z : u, to = s ? pu : q, from = B->pos[a];
        WORK_ADD(B, B->st[a + 1] - B->st[a]);
        for (int i = B->st[a]; i < B->st[a + 1]; i++) {
            int b = B->adj[i];
            if (b == u || b == z) continue;   // the edge between the two keeps its length
            int o = B->pos[b], l0 = from > o ? from - o : o - from, l1 = to > o ? to - o : o - to;
            if (dw) bw_acc(B, l0, l1, B->w[B->eid[i]], &w, &x);
            else x += (l1 > B->k ? l1 - B->k : 0) - (l0 > B->k ? l0 - B->k : 0);
        }
    }
    if (dw) *dw = w;
    *dx = x;
}

// the best rotation of u, outside its window [a, b], to a position from the window's near edge up to BW_ROT_IN inside:
// the range between u's position and the target grows one vertex at a time, that vertex's edges to the rest priced
// for its shift and an edge to a vertex already in the range undone (both shift: its length kept), u's own edges
// priced at each target; returns the target (-1 when u is inside the window) with its (weight, excess) change
static int bw_rot_best(Bw *B, int u, int a, int b, long *bw, long *bx) {
    int p = B->pos[u], sh, end;
    if (p < a) { sh = -1; end = a + BW_ROT_IN < b ? a + BW_ROT_IN : b; }
    else if (p > b) { sh = 1; end = b - BW_ROT_IN > a ? b - BW_ROT_IN : a; }
    else return -1;
    long W = 0, X = 0;
    int best = -1;
    for (int q = p - sh; ; q -= sh) {   // the shifted range: from p - sh to q
        int x = B->at[q];
        WORK_ADD(B, B->st[x + 1] - B->st[x]);
        for (int i = B->st[x]; i < B->st[x + 1]; i++) {
            int y = B->adj[i];
            if (y == u) continue;
            int o = B->pos[y], in = sh < 0 ? o > p && o < q : o < p && o > q, l0 = q > o ? q - o : o - q;
            if (in) bw_acc(B, q > o + sh ? q - o - sh : o + sh - q, l0, B->w[B->eid[i]], &W, &X);
            else bw_acc(B, l0, q + sh > o ? q + sh - o : o - q - sh, B->w[B->eid[i]], &W, &X);
        }
        if (sh < 0 ? q >= a : q <= b) {
            WORK_ADD(B, B->st[u + 1] - B->st[u]);
            long w = W, xx = X;
            for (int i = B->st[u]; i < B->st[u + 1]; i++) {
                int o = B->pos[B->adj[i]], o1 = (sh < 0 ? o > p && o <= q : o < p && o >= q) ? o + sh : o;
                bw_acc(B, p > o ? p - o : o - p, q > o1 ? q - o1 : o1 - q, B->w[B->eid[i]], &w, &xx);
            }
            if (best < 0 || w < *bw || (w == *bw && xx < *bx)) { best = q; *bw = w; *bx = xx; }
        }
        if (q == end) return best;
    }
}

static void bw_rot(Bw *B, int u, int q) {   // u to position q, the vertices between shifted one toward u's position
    int p = B->pos[u], lo = q > p ? p : q, hi = q > p ? q : p;
    if (q > p) for (int c = p; c < q; c++) { B->at[c] = B->at[c + 1]; B->pos[B->at[c]] = c; }
    else for (int c = p; c > q; c--) { B->at[c] = B->at[c - 1]; B->pos[B->at[c]] = c; }
    B->at[q] = u; B->pos[u] = q;
    for (int c = lo; c <= hi; c++) {
        int v = B->at[c];
        WORK_ADD(B, B->st[v + 1] - B->st[v]);
        for (int i = B->st[v]; i < B->st[v + 1]; i++) bw_set(B, B->eid[i]);
    }
}

static void bw_swap(Bw *B, int u, int q) {
    int z = B->at[q], pu = B->pos[u];
    B->pos[u] = q; B->at[q] = u; B->pos[z] = pu; B->at[pu] = z;
    for (int s = 0; s < 2; s++) {
        int a = s ? z : u;
        for (int i = B->st[a]; i < B->st[a + 1]; i++) bw_set(B, B->eid[i]);
    }
}

// An endpoint can be pinned by a tight edge on its other side. Move slack elsewhere
// in the order without introducing a violation. Charge 1 at length k, halving for
// each unit of slack, so that tight edges can form but are less likely to accumulate.
static void bw_mix(Bw *B) {
    int p = rng_below(&B->rng, B->n);
    int d = 1 + rng_below(&B->rng, rng_below(&B->rng, 2) ? 4 : B->k + 1);
    int q = p + (rng_below(&B->rng, 2) ? d : -d);
    if (q < B->left[p] || q > B->right[p]) return;
    int u = B->at[p], z = B->at[q];
    long delta = 0;
    for (int s = 0; s < 2; s++) {
        int x = s ? z : u, from = s ? q : p, to = s ? p : q;
        WORK_ADD(B, B->st[x + 1] - B->st[x]);
        for (int j = B->st[x]; j < B->st[x + 1]; j++) {
            int y = B->adj[j];
            if (y == z || y == u) continue;
            int h = B->pos[y], a = B->k - abs(h - from), b = B->k - abs(h - to);
            if (b < 0) return;
            if (b <= 10) delta += 1024 >> b;
            if (a >= 0 && a <= 10) delta -= 1024 >> a;
        }
    }
    if (delta <= 0 || rng_unit(&B->rng) < exp(-delta / (B->hub == 2 ? 512.0 : 1024.0))) bw_swap(B, u, q);
}

void *uhps_bw_new(int n, int m, const int *st, const int *adj, const int *eid, const int *eu, const int *ev,
                 const int *order, uint64_t seed, long anneal, int hot, int slope, int hub) {
    Bw *B = calloc(1, sizeof(Bw));
    B->anneal = anneal; B->hot = hot;
    B->slope = slope; B->hub = hub;
    B->wmax = LONG_MAX / m / (slope ? 32L + n : 1);
    B->n = n; B->m = m; B->st = st; B->adj = adj; B->eid = eid; B->eu = eu; B->ev = ev;
    B->pos = malloc(sizeof(int) * n); B->at = malloc(sizeof(int) * n);
    B->goal = (Decision){n, -1, 1, malloc(sizeof(int) * n), B->pos, n};
    B->vl = malloc(sizeof(int) * (m + 1)); B->vi = malloc(sizeof(int) * (m + 1));
    B->w = malloc(sizeof(long) * (m + 1)); B->last = malloc(sizeof(long) * n);
    B->left = malloc(sizeof(int) * n); B->right = calloc(n, sizeof(int));
    decision_reset(B->w, m);
    for (int i = 0; i < n; i++) { B->at[i] = order[i]; B->pos[order[i]] = i; B->last[i] = -(1L << 40); }
    B->rng = seed * 0x9E3779B97F4A7C15ULL + 1;
    decision_record(&B->goal, bw_max(B, 1), B->pos);
    bw_level(B, decision_target(&B->goal));
    return B;
}

void uhps_bw_free(void *h) {
    Bw *B = h;
    free(B->left); free(B->right);
    free(B->pos); free(B->at); free(B->goal.saved); free(B->vl); free(B->vi); free(B->w); free(B->last); free(B);
}

long uhps_bw_work(void *h) { return ((Bw *)h)->work; }

// books: steps, weight rises, work
void uhps_bw_books(void *h, int64_t *out) { Bw *B = h; out[0] = B->steps; out[1] = B->rises; out[2] = B->work; }

long uhps_bw_best(void *h, int *out) { return decision_best(&((Bw *)h)->goal, out); }

// Several tight edges can pin both ends of a violation. Let small violations
// migrate through the layout, cooling repeatedly to drive their total excess to zero.
static void bw_anneal(Bw *B) {
    if (B->steps == B->anneal) {   // resume at the last feasible layout
        for (int i = 0; i < B->n; i++) B->at[B->pos[i] = B->goal.saved[i]] = i;
        bw_level(B, B->k);
    }
    B->steps++;
    int p = rng_below(&B->rng, B->n), c = rng_below(&B->rng, 4);
    int d = 1 + rng_below(&B->rng, c == 0 ? B->k + 1 : c == 1 ? 10 : c == 2 ? 3 : 1);
    int q = p + (rng_below(&B->rng, 2) ? d : -d);
    if (q < B->left[p] || q > B->right[p]) return;
    long x, period = 5000L * B->n;
    double t = ((B->steps - B->fell) % period) / (double)period;
    // Give short repair phases a hotter and longer mixing window.
    double beta = B->hot ? 0.1 + 4.9 * t * t * t * t : 1 + 5 * t * t;
    int u = B->at[p], z = B->at[q];
    bw_price(B, u, q, NULL, &x);
    if (x <= 0 || rng_unit(&B->rng) < exp(-beta * x)) {
        // No more weighted repairs. Only the zero of the excess matters.
        B->pos[u] = q; B->at[q] = u; B->pos[z] = p; B->at[p] = z;
        B->excess += x;
        B->nv = B->excess > 0;
    }
}

static int bw_attempt(void *h, double target, long end, double *value) {
    Bw *B = h;
    while (B->work < end) {
        if (!B->nv) { *value = bw_max(B, 0); return 1; }
        if (B->anneal && B->steps >= B->anneal) { bw_anneal(B); continue; }
        int stalled = B->steps - B->fell > 8L * B->n, samples = B->hub ? 5 : BW_CANDS;
        if (stalled) {
            for (int i = 0; i < samples; i++) bw_mix(B);
            if (!B->nv) continue;
        }
        int e = B->vl[rng_below(&B->rng, B->nv)], k = target, bu = -1, bq = -1, rot = 0;
        long bw = 0, bx = 0;
        for (int s = 0; s < 2; s++) {
            int u = s ? B->ev[e] : B->eu[e], lo = B->n, hi = -1;
            // A hub can be nearly pinned. Usually spend the scans on the cheaper end.
            if (B->hub && B->st[u + 1] - B->st[u] > B->n / 8 && B->steps > B->n && rng_below(&B->rng, 8)) continue;
            WORK_ADD(B, B->st[u + 1] - B->st[u]);
            for (int i = B->st[u]; i < B->st[u + 1]; i++) { int o = B->pos[B->adj[i]]; if (o < lo) lo = o; if (o > hi) hi = o; }
            int a = hi - k, b = lo + k;   // the window where every edge of u is within k
            if (a > b) {
                // Between lo+k and hi-k each step trades one unit of excess on one extreme for one on the other.
                if (B->steps - B->fell >= BW_ROT_STALL * (long)B->n) { a = lo + k; b = hi - k; }
                else { a = lo; b = hi; }
            }
            int p = B->pos[u];
            if (a < B->left[p]) a = B->left[p];
            if (b > B->right[p]) b = B->right[p];
            // Uniform draws in a wide window rarely make small corrections. Include
            // the adjacent swap and three short jumps even if they only shorten e.
            int nearby = k > B->n / (B->hub ? 12 : 6) || (stalled && b - a > 2 * samples);
            for (int c = 0; c < samples; c++) {
                int q;
                if (nearby && c < samples / 2) {
                    int d = 1 + rng_below(&B->rng, c ? 3 * c : 1);
                    q = p + (p < B->pos[s ? B->eu[e] : B->ev[e]] ? d : -d);
                    if (q < B->left[p] || q > B->right[p]) continue;
                } else q = a + rng_below(&B->rng, b - a + 1);
                int z = B->at[q];
                if (z == u) continue;
                long dw, dx;
                bw_price(B, u, q, &dw, &dx);
                int tabu = B->steps - B->last[z] < 0;
                if (tabu && !(dw < 0 && B->nv <= B->least)) continue;   // aspiration: a fall at the record
                if (bu < 0 || dw < bw || (dw == bw && dx < bx)) { bu = u; bq = q; bw = dw; bx = dx; rot = 0; }
            }
            if (B->steps - B->fell < BW_ROT_STALL * (long)B->n) continue;   // no rotation before the walk stalls
            long dw, dx;
            int q = bw_rot_best(B, u, a, b, &dw, &dx);
            if (q >= 0 && (bu < 0 || dw < bw || (dw == bw && dx < bx))) { bu = u; bq = q; bw = dw; bx = dx; rot = 1; }
        }
        B->steps++;
        if (bu < 0) continue;
        if (rot) bw_rot(B, bu, bq);
        else {
            int z = B->at[bq];
            bw_swap(B, bu, bq);
            B->last[z] = B->steps + BW_TENURE + rng_below(&B->rng, BW_TENURE);
        }
        if (B->nv < B->least) B->least = B->nv;
        if (bw >= 0) {   // no fall: the violated edges weigh more
            WORK_ADD(B, B->nv);
            for (int i = 0; i < B->nv; i++) if (B->w[B->vl[i]] < B->wmax) B->w[B->vl[i]]++;
            B->rises++;
        }
    }
    return 0;
}

static void bw_rebuild(void *h, double target) {
    Bw *B = h;
    if (B->goal.best > B->goal.bound) { bw_level(B, target); B->fell = B->steps; }
}

long uhps_bw_slice(void *h, long left, int lb) {
    Bw *B = h;
    B->goal.bound = lb;
    WORK_SLICE(B, decision_search(&B->goal, B, B->work + left, bw_attempt, bw_rebuild, NULL));
    return B->goal.best;
}
