// Graph bandwidth as a sequence of decision versions: at k (the best layout's bandwidth less one) the edges longer than
// k are violated and their weights are minimised by swaps of two vertices' positions. A step takes a random violated
// edge; each end is tried at BW_CANDS positions drawn from the window its neighbours allow (from the last neighbour's
// position less k to the first's plus k; their span when that is empty), swapped with the vertex there, each priced in
// O(degree) by the change of the violated weight (then of the excess length); a vertex displaced within the tenure is
// not taken unless the step falls while the violated count is at its least at k. The best is taken; at a
// step that does not lower the weight the violated edges' weights rise by one (cover()'s failure weights). At no edge
// violated the layout is the new best and k falls by one, the weights kept. pfa_bw_*().
#include <stdlib.h>
#include <string.h>

#define BW_CANDS 8      // positions tried per end of the chosen edge
#define BW_TENURE 10    // a displaced vertex stays put for BW_TENURE + a draw below BW_TENURE steps
#define BW_WMAX (1L << 40)

typedef struct {
    int n, m, k, best_k, nv, least;
    const int *st, *adj, *eid, *eu, *ev;
    int *pos, *at, *best, *vl, *vi;   // vl: the violated edges; vi[e] its index there or -1
    long *w, *last, work, steps, rises;
    uint64_t rng;
} Bw;

static inline int bw_len(Bw *B, int e) { int d = B->pos[B->eu[e]] - B->pos[B->ev[e]]; return d < 0 ? -d : d; }

static void bw_set(Bw *B, int e) {   // e's place in the violated list follows its length
    int v = bw_len(B, e) > B->k;
    if (v && B->vi[e] < 0) { B->vi[e] = B->nv; B->vl[B->nv++] = e; }
    else if (!v && B->vi[e] >= 0) { int i = B->vi[e], f = B->vl[--B->nv]; B->vl[i] = f; B->vi[f] = i; B->vi[e] = -1; }
}

static void bw_level(Bw *B, int k) {   // the decision version at k: the violated list rebuilt
    B->k = k; B->nv = 0;
    for (int e = 0; e < B->m; e++) { B->vi[e] = -1; bw_set(B, e); }
    B->least = B->nv;
    B->work += B->m;
}

static int bw_max(Bw *B) {
    int b = 0;
    for (int e = 0; e < B->m; e++) { int l = bw_len(B, e); if (l > b) b = l; }
    B->work += B->m;
    return b;
}

// the change of (violated weight, excess length) when u goes to position q and the vertex z there to u's position
static void bw_price(Bw *B, int u, int q, long *dw, long *dx) {
    int z = B->at[q], pu = B->pos[u], k = B->k;
    long w = 0, x = 0;
    for (int s = 0; s < 2; s++) {
        int a = s ? z : u, to = s ? pu : q, from = B->pos[a];
        for (int i = B->st[a]; i < B->st[a + 1]; i++) {
            int b = B->adj[i];
            if (b == u || b == z) continue;   // the edge between the two keeps its length
            int o = B->pos[b], l0 = from > o ? from - o : o - from, l1 = to > o ? to - o : o - to;
            if (l0 > k) { w -= B->w[B->eid[i]]; x -= l0 - k; }
            if (l1 > k) { w += B->w[B->eid[i]]; x += l1 - k; }
        }
        B->work += B->st[a + 1] - B->st[a];
    }
    *dw = w; *dx = x;
}

static void bw_swap(Bw *B, int u, int q) {
    int z = B->at[q], pu = B->pos[u];
    B->pos[u] = q; B->at[q] = u; B->pos[z] = pu; B->at[pu] = z;
    for (int s = 0; s < 2; s++) {
        int a = s ? z : u;
        for (int i = B->st[a]; i < B->st[a + 1]; i++) bw_set(B, B->eid[i]);
    }
}

void *pfa_bw_new(int n, int m, const int *st, const int *adj, const int *eid, const int *eu, const int *ev,
                 const int *order, uint64_t seed) {
    Bw *B = calloc(1, sizeof(Bw));
    B->n = n; B->m = m; B->st = st; B->adj = adj; B->eid = eid; B->eu = eu; B->ev = ev;
    B->pos = malloc(sizeof(int) * n); B->at = malloc(sizeof(int) * n); B->best = malloc(sizeof(int) * n);
    B->vl = malloc(sizeof(int) * (m + 1)); B->vi = malloc(sizeof(int) * (m + 1));
    B->w = malloc(sizeof(long) * (m + 1)); B->last = malloc(sizeof(long) * n);
    for (int e = 0; e < m; e++) B->w[e] = 1;
    for (int i = 0; i < n; i++) { B->at[i] = order[i]; B->pos[order[i]] = i; B->last[i] = -(1L << 40); }
    B->rng = seed * 0x9E3779B97F4A7C15ULL + 1;
    B->best_k = bw_max(B);
    memcpy(B->best, B->pos, sizeof(int) * n);
    bw_level(B, B->best_k - 1);
    return B;
}

void pfa_bw_free(void *h) {
    Bw *B = h;
    free(B->pos); free(B->at); free(B->best); free(B->vl); free(B->vi); free(B->w); free(B->last); free(B);
}

long pfa_bw_work(void *h) { return ((Bw *)h)->work; }

// books: steps, weight rises, work
void pfa_bw_books(void *h, int64_t *out) { Bw *B = h; out[0] = B->steps; out[1] = B->rises; out[2] = B->work; }

long pfa_bw_best(void *h, int *out) {   // the best layout's position of each vertex; its bandwidth
    Bw *B = h;
    memcpy(out, B->best, sizeof(int) * B->n);
    return B->best_k;
}

// steps until `left` more counted work or a layout at bandwidth lb; returns the best bandwidth
long pfa_bw_slice(void *h, long left, int lb) {
    Bw *B = h;
    long end = B->work + left;
    while (B->work < end && B->best_k > lb) {
        if (B->nv == 0) {   // a layout within k: the new best, the next decision version
            B->best_k = bw_max(B);
            memcpy(B->best, B->pos, sizeof(int) * B->n);
            if (B->best_k <= lb) break;
            bw_level(B, B->best_k - 1);
            continue;
        }
        int e = B->vl[rng_below(&B->rng, B->nv)], k = B->k, bu = -1, bq = -1;
        long bw = 0, bx = 0;
        for (int s = 0; s < 2; s++) {
            int u = s ? B->ev[e] : B->eu[e], lo = B->n, hi = -1;
            for (int i = B->st[u]; i < B->st[u + 1]; i++) { int o = B->pos[B->adj[i]]; if (o < lo) lo = o; if (o > hi) hi = o; }
            B->work += B->st[u + 1] - B->st[u];
            int a = hi - k, b = lo + k;   // the window where every edge of u is within k
            if (a > b) { a = lo; b = hi; }
            if (a < 0) a = 0;
            if (b > B->n - 1) b = B->n - 1;
            for (int c = 0; c < BW_CANDS; c++) {
                int q = a + rng_below(&B->rng, b - a + 1), z = B->at[q];
                if (z == u) continue;
                long dw, dx;
                bw_price(B, u, q, &dw, &dx);
                int tabu = B->steps - B->last[z] < 0;
                if (tabu && !(dw < 0 && B->nv <= B->least)) continue;   // aspiration: a fall at the record
                if (bu < 0 || dw < bw || (dw == bw && dx < bx)) { bu = u; bq = q; bw = dw; bx = dx; }
            }
        }
        B->steps++;
        if (bu < 0) continue;
        int z = B->at[bq];
        bw_swap(B, bu, bq);
        B->last[z] = B->steps + BW_TENURE + rng_below(&B->rng, BW_TENURE);
        if (B->nv < B->least) B->least = B->nv;
        if (bw >= 0) {   // no fall: the violated edges weigh more
            for (int i = 0; i < B->nv; i++) if (B->w[B->vl[i]] < BW_WMAX) B->w[B->vl[i]]++;
            B->work += B->nv; B->rises++;
        }
    }
    return B->best_k;
}
