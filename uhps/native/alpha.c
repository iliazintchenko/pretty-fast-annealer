// Candidate edges of a tour problem by alpha-nearness (included by uhps.c). The candidate list is the move set: an
// edge on no city's list never enters the tour, so the list is the problem's coupling graph as the kernel sees it.
// The K nearest cities miss the long edges an optimal tour has to use; the K alpha-nearest nearly never do.
//
// The 1-tree relaxation: a 1-tree is a spanning tree over all cities but one plus that city's two cheapest
// edges; every tour is a 1-tree, so the minimum 1-tree is a lower bound on the tour, and the bound stays valid under
// a penalty pi_i added to every edge at city i (all tours change by the same 2 sum pi). Subgradient ascent on pi
// pushes every city's degree in the tree towards 2, where the tree is nearly a tour. The alpha of an edge is the
// increase of the minimum 1-tree's length when the edge is forced in: 0 for its edges, and otherwise the edge's
// penalised length minus the longest edge on the tree path between its ends. The K edges of
// smallest alpha at each city are its candidates.
//
// Costs O(n^2) per ascent iteration. The tree path maxima are walked from one city at a time and the distance
// cache is bounded independently of n. nn_out: n x K candidate cities; pi_out: the penalties;
// the bound reached is returned.
// When no step after the first raises the bound (the first step can overshoot past recovery), the ascent is run again
// from pi = 0 with the penalties returned to the best whenever lambda halves. schedule > 0: steps by a schedule
// instead (below), about 5n trees; schedule 2: on the asymmetric transform's graph, its trees by alpha_tree_pairs.
// end > 0: the ascent (either kind) stops once the process CPU passes end (seconds). An ascent stops at a tree cut
// short by the tour clock (tour_late).
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define ALPHA_D(i, j) ((float)tour_dist(x, y, round_mode, i, j))   // a distance, as a float
#define ALPHA_STEPS 100   // the ascent's iterations at most

typedef struct { float k; int v; } AlphaHeap;
typedef struct {
    int n, round_mode;
    const double *x, *y;
    int *parent, *deg;
    double *key, *pi, *prev;
    unsigned char *in;
    // Dense Prim keeps the remaining cities in index order, with keys, parents and penalties for branch-free scans.
    int *order, *rc, *rp;
    double *rk, *rq;
    const int *bs, *aj;   // sparse Prim uses a heap over graph edges
    const float *aw;
    AlphaHeap *heap;
} Alpha;

static Alpha alpha_new(int n, const double *x, const double *y, int round_mode, const int *bs, const int *aj, const float *aw) {
    const size_t b = sizeof(int) * n, d = sizeof(double) * n;
    Alpha T = {n, round_mode, x, y, .bs = bs, .aj = aj, .aw = aw};
    T.parent = malloc(b); T.deg = malloc(b); T.key = malloc(d); T.in = malloc(n);
    T.pi = calloc(n, sizeof(double)); T.prev = calloc(n, sizeof(double));
    if (bs) T.heap = malloc(sizeof(AlphaHeap) * (bs[n] + n + 1));
    else { T.order = malloc(b); T.rc = malloc(b); T.rp = malloc(b); T.rk = malloc(d); T.rq = malloc(d); }
    return T;
}

static void alpha_free(Alpha *T) {
    free(T->parent); free(T->deg); free(T->key); free(T->pi); free(T->prev); free(T->in);
    free(T->order); free(T->rc); free(T->rp); free(T->rk); free(T->rq); free(T->heap);
}

static double alpha_tree_sparse(Alpha *T, const double *pi);

// The two least weights offered and their cities (j1 the least, -1 before the first offer), ties to the first offered.
typedef struct { int j1, j2; double w1, w2; } AlphaTwo;
#define ALPHA_TWO_EMPTY ((AlphaTwo){-1, -1, INFINITY, INFINITY})
static inline void alpha_two(AlphaTwo *t, int j, double w) {
    if (t->j1 < 0 || w < t->w1) { t->j2 = t->j1; t->w2 = t->w1; t->j1 = j; t->w1 = w; }
    else if (t->j2 < 0 || w < t->w2) { t->j2 = j; t->w2 = w; }
}

// The bound of a 1-tree of penalised length L under penalties pi, L - 2 sum pi; *norm gets sum (deg - 2)^2.
static double alpha_bound(int n, const int *deg, const double *pi, double L, double *norm) {
    double sum = 0.0, q = 0.0;
    for (int i = 0; i < n; i++) { sum += pi[i]; q += (double)(deg[i] - 2) * (deg[i] - 2); }
    *norm = q;
    return L - 2.0 * sum;
}

// The penalties moved by t along each degree's excess over 2, with momentum: 0.7 of this direction, 0.3 of the last
// (prev, which gets this one).
static void alpha_step(int n, const int *deg, double *pi, double *prev, double t) {
    for (int i = 0; i < n; i++) { double v = deg[i] - 2; pi[i] += t * (0.7 * v + 0.3 * prev[i]); prev[i] = v; }
}

// The children of each city in a tree of parents (-1: a root): ct[cs[u] .. cs[u + 1]], in index order. cs: n + 1
// zeros; fill: scratch of n.
static void alpha_children(int n, const int *parent, int *cs, int *ct, int *fill) {
    for (int u = 0; u < n; u++) if (parent[u] >= 0) cs[parent[u] + 1]++;
    for (int u = 0; u < n; u++) { cs[u + 1] += cs[u]; fill[u] = cs[u]; }
    for (int u = 0; u < n; u++) if (parent[u] >= 0) ct[fill[parent[u]]++] = u;
}

// City j of alpha a and length d into a row of at most cap kept sorted by alpha, ties by length (a later equal one
// after); past cap the last one is dropped. Returns the row's new count.
static inline int alpha_insert(double *ba, double *bd, int *bj, int cnt, int cap, double a, double d, int j) {
    if (cnt == cap && (a > ba[cap - 1] || (a == ba[cap - 1] && d >= bd[cap - 1]))) return cnt;
    int q = cnt < cap ? cnt++ : cap - 1;
    while (q > 0 && (a < ba[q - 1] || (a == ba[q - 1] && d < bd[q - 1]))) { ba[q] = ba[q - 1]; bd[q] = bd[q - 1]; bj[q] = bj[q - 1]; q--; }
    ba[q] = a; bd[q] = d; bj[q] = j;
    return cnt;
}

// the keys of the nr cities rc lowered by u's row of the matrix (pu its penalty); returns the least key. Branch-free and
// out of line (its pointers restrict), so that it vectorises.
static __attribute__((noinline)) double alpha_lower(int nr, const double *restrict row, double pu, int u,
                                                    const int *restrict rc, const double *restrict rq,
                                                    double *restrict rk, int *restrict rp) {
    double m = INFINITY;
    for (int q = 0; q < nr; q++) {
        const float d = (float)row[rc[q]];
        const double w = d + pu + rq[q], o = rk[q];
        const int lower = w < o;
        const double k = lower ? w : o;
        rk[q] = k; rp[q] = lower ? u : rp[q]; m = fmin(m, k);
    }
    return m;
}

// Prim over the cities but s from (s + 1) % n, then s's two cheapest edges. order: the insertion order of the n - 1
// cities; parent[u] and key[u], its tree edge and that edge's penalised length; deg: the 1-tree degrees.
// Returns the 1-tree's penalised length.
static double alpha_tree(Alpha *T, const double *pi) {
    if (T->bs) return alpha_tree_sparse(T, pi);
    const int n = T->n, round_mode = T->round_mode, s = 0;
    const double *x = T->x, *y = T->y;
    int *parent = T->parent, *order = T->order, *deg = T->deg;
    const int r = (s + 1) % n;
    int nr = 0, *rc = T->rc, *rp = T->rp;
    double *key = T->key, *rk = T->rk, *rq = T->rq;
    for (int j = 0; j < n; j++) {
        deg[j] = 0;
        if (j != s && j != r) { rc[nr] = j; rp[nr] = -1; rk[nr] = INFINITY; rq[nr] = pi[j]; nr++; }
    }
    key[s] = INFINITY; parent[s] = -1; key[r] = 0.0; parent[r] = -1;
    double L = 0.0;
    for (int it = 0, u = r; it < n - 1; it++) {
        if (!(it % 64) && tour_late()) return NAN;
        order[it] = u;
        if (parent[u] >= 0) { deg[u]++; deg[parent[u]]++; L += key[u]; }
        if (nr == 0) break;
        const double pu = pi[u];
        double m = INFINITY;
        if (round_mode == 4) m = alpha_lower(nr, x + (long)u * n, pu, u, rc, rq, rk, rp);   // row u of the n x n matrix
        else for (int q = 0; q < nr; q++) {   // keys lowered from u, the least kept
            const double w = (float)tour_dist(x, y, round_mode, u, rc[q]) + pu + rq[q], o = rk[q];
            const int lower = w < o;
            rk[q] = lower ? w : o; rp[q] = lower ? u : rp[q]; m = fmin(m, rk[q]);
        }
        int at = 0;
        while (at < nr - 1 && rk[at] != m) at++;   // the first of the least key: the lower index
        u = rc[at]; key[u] = rk[at]; parent[u] = rp[at];
        nr--;
        memmove(rc + at, rc + at + 1, sizeof(int) * (nr - at)); memmove(rp + at, rp + at + 1, sizeof(int) * (nr - at));
        memmove(rk + at, rk + at + 1, sizeof(double) * (nr - at)); memmove(rq + at, rq + at + 1, sizeof(double) * (nr - at));
    }
    AlphaTwo t = ALPHA_TWO_EMPTY;
    for (int j = 0; j < n; j++) if (j != s) alpha_two(&t, j, ALPHA_D(s, j) + pi[s] + pi[j]);
    const int j1 = t.j1, j2 = t.j2;
    deg[s] = 2; deg[j1]++; deg[j2]++;
    return L + ALPHA_D(s, j1) + pi[s] + pi[j1] + ALPHA_D(s, j2) + pi[s] + pi[j2];   // summed in this order
}

// alpha_tree with s = 0 on the asymmetric transform's 2n graph (x the matrix; city i and i + h twins, h = n / 2,
// joined by an edge far shorter than any other, every other short edge an exit h + i to an entry j): every minimum
// tree holds the twin edges, so Prim runs over the h units (unit u the twins u and h + u; unit 0 only h, s's twin), a
// unit's key its least edge to the tree either way round: O(h^2) a tree in place of O(n^2), on float copies of the
// two blocks (cx: exit u to entry j, cn: entry u to exit h + j, s's entry and entry 0 at infinity) and of the penalties
// (pe entries, px exits; a unit's both at infinity once it is in the tree) and of the twin edges (tw, by either end).
typedef struct { int h; float *cx, *cn, *uk, *pe, *px, *tw; int *uc; } AlphaPairs;

static AlphaPairs alpha_pairs_new(int n, const double *x) {
    const int h = n / 2;
    const size_t f = sizeof(float) * h;
    AlphaPairs A = {h, malloc(f * h), malloc(f * h), malloc(f), malloc(f), malloc(f), malloc(2 * f), malloc(sizeof(int) * h)};
    for (int i = 0; i < n; i++) A.tw[i] = (float)x[(long)i * n + (i < h ? i + h : i - h)];
    for (int u = 0; u < h; u++)
        for (int j = 0; j < h; j++) {
            A.cx[(long)u * h + j] = j ? (float)x[(long)(h + u) * n + j] : INFINITY;
            A.cn[(long)u * h + j] = u ? (float)x[(long)u * n + h + j] : INFINITY;
        }
    return A;
}

static void alpha_pairs_free(AlphaPairs *A) {
    free(A->cx); free(A->cn); free(A->uk); free(A->pe); free(A->px); free(A->tw); free(A->uc);
}

// unit u joined the tree: each unit's key lowered to its least edge to u either way round (w1: exit u to entry j), the
// tree's units held at infinity by their penalties, and its edge's code uc: 2 u, plus 1 for exit u to entry j; returns
// the first unit of the least key, found by blocks each tested whole. Branch-free (fminf, masks), so that the loops
// vectorise.
static int alpha_pairs_lower(int h, const float *restrict r1, const float *restrict r2, float a1, float a2,
                             const float *restrict pe, const float *restrict px, float *restrict uk, int *restrict uc,
                             int u) {
    float m = INFINITY;
    for (int j = 0; j < h; j++) {
        const float w1 = r1[j] + a1 + pe[j], w2 = r2[j] + a2 + px[j], w = fminf(w1, w2), o = uk[j];
        const float k = fminf(w, o);
        const int lower = -(w < o), c = 2 * u | (w1 <= w2);
        uk[j] = k; uc[j] ^= (uc[j] ^ c) & lower;
        m = fminf(m, k);
    }
    int j = 0;
    for (; j + 16 <= h; j += 16) {
        int hit = 0;
        for (int q = 0; q < 16; q++) hit |= uk[j + q] == m;
        if (hit) break;
    }
    while (uk[j] != m) j++;
    return j;
}

static double alpha_tree_pairs(int n, const double *x, const double *pi, int *parent, int *order, double *key,
                               int *deg, AlphaPairs *A) {
    const int h = A->h, s = 0;
    float *uk = A->uk, *pe = A->pe, *px = A->px;   // key; penalties, infinity once in the tree
    int *uc = A->uc;   // the edge's code: from uc[j] >> 1, exit to entry when uc[j] & 1
    for (int j = 0; j < n; j++) { deg[j] = 0; parent[j] = -1; }
    for (int j = 0; j < h; j++) { uk[j] = INFINITY; pe[j] = (float)pi[j]; px[j] = (float)pi[h + j]; uc[j] = -1; }   // -1: no edge yet (the root, city 1, as alpha_tree's)
    double L = 0.0;
    float ku = 0.0f;
    for (int it = 0, u = 1, no = 0; it < h; it++) {
        if (!(it % 64) && tour_late()) return NAN;
        const float a1 = px[u], a2 = pe[u];
        uk[u] = pe[u] = px[u] = INFINITY;
        const int c = uc[u], b = c < 0 || c & 1 ? u : h + u, a = c < 0 ? -1 : c & 1 ? h + (c >> 1) : c >> 1;   // the tree edge (a, b)
        if (a >= 0) { parent[b] = a; key[b] = ku; deg[b]++; deg[a]++; L += ku; }
        order[no++] = b;
        if (u) {   // the twin edge
            const int t = b < h ? b + h : b - h;
            parent[t] = b; key[t] = A->tw[b] + pi[b] + pi[t]; deg[t]++; deg[b]++; L += key[t];
            order[no++] = t;
        }
        if (it == h - 1) break;
        const int next = alpha_pairs_lower(h, A->cx + (long)u * h, A->cn + (long)u * h, a1, a2, pe, px, uk, uc, u);
        ku = uk[next]; u = next;
    }
    AlphaTwo t = ALPHA_TWO_EMPTY;   // s's two cheapest edges, by length and the far end's penalty
    for (int j = 1; j < n; j++) alpha_two(&t, j, (float)x[j] + pi[j]);
    const int j1 = t.j1, j2 = t.j2;
    deg[s] = 2; deg[j1]++; deg[j2]++;
    return L + (float)x[j1] + pi[s] + pi[j1] + (float)x[j2] + pi[s] + pi[j2];
}

static void alpha_candidates(const Alpha *T, int K, int *nn_out, const double *pi_best);

// Nearest-neighbour tour from 0 for the step sizes. Prefer the sparse row when it has an unvisited city.
static int alpha_upper(Alpha *T, double *bound, int timed) {
    const int n = T->n, round_mode = T->round_mode;
    const double *x = T->x, *y = T->y;
    unsigned char *in = T->in;
    memset(in, 0, n); in[0] = 1;
    int u = 0, first = 1;
    double UB = 0.0;
    for (int it = 1; it < n; it++) {
        if (timed && !(it % 64) && tour_late()) return 0;
        int v = -1;
        if (T->bs) for (int q = T->bs[u]; q < T->bs[u + 1]; q++)
            if (!in[T->aj[q]] && (v < 0 || T->aw[q] < ALPHA_D(u, v))) v = T->aj[q];
        if (v < 0) {
            // The visited prefix only grows. Only matrix distances can be negative.
            while (in[first]) first++;
            v = first;
            float best = ALPHA_D(u, v);
            for (int j = first + 1; j < n && (best > 0 || round_mode == 4); j++) if (!in[j]) {
                float d = ALPHA_D(u, j);
                if (d < best) { v = j; best = d; }
            }
        }
        UB += ALPHA_D(u, v); in[v] = 1; u = v;
    }
    *bound = UB + ALPHA_D(u, 0);
    return 1;
}

// Polyak steps on degree minus two with momentum. Given penalties get one pass with no step floor.
typedef struct { int steps; double lambda; } AlphaWarm;
static double alpha_ascent(Alpha *T, double *best, double UB, double end, int *proved, const AlphaWarm *given) {
    const int n = T->n, *deg = T->deg;
    const int steps = given ? given->steps : ALPHA_STEPS;
    const size_t b = sizeof(double) * n;
    double *pi = T->pi, *prev = T->prev;
    if (given) memcpy(pi, best, b);
    for (int retry = 0; ; retry++) {
        double Wbest = -INFINITY, lambda = given ? given->lambda : 2.0;
        int noimp = 0, later = 0;
        for (int it = 0; it < steps; it++) {
            if (given ? tour_late() : end > 0 && cpu_now() >= end) break;
            double L = alpha_tree(T, pi), norm;
            if (isnan(L)) break;   // cut short by the tour clock
            double W = alpha_bound(n, deg, pi, L, &norm);
            // At zero penalties every selected nonnegative integer cost below 2^24
            // survives the float keys exactly, and no cheaper edge can round past it.
            if (proved && !retry && !it && !norm && W < 0x1p24) { *proved = 1; return W; }
            int halved = 0;
            if (W > Wbest) { Wbest = W; memcpy(best, pi, b); noimp = 0; if (it) later = 1; }
            else if (++noimp >= 5) { lambda *= 0.5; noimp = 0; halved = 1; }
            if (!norm || (!given && lambda < 1e-3) || UB <= W) break;
            if (retry && halved) { memcpy(pi, best, b); memset(prev, 0, b); continue; }
            alpha_step(n, deg, pi, prev, lambda * (UB - W) / norm);
        }
        if (given || retry || later || (end > 0 && cpu_now() >= end)) return Wbest;
        // No improvement after the first tree. Restart and return to the best penalties on each halving.
        memset(pi, 0, b); memset(best, 0, b); memset(prev, 0, b);
    }
}

// proved: NULL, or (with schedule 0 and rounding 1 or 2) a flag set when the first tree, at zero penalties, is a tour:
// nn_out[0 .. n - 1] is then that cycle from city 0 in place of the candidate lists, and pi_out is not written.
double uhps_tour_alpha(int n, const double *x, const double *y, int round_mode, int K, int *nn_out, double *pi_out,
                      int schedule, double end, int *proved) {
    const int cycle = proved && !schedule && (round_mode == 1 || round_mode == 2);
    if (proved) *proved = 0;
    // Every tree reads each pair once. Reuse the matrix kernel for coordinates up to 8 MiB of distances.
    double *dist = NULL;
    if (round_mode != 4 && n <= 1024) {
        dist = malloc(sizeof(double) * n * n);
        if (!dist) abort();
        for (int i = 0; i < n; i++) {
            if (!(i % 16) && tour_late()) { free(dist); return -INFINITY; }
            for (int j = 0; j < i; j++)
                dist[i * n + j] = dist[j * n + i] = tour_dist(x, y, round_mode, i, j);
            dist[i * n + i] = 0;
        }
        x = dist; y = dist + n; round_mode = 4;
    }
    Alpha T = alpha_new(n, x, y, round_mode, NULL, NULL, NULL);
    double *pi = T.pi, *vprev = T.prev, *pi_best = calloc(n, sizeof(double));
    int *deg = T.deg;
    double Wbest = -INFINITY, UB;
    if (!alpha_upper(&T, &UB, 1)) goto done;
    AlphaPairs A = schedule == 2 ? alpha_pairs_new(n, x) : (AlphaPairs){0};   // schedule 2: the trees by alpha_tree_pairs
#define ALPHA_TREE(p) (schedule == 2 ? alpha_tree_pairs(n, x, p, T.parent, T.order, T.key, deg, &A) : alpha_tree(&T, p))
    if (schedule) {   // steps by a schedule, not by the bound's gap: the step doubles while the bound rises in the first period, then step and period halve together
        // and a rise in a period's last step doubles that period. Polyak steps overshoot on matrices with many equal
        // lengths (a 1-tree node of degree ~90 moved by the whole gap) and the bound never rises past its start.
        double W = ALPHA_TREE(pi), norm = 0.0;
        for (int i = 0; i < n; i++) { norm += (double)(deg[i] - 2) * (deg[i] - 2); vprev[i] = deg[i] - 2; }
        Wbest = W;
        double lambda = 1.0;
        const int P0 = n / 2 > 100 ? n / 2 : 100;
        const double T0 = UB > W ? 0.002 * (UB - W) / n : 1.0;   // the first step: a 500th of the gap a city
        int initial = 1, cut = isnan(W);   // cut: a tree cut short by the tour clock
        for (int period = P0; period > 0 && !cut && norm != 0 && lambda > 1e-3 && !(end > 0 && cpu_now() >= end); period /= 2) {
            for (int P = 1; P <= period && norm != 0 && !(end > 0 && cpu_now() >= end); P++) {
                alpha_step(n, deg, pi, vprev, lambda * T0);
                double L = ALPHA_TREE(pi);
                if ((cut = isnan(L))) break;
                W = alpha_bound(n, deg, pi, L, &norm);
                if (W > Wbest) {
                    Wbest = W; memcpy(pi_best, pi, sizeof(double) * n);
                    if (initial) lambda *= 2.0;
                    if (P == period && (period *= 2) > P0) period = P0;
                } else if (initial && P > period / 2) { initial = 0; P = 0; lambda *= 0.75; }
            }
            lambda *= 0.5;
        }
    } else {
        Wbest = alpha_ascent(&T, pi_best, UB, end, cycle ? proved : NULL, NULL);
        if (cycle && *proved) {
            // Removing 0 leaves a path. The last Prim vertex is an endpoint.
            memset(deg, 0, sizeof(int) * n);
            for (int u = 2; u < n; u++) { deg[u] ^= T.parent[u]; deg[T.parent[u]] ^= u; }
            nn_out[0] = 0; nn_out[1] = T.order[n-2];
            for (int i = 2; i < n; i++) nn_out[i] = deg[nn_out[i-1]] ^ nn_out[i-2];
            goto done;
        }
    }
    ALPHA_TREE(pi_best);
#undef ALPHA_TREE
    alpha_pairs_free(&A);
    if (tour_late()) goto done;
    alpha_candidates(&T, K, nn_out, pi_best);
    memcpy(pi_out, pi_best, sizeof(double) * n);
done:
    free(dist); free(pi_best); alpha_free(&T);
    return Wbest;
}

// The candidates of the given penalties pi: up to steps Polyak steps from them (the bound's gap to the nearest-neighbour
// tour, lambda from lambda0, halved after 5 steps without a rise; 0: none), then one minimum 1-tree on the best and
// its K alpha-nearest a city, as uhps_tour_alpha's; pi gets the best penalties; returns their bound
double uhps_tour_alpha_given(int n, const double *x, const double *y, int round_mode, int K, int *nn_out, double *pi,
                            int steps, double lambda0) {
    Alpha T = alpha_new(n, x, y, round_mode, NULL, NULL, NULL);
    double sum = 0.0, UB;
    if (steps > 0) {
        alpha_upper(&T, &UB, 0);
        alpha_ascent(&T, pi, UB, 0, NULL, &(AlphaWarm){steps, lambda0});
    }
    const double L = alpha_tree(&T, pi);
    for (int i = 0; i < n; i++) sum += pi[i];
    if (!tour_late()) alpha_candidates(&T, K, nn_out, pi);
    alpha_free(&T);
    return L - 2.0 * sum;
}

// the K candidates a city of least alpha (ties by length) under the 1-tree (parent, key) of penalties pi_best, rooted
// as alpha_tree's with s = 0
static void alpha_candidates(const Alpha *T, int K, int *nn_out, const double *pi_best) {
    const int s = 0, n = T->n, round_mode = T->round_mode, *parent = T->parent;
    const double *x = T->x, *y = T->y, *key = T->key;
    float *B = malloc(sizeof(float) * n);
    // the tree's children (cs, ct), for the walks below; a tree edge's length is its child's key, as a float
    int *cs = calloc(n + 1, sizeof(int)), *ct = malloc(sizeof(int) * n), *stk = malloc(sizeof(int) * n);
    int *from = malloc(sizeof(int) * n);
    alpha_children(n, parent, cs, ct, from);
    AlphaTwo two = ALPHA_TWO_EMPTY;   // s's two cheapest penalised edges: an edge at s costs its excess over the second
    for (int j = 1; j < n; j++) alpha_two(&two, j, ALPHA_D(s, j) + pi_best[s] + pi_best[j]);
    const double d2s = two.w2;
    double *ba = malloc(sizeof(double) * K), *bd = malloc(sizeof(double) * K);
    for (int i = 0; i < n; i++) {
        if (!(i % 16) && tour_late()) break;
        int cnt = 0, *bj = nn_out + (long)i * K;
        if (i != s) {   // B[j]: the longest edge on the tree path from i to j, at least 0, walked over the tree
            int top = 0; B[i] = 0.0f; from[i] = -1; stk[top++] = i;
            while (top > 0) {
                int v = stk[--top], p = parent[v];
                if (p >= 0 && p != from[v]) { B[p] = B[v] > (float)key[v] ? B[v] : (float)key[v]; from[p] = v; stk[top++] = p; }
                for (int e = cs[v]; e < cs[v + 1]; e++) {
                    int c = ct[e];
                    if (c != from[v]) { B[c] = B[v] > (float)key[c] ? B[v] : (float)key[c]; from[c] = v; stk[top++] = c; }
                }
            }
        }
        for (int j = 0; j < n; j++) {
            if (j == i) continue;
            double d = ALPHA_D(i, j), w = d + pi_best[i] + pi_best[j];
            double a = (i == s || j == s) ? (w > d2s ? w - d2s : 0.0) : w - B[j];
            cnt = alpha_insert(ba, bd, bj, cnt, K, a, d, j);
        }
    }
    free(cs); free(ct); free(stk); free(from); free(ba); free(bd); free(B);
}

// The same ascent on a sparse graph, for many cities: each city's ALPHA_NEAR nearest and ALPHA_QUAD nearest in each
// quadrant around it (found on a grid of about two cities a cell), both ways. A tree costs O(m log n) (Prim on a
// heap), the upper bound is the nearest-neighbour tour over the graph's edges (all cities when none is unvisited),
// alpha is read only on the graph's edges, the tree path's longest edge by binary lifting. When the graph does not
// connect the cities, the dense ascent above (to the same end). Same arguments and return as uhps_tour_alpha (end: the
// ascent stops at that process CPU, 0 none), but quad in place of its schedule and no proof: the last quad of
// a city's K candidates are the least-alpha graph edges into the quadrants its first K - quad miss, one a quadrant, the
// least alpha first (the alpha-nearest when no quadrant is missed), so that on clustered cities the few edges out of
// a cluster stay candidates.
#define ALPHA_NEAR 8
#define ALPHA_QUAD 2
HEAP_FIXED(alpha_, AlphaHeap, int, a.k < b.k)

static inline int alpha_quadrant(double dx, double dy) {
    return dx >= 0 && dy > 0 ? 0 : dx < 0 && dy >= 0 ? 1 : dx <= 0 && dy < 0 ? 2 : 3;
}

// Fenwick tree over ranks 1 .. m: add one at a rank, count the ranks up to one
static inline void alpha_bit_add(int *b, int m, int i) { for (; i <= m; i += i & -i) b[i]++; }
static inline int alpha_bit_sum(const int *b, int i) { int s = 0; for (; i > 0; i -= i & -i) s += b[i]; return s; }

// The cities in each quadrant around every city (alpha_quadrant's: 0 dx >= 0, dy > 0; 1 dx < 0, dy >= 0; 2 dx <= 0,
// dy < 0; 3 the rest, dx > 0, dy <= 0 or the same point) into qc[4 i + q]: by x, with a Fenwick tree over y's ranks.
// Returns each city's representative in the grid, itself unless an earlier city has the same candidate lists.
static int *alpha_quad_counts(int n, const double *x, const double *y, int *qc) {
    int *ox = malloc(sizeof(int) * n), *ry = malloc(sizeof(int) * n), *oy = malloc(sizeof(int) * n), *b = malloc(sizeof(int) * (n + 1));
    for (int i = 0; i < n; i++) oy[i] = i;
    // Stable merge sorts: by y, then by x within that order, so equal points are together in city order.
    int *tmp = malloc(sizeof(int) * n);
    for (int pass = 0; pass < 2; pass++) {
        int *a = pass ? ox : oy; const double *k = pass ? x : y;
        if (pass) memcpy(ox, oy, sizeof(int) * n);
        for (int w = 1; w < n; w *= 2) {
            for (int lo = 0; lo < n; lo += 2 * w) {
                if (!(lo % 32768) && tour_late()) goto late;
                int mid = lo + w < n ? lo + w : n, hi = lo + 2 * w < n ? lo + 2 * w : n, i = lo, j = mid, t = lo;
                while (i < mid && j < hi) tmp[t++] = k[a[j]] < k[a[i]] ? a[j++] : a[i++];
                while (i < mid) tmp[t++] = a[i++];
                while (j < hi) tmp[t++] = a[j++];
            }
            memcpy(a, tmp, sizeof(int) * n);
        }
    }
    // Ties keep the first cities in a cell. One extra covers exclusion of the city itself. That last copy and
    // every later copy see the same lists, since none of them can displace the earlier copies at distance zero.
    const int extra = ALPHA_NEAR > ALPHA_QUAD ? ALPHA_NEAR : ALPHA_QUAD;
    for (int p = 0; p < n;) {
        int e = p + 1, i = ox[p];
        while (e < n && x[ox[e]] == x[i] && y[ox[e]] == y[i]) e++;
        for (int t = p; t < e; t++) tmp[ox[t]] = t - p <= extra ? ox[t] : ox[p + extra];
        p = e;
    }
    int m = 0;   // y's ranks, equal y one rank
    for (int p = 0; p < n; p++) { if (p == 0 || y[oy[p]] != y[oy[p - 1]]) m++; ry[oy[p]] = m; }
    // ascending x, a group of equal x at a time: before it is added, the cities left of it (dx < 0: q1 counts y >= y_i);
    // after, those at x <= x_i (q2 counts y < y_i)
    memset(b, 0, sizeof(int) * (n + 1));
    for (int p = 0; p < n;) {
        int e = p;
        while (e < n && x[ox[e]] == x[ox[p]]) e++;
        for (int t = p; t < e; t++) { int i = ox[t]; qc[4 * i + 1] = p - alpha_bit_sum(b, ry[i] - 1); }
        for (int t = p; t < e; t++) {
            if (!(t % 4096) && tour_late()) goto late;
            alpha_bit_add(b, m, ry[ox[t]]);
        }
        for (int t = p; t < e; t++) { int i = ox[t]; qc[4 * i + 2] = alpha_bit_sum(b, ry[i] - 1); }
        p = e;
    }
    // descending x: after a group is added, the cities at x >= x_i (q0 counts y > y_i)
    memset(b, 0, sizeof(int) * (n + 1));
    for (int p = n - 1; p >= 0;) {
        int e = p;
        while (e >= 0 && x[ox[e]] == x[ox[p]]) e--;
        for (int t = p; t > e; t--) {
            if (!(t % 4096) && tour_late()) goto late;
            alpha_bit_add(b, m, ry[ox[t]]);
        }
        for (int t = p; t > e; t--) { int i = ox[t]; qc[4 * i] = (n - 1 - e) - alpha_bit_sum(b, ry[i]); }
        p = e;
    }
    for (int i = 0; i < n; i++) qc[4 * i + 3] = n - 1 - qc[4 * i] - qc[4 * i + 1] - qc[4 * i + 2];
    if (!tour_late()) goto done;
late:
    free(tmp); tmp = NULL;
done:
    free(ox); free(ry); free(oy); free(b);
    return tmp;
}

// The sparse graph as rows: bs[i] .. bs[i + 1] of aj (cities) and aw (distances). Returns the row starts. Each city's
// lists grow ring by ring of grid cells around its own (each ring's cells in rows, then columns: the order the lists
// break ties in) until they are final: every list full, or a quadrant's holding all its cities (alpha_quad_counts),
// with no city beyond the ring nearer than its last, or no occupied cell beyond the ring at all. A city beyond ring r
// is in a cell more than r columns away (at least r cell widths in x) or more than r rows away (r heights in y), where
// such occupied cells exist.
static int *alpha_graph(int n, const double *x, const double *y, int round_mode, int **aj_out, float **aw_out) {
    double x0 = x[0], x1 = x[0], y0 = y[0], y1 = y[0];
    for (int i = 1; i < n; i++) { x0 = fmin(x0, x[i]); x1 = fmax(x1, x[i]); y0 = fmin(y0, y[i]); y1 = fmax(y1, y[i]); }
    int G = (int)ceil(sqrt(n / 2.0));
    double cw = (x1 - x0) / G + 1e-9, ch = (y1 - y0) / G + 1e-9;
    int *qc = malloc(sizeof(int) * 4 * (size_t)n), *cell = NULL, *cs = NULL, *cl = NULL, *dj = NULL, *dn = NULL;
    int *bs = NULL, *aj = NULL, *at = NULL;
    unsigned char *mark = NULL;
    float *aw = NULL;
    int *rep = alpha_quad_counts(n, x, y, qc);
    if (!rep) goto late;
    cell = malloc(sizeof(int) * n); cs = calloc((size_t)G * G + 1, sizeof(int));
    int gx0 = G, gx1 = -1, gy0 = G, gy1 = -1;   // the occupied cells' columns and rows
    for (int i = 0; i < n; i++) if (rep[i] == i) {
        int cx = (int)((x[i] - x0) / cw), cy = (int)((y[i] - y0) / ch);
        cx = cx < G ? cx : G - 1; cy = cy < G ? cy : G - 1;
        cell[i] = cy * G + cx; cs[cell[i] + 1]++;
        gx0 = cx < gx0 ? cx : gx0; gx1 = cx > gx1 ? cx : gx1; gy0 = cy < gy0 ? cy : gy0; gy1 = cy > gy1 ? cy : gy1;
    }
    for (int c = 0; c < G * G; c++) cs[c + 1] += cs[c];
    cl = malloc(sizeof(int) * cs[G * G]);
    int *fill = malloc(sizeof(int) * G * G);
    memcpy(fill, cs, sizeof(int) * G * G);
    for (int i = 0; i < n; i++) if (rep[i] == i) cl[fill[cell[i]]++] = i;
    free(fill);
    const int W = ALPHA_NEAR + 4 * ALPHA_QUAD;
    dj = malloc(sizeof(int) * (size_t)n * W); dn = calloc(n, sizeof(int));
    for (int i = 0; i < n; i++) {
        if (!(i % 64) && tour_late()) goto late;
        if (rep[i] != i) {
            dn[i] = dn[rep[i]];
            memcpy(dj + (size_t)i * W, dj + (size_t)rep[i] * W, sizeof(int) * dn[i]);
            continue;
        }
        int qn[4] = {0}, qj[4][ALPHA_QUAD], an = 0, nj[ALPHA_NEAR];
        double qd[4][ALPHA_QUAD], ad[ALPHA_NEAR];
        const int cx = cell[i] % G, cy = cell[i] / G;
        for (int r = 0; r <= G; r++) {
            const int ya = cy - r > gy0 ? cy - r : gy0, yb = cy + r < gy1 ? cy + r : gy1;
            const int xa = cx - r > gx0 ? cx - r : gx0, xb = cx + r < gx1 ? cx + r : gx1;
            for (int gy = ya; gy <= yb; gy++) {
                const int edge = gy == cy - r || gy == cy + r;   // a whole row of the ring, else its two side cells
                for (int gx = edge ? xa : cx - r; gx <= (edge ? xb : cx + r); gx += edge ? 1 : (r ? 2 * r : 1)) {
                    if (gx < xa || gx > xb) continue;
                    for (int q = cs[gy * G + gx]; q < cs[gy * G + gx + 1]; q++) {
                        int j = cl[q];
                        if (j == i) continue;
                        double dx = x[j] - x[i], dy = y[j] - y[i], d = dx * dx + dy * dy;
                        int qq = alpha_quadrant(dx, dy);
                        if (qn[qq] < ALPHA_QUAD || d < qd[qq][ALPHA_QUAD - 1]) {
                            int p = qn[qq] < ALPHA_QUAD ? qn[qq]++ : ALPHA_QUAD - 1;
                            while (p > 0 && d < qd[qq][p - 1]) { qd[qq][p] = qd[qq][p - 1]; qj[qq][p] = qj[qq][p - 1]; p--; }
                            qd[qq][p] = d; qj[qq][p] = j;
                        }
                        if (an < ALPHA_NEAR || d < ad[ALPHA_NEAR - 1]) {
                            int p = an < ALPHA_NEAR ? an++ : ALPHA_NEAR - 1;
                            while (p > 0 && d < ad[p - 1]) { ad[p] = ad[p - 1]; nj[p] = nj[p - 1]; p--; }
                            ad[p] = d; nj[p] = j;
                        }
                    }
                }
            }
            const int bx = cx - r > gx0 || cx + r < gx1, by = cy - r > gy0 || cy + r < gy1;   // occupied cells beyond
            if (!bx && !by) break;   // every city seen
            const double sx = r * cw, sy = r * ch, bound = bx && by ? fmin(sx * sx, sy * sy) : bx ? sx * sx : sy * sy;
            int done = an == ALPHA_NEAR && ad[ALPHA_NEAR - 1] <= bound;   // no city beyond ring r is nearer than bound
            for (int qq = 0; qq < 4 && done; qq++)
                done = qn[qq] == qc[4 * i + qq] || (qn[qq] == ALPHA_QUAD && qd[qq][ALPHA_QUAD - 1] <= bound);
            if (done) break;
        }
        for (int p = 0; p < an; p++) dj[(size_t)i * W + dn[i]++] = nj[p];
        for (int qq = 0; qq < 4; qq++) for (int p = 0; p < qn[qq]; p++) dj[(size_t)i * W + dn[i]++] = qj[qq][p];
    }
    free(cell); free(cs); free(cl); free(rep); free(qc);
    cell = cs = cl = rep = qc = NULL;
    // Add reverse arcs, then pack in place. The write cursor never overtakes the next unread arc.
    bs = calloc(n + 1, sizeof(int));
    for (int i = 0; i < n; i++) {
        if (!(i % 1024) && tour_late()) goto late;
        for (int p = 0; p < dn[i]; p++) { bs[i + 1]++; bs[dj[(size_t)i * W + p] + 1]++; }
    }
    for (int i = 0; i < n; i++) bs[i + 1] += bs[i];
    aj = malloc(sizeof(int) * bs[n]); at = malloc(sizeof(int) * n);
    memcpy(at, bs, sizeof(int) * n);
    for (int i = 0; i < n; i++) {
        if (!(i % 1024) && tour_late()) goto late;
        for (int p = 0; p < dn[i]; p++) {
            int j = dj[(size_t)i * W + p];
            aj[at[i]++] = j; aj[at[j]++] = i;
        }
    }
    free(dj); free(dn); free(at);
    dj = dn = at = NULL;
    mark = calloc(n, 1);
    int m = 0;
    for (int i = 0; i < n; i++) {
        if (!(i % 1024) && tour_late()) goto late;
        int begin = bs[i];
        bs[i] = m;
        for (int q = begin; q < bs[i + 1]; q++) if (!mark[aj[q]]) { mark[aj[q]] = 1; aj[m++] = aj[q]; }
        for (int q = bs[i]; q < m; q++) mark[aj[q]] = 0;
    }
    free(mark);
    mark = NULL;
    bs[n] = m;
    aw = malloc(sizeof(float) * m);
    for (int i = 0; i < n; i++) {
        if (!(i % 1024) && tour_late()) goto late;
        for (int q = bs[i]; q < bs[i + 1]; q++) aw[q] = ALPHA_D(i, aj[q]);
    }
    *aj_out = aj; *aw_out = aw;
    return bs;
late:   // the tour clock ran out: nothing is returned
    free(qc); free(rep); free(cell); free(cs); free(cl); free(dj); free(dn); free(at); free(mark); free(bs); free(aj); free(aw);
    return NULL;
}

// Prim over the graph but s, from (s + 1) % n, then s's two cheapest graph edges; as alpha_tree. Returns -1 when the
// graph leaves a city out.
static double alpha_tree_sparse(Alpha *T, const double *pi) {
    const int n = T->n, s = 0, *bs = T->bs, *aj = T->aj;
    const float *aw = T->aw;
    int *parent = T->parent, *deg = T->deg;
    double *key = T->key;
    unsigned char *in = T->in;
    AlphaHeap *h = T->heap;
    const int r = (s + 1) % n;
    for (int j = 0; j < n; j++) { key[j] = INFINITY; in[j] = 0; deg[j] = 0; parent[j] = -1; }
    key[r] = 0.0;
    int hn = 0, reached = 0;
    double L = 0.0;
    alpha_push(h, &hn, (AlphaHeap){0.0f, r});
    while (hn > 0) {
        AlphaHeap top = alpha_pop(h, &hn);
        int u = top.v;
        if (in[u]) continue;   // a stale entry
        if (!(reached % 1024) && tour_late()) return NAN;
        in[u] = 1; reached++;
        if (parent[u] >= 0) { deg[u]++; deg[parent[u]]++; L += key[u]; }
        for (int q = bs[u]; q < bs[u + 1]; q++) {
            int j = aj[q];
            if (j == s || in[j]) continue;
            double w = aw[q] + pi[u] + pi[j];
            if (w < key[j]) { key[j] = w; parent[j] = u; alpha_push(h, &hn, (AlphaHeap){(float)w, j}); }
        }
    }
    if (reached < n - 1) return -1.0;
    AlphaTwo t = ALPHA_TWO_EMPTY;
    for (int q = bs[s]; q < bs[s + 1]; q++) alpha_two(&t, aj[q], aw[q] + pi[s] + pi[aj[q]]);
    if (t.j2 < 0) return -1.0;
    deg[s] = 2; deg[t.j1]++; deg[t.j2]++;
    return L + t.w1 + t.w2;
}

// Binary lifting over a tree of parents rooted at root: up[l n + v] the 2^l-th ancestor of v (the root its own), mx[l n
// + v] the longest edge on the way (a tree edge's length its child's key, as a float), depth by an order with parents
// first. Returns 0 when the tour clock runs out (the arrays are still the caller's to free).
typedef struct { int LOG, n, *up, *depth; float *mx; } AlphaLift;
static int alpha_lift(AlphaLift *A, int n, const int *parent, const double *key, int root) {
    int LOG = 1;
    while ((1 << LOG) < n) LOG++;
    A->LOG = LOG; A->n = n;
    int *up = A->up = malloc(sizeof(int) * (size_t)LOG * n), *depth = A->depth = malloc(sizeof(int) * n);
    float *mx = A->mx = malloc(sizeof(float) * (size_t)LOG * n);
    int *ord = malloc(sizeof(int) * n), *cs = calloc(n + 1, sizeof(int)), *ct = malloc(sizeof(int) * n);
    int *fill = malloc(sizeof(int) * n), no = 0;
    alpha_children(n, parent, cs, ct, fill);
    ord[no++] = root;   // the order with parents first: the children lists walked from the root
    for (int q = 0; q < no; q++) for (int e = cs[ord[q]]; e < cs[ord[q] + 1]; e++) ord[no++] = ct[e];
    free(cs); free(ct); free(fill);
    for (int q = 0; q < n - 1; q++) {
        int v = ord[q], p = parent[v];
        depth[v] = p >= 0 ? depth[p] + 1 : 0;
        up[v] = p >= 0 ? p : v; mx[v] = p >= 0 ? (float)key[v] : 0.0f;
    }
    for (int l = 1; l < LOG; l++) {
        if (tour_late()) { free(ord); return 0; }
        for (int q = 0; q < n - 1; q++) {
            int v = ord[q], a = up[(size_t)(l - 1) * n + v];
            up[(size_t)l * n + v] = up[(size_t)(l - 1) * n + a];
            float m1 = mx[(size_t)(l - 1) * n + v], m2 = mx[(size_t)(l - 1) * n + a];
            mx[(size_t)l * n + v] = m1 > m2 ? m1 : m2;
        }
    }
    free(ord);
    return 1;
}

// The longest edge on the tree path from u to v, at least 0.
static float alpha_path_max(const AlphaLift *A, int u, int v) {
    const int LOG = A->LOG, n = A->n, *up = A->up, *depth = A->depth;
    const float *mx = A->mx;
    float b = 0.0f;
    if (depth[u] < depth[v]) { int t = u; u = v; v = t; }
    for (int l = LOG - 1; l >= 0; l--)
        if (depth[u] - (1 << l) >= depth[v]) { b = b > mx[(size_t)l * n + u] ? b : mx[(size_t)l * n + u]; u = up[(size_t)l * n + u]; }
    if (u != v) {
        for (int l = LOG - 1; l >= 0; l--)
            if (up[(size_t)l * n + u] != up[(size_t)l * n + v]) {
                b = b > mx[(size_t)l * n + u] ? b : mx[(size_t)l * n + u]; b = b > mx[(size_t)l * n + v] ? b : mx[(size_t)l * n + v];
                u = up[(size_t)l * n + u]; v = up[(size_t)l * n + v];
            }
        b = b > mx[u] ? b : mx[u]; b = b > mx[v] ? b : mx[v];
    }
    return b;
}

// City i's K candidates into out from its row bj of cnt cities by alpha: the first K - quad, then for each of quad more
// the first of the row into a quadrant around i that no candidate is in yet, then the rest of the row in order up to K.
// take: scratch of cnt.
static void alpha_pick(const double *x, const double *y, int i, const int *bj, int cnt, int K, int quad,
                       unsigned char *take, int *out) {
    int got = 0;
    for (int p = 0; p < cnt; p++) { take[p] = p < K - quad; got += take[p]; }
    for (int e = 0; e < quad; e++) {
        unsigned char seen[4] = {0};
        for (int p = 0; p < cnt; p++) if (take[p]) seen[alpha_quadrant(x[bj[p]] - x[i], y[bj[p]] - y[i])] = 1;
        int p = 0;
        while (p < cnt && (take[p] || seen[alpha_quadrant(x[bj[p]] - x[i], y[bj[p]] - y[i])])) p++;
        if (p == cnt) break;
        take[p] = 1; got++;
    }
    for (int p = 0; p < cnt && got < K; p++) if (!take[p]) { take[p] = 1; got++; }
    for (int p = 0, c = 0; p < cnt && c < K; p++) if (take[p]) out[c++] = bj[p];
}

double uhps_tour_alpha_sparse(int n, const double *x, const double *y, int round_mode, int K, int *nn_out, double *pi_out,
                             int quad, double end) {
    int *aj; float *aw;
    int *bs = alpha_graph(n, x, y, round_mode, &aj, &aw);
    if (!bs) return NAN;
    Alpha T = alpha_new(n, x, y, round_mode, bs, aj, aw);
    const int s = 0;
    if (alpha_tree(&T, T.pi) < 0.0) {   // not connected: the dense ascent
        free(bs); free(aj); free(aw); alpha_free(&T);
        return uhps_tour_alpha(n, x, y, round_mode, K, nn_out, pi_out, 0, end, NULL);
    }
    double *pi_best = calloc(n, sizeof(double)), Wbest = -INFINITY, UB;
    AlphaLift A = {0};
    if (!alpha_upper(&T, &UB, 1)) goto done;
    Wbest = alpha_ascent(&T, pi_best, UB, end, NULL, NULL);
    if (isnan(alpha_tree(&T, pi_best)) || !alpha_lift(&A, n, T.parent, T.key, (s + 1) % n)) goto done;
    AlphaTwo two = ALPHA_TWO_EMPTY;   // s's two cheapest penalised graph edges: an edge at s costs its excess over the second
    for (int q = bs[s]; q < bs[s + 1]; q++) alpha_two(&two, aj[q], aw[q] + pi_best[s] + pi_best[aj[q]]);
    const double d2s = two.w2;
    int R = 0;   // the longest row
    for (int i = 0; i < n; i++) R = bs[i + 1] - bs[i] > R ? bs[i + 1] - bs[i] : R;
    double *ba = malloc(sizeof(double) * R), *bd = malloc(sizeof(double) * R);
    int *bj = malloc(sizeof(int) * R);
    unsigned char *take = malloc(R);
    for (int i = 0; i < n; i++) {
        if (!(i % 128) && tour_late()) break;
        int cnt = 0;
        for (int q = bs[i]; q < bs[i + 1]; q++) {   // the row by alpha, ties by length
            int j = aj[q];
            double d = aw[q], w = d + pi_best[i] + pi_best[j];
            double a = i == s || j == s ? (w > d2s ? w - d2s : 0.0) : w - alpha_path_max(&A, i, j);
            cnt = alpha_insert(ba, bd, bj, cnt, R, a, d, j);
        }
        alpha_pick(x, y, i, bj, cnt, K, quad, take, nn_out + (long)i * K);
    }
    free(ba); free(bd); free(bj); free(take);
    memcpy(pi_out, pi_best, sizeof(double) * n);
done:
    free(A.up); free(A.depth); free(A.mx);
    free(bs); free(aj); free(aw); free(pi_best); alpha_free(&T);
    return Wbest;
}
