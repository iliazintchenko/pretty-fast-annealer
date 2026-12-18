// Generalized tours (included by pfa.c): n cities in m clusters, a tour through one city of each cluster. The tour is
// the city at each of its m positions; cl: each city's cluster; cs, cv: each cluster's cities (cv[cs[c] .. cs[c + 1])).
// Distances as for tours (tour_dist: coordinates with TSPLIB's rounding, or a matrix).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define GD(i, j) tour_dist(x, y, rm, i, j)

static double gtsp_len(int m, const double *x, const double *y, int rm, const int *t) {
    double L = 0.0;
    for (int p = 0; p < m; p++) L += GD(t[p], t[p + 1 == m ? 0 : p + 1]);
    return L;
}

// The cluster optimisation: for the clusters in the tour's order, the city of each that makes the shortest cycle, by
// a shortest path over the clusters from each city of the smallest one. t: in, the tour; out, its cities replaced.
// Only complete cycles can replace the incumbent at the deadline.
double pfa_gtsp_co(int m, const double *x, const double *y, int rm, const int *cs, const int *cv, const int *cl, int *t) {
    if (tour_late()) return gtsp_len(m, x, y, rm, t);
    int tick = 1 << 15;
    int *ord = malloc(sizeof(int) * m), s0 = 0, nmax = 0;
    for (int p = 0; p < m; p++) {
        int c = cl[t[p]], size = cs[c + 1] - cs[c];
        if (size < cs[cl[t[s0]] + 1] - cs[cl[t[s0]]]) s0 = p;
        if (size > nmax) nmax = size;
    }
    for (int p = 0; p < m; p++) ord[p] = cl[t[(s0 + p) % m]];
    double *f = malloc(sizeof(double) * nmax), *g = malloc(sizeof(double) * nmax);
    int *par = malloc(sizeof(int) * cs[m]);   // one predecessor per city, indexed like cv
    double best = INFINITY;
    int *bt = malloc(sizeof(int) * m);
    const int c0 = ord[0];
    for (int a = cs[c0]; a < cs[c0 + 1]; a++) {
        const int s = cv[a];
        int n1 = cs[ord[1] + 1] - cs[ord[1]];
        for (int k = 0; k < n1; k++) f[k] = GD(s, cv[cs[ord[1]] + k]);
        for (int p = 2; p < m; p++) {
            const int cp = ord[p - 1], cc = ord[p], np = cs[cp + 1] - cs[cp], nc = cs[cc + 1] - cs[cc];
            for (int k = 0; k < nc; k++) {
                if (tour_cpu_end && (tick -= np) <= 0) {
                    if (tour_late()) {
                        double incumbent = gtsp_len(m, x, y, rm, t);
                        if (incumbent <= best) { best = incumbent; goto done; }
                        goto publish;
                    }
                    tick = 1 << 15;
                }
                const int w = cv[cs[cc] + k];
                double bv = INFINITY; int bk = 0;
                for (int j = 0; j < np; j++) { double v = f[j] + GD(cv[cs[cp] + j], w); if (v < bv) { bv = v; bk = j; } }
                g[k] = bv; par[cs[cc] + k] = bk;
            }
            double *tmp = f; f = g; g = tmp;
        }
        const int cl_ = ord[m - 1], nl = cs[cl_ + 1] - cs[cl_];
        double bv = INFINITY; int bk = 0;
        for (int j = 0; j < nl; j++) { double v = f[j] + GD(cv[cs[cl_] + j], s); if (v < bv) { bv = v; bk = j; } }
        if (bv < best) {
            best = bv;
            bt[0] = s;
            for (int p = m - 1; p > 1; p--) { int k = cs[ord[p]] + bk; bt[p] = cv[k]; bk = par[k]; }
            bt[1] = cv[cs[ord[1]] + bk];
        }
    }
publish:
    memcpy(t, bt, sizeof(int) * m);
done:
    free(ord); free(f); free(g); free(par); free(bt);
    return best;
}

// A tree over the tour edges, grouped in their initial order. Each cluster owns one leaf for its outgoing edge.
// Each subtree bounds both endpoints of every edge and the longest edge that an insertion could replace.
typedef struct { double x0, x1, y0, y1, longest; int a, b, pos; } GtBox;
typedef struct { double add; int after, city; } GtPlace;

static void gtsp_join(GtBox *tree, int u) {
    GtBox *p = tree + u;
    const GtBox *l = tree + 2 * u, *r = l + 1;
    p->x0 = fmin(l->x0, r->x0); p->x1 = fmax(l->x1, r->x1);
    p->y0 = fmin(l->y0, r->y0); p->y1 = fmax(l->y1, r->y1);
    p->longest = fmax(l->longest, r->longest);
}

static void gtsp_edge(GtBox *p, const double *x, const double *y, int rm, int a, int b) {
    p->a = a; p->b = b; p->longest = GD(a, b);
    if (rm == 4) return;   // a distance matrix gives no geometric bound
    p->x0 = fmin(x[a], x[b]); p->x1 = fmax(x[a], x[b]);
    p->y0 = fmin(y[a], y[b]); p->y1 = fmax(y[a], y[b]);
}

// Test a city against every edge that can improve the placement. Ties go to the earliest edge from i's
// successor, then the first city in its cluster. The two edges incident to t[i] are replaced by a separate test.
static void gtsp_place(const GtBox *tree, int u, int m, const double *x, const double *y, int rm,
                       int i, int v, int w, GtPlace *best) {
    const GtBox *p = tree + u;
    if (u >= m) {
        if (p->a == v || p->b == v) return;
        double d = GD(p->a, w) + GD(w, p->b) - p->longest;
        int j = p->pos - i - 1;
        if (j < 0) j += m;
        if (d < best->add || (d == best->add && j < best->after)) *best = (GtPlace){d, j, w};
        return;
    }
    if (rm != 4) {
        double dx = x[w] < p->x0 ? p->x0 - x[w] : x[w] > p->x1 ? x[w] - p->x1 : 0;
        double dy = y[w] < p->y0 ? p->y0 - y[w] : y[w] > p->y1 ? y[w] - p->y1 : 0;
        double r = sqrt(dx * dx + dy * dy);
        if (rm) r = floor(r);   // a lower bound under every rounding rule
        if (r + r - p->longest > best->add) return;
    }
    gtsp_place(tree, 2 * u, m, x, y, rm, i, v, w, best);
    gtsp_place(tree, 2 * u + 1, m, x, y, rm, i, v, w, best);
}

// The insertion descent: each cluster in turn taken out and put back at its best place with its best city, while that
// shortens the tour, or until the process CPU passes cpu_end (> 0; read every 2^16 places). Returns the length; work:
// places covered, including those excluded by the bounds.
double pfa_gtsp_insert(int m, const double *x, const double *y, int rm, const int *cs, const int *cv, const int *cl, int *t,
                       long *work, double cpu_end) {
    int *r = malloc(sizeof(int) * m), *leaf = malloc(sizeof(int) * m), late = 0;
    GtBox *tree = calloc(2 * (size_t)m, sizeof(GtBox));
    for (int i = 0; i < m; i++) {
        leaf[cl[t[i]]] = m + i;
        tree[m + i].pos = i;
        gtsp_edge(tree + m + i, x, y, rm, t[i], t[(i + 1) % m]);
    }
    for (int u = m - 1; u; u--) gtsp_join(tree, u);
    long tick = *work;
    double L = gtsp_len(m, x, y, rm, t);
    for (int improved = 1; improved && !late;) {
        improved = 0;
        for (int i = 0; i < m; i++) {
            if (cpu_end > 0 && *work >= tick) {
                tick = *work + (1L << 16);
                if ((late = cpu_now() >= cpu_end)) break;
            }
            const int v = t[i], p = t[i == 0 ? m - 1 : i - 1], s = t[i + 1 == m ? 0 : i + 1];
            const double ps = GD(p, s), gain = GD(p, v) + GD(v, s) - ps;
            GtPlace best = {gain - 1e-9, -1, -1};
            for (int k = cs[cl[v]]; k < cs[cl[v] + 1]; k++) {
                int w = cv[k];
                double d = GD(p, w) + GD(w, s) - ps;   // the closing edge of the tour without v
                if (d < best.add) best = (GtPlace){d, m - 2, w};
                gtsp_place(tree, 1, m, x, y, rm, i, v, w, &best);
            }
            *work += (long)(m - 1) * (cs[cl[v] + 1] - cs[cl[v]]);
            if (best.after >= 0) {
                L += best.add - gain;
                memcpy(r, t + i + 1, sizeof(int) * (m - i - 1));
                memcpy(r + m - i - 1, t, sizeof(int) * i);
                int j = best.after + 1;
                memcpy(t, r, sizeof(int) * j);
                t[j] = best.city;
                memcpy(t + j + 1, r + j, sizeof(int) * (m - j - 1));
                for (int q = 0; q < m; q++) tree[leaf[cl[t[q]]]].pos = q;
                // Only the inserted city and the two predecessors can have new outgoing edges.
                int changed[] = {j - 1, j, m - 1};
                for (int q = 0; q < 2 + (j < m - 1); q++) {
                    int a = changed[q], u = leaf[cl[t[a]]];
                    gtsp_edge(tree + u, x, y, rm, t[a], t[(a + 1) % m]);
                    for (u >>= 1; u; u >>= 1) gtsp_join(tree, u);
                }
                improved = 1;
            }
        }
    }
    free(tree); free(leaf); free(r);
    return L;
}

// Group g at distance d offered to a list of the c <= K nearest groups (ld, lg: nearest first, ties by the lower group;
// at[g]: g's slot, -1 when not listed), kept when it comes before the K-th, moved up when listed farther.
static inline void near_put(int g, double d, int K, int *c, double *ld, int *lg, int *at) {
    int p = at[g];
    if (p >= 0) { if (d >= ld[p]) return; }
    else if (*c == K) {
        if (d > ld[K - 1] || (d == ld[K - 1] && g > lg[K - 1])) return;
        at[lg[K - 1]] = -1; p = K - 1;
    } else p = (*c)++;
    for (; p > 0 && (ld[p - 1] > d || (ld[p - 1] == d && lg[p - 1] > g)); p--) { ld[p] = ld[p - 1]; lg[p] = lg[p - 1]; at[lg[p]] = p; }
    ld[p] = d; lg[p] = g; at[g] = p;
}

// Each point's K nearest groups but its own (K < groups), a group's distance its nearest point's (rounded as tour_dist),
// nearest first, ties by the lower group: exact, by rings of square grid cells (two points a cell on uniform points)
// until no point beyond the ring can come before the K-th. grp: each point's group of ng (NULL: each point its own,
// ng = n); nn: n x K groups; nd: their distances (NULL: not kept).
void pfa_near_groups(int n, const double *x, const double *y, int rm, const int *grp, int ng, int K, int *nn, double *nd) {
    double x0 = x[0], x1 = x[0], y0 = y[0], y1 = y[0];
    for (int i = 1; i < n; i++) { x0 = fmin(x0, x[i]); x1 = fmax(x1, x[i]); y0 = fmin(y0, y[i]); y1 = fmax(y1, y[i]); }
    const double W = x1 - x0, H = y1 - y0;
    double h = fmax(sqrt(W * H * 2.0 / n), fmax(W, H) * 2.0 / n);
    if (!(h > 0.0)) h = 1.0;
    const double slack = 1e-6 * h + 1e-12 * (fabs(x0) + fabs(y0) + W + H);   // cells found by division: a margin
    const int GX = (int)(W / h) + 1, GY = (int)(H / h) + 1;
    int *cell = malloc(sizeof(int) * n), *cs = calloc((size_t)GX * GY + 1, sizeof(int)), *cp = malloc(sizeof(int) * n);
    for (int i = 0; i < n; i++) {
        int cx = (int)((x[i] - x0) / h), cy = (int)((y[i] - y0) / h);
        cx = cx < GX ? cx : GX - 1; cy = cy < GY ? cy : GY - 1;
        cell[i] = cy * GX + cx; cs[cell[i] + 1]++;
    }
    for (long c = 0; c < (long)GX * GY; c++) cs[c + 1] += cs[c];
    int *fill = malloc(sizeof(int) * GX * GY);
    memcpy(fill, cs, sizeof(int) * GX * GY);
    for (int i = 0; i < n; i++) cp[fill[cell[i]]++] = i;
    int *at = malloc(sizeof(int) * ng), *lg = malloc(sizeof(int) * K);
    double *ld = malloc(sizeof(double) * K);
    for (int g = 0; g < ng; g++) at[g] = -1;
    for (int a = 0; a < n; a++) {
        if (!(a % 32) && tour_late()) break;
        const int ga = grp ? grp[a] : a, cx = cell[a] % GX, cy = cell[a] / GX;
        int c = 0;
        for (int r = 0; r < GX || r < GY; r++) {
            // Clip the perimeter to the grid. Once both vertical sides are outside, only the end rows remain.
            const int left = cx - r, right = cx + r, bot = cy - r, top = cy + r;
            const int sides = left >= 0 || right < GX;
            for (int gy = sides && bot < 0 ? 0 : bot; gy <= top && gy < GY; gy += sides ? 1 : 2 * r) {
                if (gy < 0) continue;
                const int full = gy == bot || gy == top;
                for (int gx = full && left < 0 ? 0 : left; gx <= right && gx < GX; gx += full ? 1 : 2 * r) {
                    if (gx < 0) continue;
                    for (int q = cs[gy * GX + gx]; q < cs[gy * GX + gx + 1]; q++) {
                        const int b = cp[q], gb = grp ? grp[b] : b;
                        if (gb != ga) near_put(gb, tour_dist(x, y, rm, a, b), K, &c, ld, lg, at);
                    }
                }
            }
            if (c == K) {   // every point beyond ring r is farther than r cells
                const double s = r * h - slack, bound = rm == 1 ? floor(s + 0.5) : rm == 2 ? ceil(s) : rm == 3 ? floor(s) : s;
                if (ld[K - 1] < bound) break;
            }
        }
        for (int j = 0; j < c; j++) {
            nn[(size_t)a * K + j] = lg[j];
            if (nd) nd[(size_t)a * K + j] = ld[j];
            at[lg[j]] = -1;
        }
    }
    free(cell); free(cs); free(cp); free(fill); free(at); free(lg); free(ld);
}

// The iterated local search, its state kept across calls (pfa_gtsp_ils_open): a current tour and its own best. An
// iteration takes k <= kmax clusters near a random one out, puts a random city of each back beside the chosen city of a
// random one of that city's nearest clusters, and descends only from the clusters it touched (a queue): the cities of three consecutive clusters by a shortest path
// between their fixed neighbours, a cluster taken out and put back at a place beside its cities' nearest clusters, and
// 2-opt by those clusters. Late acceptance over H lengths; a rejected tour is put back; after stall
// iterations without a lower own best, the own best kicked (kick clusters anywhere) is the current tour.
typedef struct {
    int m, n, rm, K, R, H, kmax, stall, kick, idle;
    double *x, *y;
    int *cs, *cv, *cl;
    int *cn;          // n x K: each city's nearest other clusters, nearest first
    double *cd;       // n x K: the distance to each, to its closest city (a lower bound on the distance to its chosen one)
    int *rn;          // m x R: each cluster's nearest clusters
    int *t, *pos, *sv, *bt, *q, *rem;
    unsigned char *inq, *out;
    int qh, qn;
    double cur, best, *hist;
    long it, work;
    uint64_t rng;
} Gils;

#define GI_D(i, j) tour_dist(G->x, G->y, G->rm, i, j)

// Positions in the descent are at most one turn outside the tour.
static inline int gi_wrap(int p, int m) { return p < 0 ? p + m : p >= m ? p - m : p; }
static inline int gi_at(const Gils *G, int p) { return G->t[gi_wrap(p, G->m)]; }
static void gi_push(Gils *G, int c) {
    if (G->inq[c]) return;
    G->inq[c] = 1; G->q[gi_wrap(G->qh + G->qn++, G->m)] = c;
}
static void gi_pos(Gils *G) { for (int p = 0; p < G->m; p++) G->pos[G->cl[G->t[p]]] = p; }

// cn, cd: each city's K nearest other clusters and their distances (pfa_near_groups); R <= K.
void *pfa_gtsp_ils_open(int m, int n, const double *x, const double *y, int rm, const int *cs, const int *cv, const int *cl,
                        int K, const int *cn, const double *cd, int R, int H, int kmax, int stall, int kick, const int *t0) {
    Gils *G = calloc(1, sizeof(Gils));
    G->m = m; G->n = n; G->rm = rm; G->K = K; G->R = R; G->H = H; G->kmax = kmax; G->stall = stall; G->kick = kick;
    G->x = malloc(sizeof(double) * n); memcpy(G->x, x, sizeof(double) * n);
    G->y = malloc(sizeof(double) * n); memcpy(G->y, y, sizeof(double) * n);
    G->cs = malloc(sizeof(int) * (m + 1)); memcpy(G->cs, cs, sizeof(int) * (m + 1));
    G->cv = malloc(sizeof(int) * n); memcpy(G->cv, cv, sizeof(int) * n);
    G->cl = malloc(sizeof(int) * n); memcpy(G->cl, cl, sizeof(int) * n);
    G->cn = malloc(sizeof(int) * (size_t)n * K); memcpy(G->cn, cn, sizeof(int) * (size_t)n * K);
    G->cd = malloc(sizeof(double) * (size_t)n * K); memcpy(G->cd, cd, sizeof(double) * (size_t)n * K);
    G->rn = malloc(sizeof(int) * (size_t)m * R);   // a cluster's nearest: the nearest over its cities' lists (exact for R <= K)
    int *at = malloc(sizeof(int) * m);
    double *ld = malloc(sizeof(double) * R);
    for (int c = 0; c < m; c++) at[c] = -1;
    for (int c = 0; c < m; c++) {
        int nl = 0, *lg = G->rn + (size_t)c * R;
        for (int k = cs[c]; k < cs[c + 1]; k++)
            for (int j = 0; j < K; j++) near_put(G->cn[(size_t)cv[k] * K + j], G->cd[(size_t)cv[k] * K + j], R, &nl, ld, lg, at);
        for (int j = 0; j < nl; j++) at[lg[j]] = -1;
    }
    free(at); free(ld);
    G->t = malloc(sizeof(int) * m); memcpy(G->t, t0, sizeof(int) * m);
    G->pos = malloc(sizeof(int) * m); G->sv = malloc(sizeof(int) * m); G->bt = malloc(sizeof(int) * m);
    G->q = malloc(sizeof(int) * m); G->rem = malloc(sizeof(int) * m);
    G->inq = calloc(m, 1); G->out = calloc(m, 1);
    G->hist = malloc(sizeof(double) * H);
    gi_pos(G);
    G->cur = G->best = gtsp_len(m, G->x, G->y, rm, G->t);
    memcpy(G->bt, G->t, sizeof(int) * m);
    for (int h = 0; h < H; h++) G->hist[h] = G->cur;
    return G;
}

void pfa_gtsp_ils_close(void *h) {
    Gils *G = h;
    free(G->x); free(G->y); free(G->cs); free(G->cv); free(G->cl); free(G->rn); free(G->cn); free(G->cd);
    free(G->t); free(G->pos); free(G->sv); free(G->bt); free(G->q); free(G->rem); free(G->inq); free(G->out); free(G->hist);
    free(G);
}

// Reverse the tour from position i forward to position j (cyclic), or the rest of it when that is shorter.
static void gi_reverse(Gils *G, int i, int j) {
    const int m = G->m;
    int len = gi_wrap(j - i, m) + 1;
    if (2 * len > m) { int a = gi_wrap(j + 1, m); j = gi_wrap(i - 1, m); i = a; len = m - len; }
    for (int s = 0; s < len / 2; s++) {
        int a = gi_wrap(i + s, m), b = gi_wrap(j - s, m), ta = G->t[a];
        G->t[a] = G->t[b]; G->t[b] = ta;
        G->pos[G->cl[G->t[a]]] = a; G->pos[G->cl[G->t[b]]] = b;
    }
    G->work += len;
}

// The cities of the clusters at positions p .. p + 2 by a shortest path from position p - 1's city to p + 3's.
static double gi_window(Gils *G, int p) {
    const int m = G->m, *cs = G->cs, *cv = G->cv;
    const int s = gi_at(G, p - 1), e = gi_at(G, p + 3), c0 = G->cl[gi_at(G, p)], c1 = G->cl[gi_at(G, p + 1)], c2 = G->cl[gi_at(G, p + 2)];
    if ((long)(cs[c0 + 1] - cs[c0]) * (cs[c1 + 1] - cs[c1]) * (cs[c2 + 1] - cs[c2]) > 4096) return 0.0;
    double old = GI_D(s, gi_at(G, p)) + GI_D(gi_at(G, p), gi_at(G, p + 1)) + GI_D(gi_at(G, p + 1), gi_at(G, p + 2)) + GI_D(gi_at(G, p + 2), e);
    double bv = old; int b0 = -1, b1 = -1, b2 = -1;
    for (int k2 = cs[c2]; k2 < cs[c2 + 1]; k2++) {
        const int w2 = cv[k2]; const double tail = GI_D(w2, e);
        for (int k1 = cs[c1]; k1 < cs[c1 + 1]; k1++) {
            const int w1 = cv[k1]; const double mid = GI_D(w1, w2) + tail;
            if (mid >= bv) continue;
            for (int k0 = cs[c0]; k0 < cs[c0 + 1]; k0++) {
                const int w0 = cv[k0]; const double v = GI_D(s, w0) + GI_D(w0, w1) + mid;
                if (v < bv - 1e-9) { bv = v; b0 = w0; b1 = w1; b2 = w2; }
            }
        }
    }
    G->work += (long)(cs[c0 + 1] - cs[c0]) * (cs[c1 + 1] - cs[c1]) * (cs[c2 + 1] - cs[c2]);
    if (b0 < 0) return 0.0;
    int *w = (int[]){b0, b1, b2};
    for (int r = 0; r < 3; r++) {
        int pp = gi_wrap(p + r, m);
        if (G->t[pp] != w[r]) { G->t[pp] = w[r]; gi_push(G, G->cl[w[r]]); }
    }
    gi_push(G, G->cl[s]); gi_push(G, G->cl[e]);
    return bv - old;
}

// Cluster c out and back in: beside the chosen city of one of its cities' nearest clusters, or at its own place with
// another city. Returns the change (0 when no place shortens the tour).
static double gi_reinsert(Gils *G, int c) {
    const int m = G->m, K = G->K, *cs = G->cs, *cv = G->cv;
    const int p = G->pos[c], v = G->t[p], a = gi_at(G, p - 1), b = gi_at(G, p + 1);
    const double ab = GI_D(a, b), gain = GI_D(a, v) + GI_D(v, b) - ab;
    double best = gain - 1e-9; int bw = -1, bq = -1;   // bq: the new place is after the city at position bq (a: own place)
    for (int k = cs[c]; k < cs[c + 1]; k++) {
        const int w = cv[k];
        if (w != v) { double d = GI_D(a, w) + GI_D(w, b) - ab; if (d < best) { best = d; bw = w; bq = gi_wrap(p - 1, m); } }
        const int *L = G->cn + (size_t)w * K; const double *Ld = G->cd + (size_t)w * K;
        for (int j = 0; j < K; j++) {
            if (Ld[j] >= best) break;
            const int qd = G->pos[L[j]], u = G->t[qd];
            if (qd == p) continue;
            const double wu = GI_D(w, u);
            for (int side = 0; side < 2; side++) {   // the edge (u, next) or (prev, u), with v out of the tour
                int qa = gi_wrap(qd - side, m), qb = gi_wrap(qa + 1, m);
                if (qb == p) qb = gi_wrap(qb + 1, m);
                if (qa == p) continue;
                const int ua = G->t[qa], ub = G->t[qb];
                const double d = wu + GI_D(w, side ? ua : ub) - GI_D(ua, ub);
                if (d < best) { best = d; bw = w; bq = qa; }
            }
            G->work += 2;
        }
    }
    if (bw < 0) return 0.0;
    // remove position p, insert bw after the city at bq
    int at = bq;
    if (bq == gi_wrap(p - 1, m)) { G->t[p] = bw; at = p; }
    else if (gi_wrap(bq - p, m) < gi_wrap(p - bq, m)) {   // bq ahead of p: shift p + 1 .. bq back by one
        for (int s = p; s != bq; s = gi_wrap(s + 1, m)) { int nx = gi_wrap(s + 1, m); G->t[s] = G->t[nx]; G->pos[G->cl[G->t[s]]] = s; G->work++; }
        G->t[bq] = bw;
        at = bq;
    } else {   // bq behind p: shift bq + 1 .. p - 1 forward by one
        at = gi_wrap(bq + 1, m);
        for (int s = p; s != at; s = gi_wrap(s - 1, m)) { int pr = gi_wrap(s - 1, m); G->t[s] = G->t[pr]; G->pos[G->cl[G->t[s]]] = s; G->work++; }
        G->t[at] = bw;
    }
    G->pos[c] = at;
    gi_push(G, c); gi_push(G, G->cl[a]); gi_push(G, G->cl[b]);
    gi_push(G, G->cl[gi_at(G, at - 1)]); gi_push(G, G->cl[gi_at(G, at + 1)]);
    return best - gain;
}

// 2-opt from cluster c's city by its nearest clusters, both directions; the first that shortens the tour is made.
static double gi_two_opt(Gils *G, int c) {
    const int m = G->m, K = G->K;
    const int p = G->pos[c], a = G->t[p];
    const int *L = G->cn + (size_t)a * K; const double *Ld = G->cd + (size_t)a * K;
    for (int dir = 0; dir < 2; dir++) {
        const int b = dir ? gi_at(G, p - 1) : gi_at(G, p + 1);
        const double ab = GI_D(a, b);
        for (int j = 0; j < K; j++) {
            if (Ld[j] >= ab) break;
            const int qc = G->pos[L[j]], cc = G->t[qc], dd = dir ? gi_at(G, qc - 1) : gi_at(G, qc + 1);
            G->work++;
            if (cc == b || dd == a) continue;
            const double delta = GI_D(a, cc) + GI_D(b, dd) - ab - GI_D(cc, dd);
            if (delta < -1e-9) {
                if (dir == 0) gi_reverse(G, gi_wrap(p + 1, m), qc);      // a b ... c d -> a c ... b d
                else gi_reverse(G, qc, gi_wrap(p - 1, m));               // d c ... b a -> d b ... c a
                gi_push(G, c); gi_push(G, G->cl[b]); gi_push(G, G->cl[cc]); gi_push(G, G->cl[dd]);
                return delta;
            }
        }
    }
    return 0.0;
}

static double gi_descend(Gils *G) {
    double change = 0.0;
    long tick = G->work + (1L << 16);
    while (G->qn > 0) {
        if (tour_cpu_end && G->work >= tick) {
            if (tour_late()) break;
            tick = G->work + (1L << 16);
        }
        const int c = G->q[G->qh]; G->qh = gi_wrap(G->qh + 1, G->m); G->qn--; G->inq[c] = 0;
        double d;
        if (G->m >= 5 && (d = gi_window(G, gi_wrap(G->pos[c] - 1, G->m))) < 0) { change += d; continue; }
        if ((d = gi_reinsert(G, c)) < 0) { change += d; continue; }
        if (G->m >= 4 && (d = gi_two_opt(G, c)) < 0) { change += d; continue; }
    }
    return change;
}

// k clusters out (near: c0, a random one, and others among its nearest; else any), each back beside a near candidate;
// then the descent from the clusters touched.
static void gi_perturb(Gils *G, int k, int near) {
    const int m = G->m;
    int nk = 0;
    if (k > m - 2) k = m - 2;
    const int c0 = rng_below(&G->rng, m);
    G->rem[nk++] = c0; G->out[c0] = 1;
    for (int tries = 0; nk < k && tries < 8 * k; tries++) {
        const int c = near ? G->rn[(size_t)c0 * G->R + rng_below(&G->rng, G->R)] : rng_below(&G->rng, m);
        if (!G->out[c]) { G->out[c] = 1; G->rem[nk++] = c; }
    }
    int mm = 0;
    for (int p = 0; p < m; p++) if (!G->out[G->cl[G->t[p]]]) G->t[mm++] = G->t[p];
    rng_shuffle(&G->rng, G->rem, nk);
    for (int r = 0; r < nk; r++) {   // a random city of each beside the city of one of its nearest clusters in the tour
        const int c = G->rem[r];
        const int bw = G->cv[G->cs[c] + rng_below(&G->rng, G->cs[c + 1] - G->cs[c])];
        const int *L = G->cn + (size_t)bw * G->K;
        int j = rng_below(&G->rng, G->K), u = -1, bj;
        for (int s = 0; s < G->K && u < 0; s++) { const int d = L[(j + s) % G->K]; if (!G->out[d]) u = d; }
        if (u < 0) u = G->cl[G->t[rng_below(&G->rng, mm)]];
        for (bj = 0; G->cl[G->t[bj]] != u; bj++) {}
        if (rng_below(&G->rng, 2)) bj = (bj - 1 + mm) % mm;
        G->work += mm;
        G->out[c] = 0;
        memmove(G->t + bj + 2, G->t + bj + 1, sizeof(int) * (mm - bj - 1));
        G->t[bj + 1] = bw; mm++;
    }
    gi_pos(G);
    for (int r = 0; r < nk; r++) {
        const int c = G->rem[r], p = G->pos[c];
        gi_push(G, c); gi_push(G, G->cl[gi_at(G, p - 1)]); gi_push(G, G->cl[gi_at(G, p + 1)]);
    }
    gi_descend(G);
}

// iters iterations from the kept state. best: in, the run's best (taken as the current tour when shorter than the
// own best); out, the own best. Returns the own best's length; work: distances read, added to. Ends early once the
// process CPU passes cpu_end (> 0).
double pfa_gtsp_ils(void *h, int iters, uint64_t seed, int *best, double best_len, long *work, double cpu_end) {
    Gils *G = h;
    const int m = G->m;
    G->rng ^= seed | 1;
    if (best_len < G->best - 1e-9) {
        memcpy(G->t, best, sizeof(int) * m); memcpy(G->bt, best, sizeof(int) * m);
        G->cur = G->best = best_len; gi_pos(G);
    }
    const long w0 = G->work;
    long tick = w0;
    for (int i = 0; i < iters; i++) {
        if (cpu_end > 0 && G->work >= tick) {   // the process CPU read every 2^16 work and after a cluster optimisation
            tick = G->work + (1L << 16);
            if (cpu_now() >= cpu_end) break;
        }
        if (G->stall && G->idle >= G->stall) {   // a stall: the own best kicked by G->kick clusters anywhere, the history reset
            memcpy(G->t, G->bt, sizeof(int) * m); gi_pos(G);
            gi_perturb(G, G->kick, 0);
            G->cur = gtsp_len(m, G->x, G->y, G->rm, G->t);
            for (int h = 0; h < G->H; h++) G->hist[h] = G->cur;
            G->idle = 0;
        }
        memcpy(G->sv, G->t, sizeof(int) * m);
        const double old = G->cur;
        gi_perturb(G, 1 + rng_below(&G->rng, G->kmax), 1);
        double L = gtsp_len(m, G->x, G->y, G->rm, G->t);
        G->work += m;
        if (L < G->best - 1e-9) {   // a new own best: the cities of every cluster by the shortest cycle in its order
            L = pfa_gtsp_co(m, G->x, G->y, G->rm, G->cs, G->cv, G->cl, G->t);
            gi_pos(G);
            G->best = L; memcpy(G->bt, G->t, sizeof(int) * m); G->idle = -1;
            tick = G->work;
        }
        G->idle++;
        const int hv = (int)(G->it++ % G->H);
        if (L <= G->hist[hv] || L <= old) G->cur = L;
        else { memcpy(G->t, G->sv, sizeof(int) * m); gi_pos(G); }
        G->hist[hv] = G->cur;
    }
    *work += G->work - w0;
    memcpy(best, G->bt, sizeof(int) * m);
    return G->best;
}
