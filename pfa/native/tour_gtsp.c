// Generalized tours (included by pfa.c): n cities in m clusters, a tour through one city of each cluster. The tour is
// the city at each of its m positions; cl: each city's cluster; cs, cv: each cluster's cities (cv[cs[c] .. cs[c + 1])).
// Distances as for tours (tour_dist: coordinates with TSPLIB's rounding, or a matrix).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define GD(i, j) tour_dist(x, y, rm, i, j)

// The cluster optimisation: for the clusters in the tour's order, the city of each that makes the shortest cycle, by
// a shortest path over the clusters from each city of the smallest one. t: in, the tour; out, its cities replaced.
// Returns the length.
double pfa_gtsp_co(int m, const double *x, const double *y, int rm, const int *cs, const int *cv, const int *cl, int *t) {
    int *order = malloc(sizeof(int) * m), s0 = 0;
    for (int p = 0; p < m; p++) { order[p] = cl[t[p]]; }
    for (int p = 1; p < m; p++) if (cs[order[p] + 1] - cs[order[p]] < cs[order[s0] + 1] - cs[order[s0]]) s0 = p;
    int *ord = malloc(sizeof(int) * m);
    for (int p = 0; p < m; p++) ord[p] = order[(s0 + p) % m];
    int nmax = 0;
    for (int c = 0; c < m; c++) if (cs[c + 1] - cs[c] > nmax) nmax = cs[c + 1] - cs[c];
    double *f = malloc(sizeof(double) * nmax), *g = malloc(sizeof(double) * nmax);
    int *par = malloc(sizeof(int) * (size_t)m * nmax);   // par[p * nmax + k]: the index in cluster ord[p - 1] before ord[p]'s k-th city
    double best = INFINITY;
    int *bt = malloc(sizeof(int) * m);
    const int c0 = ord[0];
    for (int a = cs[c0]; a < cs[c0 + 1]; a++) {
        const int s = cv[a];
        int n1 = cs[ord[1] + 1] - cs[ord[1]];
        for (int k = 0; k < n1; k++) { f[k] = GD(s, cv[cs[ord[1]] + k]); par[1 * nmax + k] = 0; }
        for (int p = 2; p < m; p++) {
            const int cp = ord[p - 1], cc = ord[p], np = cs[cp + 1] - cs[cp], nc = cs[cc + 1] - cs[cc];
            for (int k = 0; k < nc; k++) {
                const int w = cv[cs[cc] + k];
                double bv = INFINITY; int bk = 0;
                for (int j = 0; j < np; j++) { double v = f[j] + GD(cv[cs[cp] + j], w); if (v < bv) { bv = v; bk = j; } }
                g[k] = bv; par[(size_t)p * nmax + k] = bk;
            }
            memcpy(f, g, sizeof(double) * nc);
        }
        const int cl_ = ord[m - 1], nl = cs[cl_ + 1] - cs[cl_];
        double bv = INFINITY; int bk = 0;
        for (int j = 0; j < nl; j++) { double v = f[j] + GD(cv[cs[cl_] + j], s); if (v < bv) { bv = v; bk = j; } }
        if (bv < best) {
            best = bv;
            bt[0] = s;
            for (int p = m - 1; p >= 1; p--) { bt[p] = cv[cs[ord[p]] + bk]; bk = par[(size_t)p * nmax + bk]; }
        }
    }
    memcpy(t, bt, sizeof(int) * m);
    free(order); free(ord); free(f); free(g); free(par); free(bt);
    return best;
}

static double gtsp_len(int m, const double *x, const double *y, int rm, const int *t) {
    double L = 0.0;
    for (int p = 0; p < m; p++) L += GD(t[p], t[p + 1 == m ? 0 : p + 1]);
    return L;
}

// The best place for cluster c in tour t of mm positions (c not on it): the edge (t[j], t[j + 1]) and city w of least
// added length.
static double gtsp_place(int mm, const double *x, const double *y, int rm, const int *cs, const int *cv, int c, const int *t,
                         int *bj, int *bw) {
    double best = INFINITY;
    for (int j = 0; j < mm; j++) {
        const int a = t[j], b = t[j + 1 == mm ? 0 : j + 1];
        const double ab = GD(a, b);
        for (int k = cs[c]; k < cs[c + 1]; k++) {
            const int w = cv[k];
            const double d = GD(a, w) + GD(w, b) - ab;
            if (d < best) { best = d; *bj = j; *bw = w; }
        }
    }
    return best;
}

// The insertion descent: each cluster in turn taken out and put back at its best place with its best city, while that
// shortens the tour, or until the process CPU passes cpu_end (> 0; read every 2^16 places). Returns the length; work:
// places priced, added to.
double pfa_gtsp_insert(int m, const double *x, const double *y, int rm, const int *cs, const int *cv, const int *cl, int *t,
                       long *work, double cpu_end) {
    int *r = malloc(sizeof(int) * m), late = 0;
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
            const double gain = GD(p, v) + GD(v, s) - GD(p, s);
            const int mm = m - 1;
            for (int k = 0; k < mm; k++) r[k] = t[(i + 1 + k) % m];   // the tour without v, from s
            int bj = 0, bw = v;
            const double add = gtsp_place(mm, x, y, rm, cs, cv, cl[v], r, &bj, &bw);
            *work += (long)mm * (cs[cl[v] + 1] - cs[cl[v]]);
            if (add < gain - 1e-9) {
                L += add - gain;
                int z = 0;   // the new tour: r[0 .. bj], bw, r[bj + 1 ..]
                for (int k = 0; k <= bj; k++) t[z++] = r[k];
                t[z++] = bw;
                for (int k = bj + 1; k < mm; k++) t[z++] = r[k];
                improved = 1;
            }
        }
    }
    free(r);
    return L;
}

// A kick: k clusters drawn at random taken out of t, then put back one by one in random order at their best places.
// Returns the length.
double pfa_gtsp_kick(int m, const double *x, const double *y, int rm, const int *cs, const int *cv, const int *cl, int *t,
                     int k, uint64_t seed) {
    uint64_t rng = seed | 1;
    unsigned char *out = calloc(m, 1);
    int *cs_out = malloc(sizeof(int) * k), nk = 0;
    while (nk < k) {
        const int p = rng_below(&rng, m);
        if (!out[p]) { out[p] = 1; cs_out[nk++] = cl[t[p]]; }
    }
    int mm = 0;
    for (int p = 0; p < m; p++) if (!out[p]) t[mm++] = t[p];
    for (int q = 0; q < k; q++) {
        int bj = 0, bw = cv[cs[cs_out[q]]];
        gtsp_place(mm, x, y, rm, cs, cv, cs_out[q], t, &bj, &bw);
        memmove(t + bj + 2, t + bj + 1, sizeof(int) * (mm - bj - 1));
        t[bj + 1] = bw; mm++;
    }
    free(out); free(cs_out);
    return gtsp_len(m, x, y, rm, t);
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

static inline int gi_at(const Gils *G, int p) { p %= G->m; return G->t[p < 0 ? p + G->m : p]; }
static void gi_push(Gils *G, int c) {
    if (G->inq[c]) return;
    G->inq[c] = 1; G->q[(G->qh + G->qn++) % G->m] = c;
}
static void gi_pos(Gils *G) { for (int p = 0; p < G->m; p++) G->pos[G->cl[G->t[p]]] = p; }

void *pfa_gtsp_ils_open(int m, int n, const double *x, const double *y, int rm, const int *cs, const int *cv, const int *cl,
                        int K, int R, const int *rn, int H, int kmax, int stall, int kick, const int *t0) {
    Gils *G = calloc(1, sizeof(Gils));
    G->m = m; G->n = n; G->rm = rm; G->K = K = K < m - 1 ? K : m - 1; G->R = R; G->H = H; G->kmax = kmax; G->stall = stall; G->kick = kick;
    G->x = malloc(sizeof(double) * n); memcpy(G->x, x, sizeof(double) * n);
    G->y = malloc(sizeof(double) * n); memcpy(G->y, y, sizeof(double) * n);
    G->cs = malloc(sizeof(int) * (m + 1)); memcpy(G->cs, cs, sizeof(int) * (m + 1));
    G->cv = malloc(sizeof(int) * n); memcpy(G->cv, cv, sizeof(int) * n);
    G->cl = malloc(sizeof(int) * n); memcpy(G->cl, cl, sizeof(int) * n);
    G->rn = malloc(sizeof(int) * (size_t)m * R); memcpy(G->rn, rn, sizeof(int) * (size_t)m * R);
    G->cn = malloc(sizeof(int) * (size_t)n * K); G->cd = malloc(sizeof(double) * (size_t)n * K);
    double *dc = malloc(sizeof(double) * m);
    for (int a = 0; a < n; a++) {   // the K nearest other clusters of city a, by insertion into a sorted list
        for (int c = 0; c < m; c++) dc[c] = INFINITY;
        for (int b = 0; b < n; b++) { double d = GI_D(a, b); if (d < dc[cl[b]]) dc[cl[b]] = d; }
        int *L = G->cn + (size_t)a * K; double *Ld = G->cd + (size_t)a * K; int nl = 0;
        for (int c = 0; c < m; c++) {
            if (c == cl[a]) continue;
            if (nl == K && dc[c] >= Ld[K - 1]) continue;
            int j = nl < K ? nl++ : K - 1;
            while (j > 0 && Ld[j - 1] > dc[c]) { L[j] = L[j - 1]; Ld[j] = Ld[j - 1]; j--; }
            L[j] = c; Ld[j] = dc[c];
        }
    }
    free(dc);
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
    int len = ((j - i) % m + m) % m + 1;
    if (2 * len > m) { int a = (j + 1) % m; j = (i - 1 + m) % m; i = a; len = m - len; }
    for (int s = 0; s < len / 2; s++) {
        int a = (i + s) % m, b = ((j - s) % m + m) % m, ta = G->t[a];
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
        int pp = ((p + r) % m + m) % m;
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
        if (w != v) { double d = GI_D(a, w) + GI_D(w, b) - ab; if (d < best) { best = d; bw = w; bq = (p - 1 + m) % m; } }
        const int *L = G->cn + (size_t)w * K; const double *Ld = G->cd + (size_t)w * K;
        for (int j = 0; j < K; j++) {
            if (Ld[j] >= best) break;
            const int qd = G->pos[L[j]], u = G->t[qd];
            if (qd == p) continue;
            const double wu = GI_D(w, u);
            for (int side = 0; side < 2; side++) {   // the edge (u, next) or (prev, u), with v out of the tour
                int qa = side ? (qd - 1 + m) % m : qd, qb = (qa + 1) % m;
                if (qb == p) qb = (qb + 1) % m;
                if (qa == p) continue;
                const int ua = G->t[qa], ub = G->t[qb];
                const double d = GI_D(ua, w) + GI_D(w, ub) - GI_D(ua, ub);
                if (d < best) { best = d; bw = w; bq = qa; }
            }
            G->work += 2;
        }
    }
    if (bw < 0) return 0.0;
    // remove position p, insert bw after the city at bq
    int at = bq;
    if (bq == (p - 1 + m) % m) { G->t[p] = bw; at = p; }
    else if (((bq - p + m) % m) < ((p - bq + m) % m)) {   // bq ahead of p: shift p + 1 .. bq back by one
        for (int s = p; s != bq; s = (s + 1) % m) { int nx = (s + 1) % m; G->t[s] = G->t[nx]; G->pos[G->cl[G->t[s]]] = s; G->work++; }
        G->t[bq] = bw;
        at = bq;
    } else {   // bq behind p: shift bq + 1 .. p - 1 forward by one
        for (int s = p; s != (bq + 1) % m; s = (s - 1 + m) % m) { int pr = (s - 1 + m) % m; G->t[s] = G->t[pr]; G->pos[G->cl[G->t[s]]] = s; G->work++; }
        at = (bq + 1) % m;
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
                if (dir == 0) gi_reverse(G, (p + 1) % m, qc);      // a b ... c d -> a c ... b d
                else gi_reverse(G, qc, (p - 1 + m) % m);           // d c ... b a -> d b ... c a
                gi_push(G, c); gi_push(G, G->cl[b]); gi_push(G, G->cl[cc]); gi_push(G, G->cl[dd]);
                return delta;
            }
        }
    }
    return 0.0;
}

static double gi_descend(Gils *G) {
    double change = 0.0;
    while (G->qn > 0) {
        const int c = G->q[G->qh]; G->qh = (G->qh + 1) % G->m; G->qn--; G->inq[c] = 0;
        double d;
        if (G->m >= 5 && (d = gi_window(G, (G->pos[c] - 1 + G->m) % G->m)) < 0) { change += d; continue; }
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
// own best); out, the own best. Returns the own best's length; work: distances read, added to.
double pfa_gtsp_ils(void *h, int iters, uint64_t seed, int *best, double best_len, long *work) {
    Gils *G = h;
    const int m = G->m;
    G->rng ^= seed | 1;
    if (best_len < G->best - 1e-9) {
        memcpy(G->t, best, sizeof(int) * m); memcpy(G->bt, best, sizeof(int) * m);
        G->cur = G->best = best_len; gi_pos(G);
    }
    const long w0 = G->work;
    for (int i = 0; i < iters; i++) {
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
