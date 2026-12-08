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
// shortens the tour. Returns the length; work: places priced, added to.
double pfa_gtsp_insert(int m, const double *x, const double *y, int rm, const int *cs, const int *cv, const int *cl, int *t,
                       long *work) {
    int *r = malloc(sizeof(int) * m);
    double L = gtsp_len(m, x, y, rm, t);
    for (int improved = 1; improved;) {
        improved = 0;
        for (int i = 0; i < m; i++) {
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
