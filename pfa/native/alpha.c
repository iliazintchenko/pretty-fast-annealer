// Candidate edges of a tour problem by alpha-nearness (included by pfa.c). The candidate list is the move set: an
// edge on no city's list never enters the tour, so the list is the problem's coupling graph as the kernel sees it.
// The K nearest cities miss the long edges an optimal tour has to use; the K alpha-nearest nearly never do.
//
// Held and Karp's relaxation: a 1-tree is a spanning tree over all cities but one plus that city's two cheapest
// edges; every tour is a 1-tree, so the minimum 1-tree is a lower bound on the tour, and the bound stays valid under
// a penalty pi_i added to every edge at city i (all tours change by the same 2 sum pi). Subgradient ascent on pi
// pushes every city's degree in the tree towards 2, where the tree is nearly a tour. The alpha of an edge is the
// increase of the minimum 1-tree's length when the edge is forced in: 0 for its edges, and otherwise the edge's
// penalised length minus the longest edge on the tree path between its ends (Helsgaun 2000). The K edges of
// smallest alpha at each city are its candidates.
//
// Costs O(n^2) per ascent iteration, of at most a hundred, and O(n) memory: a distance is computed where it is read,
// and the tree path maxima are walked from one city at a time. nn_out: n x K candidate cities; pi_out: the penalties;
// the bound reached is returned.
// THE RESCUE: when no step after the first raises the bound (on clustered cities the first step, sized from a
// nearest-neighbour tour 40-55 % above the bound, overshoots so far that none comes back: tour/r80/READ_aipi70), the ascent
// is run again from pi = 0 with the penalties returned to the best whenever lambda halves. Where any later step raised the
// bound the ascent is as before, bit for bit: there, restoring loses bound (tour/r80/READ_asc71_dry).
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define ALPHA_D(i, j) ((float)tour_dist(x, y, round_mode, i, j))   // a distance, as a float
#ifndef ALPHA_STEPS
#define ALPHA_STEPS 100   // the ascent's iterations at most (a build flag only so a control can set 0)
#endif

// Prim over the cities but s from (s + 1) % n, then s's two cheapest edges. order: the insertion order of the n - 1
// cities; parent[u] and key[u], its tree edge and that edge's penalised length; deg: the 1-tree degrees. Returns the
// 1-tree's penalised length.
static double alpha_tree(int n, const double *x, const double *y, int round_mode, const double *pi, int s, int *parent,
                         int *order, double *key, int *deg, unsigned char *in, float *row) {
    const int r = (s + 1) % n;
    for (int j = 0; j < n; j++) { key[j] = INFINITY; in[j] = 0; deg[j] = 0; parent[j] = -1; }
    key[r] = 0.0;
    double L = 0.0;
    for (int it = 0, u = r; it < n - 1; it++) {
        in[u] = 1; order[it] = u;
        if (parent[u] >= 0) { deg[u]++; deg[parent[u]]++; L += key[u]; }
        int next = -1;
        for (int j = 0; j < n; j++) row[j] = (float)tour_dist(x, y, round_mode, u, j);   // u's distances, one loop to vectorize
        for (int j = 0; j < n; j++) {   // keys lowered from u; the next city, the first of least key
            if (j == s || in[j]) continue;
            double w = row[j] + pi[u] + pi[j];
            if (w < key[j]) { key[j] = w; parent[j] = u; }
            if (next < 0 || key[j] < key[next]) next = j;
        }
        u = next;
    }
    int j1 = -1, j2 = -1;
    for (int j = 0; j < n; j++) {
        if (j == s) continue;
        double w = ALPHA_D(s, j) + pi[s] + pi[j];
        if (j1 < 0 || w < ALPHA_D(s, j1) + pi[s] + pi[j1]) { j2 = j1; j1 = j; }
        else if (j2 < 0 || w < ALPHA_D(s, j2) + pi[s] + pi[j2]) j2 = j;
    }
    deg[s] = 2; deg[j1]++; deg[j2]++;
    return L + ALPHA_D(s, j1) + pi[s] + pi[j1] + ALPHA_D(s, j2) + pi[s] + pi[j2];
}

double pfa_tour_alpha(int n, const double *x, const double *y, int round_mode, int K, int *nn_out, double *pi_out) {
    double *pi = calloc(n, sizeof(double)), *pi_best = calloc(n, sizeof(double)), *vprev = calloc(n, sizeof(double));
    double *key = malloc(sizeof(double) * n);
    int *parent = malloc(sizeof(int) * n), *order = malloc(sizeof(int) * n), *deg = malloc(sizeof(int) * n);
    unsigned char *in = malloc(n);
    float *row = malloc(sizeof(float) * n), *B = malloc(sizeof(float) * n);   // a distance row; tree path maxima
    // an upper bound for the step sizes: the nearest-neighbour tour from city 0
    double UB = 0.0;
    {
        memset(in, 0, n);
        int u = 0; in[0] = 1;
        for (int it = 1; it < n; it++) {
            int v = -1;
            for (int j = 0; j < n; j++) if (!in[j] && (v < 0 || ALPHA_D(u, j) < ALPHA_D(u, v))) v = j;
            UB += ALPHA_D(u, v); in[v] = 1; u = v;
        }
        UB += ALPHA_D(u, 0);
    }
    const int s = 0;
    double Wbest = -INFINITY, lambda = 2.0;
    int noimp = 0, later = 0;   // later: a step after the first raised the bound
    for (int it = 0; it < ALPHA_STEPS; it++) {   // Polyak steps on the subgradient deg - 2, with Helsgaun's 0.7 / 0.3 momentum
        double L = alpha_tree(n, x, y, round_mode, pi, s, parent, order, key, deg, in, row), sum = 0.0, norm = 0.0;
        for (int i = 0; i < n; i++) { sum += pi[i]; norm += (double)(deg[i] - 2) * (deg[i] - 2); }
        double W = L - 2.0 * sum;
        if (W > Wbest) { Wbest = W; memcpy(pi_best, pi, sizeof(double) * n); noimp = 0; if (it > 0) later = 1; }
        else if (++noimp >= 5) { lambda *= 0.5; noimp = 0; }
        if (norm == 0.0 || lambda < 1e-3 || UB <= W) break;
        double t = lambda * (UB - W) / norm;
        for (int i = 0; i < n; i++) { double v = deg[i] - 2; pi[i] += t * (0.7 * v + 0.3 * vprev[i]); vprev[i] = v; }
    }
    if (!later) {   // THE RESCUE: no step after the first raised the bound (tour/r80/READ_aipi70, READ_asc71_dry)
        // the ascent again from pi = 0, and whenever lambda halves the penalties go back to the best and the momentum to 0;
        // everywhere a later step was kept above, nothing here runs and every output is the old one bit for bit
        memset(pi, 0, sizeof(double) * n); memset(pi_best, 0, sizeof(double) * n); memset(vprev, 0, sizeof(double) * n);
        Wbest = -INFINITY; lambda = 2.0; noimp = 0;
        for (int it = 0; it < ALPHA_STEPS; it++) {
            double L = alpha_tree(n, x, y, round_mode, pi, s, parent, order, key, deg, in, row), sum = 0.0, norm = 0.0;
            for (int i = 0; i < n; i++) { sum += pi[i]; norm += (double)(deg[i] - 2) * (deg[i] - 2); }
            double W = L - 2.0 * sum;
            int halved = 0;
            if (W > Wbest) { Wbest = W; memcpy(pi_best, pi, sizeof(double) * n); noimp = 0; }
            else if (++noimp >= 5) { lambda *= 0.5; noimp = 0; halved = 1; }
            if (norm == 0.0 || lambda < 1e-3 || UB <= W) break;
            if (halved) { memcpy(pi, pi_best, sizeof(double) * n); memset(vprev, 0, sizeof(double) * n); continue; }
            double t = lambda * (UB - W) / norm;
            for (int i = 0; i < n; i++) { double v = deg[i] - 2; pi[i] += t * (0.7 * v + 0.3 * vprev[i]); vprev[i] = v; }
        }
    }
    alpha_tree(n, x, y, round_mode, pi_best, s, parent, order, key, deg, in, row);
    // the tree's children (cs, ct), for the walks below; a tree edge's length is its child's key, as a float
    int *cs = calloc(n + 1, sizeof(int)), *ct = malloc(sizeof(int) * n), *stk = malloc(sizeof(int) * n);
    int *from = malloc(sizeof(int) * n);
    for (int u = 0; u < n; u++) if (parent[u] >= 0) cs[parent[u] + 1]++;
    for (int u = 0; u < n; u++) { cs[u + 1] += cs[u]; from[u] = cs[u]; }
    for (int u = 0; u < n; u++) if (parent[u] >= 0) ct[from[parent[u]]++] = u;
    double d2s = INFINITY, d1s = INFINITY;   // s's two cheapest penalised edges: an edge at s costs its excess over the second
    for (int j = 1; j < n; j++) {
        double w = ALPHA_D(s, j) + pi_best[s] + pi_best[j];
        if (w < d1s) { d2s = d1s; d1s = w; } else if (w < d2s) d2s = w;
    }
    double *ba = malloc(sizeof(double) * K), *bd = malloc(sizeof(double) * K);
    for (int i = 0; i < n; i++) {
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
            if (cnt == K && (a > ba[K - 1] || (a == ba[K - 1] && d >= bd[K - 1]))) continue;
            int q = cnt < K ? cnt++ : K - 1;
            while (q > 0 && (a < ba[q - 1] || (a == ba[q - 1] && d < bd[q - 1]))) { ba[q] = ba[q - 1]; bd[q] = bd[q - 1]; bj[q] = bj[q - 1]; q--; }
            ba[q] = a; bd[q] = d; bj[q] = j;
        }
    }
    memcpy(pi_out, pi_best, sizeof(double) * n);
    free(cs); free(ct); free(stk); free(from); free(pi); free(pi_best);
    free(vprev); free(key); free(parent); free(order); free(deg); free(in); free(B); free(row);
    free(ba); free(bd);
    return Wbest;
}
