// Tours: a cycle through n cities given by coordinates (included by uhps.c). The structure the tour kernel works on:
// the city at each position and the position of each city, each city's two tour neighbours with the lengths of those
// two edges, and the length of every candidate edge, so that the chain's enumeration reads lengths and computes one
// distance per option, the closing edge's. Distances come from the coordinates, with TSPLIB's rounding on request
// (round_mode 0 none, 1 nearest integer, 2 ceiling, 3 floor), or from a symmetric matrix (round_mode 4: x the
// row-major matrix, y its second row, so that y - x is the row length).
//
// The neighbours are orientation-free: nb[2a], nb[2a + 1] are a's neighbours in a
// fixed order, so a reversal of a path leaves their entries alone; only the ends of an exchange's segments get new
// neighbours.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

typedef struct {
    int n, K, round_mode;
    const double *x, *y;
    const int *nn;        // n x K candidates
    int *tour, *pos;      // city at each position; position of each city
    int *nb;              // 2n: the two tour neighbours of each city, in the table's order
    double *cc, *ec;      // the penalised length of each candidate edge (n x K) and of each city's two tour edges (2n, nb's order)
    double L;
    const double *pi;     // the ascent's city penalties, or NULL: the chain's gains are read on the penalised distances
    int *mark;            // n + 1: the bridge's stamp of the cities on its cycle, the stamp last used at mark[n]
} Tour;

// The distance between cities i and j, with TSPLIB's rounding on request: for tours, their fold and alpha-nearness,
// and for routes; always inlined (plain inline is not kept in the route kernel's compiled copies)
static inline __attribute__((always_inline)) double tour_dist(const double *x, const double *y, int round_mode,
                                                             int i, int j) {
    if (round_mode == 4) return x[(long)i * (y - x) + j];
    double dx = x[i] - x[j], dy = y[i] - y[j], r = sqrt(dx * dx + dy * dy);
    return round_mode == 1 ? floor(r + 0.5) : round_mode == 2 ? ceil(r) : round_mode == 3 ? floor(r) : r;   // one return: a loop of these vectorizes
}
static inline double tour_d(const Tour *T, int i, int j) { return tour_dist(T->x, T->y, T->round_mode, i, j); }
static inline double tour_c(const Tour *T, int i, int j) {   // the penalised distance: every tour changes by the same 2 sum pi
    return T->pi ? tour_d(T, i, j) + T->pi[i] + T->pi[j] : tour_d(T, i, j);
}
static inline double tour_c_from(const Tour *T, int j, int i) {   // tour_c(T, i, j) read from j's row (lengths are symmetric)
    return T->pi ? tour_d(T, j, i) + T->pi[i] + T->pi[j] : tour_d(T, j, i);
}
static inline int tour_succ(const Tour *T, int a) { int p = T->pos[a] + 1; return T->tour[p == T->n ? 0 : p]; }
static inline int tour_pred(const Tour *T, int a) { int p = T->pos[a] - 1; return T->tour[p < 0 ? T->n - 1 : p]; }
static inline int tour_adjacent(const Tour *T, int u, int v) { return T->nb[2 * u] == v || T->nb[2 * u + 1] == v; }

static void tour_set_nb(Tour *T, int a) {
    int s = tour_succ(T, a), p = tour_pred(T, a);
    if (T->nb[2 * a] == s || T->nb[2 * a + 1] == p) { T->nb[2 * a] = s; T->nb[2 * a + 1] = p; }
    else { T->nb[2 * a] = p; T->nb[2 * a + 1] = s; }
    T->ec[2 * a] = tour_c(T, a, T->nb[2 * a]); T->ec[2 * a + 1] = tour_c(T, a, T->nb[2 * a + 1]);
}

// T's positions and every city's neighbours (with their edges' lengths) read from T->tour
static void tour_load(Tour *T) {
    for (int k = 0; k < T->n; k++) T->pos[T->tour[k]] = k;
    for (int a = 0; a < T->n; a++) { T->nb[2 * a] = tour_succ(T, a); T->nb[2 * a + 1] = tour_pred(T, a); tour_set_nb(T, a); }
}

// out[2c], out[2c + 1]: the cities before and after c on tour (the city at each position)
static void tour_nb_table(int n, const int *tour, int *out) {
    for (int p = 0; p < n; p++) {
        int c = tour[p];
        out[2 * c] = tour[p == 0 ? n - 1 : p - 1]; out[2 * c + 1] = tour[p + 1 == n ? 0 : p + 1];
    }
}

static Tour tour_new(int n, int K, int round_mode, const double *x, const double *y, const int *nn, int *tour_io, const double *pi) {
    Tour T = {n, K, round_mode, x, y, nn, tour_io, malloc(sizeof(int) * n), malloc(sizeof(int) * 2 * n),
              malloc(sizeof(double) * n * K), malloc(sizeof(double) * 2 * n), 0.0, pi, calloc(n + 1, sizeof(int))};
    tour_load(&T);
    for (int a = 0; a < n; a++) for (int k = 0; k < K; k++) T.cc[a * K + k] = tour_c(&T, a, nn[a * K + k]);
    for (int a = 0; a < n; a++) T.L += tour_d(&T, a, tour_succ(&T, a));
    return T;
}

static void tour_free(Tour *T) { free(T->pos); free(T->nb); free(T->cc); free(T->ec); free(T->mark); }
