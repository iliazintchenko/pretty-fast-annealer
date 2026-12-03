// The uncapacitated facility location problem: n facilities with opening costs f, m cities, connection costs
// c[i * m + j]; each city served by its cheapest open facility; the opening plus connection cost minimised.
// The state: open[i]; per city its nearest and second-nearest open facility (i1, d1; i2, d2); per facility S[i]: for a
// closed i, the sum over the cities of max(0, d1[j] - c_ij) (the saving if it opened); for an open i, the sum over its
// cities (i1[j] = i) of d2[j] - d1[j] (the loss if it closed). A flip's change of cost is f_i - S[i] (open i) or
// S[i] - f_i (close i), read in O(1). A flip updates only the cities whose d1 or d2 change: opening a, those with
// c_aj < d2[j]; closing a, those with i1 or i2 = a; each such city's part of S is taken out and put back. ord[j * n + k]:
// city j's facilities by cost (the caller's stable sort, so ties go by index). The gains are Whitaker's, from his
// decomposition for the p-median's interchange; the losses as computed here are Resende and Werneck's, and the affected
// cities and the sorted lists are kept as they keep them in their p-median and facility location heuristics.
// The move: a flip tabu search, in the family of Michel and Van Hentenryck's tabu search for this problem, the walk's
// state kept between slices. Each step takes the best flip whose facility is not tabu, or a tabu one that would beat
// the walk's best (aspiration), ties uniform; the last open facility is never closed; the flipped facility is tabu
// for a tenure uniform in [tmin, tmax] steps. The first state: each facility open
// with probability 1/2 (at least one). Counted work: facilities evaluated, cities visited, sorted-list entries walked.
// pfa_uflp_new(), pfa_uflp_slice(), pfa_uflp_best(), pfa_uflp_work(), pfa_uflp_books(), pfa_uflp_free(); for the
// exactness tests, a single flip and the state: pfa_uflp_flip(), pfa_uflp_cost(), pfa_uflp_state().
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define UF_BIG (1L << 40)
typedef struct {
    int n, m, tmin, tmax, nopen; const int *f, *c, *ord;
    unsigned char *open, *bopen, *start; int *i1, *i2, *aff; long *d1, *d2, *S, *tabu;
    long cost, best, step, work, evals; uint64_t rs;
} Uf;
static uint64_t uf_rnd(Uf *u) { uint64_t r = u->rs; r ^= r >> 12; r ^= r << 25; r ^= r >> 27; u->rs = r; return r * 2685821657736338717ULL; }
static int uf_below(Uf *u, int k) { return (int)((uf_rnd(u) >> 33) % (uint64_t)k); }
static void uf_nearest(Uf *u, int j) {   // i1, d1, i2, d2 of city j from its sorted list
    int a = -1, b = -1; const int *o = u->ord + (long)j * u->n;
    for (int k = 0; k < u->n; k++) { int i = o[k]; u->work++; if (u->open[i]) { if (a < 0) a = i; else { b = i; break; } } }
    u->i1[j] = a; u->d1[j] = u->c[(long)a * u->m + j];
    if (b >= 0) { u->i2[j] = b; u->d2[j] = u->c[(long)b * u->m + j]; } else { u->i2[j] = -1; u->d2[j] = UF_BIG; }
}
static void uf_contrib(Uf *u, int j, long sign) {   // city j's part of S, added (1) or taken out (-1)
    long d1 = u->d1[j]; const int *o = u->ord + (long)j * u->n;
    u->S[u->i1[j]] += sign * (u->d2[j] - d1);
    for (int k = 0; k < u->n; k++) { int i = o[k]; long cij = u->c[(long)i * u->m + j]; u->work++; if (cij >= d1) break; u->S[i] += sign * (d1 - cij); }
}
static void uf_load(Uf *u, const unsigned char *open) {   // the whole state from an open set (at least one open)
    u->nopen = 0; u->cost = 0;
    for (int i = 0; i < u->n; i++) { u->open[i] = open[i]; u->nopen += open[i]; u->S[i] = 0; if (open[i]) u->cost += u->f[i]; }
    if (!u->nopen) abort();
    for (int j = 0; j < u->m; j++) { uf_nearest(u, j); u->cost += u->d1[j]; uf_contrib(u, j, 1); }
}
static long uf_delta(Uf *u, int a) { return u->open[a] ? u->S[a] - u->f[a] : u->f[a] - u->S[a]; }
static void uf_flip(Uf *u, int a) {
    long dl = uf_delta(u, a); int na = 0, m = u->m; const int *ca = u->c + (long)a * m;
    if (!u->open[a]) { for (int j = 0; j < m; j++) { u->work++; if (ca[j] < u->d2[j]) u->aff[na++] = j; } }
    else { if (u->nopen == 1) abort(); for (int j = 0; j < m; j++) { u->work++; if (u->i1[j] == a || u->i2[j] == a) u->aff[na++] = j; } }
    for (int k = 0; k < na; k++) uf_contrib(u, u->aff[k], -1);
    u->open[a] ^= 1; u->nopen += u->open[a] ? 1 : -1;
    for (int k = 0; k < na; k++) { uf_nearest(u, u->aff[k]); uf_contrib(u, u->aff[k], 1); }
    u->cost += dl;
}
static void uf_random(Uf *u) {   // each facility open with probability 1/2, at least one (built in `start`, never in the best's copy)
    for (int i = 0; i < u->n; i++) u->start[i] = uf_rnd(u) >> 63;
    int any = 0; for (int i = 0; i < u->n; i++) any |= u->start[i];
    if (!any) u->start[uf_below(u, u->n)] = 1;
    uf_load(u, u->start);
}
void *pfa_uflp_new(int n, int m, const int *f, const int *c, const int *ord, uint64_t seed, int tmin, int tmax) {
    Uf *u = calloc(1, sizeof(Uf));
    u->n = n; u->m = m; u->f = f; u->c = c; u->ord = ord; u->tmin = tmin; u->tmax = tmax;
    u->rs = seed * 0x9E3779B97F4A7C15ULL + 3; if (!u->rs) u->rs = 1;
    u->open = calloc(n, 1); u->bopen = calloc(n, 1); u->start = calloc(n, 1); u->i1 = malloc(sizeof(int) * m); u->i2 = malloc(sizeof(int) * m); u->aff = malloc(sizeof(int) * m);
    u->d1 = malloc(sizeof(long) * m); u->d2 = malloc(sizeof(long) * m); u->S = calloc(n, sizeof(long)); u->tabu = calloc(n, sizeof(long));
    uf_random(u); u->best = u->cost; memcpy(u->bopen, u->open, n);
    return u;
}
void pfa_uflp_free(void *h) { Uf *u = h; free(u->open); free(u->bopen); free(u->start); free(u->i1); free(u->i2); free(u->aff); free(u->d1); free(u->d2); free(u->S); free(u->tabu); free(u); }
long pfa_uflp_work(void *h) { return ((Uf *)h)->work; }
long pfa_uflp_cost(void *h) { return ((Uf *)h)->cost; }
long pfa_uflp_best(void *h, unsigned char *out) { Uf *u = h; if (out) memcpy(out, u->bopen, u->n); return u->best; }
void pfa_uflp_state(void *h, unsigned char *open, long *S) { Uf *u = h; memcpy(open, u->open, u->n); memcpy(S, u->S, sizeof(long) * u->n); }
void pfa_uflp_books(void *h, long *out) { Uf *u = h; out[0] = u->step; out[1] = u->evals; out[2] = u->work; out[3] = u->nopen; }
int pfa_uflp_flip(void *h, int a) { Uf *u = h; if (u->open[a] && u->nopen == 1) return 0; uf_flip(u, a); return 1; }   // refused (0): the last open one
// The move: tabu steps until the counted work has grown by `left` (one step at least; a step is never cut), the walk's
// best cost returned
long pfa_uflp_slice(void *h, long left) {
    Uf *u = h; int n = u->n; long until = u->work + left;
    while (u->work < until) {
        int pick = -1, ties = 0; long bd = 0;
        for (int i = 0; i < n; i++) {
            u->evals++; u->work++;
            if (u->open[i] && u->nopen == 1) continue;
            long d = uf_delta(u, i);
            if (u->tabu[i] > u->step && u->cost + d >= u->best) continue;   // tabu, unless it beats the walk's best
            if (pick < 0 || d < bd) { pick = i; bd = d; ties = 1; }
            else if (d == bd && uf_below(u, ++ties) == 0) pick = i;   // ties: uniform
        }
        if (pick < 0) { u->step++; continue; }
        uf_flip(u, pick);
        u->tabu[pick] = u->step + u->tmin + uf_below(u, u->tmax - u->tmin + 1); u->step++;
        if (u->cost < u->best) { u->best = u->cost; memcpy(u->bopen, u->open, n); }
    }
    return u->best;
}
