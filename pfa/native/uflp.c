// The uncapacitated facility location problem: n facilities with opening costs f, m cities, connection costs
// c[i * m + j]; each city served by its cheapest open facility; the opening plus connection cost minimised. Walks
// share cs[j * n + k], city j's costs in its sorted list's order, so the list walks read costs in sequence.
// The state: open[i]; per city its nearest and second-nearest open facility (i1, d1; i2, d2); per facility S[i]: for a
// closed i, the sum over the cities of max(0, d1[j] - c_ij) (the saving if it opened); for an open i, the sum over its
// cities (i1[j] = i) of d2[j] - d1[j] (the loss if it closed). A flip's change of cost is f_i - S[i] (open i) or
// S[i] - f_i (close i), read in O(1). A flip updates only the cities whose d1 or d2 change: opening a, those with
// c_aj < d2[j]; closing a, those with i1 or i2 = a; each such city's part of S is taken out and put back. ord[j * n + k]:
// city j's facilities by cost (the caller's stable sort, so ties go by index). The gains are Whitaker's, from his
// decomposition for the p-median's interchange; the losses as computed here are Resende and Werneck's, and the affected
// cities and the sorted lists are kept as in their p-median and facility location heuristics.
// The move: a flip tabu search (after Michel and Van Hentenryck), its state kept between slices. Each step takes the
// best non-tabu flip, or a tabu one that beats the walk's best (aspiration), ties uniform; the last open facility is
// never closed; the flipped facility is tabu for a tenure uniform in [tmin, tmax] steps. With the swap on
// (pfa_uflp_swapon), each step also scans every closed fi x open fr swap, its change of cost
// f[fi] - f[fr] + S[fr] - S[fi] - X[fr][fi], and takes the best admissible move of both kinds; a swap opens fi,
// closes fr and makes both tabu for one tenure. The first state: each facility open with probability 1/2 (at least
// one). Counted work: facilities evaluated, cities visited, sorted-list entries walked.
// The p-median (open costs 0, p open): the same state plus Resende and Werneck's extra X[fr][fi], the sum over
// the cities j with i1[j] = fr and c(fi, j) < d2[j] of d2[j] - max(c(fi, j), d1[j]), kept by uf_contribx when X is
// allocated (row fr: a city's list walk and the sparse scan stay in one row). A swap's change of cost, fi in and fr
// out, is -S[fi] + S[fr] - X[fr][fi], O(1). The move: a swap
// tabu search (after Mladenovic, Moreno and Moreno-Vega) over every closed x open pair, from a uniformly random
// p-subset.
// The weighted walk (pfa_uflp_wstart) keeps the cost and S, X on each city's costs as uf_g reads them, and tcost, the
// unweighted cost, beside them.
// No step passes the run's end (common.c's cap): each counted entry opens it (UF_OPEN) and closes it (UF_CLOSE); a unit
// of work (a scan, a flip, a load, a bump's city, a fold's city) is made only if its most work fits (uf_fits), and once
// one is refused the call makes none (capped) and returns; the state stays whole for best() reads.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

// Serving j above min_i(f_i + c_ij) cannot be optimal: opening the minimiser pays for itself.
// Join the cities that can use a common facility. A facility with no such edge stays closed.
int pfa_uflp_parts(int n, int m, const int *f, const int *c, int *site, int *city, int64_t *limit) {
    if (m == 1) return 1;
    for (int j = 0; j < m; j++) { city[j] = j; limit[j] = LONG_MAX; }
    for (int i = 0; i < n; i++) {
        const int *row = c + (long)i * m;
        for (int j = 0; j < m; j++) {
            long cost = (long)f[i] + row[j];
            if (cost < limit[j]) limit[j] = cost;
        }
    }
    int parts = m;
    for (int i = 0; i < n; i++) {
        const int *row = c + (long)i * m;
        int root = -1;
        for (int j = 0; j < m; j++) if (row[j] <= limit[j]) {
            int r = uf_find(city, j);
            if (root < 0) root = r;
            else if (root != r) {
                city[r] = root;
                if (--parts == 1) return 1;
            }
        }
        site[i] = root;
    }
    for (int j = 0; j < m; j++) city[j] = uf_find(city, j);
    for (int i = 0; i < n; i++) if (site[i] >= 0) site[i] = city[site[i]];
    return parts;
}

// Enumerate nonempty opening masks of a small component, retaining the first minimum.
long pfa_uflp_small(int m, const int *f, const int *c, int k, const int64_t *sites, int l, const int64_t *cities,
                    int64_t *open) {
    long best = LONG_MAX;
    int take = 0;
    for (int mask = 1; mask < (1 << k); mask++) {
        long cost = 0;
        for (int b = mask; b; b &= b - 1) cost += f[sites[__builtin_ctz(b)]];
        for (int t = 0; t < l; t++) {
            int least = INT_MAX;
            for (int b = mask; b; b &= b - 1) {
                int d = c[sites[__builtin_ctz(b)] * m + cities[t]];
                if (d < least) least = d;
            }
            cost += least;
        }
        if (cost < best) { best = cost; take = mask; }
    }
    for (int b = 0; b < k; b++) open[sites[b]] = (take >> b) & 1;
    return best;
}

#define UF_BIG (1L << 40)
typedef struct {
    int n, m, tmin, tmax, nopen; const int *f, *c, *ord, *cs;
    unsigned char *open, *bopen, *start; int *i1, *i2, *aff, *sl; long *d1, *d2, *S, *w; TabuWalk walk;
    long **X, **spare, *rows; int *served;
    long cost, best, work, evals, stop, d0, dlast, tcost, fmin, wt, tlow, end; uint64_t rs; int xheld, capped;
    Relink link;
} Uf;
// common.c's cap: end, the count this call may reach (LONG_MAX outside a counted entry)
#define UF_OPEN(u) long w0_ = (u)->work; (u)->end = cap_open((u)->work); (u)->capped = 0
#define UF_CLOSE(u) do { cap_close((u)->work - w0_); (u)->end = LONG_MAX; (u)->capped = 0; } while (0)
static inline int uf_fits(Uf *u, long cost) { if (u->capped) return 0; if (cap_fits(u->work, cost, u->end)) return 1; u->capped = 1; return 0; }
static inline int uf_start_fits(Uf *u, long cost) { if (u->capped) return 0; if (cap_start_fits(u->work, cost, u->end)) return 1; u->capped = 1; return 0; }
// city j's cost c as the weighted walk (pfa_uflp_wstart) reads it: the part above its cheapest cost plus the least
// opening cost (its uncovered part) times its weight; c itself elsewhere
static inline long uf_g(const Uf *u, int j, long c) {
    long cap = u->cs[(long)j * u->n] + u->fmin;
    return !u->w || c <= cap || c >= UF_BIG ? c : c + (u->w[j] - 1) * (c - cap);
}
// the fold move's work limit (pfa_uflp_stop): its descents end once the work reaches it (0: none)
#define UF_STOPPED(u) ((u)->stop && (u)->work >= (u)->stop)
static void uf_nearest(Uf *u, int j) {   // i1, d1, i2, d2 of city j from its sorted list
    int a = -1, b = -1, ka = 0, kb = 0; const int *o = u->ord + (long)j * u->n, *cs = u->cs + (long)j * u->n;
    for (int k = 0; k < u->n; k++) { int i = o[k]; u->work++; if (u->open[i]) { if (a < 0) { a = i; ka = k; } else { b = i; kb = k; break; } } }
    u->i1[j] = a; u->d1[j] = cs[ka];
    if (b >= 0) { u->i2[j] = b; u->d2[j] = cs[kb]; } else { u->i2[j] = -1; u->d2[j] = UF_BIG; }
}
// Only facilities serving a city can have a nonzero swap correction. All others read the same zero row.
// The stack of spare rows follows the n row pointers. Each flip removes the old contributions before
// adding the new ones, so at most min(m, max_open) rows can be in use.
static int uf_swaps(Uf *u, int max_open) {
    size_t n = u->n, count = u->m < max_open ? u->m : max_open;
    u->rows = calloc(count + 1, n * sizeof(long));
    u->X = malloc((n + count) * sizeof(long *));
    u->served = calloc(n, sizeof(int));
    u->sl = malloc(2 * n * sizeof(int));
    if (!u->rows || !u->X || !u->served || !u->sl) return 0;
    for (size_t i = 0; i < n; i++) u->X[i] = u->rows;
    u->spare = u->X + n;
    for (size_t i = 1; i <= count; i++) *u->spare++ = u->rows + i * n;
    return 1;
}
static void uf_contribx(Uf *u, int j, long sign) {   // the p-median's: city j's part of S and of X
    long d1 = uf_g(u, j, u->d1[j]), d2 = uf_g(u, j, u->d2[j]); int a = u->i1[j], n = u->n; const int *o = u->ord + (long)j * n, *cs = u->cs + (long)j * n;
    if (sign > 0 && u->served[a]++ == 0) u->X[a] = *--u->spare;
    long *row = u->X[a];
    for (int k = 0; k < n; k++) {
        int i = o[k]; long cij = uf_g(u, j, cs[k]); u->work++; if (cij >= d2) break;
        if (cij < d1) u->S[i] += sign * (d1 - cij);
        row[i] += sign * (d2 - (cij > d1 ? cij : d1));
    }
    if (sign < 0 && --u->served[a] == 0) {   // removing the last contribution has already cleared the row
        *u->spare++ = row;
        u->X[a] = u->rows;
    }
}
static void uf_contrib(Uf *u, int j, long sign) {   // city j's part of S, added (1) or taken out (-1)
    long d1 = uf_g(u, j, u->d1[j]); const int *o = u->ord + (long)j * u->n, *cs = u->cs + (long)j * u->n;
    u->S[u->i1[j]] += sign * (uf_g(u, j, u->d2[j]) - d1);
    if (u->X) { uf_contribx(u, j, sign); return; }
    for (int k = 0; k < u->n; k++) { int i = o[k]; long cij = cs[k]; u->work++; if (cij >= d1) break; u->S[i] += sign * (d1 - cij); }
}
// the whole state from an open set (at least one open); 0 (nothing done) if its most work does not fit (start: a walk's
// start, cap_start_fits)
static int uf_load(Uf *u, const unsigned char *open, int start) {
    long most = (u->X && u->xheld ? 3L : 2L) * u->n * u->m;
    if (!(start ? uf_start_fits(u, most) : uf_fits(u, most))) return 0;
    if (u->X && u->xheld) for (int j = 0; j < u->m; j++) uf_contrib(u, j, -1);   // X back to zero: only the cities' parts are nonzero
    u->nopen = 0; u->cost = 0;
    for (int i = 0; i < u->n; i++) { u->open[i] = open[i]; u->nopen += open[i]; u->S[i] = 0; if (open[i]) u->cost += u->f[i]; }
    if (!u->nopen) abort();
    u->tcost = u->cost;
    for (int j = 0; j < u->m; j++) { uf_nearest(u, j); u->cost += uf_g(u, j, u->d1[j]); u->tcost += u->d1[j]; uf_contrib(u, j, 1); }
    u->xheld = u->X != NULL;
    return 1;
}
static long uf_delta(Uf *u, int a) { return u->open[a] ? u->S[a] - u->f[a] : u->f[a] - u->S[a]; }
static int uf_flip(Uf *u, int a) {   // 0 (nothing changed) if its scan or its cities' updates do not fit
    long dl = uf_delta(u, a); int na = 0, m = u->m; const int *ca = u->c + (long)a * m;
    if (!uf_fits(u, m)) return 0;
    if (!u->open[a]) { for (int j = 0; j < m; j++) { u->work++; if (ca[j] < u->d2[j]) u->aff[na++] = j; } }
    else { if (u->nopen == 1) abort(); for (int j = 0; j < m; j++) { u->work++; if (u->i1[j] == a || u->i2[j] == a) u->aff[na++] = j; } }
    if (!uf_fits(u, 3L * na * u->n)) return 0;   // a city's part out, its nearest, its part in
    long dt = u->open[a] ? -(long)u->f[a] : u->f[a];   // the unweighted change: the opening cost and the cities' d1
    for (int k = 0; k < na; k++) { dt -= u->d1[u->aff[k]]; uf_contrib(u, u->aff[k], -1); }
    u->open[a] ^= 1; u->nopen += u->open[a] ? 1 : -1;
    for (int k = 0; k < na; k++) { uf_nearest(u, u->aff[k]); dt += u->d1[u->aff[k]]; uf_contrib(u, u->aff[k], 1); }
    u->cost += dl; u->tcost += dt;
    return 1;
}
static int uf_random(Uf *u) {   // each facility open with probability 1/2, at least one (built in `start`, never in the best's copy)
    for (int i = 0; i < u->n; i++) u->start[i] = rng_next(&u->rs) >> 63;
    int any = 0; for (int i = 0; i < u->n; i++) any |= u->start[i];
    if (!any) u->start[rng_mod(&u->rs, u->n)] = 1;
    return uf_load(u, u->start, 1);
}
void pfa_uflp_free(void *h) {
    Uf *u = h;
    free(u->open); free(u->bopen); free(u->start); free(u->i1); free(u->i2); free(u->aff);
    free(u->d1); free(u->d2); free(u->S); free(u->walk.stamp); free(u->w); free(u->sl);
    free(u->rows); free(u->X); free(u->served); free(u);
}
void *pfa_uflp_new(int n, int m, const int *f, const int *c, const int *ord, const int *cs, uint64_t seed, int tmin, int tmax) {
    Uf *u = calloc(1, sizeof(Uf));
    if (!u) return NULL;
    u->n = n; u->m = m; u->f = f; u->c = c; u->ord = ord; u->cs = cs; u->tmin = tmin; u->tmax = tmax;
    u->rs = seed * 0x9E3779B97F4A7C15ULL + 3; if (!u->rs) u->rs = 1;
    u->open = calloc(n, 1); u->bopen = calloc(n, 1); u->start = calloc(n, 1); u->i1 = malloc(sizeof(int) * m); u->i2 = malloc(sizeof(int) * m); u->aff = malloc(sizeof(int) * m);
    u->d1 = malloc(sizeof(long) * m); u->d2 = malloc(sizeof(long) * m); u->S = calloc(n, sizeof(long)); u->walk.stamp = calloc(n, sizeof(int64_t));
    if (!u->open || !u->bopen || !u->start || !u->i1 || !u->i2 || !u->aff || !u->d1 || !u->d2 || !u->S || !u->walk.stamp) {
        pfa_uflp_free(u); return NULL;
    }
    u->fmin = f[0]; for (int i = 1; i < n; i++) if (f[i] < u->fmin) u->fmin = f[i];
    u->end = LONG_MAX; uf_random(u); u->best = u->cost; memcpy(u->bopen, u->open, n);
    return u;
}
long pfa_uflp_work(void *h) { return ((Uf *)h)->work; }
long pfa_uflp_cost(void *h) { return ((Uf *)h)->tcost; }   // unweighted (the weighted walk's too)
long pfa_uflp_best(void *h, unsigned char *out) { Uf *u = h; if (out) memcpy(out, u->bopen, u->n); return u->best; }
void pfa_uflp_state(void *h, unsigned char *open, long *S) { Uf *u = h; memcpy(open, u->open, u->n); memcpy(S, u->S, sizeof(long) * u->n); }
void pfa_uflp_books(void *h, long *out) { Uf *u = h; out[0] = u->walk.step; out[1] = u->evals; out[2] = u->work; out[3] = u->nopen; }
int pfa_uflp_flip(void *h, int a) { Uf *u = h; if (u->open[a] && u->nopen == 1) return 0; return uf_flip(u, a); }   // refused (0): the last open one
// A swap's change of cost, fi in and fr out: the p-median's swap term plus the opening-cost difference.
static long uf_sdelta(Uf *u, int fi, int fr) { return (long)u->f[fi] - u->f[fr] + u->S[fr] - u->S[fi] - u->X[fr][fi]; }
int pfa_uflp_swapon(void *h) {   // X allocated and the state reloaded from the current open set (no random draw)
    Uf *u = h; if (u->X) return 1;
    if (!uf_swaps(u, u->n)) return 0;
    memcpy(u->start, u->open, u->n);
    return uf_load(u, u->start, 0);
}
long pfa_uflp_sdelta(void *h, int fi, int fr) { return uf_sdelta((Uf *)h, fi, fr); }
void pfa_uflp_load(void *h, const unsigned char *open) {
    Uf *u = h; UF_OPEN(u);
    if (uf_load(u, open, 0)) { u->best = u->cost; memcpy(u->bopen, u->open, u->n); }
    UF_CLOSE(u);
}
// The weighted walk's bump: each uncovered city (served above its cheapest cost plus the least opening cost) gains one
// in weight, its part of S and X taken out and put back; the walk's best reset to the weighted cost (for aspiration).
// 0 if a city's part does not fit (the cities before it bumped).
static int uf_bump(Uf *u) {
    if (!uf_fits(u, u->m)) return 0;
    for (int j = 0; j < u->m; j++) {
        long cap = u->cs[(long)j * u->n] + u->fmin; u->work++;
        if (u->d1[j] <= cap) continue;
        if (!uf_fits(u, 2L * u->n + (u->m - 1 - j))) return 0;   // its parts out and in, and the cities after it
        uf_contrib(u, j, -1); u->w[j]++; uf_contrib(u, j, 1); u->cost += u->d1[j] - cap;
    }
    u->best = u->cost;
    return 1;
}
static void uf_restart(Uf *u) {
    u->best = u->cost; memcpy(u->bopen, u->open, u->n);
    memset(u->walk.stamp, 0, sizeof(*u->walk.stamp) * u->n);
}
typedef struct { Uf *u; int pmed, all; } UfScan;
static int uf_tie(void *ctx, int a, int b, const TabuMove *m) { return !rng_mod(&((UfScan *)ctx)->u->rs, m->ties); }
static TabuPrice uf_price(void *ctx, int a, int b) {
    UfScan *s = ctx; Uf *u = s->u;
    long d = b < 0 ? uf_delta(u, a) : s->pmed ? u->S[b] - u->S[a] - u->X[b][a] : uf_sdelta(u, a, b);
    int blocked = !s->all && (tabu_active(&u->walk, a, 0) || (b >= 0 && tabu_active(&u->walk, b, 0)));
    return (TabuPrice){.key = d, .blocked = blocked, .record = blocked && u->cost + d < u->best};
}

// Compete flips and swaps in one scan. The p-median scans again without tabu
// if no swap was admissible.
static long uf_slice(Uf *u, long left, int pmed) {
    int n = u->n, flips = !pmed && !u->w; long until = u->work + left;
    while (u->work < until && !u->capped) {
        TabuMove m = TABU_EMPTY;
        UfScan scan = {u, pmed, 0};
        if (flips && !uf_fits(u, n)) break;
        for (int i = 0; flips && i < n; i++) {
            u->evals++; u->work++;
            if (u->open[i] && u->nopen == 1) continue;
            tabu_offer(&m, i, -1, 0, uf_price(&scan, i, -1), &scan, uf_tie);
        }
        // the sparse swap scan, where m (2 n / open) list entries cost less than closed x open pairs: a swap's
        // change is A[fi] + B[fr] - X[fr][fi] (A = f - S closed, B = S - f open, X >= 0 nonzero only where fi is nearer
        // than d2 to a city whose nearest is fr), so the best swap is the better of best A + best B and the pairs X names
        // For fixed cardinality require a twofold saving to cover repeated offers and indirect reads.
        int sparse = u->X && (pmed ? 4.0 : 2.0) * u->m * n < (double)(n - u->nopen) * u->nopen * u->nopen;
        if (sparse) {
            if (!uf_fits(u, n)) break;
            long big = pmed ? LONG_MAX : UF_BIG;
            long bA = big, bB = big, gA = big, gB = big; int iA = -1, iB = -1, jA = -1, jB = -1;
            for (int i = 0; i < n; i++) {
                int t = tabu_active(&u->walk, i, 0); long v; u->work++;
                if (u->open[i]) { v = u->S[i] - u->f[i]; if (v < gB) { gB = v; jB = i; } if (!t && v < bB) { bB = v; iB = i; } }
                else { v = (long)u->f[i] - u->S[i]; if (v < gA) { gA = v; jA = i; } if (!t && v < bA) { bA = v; iA = i; } }
            }
            if (iA >= 0 && iB >= 0) tabu_offer(&m, iA, iB, 0, (TabuPrice){.key = bA + bB}, &scan, uf_tie);
            if (jA >= 0 && jB >= 0 && (jA != iA || jB != iB))
                tabu_offer(&m, jA, jB, 0, (TabuPrice){gA + gB, 0, 1, u->cost + gA + gB < u->best}, &scan, uf_tie);
            for (int j = 0; j < u->m && uf_fits(u, n); j++) {   // a city's list
                int fr = u->i1[j]; long d2 = u->d2[j]; const int *o = u->ord + (long)j * n, *cs = u->cs + (long)j * n;
                for (int k = 0; k < n; k++) {
                    int fi = o[k]; u->work++;
                    if (cs[k] >= d2) break;
                    if (u->open[fi]) continue;
                    u->evals++; tabu_offer(&m, fi, fr, 0, uf_price(&scan, fi, fr), &scan, uf_tie);
                }
            }
            if (u->capped) break;
        }
        if (u->X && (!sparse || (pmed && m.a < 0))) {
            if (!uf_fits(u, n + (long)(n - u->nopen) * u->nopen)) break;
            int no = 0, nc = 0, *op = u->sl, *cl = u->sl + n;
            for (int i = 0; i < n; i++) { if (u->open[i]) op[no++] = i; else cl[nc++] = i; } u->work += n;
            for (scan.all = sparse; scan.all <= pmed; scan.all++) {
                if (scan.all && !sparse && (m.a >= 0 || !uf_fits(u, (long)nc * no))) break;
                u->evals += (long)nc * no; u->work += (long)nc * no;
                tabu_scan(&m, cl, nc, op, no, 0, &scan, uf_price, uf_tie);
            }
            if (pmed && m.a < 0) break;
        }
        if (m.a < 0) { u->walk.step++; continue; }
        if (!uf_flip(u, m.a) || (m.b >= 0 && !uf_flip(u, m.b))) break;
        long tenure = u->tmin + rng_mod(&u->rs, u->tmax - u->tmin + 1);
        u->walk = tabu_commit(u->walk, m.a, m.b, tenure, tenure);
        if (u->w) {
            if (!uf_bump(u)) break;
            if (u->tcost < u->tlow) u->tlow = u->tcost;
            if (u->tcost < u->wt) return u->tcost;   // below the target: the caller takes the open set
            continue;
        }
        if (u->cost < u->best) { u->best = u->cost; memcpy(u->bopen, u->open, n); }
    }
    return u->w ? u->tlow : u->best;
}
long pfa_uflp_slice(void *h, long left) { Uf *u = h; UF_OPEN(u); long b = uf_slice(u, left, 0); UF_CLOSE(u); return b; }
long pfa_pmed_slice(void *h, long left) { Uf *u = h; UF_OPEN(u); long b = uf_slice(u, left, 1); UF_CLOSE(u); return b; }
// The p-median: a walk with X allocated and a uniformly random p-subset loaded (1 <= p < n)
void *pfa_pmed_new(int n, int m, const int *f, const int *c, const int *ord, const int *cs, uint64_t seed, int p, int tmin, int tmax) {
    Uf *u = pfa_uflp_new(n, m, f, c, ord, cs, seed, tmin, tmax);
    if (!u) return NULL;
    // A swap opens the incoming facility before closing the outgoing one.
    if (!uf_swaps(u, p + 1)) { pfa_uflp_free(u); return NULL; }
    int *ix = u->sl;
    for (int i = 0; i < n; i++) { ix[i] = i; u->start[i] = 0; }
    for (int k = 0; k < p; k++) { int r = k + rng_mod(&u->rs, n - k), t = ix[k]; ix[k] = ix[r]; ix[r] = t; u->start[ix[k]] = 1; }
    uf_load(u, u->start, 0); u->best = u->cost; memcpy(u->bopen, u->open, n);
    return u;
}
void pfa_pmed_state(void *h, unsigned char *open, long *S, long *X) {   // X out as X[fi * n + fr]
    Uf *u = h; int n = u->n; pfa_uflp_state(h, open, S);
    for (long a = 0; a < n; a++) for (long b = 0; b < n; b++) X[a * n + b] = u->X[b][a];
}
int pfa_pmed_swap(void *h, int fi, int fr, long *delta) {   // fi in, fr out; refused (0) unless fi is closed and fr open
    Uf *u = h; if (u->open[fi] || !u->open[fr]) return 0;
    *delta = u->S[fr] - u->S[fi] - u->X[fr][fi]; return uf_flip(u, fi) && uf_flip(u, fr);
}
// The kick of iterated local search: L uniformly random flips or swaps (L uniform in [kmin, kmax], returned), then
// the walk's best set to the kicked state. The swap must be on (sl is its scratch). A move the run's end refuses ends
// the kick there, its best not set.
int pfa_uflp_kick(void *h, int kmin, int kmax) {
    Uf *u = h; UF_OPEN(u); int n = u->n, *op = u->sl, *cl = u->sl + n, made = 0;
    if (!u->X) abort();
    int len = kmin + rng_mod(&u->rs, kmax - kmin + 1);
    if (n < 2) len = 0;   // n = 1: no move exists (the last open facility is never closed, and there is no swap)
    while (made < len && uf_fits(u, n)) {
        int no = 0, nc = 0;
        for (int i = 0; i < n; i++) { if (u->open[i]) op[no++] = i; else cl[nc++] = i; }
        u->work += n;
        int r = rng_mod(&u->rs, n + nc * no);
        if (r < n) { if (u->open[r] && u->nopen == 1) continue; if (!uf_flip(u, r)) break; }
        else { r -= n; if (!uf_flip(u, cl[r / no]) || !uf_flip(u, op[r % no])) break; }
        made++;
    }
    if (!u->capped) { u->best = u->cost; memcpy(u->bopen, u->open, n); }
    UF_CLOSE(u); return len;
}
// The descent: the tabu walk's steps from the loaded state, its tabu cleared, until `stall` steps in a row have not
// lowered the walk's best or `cap` steps (or the run's end refuses one); the best returned. pfa_uflp_resume goes on
// with a descent the work limit cut.
static long uf_resume(Uf *u, int stall, int cap) {
    while (u->walk.step - u->dlast < stall && u->walk.step - u->d0 < cap && !UF_STOPPED(u) && !u->capped) { long b = u->best; uf_slice(u, 1, 0); if (u->best < b) u->dlast = u->walk.step; }
    return u->best;
}
long pfa_uflp_resume(void *h, int stall, int cap) { Uf *u = h; UF_OPEN(u); long b = uf_resume(u, stall, cap); UF_CLOSE(u); return b; }
long pfa_uflp_descend(void *h, int stall, int cap) {
    Uf *u = h; UF_OPEN(u); memset(u->walk.stamp, 0, sizeof(int64_t) * u->n); u->d0 = u->dlast = u->walk.step;
    long b = uf_resume(u, stall, cap); UF_CLOSE(u); return b;
}
void pfa_uflp_stop(void *h, long until) { ((Uf *)h)->stop = until; }
// The fold (fold_one.c) of locate: the loaded state a takes from the open set b every group of differing facilities
// that b has lower. City j's cost reads only the differing facilities i with c_ij <= max(d1a, d1b), its term's
// variables (its change d1b - d1a); a facility's opening cost is a term of its own. Groups are exact: a city with no
// differing facility that near has d1a = d1b. The result is loaded and made the walk's best (tabu cleared); returns
// the change of cost, 0 or less. *ng gets the number of groups, *nt those taken. Refused at the run's end (a city's
// lists or the load): 0, no group, the state unchanged.
typedef struct { Uf *u; const unsigned char *b; long *db, *sum; int *cp, *cv, *vp, *vc; uint32_t *stamp; } UfFold;
static void uff_terms(void *ctx, int32_t v, PfaFold *F) {
    UfFold *X = ctx; int32_t one = v;
    pfa_fold_term(F, &one, 1, 0, -1 - (int64_t)v);
    for (int k = X->vp[v]; k < X->vp[v + 1]; k++) { int j = X->vc[k]; pfa_fold_term_once(F, X->cv + X->cp[j], X->cp[j + 1] - X->cp[j], 0, j, &X->stamp[j]); }
}
static void uff_charge(void *ctx, int64_t t, int32_t root, int32_t u0) {
    UfFold *X = ctx; (void)u0;
    if (t < 0) { int i = (int)(-1 - t); X->sum[root] += X->b[i] ? (long)X->u->f[i] : -(long)X->u->f[i]; }
    else X->sum[root] += X->db[t] - X->u->d1[t];
}
long pfa_uflp_fold(void *h, const unsigned char *b, int *ng, int *nt) {
    Uf *u = h; UF_OPEN(u); int n = u->n, m = u->m; static const PfaFoldClass K = {uff_terms, uff_charge, NULL};
    UfFold X = {u, b, malloc(sizeof(long) * m), calloc(n, sizeof(long)), malloc(sizeof(int) * (m + 1)), NULL,
                calloc(n + 1, sizeof(int)), NULL, calloc(m, sizeof(uint32_t))};
    int32_t *dv = malloc(sizeof(int32_t) * n), nd = 0; long ne = 0, gain = 0; int g = 0, t = 0;
    for (int i = 0; i < n; i++) if (u->open[i] != b[i]) dv[nd++] = i;
    for (int pass = 0; pass < 2; pass++) {   // the cities' differing near facilities, counted then listed
        long k = 0;
        for (int j = 0; j < m; j++) {
            if (!uf_fits(u, pass ? n : 2L * n)) goto out;   // b's nearest and the list (pass 0), the list (pass 1)
            const int *o = u->ord + (long)j * n, *cs = u->cs + (long)j * n; long M = u->d1[j];
            if (!pass) for (int q = 0; q < n; q++) { int i = o[q]; u->work++; if (b[i]) { X.db[j] = cs[q]; break; } }
            if (X.db[j] > M) M = X.db[j];
            X.cp[j] = (int)k;
            for (int q = 0; q < n; q++) {
                int i = o[q]; u->work++; if (cs[q] > M) break;
                if (u->open[i] != b[i]) { if (pass) { X.cv[k] = i; X.vc[X.vp[i]++] = j; } else X.vp[i + 1]++; k++; }
            }
        }
        X.cp[m] = (int)k;
        if (!pass) { ne = k; X.cv = malloc(sizeof(int) * (ne + 1)); X.vc = malloc(sizeof(int) * (ne + 1)); for (int i = 0; i < n; i++) X.vp[i + 1] += X.vp[i]; }
        else for (int i = n; i > 0; i--) X.vp[i] = X.vp[i - 1];
        if (pass) X.vp[0] = 0;
    }
    PfaFold *F = pfa_fold_new(n);
    pfa_fold(F, &K, &X, dv, nd);
    long c0 = u->cost;
    for (int32_t q = 0; q < nd; q++) { uint32_t r = pfa_fold_root(F, (uint32_t)dv[q]); if ((uint32_t)dv[q] == r) { g++; if (X.sum[r] < 0) { gain += X.sum[r]; t++; } } }
    memcpy(u->start, u->open, n);
    for (int32_t q = 0; q < nd; q++) if (X.sum[pfa_fold_root(F, (uint32_t)dv[q])] < 0) u->start[dv[q]] = b[dv[q]];
    pfa_fold_end(F, dv, nd); pfa_fold_free(F);
    if (!uf_load(u, u->start, 0)) { gain = g = t = 0; goto out; }
    if (u->cost != c0 + gain) abort();
    uf_restart(u);
out:
    free(X.db); free(X.sum); free(X.cp); free(X.cv); free(X.vp); free(X.vc); free(X.stamp); free(dv);
    if (ng) *ng = g; if (nt) *nt = t;
    UF_CLOSE(u); return gain;
}
// The weighted walk (a set cover's row weighting in UFL form): the open set b loaded, every city's weight 1, and
// facility a closed if open in b, else the open facility whose closing costs least (tabu for a tenure); then
// pfa_uflp_slice takes swaps only (the open count fixed) on the weighted cost (uf_g: each city's uncovered part times
// its weight), bumping weights (uf_bump) after every step; its slices return the least unweighted cost since the
// start, and return at once when the unweighted cost is below `target` (the state left there). Needs the swap on.
// Returns the unweighted cost after the close, or -1 (nothing closed) when b has one open or the run's end refuses
// the start (capped).
long pfa_uflp_wstart(void *h, const unsigned char *b, long target, int a) {
    Uf *u = h; UF_OPEN(u); int n = u->n;
    if (!u->X) abort();
    if (!uf_fits(u, (u->xheld ? 3L : 2L) * n * u->m)) { UF_CLOSE(u); return -1; }   // X back to zero and the load
    if (u->xheld) { for (int j = 0; j < u->m; j++) uf_contrib(u, j, -1); u->xheld = 0; }   // X back to zero under the old weights
    if (!u->w && !(u->w = malloc(sizeof(long) * u->m))) abort();
    for (int j = 0; j < u->m; j++) u->w[j] = 1;
    uf_load(u, b, 0); u->wt = target; memset(u->walk.stamp, 0, sizeof(int64_t) * n);
    if (u->nopen == 1) { UF_CLOSE(u); return -1; }
    if (a < 0 || !u->open[a]) { a = -1; for (int i = 0; i < n; i++) if (u->open[i] && (a < 0 || u->S[i] - u->f[i] < u->S[a] - u->f[a])) a = i; }
    if (!uf_flip(u, a)) { UF_CLOSE(u); return -1; }
    u->best = u->cost; u->walk.stamp[a] = u->walk.step + u->tmin + rng_mod(&u->rs, u->tmax - u->tmin + 1);
    UF_CLOSE(u); return u->tlow = u->tcost;
}
// A fresh random open set (each facility open with probability 1/2), loaded and made the walk's best, tabu cleared (a
// walk's start: made whatever the run's end while the run holds no state).
void pfa_uflp_random(void *h) {
    Uf *u = h; UF_OPEN(u);
    if (uf_random(u)) uf_restart(u);
    UF_CLOSE(u);
}
// Resende and Werneck's sample greedy start: from none open, each round draws s closed facilities at random and opens
// the one that lowers the cost most (the first: the least opening plus serving cost), until k are open; loaded and
// made the walk's best, tabu cleared. Counted work: m a facility evaluated or opened. Refused at the run's end: the
// state unchanged.
void pfa_uflp_greedy(void *h, int k, int s) {
    Uf *u = h; UF_OPEN(u); int n = u->n, m = u->m, nc = n, *cand = malloc(sizeof(int) * n); long *d = malloc(sizeof(long) * m);
    for (int i = 0; i < n; i++) { cand[i] = i; u->start[i] = 0; }
    for (int j = 0; j < m; j++) d[j] = UF_BIG;
    for (int first = 1; nc > n - k; first = 0) {
        int q = s < nc ? s : nc, bt = -1; long bg = 0;
        if (!uf_fits(u, (long)(q + 1) * m)) break;   // the round's evaluations and its opening
        for (int t = 0; t < q; t++) {
            int r = t + rng_mod(&u->rs, nc - t), i = cand[r]; cand[r] = cand[t]; cand[t] = i;
            const int *ci = u->c + (long)i * m; long g = -(long)u->f[i]; u->work += m;
            if (first) for (int j = 0; j < m; j++) g -= ci[j];
            else for (int j = 0; j < m; j++) if (ci[j] < d[j]) g += d[j] - ci[j];
            if (bt < 0 || g > bg) { bt = t; bg = g; }
        }
        int i = cand[bt]; const int *ci = u->c + (long)i * m; u->start[i] = 1; u->work += m;
        for (int j = 0; j < m; j++) if (ci[j] < d[j]) d[j] = ci[j];
        cand[bt] = cand[--nc];
    }
    free(cand); free(d);
    if (!u->capped && uf_load(u, u->start, 0)) uf_restart(u);
    UF_CLOSE(u);
}
// Resende and Werneck's path. Distance is max(ni,no) since one move can pair an opening
// with a closing. A single flip may leave that distance unchanged. Scan in tie order.
typedef struct { Uf *u; int ni, no, stall, cap; } UfPath;
static int uf_path_step(void *model, long *remaining) {
    UfPath *p = model; Uf *u = p->u;
    int ni = p->ni, no = p->no, *in = u->sl, *out = in + u->n, bi = -1, br = -1;
    if (*remaining <= 1) return u->link.walked ? 0 : -1;
    if (!uf_fits(u, ni + (u->nopen > 1 ? no : 0) + (long)ni * no)) return -1;
    long bd = LONG_MAX;
    for (int a = 0; a < ni; a++) { long d = uf_delta(u, in[a]); u->work++; if (d < bd) { bi = a; bd = d; } }
    if (u->nopen > 1) for (int r = 0; r < no; r++) { long d = uf_delta(u, out[r]); u->work++; if (d < bd) { bi = -1; br = r; bd = d; } }
    for (int a = 0; a < ni; a++) for (int r = 0; r < no; r++) { long d = uf_sdelta(u, in[a], out[r]); u->work++; if (d < bd) { bi = a; br = r; bd = d; } }
    if (bi >= 0) { if (!uf_flip(u, in[bi])) return -1; in[bi] = in[--p->ni]; }
    if (br >= 0) { if (!uf_flip(u, out[br])) return -1; out[br] = out[--p->no]; }
    *remaining = p->ni > p->no ? p->ni : p->no;
    return 1;
}
static int uf_path_begin(void *model, int final) {
    Uf *u = ((UfPath *)model)->u;
    if (!final) return 1;   // price the point itself
    if (u->link.best == LONG_MAX || !uf_load(u, u->start, 0)) return 0;
    uf_restart(u);
    u->d0 = u->dlast = u->walk.step;
    return 1;
}
static int uf_path_descend(void *model, uint64_t until, long *cost) {
    UfPath *p = model; Uf *u = p->u; (void)until;
    if (u->link.phase == LINK_SHORT) { *cost = u->cost; return 1; }
    *cost = uf_resume(u, p->stall, p->cap);
    return !UF_STOPPED(u) && !u->capped;
}
// The walk is atomic within a slice (still subject to the run cap). Only the final
// descent can be cut, resumed with b = NULL. No interior point or a refused walk gives -1.
long pfa_uflp_relink_run(void *h, const unsigned char *b, int stall, int cap) {
    Uf *u = h;
    if (!b && u->link.phase != LINK_LONG) return -1;
    UF_OPEN(u); UfPath p = {u, 0, 0, stall, cap};
    if (b) {
        if (!u->X) abort();
        for (int i = 0; i < u->n; i++) if (b[i] != u->open[i]) u->sl[b[i] ? p.ni++ : u->n + p.no++] = i;
        u->link = (Relink){p.ni > p.no ? p.ni : p.no, 1, 1, 1, 0, LONG_MAX, u->start, u->open, u->n};
    }
    int ok = relink_run(&u->link, &p, 0, NULL, uf_path_step, uf_path_begin, uf_path_descend);
    UF_CLOSE(u); return ok < 0 ? -1 : u->best;
}
long pfa_uflp_relink(void *h, const unsigned char *b) { return pfa_uflp_relink_run(h, b, 0, 0); }
