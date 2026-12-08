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
// for a tenure uniform in [tmin, tmax] steps. With the swap on (pfa_uflp_swapon: locate's default), each step also
// scans every closed fi x open fr swap, its change of cost f[fi] - f[fr] + S[fr] - S[fi] - X[fi * n + fr] read at once
// from Resende and Werneck's extra X (below), and takes the best admissible move of both kinds (ties uniform over
// both); a swap opens fi, then closes fr, and makes both tabu for one tenure: Resende and Werneck's swap with
// insertions and deletions, the neighbourhood of their facility location heuristic, under the flip walk's tabu. The first state: each facility open
// with probability 1/2 (at least one). Counted work: facilities evaluated, cities visited, sorted-list entries walked.
// pfa_uflp_new(), pfa_uflp_swapon(), pfa_uflp_slice(), pfa_uflp_best(), pfa_uflp_work(), pfa_uflp_books(),
// pfa_uflp_free(); for the exactness tests, a single flip, a swap's change of cost, a load and the state:
// pfa_uflp_flip(), pfa_uflp_sdelta(), pfa_uflp_load(), pfa_uflp_cost(), pfa_uflp_state().
// The p-median (open costs 0, p open): the same state plus X[fi * n + fr], Resende and Werneck's extra: the sum over
// the cities j with i1[j] = fr and c(fi, j) < d2[j] of d2[j] - max(c(fi, j), d1[j]); kept by uf_contribx when X is
// allocated (locate's walk allocates it when the swap is on; without it the walk is the flip walk alone). A swap's change of cost, fi in and fr out, is then
// -S[fi] + S[fr] - X[fi * n + fr], read in O(1): the gains are Whitaker's, the losses and the extra Resende and
// Werneck's; the state and the swap term are their p-median machinery. The move: a swap tabu search, in the family of
// Mladenovic, Moreno and Moreno-Vega's tabu search for the p-median (the entered facility kept in, the left one kept
// out; the two lists Resende and Werneck describe for their swap), over every closed x open pair, from a uniformly
// random p-subset. pfa_pmed_new(), pfa_pmed_slice(); for the tests pfa_pmed_swap(), pfa_pmed_state().
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define UF_BIG (1L << 40)
typedef struct {
    int n, m, tmin, tmax, nopen; const int *f, *c, *ord;
    unsigned char *open, *bopen, *start; int *i1, *i2, *aff, *sl; long *d1, *d2, *S, *tabu, *X;
    long cost, best, step, work, evals; uint64_t rs; int sparse;
} Uf;
static uint64_t uf_rnd(Uf *u) { uint64_t r = u->rs; r ^= r >> 12; r ^= r << 25; r ^= r >> 27; u->rs = r; return r * 2685821657736338717ULL; }
static int uf_below(Uf *u, int k) { return (int)((uf_rnd(u) >> 33) % (uint64_t)k); }
static void uf_nearest(Uf *u, int j) {   // i1, d1, i2, d2 of city j from its sorted list
    int a = -1, b = -1; const int *o = u->ord + (long)j * u->n;
    for (int k = 0; k < u->n; k++) { int i = o[k]; u->work++; if (u->open[i]) { if (a < 0) a = i; else { b = i; break; } } }
    u->i1[j] = a; u->d1[j] = u->c[(long)a * u->m + j];
    if (b >= 0) { u->i2[j] = b; u->d2[j] = u->c[(long)b * u->m + j]; } else { u->i2[j] = -1; u->d2[j] = UF_BIG; }
}
static void uf_contribx(Uf *u, int j, long sign) {   // the p-median's: city j's part of S and of X
    long d1 = u->d1[j], d2 = u->d2[j]; int a = u->i1[j], n = u->n; const int *o = u->ord + (long)j * n;
    for (int k = 0; k < n; k++) {
        int i = o[k]; long cij = u->c[(long)i * u->m + j]; u->work++; if (cij >= d2) break;
        if (cij < d1) u->S[i] += sign * (d1 - cij);
        u->X[(long)i * n + a] += sign * (d2 - (cij > d1 ? cij : d1));
    }
}
static void uf_contrib(Uf *u, int j, long sign) {   // city j's part of S, added (1) or taken out (-1)
    long d1 = u->d1[j]; const int *o = u->ord + (long)j * u->n;
    u->S[u->i1[j]] += sign * (u->d2[j] - d1);
    if (u->X) { uf_contribx(u, j, sign); return; }
    for (int k = 0; k < u->n; k++) { int i = o[k]; long cij = u->c[(long)i * u->m + j]; u->work++; if (cij >= d1) break; u->S[i] += sign * (d1 - cij); }
}
static void uf_load(Uf *u, const unsigned char *open) {   // the whole state from an open set (at least one open)
    u->nopen = 0; u->cost = 0;
    for (int i = 0; i < u->n; i++) { u->open[i] = open[i]; u->nopen += open[i]; u->S[i] = 0; if (open[i]) u->cost += u->f[i]; }
    if (!u->nopen) abort();
    if (u->X) memset(u->X, 0, sizeof(long) * (size_t)u->n * u->n);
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
void pfa_uflp_free(void *h) { Uf *u = h; free(u->open); free(u->bopen); free(u->start); free(u->i1); free(u->i2); free(u->aff); free(u->d1); free(u->d2); free(u->S); free(u->tabu); free(u->X); free(u->sl); free(u); }
long pfa_uflp_work(void *h) { return ((Uf *)h)->work; }
long pfa_uflp_cost(void *h) { return ((Uf *)h)->cost; }
long pfa_uflp_best(void *h, unsigned char *out) { Uf *u = h; if (out) memcpy(out, u->bopen, u->n); return u->best; }
void pfa_uflp_state(void *h, unsigned char *open, long *S) { Uf *u = h; memcpy(open, u->open, u->n); memcpy(S, u->S, sizeof(long) * u->n); }
void pfa_uflp_books(void *h, long *out) { Uf *u = h; out[0] = u->step; out[1] = u->evals; out[2] = u->work; out[3] = u->nopen; }
int pfa_uflp_flip(void *h, int a) { Uf *u = h; if (u->open[a] && u->nopen == 1) return 0; uf_flip(u, a); return 1; }   // refused (0): the last open one
// The swap on a locate walk: with the extra X, a swap, fi in and fr out, changes the cost by
// f[fi] - f[fr] + S[fr] - S[fi] - X[fi * n + fr] (the p-median's swap term plus the opening-cost difference).
static long uf_sdelta(Uf *u, int fi, int fr) { return (long)u->f[fi] - u->f[fr] + u->S[fr] - u->S[fi] - u->X[(long)fi * u->n + fr]; }
void pfa_uflp_swapon(void *h) {   // X allocated and the state reloaded from the current open set (no random draw)
    Uf *u = h; if (u->X) return;
    u->X = calloc((size_t)u->n * u->n, sizeof(long)); u->sl = malloc(sizeof(int) * 2 * (size_t)u->n);
    if (!u->X || !u->sl) abort();   // never a silent flip walk: X NULL is how the walk means the swap off
    memcpy(u->start, u->open, u->n); uf_load(u, u->start);
}
void pfa_uflp_sparse(void *h, int on) { ((Uf *)h)->sparse = on; }   // the sparse swap scan on (UFLP_SPARSE)
long pfa_uflp_sdelta(void *h, int fi, int fr) { return uf_sdelta((Uf *)h, fi, fr); }
void pfa_uflp_load(void *h, const unsigned char *open) { Uf *u = h; uf_load(u, open); u->best = u->cost; memcpy(u->bopen, u->open, u->n); }
// The move: tabu steps until the counted work has grown by `left` (one step at least; a step is never cut), the walk's
// best cost returned. With X (the swap on), each step also scans every closed fi x open fr swap after the flips, the
// best admissible move of both kinds taken (ties uniform over both); a swap makes both facilities tabu for one tenure.
long pfa_uflp_slice(void *h, long left) {
    Uf *u = h; int n = u->n; long until = u->work + left;
    while (u->work < until) {
        int pick = -1, pr = -1, ties = 0; long bd = 0;
        for (int i = 0; i < n; i++) {
            u->evals++; u->work++;
            if (u->open[i] && u->nopen == 1) continue;
            long d = uf_delta(u, i);
            if (u->tabu[i] > u->step && u->cost + d >= u->best) continue;   // tabu, unless it beats the walk's best
            if (pick < 0 || d < bd) { pick = i; bd = d; ties = 1; }
            else if (d == bd && uf_below(u, ++ties) == 0) pick = i;   // ties: uniform
        }
        // the sparse scan where it is the cheaper: a city's list up to d2 holds about 2 n / open entries, so m (2 n / open)
        // entries against the closed x open pairs
        if (u->X && u->sparse && 2.0 * u->m * n < (double)(n - u->nopen) * u->nopen * u->nopen) {   // the sparse swap scan (UFLP_SPARSE): a swap's change is A[fi] + B[fr] - X[fi, fr], with
            // A = f - S over the closed and B = S - f over the open, and X >= 0 nonzero only where fi is nearer than d2 to a
            // city whose nearest is fr; so the best swap is the better of the best A plus the best B (X taken as 0, exact
            // where X is 0 and an upper bound elsewhere) and the pairs X names, found from each city's sorted list up to d2
            long bA = UF_BIG, bB = UF_BIG, gA = UF_BIG, gB = UF_BIG; int iA = -1, iB = -1, jA = -1, jB = -1;
            for (int i = 0; i < n; i++) {
                int t = u->tabu[i] > u->step; long v; u->work++;
                if (u->open[i]) { v = u->S[i] - u->f[i]; if (v < gB) { gB = v; jB = i; } if (!t && v < bB) { bB = v; iB = i; } }
                else { v = (long)u->f[i] - u->S[i]; if (v < gA) { gA = v; jA = i; } if (!t && v < bA) { bA = v; iA = i; } }
            }
#define UF_CAND(fi_, fr_, d_, adm_) do { long d__ = (d_); if (adm_) { if (pick < 0 || d__ < bd) { pick = fi_; pr = fr_; bd = d__; ties = 1; } \
                else if (d__ == bd && uf_below(u, ++ties) == 0) { pick = fi_; pr = fr_; } } } while (0)
            if (iA >= 0 && iB >= 0) UF_CAND(iA, iB, bA + bB, 1);
            if (jA >= 0 && jB >= 0 && (jA != iA || jB != iB)) UF_CAND(jA, jB, gA + gB, u->cost + gA + gB < u->best);
            for (int j = 0; j < u->m; j++) {
                int fr = u->i1[j]; long d2 = u->d2[j]; const int *o = u->ord + (long)j * n;
                int tr = u->tabu[fr] > u->step;
                for (int k = 0; k < n; k++) {
                    int fi = o[k]; u->work++;
                    if (u->c[(long)fi * u->m + j] >= d2) break;
                    if (u->open[fi]) continue;
                    long d = uf_sdelta(u, fi, fr); u->evals++;
                    UF_CAND(fi, fr, d, !((tr || u->tabu[fi] > u->step) && u->cost + d >= u->best));
                }
            }
#undef UF_CAND
        } else if (u->X) {
            int no = 0, nc = 0, *op = u->sl, *cl = u->sl + n;
            for (int i = 0; i < n; i++) { if (u->open[i]) op[no++] = i; else cl[nc++] = i; } u->work += n;
            for (int a = 0; a < nc; a++) {
                int fi = cl[a], ti = u->tabu[fi] > u->step;
                for (int b = 0; b < no; b++) {
                    int fr = op[b]; long d = uf_sdelta(u, fi, fr); u->evals++; u->work++;
                    if ((ti || u->tabu[fr] > u->step) && u->cost + d >= u->best) continue;
                    if (pick < 0 || d < bd) { pick = fi; pr = fr; bd = d; ties = 1; }
                    else if (d == bd && uf_below(u, ++ties) == 0) { pick = fi; pr = fr; }
                }
            }
        }
        if (pick < 0) { u->step++; continue; }
        if (pr < 0) {
            uf_flip(u, pick);
            u->tabu[pick] = u->step + u->tmin + uf_below(u, u->tmax - u->tmin + 1); u->step++;
        } else {
            uf_flip(u, pick); uf_flip(u, pr);
            u->tabu[pick] = u->tabu[pr] = u->step + u->tmin + uf_below(u, u->tmax - u->tmin + 1); u->step++;
        }
        if (u->cost < u->best) { u->best = u->cost; memcpy(u->bopen, u->open, n); }
    }
    return u->best;
}
// The p-median: a walk made as locate's, then X allocated and a uniformly random p-subset loaded (1 <= p < n)
void *pfa_pmed_new(int n, int m, const int *f, const int *c, const int *ord, uint64_t seed, int p, int tmin, int tmax) {
    Uf *u = pfa_uflp_new(n, m, f, c, ord, seed, tmin, tmax); int *ix = malloc(sizeof(int) * n);
    u->X = calloc((size_t)n * n, sizeof(long));
    for (int i = 0; i < n; i++) { ix[i] = i; u->start[i] = 0; }
    for (int k = 0; k < p; k++) { int r = k + uf_below(u, n - k), t = ix[k]; ix[k] = ix[r]; ix[r] = t; u->start[ix[k]] = 1; }
    free(ix); uf_load(u, u->start); u->best = u->cost; memcpy(u->bopen, u->open, n);
    return u;
}
void pfa_pmed_state(void *h, unsigned char *open, long *S, long *X) { Uf *u = h; pfa_uflp_state(h, open, S); memcpy(X, u->X, sizeof(long) * (size_t)u->n * u->n); }
int pfa_pmed_swap(void *h, int fi, int fr, long *delta) {   // fi in, fr out; refused (0) unless fi is closed and fr open
    Uf *u = h; if (u->open[fi] || !u->open[fr]) return 0;
    *delta = u->S[fr] - u->S[fi] - u->X[(long)fi * u->n + fr]; uf_flip(u, fi); uf_flip(u, fr); return 1;
}
// The move: swap tabu steps until the counted work has grown by `left` (one step at least; a step is never cut), the
// walk's best cost returned. Each step the best pair whose facilities are not tabu, or a tabu one that would beat the
// walk's best, ties uniform; with none admissible, the best pair; both facilities then tabu for one tenure.
long pfa_pmed_slice(void *h, long left) {
    Uf *u = h; int n = u->n, no = 0, nc = 0; long until = u->work + left; int *op = malloc(sizeof(int) * n), *cl = malloc(sizeof(int) * n);
    while (u->work < until) {
        no = nc = 0; for (int i = 0; i < n; i++) { if (u->open[i]) op[no++] = i; else cl[nc++] = i; } u->work += n;
        int bi = -1, br = -1, ties = 0; long bd = 0;
        for (int all = 0; all < 2 && bi < 0; all++)   // the second pass, tabu ignored, only when no pair was admissible
            for (int a = 0; a < nc; a++) {
                int fi = cl[a]; const long *x = u->X + (long)fi * n; long g = u->S[fi]; int ti = !all && u->tabu[fi] > u->step;
                for (int b = 0; b < no; b++) {
                    int fr = op[b]; long d = u->S[fr] - g - x[fr]; u->evals++; u->work++;
                    if ((ti || (!all && u->tabu[fr] > u->step)) && u->cost + d >= u->best) continue;   // tabu, unless it beats the walk's best
                    if (bi < 0 || d < bd) { bi = fi; br = fr; bd = d; ties = 1; } else if (d == bd && uf_below(u, ++ties) == 0) { bi = fi; br = fr; }
                }
            }
        uf_flip(u, bi); uf_flip(u, br);
        u->tabu[bi] = u->tabu[br] = u->step + u->tmin + uf_below(u, u->tmax - u->tmin + 1); u->step++;
        if (u->cost < u->best) { u->best = u->cost; memcpy(u->bopen, u->open, n); }
    }
    free(op); free(cl); return u->best;
}
// The kick (locate's UFLP_KICK; iterated local search's kick): from the loaded state, L moves (L uniform in [kmin, kmax],
// returned), each drawn uniformly from the whole move set of the swap walk (the flip of any facility, the last open one
// never closed, or the swap of any closed fi with any open fr), with no target; then the walk's best is set to the kicked
// state, as a load sets it, so the descent starts there. The swap must be on (sl is its scratch).
int pfa_uflp_kick(void *h, int kmin, int kmax) {
    Uf *u = h; int n = u->n, *op = u->sl, *cl = u->sl + n, made = 0;
    if (!u->X) abort();
    int len = kmin + uf_below(u, kmax - kmin + 1);
    if (n < 2) len = 0;   // n = 1: no move exists (the last open facility is never closed, and there is no swap)
    while (made < len) {
        int no = 0, nc = 0;
        for (int i = 0; i < n; i++) { if (u->open[i]) op[no++] = i; else cl[nc++] = i; }
        u->work += n;
        int r = uf_below(u, n + nc * no);
        if (r < n) { if (u->open[r] && u->nopen == 1) continue; uf_flip(u, r); }
        else { r -= n; uf_flip(u, cl[r / no]); uf_flip(u, op[r % no]); }
        made++;
    }
    u->best = u->cost; memcpy(u->bopen, u->open, n); return len;
}
// The descent: the tabu walk's steps from the loaded state, its tabu cleared, until `stall` steps in a row have not
// lowered the walk's best or `cap` steps; the best returned.
long pfa_uflp_descend(void *h, int stall, int cap) {
    Uf *u = h; memset(u->tabu, 0, sizeof(long) * u->n);
    long s0 = u->step, last = u->step, b = u->best;
    while (u->step - last < stall && u->step - s0 < cap) { long nb = pfa_uflp_slice(h, 1); if (nb < b) { b = nb; last = u->step; } }
    return b;
}
