// The resource-constrained project: activities with durations and requests of renewable resources, precedence arcs,
// the makespan minimised. The state is a precedence-feasible activity list; the decoder is the serial
// schedule-generation scheme (each activity in list order at its earliest precedence- and resource-feasible start,
// against a time profile of each resource), every pass one schedule in the field's count (Kolisch and Hartmann). The
// move is a genetic algorithm whose generations alternate direction (the bidirectional evolution of the two-phase GA,
// arXiv 2506.21915, p. 5) with forward-backward improvement (FBI, justification) on every child:
//   - a child: Hartmann's two-point crossover of two parents drawn uniformly, one shift of an activity inside its
//     precedence window, and an adjacent swap of an unrelated pair tried at every position with probability pmut;
//     on even generations on the forward lists, decoded forward; on odd generations on the reversed lists of the
//     reversed project, decoded backward and justified forward (the forward SGS in order of its starts); then FBI;
//   - with probability peak/100 the crossover is instead the peak crossover (Valls et al. 2008; an import): the
//     father's window of highest resource utilisation kept in his order, the rest in the mother's (pj_peak);
//   - with slack > 0, a child's first decode (forward, or backward on odd generations) is relaxed: an activity may
//     start early by overloading a resource at a penalty (pj_rssgs); FBI, or the forward justification, then restores a
//     feasible schedule; the penalty steered at each generation's end toward a share `slack` of relaxed decodes with
//     no overload;
//   - with drop > 0 (the plain project), a child whose first decode (forward, or backward and justified forward)
//     exceeds the population's worst makespan by more than a share `drop` is dropped before FBI, its decodes counted;
//   - survival: the best `pop` of parents and children with distinct schedules, children winning ties, at each
//     generation's end and at each slice's end (on a partial generation: the result depends on where the loop cuts the
//     slices);
//   - the initial population by regret-based biased random sampling on the latest finish times (alpha > 0; uniform at 0).
// Driven from anneal.py as one move of loop.c's loop: pfa_project_new(), pfa_project_slice() (a slice of counted work,
// capped at a count of schedules), pfa_project_take() (the hand-over), pfa_project_free(); the first state, the
// latest-finish-time priority list and its decode, pfa_project_first(); a list's schedule, pfa_project_decode().
// The clock is counted work: profile cells read and written, arcs read, list entries placed. The generator is the
// handle's own (xorshift), so two runs in one process share nothing. The activities must be labelled in a
// topological order (anneal.py relabels them) and the first and the last of every list must be fixed: a unique
// source and a unique sink (anneal.py adds them where the project has none), at least three activities.
// Alternatives (as, al: CSR, NULL none): an activity with a list holds one unit of one listed resource over its run
// (the multi-skill project: workers of capacity 1, each able to do some activities); the SGS gives it the listed
// resource free earliest, ties to the one left least idle just before, then the first listed; the decoder clears only
// the cells it wrote; no relaxed decodes (slack 0).
// Modes (ms: CSR into mdur, mreq, mnr; NULL: one each): every list carries a mode per activity (Hartmann's encoding),
// the decoders reading its durations and requests; a child's modes one-point from its parents by activity, each
// activity's mode redrawn with probability pmut, then walked to no nonrenewable excess (pj_repair), else the mother's.
// The loop's state is then the list followed by the modes.
// Time lags (lag: n x n, NULL none): lag[a * n + b] the least S_b - S_a over every path of the generalized
// precedences (PJ_NOLAG: no path), the list's arcs those of positive lag. The SGS puts an activity at its earliest
// resource-feasible start from the scheduled ones' lags; past its latest start the scheduled activities that bind
// take later lower bounds (spread through the matrix) and the decode restarts (the unscheduling step of Franck,
// Neumann and Schwindt, simplified), at most 2 + n / 5 restarts, then the violation is kept: a decode with one
// returns 2 H plus it. Backward decodes read the lags through finish times (D'[b][a] = D[a][b] + d_b - d_a).
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

typedef struct {
    int n, K, H;                      // activities, resources, horizon (the sum of durations)
    const int *dur, *req, *cap;       // dur[n], req[n*K], cap[K]
    const int *ps, *pl, *ss, *sl;     // predecessors and successors, CSR: ps[n+1] into pl, ss[n+1] into sl
    int *use;                         // K*(H+1), the profile
    long count;                       // schedules generated
    long work;                        // counted work
    uint64_t *rs;                     // the generator's state (the handle's; shared by the reversed project's copy)
    const int *as, *al;               // alternatives, CSR (NULL: none)
    int *res;                         // n: the resource each activity with alternatives holds
    const int *ms, *mdur, *mreq, *mnr, *stock; int Kn;   // modes (CSR, NULL: none): durations, requests, nonrenewable use
    const int *lag; int *lb;          // time lags (NULL: none), lower bounds for retries
    double end;                       // the process-CPU deadline (0: none); a decode with lags past it is cut
} PjP;

#define PJ_CUT (1 << 28)
static inline int pj_late(const PjP *p) { return p->end > 0 && cpu_now() >= p->end; }

#define PJ_NOLAG (-(1 << 29))

static inline int pj_below(PjP *p, int m) { return rng_mod(p->rs, m); }

// The serial SGS over `list` on the graph whose "before" sets are (bs, bl); start[] and finish[] out; the makespan.
static int pj_alt(PjP *p, int a, int es, int d);

// the lag from a to b as the decode reads it (backward: through finish times)
static inline int pj_lag(const PjP *p, int a, int b, int back) {
    if (!back) return p->lag[(long)a * p->n + b];
    int l = p->lag[(long)b * p->n + a];
    return l == PJ_NOLAG ? l : l + p->dur[a] - p->dur[b];
}

// The serial SGS with time lags (see the head); back: on the reversed project.
static int pj_lag_ssgs(PjP *p, const int *list, int back, int *start, int *finish) {
    int n = p->n, K = p->K, H = p->H, mk = 0, *lb = p->lb, tries = 2 + n / 5; long viol = 0;
    for (int a = 0; a < n; a++) lb[a] = 0;
    for (int r = 0;; r++) {
        if (pj_late(p)) { p->count++; return 2 * H + PJ_CUT; }   // read before each pass: cut, above any decode
        int again = 0; mk = 0; viol = 0;
        p->work += K * (H + 1);
        for (int i = 0; i < n && !again; i++) {
            int a = list[i], es = lb[a], ls = 1 << 30, d = p->dur[a];
            for (int j = 0; j < i; j++) {
                int b = list[j], l = pj_lag(p, b, a, back);
                if (l != PJ_NOLAG && start[b] + l > es) es = start[b] + l;
                l = pj_lag(p, a, b, back);
                if (l != PJ_NOLAG && start[b] - l < ls) ls = start[b] - l;
            }
            p->work += 1 + 2 * i;
            int t = es;
            for (;;) {
                if (t + d > H) break;
                int bad = -1;
                for (int tau = t; tau < t + d && bad < 0; tau++)
                    for (int k = 0; k < K; k++) {
                        p->work++;
                        int r = p->req[a * K + k];
                        if (r && p->use[k * (H + 1) + tau] + r > p->cap[k]) { bad = tau; break; }
                    }
                if (bad < 0) break;
                t = bad + 1;
            }
            if (t > ls && r < tries) {   // the binding scheduled ones later by what a lacks, then a fresh decode
                for (int j = 0; j < i; j++) {
                    int b = list[j], l = pj_lag(p, a, b, back);
                    if (l == PJ_NOLAG || start[b] - l >= t || t + l <= lb[b]) continue;
                    lb[b] = t + l;
                    for (int x = 0; x < n; x++) {
                        int lx = pj_lag(p, b, x, back);
                        if (lx != PJ_NOLAG && lb[b] + lx > lb[x]) lb[x] = lb[b] + lx;
                    }
                    p->work += n;
                }
                again = 1; break;
            }
            if (t > ls) viol += t - ls;
            if (t + d > H) { viol += t + d - H; t = H - d; }
            for (int k = 0; k < K; k++) {
                int q = p->req[a * K + k];
                if (q) { for (int tau = t; tau < t + d; tau++) p->use[k * (H + 1) + tau] += q; p->work += d; }
            }
            start[a] = t; finish[a] = t + d; if (finish[a] > mk) mk = finish[a];
        }
        // The profile starts empty. Even a pass cut for a retry only wrote time slots below mk.
        for (int k = 0; k < K; k++) memset(p->use + (long)k * (H + 1), 0, sizeof(int) * mk);
        if (!again) break;
    }
    p->count++;
    return viol ? 2 * H + (int)(viol < PJ_CUT ? viol : PJ_CUT) : mk;
}

static int pj_ssgs(PjP *p, const int *list, const int *bs, const int *bl, int *start, int *finish) {
    int n = p->n, K = p->K, H = p->H, mk = 0;
    if (p->lag) return pj_lag_ssgs(p, list, bs != p->ps, start, finish);
    if (!p->as) memset(p->use, 0, sizeof(int) * K * (H + 1));
    for (int i = 0; i < n; i++) {
        int a = list[i], es = 0, d = p->dur[a];
        for (int e = bs[a]; e < bs[a + 1]; e++) if (finish[bl[e]] > es) es = finish[bl[e]];
        p->work += 1 + (bs[a + 1] - bs[a]);
        int t = es;
        if (p->as && p->as[a + 1] > p->as[a]) {
            t = pj_alt(p, a, es, d);
        } else if (d > 0) {
            for (;;) {
                int bad = -1;
                for (int tau = t; tau < t + d && bad < 0; tau++)
                    for (int k = 0; k < K; k++) {
                        p->work++;
                        if (p->req[a * K + k] && p->use[k * (H + 1) + tau] + p->req[a * K + k] > p->cap[k]) { bad = tau; break; }
                    }
                if (bad < 0) break;
                t = bad + 1;
            }
            for (int k = 0; k < K; k++) if (p->req[a * K + k]) { for (int tau = t; tau < t + d; tau++) p->use[k * (H + 1) + tau] += p->req[a * K + k]; p->work += d; }
        }
        start[a] = t; finish[a] = t + d; if (finish[a] > mk) mk = finish[a];
    }
    p->count++;
    if (!p->as) p->work += K * (H + 1);   // the profile cleared
    else for (int a = 0; a < n; a++) {   // the cells written cleared
        for (int k = 0; k < K; k++)
            if (p->as[a + 1] > p->as[a] ? k == p->res[a] : p->req[a * K + k] != 0) {
                memset(p->use + k * (H + 1) + start[a], 0, sizeof(int) * p->dur[a]); p->work += 1 + p->dur[a];
            }
    }
    return mk;
}

// An activity with alternatives at its earliest start from es at which one listed resource has a free unit over
// [t, t + d); that resource (on a tie the least idle before t, then the first listed) into res[a], the unit taken;
// the start returned.
static int pj_alt(PjP *p, int a, int es, int d) {
    int H = p->H, bt = 1 << 30, bk = -1, bg = 0;
    for (int e = p->as[a]; e < p->as[a + 1]; e++) {
        int k = p->al[e], c = p->cap[k], *u = p->use + k * (H + 1), t = es;
        for (int tau = t; tau < t + d && t <= bt; tau++) {
            p->work++;
            if (u[tau] >= c) t = tau + 1;
        }
        if (t > bt) continue;
        int g = 0;   // the idle time it leaves before t, the least kept on a tie
        while (t - g - 1 >= 0 && u[t - g - 1] < c && (t < bt || g < bg)) g++;
        p->work += g;
        if (t < bt || g < bg) { bt = t; bk = k; bg = g; }
    }
    int *u = p->use + bk * (H + 1);
    for (int tau = bt; tau < bt + d; tau++) u[tau]++;
    p->work += d; p->res[a] = bk;
    return bt;
}

// The relaxed serial SGS: as pj_ssgs, but an activity may start before its earliest resource-feasible start t* at the
// t in [es, t*) of least t + lam * (the overload it adds: the units above each capacity, over the capacity, summed over
// its run), when that is below t*; the profile may then exceed the capacities. The overload added over all activities
// into *over (0: the schedule pj_ssgs gives); cw, H + 1 doubles of scratch. One schedule in the count.
static int pj_rssgs(PjP *p, const int *list, const int *bs, const int *bl, int *start, int *finish, double lam, double *cw, double *over) {
    int n = p->n, K = p->K, H = p->H, mk = 0; double ov = 0;
    memset(p->use, 0, sizeof(int) * K * (H + 1));
    for (int i = 0; i < n; i++) {
        int a = list[i], es = 0, d = p->dur[a];
        for (int e = bs[a]; e < bs[a + 1]; e++) if (finish[bl[e]] > es) es = finish[bl[e]];
        p->work += 1 + (bs[a + 1] - bs[a]);
        int t = es;
        if (d > 0) {
            for (;;) {
                int bad = -1;
                for (int tau = t; tau < t + d && bad < 0; tau++)
                    for (int k = 0; k < K; k++) {
                        p->work++;
                        if (p->req[a * K + k] && p->use[k * (H + 1) + tau] + p->req[a * K + k] > p->cap[k]) { bad = tau; break; }
                    }
                if (bad < 0) break;
                t = bad + 1;
            }
            if (t > es) {   // cw[tau - es]: the overload one unit of the run at tau adds; the window sums slid over [es, t)
                int ts = t, span = ts - es + d - 1; double w = 0, bs_ = ts, bw = 0;
                for (int q = 0; q < span; q++) {
                    double c = 0; int tau = es + q;
                    for (int k = 0; k < K; k++) {
                        int r = p->req[a * K + k]; if (!r) continue;
                        int u = p->use[k * (H + 1) + tau], cp = p->cap[k], o0 = u > cp ? u - cp : 0, o1 = u + r > cp ? u + r - cp : 0;
                        c += (double)(o1 - o0) / cp;
                    }
                    cw[q] = c;
                }
                p->work += (long)span * K;
                for (int q = 0; q < d; q++) w += cw[q];
                for (int u = es; u < ts; u++) {
                    if (u > es) w += cw[u - es + d - 1] - cw[u - es - 1];
                    if (u + lam * w < bs_) { bs_ = u + lam * w; t = u; bw = w; }
                }
                if (t == ts) bw = 0;
                ov += bw;
            }
            for (int k = 0; k < K; k++) if (p->req[a * K + k]) { for (int tau = t; tau < t + d; tau++) p->use[k * (H + 1) + tau] += p->req[a * K + k]; p->work += d; }
        }
        start[a] = t; finish[a] = t + d; if (finish[a] > mk) mk = finish[a];
    }
    p->count++; p->work += K * (H + 1);
    *over = ov;
    return mk;
}

// the sort keys of qsort's comparators, one set per thread
static _Thread_local const int *pj_k1, *pj_k2, *pj_k3;
static int pj_desc(const void *x, const void *y) {   // finish desc, start desc, position desc
    int a = *(const int *)x, b = *(const int *)y;
    if (pj_k1[a] != pj_k1[b]) return pj_k1[b] - pj_k1[a];
    if (pj_k2[a] != pj_k2[b]) return pj_k2[b] - pj_k2[a];
    return pj_k3[b] - pj_k3[a];
}
static int pj_asc(const void *x, const void *y) {    // start asc, finish asc, position asc
    int a = *(const int *)x, b = *(const int *)y;
    if (pj_k1[a] != pj_k1[b]) return pj_k1[a] - pj_k1[b];
    if (pj_k2[a] != pj_k2[b]) return pj_k2[a] - pj_k2[b];
    return pj_k3[a] - pj_k3[b];
}
static int pj_back_key(const void *x, const void *y) {   // start asc, finish asc, position asc
    int a = *(const int *)x, b = *(const int *)y;
    if (pj_k1[a] != pj_k1[b]) return pj_k1[a] - pj_k1[b];
    if (pj_k2[a] != pj_k2[b]) return pj_k2[a] - pj_k2[b];
    return pj_k3[a] - pj_k3[b];
}

// FBI on `list` (rewritten in place with the forward pass's order): a backward SSGS on the reversed project, the
// activities in order of decreasing finish, then a forward SSGS in order of increasing backward start; two schedules,
// the forward makespan returned (never longer than the schedule it started from).
static int pj_fbi(PjP *p, int *list, int *start, int *finish, int v0) {
    int n = p->n; int *pos = malloc(sizeof(int) * n), *order = malloc(sizeof(int) * n), *s2 = malloc(sizeof(int) * n), *f2 = malloc(sizeof(int) * n);
    for (int i = 0; i < n; i++) pos[list[i]] = i, order[i] = list[i];
    pj_k1 = finish; pj_k2 = start; pj_k3 = pos; qsort(order, n, sizeof(int), pj_desc);
    int mkb = pj_ssgs(p, order, p->ss, p->sl, s2, f2);   // backward: the reversed project, successors come first
    for (int i = 0; i < n; i++) { int b = s2[i]; s2[i] = mkb - f2[i]; f2[i] = mkb - b; }   // its real-time starts and finishes
    for (int i = 0; i < n; i++) pos[order[i]] = n - 1 - i;
    pj_k1 = s2; pj_k2 = f2; pj_k3 = pos; qsort(order, n, sizeof(int), pj_asc);
    if (p->lag) memcpy(s2, start, sizeof(int) * n), memcpy(f2, finish, sizeof(int) * n);
    int mk = pj_ssgs(p, order, p->ps, p->pl, start, finish);
    if (p->lag && mk > v0) {   // with lags no pass is sure to keep the schedule: the one it started from (v0) kept
        memcpy(start, s2, sizeof(int) * n); memcpy(finish, f2, sizeof(int) * n); mk = v0;
    } else memcpy(list, order, sizeof(int) * n);
    free(pos); free(order); free(s2); free(f2);
    return mk;
}

// A random precedence-feasible list: each next activity drawn among the eligible ones.
static void pj_random_list(PjP *p, int *list) {
    int n = p->n; int *np = malloc(sizeof(int) * n), *el = malloc(sizeof(int) * n), ne = 0;
    for (int a = 0; a < n; a++) { np[a] = p->ps[a + 1] - p->ps[a]; if (!np[a]) el[ne++] = a; }
    for (int i = 0; i < n; i++) {
        int j = pj_below(p, ne), a = el[j]; el[j] = el[--ne]; list[i] = a;
        for (int e = p->ss[a]; e < p->ss[a + 1]; e++) if (--np[p->sl[e]] == 0) el[ne++] = p->sl[e];
    }
    free(np); free(el);
}

// A biased random list: each next activity drawn among the eligible ones with probability proportional to
// (1 + the largest latest finish among them less its own)^alpha (regret-based biased random sampling on the latest
// finish times lf).
static void pj_biased_list(PjP *p, int *list, const int *lf, double alpha) {
    int n = p->n; int *np = malloc(sizeof(int) * n), *el = malloc(sizeof(int) * n), ne = 0; double *w = malloc(sizeof(double) * n);
    for (int a = 0; a < n; a++) { np[a] = p->ps[a + 1] - p->ps[a]; if (!np[a]) el[ne++] = a; }
    for (int i = 0; i < n; i++) {
        int mx = 0; double tot = 0;
        for (int j = 0; j < ne; j++) if (lf[el[j]] > mx) mx = lf[el[j]];
        for (int j = 0; j < ne; j++) { w[j] = alpha == 1 ? 1.0 + mx - lf[el[j]] : pow(1.0 + mx - lf[el[j]], alpha); tot += w[j]; }
        double u = rng_unit(p->rs) * tot; int j = 0;
        while (j < ne - 1 && (u -= w[j]) >= 0) j++;
        int a = el[j]; el[j] = el[--ne]; list[i] = a;
        for (int e = p->ss[a]; e < p->ss[a + 1]; e++) if (--np[p->sl[e]] == 0) el[ne++] = p->sl[e];
        p->work += 1 + 2 * ne;
    }
    free(np); free(el); free(w);
}

// shift: the activity at a random inner position to a random position in its precedence window
static void pj_shift(PjP *p, int *list, int *pos) {
    int n = p->n, i = 1 + pj_below(p, n - 2), a = list[i], lo = 0, hi = n - 1;
    for (int e = p->ps[a]; e < p->ps[a + 1]; e++) if (pos[p->pl[e]] + 1 > lo) lo = pos[p->pl[e]] + 1;
    for (int e = p->ss[a]; e < p->ss[a + 1]; e++) if (pos[p->sl[e]] - 1 < hi) hi = pos[p->sl[e]] - 1;
    if (hi <= lo) return;
    int j = lo + pj_below(p, hi - lo + 1);
    if (j < i) { memmove(list + j + 1, list + j, sizeof(int) * (i - j)); list[j] = a; }
    else if (j > i) { memmove(list + i, list + i + 1, sizeof(int) * (j - i)); list[j] = a; }
    for (int k = 0; k < n; k++) pos[list[k]] = k;
}

static int pj_related(PjP *p, int a, int b) {   // a direct arc a -> b (a list's adjacent pair needs no more)
    for (int e = p->ss[a]; e < p->ss[a + 1]; e++) if (p->sl[e] == b) return 1;
    return 0;
}

// two-point crossover (Hartmann): [0, q1) from the mother, then the father's order of the rest up to q2, then the
// mother's order of what remains; precedence-feasible when both parents are
static void pj_crossover(PjP *p, const int *m, const int *f, int *child, unsigned char *used) {
    int n = p->n, q1 = pj_below(p, n + 1), q2 = pj_below(p, n + 1), c = 0;
    if (q1 > q2) { int t = q1; q1 = q2; q2 = t; }
    memset(used, 0, n);
    for (int i = 0; i < q1; i++) { child[c++] = m[i]; used[m[i]] = 1; }
    for (int i = 0; i < n && c < q2; i++) if (!used[f[i]]) { child[c++] = f[i]; used[f[i]] = 1; }
    for (int i = 0; i < n && c < n; i++) if (!used[m[i]]) { child[c++] = m[i]; used[m[i]] = 1; }
}

typedef struct {
    PjP p; uint64_t rs; int pop, np, best, started, peak; long gen; double pmut;
    int *L, *mk, *st, *fi, *pos, *idx, *tmp, *bestL; unsigned char *used;
    int *S, *S2, *lf; double *ru, alpha;          // each list's forward starts (S2 survival's copy), the utilisation profile
    double slack, lam, *cw; long nrel, nfeas;   // relaxed decodes: target feasible share (0 off), the penalty, scratch, tallies
    double drop;                                // a child's first decode above the worst by this share: dropped before FBI
    int *M, *D, *R, *tM, *tD, *tR, *bestM, *multi, *last, nmulti; long *nu;   // modes: each list's, its durations and requests
} PjGA;

// list i's durations and requests from its modes, made the decoders' own
static void pj_on(PjGA *g, int i) {
    PjP *p = &g->p; int n = p->n, K = p->K, *m = g->M + (long)i * n, *d = g->D + (long)i * n, *r = g->R + (long)i * n * K;
    for (int a = 0; a < n; a++) { d[a] = p->mdur[m[a]]; memcpy(r + (long)a * K, p->mreq + (long)m[a] * K, sizeof(int) * K); }
    p->work += n; p->dur = d; p->req = r;
}

static double pj_excess(PjP *p, const long *u) {   // nonrenewable use over the stock, each resource over its stock
    double e = 0;
    for (int k = 0; k < p->Kn; k++) if (u[k] > p->stock[k]) e += (double)(u[k] - p->stock[k]) / (p->stock[k] > 0 ? p->stock[k] : 1);
    return e;
}

// modes m walked to no nonrenewable excess: each step the change of one activity's mode of least excess over all
// activities not changed in the last 5 steps (ties drawn); 1 when none is left within 50 n steps
static int pj_repair(PjGA *g, int *m) {
    PjP *p = &g->p; int n = p->n, Kn = p->Kn, *last = g->last; long *u = g->nu;
    for (int k = 0; k < Kn; k++) u[k] = 0;
    for (int a = 0; a < n; a++) { last[a] = -6; for (int k = 0; k < Kn; k++) u[k] += p->mnr[(long)m[a] * Kn + k]; }
    p->work += (long)n * Kn;
    double ex = pj_excess(p, u);
    for (int step = 0; step < 50 * n && ex > 0; step++) {
        int ba = -1, bq = -1, cnt = 0; double be = 1e300;
        for (int i = 0; i < g->nmulti; i++) {
            int a = g->multi[i];
            if (last[a] >= step - 5) continue;
            for (int k = 0; k < Kn; k++) u[k] -= p->mnr[(long)m[a] * Kn + k];
            for (int q = p->ms[a]; q < p->ms[a + 1]; q++) {
                if (q == m[a]) continue;
                for (int k = 0; k < Kn; k++) u[k] += p->mnr[(long)q * Kn + k];
                double e = pj_excess(p, u);
                for (int k = 0; k < Kn; k++) u[k] -= p->mnr[(long)q * Kn + k];
                if (e < be - 1e-12) { be = e; ba = a; bq = q; cnt = 1; }
                else if (e < be + 1e-12 && pj_below(p, ++cnt) == 0) { ba = a; bq = q; }
            }
            for (int k = 0; k < Kn; k++) u[k] += p->mnr[(long)m[a] * Kn + k];
            p->work += (long)(p->ms[a + 1] - p->ms[a]) * Kn;
        }
        if (ba < 0) break;
        for (int k = 0; k < Kn; k++) u[k] += p->mnr[(long)bq * Kn + k] - p->mnr[(long)m[ba] * Kn + k];
        m[ba] = bq; last[ba] = step; ex = be;
    }
    return ex <= 0;
}

// child c's modes: one-point by activity from mother jm and father jf, each multi-mode activity redrawn with
// probability pmut, repaired, else the mother's
static void pj_child_modes(PjGA *g, int jm, int jf, int c) {
    PjP *p = &g->p; int n = p->n, q = pj_below(p, n + 1), *m = g->M + (long)c * n;
    const int *mm = g->M + (long)jm * n, *mf = g->M + (long)jf * n;
    for (int a = 0; a < n; a++) m[a] = a < q ? mm[a] : mf[a];
    for (int i = 0; i < g->nmulti; i++)
        if (rng_unit(p->rs) < g->pmut) { int a = g->multi[i]; m[a] = p->ms[a] + pj_below(p, p->ms[a + 1] - p->ms[a]); }
    if (!pj_repair(g, m)) memcpy(m, mm, sizeof(int) * n);
}

// The peak crossover: in the father's schedule fs (makespan fm), the window of length l in [fm/10, fm/2] with the
// highest resource utilisation (the requests over the capacities, summed); the child is the mother's order of the
// activities the father starts before the window, the father's order of those he starts inside it, the mother's
// order of the rest. Precedence-feasible: the father's starts never decrease along an arc, each group's order is.
static void pj_peak(PjGA *g, const int *m, const int *f, const int *fs, int fm, int *child) {
    PjP *p = &g->p; int n = p->n, K = p->K; double *ru = g->ru;
    if (fm < 2 || fm > p->H) { memcpy(child, m, sizeof(int) * n); return; }   // over H: a decode short of the lags
    for (int t = 0; t < fm; t++) ru[t] = 0;
    for (int a = 0; a < n; a++) {
        double r = p->as && p->as[a + 1] > p->as[a];   // an activity with alternatives holds one unit
        for (int k = 0; k < K; k++) r += (double)p->req[a * K + k] / p->cap[k];
        for (int t = fs[a]; t < fs[a] + p->dur[a]; t++) ru[t] += r;
        p->work += 1 + p->dur[a] + K;
    }
    int lo = fm / 10 > 1 ? fm / 10 : 1, hi = fm / 2 > lo ? fm / 2 : lo, l = lo + pj_below(p, hi - lo + 1), t1 = 0;
    double w = 0, bw; for (int t = 0; t < l; t++) w += ru[t]; bw = w;
    for (int t = 1; t + l <= fm; t++) { w += ru[t + l - 1] - ru[t - 1]; if (w > bw) { bw = w; t1 = t; } }
    p->work += fm;
    int c = 0;
    for (int i = 0; i < n; i++) if (fs[m[i]] < t1) child[c++] = m[i];
    for (int i = 0; i < n; i++) if (fs[f[i]] >= t1 && fs[f[i]] < t1 + l) child[c++] = f[i];
    for (int i = 0; i < n; i++) if (fs[m[i]] >= t1 + l) child[c++] = m[i];
}

// with lags the horizon: twice the sum over activities of the larger of its duration and its longest lag out
static void pj_lag_on(PjP *p, const int *lag) {
    int n = p->n; p->lag = lag; p->lb = malloc(sizeof(int) * n);
    long h = 0;
    for (int a = 0; a < n; a++) {
        int m = p->dur[a];
        for (int b = 0; b < n; b++) if (lag[(long)a * n + b] > m) m = lag[(long)a * n + b];
        h += m;
    }
    p->H = (int)(2 * h + 1);
}

void *pfa_project_new(int n, int K, const int *dur, const int *req, const int *cap, const int *ps, const int *pl, const int *ss,
                      const int *sl, uint64_t seed, int pop, double pmut, int peak, double slack, double alpha, double drop,
                      const int *as, const int *al, const int *ms, const int *mdur, const int *mreq, int Kn, const int *mnr,
                      const int *stock, const int *m0, const int *lag) {
    PjGA *g = calloc(1, sizeof(PjGA));
    g->p = (PjP){n, K, 0, dur, req, cap, ps, pl, ss, sl, NULL, 0, 0, &g->rs, as, al, malloc(sizeof(int) * n), ms, mdur, mreq, mnr, stock, Kn};
    for (int a = 0; a < n; a++) {   // the horizon: each activity at its longest mode
        int d = dur[a];
        if (ms) for (int q = ms[a]; q < ms[a + 1]; q++) if (mdur[q] > d) d = mdur[q];
        g->p.H += d;
    }
    if (lag) pj_lag_on(&g->p, lag);
    if (ms) {
        long P2 = (long)pop * 2;
        g->M = malloc(sizeof(int) * n * P2); g->D = malloc(sizeof(int) * n * P2); g->R = malloc(sizeof(int) * n * K * P2);
        g->tM = malloc(sizeof(int) * n * pop); g->tD = malloc(sizeof(int) * n * pop); g->tR = malloc(sizeof(int) * n * K * pop);
        g->bestM = malloc(sizeof(int) * n); g->multi = malloc(sizeof(int) * n);
        g->last = malloc(sizeof(int) * n); g->nu = malloc(sizeof(long) * (Kn + 1));
        for (int a = 0; a < n; a++) if (ms[a + 1] - ms[a] > 1) g->multi[g->nmulti++] = a;
        memcpy(g->M, m0, sizeof(int) * n); memcpy(g->bestM, m0, sizeof(int) * n);
    }
    g->p.use = calloc((size_t)K * (g->p.H + 1), sizeof(int));
    g->pop = pop; g->pmut = pmut; g->peak = peak; g->best = 1 << 30;
    g->L = malloc(sizeof(int) * n * pop * 2); g->mk = malloc(sizeof(int) * pop * 2); g->st = malloc(sizeof(int) * n); g->fi = malloc(sizeof(int) * n);
    g->pos = malloc(sizeof(int) * n); g->idx = malloc(sizeof(int) * pop * 2); g->tmp = malloc(sizeof(int) * n * pop); g->bestL = malloc(sizeof(int) * n);
    g->used = malloc(n);
    g->S = malloc(sizeof(int) * n * pop * 2); g->S2 = malloc(sizeof(int) * n * pop); g->ru = malloc(sizeof(double) * (g->p.H + 1));
    g->alpha = alpha; g->lf = malloc(sizeof(int) * n);
    if (alpha > 0) {   // latest finish times from the critical path backward
        int *ef = malloc(sizeof(int) * n), T = 0;
        for (int a = 0; a < n; a++) { ef[a] = 0; for (int e = ps[a]; e < ps[a + 1]; e++) if (ef[pl[e]] > ef[a]) ef[a] = ef[pl[e]]; ef[a] += dur[a]; if (ef[a] > T) T = ef[a]; }
        for (int a = n - 1; a >= 0; a--) { g->lf[a] = T; for (int e = ss[a]; e < ss[a + 1]; e++) if (g->lf[sl[e]] - dur[sl[e]] < g->lf[a]) g->lf[a] = g->lf[sl[e]] - dur[sl[e]]; }
        free(ef);
    }
    g->drop = as || ms || lag ? 0 : drop;
    g->slack = slack; g->lam = 2.0; g->cw = malloc(sizeof(double) * (g->p.H + 1));
    g->rs = seed * 0x9E3779B97F4A7C15ULL + 1; if (!g->rs) g->rs = 1;
    return g;
}
void pfa_project_free(void *h) {
    PjGA *g = h; free(g->p.use); free(g->p.res); free(g->L); free(g->mk); free(g->st); free(g->fi); free(g->pos);
    free(g->idx); free(g->tmp); free(g->bestL); free(g->used); free(g->S); free(g->S2); free(g->ru); free(g->cw);
    free(g->lf); free(g->M); free(g->D); free(g->R); free(g->tM); free(g->tD); free(g->tR); free(g->bestM); free(g->multi);
    free(g->last); free(g->nu); free(g->p.lb); free(g);
}
long pfa_project_work(void *h) { return ((PjGA *)h)->p.work; }
void pfa_project_deadline(void *h, double t) { ((PjGA *)h)->p.end = t; }   // process CPU seconds; 0: none
long pfa_project_count(void *h) { return ((PjGA *)h)->p.count; }

static void pj_survive(PjGA *g, int tot) {   // the best `pop` lists of distinct schedules of tot kept (a stable rank: children win ties)
    int n = g->p.n, pop = g->pop, np = g->np;
    for (int i = 0; i < tot; i++) g->idx[i] = i;
    for (int i = 1; i < tot; i++) { int x = g->idx[i], j = i; while (j > 0 && (g->mk[g->idx[j - 1]] > g->mk[x] || (g->mk[g->idx[j - 1]] == g->mk[x] && g->idx[j - 1] < np && x >= np))) { g->idx[j] = g->idx[j - 1]; j--; } g->idx[j] = x; }
    int keep = 0, *mk2 = malloc(sizeof(int) * pop);
    for (int i = 0; i < tot && keep < pop; i++) {   // no list kept twice
        const int *c = g->L + (long)g->idx[i] * n; int dup = 0;
        const int *cs = g->S + (long)g->idx[i] * n;
        for (int j = 0; j < keep && !dup; j++) dup = mk2[j] == g->mk[g->idx[i]] && !memcmp(g->S2 + (long)j * n, cs, sizeof(int) * n)
                                                     && (!g->M || !memcmp(g->tM + (long)j * n, g->M + (long)g->idx[i] * n, sizeof(int) * n));
        if (dup) continue;
        memcpy(g->tmp + (long)keep * n, c, sizeof(int) * n); memcpy(g->S2 + (long)keep * n, g->S + (long)g->idx[i] * n, sizeof(int) * n);
        if (g->M) {
            long i0 = g->idx[i], K = g->p.K;
            memcpy(g->tM + (long)keep * n, g->M + i0 * n, sizeof(int) * n); memcpy(g->tD + (long)keep * n, g->D + i0 * n, sizeof(int) * n);
            memcpy(g->tR + (long)keep * n * K, g->R + i0 * n * K, sizeof(int) * n * K);
        }
        mk2[keep++] = g->mk[g->idx[i]];
    }
    memcpy(g->L, g->tmp, sizeof(int) * n * keep); memcpy(g->S, g->S2, sizeof(int) * n * keep);
    if (g->M) {
        memcpy(g->M, g->tM, sizeof(int) * n * keep); memcpy(g->D, g->tD, sizeof(int) * n * keep);
        memcpy(g->R, g->tR, sizeof(int) * n * g->p.K * keep);
    } memcpy(g->mk, mk2, sizeof(int) * keep); free(mk2); g->np = keep;
}

// The hand-over: `list` (the loop's best) in place of the population's worst, when lower; one schedule, counted.
// Declined before the population exists. With modes the list is followed by its modes.
int pfa_project_take(void *h, const int *list) {
    PjGA *g = h; PjP *p = &g->p; int n = p->n, K = p->K;
    if (!g->started) return 0;
    if (g->M) { memcpy(g->M + (long)g->np * n, list + n, sizeof(int) * n); pj_on(g, g->np); }   // a free slot's modes
    int v = pj_ssgs(p, list, p->ps, p->pl, g->st, g->fi), w = 0;
    for (int i = 1; i < g->np; i++) if (g->mk[i] > g->mk[w]) w = i;
    if (v >= g->mk[w]) return 0;
    memcpy(g->L + (long)w * n, list, sizeof(int) * n); memcpy(g->S + (long)w * n, g->st, sizeof(int) * n); g->mk[w] = v;
    if (g->M) {
        memcpy(g->M + (long)w * n, list + n, sizeof(int) * n); memcpy(g->D + (long)w * n, g->D + (long)g->np * n, sizeof(int) * n);
        memcpy(g->R + (long)w * n * K, g->R + (long)g->np * n * K, sizeof(int) * n * K);
    }
    if (v < g->best) { g->best = v; memcpy(g->bestL, list, sizeof(int) * n); if (g->M) memcpy(g->bestM, list + n, sizeof(int) * n); }
    return 1;
}

// a child of the reversed project: decoded backward (one schedule), justified forward (one schedule: the forward SGS
// in order of its starts, ties in the order the reversed list gives them, so the sort is the same with any qsort); its
// forward list into out; the forward makespan returned (g->st, g->fi its schedule)
static int pj_back_child(PjGA *g, const int *rev, int *out, int relax) {
    PjP *p = &g->p; int n = p->n; double ov = 0;
    int *s2 = malloc(sizeof(int) * n), *f2 = malloc(sizeof(int) * n), *sr = malloc(sizeof(int) * n), *fr = malloc(sizeof(int) * n);
    int mkb = relax ? pj_rssgs(p, rev, p->ss, p->sl, s2, f2, g->lam, g->cw, &ov) : pj_ssgs(p, rev, p->ss, p->sl, s2, f2);
    if (relax) { g->nrel++; g->nfeas += ov == 0; }
    for (int a = 0; a < n; a++) { sr[a] = mkb - f2[a]; fr[a] = mkb - s2[a]; }
    for (int i = 0; i < n; i++) { out[i] = rev[n - 1 - i]; s2[out[i]] = i; }   // s2 (spent) now each activity's position
    pj_k1 = sr; pj_k2 = fr; pj_k3 = s2; qsort(out, n, sizeof(int), pj_back_key);
    int mk = pj_ssgs(p, out, p->ps, p->pl, g->st, g->fi);
    free(s2); free(f2); free(sr); free(fr);
    return mk;
}

// A slice: children until the counted work has grown by `left` or the schedules generated reach `cap` (the initial
// population first, in the first slice), then survival; the best makespan, its list into best_list. Past the
// deadline no further list is begun.
int pfa_project_slice(void *h, long left, long cap, int *best_list) {
    PjGA *g = h; PjP *p = &g->p; int n = p->n; long until = p->work + left;
    // With lags the forward schedule can stand alone. Reserve both decodes before a backward pass.
    long back_cap = cap - (p->lag != NULL);
    PjP pr = *p; pr.ps = p->ss; pr.pl = p->sl; pr.ss = p->ps; pr.sl = p->pl;   // the reversed project, for the moves' windows
    int *rm = malloc(sizeof(int) * n), *rf = malloc(sizeof(int) * n), *rc = malloc(sizeof(int) * n), *pos = malloc(sizeof(int) * n);
    if (!g->started) {
        g->started = 1;
        for (int i = 0; i < g->pop && p->count < cap && !pj_late(p); i++) {
            int *l = g->L + (long)i * n;
            if (g->M) {   // the first list keeps the given modes, the others draw theirs and are repaired
                int *m = g->M + (long)i * n;
                if (i > 0) {
                    for (int a = 0; a < n; a++) m[a] = p->ms[a] + pj_below(p, p->ms[a + 1] - p->ms[a]);
                    if (!pj_repair(g, m)) memcpy(m, g->M, sizeof(int) * n);
                }
                pj_on(g, i);
            }
            if (g->alpha > 0) pj_biased_list(p, l, g->lf, g->alpha); else pj_random_list(p, l);
            g->mk[i] = pj_ssgs(p, l, p->ps, p->pl, g->st, g->fi);
            if (p->count < back_cap) g->mk[i] = pj_fbi(p, l, g->st, g->fi, g->mk[i]);
            memcpy(g->S + (long)i * n, g->st, sizeof(int) * n);
            if (g->mk[i] < g->best) { g->best = g->mk[i]; memcpy(g->bestL, l, sizeof(int) * n); if (g->M) memcpy(g->bestM, g->M + (long)i * n, sizeof(int) * n); }
            g->np = i + 1;
        }
    }
    while (p->work < until && p->count < cap && !pj_late(p)) {
        int nc = 0, back = g->gen & 1;
        long child_cap = back ? back_cap : cap;
        if (p->count >= child_cap) { pfa_cap_refuse(); break; }
        for (int c = 0; c < g->pop && p->work < until && p->count < child_cap && !pj_late(p); c++) {
            int jm = pj_below(p, g->np), jf = pj_below(p, g->np), *m = g->L + (long)jm * n, *f = g->L + (long)jf * n, *ch = g->L + (long)(g->np + nc) * n, v;
            int peak = g->peak && pj_below(p, 100) < g->peak;
            if (g->M) { pj_child_modes(g, jm, jf, g->np + nc); pj_on(g, jf); }   // the father's requests for the peak
            if (peak) {   // the child in forward order; on odd generations reversed, as the moves below take it
                pj_peak(g, m, f, g->S + (long)jf * n, g->mk[jf], back ? rm : ch);
                if (back) for (int i = 0; i < n; i++) rc[i] = rm[n - 1 - i];
            }
            if (g->M) pj_on(g, g->np + nc);
            if (!back) {
                if (!peak) pj_crossover(p, m, f, ch, g->used);
                for (int k = 0; k < n; k++) g->pos[ch[k]] = k;
                pj_shift(p, ch, g->pos);
                for (int q = 1; q < n - 2; q++)
                    if (rng_unit(p->rs) < g->pmut && !pj_related(p, ch[q], ch[q + 1])) { int x = ch[q]; ch[q] = ch[q + 1]; ch[q + 1] = x; }
                if (g->slack > 0) {   // relaxed; an overloaded schedule the budget cannot repair is no child
                    double ov; v = pj_rssgs(p, ch, p->ps, p->pl, g->st, g->fi, g->lam, g->cw, &ov);
                    g->nrel++; g->nfeas += ov == 0;
                    if (ov > 0 && p->count >= cap) continue;
                } else v = pj_ssgs(p, ch, p->ps, p->pl, g->st, g->fi);
            } else {
                if (!peak) {
                    for (int i = 0; i < n; i++) { rm[i] = m[n - 1 - i]; rf[i] = f[n - 1 - i]; }
                    pj_crossover(p, rm, rf, rc, g->used);
                }
                for (int k = 0; k < n; k++) pos[rc[k]] = k;
                pj_shift(&pr, rc, pos);
                for (int q = 1; q < n - 2; q++)
                    if (rng_unit(p->rs) < g->pmut && !pj_related(&pr, rc[q], rc[q + 1])) { int x = rc[q]; rc[q] = rc[q + 1]; rc[q + 1] = x; }
                v = pj_back_child(g, rc, ch, g->slack > 0);
            }
            if (g->drop > 0 && g->np == g->pop && v > g->mk[g->np - 1] * (1 + g->drop)) continue;
            if (p->count < back_cap) v = pj_fbi(p, ch, g->st, g->fi, v);
            memcpy(g->S + (long)(g->np + nc) * n, g->st, sizeof(int) * n);
            g->mk[g->np + nc] = v; nc++;
            if (v < g->best) { g->best = v; memcpy(g->bestL, ch, sizeof(int) * n); if (g->M) memcpy(g->bestM, g->M + (long)(g->np + nc - 1) * n, sizeof(int) * n); }
        }
        pj_survive(g, g->np + nc);
        g->gen++;
        if (g->slack > 0 && g->nrel >= g->pop / 2) {   // the penalty steered toward the target share of feasible relaxed decodes
            double sh = (double)g->nfeas / g->nrel;
            g->lam *= sh < g->slack ? 1.5 : 1 / 1.5;
            if (g->lam < 1e-3) g->lam = 1e-3; if (g->lam > 1e6) g->lam = 1e6;
            g->nrel = g->nfeas = 0;
        }
    }
    free(rm); free(rf); free(rc); free(pos);
    memcpy(best_list, g->bestL, sizeof(int) * n);
    if (g->M) memcpy(best_list + n, g->bestM, sizeof(int) * n);
    return g->best;
}

// The first state: the latest-finish-time priority list (among the eligible, the one whose latest finish, from the
// critical path backward, is least) into list, decoded once into start; the makespan returned, the decode's counted
// work into *work (one schedule, counted by the caller). end: the process-CPU deadline (0: none); -1 when a decode
// with lags ends past it with no schedule within them (cut).
int pfa_project_first(int n, int K, const int *dur, const int *req, const int *cap, const int *ps, const int *pl, const int *ss,
                      const int *sl, const int *as, const int *al, const int *lag, int *list, int *start,
                      long *work, double end) {
    int *ef = malloc(sizeof(int) * n), *lf = malloc(sizeof(int) * n), *np = malloc(sizeof(int) * n), *done = calloc(n, sizeof(int)), T = 0;
    for (int a = 0; a < n; a++) { ef[a] = 0; for (int e = ps[a]; e < ps[a + 1]; e++) if (ef[pl[e]] > ef[a]) ef[a] = ef[pl[e]]; ef[a] += dur[a]; if (ef[a] > T) T = ef[a]; }
    for (int a = n - 1; a >= 0; a--) { lf[a] = T; for (int e = ss[a]; e < ss[a + 1]; e++) if (lf[sl[e]] - dur[sl[e]] < lf[a]) lf[a] = lf[sl[e]] - dur[sl[e]]; }
    for (int a = 0; a < n; a++) np[a] = ps[a + 1] - ps[a];
    for (int i = 0; i < n; i++) {
        int b = -1;
        for (int a = 0; a < n; a++) if (!done[a] && np[a] == 0 && (b < 0 || lf[a] < lf[b])) b = a;
        list[i] = b; done[b] = 1;
        for (int e = ss[b]; e < ss[b + 1]; e++) np[sl[e]]--;
    }
    free(ef); free(lf); free(np); free(done);
    uint64_t r = 1;
    PjP p = {n, K, 0, dur, req, cap, ps, pl, ss, sl, NULL, 0, 0, &r, as, al, malloc(sizeof(int) * n)};
    for (int a = 0; a < n; a++) p.H += dur[a];
    if (lag) pj_lag_on(&p, lag);
    p.use = calloc((size_t)K * (p.H + 1), sizeof(int)); p.end = end;
    int *fi = malloc(sizeof(int) * n);
    int mk = pj_ssgs(&p, list, ps, pl, start, fi);
    *work = p.work; free(p.use); free(fi); free(p.res); free(p.lb);
    return lag && mk >= 2 * p.H && pj_late(&p) ? -1 : mk;
}

// One list's schedule: start times into start, with alternatives each one's resource into res; the makespan.
int pfa_project_decode(int n, int K, const int *dur, const int *req, const int *cap, const int *ps, const int *pl,
                       const int *as, const int *al, const int *lag, const int *list, int *start, int *res) {
    uint64_t r = 1;
    PjP p = {n, K, 0, dur, req, cap, ps, pl, NULL, NULL, NULL, 0, 0, &r, as, al, res};
    for (int a = 0; a < n; a++) p.H += dur[a];
    if (lag) pj_lag_on(&p, lag);
    p.use = calloc((size_t)K * (p.H + 1), sizeof(int)); int *fi = malloc(sizeof(int) * n);
    int m = pj_ssgs(&p, list, ps, pl, start, fi);
    free(p.use); free(fi); free(p.lb); return m;
}
