// The resource-constrained project: activities with durations and requests of renewable resources, precedence arcs,
// the makespan minimised. The state is a precedence-feasible activity list; the decoder is the serial
// schedule-generation scheme (each activity in list order at its earliest precedence- and resource-feasible start,
// against a time profile of each resource), every pass one schedule in the field's count (Kolisch and Hartmann). The
// move is a genetic algorithm with forward and backward generations (bidirectional evolution of the two-phase GA,
// arXiv 2506.21915, p. 5) with forward-backward improvement (FBI, justification) on every child:
//   - a child: Hartmann's two-point crossover of two parents drawn uniformly, one shift of an activity inside its
//     precedence window, and an adjacent swap of an unrelated pair tried at every position with probability pmut;
//     forward generations decode forward. Backward generations work on reversed lists of the reversed project,
//     decoded backward and justified forward (the forward SGS in order of its starts); then FBI;
//   - with base probability peak/100 the crossover is instead the peak crossover (Valls et al. 2008; an import): the
//     father's window of highest resource utilisation kept in his order, the rest in the mother's (pj_peak);
//   - with slack > 0, a child's first decode in either direction is relaxed: an activity may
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
// activity's mode redrawn with probability pmut, then walked to no nonrenewable excess (pj_repair), else the mother's;
// while the best schedule ends at the critical path of its own modes (pj_bound), a share `cut` (pfa_project_cut) of
// the children's modes, and of the initial lists', then walked by cut moves on the critical path of the modes
// (pj_cut: a minimum cut of the zero-float network at least added nonrenewable use made shorter, the stock restored
// off the path), each move shortening that path by one or more; the share halved for each walked list in a row that
// decodes above the best (pj_cut_due, pj_cut_kept).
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
static void pj_crossover(PjP *p, const int *m, const int *f, int *child, unsigned char *used, int back) {
    int n = p->n;
    PopPair q = pop_cuts(p->rs, n + 1);
    PopChild z = pop_child(n, child, used);
    PopBlock mother = {m, n, .reverse=back}, father = {f, n, .reverse=back};
    pop_take(&z, mother, q.a);
    pop_take(&z, father, q.b);
    pop_take(&z, mother, n);
}

typedef struct {
    PjP p; uint64_t rs; int pop, np, best, started, peak; long gen; double pmut;
    int *L, *mk, *st, *fi, *pos, *tmp, *bestL; unsigned char *used;
    int *S, *S2, *lf; double *ru, alpha;          // starts, exported list (then block scratch), latest finishes and utilisation profile
    int reversed, exported;                       // evolve in reverse time, keep the best forward score separately
    double slack, lam, *cw; long nrel, nfeas;   // relaxed decodes: target feasible share (0 off), the penalty, scratch, tallies
    double drop;                                // a child's first decode above the worst by this share: dropped before FBI
    int worst;                                  // the population's largest makespan (the drop's reference)
    double *weight;                             // each activity's resource price in the block search
    int *M, *D, *R, *bestM, *multi, *last, nmulti; long *nu;   // modes: each list's, its durations and requests
    double cut; int *hd, *tl, *cheap, *m2, *fh, *fn, *ft, *fq, *seen; long *fc, *u2; unsigned char *fx;   // pj_cut's
    int cbest, cbound, walked, cfail; long copp, cnext;   // pj_bound's cache; pj_cut_due's and pj_cut_kept's count
} PjGA;

// The two block moves of Goncharov's GANS. Sort by start with topological ties, including
// zero-duration activities. The last serial pass both left-justifies and prices the list.
static void pj_start_order(PjGA *g, const int *s, int *list) {
    PjP *p = &g->p; int n = p->n, *rank = p->use, top = s[n - 1];
    memset(rank, 0, sizeof(int) * (top + 1));
    for (int a = 0; a < n; a++) rank[s[a]]++;
    for (int t = 1; t <= top; t++) rank[t] += rank[t - 1];
    for (int a = n - 1; a >= 0; a--) list[g->pos[a] = --rank[s[a]]] = a;
    p->work += 2L * (top + n);
}

// A time-major profile of fixed activities. Returning a placement also restores its capacity.
static void pj_hold(PjP *p, int a, int t, int sign) {
    int K = p->K, d = p->dur[a];
    for (int u = t; u < t + d; u++)
        for (int k = 0; k < K; k++) p->use[(long)u * K + k] += sign * p->req[(long)a * K + k];
    p->work += (long)d * K;
}

// Scan against the direction of travel so the first conflict skips the most starts.
static int pj_slot(PjP *p, int a, int lo, int hi, int late) {
    int K = p->K, d = p->dur[a];
    while (lo <= hi) {
        int t = late ? hi : lo, bad = -1;
        for (int i = 0; i < d && bad < 0; i++) {
            int u = late ? t + i : t + d - 1 - i;
            for (int k = 0; k < K; k++) {
                p->work++;
                if (p->use[(long)u * K + k] + p->req[(long)a * K + k] > p->cap[k]) { bad = u; break; }
            }
        }
        if (bad < 0) return t;
        if (late) hi = bad - d; else lo = bad + 1;
    }
    return -1;
}

// Propagate earliest and latest starts through the free activities in topological order.
// Prefer heavy requests with narrow windows. Try both ends before interior starts, backing
// up on an empty window. Only the first complete placement reaches the decoder.
static int pj_fill(PjGA *g, int m, int top, int *left) {
    PjP *p = &g->p; int *s = g->st, *lo = g->tmp, *hi = g->S2, *block = g->fi;
    if (--*left < 0 || pj_late(p)) return 0;
    for (int i = 0; i < m; i++) {
        int a = block[i]; if (s[a] >= 0) continue;
        int t = 0;
        for (int e = p->ps[a]; e < p->ps[a + 1]; e++) {
            int b = p->pl[e]; if (lo[b] + p->dur[b] > t) t = lo[b] + p->dur[b];
        }
        p->work += 1 + p->ps[a + 1] - p->ps[a];
        lo[a] = pj_slot(p, a, t, top - p->dur[a], 0);
        if (lo[a] < 0) return 0;
    }
    int pick = -1; double best = -1;
    for (int i = m - 1; i >= 0; i--) {
        int a = block[i]; if (s[a] >= 0) continue;
        int t = top;
        for (int e = p->ss[a]; e < p->ss[a + 1]; e++) {
            int b = p->sl[e]; if (hi[b] < t) t = hi[b];
        }
        p->work += 1 + p->ss[a + 1] - p->ss[a];
        hi[a] = pj_slot(p, a, lo[a], t - p->dur[a], 1);
        if (hi[a] < 0) return 0;
        double score = (1 + g->weight[a]) * (0.25 + rng_unit(p->rs)) / (1 + hi[a] - lo[a]);
        if (score > best) { pick = a; best = score; }
    }
    if (pick < 0) return 1;
    int a = pick, l = lo[a], r = hi[a], late = pj_below(p, 2);
    while (l <= r && *left > 0) {
        int t = pj_slot(p, a, l, r, late);
        if (t < 0) break;
        lo[a] = hi[a] = s[a] = t; pj_hold(p, a, t, 1);
        if (pj_fill(g, m, top, left)) return 1;
        pj_hold(p, a, t, -1); s[a] = -1;
        if (late) r = t - 1; else l = t + 1;
        late = !late;
    }
    return 0;
}

// Release the activities nearest the core interval. Keep the early prefix and the
// right-justified suffix, leaving their intervening slack available to the block.
static int pj_window(PjGA *g, const int *start, const int *right, int size, int *list) {
    PjP *p = &g->p; int n = p->n, *gap = g->pos, *s = g->st;
    int core = 1 + pj_below(p, n - 2), cut = start[core], m = 0, top = start[n - 1];
    for (int a = 1; a < n - 1; a++) {
        int l = cut - start[a] - p->dur[a], r = start[a] - cut - p->dur[core];
        gap[a] = l > r ? l : r;
        if (gap[a] < 0) gap[a] = 0;
        if (a == core || (start[a] <= cut && start[a] + p->dur[a] > cut)) { gap[a] = -1; m++; }
    }
    if (m > 24) return 0;
    for (; m < size; m++) {
        int b = -1;
        for (int a = 1; a < n - 1; a++) if (gap[a] >= 0 && (b < 0 || gap[a] < gap[b])) b = a;
        gap[b] = -1; p->work += n;
    }
    memset(p->use, 0, sizeof(int) * p->K * (top + 1));
    m = 0; p->work += 2L * n + (long)p->K * (top + 1);
    for (int a = 0; a < n; a++) {
        if (a && a < n - 1 && gap[a] < 0) {
            g->fi[m++] = a; s[a] = -1;
        } else {
            s[a] = g->tmp[a] = g->S2[a] = start[a] > cut ? right[a] : start[a];
            if (a != n - 1) pj_hold(p, a, s[a], 1);   // the sink starts where the windows end
        }
    }
    int left = 80;
    if (!pj_fill(g, m, top, &left)) return 0;
    pj_start_order(g, s, list);
    return 1;
}

// Whether a fits the free capacities, optionally giving back b's requests.
static int pj_pack_fit(PjP *p, const int *room, int a, int b) {
    int K = p->K;
    for (int k = 0; k < K; k++) {
        p->work++;
        if (p->req[a * K + k] > room[k] + (b < 0 ? 0 : p->req[b * K + k])) return 0;
    }
    return 1;
}

// Grow a contiguous block around the core in start order. Ties by topological label ensure
// that neither the prefix nor the block depends on anything to its right.
static int pj_pack(PjGA *g, const int *start, int size, int *list) {
    PjP *p = &g->p; int n = p->n, K = p->K, *room = p->use, *pos = g->pos, *fi = g->fi;
    int *el = g->tmp, *pool = g->S2; unsigned char *take = g->used; const double *w = g->weight;
    pj_start_order(g, start, list);
    int lo = 1 + pj_below(p, n - 2), hi = lo + 1, core = list[lo], s = start[core];
    while (hi - lo < size) {
        if (hi == n - 1 || (lo > 1 && s - start[list[lo - 1]] < start[list[hi]] - s)) lo--;
        else hi++;
    }
    p->work += size + p->ps[core + 1] - p->ps[core];
    for (int e = p->ps[core]; e < p->ps[core + 1]; e++) if (pos[p->pl[e]] >= lo) return 0;
    int t = start[list[lo]];
    for (int i = 0; i < hi; i++) { int a = list[i]; fi[a] = i < lo ? start[a] + p->dur[a] : -1; }
    while (lo < hi) {
        // No fixed activity starts after t, so capacity at t suffices until the next decision.
        memcpy(room, p->cap, sizeof(int) * K);
        int next = INT_MAX, m = 0;
        for (int i = 0; i < lo; i++) {
            int a = list[i]; if (fi[a] <= t) continue;
            if (fi[a] < next) next = fi[a];
            for (int k = 0; k < K; k++) room[k] -= p->req[a * K + k];
            p->work += K;
        }
        p->work += hi + K;
        for (int i = lo; i < hi; i++) {
            int a = list[i], e = p->ps[a];
            for (; e < p->ps[a + 1]; e++) {
                int f = fi[p->pl[e]]; p->work++;
                if (f < 0 || f > t) break;
            }
            if (e < p->ps[a + 1] || (p->dur[a] && !pj_pack_fit(p, room, a, -1))) continue;
            el[m++] = a; take[a] = !p->dur[a];
        }
        if (!m) { if (next == INT_MAX) return 0; t = next; continue; }
        // GRASP for the multidimensional knapsack. Draw near the heaviest remaining fit,
        // then improve the pack by profitable one-for-one exchanges.
        for (;;) {
            int r = 0; double best = 0;
            for (int j = 0; j < m; j++) {
                int a = el[j]; if (take[a] || !pj_pack_fit(p, room, a, -1)) continue;
                pool[r++] = a; if (w[a] > best) best = w[a];
            }
            if (!r) break;
            int q = 0;
            for (int j = 0; j < r; j++) if (w[pool[j]] >= 0.7 * best) pool[q++] = pool[j];
            int a = pool[pj_below(p, q)]; take[a] = 1;
            for (int k = 0; k < K; k++) room[k] -= p->req[a * K + k];
            p->work += m + r + K;
        }
        for (int j = 0; j < m; j++) if (!take[el[j]]) {
            int a = el[j];
            for (int i = 0; i < m; i++) {
                int b = el[i]; p->work++;
                if (!take[b] || !p->dur[b] || w[b] >= w[a] || !pj_pack_fit(p, room, a, b)) continue;
                for (int k = 0; k < K; k++) room[k] += p->req[b * K + k] - p->req[a * K + k];
                take[b] = 0; take[a] = 1; p->work += K; break;
            }
        }
        for (int j = 0; j < m; j++) if (take[el[j]]) {
            int a = el[j], b = list[lo];
            list[pos[b] = pos[a]] = b; list[pos[a] = lo++] = a;
            fi[a] = t + p->dur[a];
        }
    }
    return 1;
}

// For small profiles, keep one byte per resource. Bias each byte so bit 7 flags
// overload. Even adding the largest request to a feasible profile cannot carry.
#define PJ_OVER UINT64_C(0x8080808080808080)
#define PJ_MOBILE 60
typedef struct { int span, release, radius, nodes, displace, pair, shift; } PjWindow;
typedef struct {
    uint64_t empty, req[256], *use;
    struct { int t, a; } *trail;
    int added, m, jobs[256], weight[256], priority[256], nodes;
    const int *left, *right;
    PjWindow window;
} PjRepair;

// Serial justification on the packed profile. Everything before end has
// already been written on this pass. A conflict at j rules out all starts
// from t through j, even when the previous placement was much earlier.
static int pj_packed(PjP *p, PjRepair *r, const int *list, int back, int *st, int *fi) {
    const int *bs = back ? p->ss : p->ps, *bl = back ? p->sl : p->pl;
    uint64_t *u = r->use;
    int end = 0;
    for (int i = 0; i < p->n; i++) {
        int a = list[i], t = 0, d = p->dur[a];
        for (int e = bs[a]; e < bs[a + 1]; e++) if (fi[bl[e]] > t) t = fi[bl[e]];
        uint64_t q = r->req[a];
        p->work += 1 + bs[a + 1] - bs[a] + d;
        for (int j = t; j < t + d && j < end; j++) {
            if ((u[j] + q) & PJ_OVER) t = j + 1;
            p->work++;
        }
        st[a] = t;
        fi[a] = t + d;
        for (int j = t; j < t + d; j++) u[j] = (j < end ? u[j] : r->empty) + q;
        if (t + d > end) end = t + d;
    }
    p->count++;
    return end;
}

// A narrower window can only extend the compulsory part [latest start, earliest
// finish). Trail the added periods so a failed branch need not rebuild the profile.
static int pj_extend(PjRepair *r, int a, int from, int to) {
    for (int i = from; i < to; i++) {
        r->trail[r->added].t = i; r->trail[r->added++].a = a;
        if ((r->use[i] += r->req[a]) & PJ_OVER) return 0;
    }
    return 1;
}

// Push changed bounds along the affected arcs. A raised lower bound propagates
// only forward, a lowered upper bound only backward.
static int pj_narrow(PjP *p, PjRepair *r, int *lo, int a, int l, int h) {
    if (l > h) return 0;
    int *hi = lo + p->n, d = p->dur[a], end = lo[a] + d, old = hi[a];
    lo[a] = l; hi[a] = h;
    p->work += 1 + d;
    if (!pj_extend(r, a, h, old < end ? old : end) || !pj_extend(r, a, h > end ? h : end, l + d)) return 0;
    if (l + d > end) for (int e = p->ss[a]; e < p->ss[a + 1]; e++) {
        int b = p->sl[e];
        if (lo[b] < l + d && !pj_narrow(p, r, lo, b, l + d, hi[b])) return 0;
    }
    if (h < old) for (int e = p->ps[a]; e < p->ps[a + 1]; e++) {
        int b = p->pl[e];
        if (hi[b] + p->dur[b] > h && !pj_narrow(p, r, lo, b, lo[b], h - p->dur[b])) return 0;
    }
    return 1;
}

// If every remaining start is inside the current slack, replay is unlikely
// to change the packing. Pass the same starts twice for a complete placement.
static int pj_inside(PjP *p, const int *lo, const int *hi, const int *left, const int *right) {
    int a = 1;
    while (a < p->n - 1 && lo[a] >= left[a] && hi[a] <= right[a]) a++;
    p->work += a;
    return a == p->n - 1;
}

// Propagate both ends of the start windows to a fixed point. Even an unplaced
// activity consumes its requests throughout [latest start, earliest finish).
// A conflict outside this compulsory part can rule out a whole range of starts.
static int pj_place(PjP *p, PjRepair *r, int *lo, const int *jobs, int m) {
    int n = p->n, *hi = lo + n, pick, changed;
    int *open = hi + n;
    uint64_t *u = r->use;
    do {
        changed = 0; pick = -1;
        int count = 0;
        for (int j = 0; j < m; j++) {
            int a = jobs[j], l = lo[a], h = hi[a], d = p->dur[a];
            if (l == h) continue;
            open[count++] = a;   // Fixed jobs stay fixed throughout the subtree.
            if (r->window.shift) {
                // Sliding a whole block can leave several consecutive conflicts.
                // Follow each moving endpoint until it fits or the bounds meet.
                for (int t = l; t < h && t < l + d; t++) {
                    p->work++;
                    if ((u[t] + r->req[a]) & PJ_OVER) l = t + 1;
                }
                for (int t = h + d - 1; t >= l + d && t >= h; t--) {
                    p->work++;
                    if ((u[t] + r->req[a]) & PJ_OVER) h = t - d;
                }
            } else {
                for (int t = (l + d < h ? l + d : h) - 1; t >= l; t--) {
                    p->work++;
                    if ((u[t] + r->req[a]) & PJ_OVER) { l = t + 1; break; }
                }
                for (int t = l + d > h ? l + d : h; t < h + d; t++) {
                    p->work++;
                    if ((u[t] + r->req[a]) & PJ_OVER) { h = t - d; break; }
                }
            }
            if (l != lo[a] || h != hi[a]) {
                if (!pj_narrow(p, r, lo, a, l, h)) {
                    // Revisit a conflict early in sibling branches. The bonus is
                    // about the largest initial priority and lasts for this join.
                    r->priority[a] += 10000;
                    return 0;
                }
                changed = 1;
            }
            if (!changed && (pick < 0 || (long)r->priority[a] * (1 + hi[pick] - lo[pick]) >
                                         (long)r->priority[pick] * (1 + h - l))) pick = a;
        }
        jobs = open; m = count;
    } while (changed && !pj_late(p));
    if (changed) return 0;
    if (pick < 0) return 1;
    // Try an endpoint. If it fails, exclude it and propagate again before
    // choosing the next activity. A different window may now be tighter.
    int l = lo[pick], h = hi[pick], late = pj_below(p, 2), *next = open + n;
    if (r->left && lo[n - 1] == r->left[n - 1] && pj_inside(p, lo, hi, r->left, r->right)) return 0;
    for (int retry = 0; retry < 2 && r->nodes && !pj_late(p); retry++) {
        memcpy(next, lo, sizeof(int) * 2 * n);
        int t = late ? h : l, mark = r->added;
        int from = retry ? l + !late : t, to = retry ? h - late : t;
        r->nodes--;
        p->work += 2 * n;
        if (pj_narrow(p, r, next, pick, from, to) && pj_place(p, r, next, jobs, m)) {
            memcpy(lo, next, sizeof(int) * n);
            return 1;
        }
        while (r->added > mark) {
            int j = --r->added;
            u[r->trail[j].t] -= r->req[r->trail[j].a];
        }
    }
    return 0;
}

// Cumulative supply relaxation (Goncharov, GANS, 5-8). At deadline C + d,
// latest starts minimize demand in every prefix. Delaying them all by d
// adds d times capacity to every balance. Rank by the delay each resource
// needs, with a base price of one average activity plus one period.
static void pj_prices(PjP *p, PjRepair *r) {
    int n = p->n, K = p->K, tail[256], *delta = p->use;
    for (int a = n - 1; a >= 0; a--) {
        int t = 0;
        for (int e = p->ss[a]; e < p->ss[a + 1]; e++)
            if (tail[p->sl[e]] > t) t = tail[p->sl[e]];
        tail[a] = t + p->dur[a];
    }
    int C = tail[0];
    double w[8], total = 0;
    for (int k = 0; k < K; k++) {
        memset(delta, 0, sizeof(int) * (C + 1));
        for (int a = 0; a < n; a++) {
            int t = C - tail[a], q = p->req[a * K + k];
            delta[t] += q;
            delta[t + p->dur[a]] -= q;
        }
        int rate = -p->cap[k];
        long deficit = 0, peak = 0;
        for (int t = 0; t < C; t++) {
            rate += delta[t];
            deficit += rate;
            if (deficit > peak) peak = deficit;
        }
        w[k] = (1.0 + (double)p->H / n) + (double)peak / p->cap[k];
        total += w[k];
    }
    for (int a = 0; a < n; a++) {
        double v = 0;
        for (int k = 0; k < K; k++) v += w[k] * p->req[a * K + k] / p->cap[k];
        r->weight[a] = (int)(100 * (K * v / total));
    }
    p->work += n + p->ss[n] + K * (2L * C + 3L * n + 1);
}

// Choose the nearest activities to a core interval, including touches at
// distance zero. Sample ties without replacement. A few distant jobs join
// the block so that it can trade space with other parts of the schedule.
// All other starts stay fixed until the global left justification.
static void pj_core(PjGA *g, PjRepair *r, const int *s, int *lo, int size) {
    PjP *p = &g->p; int n = p->n, *hi = lo + n, end = s[n - 1];
    int core = 1 + pj_below(p, n - 2), *gap = g->pos, *freq = p->use;
    memset(freq, 0, sizeof(int) * (end + 1));
    for (int a = 1; a < n - 1; a++) {
        int l = s[core] - (s[a] + p->dur[a]), h = s[a] - (s[core] + p->dur[core]);
        gap[a] = l > 0 ? l : h > 0 ? h : 0;
        if (a != core) freq[gap[a]]++;
    }
    int need = (size < n - 2 ? size : n - 2) - 1, b = 0;
    while (freq[b] < need) need -= freq[b++];
    r->m = r->added = 0; r->nodes = 96;
    for (int t = 0; t < end; t++) r->use[t] = r->empty;
    lo[0] = hi[0] = 0;
    lo[n - 1] = hi[n - 1] = end;
    p->work += 2L * n + 2L * end + b;
    for (int a = 1; a < n - 1; a++) {
        int take = a == core || gap[a] < b;
        if (!take && gap[a] == b && pj_below(p, freq[b]--) < need) { take = 1; need--; }
        if (take || !pj_below(p, 20)) {
            lo[a] = p->dur[0]; hi[a] = end - p->dur[a];
            r->jobs[r->m++] = a;
            r->priority[a] = (10 + r->weight[a]) * (3 + pj_below(p, 10));
        } else {
            lo[a] = hi[a] = s[a];
            for (int t = s[a]; t < s[a] + p->dur[a]; t++) r->use[t] += r->req[a];
            p->work += p->dur[a];
        }
    }
    // Often require a real change at the core to avoid rebuilding the same block.
    if (pj_below(p, 3)) {
        if (pj_below(p, 2)) lo[core] = s[core] + 1;
        else hi[core] = s[core] - 1;
    }
}

// Join the left and right justifications at a random time, sometimes removing
// one time unit there. Release nearby activities and a few more elsewhere.
// Let a wider sample move a short distance so distant bottlenecks can shift
// together. With more attempts per activity try wider joins and allow more
// decisions to compensate for the extra freedom.
static void pj_join(PjGA *g, PjRepair *r, const int *s, const int *right, int *lo) {
    PjP *p = &g->p; int n = p->n, *hi = lo + n, end = s[n - 1], first = p->dur[0];
    PjWindow w = r->window;
    int exchange = r->left != NULL;
    int cut = end > first && !pj_below(p, exchange ? 8 : w.displace ? 4 : 3);
    int t = first + pj_below(p, end - first + 1 - cut);
    int width = pj_below(p, 1 + (w.span < n ? w.span : n) * (p->H / n)), out = pj_below(p, w.release);
    // Let two short windows exchange whole groups of activities. Keep fewer
    // mobile jobs elsewhere so that these joins can still close quickly.
    int pair = w.pair && pj_below(p, exchange ? 6 : w.shift ? 4 : 3);
    int center = pair ? first + pj_below(p, end - first + 1) : 0;
    // Trade time between the windows by translating the packing between them.
    // Widen the window we move towards so fixed sections cannot overlap.
    int delta = 0;
    if (w.shift && pair) {
        if (t > center) { int swap = center; center = t; t = swap; }
        if (exchange ? !pj_below(p, 2) : pj_below(p, 3)) delta = 1 + pj_below(p, 1 + p->H / n);
        if (pj_below(p, 2)) delta = -delta;
    }
    int second = pair ? 1 + pj_below(p, 1 + 2 * (p->H / n)) : 0;
    if (delta > 0 && second < delta + cut) second = delta + cut;
    if (width < -delta) width = -delta;
    if (w.shift) out /= exchange ? 3 : 2;
    int limit = exchange ? 18 : w.shift ? 24 : w.pair ? 40 : PJ_MOBILE;
    int radius = 1 + pj_below(p, w.radius), mobile = pj_below(p, limit + 15) - 15, top = end - cut;
    r->m = r->added = 0; r->nodes = w.nodes + (mobile > 0 ? mobile : 0);
    for (int i = 0; i < top; i++) r->use[i] = r->empty;
    lo[0] = hi[0] = 0;
    lo[n - 1] = hi[n - 1] = top;
    p->work += n + top;
    for (int a = 1; a < n - 1; a++) {
        int d = p->dur[a], early = s[a] + d <= t - width;
        lo[a] = first; hi[a] = top - d;
        if ((!pair || s[a] + d <= center - second || s[a] - center >= second) &&
            (early || s[a] - t >= width + cut) && pj_below(p, 100) >= out) {
            int middle = w.shift && pair && s[a] + d <= center - second;
            int at = early ? s[a] : middle ? s[a] + delta : right[a] - cut;
            if (at - first > radius) lo[a] = at - radius;
            if (hi[a] - at > radius) hi[a] = at + radius;
            if (pj_below(p, 100) >= mobile || lo[a] == hi[a]) {
                lo[a] = hi[a] = at;
                for (int i = at; i < at + d; i++) r->use[i] += r->req[a];
                p->work += d;
                continue;
            }
        }
        r->jobs[r->m++] = a;
        r->priority[a] = (10 + r->weight[a]) * (3 + pj_below(p, 10));
    }
    // On a plateau the two halves can simply reassemble the old packing.
    // Push one activity past both its justified starts to force a different fit.
    if (w.displace && !cut && !delta && r->m && (w.shift || pj_below(p, 4))) {
        int pivot = -1, seen = 0;
        p->work += r->m;
        for (int j = 0; j < r->m; j++) {
            int a = r->jobs[j], d = p->dur[a];
            if (d && s[a] + d > t - width && s[a] - t < width && !pj_below(p, ++seen)) pivot = a;
        }
        if (pivot >= 0) {
            int a = pivot, step = 1 + pj_below(p, p->dur[a]);
            int l = s[a] < right[a] ? s[a] : right[a], h = s[a] > right[a] ? s[a] : right[a];
            if (hi[a] - h >= step && (l - step < lo[a] || pj_below(p, 2))) lo[a] = h + step;
            else if (l - step >= lo[a]) hi[a] = l - step;
        }
    }
}

// Close the initial windows in topological order, then seed the profile.
static int pj_close(PjGA *g, PjRepair *r, int *lo, int *list) {
    PjP *p = &g->p; int *hi = lo + p->n;
    for (int j = 0; j < r->m; j++) {
        int a = r->jobs[j];
        for (int e = p->ps[a]; e < p->ps[a + 1]; e++) {
            int b = p->pl[e], v = lo[b] + p->dur[b];
            if (v > lo[a]) lo[a] = v;
        }
        p->work += 1 + p->ps[a + 1] - p->ps[a];
        if (lo[a] > hi[a]) return 0;
    }
    for (int j = r->m - 1; j >= 0; j--) {
        int a = r->jobs[j], v = hi[a] + p->dur[a];
        for (int e = p->ss[a]; e < p->ss[a + 1]; e++) if (hi[p->sl[e]] < v) v = hi[p->sl[e]];
        p->work += 1 + p->ss[a + 1] - p->ss[a];
        hi[a] = v - p->dur[a];
        if (hi[a] < lo[a] || !pj_extend(r, a, hi[a], lo[a] + p->dur[a])) return 0;
    }
    if (!pj_place(p, r, lo, r->jobs, r->m)) return 0;
    pj_start_order(g, lo, list);
    return 1;
}

// Finish the last slice from the best list across lanes. Count every complete
// placement and each decoder pass separately. With enough repair slots,
// limit failed trees independently so they leave room for narrower blocks.
static int pj_blocks(void *h, long count, uint64_t seed, int target, int *list, int pair) {
    PjGA *g = h; PjP *p = &g->p; int n = p->n, K = p->K;
    long cap = p->count + count, tabu[24] = {0};
    int *cur = malloc(5L * n * sizeof(int)), *ch = cur + n, *mut = ch + n, *saved = mut + n, *right = saved + n;
    g->rs = seed * 0x9E3779B97F4A7C15ULL + 1; if (!g->rs) g->rs = 1;
    int best = pj_ssgs(p, list, p->ps, p->pl, cur, g->fi);
    PjRepair r = {0};
    int *bounds = NULL, compact = n <= 256 && K <= 8 && best > 0;
    int dense = 0, shift = 0, ns = 0, misses = 0, staged = pair || count >= 500L * n;
    long joins = count < 75000 ? 4 * count / 5 : 60000, wide = cap;
    for (int k = 0; k < K; k++) if (p->cap[k] >= 128) compact = 0;
    g->weight = NULL;
    if (compact) {
        r.use = malloc(p->H * sizeof(*r.use));
        r.trail = malloc(p->H * sizeof(*r.trail));   // each activity adds at most its duration along a branch
        double load = 0; int requests = 0;
        for (int k = 0; k < K; k++) {
            long area = 0;
            r.empty |= (uint64_t)(127 - p->cap[k]) << (8 * k);
            for (int a = 0; a < n; a++) {
                int v = p->req[a * K + k];
                requests += v && a && a < n - 1;
                r.req[a] |= (uint64_t)v << (8 * k);
                r.weight[a] += 100 * v / p->cap[k];
                area += (long)v * p->dur[a];
            }
            load += (double)area / p->cap[k];
        }
        // A large handoff gap with dense requests leaves room to repack
        // the same activities against several bottlenecks.
        dense = staged && target > 0 && best > 1.5 * target && 3 * requests >= 2 * K * (n - 2);
        // On small resource-bound projects even a short search can afford
        // wide joins. Spend the slots left by failed trees on priced moves.
        int small = n <= 64 && count >= 100L * n && target > 0 && load > K * (double)target;
        int heavy = target > 0 && load > 1.25 * K * target;
        shift = pair && heavy;
        // In short walks on tight packings, spend more attempts exchanging
        // two groups before falling back to changes around a single activity.
        if (shift && n > 64 && count < 200L * n && load > 1.5 * K * target) {
            r.left = cur; r.right = right;
        }
        staged |= small;
        if (!small && count < 200L * n) r.window = (PjWindow){3, 18, 8, 96, 0};
        else if (n <= 64) r.window = (PjWindow){6, 28, 18, 1024, heavy};
        else if (heavy) r.window = (PjWindow){4, 22, 12, 304, 1};
        else r.window = (PjWindow){4, 22, 11, 192, 0};
        bounds = malloc((r.window.nodes + PJ_MOBILE) * 3 * n * sizeof(int));
    } else {
        g->weight = calloc(n, sizeof(double));
        for (int k = 0; k < K; k++) {   // price each unit by the resource's total work per unit of capacity
            double w = 0;
            for (int a = 0; a < n; a++) w += (double)p->dur[a] * p->req[(long)a * K + k] / p->cap[k];
            for (int a = 0; a < n; a++) g->weight[a] += w * p->req[(long)a * K + k] / p->cap[k];
        }
    }
    p->work += 2L * n * K;
    int size = 2 + n / 12, tries = 0, valid = 0, stall = 0, accepted = 0, fresh = 1;
    int limit = n - 2 < 24 ? n - 2 : 24, slack = -1;
    while (p->count < cap && best > target && !pj_late(p)) {
        if (fresh) {
            for (int a = 0; a < n; a++) { ch[a] = g->pos[a] = a; g->fi[a] = cur[a] + p->dur[a]; }
            pj_k1 = g->fi; pj_k2 = cur; pj_k3 = g->pos; qsort(ch, n, sizeof(int), pj_desc);
            if (bounds && staged) pj_packed(p, &r, ch, 1, g->st, right);
            else pj_ssgs(p, ch, p->ss, p->sl, g->st, right);
            for (int a = 0; a < n; a++) right[a] = best - right[a];
            if (bounds) {
                // On a plateau prefer slack on many activities over a large gap on a few.
                // Sometimes accept less slack to keep exploring different packings.
                int score = 0;
                for (int a = 1; a < n - 1; a++) {
                    int d = right[a] - cur[a];
                    if (d > 0) score += 5 + (d < 3 ? d : 3);
                }
                int scale = r.window.pair ? 10 : 3;
                if (score < slack && pj_below(p, slack - score + scale) >= scale) {
                    memcpy(cur, saved, n * sizeof(int)); memcpy(right, mut, n * sizeof(int));
                } else {
                    slack = score;
                    memcpy(saved, cur, n * sizeof(int)); memcpy(mut, right, n * sizeof(int));
                }
            }
            fresh = 0;
            if (p->count >= cap) break;
        }
        if (bounds) {
            // Dense packings get a fixed number of wide attempts. Otherwise
            // limit wide search by its schedules plus its failed attempts.
            if (staged && !ns && (pair || (dense ? joins-- == 0 : p->count >= wide))) {
                ns = 1;
                pj_prices(p, &r);
                r.window = (PjWindow){3, 18, 9, shift ? 40 : 88, 1, pair, shift};
            }
            // In a tight packing, try the smaller core only after a run of failed joins.
            int core = ns && (shift ? misses >= (r.left ? 45 : 12) : !pj_below(p, pair ? 5 : 3));
            int width = !ns ? 0 : pair ? 4 + pj_below(p, 10) : 5 + pj_below(p, 14);
            if (core) pj_core(g, &r, pj_below(p, 2) ? cur : right, bounds, width);
            else pj_join(g, &r, cur, right, bounds);
            if (pj_close(g, &r, bounds, ch)) {
                if (++p->count == cap) break;
                if (shift && pj_inside(p, bounds, bounds, cur, right)) { misses = 0; continue; }
            } else {
                if (!staged) { p->count++; continue; }
                if (!ns) { wide--; continue; }
                if (++misses < (r.left ? 60 : shift ? 30 : 18)) continue;
                // Guarantee progress even if every attempted block is infeasible.
                pj_start_order(g, cur, ch);
                pj_shift(p, ch, g->pos);
            }
            misses = 0;
            int v = staged ? pj_packed(p, &r, ch, 0, g->st, g->fi) : pj_ssgs(p, ch, p->ps, p->pl, g->st, g->fi);
            if (v > best || !memcmp(cur, g->st, sizeof(int) * n)) continue;
            if (v < best) { best = v; slack = -1; memcpy(list, ch, sizeof(int) * n); }
            if (ns) {
                long sum = 0; int seen = 0;
                for (int a = 1; a < n - 1; a++) sum += g->st[a];
                for (int j = 0; j < 12; j++) seen |= tabu[j] == sum;
                if (slack >= 0 && seen) continue;
                tabu[accepted++ % 12] = sum;
            }
            memcpy(cur, g->st, sizeof(int) * n); fresh = 1;
            continue;
        }
        if (size > limit) size = limit;
        int m = 1 + size / 2 + pj_below(p, size);
        if (m > limit) m = limit;
        int ok = pj_below(p, 2) ? pj_pack(g, cur, m, ch) : pj_window(g, cur, right, m, ch);
        valid += ok;
        if (++tries == 16) {   // grow while most blocks can be filled, restart small on a plateau
            size += valid >= 11 ? 1 : -1;
            if (++stall == 32) { size = 1; stall = 0; }
            if (size < 1) size = 1;
            tries = valid = 0;
        }
        if (!ok) { p->count++; continue; }
        int v = pj_ssgs(p, ch, p->ps, p->pl, g->st, g->fi);
        if (p->count + 2 <= cap && v > best && v <= best * 1.03) v = pj_fbi(p, ch, g->st, g->fi, v);
        if (p->count + 3 <= cap && !pj_below(p, 5)) {   // cancel a worsening mutation, including its start times
            memcpy(saved, g->st, n * sizeof(int)); memcpy(mut, ch, n * sizeof(int));
            for (int i = 0; i < n; i++) g->pos[mut[i]] = i;
            pj_shift(p, mut, g->pos);
            int u = pj_ssgs(p, mut, p->ps, p->pl, g->st, g->fi);
            u = pj_fbi(p, mut, g->st, g->fi, u);
            if (u <= v) { memcpy(ch, mut, n * sizeof(int)); v = u; }
            else memcpy(g->st, saved, n * sizeof(int));
        }
        if (v > best) continue;
        long sum = 0;
        for (int a = 0; a < n; a++) sum += g->st[a];
        int seen = 0;
        for (int i = 0; i < 24; i++) seen |= sum == tabu[i];
        if (seen && v == best) continue;
        if (v < best) { best = v; memcpy(list, ch, n * sizeof(int)); stall = 0; }
        memcpy(cur, g->st, n * sizeof(int)); fresh = 1;
        tabu[accepted++ % 24] = sum;
    }
    free(bounds); free(r.use); free(r.trail); free(g->weight); free(cur);
    return best;
}

int pfa_project_blocks(void *h, long count, uint64_t seed, int target, int *list) {
    return pj_blocks(h, count, seed, target, list, 0);
}

int pfa_project_pair(void *h, long count, uint64_t seed, int target, int *list) {
    return pj_blocks(h, count, seed, target, list, 1);
}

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

// The critical path of modes m on the precedence arcs alone: each activity's head into hd (the longest path to its
// start) and tail into tl (from its finish to the end); the length returned. The labels are topological. Not counted.
static int pj_path(PjGA *g, const int *m) {
    PjP *p = &g->p; int n = p->n, cp = 0, *h = g->hd, *t = g->tl;
    for (int a = 0; a < n; a++) {
        int x = 0;
        for (int e = p->ps[a]; e < p->ps[a + 1]; e++) { int b = p->pl[e], v = h[b] + p->mdur[m[b]]; if (v > x) x = v; }
        h[a] = x;
    }
    for (int a = n - 1; a >= 0; a--) {
        int x = 0;
        for (int e = p->ss[a]; e < p->ss[a + 1]; e++) { int b = p->sl[e], v = p->mdur[m[b]] + t[b]; if (v > x) x = v; }
        t[a] = x;
        if (h[a] + p->mdur[m[a]] + x > cp) cp = h[a] + p->mdur[m[a]] + x;
    }
    return cp;
}

static int pj_heads(PjGA *g, const int *m) {   // pj_path, counted
    g->p.work += 2L * (g->p.n + g->p.ps[g->p.n]);
    return pj_path(g, m);
}

// whether the best schedule so far ends at the critical path of its own modes (the resources do not lengthen it, so
// only other modes can shorten it); read again only when the best has changed, not counted
static int pj_bound(PjGA *g) {
    if (g->best != g->cbest) { g->cbest = g->best; g->cbound = g->best == pj_path(g, g->bestM); }
    return g->cbound;
}

static void pj_edge(PjGA *g, int *ne, int a, int b, long c) {   // the arc a -> b of capacity c and its reverse (e ^ 1)
    int e = (*ne)++; g->ft[e] = b; g->fc[e] = c; g->fn[e] = g->fh[a]; g->fh[a] = e;
    e = (*ne)++; g->ft[e] = a; g->fc[e] = 0; g->fn[e] = g->fh[b]; g->fh[b] = e;
}

// The maximum flow from s to t over the arcs (fh, fn, ft, fc: residual capacities), by shortest augmenting paths,
// stopped once it reaches lim; seen[v] != -2 then marks the nodes the last search reached (below lim: the source's
// side of a minimum cut).
static long pj_flow(PjGA *g, int nv, int s, int t, long lim) {
    long f = 0; int *q = g->fq, *pe = g->seen;
    for (;;) {
        for (int v = 0; v < nv; v++) pe[v] = -2;
        int qh = 0, qt = 0; q[qt++] = s; pe[s] = -1;
        while (qh < qt && pe[t] == -2) {
            int v = q[qh++];
            for (int e = g->fh[v]; e >= 0; e = g->fn[e]) if (g->fc[e] > 0 && pe[g->ft[e]] == -2) { pe[g->ft[e]] = e; q[qt++] = g->ft[e]; }
        }
        g->p.work += nv + qt;
        if (pe[t] == -2 || f >= lim) return f;
        long b = lim;
        for (int v = t; v != s; v = g->ft[pe[v] ^ 1]) if (g->fc[pe[v]] < b) b = g->fc[pe[v]];
        for (int v = t; v != s; v = g->ft[pe[v] ^ 1]) { g->fc[pe[v]] -= b; g->fc[pe[v] ^ 1] += b; }
        f += b;
    }
}

#define PJ_CUT_INF (1L << 40)
#define PJ_CUT_TRIES 4     // a descent ends after this many failed moves in a row (the first undrawn, then drawn)
#define PJ_CUT_NOISE 200   // the drawn part of a capacity, in units of 1e-4 of a stock

// One cut move on modes m (nonrenewable use u, within the stock): the critical network of m (the activities of zero
// float, the arcs with none) cut at least added use: an activity's capacity the cheapest of its shorter modes (its
// added use over each stock, summed, in units of 1e-4; one more, plus a draw below `noise`), unbounded when none is
// shorter; every activity of a minimum cut to that mode, then the stock restored by the walk of least excess (ties
// drawn) over the other activities' changes whose path stays below the critical path, heads and tails redone after
// each. 1 with m and u changed when the stock holds (every path then shorter than the critical path was) and each
// renewable resource's work (durations times requests) fits its capacity over the new critical path; else 0, m and u
// as they were.
static int pj_cut_move(PjGA *g, int *m, long *u, int noise) {
    PjP *p = &g->p; int n = p->n, Kn = p->Kn, cp = pj_heads(g, m), *h = g->hd, *t = g->tl, ne = 0, s = 2 * n, z = 2 * n + 1;
    for (int v = 0; v < 2 * n + 2; v++) g->fh[v] = -1;
    for (int a = 0; a < n; a++) {
        int d = p->mdur[m[a]];
        g->cheap[a] = -1;
        if (h[a] + d + t[a] != cp) continue;
        double bc = 1e300;
        for (int q = p->ms[a]; q < p->ms[a + 1]; q++) {
            if (p->mdur[q] >= d) continue;
            double c = 0;
            for (int k = 0; k < Kn; k++) c += (double)(p->mnr[(long)q * Kn + k] - p->mnr[(long)m[a] * Kn + k]) / (p->stock[k] > 0 ? p->stock[k] : 1);
            if (c < bc) { bc = c; g->cheap[a] = q; }
        }
        pj_edge(g, &ne, 2 * a, 2 * a + 1, g->cheap[a] < 0 ? PJ_CUT_INF : (long)(1e4 * (bc > 0 ? bc : 0)) + 1 + (noise ? pj_below(p, noise) : 0));
        if (h[a] == 0) pj_edge(g, &ne, s, 2 * a, PJ_CUT_INF * 64);
        if (h[a] + d == cp) pj_edge(g, &ne, 2 * a + 1, z, PJ_CUT_INF * 64);
        for (int e = p->ss[a]; e < p->ss[a + 1]; e++) {
            int b = p->sl[e];
            if (h[b] == h[a] + d && h[b] + p->mdur[m[b]] + t[b] == cp) pj_edge(g, &ne, 2 * a + 1, 2 * b, PJ_CUT_INF * 64);
        }
        p->work += 1 + (long)(p->ms[a + 1] - p->ms[a]) * Kn + (p->ss[a + 1] - p->ss[a]);
    }
    if (pj_flow(g, 2 * n + 2, s, z, PJ_CUT_INF) >= PJ_CUT_INF) return 0;
    memcpy(g->m2, m, sizeof(int) * n); memcpy(g->u2, u, sizeof(long) * Kn);
    for (int a = 0; a < n; a++) {
        g->fx[a] = 0;
        if (g->cheap[a] >= 0 && g->seen[2 * a] != -2 && g->seen[2 * a + 1] == -2) {
            for (int k = 0; k < Kn; k++) u[k] += p->mnr[(long)g->cheap[a] * Kn + k] - p->mnr[(long)m[a] * Kn + k];
            m[a] = g->cheap[a]; g->fx[a] = 1;
        }
    }
    for (double ex = pj_excess(p, u); ex > 0;) {
        pj_heads(g, m);
        int bb = -1, bq = -1, cnt = 0; double be = ex;
        for (int i = 0; i < g->nmulti; i++) {
            int b = g->multi[i];
            if (g->fx[b]) continue;
            for (int k = 0; k < Kn; k++) u[k] -= p->mnr[(long)m[b] * Kn + k];
            for (int q = p->ms[b]; q < p->ms[b + 1]; q++) {
                if (q == m[b] || h[b] + p->mdur[q] + t[b] >= cp) continue;
                for (int k = 0; k < Kn; k++) u[k] += p->mnr[(long)q * Kn + k];
                double e = pj_excess(p, u);
                for (int k = 0; k < Kn; k++) u[k] -= p->mnr[(long)q * Kn + k];
                if (e < be - 1e-12) { be = e; bb = b; bq = q; cnt = 1; }
                else if (bb >= 0 && e < be + 1e-12 && pj_below(p, ++cnt) == 0) { bb = b; bq = q; }
            }
            for (int k = 0; k < Kn; k++) u[k] += p->mnr[(long)m[b] * Kn + k];
            p->work += (long)(p->ms[b + 1] - p->ms[b]) * Kn;
        }
        if (bb < 0) { memcpy(m, g->m2, sizeof(int) * n); memcpy(u, g->u2, sizeof(long) * Kn); return 0; }
        for (int k = 0; k < Kn; k++) u[k] += p->mnr[(long)bq * Kn + k] - p->mnr[(long)m[bb] * Kn + k];
        m[bb] = bq; g->fx[bb] = 1; ex = be;
    }
    int c2 = pj_heads(g, m), K = p->K;   // the renewable work of each resource must fit its capacity over the new path
    for (int k = 0; k < K; k++) {
        long w = 0;
        for (int a = 0; a < n; a++) w += (long)p->mdur[m[a]] * p->mreq[(long)m[a] * K + k];
        if (w > (long)p->cap[k] * c2) { memcpy(m, g->m2, sizeof(int) * n); memcpy(u, g->u2, sizeof(long) * Kn); p->work += (long)n * (k + 1); return 0; }
    }
    p->work += (long)n * K;
    return 1;
}

// modes m (within the stock) walked by cut moves until PJ_CUT_TRIES fail in a row or the deadline passes
static void pj_cut(PjGA *g, int *m) {
    PjP *p = &g->p; int Kn = p->Kn; long *u = g->nu;
    for (int k = 0; k < Kn; k++) u[k] = 0;
    for (int a = 0; a < p->n; a++) for (int k = 0; k < Kn; k++) u[k] += p->mnr[(long)m[a] * Kn + k];
    p->work += (long)p->n * Kn;
    for (int fail = 0; fail < PJ_CUT_TRIES && !pj_late(p);) fail = pj_cut_move(g, m, u, fail ? PJ_CUT_NOISE : 0) ? 0 : fail + 1;
}

// Whether this list's modes are walked: while pj_bound holds each list is one opportunity, and a walk falls due once
// the opportunities reach cnext (the first at once). pj_cut_kept, after a walked list's decode, puts the next walk
// 1/cut opportunities on, times 2 for each walked list in a row that decoded above the best so far (a walk exists to
// shorten the best: one whose lists never reach it runs O(log) times in a run, one whose lists do runs at `cut`).
static int pj_cut_due(PjGA *g) {
    return g->cut > 0 && pj_bound(g) && ++g->copp >= g->cnext;
}

static void pj_cut_kept(PjGA *g, int v) {   // v: the walked list's makespan, against the best before it
    g->cfail = v <= g->best ? 0 : g->cfail < 40 ? g->cfail + 1 : 40;
    g->cnext = g->copp + (long)(ldexp(1.0 / g->cut, g->cfail) + 0.5);
}

// child c's modes: one-point by activity from mother jm and father jf, each multi-mode activity redrawn with
// probability pmut, repaired, else the mother's; then walked by cut moves (pj_cut) when pj_cut_due
static void pj_child_modes(PjGA *g, int jm, int jf, int c) {
    PjP *p = &g->p; int n = p->n, q = pj_below(p, n + 1), *m = g->M + (long)c * n;
    const int *mm = g->M + (long)jm * n, *mf = g->M + (long)jf * n;
    for (int a = 0; a < n; a++) m[a] = a < q ? mm[a] : mf[a];
    for (int i = 0; i < g->nmulti; i++)
        if (rng_unit(p->rs) < g->pmut) { int a = g->multi[i]; m[a] = p->ms[a] + pj_below(p, p->ms[a + 1] - p->ms[a]); }
    if (!pj_repair(g, m)) memcpy(m, mm, sizeof(int) * n);
    if ((g->walked = pj_cut_due(g))) pj_cut(g, m);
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
    PopChild z = pop_child(n, child, g->used);
    pop_take(&z, (PopBlock){m, n, fs, INT_MIN, t1}, n);
    pop_take(&z, (PopBlock){f, n, fs, t1, t1 + l}, n);
    pop_complete(&z, m);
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
        g->bestM = malloc(sizeof(int) * n); g->multi = malloc(sizeof(int) * n);
        g->last = malloc(sizeof(int) * n); g->nu = malloc(sizeof(long) * (Kn + 1));
        for (int a = 0; a < n; a++) if (ms[a + 1] - ms[a] > 1) g->multi[g->nmulti++] = a;
        memcpy(g->M, m0, sizeof(int) * n); memcpy(g->bestM, m0, sizeof(int) * n);
        long ne = 2L * (3 * n + ss[n]);   // the cut's network: each activity in and out, the source and the sink
        g->hd = malloc(sizeof(int) * n); g->tl = malloc(sizeof(int) * n); g->cheap = malloc(sizeof(int) * n);
        g->m2 = malloc(sizeof(int) * n); g->fx = malloc(n); g->u2 = malloc(sizeof(long) * (Kn + 1));
        g->fh = malloc(sizeof(int) * (2 * n + 2)); g->fq = malloc(sizeof(int) * (2 * n + 2)); g->seen = malloc(sizeof(int) * (2 * n + 2));
        g->fn = malloc(sizeof(int) * ne); g->ft = malloc(sizeof(int) * ne); g->fc = malloc(sizeof(long) * ne);
    }
    g->p.use = calloc((size_t)K * (g->p.H + 1), sizeof(int));
    g->pop = pop; g->pmut = pmut; g->peak = peak; g->best = 1 << 30;
    g->L = malloc(sizeof(int) * n * pop * 2); g->mk = malloc(sizeof(int) * pop * 2); g->st = malloc(sizeof(int) * n); g->fi = malloc(sizeof(int) * n);
    g->pos = malloc(sizeof(int) * n); g->tmp = malloc(sizeof(int) * n); g->bestL = malloc(sizeof(int) * n);
    g->used = malloc(n);
    g->S = malloc(sizeof(int) * n * pop * 2); g->S2 = malloc(sizeof(int) * n); g->ru = malloc(sizeof(double) * (g->p.H + 1));
    g->alpha = alpha; g->lf = malloc(sizeof(int) * n);
    if (alpha > 0) {   // latest finish times from the critical path backward
        int *ef = g->st, T = 0;
        for (int a = 0; a < n; a++) { ef[a] = 0; for (int e = ps[a]; e < ps[a + 1]; e++) if (ef[pl[e]] > ef[a]) ef[a] = ef[pl[e]]; ef[a] += dur[a]; if (ef[a] > T) T = ef[a]; }
        for (int a = n - 1; a >= 0; a--) { g->lf[a] = T; for (int e = ss[a]; e < ss[a + 1]; e++) if (g->lf[sl[e]] - dur[sl[e]] < g->lf[a]) g->lf[a] = g->lf[sl[e]] - dur[sl[e]]; }
    }
    g->drop = as || ms || lag ? 0 : drop;
    g->cbest = -1;
    g->slack = slack; g->lam = 2.0; g->cw = malloc(sizeof(double) * (g->p.H + 1));
    g->rs = seed * 0x9E3779B97F4A7C15ULL + 1; if (!g->rs) g->rs = 1;
    return g;
}
// Before a plain restart, use the sink as source. The reversed latest
// finish is the reflection of the original earliest start.
void pfa_project_reverse(void *h) {
    PjGA *g = h; PjP *p = &g->p;
    if (g->started || p->ms || p->as || p->lag) return;
    g->reversed = 1; g->exported = 1 << 30;
    if (g->alpha > 0) for (int a = 0; a < p->n; a++)
        g->lf[a] = g->st[p->n - 1] - g->st[a] + p->dur[a];
    if (g->peak) g->peak += (100 - g->peak) / 2;
}
void pfa_project_free(void *h) {
    PjGA *g = h; free(g->p.use); free(g->p.res); free(g->L); free(g->mk); free(g->st); free(g->fi); free(g->pos);
    free(g->tmp); free(g->bestL); free(g->used); free(g->S); free(g->S2); free(g->ru); free(g->cw);
    free(g->lf); free(g->M); free(g->D); free(g->R); free(g->bestM); free(g->multi);
    free(g->last); free(g->nu); free(g->p.lb); free(g->hd); free(g->tl); free(g->cheap); free(g->m2);
    free(g->fx); free(g->u2); free(g->fh); free(g->fq); free(g->seen); free(g->fn); free(g->ft); free(g->fc); free(g);
}
long pfa_project_work(void *h) { return ((PjGA *)h)->p.work; }
void pfa_project_deadline(void *h, double t) { ((PjGA *)h)->p.end = t; }   // process CPU seconds; 0: none
void pfa_project_cut(void *h, double share) { ((PjGA *)h)->cut = share; }   // with modes: the share of lists walked by pj_cut
long pfa_project_count(void *h) { return ((PjGA *)h)->p.count; }
int pfa_project_worst(void *h) { return ((PjGA *)h)->worst; }   // the drop's reference

// the population's makespans in its order into mk; their number returned
int pfa_project_makespans(void *h, int *mk) {
    PjGA *g = h; memcpy(mk, g->mk, sizeof(int) * g->np); return g->np;
}

static void pj_worst(PjGA *g) {   // the largest makespan of the population (ranked or not)
    g->worst = 0;
    for (int i = 0; i < g->np; i++) if (g->mk[i] > g->worst) g->worst = g->mk[i];
}

// Children win ties. Starts and optional modes identify each schedule at a given makespan.
static void pj_survive(PjGA *g, int tot) {
    size_t row = sizeof(int) * g->p.n;
    PopColumn fields[] = {{g->M, row}, {g->S, row}, {g->L, row}, {g->D, row}, {g->R, row * g->p.K}};
    g->np = pop_survive(g->pop, tot, g->np, (PopColumn){g->mk, sizeof(int)},
                        g->M ? fields : fields + 1, g->M ? 2 : 1, g->M ? 5 : 2);
}

// The hand-over: `list` (the loop's best) in place of the population's worst, when lower; one schedule, counted.
// Declined before the population exists. With modes the list is followed by its modes.
int pfa_project_take(void *h, const int *list) {
    PjGA *g = h; PjP *p = &g->p; int n = p->n, K = p->K;
    if (!g->started || g->reversed) return 0;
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
    pj_worst(g);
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
    // Reserve both passes of a justification. A relaxed forward pass alone can leave an overload.
    int plain = !p->lag && !p->ms && !p->as;
    long back_cap = cap - (plain || p->lag != NULL);
    PjP pr = *p; pr.ps = p->ss; pr.pl = p->sl; pr.ss = p->ps; pr.sl = p->pl;   // the reversed project, for the moves' windows
    int last = g->best;
    if (g->reversed) { PjP tmp = pr; pr = *p; *p = tmp; }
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
                if ((g->walked = pj_cut_due(g))) pj_cut(g, m);
                pj_on(g, i);
            }
            if (g->alpha > 0) pj_biased_list(p, l, g->lf, g->alpha); else pj_random_list(p, l);
            g->mk[i] = pj_ssgs(p, l, p->ps, p->pl, g->st, g->fi);
            if (p->count < back_cap) g->mk[i] = pj_fbi(p, l, g->st, g->fi, g->mk[i]);
            if (g->M && g->walked) pj_cut_kept(g, g->mk[i]);
            memcpy(g->S + (long)i * n, g->st, sizeof(int) * n);
            if (g->mk[i] < g->best) { g->best = g->mk[i]; memcpy(g->bestL, l, sizeof(int) * n); if (g->M) memcpy(g->bestM, g->M + (long)i * n, sizeof(int) * n); }
            g->np = i + 1;
        }
        pj_worst(g);   // the initial population is not ranked
    }
    // Spend more of a reversed restart in its own direction. Converting
    // every child back to the opposite direction costs an extra decode.
    int period = g->reversed ? 4 : 2;
    while (p->work < until && p->count < cap && !pj_late(p)) {
        int nc = 0, back = g->gen % period == period - 1 && (!plain || p->count < back_cap);
        long child_cap = back ? back_cap : cap;
        if (p->count >= child_cap) { pfa_cap_refuse(); break; }
        for (int c = 0; c < g->pop && p->work < until && p->count < child_cap && !pj_late(p); c++) {
            PopPair pair = pop_parents(p->rs, g->np, rng_mod, 0, NULL);
            int jm = pair.a, jf = pair.b, *m = g->L + (long)jm * n, *f = g->L + (long)jf * n, *ch = g->L + (long)(g->np + nc) * n, v;
            int peak = g->peak && pj_below(p, 100) < g->peak;
            if (g->M) { pj_child_modes(g, jm, jf, g->np + nc); pj_on(g, jf); }   // the father's requests for the peak
            int *list = back ? g->tmp : ch;
            PjP *dir = back ? &pr : p;
            if (peak) {   // the peak is always chosen in forward time
                pj_peak(g, m, f, g->S + (long)jf * n, g->mk[jf], ch);
                if (back) for (int i = 0; i < n; i++) list[i] = ch[n - 1 - i];
            } else pj_crossover(p, m, f, list, g->used, back);
            if (g->M) pj_on(g, g->np + nc);
            for (int k = 0; k < n; k++) g->pos[list[k]] = k;
            pj_shift(dir, list, g->pos);
            for (int q = 1; q < n - 2; q++)
                if (rng_unit(p->rs) < g->pmut && !pj_related(dir, list[q], list[q + 1])) {
                    int x = list[q]; list[q] = list[q + 1]; list[q + 1] = x;
                }
            if (back) v = pj_back_child(g, list, ch, g->slack > 0);
            else if (g->slack > 0) {   // an overloaded schedule the budget cannot repair is no child
                double ov; v = pj_rssgs(p, ch, p->ps, p->pl, g->st, g->fi, g->lam, g->cw, &ov);
                g->nrel++; g->nfeas += ov == 0;
                if (ov > 0 && p->count >= back_cap) continue;
            } else v = pj_ssgs(p, ch, p->ps, p->pl, g->st, g->fi);
            if (g->drop > 0 && g->np == g->pop && v > g->worst * (1 + g->drop)) continue;
            if (p->count < back_cap) v = pj_fbi(p, ch, g->st, g->fi, v);
            memcpy(g->S + (long)(g->np + nc) * n, g->st, sizeof(int) * n);
            g->mk[g->np + nc] = v; nc++;
            if (g->M && g->walked) pj_cut_kept(g, v);
            if (v < g->best) { g->best = v; memcpy(g->bestL, ch, sizeof(int) * n); if (g->M) memcpy(g->bestM, g->M + (long)(g->np + nc - 1) * n, sizeof(int) * n); }
        }
        pj_survive(g, g->np + nc);
        g->worst = g->mk[g->np - 1];   // survival ranks the population
        g->gen++;
        if (g->slack > 0 && g->nrel >= g->pop / 2) {   // the penalty steered toward the target share of feasible relaxed decodes
            double sh = (double)g->nfeas / g->nrel;
            g->lam *= sh < g->slack ? 1.5 : 1 / 1.5;
            if (g->lam < 1e-3) g->lam = 1e-3; if (g->lam > 1e6) g->lam = 1e6;
            g->nrel = g->nfeas = 0;
        }
    }
    if (g->reversed) {
        // Restore the original graph for handoff and the final search.
        p->ps = pr.ps; p->pl = pr.pl; p->ss = pr.ss; p->sl = pr.sl;
        if (g->best < last && cap - p->count >= 2 && !pj_late(p)) {
            int v = pj_back_child(g, g->bestL, best_list, 0);
            if (v < g->exported) { g->exported = v; memcpy(g->S2, best_list, sizeof(int) * n); }
        }
        if (g->exported < (1 << 30)) memcpy(best_list, g->S2, sizeof(int) * n);
        return g->exported;
    }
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
