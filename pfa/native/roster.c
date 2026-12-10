// Nurse rostering (INRC-II, static): every nurse takes, on each day, a (shift, skill) or a day off. Hard constraints
// kept in every state: one assignment a day, a skill the nurse has, no forbidden succession of shifts on consecutive
// days (the history's last shift before day 0). Minimum cover is the partial form: each missing nurse below a
// minimum costs a large weight, and the walk's best is a roster with none missing. Soft: cover below the optimum,
// each nurse's runs of working days, days off and one shift type against their bounds (history before day 0, runs
// that reach the last day judged on their maximum only unless asked), total assignments and working weekends against
// the contract, incomplete weekends and shift-off requests. A nurse's own terms are recomputed over her row (days are
// few), the cover terms per (day, shift, skill). Moves: one nurse's run of 1-4 days to a drawn (shift, skill) or off;
// one of her assignments moved to a day she is off (her total kept); the swap of a block of days between two nurses
// (cover unchanged), annealed in cycles (timetabling.c's walk); the fold copies a drawn half of the rows of another
// roster at the start of a cycle. pfa_ro_*().
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "timetabling.c"

#define RO_W 100000L   // the weight of a nurse missing below a minimum cover

typedef struct {
    Tc c;                          // the walk over the N x D cells (c.mix: the swap's share)
    int N, D, S, K;
    const int *smin, *smax, *con, *cmin, *copt, *hist, *w;
    const unsigned char *forb, *nsk;
    int *rq_off, *rq;              // shift-off requests per nurse: day * (S + 1) + shift + 1 (0: any)
    int *opts, *nopt;              // per nurse its (shift, skill) codes s * K + k
    int *x;                        // N x D: s * K + k, or -1 off
    int *cov;                      // D x S x K
    long *rc;                      // each nurse's own soft cost
    long soft, miss;
    int *tmp;
} RO;

static inline long ro_energy(const RO *S) { return S->soft + RO_W * S->miss; }

static inline long ro_under(long need, long have) { return need > have ? need - have : 0; }

// a finished run of `len` days of which `in` lie in the horizon: its deficit below lo when judged, its excess over hi
// counted only on the horizon's days
static inline long ro_run(long len, long in, long lo, long hi, int judge_min) {
    long c = judge_min && len < lo ? lo - len : 0, e = len > hi ? len - hi : 0;
    return c + (e < in ? e : in);
}

// nurse n's own soft cost over her row
static long ro_row(RO *S, int n) {
    const int *c = S->con + 8L * n, *h = S->hist + 6L * n, *x = S->x + (long)n * S->D, *w = S->w;
    int D = S->D, K = S->K, endmin = w[8];
    long cost = 0;
    long cw = 0, cwi = 0, co = 0, coi = 0, cs = 0, csi = 0; int st = -1;
    if (h[0] >= 0) { cw = h[2]; st = h[0]; cs = h[1]; } else co = h[3];
    int tot = h[4], we = h[5];
    for (int d = 0; d < D; d++) {
        int v = x[d];
        if (v >= 0) {
            int s = v / K;
            if (co > 0) { cost += w[2] * ro_run(co, coi, c[4], c[5], 1); co = coi = 0; }
            cw++; cwi++; tot++;
            if (st == s) { cs++; csi++; }
            else { if (st >= 0) cost += w[3] * ro_run(cs, csi, S->smin[st], S->smax[st], 1); st = s; cs = csi = 1; }
        } else {
            if (cw > 0) {
                cost += w[1] * ro_run(cw, cwi, c[2], c[3], 1);
                if (st >= 0) cost += w[3] * ro_run(cs, csi, S->smin[st], S->smax[st], 1);
                cw = cwi = 0; st = -1; cs = csi = 0;
            }
            co++; coi++;
        }
    }
    if (cw > 0) { cost += w[1] * ro_run(cw, cwi, c[2], c[3], endmin); if (st >= 0) cost += w[3] * ro_run(cs, csi, S->smin[st], S->smax[st], endmin); }
    if (co > 0) cost += w[2] * ro_run(co, coi, c[4], c[5], endmin);
    for (int d0 = 0; d0 + 6 < D; d0 += 7) {   // weekends: Saturday and Sunday of each week
        int a = x[d0 + 5] >= 0, b = x[d0 + 6] >= 0;
        we += a || b;
        if (c[7] && a != b) cost += w[5];
    }
    cost += w[6] * (ro_under(c[0], tot) + ro_under(tot, c[1]));
    cost += w[7] * ro_under(we, c[6]);
    for (int i = S->rq_off[n]; i < S->rq_off[n + 1]; i++) {
        int d = S->rq[i] / (S->S + 1), s = S->rq[i] % (S->S + 1) - 1;
        if (x[d] >= 0 && (s < 0 || x[d] / K == s)) cost += w[4];
    }
    S->c.work += D;
    return cost;
}

// cover of (day, code) changes by dv: the soft and the missing counts follow
static inline void ro_cov(RO *S, int d, int v, int dv) {
    long i = (long)d * S->S * S->K + v;
    int have = S->cov[i];
    S->soft -= S->w[0] * ro_under(S->copt[i], have); S->miss -= ro_under(S->cmin[i], have);
    have += dv; S->cov[i] = have;
    S->soft += S->w[0] * ro_under(S->copt[i], have); S->miss += ro_under(S->cmin[i], have);
}

// v may stand on nurse n's day d next to her neighbours (the history's last shift before day 0)
static inline int ro_ok(RO *S, int n, int d, int v) {
    if (v < 0) return 1;
    int s = v / S->K, *x = S->x + (long)n * S->D;
    int a = d > 0 ? x[d - 1] : (S->hist[6L * n] >= 0 ? S->hist[6L * n] * S->K : -1);
    if (a >= 0 && S->forb[(a / S->K) * S->S + s]) return 0;
    if (d + 1 < S->D && x[d + 1] >= 0 && S->forb[s * S->S + x[d + 1] / S->K]) return 0;
    return 1;
}

static void ro_set_row(RO *S, int n, const int *row) {   // the row becomes `row` (cover and costs follow)
    int *x = S->x + (long)n * S->D;
    for (int d = 0; d < S->D; d++) if (x[d] != row[d]) {
        if (x[d] >= 0) ro_cov(S, d, x[d], -1);
        x[d] = row[d];
        if (x[d] >= 0) ro_cov(S, d, x[d], 1);
    }
    long r = ro_row(S, n);
    S->soft += r - S->rc[n]; S->rc[n] = r;
}

static void ro_keep(void *h) { RO *S = h; tc_keep(&S->c, S->miss == 0, S->soft); }

// one nurse's assignment moved to a day she is off (her total kept), as it was or, half the time, as a drawn
// (shift, skill) of hers
static void ro_move(RO *S) {
    int n = rng_below(&S->c.rng, S->N), a = rng_below(&S->c.rng, S->D), b = rng_below(&S->c.rng, S->D), *x = S->x + (long)n * S->D;
    if (x[a] < 0) { int t = a; a = b; b = t; }
    if (x[a] < 0 || x[b] >= 0) return;
    int u = x[a], v = rng_below(&S->c.rng, 2) ? u : S->opts[(long)n * S->S * S->K + rng_below(&S->c.rng, S->nopt[n])];
    x[a] = -1;
    if (!ro_ok(S, n, b, v)) { x[a] = u; return; }
    double e0 = ro_energy(S);
    long r0 = S->rc[n];
    x[b] = v; ro_cov(S, a, u, -1); ro_cov(S, b, v, 1);
    long r = ro_row(S, n);
    S->soft += r - r0; S->rc[n] = r;
    if (tc_accept(&S->c, ro_energy(S) - e0)) { S->c.accepted++; ro_keep(S); return; }
    ro_cov(S, b, v, -1); ro_cov(S, a, u, 1); x[b] = -1; x[a] = u;
    S->soft += r0 - r; S->rc[n] = r0;
}

// one nurse's run of 1-4 consecutive days (one day half the time) to a drawn (shift, skill) of hers or off; a third
// of the time the move of an assignment to another day instead
static void ro_change(void *h) {
    RO *S = h;
    if (rng_below(&S->c.rng, 3) == 0) { ro_move(S); return; }
    int n = rng_below(&S->c.rng, S->N), d0 = rng_below(&S->c.rng, S->D), *x = S->x + (long)n * S->D;
    int L = rng_below(&S->c.rng, 2) ? 1 : 1 + rng_below(&S->c.rng, 4), d1 = d0 + L > S->D ? S->D : d0 + L;
    int k = rng_below(&S->c.rng, S->nopt[n] + 1), v = k == S->nopt[n] ? -1 : S->opts[(long)n * S->S * S->K + k], same = 1, *old = S->tmp;
    for (int d = d0; d < d1; d++) { old[d] = x[d]; same &= x[d] == v; }
    if (same) return;
    for (int d = d0; d < d1; d++) x[d] = v;
    if (!ro_ok(S, n, d0, v) || !ro_ok(S, n, d1 - 1, v)) { for (int d = d0; d < d1; d++) x[d] = old[d]; return; }
    double e0 = ro_energy(S);
    long r0 = S->rc[n];
    for (int d = d0; d < d1; d++) if (old[d] != v) { if (old[d] >= 0) ro_cov(S, d, old[d], -1); if (v >= 0) ro_cov(S, d, v, 1); }
    long r = ro_row(S, n);
    S->soft += r - r0; S->rc[n] = r;
    if (tc_accept(&S->c, ro_energy(S) - e0)) { S->c.accepted++; ro_keep(S); return; }
    for (int d = d0; d < d1; d++) if (old[d] != v) { if (v >= 0) ro_cov(S, d, v, -1); x[d] = old[d]; if (old[d] >= 0) ro_cov(S, d, old[d], 1); }
    S->soft += r0 - r; S->rc[n] = r0;
}

static inline int ro_has(const RO *S, int n, int v) { return v < 0 || S->nsk[(long)n * S->K + v % S->K]; }

// a block of days swapped between two nurses: the cover stays, both rows change
static void ro_swap(void *h) {
    RO *S = h;
    if (S->N < 2) return;
    int a = rng_below(&S->c.rng, S->N), b = rng_below(&S->c.rng, S->N - 1);
    if (b >= a) b++;
    int L = 1 + rng_below(&S->c.rng, 7), d0 = rng_below(&S->c.rng, S->D), d1 = d0 + L > S->D ? S->D : d0 + L;
    int *xa = S->x + (long)a * S->D, *xb = S->x + (long)b * S->D, same = 1;
    for (int d = d0; d < d1; d++) { if (!ro_has(S, a, xb[d]) || !ro_has(S, b, xa[d])) return; same &= xa[d] == xb[d]; }
    if (same) return;
    for (int d = d0; d < d1; d++) { int t = xa[d]; xa[d] = xb[d]; xb[d] = t; }
    if (!ro_ok(S, a, d0, xa[d0]) || !ro_ok(S, b, d0, xb[d0]) || !ro_ok(S, a, d1 - 1, xa[d1 - 1]) || !ro_ok(S, b, d1 - 1, xb[d1 - 1])) {
        for (int d = d0; d < d1; d++) { int t = xa[d]; xa[d] = xb[d]; xb[d] = t; }
        return;
    }
    long ra = ro_row(S, a), rb = ro_row(S, b), dl = ra + rb - S->rc[a] - S->rc[b];
    if (tc_accept(&S->c, (double)dl)) { S->soft += dl; S->rc[a] = ra; S->rc[b] = rb; S->c.accepted++; ro_keep(S); return; }
    for (int d = d0; d < d1; d++) { int t = xa[d]; xa[d] = xb[d]; xb[d] = t; }
}

static void ro_cross(void *h) {   // a drawn half of the nurses take the other roster's rows
    RO *S = h;
    for (int n = 0; n < S->N; n++) if (rng_below(&S->c.rng, 2)) ro_set_row(S, n, S->c.fp + (long)n * S->D);
}

static void ro_restore(void *h) {   // from the walk's best once it has one with no cover missing
    RO *S = h;
    if (S->c.beste < (1L << 60)) for (int n = 0; n < S->N; n++) ro_set_row(S, n, S->c.bp + (long)n * S->D);
}
static long ro_book(void *h) { return ((RO *)h)->miss; }

void *pfa_ro_new(int N, int D, int Sn, int K, int NR, const int *smin, const int *smax, const unsigned char *forb,
                 const unsigned char *nsk, const int *con, const int *cmin, const int *copt, const int *req, const int *hist,
                 const int *w, uint64_t seed, double T0, double T1, double TR, double swapshare, long cycle) {
    RO *S = calloc(1, sizeof(RO));
    S->N = N; S->D = D; S->S = Sn; S->K = K;
    S->smin = smin; S->smax = smax; S->forb = forb; S->nsk = nsk; S->con = con; S->cmin = cmin; S->copt = copt; S->hist = hist; S->w = w;
    long ND = (long)N * D;
    tc_init(&S->c, ND, 0, seed, T0, T1, TR, swapshare, cycle);
    S->c.keep = ro_keep; S->c.restore = ro_restore; S->c.cross = ro_cross; S->c.move = ro_change; S->c.move2 = ro_swap;
    S->c.book = ro_book;
    S->rq_off = calloc(N + 1, sizeof(int)); S->rq = malloc(sizeof(int) * (NR + 1));
    for (int i = 0; i < NR; i++) S->rq_off[req[3 * i] + 1]++;
    for (int n = 0; n < N; n++) S->rq_off[n + 1] += S->rq_off[n];
    int *fill = calloc(N, sizeof(int));
    for (int i = 0; i < NR; i++) { int n = req[3 * i]; S->rq[S->rq_off[n] + fill[n]++] = req[3 * i + 1] * (Sn + 1) + req[3 * i + 2] + 1; }
    free(fill);
    S->opts = malloc(sizeof(int) * (long)N * Sn * K); S->nopt = calloc(N, sizeof(int));
    for (int n = 0; n < N; n++) for (int s = 0; s < Sn; s++) for (int k = 0; k < K; k++) if (nsk[(long)n * K + k]) S->opts[(long)n * Sn * K + S->nopt[n]++] = s * K + k;
    S->x = S->c.ps = malloc(sizeof(int) * ND); S->tmp = malloc(sizeof(int) * D);
    S->cov = calloc((long)D * Sn * K, sizeof(int)); S->rc = calloc(N, sizeof(long));
    for (long i = 0; i < ND; i++) S->x[i] = -1;
    for (long i = 0; i < (long)D * Sn * K; i++) { S->soft += w[0] * (long)copt[i]; S->miss += cmin[i]; }
    for (int n = 0; n < N; n++) { S->rc[n] = ro_row(S, n); S->soft += S->rc[n]; }
    // the greedy start: each day, each minimum cover filled by the nurses free that day who have the skill and may
    // work it next to their days so far, those with the fewest assignments first
    int *cnt = calloc(N, sizeof(int)), *ord = malloc(sizeof(int) * N);
    for (int d = 0; d < D; d++) {
        for (int s = 0; s < Sn; s++) for (int k = 0; k < K; k++) {
            int need = cmin[((long)d * Sn + s) * K + k];
            for (int i = 0; i < N; i++) ord[i] = i;
            for (int i = N - 1; i > 0; i--) { int r = rng_below(&S->c.rng, i + 1), t = ord[i]; ord[i] = ord[r]; ord[r] = t; }
            for (int i = 1; i < N; i++) { int v = ord[i], j = i; while (j > 0 && cnt[ord[j - 1]] > cnt[v]) { ord[j] = ord[j - 1]; j--; } ord[j] = v; }
            for (int i = 0; i < N && need > 0; i++) {
                int n = ord[i], v = s * K + k;
                if (S->x[(long)n * D + d] >= 0 || !nsk[(long)n * K + k] || cnt[n] >= con[8L * n + 1] || !ro_ok(S, n, d, v)) continue;
                S->x[(long)n * D + d] = v; ro_cov(S, d, v, 1); cnt[n]++; need--;
            }
        }
    }
    free(cnt); free(ord);
    S->soft = 0;
    for (long i = 0; i < (long)D * Sn * K; i++) S->soft += w[0] * ro_under(copt[i], S->cov[i]);
    for (int n = 0; n < N; n++) { S->rc[n] = ro_row(S, n); S->soft += S->rc[n]; }
    S->c.beste = 1L << 60;
    ro_keep(S);
    double sum = 0; long m = 0;   // the temperatures' unit: the mean rise of a sample of moves
    S->c.temp = 1e-12;
    for (int i = 0; i < 4000; i++) {
        long s0 = S->soft;
        int n = rng_below(&S->c.rng, N), d = rng_below(&S->c.rng, D), *x = S->x + (long)n * D, old = x[d];
        int k = rng_below(&S->c.rng, S->nopt[n] + 1), v = k == S->nopt[n] ? -1 : S->opts[(long)n * Sn * K + k];
        if (v == old || !ro_ok(S, n, d, v)) continue;
        long r0 = S->rc[n];
        if (old >= 0) ro_cov(S, d, old, -1);
        x[d] = v; if (v >= 0) ro_cov(S, d, v, 1);
        long r = ro_row(S, n); S->soft += r - r0;
        long dl = S->soft - s0;   // the soft part only
        if (dl > 0) { sum += dl; m++; }
        if (v >= 0) ro_cov(S, d, v, -1);
        x[d] = old; if (old >= 0) ro_cov(S, d, old, 1);
        S->soft += r0 - r;
    }
    S->c.scale = m ? sum / m : 1.0;
    return S;
}

void pfa_ro_free(void *h) {
    RO *S = h;
    free(S->rq_off); free(S->rq); free(S->opts); free(S->nopt); free(S->x); free(S->tmp); free(S->cov); free(S->rc);
    tc_free(&S->c); free(S);
}

// the walk's API (timetabling.c): books (the seventh: the cover missing now), the best roster with no cover missing
// into x and its penalty (2^60 when there is none), a slice, the fold with another roster
long pfa_ro_work(void *h) { return ((Tc *)h)->work; }
void pfa_ro_books(void *h, int64_t *out) { tc_books(h, out); }
long pfa_ro_best(void *h, int *x) { return tc_best(h, x, NULL); }
long pfa_ro_slice(void *h, long left) { return tc_slice(h, left); }
int pfa_ro_fold(void *h, const int *x, long left) { return tc_fold(h, x, NULL, left); }

// the penalty of roster x, -1 when a hard constraint fails or a minimum cover is missed
long pfa_ro_check(int N, int D, int Sn, int K, int NR, const int *smin, const int *smax, const unsigned char *forb,
                  const unsigned char *nsk, const int *con, const int *cmin, const int *copt, const int *req, const int *hist,
                  const int *w, const int *x) {
    RO *S = pfa_ro_new(N, D, Sn, K, NR, smin, smax, forb, nsk, con, cmin, copt, req, hist, w, 1, 1, 1, 1, 0, 1);
    for (int n = 0; n < N; n++) { for (int d = 0; d < D; d++) S->tmp[d] = -1; ro_set_row(S, n, S->tmp); }
    long out = 0;
    for (int n = 0; n < N && out == 0; n++) {
        for (int d = 0; d < D; d++) {
            int v = x[(long)n * D + d];
            if (v < -1 || v >= Sn * K || !ro_has(S, n, v)) { out = -1; break; }
            S->tmp[d] = v;
        }
        if (out == 0) ro_set_row(S, n, S->tmp);
    }
    for (int n = 0; n < N && out == 0; n++) for (int d = 0; d < D; d++) if (!ro_ok(S, n, d, S->x[(long)n * D + d])) { out = -1; break; }
    if (out == 0) out = S->miss ? -1 : S->soft;
    pfa_ro_free(S);
    return out;
}
