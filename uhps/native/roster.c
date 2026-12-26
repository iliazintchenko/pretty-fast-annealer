// Nurse rostering (INRC-II, static): every nurse takes, on each day, a (shift, skill) or a day off. Hard constraints
// kept in every state: one assignment a day, a skill the nurse has, no forbidden succession of shifts on consecutive
// days (the history's last shift before day 0). Minimum cover is the partial form: each missing nurse below a
// minimum costs a large weight, and the walk's best is a roster with none missing. Soft: cover below the optimum,
// each nurse's runs of working days, days off and one shift type against their bounds (history before day 0, runs
// that reach the last day judged on their maximum only unless asked), total assignments and working weekends against
// the contract, incomplete weekends and shift-off requests. A nurse's own terms are recomputed over her row (days are
// few), the cover terms per (day, shift, skill). Moves: one nurse's run of 1-4 days to a drawn (shift, skill) or off;
// one of her assignments moved to a day she is off (her total kept); the swap of a block of days between two nurses
// (cover unchanged), annealed in cycles (tc.c's walk); the fold copies a drawn half of the rows of another
// roster at the start of a cycle. The first walk, after a short slice, goes on from a column-generation master over
// its best, solved by branch-and-price on the whole horizon or, when the whole does not fit, on a rolling horizon's
// windows (dived when it takes over from a whole horizon's root that left no room) (uhps_ro_cg), the whole horizon's
// roster then re-solved after each week and before the last (uhps_ro_suffix); the run's best at the end, large neighbourhoods of it re-solved by branch-and-price (uhps_ro_lns).
// uhps_ro_*().
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include "tc.c"

#define RO_W 100000L   // the weight of a nurse missing below a minimum cover
// The walk's best is a roster with no cover missing (kept as feasible, c.partial 0); until it has one its penalty is
// RO_NONE, which uhps_ro_check also returns on a hard violation (timetabling.py's NONE).
#define RO_NONE (1L << 60)

// the run's CPU deadline as the clock_t that mt_master and mt_sync read; every other time here is cpu_now()'s
static clock_t ro_until(void) { return (clock_t)ceil(cpu_deadline * CLOCKS_PER_SEC); }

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
    double lb;                     // the whole horizon's root bound (0 before one)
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

static void ro_cell(void *h, int n, int v, int d) {
    RO *S = h;
    int *x = S->x + (long)n * S->D;
    if (x[d] >= 0) ro_cov(S, d, x[d], -1);
    x[d] = v;
    if (v >= 0) ro_cov(S, d, v, 1);
}

static void ro_set_row(RO *S, int n, const int *row) {   // the row becomes `row` (cover and costs follow)
    int *x = S->x + (long)n * S->D;
    for (int d = 0; d < S->D; d++) if (x[d] != row[d]) ro_cell(S, n, row[d], d);
    long r = ro_row(S, n);
    S->soft += r - S->rc[n]; S->rc[n] = r;
}

static void ro_keep(void *h) { RO *S = h; tc_keep(&S->c, S->miss == 0, S->soft); }

// Cover changes with every cell. Price the row once and retain its cached cost on rejection.
static inline void ro_edit(RO *S, int n, int d, int v) {
    int old = S->x[(long)n * S->D + d];
    if (old == v) return;
    tc_log(&S->c, n, old, d);
    ro_cell(S, n, v, d);
}
static inline void ro_offer(RO *S, int n, double e0) {
    long r = ro_row(S, n), delta = r - S->rc[n];
    S->soft += delta;
    if (tc_trial(&S->c, ro_energy(S) - e0, ro_cell)) S->rc[n] = r;
    else S->soft -= delta;
}

// one nurse's assignment moved to a day she is off (her total kept), as it was or, half the time, as a drawn
// (shift, skill) of hers
static void ro_move(RO *S) {
    int n = rng_below(&S->c.rng, S->N), a = rng_below(&S->c.rng, S->D), b = rng_below(&S->c.rng, S->D), *x = S->x + (long)n * S->D;
    if (x[a] < 0) { int t = a; a = b; b = t; }
    if (x[a] < 0 || x[b] >= 0) return;
    int u = x[a], v = rng_below(&S->c.rng, 2) ? u : S->opts[(long)n * S->S * S->K + rng_below(&S->c.rng, S->nopt[n])];
    double e0 = ro_energy(S);
    ro_edit(S, n, a, -1);
    if (!ro_ok(S, n, b, v)) { tc_rewind(&S->c, ro_cell); return; }
    ro_edit(S, n, b, v);
    ro_offer(S, n, e0);
}

// one nurse's run of 1-4 consecutive days (one day half the time) to a drawn (shift, skill) of hers or off; a third
// of the time the move of an assignment to another day instead
static void ro_change(void *h) {
    RO *S = h;
    S->c.nlog = 0;
    if (rng_below(&S->c.rng, 3) == 0) { ro_move(S); return; }
    int n = rng_below(&S->c.rng, S->N), d0 = rng_below(&S->c.rng, S->D);
    int L = rng_below(&S->c.rng, 2) ? 1 : 1 + rng_below(&S->c.rng, 4), d1 = d0 + L > S->D ? S->D : d0 + L;
    int k = rng_below(&S->c.rng, S->nopt[n] + 1), v = k == S->nopt[n] ? -1 : S->opts[(long)n * S->S * S->K + k];
    double e0 = ro_energy(S);
    for (int d = d0; d < d1; d++) ro_edit(S, n, d, v);
    if (!S->c.nlog) return;
    if (!ro_ok(S, n, d0, v) || !ro_ok(S, n, d1 - 1, v)) { tc_rewind(&S->c, ro_cell); return; }
    ro_offer(S, n, e0);
}

static inline int ro_has(const RO *S, int n, int v) { return v < 0 || S->nsk[(long)n * S->K + v % S->K]; }

// a block of days swapped between two nurses: the cover stays, both rows change
static void ro_block(void *h, int i, int j, int len) {
    int *x = ((RO *)h)->x;
    for (int d = 0; d < len; d++) { int t = x[i + d]; x[i + d] = x[j + d]; x[j + d] = t; }
}
static void ro_swap(void *h) {
    RO *S = h;
    if (S->N < 2) return;
    int a = rng_below(&S->c.rng, S->N), b = rng_below(&S->c.rng, S->N - 1);
    if (b >= a) b++;
    int L = 1 + rng_below(&S->c.rng, 7), d0 = rng_below(&S->c.rng, S->D), d1 = d0 + L > S->D ? S->D : d0 + L;
    int *xa = S->x + (long)a * S->D, *xb = S->x + (long)b * S->D, same = 1;
    for (int d = d0; d < d1; d++) { if (!ro_has(S, a, xb[d]) || !ro_has(S, b, xa[d])) return; same &= xa[d] == xb[d]; }
    if (same) return;
    S->c.nlog = 0;
    int i = a * S->D + d0, j = b * S->D + d0;
    tc_log(&S->c, i, j, d1 - d0);
    ro_block(S, i, j, d1 - d0);
    if (!ro_ok(S, a, d0, xa[d0]) || !ro_ok(S, b, d0, xb[d0]) || !ro_ok(S, a, d1 - 1, xa[d1 - 1]) || !ro_ok(S, b, d1 - 1, xb[d1 - 1])) {
        tc_rewind(&S->c, ro_block); return;
    }
    long ra = ro_row(S, a), rb = ro_row(S, b), dl = ra + rb - S->rc[a] - S->rc[b];
    S->soft += dl;
    if (tc_trial(&S->c, dl, ro_block)) { S->rc[a] = ra; S->rc[b] = rb; }
    else S->soft -= dl;
}

static void ro_cross(void *h) {   // a drawn half of the nurses take the other roster's rows
    RO *S = h;
    for (int n = 0; n < S->N; n++) if (rng_below(&S->c.rng, 2)) ro_set_row(S, n, S->c.fp + (long)n * S->D);
}

static void ro_restore(void *h) {   // from the walk's best once it has one with no cover missing
    RO *S = h;
    if (S->c.beste < RO_NONE) for (int n = 0; n < S->N; n++) ro_set_row(S, n, S->c.bp + (long)n * S->D);
}
static long ro_book(void *h) { return ((RO *)h)->miss; }

// A window has one equality per nurse and a cover row per requested
// (day, shift, skill). Two shortfall columns distinguish missing the optimum
// from missing the minimum. The pricing path starts in the state left by
// earlier days and charges the fixed suffix from each possible end state.
// The tree branches on projected day assignments. A full rest/work split
// covers both sides, so the least remaining bound can prove optimality.
// In a heuristic dive the pool survives a retry, but its bound stays local.
#define RO_CGM 100
#define RO_CGA 0.8
#define RO_CGR 3
#define RO_CGH 7        // a window's days after the ones it keeps
#define RO_CGEPS 0.01
#define RO_IPX 1e-8
#define RO_IPK 1
#define RO_IPS 1e-3
#define RO_IPP 20       // after the crossover, the nonbasic columns of reduced cost above this leave the pool
#define RO_BPD 1
#define RO_BPR 10
#define RO_BPB 0.9
#define RO_BPF 8
#define RO_BPL 0.5
#define RO_BPX 2
#define RO_CDW 0.2      // best first: a weekend's advantage in the rest / work branching, and the nurses' base score
#define RO_CDB 0.2
#define RO_BPT 2        // the whole horizon's tree goes on best first where the time to its second clock holds this many
                        // times the time to its first leaf
#define RO_CGNO (1L << 40)   // a forbidden succession into the days after a window
#define RO_CGOPS 8      // the paths' and the LP's counted operations in a unit of the walk's work
#define RO_CGK 92       // the whole master's and its dive's work in units of N^2 times one row's path, RO_CGKI N times
#define RO_CGKI 900     // it with the interior point root, the windows' RO_CGKW N times their paths (uhps_ro_cgwork)
#define RO_CGKW 2002
#define RO_CGP 4        // an in-place re-solve's primal simplex: at most this many pivots a row
#define RO_CGO 10       // the in-place LP holds a column at its lower bound while its reduced cost stays below this
#define RO_LNSW 14      // a large neighbourhood's days (uhps_ro_lns)

typedef struct {
    RO *S;
    int lm, P, RS, M1, W1, NS;     // path: run lengths below lm; classes (off, shifts); run states; counts of
                                   // assignments and of worked weekends in the window; states a day
    int a, e;                      // the window's days
    int *st0;                      // per nurse her state entering the window (run state) and her assignments and
                                   // worked weekends outside it
    long *ct;                      // per nurse and run state at the window's end the cost of her days after it
    int *tn; long *tcst;           // one nurse's run-state transitions (-1 forbidden), their cost
    double *va, *vb; int *bk, *act, *actn, *bcd;
    int mc, *crow, *need, *low;    // cover rows: per (day, code) its row (-1 none); a row's optimum and minimum
    int nc, cap, *cn, *cx; double *cc;   // the columns: nurse, row, own cost
    int *fix;                      // a nurse's fixed column, -1 free
    int ipm;                       // the whole horizon's root by the interior point
    Mtree *T;                      // the LP now
    int64_t ops;                   // counted operations outside the LP and in the windows before
    long end;                      // walk limit, reserving the window's installation and possible undo
    int64_t path;                  // at most this many operations to price and insert one path
    int stopped;
    double wlow;                   // a nurse missing below a minimum cover in the master
    double dl;                     // > 0: the whole horizon's branch-and-price with no leaf ends at this CPU second
    double dl2, t0;                // > 0: after its first leaf, at this CPU second; t0: the CPU second it started
    uint64_t *rest; int nrest;     // per nurse and day the codes her columns may take (bit 0 off, 1 + s * K + k), whether
    double *cv, *fv;               // any is restricted; the LP's value of each (nurse, day, class or code)
    double *pr, *y, *ys, *val; int *col, *top;   // prices, duals, the stability centre; the dive's largest columns
    int bfp;                       // best first on: the LP changed in place
    int bfr;                       // best first from the root allowed (uhps_ro_cg's bp 2)
    int rw;                        // that tree the rest / work tree with its bound (bp 3)
    int *lj, *jl;                  // each pool column's LP column (-1 none: closed or not yet in), each LP column's
                                   // pool column
} RoCG;

// a day of class q (0 off, 1 + s shift s) after the run state (p, L1, L2): the class of the day before, the run of
// work or of days off it ends, its shift's run, lengths capped at lm - 1. Returns the run costs the day adds: an
// excess per day, a deficit when a run closes.
static long ro_step(const RO *S, const int *c, int lm, int *p, int *L1, int *L2, int q) {
    const int *w = S->w;
    int cap = lm - 1;
    long cost = 0;
    if (q == 0) {
        if (*p == 0) { cost += w[2] * (*L1 + 1 > c[5]); *L1 = *L1 + 1 < cap ? *L1 + 1 : cap; return cost; }
        cost += w[1] * ro_under(c[2], *L1) + w[3] * ro_under(S->smin[*p - 1], *L2);
        *p = 0; *L1 = 1; *L2 = 0;
        return cost + w[2] * (1 > c[5]);
    }
    int s = q - 1;
    if (*p == 0) {
        if (*L1 > 0) cost += w[2] * ro_under(c[4], *L1);
        *p = q; *L1 = *L2 = 1;
        return cost + w[1] * (1 > c[3]) + w[3] * (1 > S->smax[s]);
    }
    cost += w[1] * (*L1 + 1 > c[3]); *L1 = *L1 + 1 < cap ? *L1 + 1 : cap;
    if (*p == q) { cost += w[3] * (*L2 + 1 > S->smax[s]); *L2 = *L2 + 1 < cap ? *L2 + 1 : cap; }
    else { cost += w[3] * (ro_under(S->smin[*p - 1], *L2) + (1 > S->smax[s])); *p = q; *L2 = 1; }
    return cost;
}

// the minima of the runs open at the last day (when judged)
static long ro_tend(const RO *S, const int *c, int p, int L1, int L2) {
    const int *w = S->w;
    return !w[8] || L1 == 0 ? 0 : p == 0 ? w[2] * ro_under(c[4], L1) : w[1] * ro_under(c[2], L1) + w[3] * ro_under(S->smin[p - 1], L2);
}

// the end of nurse n's window after m assignments and k worked weekends in it, te the cost of her days after it from
// its run state: her total and weekend bounds over the kept days, the window's and the days after
static long ro_end(const RoCG *G, int n, long te, int m, int k) {
    const RO *S = G->S;
    const int *c = S->con + 8L * n, *h = S->hist + 6L * n, *w = S->w, *s0 = G->st0 + 3L * n;
    int T = h[4] + s0[1] + m, W = h[5] + s0[2] + k;
    return te + w[6] * (ro_under(c[0], T) + ro_under(T, c[1])) + w[7] * ro_under(W, c[6]);
}

// nurse n's row x over days d0 .. d1 - 1 from the state st (p, L1, L2, assignments, worked weekends; updated): the
// costs of its days
static long ro_seg(const RoCG *G, int n, const int *x, int d0, int d1, int *st) {
    const RO *S = G->S;
    const int *c = S->con + 8L * n, *w = S->w;
    long cost = 0;
    for (int d = d0; d < d1; d++) {
        int q = x[d] < 0 ? 0 : 1 + x[d] / S->K, sun = d % 7 == 6;
        for (int i = S->rq_off[n]; i < S->rq_off[n + 1]; i++) if (S->rq[i] / (S->S + 1) == d) {
            int s = S->rq[i] % (S->S + 1) - 1;
            if (q > 0 && (s < 0 || q - 1 == s)) cost += w[4];
        }
        if (sun && c[7] && (st[0] > 0) != (q > 0)) cost += w[5];
        st[4] += sun && (st[0] > 0 || q > 0); st[3] += q > 0;
        cost += ro_step(S, c, G->lm, st, st + 1, st + 2, q);
    }
    return cost;
}

// nurse n's state before day 0 (her history)
static void ro_hist(const RoCG *G, int n, int *st) {
    const int *h = G->S->hist + 6L * n;
    int cap = G->lm - 1;
    if (h[0] >= 0) { st[0] = 1 + h[0]; st[1] = h[2] < cap ? h[2] : cap; st[2] = h[1] < cap ? h[1] : cap; }
    else { st[0] = 0; st[1] = h[3] < cap ? h[3] : cap; st[2] = 0; }
    st[3] = st[4] = 0;
}

// The window shares are soft. The enclosing call's cap includes row probes and every previous window.
static int64_t ro_used(const RoCG *G) { return G->ops + (G->T ? G->T->L->work : 0); }
static int64_t ro_left(void *ctx) {
    RoCG *G = ctx;
    return G->stopped ? 0 : (G->end - G->S->c.work) * RO_CGOPS - ro_used(G);
}

static int ro_fits(RoCG *G, int64_t cost) {
    if (cost > ro_left(G)) G->stopped = 1;
    return !G->stopped;
}

// nurse n's cheapest days of the window with each (day, code) at the price pr[d * S * K + code] (her soft cost plus the
// prices): a shortest path over (run state; assignments; worked weekends), into out; returns its value
static double ro_path(RoCG *G, int n, const double *pr, int *out) {
    if (!ro_fits(G, G->path)) return HUGE_VAL;
    RO *S = G->S;
    const int *c = S->con + 8L * n, *w = S->w;
    int K = S->K, Sn = S->S, lm = G->lm, P = G->P, RS = G->RS, M1 = G->M1, W1 = G->W1, a = G->a, e = G->e;
    for (int rs = 0; rs < RS; rs++) {   // her transitions and end costs
        int p = rs / (lm * lm), l1 = rs / lm % lm, l2 = rs % lm;
        for (int q = 0; q < P; q++) {
            int pp = p, aa = l1, bb = l2;
            if (p > 0 && q > 0 && S->forb[(p - 1) * Sn + q - 1]) { G->tn[rs * P + q] = -1; continue; }
            G->tcst[rs * P + q] = ro_step(S, c, lm, &pp, &aa, &bb, q);
            G->tn[rs * P + q] = (pp * lm + aa) * lm + bb;
        }
    }
    // a run state's values are read only while it is active: its block is set to HUGE_VAL when it becomes so
    const int MW = M1 * W1;
    double *cur = G->va, *nxt = G->vb;
    memset(G->act, 0, sizeof(int) * RS);
    int r0 = G->st0[3L * n];
    for (int i = 0; i < MW; i++) cur[(long)r0 * MW + i] = HUGE_VAL;
    cur[(long)r0 * MW] = 0; G->act[r0] = 1;
    int64_t ops = (int64_t)RS * P + G->NS;
    for (int d = a; d < e; d++) {
        double bp[P], rq[P];
        int *bc = G->bcd + (d - a) * P, sun = d % 7 == 6, nm = d - a + 1, nk = d / 7 - a / 7 + 1;
        const double *pd = pr + (long)d * Sn * K;
        uint64_t rs0 = G->rest[(long)n * S->D + d];
        bp[0] = rs0 & 1 ? 0 : HUGE_VAL; bc[0] = -1;
        for (int s = 0; s < Sn; s++) {
            Choice pick = CHOICE_EMPTY;
            for (int k = 0; k < K; k++) if (S->nsk[(long)n * K + k] && (rs0 >> (1 + s * K + k) & 1))
                choice_offer(&pick, s * K + k, 0, pd[s * K + k], NULL);
            bc[s + 1] = pick.value; bp[s + 1] = pick.cost;
        }
        for (int q = 0; q < P; q++) rq[q] = 0;
        for (int i = S->rq_off[n]; i < S->rq_off[n + 1]; i++) if (S->rq[i] / (Sn + 1) == d) {
            int s = S->rq[i] % (Sn + 1) - 1;
            for (int q = 1; q < P; q++) if (s < 0 || q - 1 == s) rq[q] += w[4];
        }
        memset(G->actn, 0, sizeof(int) * RS);
        int *back = G->bk + (long)(d - a) * G->NS;
        for (int rs = 0; rs < RS; rs++) {
            if (!G->act[rs]) continue;
            int p = rs / (lm * lm);
            const double *restrict src = cur + (long)rs * MW;
            for (int q = 0; q < P; q++) {
                int t = G->tn[rs * P + q];
                if (t < 0 || bp[q] == HUGE_VAL) continue;
                double add = G->tcst[rs * P + q] + bp[q] + rq[q] + (sun && c[7] && (p > 0) != (q > 0) ? w[5] : 0);
                int dm = q > 0, dk = sun && (p > 0 || q > 0), tag = rs * P + q;
                if (!G->actn[t]) { for (int i = 0; i < MW; i++) nxt[(long)t * MW + i] = HUGE_VAL; G->actn[t] = 1; }
                double *restrict dst = nxt + (long)t * MW + dm * W1 + dk;
                int *restrict bt = back + (long)t * MW + dm * W1 + dk;
                // Unreached weekend counts are infinite. Scan across that padding
                // for contiguous relaxations, stopping at the last reachable pair.
                for (int i = 0; i < (nm - 1) * W1 + nk; i++) {
                    double v = src[i] + add;
                    if (v < dst[i]) { dst[i] = v; bt[i] = tag; }
                }
                ops += nm * nk;
            }
        }
        ops += G->NS;
        double *tv = cur; cur = nxt; nxt = tv;
        int *ta = G->act; G->act = G->actn; G->actn = ta;
    }
    Choice best = CHOICE_EMPTY;
    for (int rs = 0; rs < RS; rs++) if (G->act[rs]) for (int m = 0; m < M1; m++) for (int k = 0; k < W1; k++) {
        double v = cur[((long)rs * M1 + m) * W1 + k];
        if (v == HUGE_VAL) continue;
        v += ro_end(G, n, G->ct[(long)n * RS + rs], m, k);
        choice_offer(&best, rs, m * W1 + k, v, NULL);
    }
    G->ops += ops + G->NS;
    int brs = best.value, bm = best.detail / W1, bkw = best.detail % W1;
    if (brs < 0) return HUGE_VAL;
    for (int d = e - 1; d >= a; d--) {
        int tag = G->bk[(long)(d - a) * G->NS + ((long)brs * M1 + bm) * W1 + bkw], q = tag % P, rs = tag / P, p = rs / (lm * lm);
        out[d] = q > 0 ? G->bcd[(d - a) * P + q] : -1;
        bm -= q > 0; bkw -= d % 7 == 6 && (p > 0 || q > 0); brs = rs;
    }
    return best.cost;
}

// nurse n's days x of the window into the columns at her own soft cost over them
static void ro_cg_add(RoCG *G, int n, const int *x) {
    int D = G->S->D, lm = G->lm;
    if (G->nc == G->cap) {
        G->cap *= 2;
        G->cn = realloc(G->cn, sizeof(int) * G->cap); G->cc = realloc(G->cc, sizeof(double) * G->cap);
        G->cx = realloc(G->cx, sizeof(int) * (long)G->cap * D);
        G->lj = realloc(G->lj, sizeof(int) * G->cap); G->jl = realloc(G->jl, sizeof(int) * G->cap);
    }
    G->lj[G->nc] = -1;
    int j = G->nc++, *s0 = G->st0 + 3L * n, st[5] = {s0[0] / (lm * lm), s0[0] / lm % lm, s0[0] % lm, 0, 0};
    memcpy(G->cx + (long)j * D, x, sizeof(int) * D);
    G->cn[j] = n;
    long c = ro_seg(G, n, x, G->a, G->e, st);
    G->cc[j] = c + ro_end(G, n, G->ct[(long)n * G->RS + (st[0] * lm + st[1]) * lm + st[2]], st[3], st[4]);
    G->S->c.work += G->e - G->a;
}

// A fixed group can use only its chosen column. Otherwise enforce the day masks.
static int ro_cg_open(const void *ctx, int j) {
    const RoCG *G = ctx;
    int f = G->fix[G->cn[j]], D = G->S->D;
    if (f >= 0) return f == j;
    for (int d = G->a; d < G->e && G->nrest; d++) if (!(G->rest[(long)G->cn[j] * D + d] >> (1 + G->cx[(long)j * D + d]) & 1)) return 0;
    return 1;
}

static int ro_cg_rows(const void *ctx, int j, int *rows) {
    const RoCG *G = ctx;
    const int *x = G->cx + (long)j * G->S->D;
    int SK = G->S->S * G->S->K, k = 0;
    for (int d = G->a; d < G->e; d++) if (x[d] >= 0 && G->crow[d * SK + x[d]] >= 0) rows[k++] = G->crow[d * SK + x[d]];
    rows[k++] = G->mc + G->cn[j];
    return k;
}

static MtColumns ro_columns(void *ctx) {
    RoCG *G = ctx;
    return (MtColumns){G->nc, 2 * G->mc, G->e - G->a + 1, G->lj, G->jl, G->cn, G->fix, G->cc,
                       G, ro_cg_open, ro_cg_rows, &G->ops, &G->S->c.work};
}

static inline double ro_x(const RoCG *G, const Mt *L, int j) { return G->lj[j] >= 0 ? mt_val(L, 2 * G->mc + G->lj[j]) : 0; }

// Simplex checks wlim between pivots. Leave room for the last pivot and refactor
// (sum of squared trailing dimensions), triangular solves, slack retry and pool scans.
static int64_t ro_lp_limit(RoCG *G) {
    int64_t m = G->mc + G->S->N, width = G->e - G->a + 1;
    int64_t reserve = m*m*m/3 + 16*m*m + (8*BASIS_REFAC + 128)*m + 64*width*G->nc;
    if (G->bfp) reserve += 2*m*m*m + (BASIS_REFAC + 32)*m*m; // refresh all steepest-edge weights
    if (!ro_fits(G, reserve + 1)) return 0;
    return ro_left(G) - reserve + (G->T ? G->T->L->work : 0);
}

// Two bounded slack columns for each cover row, one equality per nurse.
static void ro_cg_master(RoCG *G, int64_t wlim, const MtBasis *basis, const int *map) {
    int64_t hard = ro_lp_limit(G);
    if (!hard) return;
    MtColumns p = ro_columns(G);
    int m = G->mc + G->S->N, n = p.offset + p.n, *row = malloc(sizeof(int) * p.offset);
    double *cost = malloc(sizeof(double) * (3L * n + 2L * m)), *lo = cost + n, *up = lo + n, *rlo = up + n, *rup = rlo + m;
    for (int r = 0; r < G->mc; r++) {
        rlo[r] = G->need[r]; rup[r] = INFINITY;
        int j = 2 * r;
        row[j] = row[j+1] = r;
        lo[j] = lo[j+1] = 0;
        cost[j] = G->S->w[0]; up[j] = G->need[r] - G->low[r];
        cost[j+1] = G->wlow; up[j+1] = G->low[r];
    }
    for (int r = G->mc; r < m; r++) rlo[r] = rup[r] = 1;
    G->T = mt_master(&p, G->T, m, rlo, rup, row, cost, lo, up, basis, map, wlim < hard ? wlim : hard, ro_until());
    if (G->T->L->work >= hard) G->stopped = 1;
    free(cost); free(row);
}

// The shortest path includes the cover prices but not the convexity dual.
// Charge both shortfall tiers at their minimizing bounds. A fixed nurse
// contributes the price of her one permitted path.
static double ro_price(void *ctx, const double *y, const double *dual, int first) {
    RoCG *G = ctx;
    RO *S = G->S;
    int D = S->D, SK = S->S * S->K, *col = G->col;
    double lag = 0;
    for (int r = 0; r < G->mc; r++) {
        double v = fmax(y[r], 0);
        lag += v * G->need[r] + (G->need[r] - G->low[r]) * fmin(0, S->w[0] - v) + G->low[r] * fmin(0, G->wlow - v);
    }
    for (long i = 0; i < (long)D * SK; i++) G->pr[i] = G->crow[i] >= 0 ? -fmax(y[G->crow[i]], 0) : 0;
    for (int n = 0; n < S->N; n++) {
        if (cpu_expired()) return -INFINITY;
        if (G->fix[n] >= 0) {
            const int *x = G->cx + (long)G->fix[n] * D;
            lag += G->cc[G->fix[n]];
            for (int d = G->a; d < G->e; d++) if (x[d] >= 0) lag += G->pr[d * SK + x[d]];
            continue;
        }
        double v = ro_path(G, n, G->pr, col);
        if (G->stopped) return -INFINITY;
        lag += v;
        if (v == HUGE_VAL) continue;
        int j = first;
        while (j < G->nc && G->cn[j] != n) j++;
        if (j < G->nc && !memcmp(G->cx + (long)j * D + G->a, col + G->a, sizeof(int) * (G->e - G->a))) continue;
        ro_cg_add(G, n, col);
        MtColumns p = ro_columns(G);
        if (!(p.cost[p.n-1] + mt_reduced(&p, p.n-1, dual, NULL, 0) < -RO_CGEPS)) G->nc--;
    }
    return lag;
}

static void ro_cg_lpb(RoCG *G, int64_t wlim, const MtBasis *basis) {
    if (!G->T || !G->bfp) { ro_cg_master(G, wlim, basis, NULL); return; }
    int64_t hard = ro_lp_limit(G);
    if (!hard) return;
    MtColumns p = ro_columns(G);
    G->ops += (int64_t)G->nc * (G->nrest ? G->e - G->a : 1);
    if (!mt_sync(&p, G->T->L, basis, RO_CGO, (int64_t)RO_CGP * G->T->L->m, wlim, ro_until(), hard, RO_CGOPS)) G->stopped = 1;
}

static void ro_cg_lp(void *ctx, int64_t wlim) { ro_cg_lpb(ctx, wlim, NULL); }

// Carry the retained columns' schedules and the fixed nurses through the pool map.
static void ro_cg_purge(RoCG *G, double th, int js, int closed, int64_t wlim) {
    if (!ro_lp_limit(G)) return;
    MtColumns p = ro_columns(G);
    int *map = mt_purge(&p, G->T->L, js, th, closed, G->bfp), D = G->S->D;
    G->nc = 0;
    for (int j = 0; j < p.n; j++) if (map[j] >= 0) {
        int k = G->nc++;
        if (k == j) continue;
        G->cn[k] = G->cn[j]; G->cc[k] = G->cc[j];
        memcpy(G->cx + (long)k * D, G->cx + (long)j * D, sizeof(int) * D);
    }
    if (closed) for (int i = 0; i < G->S->N; i++) if (G->fix[i] >= js) G->fix[i] = map[G->fix[i]];
    if (G->bfp) ro_cg_lp(G, wlim);
    else ro_cg_master(G, wlim, NULL, map);
    free(map);
}

// the paths' run lengths: kept up to every bound; a shift's maximum only up to the longest maximum work run
static int ro_cg_lm(const RO *S) {
    int lm = 2, mw = 0;
    for (int n = 0; n < S->N; n++) {
        for (int i = 2; i < 6; i++) if (S->con[8L * n + i] + 1 > lm) lm = S->con[8L * n + i] + 1;
        if (S->con[8L * n + 3] > mw) mw = S->con[8L * n + 3];
    }
    for (int s = 0; s < S->S; s++) { int t = S->smax[s] < mw ? S->smax[s] : mw; if (S->smin[s] + 1 > lm) lm = S->smin[s] + 1; if (t + 1 > lm) lm = t + 1; }
    return lm;
}

// one row's path over the largest window when each keeps C days (its transitions a day taken as (S + 1)^2 lm: the run
// states reached grow about as lm)
static double ro_cg_path(const RO *S, int C) {
    double lm = ro_cg_lm(S), P = S->S + 1, top = 0;
    for (int a = 0; a < S->D; a += C) {
        int e = a + C + RO_CGH < S->D ? a + C + RO_CGH : S->D;
        double path = 0;
        for (int d = a; d < e; d++) path += P * P * lm * (d - a + 1) * ((d - a) / 7 + 1);
        if (path > top) top = path;
        if (e == S->D) break;
    }
    return top;
}

// whether the whole horizon's master and dive by the dual simplex root are expected to exceed `left` of the walk's work
static int ro_cg_big(const RO *S, long left) { return RO_CGK * (double)S->N * S->N * ro_cg_path(S, S->D) / RO_CGOPS > left; }

// the master's and its dive's expected work in the walk's units when each window keeps C days, from the size alone:
// one row's path times RO_CGKW times the nurses for shorter windows (their pricing rounds grow slower than the nurses);
// for the whole horizon the lesser of RO_CGK times the nurses squared (the dual simplex root) and RO_CGKI times the
// nurses (the interior point root, its rounds about level in the nurses; set where its dive reaches a leaf within
// RO_BPX times the share)
long uhps_ro_cgwork(void *h, int C) {
    RO *S = h;
    double N = S->N, w = C < S->D ? RO_CGKW * N : fmin(RO_CGK * N * N, RO_CGKI * N);
    return (long)(w * ro_cg_path(S, C) / RO_CGOPS);
}

// the master's scratch for windows of at most Lw days
static RoCG *ro_cg_new(RO *S, int Lw) {
    int N = S->N, D = S->D, SK = S->S * S->K, lm = ro_cg_lm(S);
    RoCG *G = calloc(1, sizeof(RoCG));
    G->end = cap_open(S->c.work) - 2L * N * D;
    if (G->end > INT64_MAX / RO_CGOPS) G->end = INT64_MAX / RO_CGOPS;
    G->S = S; G->lm = lm; G->P = S->S + 1; G->RS = G->P * lm * lm; G->wlow = (1 + RO_CGM) * (double)S->w[0];
    long NSmax = (long)G->RS * (Lw + 1) * (Lw / 7 + 2);
    G->st0 = malloc(sizeof(int) * 3 * N); G->ct = malloc(sizeof(long) * N * G->RS);
    G->tn = malloc(sizeof(int) * G->RS * G->P); G->tcst = malloc(sizeof(long) * G->RS * G->P);
    G->va = malloc(sizeof(double) * NSmax); G->vb = malloc(sizeof(double) * NSmax); G->bk = malloc(sizeof(int) * Lw * NSmax);
    G->act = malloc(sizeof(int) * G->RS); G->actn = malloc(sizeof(int) * G->RS); G->bcd = malloc(sizeof(int) * Lw * G->P);
    G->crow = malloc(sizeof(int) * D * SK); G->need = malloc(sizeof(int) * D * SK); G->low = malloc(sizeof(int) * D * SK);
    G->cap = 4 * N;
    G->cn = malloc(sizeof(int) * G->cap); G->cc = malloc(sizeof(double) * G->cap); G->cx = malloc(sizeof(int) * (long)G->cap * D);
    G->lj = malloc(sizeof(int) * G->cap); G->jl = malloc(sizeof(int) * G->cap);
    G->fix = malloc(sizeof(int) * N);
    int m0 = D * SK + N;
    G->pr = malloc(sizeof(double) * D * SK); G->y = malloc(sizeof(double) * m0); G->ys = malloc(sizeof(double) * m0);
    G->val = malloc(sizeof(double) * N); G->col = malloc(sizeof(int) * D); G->top = malloc(sizeof(int) * N);
    G->rest = malloc(sizeof(uint64_t) * N * D); G->cv = malloc(sizeof(double) * N * D * (1 + SK)); G->fv = malloc(sizeof(double) * N * D * (1 + SK));
    return G;
}

static void ro_cg_del(RoCG *G) {
    free(G->rest); free(G->cv); free(G->fv); free(G->pr); free(G->y); free(G->ys); free(G->val); free(G->col); free(G->top);
    free(G->st0); free(G->ct); free(G->tn); free(G->tcst); free(G->va); free(G->vb); free(G->bk); free(G->act); free(G->actn); free(G->bcd);
    free(G->crow); free(G->need); free(G->low); free(G->cn); free(G->cc); free(G->cx); free(G->fix); free(G->lj); free(G->jl); free(G);
}

// the codes of class q (Q = S + 1: 0 off, 1 + s shift s) or of code q (Q = 1 + S K: 0 off, 1 + s K + k) as a mask
static uint64_t ro_bp_mask(const RO *S, int Q, int q) {
    if (Q > S->S + 1 || q == 0) return (uint64_t)1 << q;
    return (((uint64_t)1 << S->K) - 1) << (1 + (q - 1) * S->K);
}

// an open side of the whole horizon's tree: its parent's LP value and Lagrangian bound, its restrictions and fixes (rest
// NULL: on the stack only), the parent's basis
typedef struct { double z, lb; uint64_t *rest; int *fix; MtBasis basis; } RoOpen;

static void ro_open_free(RoOpen *o) {
    free(o->rest); free(o->fix); mt_basis_free(&o->basis);
    o->rest = NULL; o->fix = NULL;
}

// the basis of L into o, over the whole pool's indices (the slacks, the pool's columns, the logicals)
static void ro_open_basis(const RoCG *G, RoOpen *o, const Mt *L) {
    o->basis = mt_snapshot(L, 2 * G->mc + G->nc, 2 * G->mc, G->jl);
}

// a new open node with the restrictions and fixes now, nurse n's day d restricted to mask instead
static void ro_open(RoCG *G, Mtree *tree, RoOpen parent, int n, int d, uint64_t mask) {
    long ND = (long)G->S->N * G->S->D;
    RoOpen *o = malloc(sizeof(*o));
    *o = parent;
    o->rest = malloc(sizeof(uint64_t) * ND); o->fix = malloc(sizeof(int) * G->S->N);
    memcpy(o->rest, G->rest, sizeof(uint64_t) * ND); memcpy(o->fix, G->fix, sizeof(int) * G->S->N);
    o->rest[(long)n * G->S->D + d] = mask;
    mh_push(tree, (MtNode){.bound = o->lb, .state = o, .id = ++tree->nodes, .estimate = o->z});
}

static void ro_release(void *node) { ro_open_free(node); free(node); }

// A restriction needs its previous domain. A column fix only needs its owner (day -1).
static void ro_bp_push(RoCG *G, RedUndo *stk, RedQueue *chl, int n, int d, uint64_t mask, int closed) {
    uint64_t *r = G->rest + (long)n * G->S->D + d;
    int *t = red_record(stk, 3 + sizeof(*r) / sizeof(int));
    t[0] = n; t[1] = d; t[2] = closed; memcpy(t + 3, r, sizeof(*r));
    *r &= mask; G->nrest++; red_push(chl, n);
}

static void ro_bp_fix(RoCG *G, RedUndo *stk, int n, int j) {
    int *t = red_record(stk, 2);
    t[0] = n; t[1] = -1; G->fix[n] = j;
}

// Backtrack to the first open sibling, or save all such siblings for best-first search.
typedef struct {
    RoCG *G; RoOpen *ob; int *depth;
    RedQueue *changed; Mtree *open;
    int keep, stop;
} RoBack;
static void ro_bp_undo(void *ctx, const int *t) {
    RoBack *b = ctx;
    RoCG *G = b->G;
    if (*b->depth == b->keep) { b->stop = 1; return; }
    int n = t[0], d = t[1], p = *b->depth - 1;
    if (d < 0) G->fix[n] = -1;
    else {
        uint64_t *r = G->rest + (long)n * G->S->D + d, old;
        memcpy(&old, t + 3, sizeof(old));
        if (!t[2]) {
            uint64_t other = old & ~*r;
            if (b->changed) {
                if (b->ob) ro_open_free(b->ob + p);
                *r = other; red_push(b->changed, n); b->stop = 1; return;
            }
            ro_open(G, b->open, b->ob[p], n, d, other);
            b->ob[p] = (RoOpen){0};
        }
        *r = old;
    }
    *b->depth = p;
}

typedef struct { RoCG *G; RedUndo *stk; int nt; } RoDive;
static int ro_take(void *ctx, int j, int whole) {
    RoDive *b = ctx;
    RoCG *G = b->G;
    int n = G->cn[j], D = G->S->D, K = G->S->K;
    if (G->fix[n] >= 0) return 0;
    // Fractional fixes in one batch may not compete for a shift.
    for (int k = 0; !whole && k < b->nt; k++) {
        const int *x = G->cx + (long)j * D, *y = G->cx + (long)G->top[k] * D;
        for (int d = G->a; d < G->e; d++) if (x[d] >= 0 && y[d] >= 0 && x[d] / K == y[d] / K) return 0;
    }
    G->top[b->nt++] = j;
    ro_bp_fix(G, b->stk, n, j);
    return 1;
}

// Project the LP onto day assignments. Try a balanced rest/work split
// before shift membership, or refine integral shifts to individual skills.
static int ro_split(RoCG *G, const double *xv, int codes, int rest, int *Q, int *byrest) {
    RO *S = G->S;
    int N = S->N, D = S->D, w = G->e - G->a;
    double *cv = G->cv, *sc = G->fv;
    for (int lv = 0; lv <= codes; lv++) {
        *Q = lv ? 1 + S->S * S->K : G->P;
        int width = w * *Q;
        memset(cv, 0, sizeof(double) * N * width);
        double cost[N], count[N], cmax = 0, nmax = 0;
        if (rest) for (int n = 0; n < N; n++) cost[n] = count[n] = 0;
        for (int j = 0; j < G->nc; j++) {
            double u = xv ? xv[j] : ro_x(G, G->T->L, j);
            int n = G->cn[j];
            if (u < 1e-9 || G->fix[n] >= 0) continue;
            if (rest) { cost[n] += G->cc[j] * u; count[n]++; }
            for (int d = G->a; d < G->e; d++) {
                int t = G->cx[(long)j * D + d];
                cv[((long)n * w + d - G->a) * *Q + (t < 0 ? 0 : 1 + (lv ? t : t / S->K))] += u;
            }
        }
        G->ops += (int64_t)G->nc * w;
        if (rest) {
            for (int n = 0; n < N; n++) { cmax = fmax(cmax, cost[n]); nmax = fmax(nmax, count[n]); }
            for (int i = 0; i < N * w; i++) {
                int n = i / w;
                double u = cv[i * *Q];
                sc[i] = u < 1e-6 || u > 1 - 1e-6 ? -1 :
                    fmin(u, 1 - u) + RO_CDW * ((G->a + i % w) % 7 >= 5) +
                    RO_CDB * ((1 + cost[n]) / (1 + cmax)) * (count[n] / nmax) / 2;
            }
            int k = mt_estimate(N * w, sc);
            if (k >= 0) { *byrest = 1; return k * *Q; }
        }
        for (int i = 0; i < N * width; i++) sc[i] = cv[i] > 1e-6 && cv[i] < 1 - 1e-6 ? cv[i] : -1;
        int k = mt_estimate(N * width, sc);
        if (k >= 0) return k;
    }
    return -1;
}

// The bounded master has singleton shortfall columns followed by groups
// with sum one. For an interior solve add a surplus to each covering row.
// Its open group columns need no upper bound beyond the group equality.
static void ip_append(Ip *P, MtColumns p, int first) {
    int rows[p.width];
    double unit[p.width];
    for (int i = 0; i < p.width; i++) unit[i] = 1;
    for (int j = first; j < p.n; j++) if (p.open(p.ctx, j)) {
        int k = p.rows(p.ctx, j, rows);
        ip_col(P, p.cost[j], INFINITY, k, rows, unit);
    }
}

static Ip *ip_master(const Mt *L, MtColumns p, int cover, int *map, int *ns) {
    Ip *P = ip_new(L->m, L->lb + L->n);
    double one = 1, neg = -1;
    for (int r = 0; r < cover; r++) {
        for (int i = L->rb[r]; i < L->rb[r+1] && L->rc[i] < p.offset; i++) {
            int j = L->rc[i];
            if (!L->bup[j]) continue;
            map[P->n] = j;
            ip_col(P, L->cost[j], L->bup[j], 1, &r, &one);
        }
        map[P->n] = -1 - r;
        ip_col(P, 0, INFINITY, 1, &r, &neg);
    }
    *ns = P->n;
    ip_append(P, p, 0);
    return P;
}

// Crossover at an unrestricted root. The surplus variables become logicals.
static MtBasis ip_cross(Ip *P, MtColumns p, int ns, const int *map) {
    MtBasis b = {.n = p.offset + p.n, .head = malloc(sizeof(int32_t) * P->m)};
    uint8_t *rows = malloc(P->m);
    int k = ip_basis(P, b.head, rows);
    for (int i = 0; i < k; i++) {
        int v = b.head[i];
        b.head[i] = v >= ns ? p.offset + v - ns : map[v] >= 0 ? map[v] : b.n - 1 - map[v];
    }
    for (int i = 0; i < P->m; i++) if (!rows[i]) b.head[k++] = b.n + i;
    free(rows);
    return b;
}

typedef struct {
    void *ctx;
    Mtree **tree;
    MtColumns (*pool)(void *);
    int64_t (*left)(void *);
    void (*resolve)(void *, int64_t);
    double (*price)(void *, const double *, const double *, int);
    double *y, *centre, mix;
} MtPricing;

#define IP_MIN 1e-6

// Price an implicit master. Only a complete oracle pass can improve the
// lower bound. When smoothing stalls, retry at the solver's own prices.
// An interior root takes both passes and tightens its gap as the bound rises.
static double mt_generate(MtPricing *g, Ip *ip, int root, int rounds, double cut, int64_t limit) {
    double eps = 0.1, bound = -INFINITY;
    MtColumns p = g->pool(g->ctx);
    for (int round = 0; *p.work + (*g->tree)->L->work < limit && g->left(g->ctx) > 0 && !cpu_expired(); round++) {
        Mt *L = (*g->tree)->L;
        int first = p.n;
        if (ip) {
            int64_t w = ip->work;
            int it = ip_solve(ip, eps, 300, g->left(g->ctx));
            *p.work += (ip->work - w) / IP_WORK;
            if (it < 0 || cpu_expired()) break;
        }
        double z = ip ? ip->pobj : mt_objective(L);
        const double *dual = ip ? ip->y : L->y;
        for (double a = root && bound > -INFINITY ? g->mix : 0;; a = 0) {
            for (int i = 0; i < L->m; i++) g->y[i] = a ? a * g->centre[i] + (1 - a) * dual[i] : dual[i];
            double v = g->price(g->ctx, g->y, dual, first);
            if (g->left(g->ctx) <= 0 || cpu_expired()) return bound;
            if (v > bound) {
                bound = v;
                if (root) memcpy(g->centre, g->y, sizeof(double) * L->m);
            }
            p = g->pool(g->ctx);   // the oracle may have grown the pool
            if (!a || (p.n > first && !ip)) break;
        }
        if (bound >= cut) break;
        if (p.n == first) {
            if (!ip || eps <= IP_MIN || z - bound < 1e-4 * fabs(z)) break;
            eps = fmax(IP_MIN, eps / 10);
            continue;
        }
        if (ip) {
            ip_restore(ip);
            ip_append(ip, p, first);
            eps = fmin(eps, fmax(IP_MIN, (z - bound) / (10 * fabs(z))));
        } else g->resolve(g->ctx, limit - *p.work);
        if (rounds ? round + 1 >= rounds : z - bound < 1e-4 * fabs(z)) break;
    }
    return bound;
}

// the whole horizon's root by the interior point IP (freed here): solved, crossed over to a basis the master takes up
// (its soft limit what was left of limw before the solve), the pool then purged; 0 when the tree cannot go on (no
// basis, stopped or out of time)
static int ro_root_ip(RoCG *G, Ip *IP, int64_t limw, int ns, int *smap) {
    int64_t w0 = IP->work, soft = limw - G->ops;
    if (ip_solve(IP, RO_IPX, 100, ro_left(G)) < 0) G->stopped = 1;
    // Each of n crossover columns costs at most m squared. Bill solve and crossover together.
    MtBasis basis = {0};
    if (!cpu_expired() && ro_fits(G, (IP->work - w0 + (int64_t)IP->m * IP->m * IP->n) / IP_WORK))
        basis = ip_cross(IP, ro_columns(G), ns, smap);
    G->ops += (IP->work - w0) / IP_WORK;
    if (!basis.head) { ip_free(IP); return 0; }
    ro_cg_master(G, soft, &basis, NULL);
    mt_basis_free(&basis);
    ip_free(IP);
    if (G->stopped || cpu_expired()) return 0;
    ro_cg_purge(G, RO_IPP, 0, 0, limw - G->ops);
    return !G->stopped;
}

// a node priced by the interior point IP (freed here; its first column ip0, the node's first nn0, the pool's columns
// open to it from ns): the columns' values (those the node added kept only above RO_IPS) and its objective into *zi;
// NULL when stopped or out of time
static double *ro_node_ip(RoCG *G, Ip *IP, int nn0, int ip0, int ns, double *zi) {
    int D = G->S->D;
    int64_t w0 = IP->work;
    if (ip_solve(IP, IP_MIN, 300, ro_left(G)) < 0) G->stopped = 1;
    G->ops += (IP->work - w0) / IP_WORK;
    if (G->stopped || cpu_expired()) { ip_free(IP); return NULL; }
    double *xv = malloc(sizeof(double) * G->nc);
    for (int j = 0, q = ns; j < nn0; j++) xv[j] = ro_cg_open(G, j) ? IP->x[q++] : 0;
    int k = nn0;
    for (int j = nn0; j < G->nc; j++) {
        int q = ip0 + j - nn0;
        if (q < IP->n && IP->x[q] <= RO_IPS) continue;
        if (k != j) { G->cn[k] = G->cn[j]; G->cc[k] = G->cc[j]; memcpy(G->cx + (long)k * D, G->cx + (long)j * D, sizeof(int) * D); }
        xv[k++] = q < IP->n ? IP->x[q] : 0;
    }
    G->nc = k; *zi = IP->pobj;
    ip_free(IP);
    return xv;
}

// with no nurse fixed, the branching on (bn, bi) closed as well: every other fractional (nurse, day, class or code) of
// at least RO_BPB or among the largest 1 / RO_BPF of them, none below RO_BPL (on the interior point's values, ip:
// fractional nearly everywhere, RO_BPB only), restricted onto the stack; their count
static int ro_bp_close(RoCG *G, RedUndo *stk, RedQueue *chl, int bn, int bi, int Q, int ip) {
    RO *S = G->S;
    int N = S->N, Lw = G->e - G->a, nf = 0, pushed = 0;
    double *cv = G->cv, *fv = G->fv, th = RO_BPB;
    for (int i = 0; i < N * Lw * Q && !ip; i++) if (G->fix[i / (Lw * Q)] < 0 && cv[i] > 1e-6 && cv[i] < 1 - 1e-6) fv[nf++] = -cv[i];
    if (nf / RO_BPF > 0) {
        qsort(fv, nf, sizeof(double), dbl_asc);
        if (-fv[nf / RO_BPF - 1] < th) th = -fv[nf / RO_BPF - 1];
    }
    if (th < RO_BPL) th = RO_BPL;
    for (int n = 0; n < N; n++) if (G->fix[n] < 0) for (int i = 0; i < Lw * Q; i++) {
        double u = cv[(long)n * Lw * Q + i];
        if (u >= th && u < 1 - 1e-6 && (n != bn || i != bi)) {
            ro_bp_push(G, stk, chl, n, G->a + i / Q, ro_bp_mask(S, Q, i % Q), 1); pushed++;
        }
    }
    return pushed;
}

// the master over window [a, e) and its dive (bp: its branch-and-price, on until limw)
// within limw of the counted operations: X holds each nurse's days before a, the walk's state her days of the window
// (her first column) and after it; nurses with fr[n] == 0 keep their first column fixed (fr NULL: all free); each
// nurse's column into G->fix (branch-and-price: of the best roster found below her first columns' cost, else her first
// or, on the whole horizon, whose purge may drop it, -1: her days kept); 0 when the whole horizon's root left no room
// for its dive (every nurse -1)
static int ro_cg_win(RoCG *G, const int *X, int a, int e, const unsigned char *fr, int bp, int64_t limw) {
    RO *S = G->S;
    int N = S->N, D = S->D, SK = S->S * S->K, lm = G->lm, *col = G->col, *top = G->top;
    double *pr = G->pr, *val = G->val;
    MtPricing pricing = {G, &G->T, ro_columns, ro_left, ro_cg_lp, ro_price, G->y, G->ys, RO_CGA};
    G->a = a; G->e = e; G->M1 = e - a + 1; G->W1 = e / 7 - a / 7 + 1; G->NS = G->RS * G->M1 * G->W1;
    if (!ro_fits(G, (int64_t)N * ((long)G->RS * (D - e) + RO_CGOPS * (e - a)))) return 0;
    G->path = (int64_t)G->NS * (e - a + 2) + (long)G->RS * G->P + RO_CGOPS * (e - a);
    for (int d = a; d < e; d++) G->path += (int64_t)G->RS * G->P * (d - a + 1) * (d/7 - a/7 + 1);
    G->mc = 0;
    for (long i = 0; i < (long)D * SK; i++) {
        G->crow[i] = -1;
        if (i >= (long)a * SK && i < (long)e * SK && S->copt[i] > 0) {
            G->need[G->mc] = S->copt[i]; G->low[G->mc] = S->cmin[i] < S->copt[i] ? S->cmin[i] : S->copt[i]; G->crow[i] = G->mc++;
        }
    }
    int mc = G->mc, nfree = 0;
    for (long i = 0; i < (long)N * D; i++) G->rest[i] = ~(uint64_t)0;
    G->nrest = 0;
    G->nc = 0;
    for (int n = 0; n < N; n++) {   // her state after the kept days, her walk's days after the window and their cost
                                    // from each run state; her walk's days of the window as the first column
        int st[5], *x = (int *)X + (long)n * D, *s0 = G->st0 + 3L * n, *xw = S->x + (long)n * D;
        ro_hist(G, n, st);
        ro_seg(G, n, x, 0, a, st);
        int t[5] = {0, 0, 0, 0, 0};   // the days after: their assignments and worked weekends whatever the state
        ro_seg(G, n, xw, e, D, t);
        s0[0] = (st[0] * lm + st[1]) * lm + st[2]; s0[1] = st[3] + t[3]; s0[2] = st[4] + t[4];
        for (int rs = 0; rs < G->RS; rs++) {
            int u[5] = {rs / (lm * lm), rs / lm % lm, rs % lm, 0, 0};
            long *ct = G->ct + (long)n * G->RS + rs;
            if (e < D && u[0] > 0 && xw[e] >= 0 && S->forb[(u[0] - 1) * S->S + xw[e] / S->K]) { *ct = RO_CGNO; continue; }
            *ct = ro_seg(G, n, xw, e, D, u);
            *ct += ro_tend(S, S->con + 8L * n, u[0], u[1], u[2]);
        }
        G->ops += (int64_t)G->RS * (D - e);
        memcpy(col, S->x + (long)n * D, sizeof(int) * D);
        if (a > 0 && x[a - 1] >= 0 && col[a] >= 0 && S->forb[(x[a - 1] / S->K) * S->S + col[a] / S->K]) col[a] = -1;
        ro_cg_add(G, n, col);
        if (fr && !fr[n]) G->fix[n] = G->nc - 1; else { G->fix[n] = -1; nfree++; }
    }
    int64_t lim0 = limw;
    if (bp && !fr) limw = RO_BPX * lim0;
    ro_cg_lp(G, limw - G->ops);
    if (!G->T) return 0;
    Ip *IP = NULL;   // the whole horizon's root (where G->ipm) and its nodes' pricing rounds by the interior point
    int *smap = bp && !fr ? malloc(sizeof(int) * 3 * mc) : NULL, ns = 0;
    int root = 1, sp = 0, heavy = 0, found = 0, kept = 1, *bfix = bp ? malloc(sizeof(int) * N) : NULL;
    RedQueue chl = bp ? red_queue(N, RED_FIFO) : (RedQueue){0};
    RedUndo stk = {0};
    long nstk = (long)N * (e - a) * (1 + SK) + N + 1;
    // Saved siblings can enter the heap after the first descent.
    int full = bp && !fr && e - a == D && G->dl2 > 0, bf = 0, jmp = 0;
    double tl1 = 0, tlast = 0;   // best first after the first leaf: the CPU seconds that leaf took, the last better leaf's
    Mtree open = {.estimates = 1, .release = ro_release};
    RoOpen *ob = full ? calloc(nstk, sizeof(RoOpen)) : NULL, jo;
    int dstart = 0, js = 0, cmpl = 0, split = 0;
    // Include the current dive start until it branches and retain bounds of unbranched leaves.
    double pend = -HUGE_VAL, ldone = HUGE_VAL;
    int prefix = 0;   // column fixes to keep on a retry, -1 after it
    double gr = 0;   // the objective's grain: the weights' greatest common divisor (the slacks' costs are multiples)
    for (int i = 0; i < 8; i++) { long u = S->w[i], v = (long)gr; while (v) { long t = u % v; u = v; v = t; } gr = u; }
    if (gr < 1) gr = 1;
    MtPick *cvs = NULL;
    double Lb = -HUGE_VAL, Ln = -HUGE_VAL, cut = HUGE_VAL;
    while (nfree > 0 && !G->stopped && !cpu_expired()) {
        int nn0 = G->nc, ip0 = 0;    // the node's first column, its interior point's index
        double *xv = NULL, zi = 0;   // a node priced by the interior point: its columns' values, its objective
        if (heavy || (root && bp && !fr && G->ipm)) {
            IP = ip_master(G->T->L, ro_columns(G), mc, smap, &ns);
            ip0 = IP->n;
        }
        if (bp && root && ro_used(G) < limw) cut = mt_objective(G->T->L) - RO_BPD;
        Ln = mt_generate(&pricing, IP, root, root || bf ? 0 : bp ? RO_BPR : RO_CGR, cut, limw);
        if (root) Lb = Ln;
        if (G->stopped || cpu_expired()) break;
        if (IP) {
            Ip *ip = IP;
            IP = NULL;
            if (root ? !ro_root_ip(G, ip, limw, ns, smap) : !(xv = ro_node_ip(G, ip, nn0, ip0, ns, &zi))) break;
        }
        if (root && bp && !fr && e - a == D && G->dl <= 0 && ro_used(G) + uhps_ro_cgwork(S, D) * (int64_t)RO_CGOPS > RO_BPX * lim0) { kept = 0; break; }
        if (root && bp && !fr && a == 0 && e == D && Lb > S->lb) S->lb = Lb;
        // After crossover the basis is ready for column dives too. Allow a root's time for each of three dives.
        if (root && full && G->bfr && (!G->ipm || G->dl2 - G->t0 > 4 * (cpu_now() - G->t0))) {
            bf = dstart = G->bfp = 1; split = cmpl = G->rw;
        }
        Mt *L = G->T->L;
        root = 0;
        // each free nurse's largest column; the whole ones fixed and, of the rest, the one closest to whole (the
        // simplex taken up again where the interior point's values look whole)
        for (int pass = 0; pass < 2; pass++) {
            for (int n = 0; n < N; n++) { val[n] = -1; top[n] = -1; }
            for (int j = 0; j < G->nc; j++) {
                int n = G->cn[j]; double v = xv ? xv[j] : ro_x(G, L, j);
                if (G->fix[n] < 0 && v > val[n]) { val[n] = v; top[n] = j; }
            }
            int whole = xv != NULL;
            for (int n = 0; n < N && whole; n++) if (G->fix[n] < 0 && val[n] <= 1 - 1e-3) whole = 0;
            if (!whole) break;
            free(xv); xv = NULL;
            ro_cg_lp(G, limw - G->ops);
            if (G->stopped) break;
            L = G->T->L;
        }
        if (!ro_fits(G, (int64_t)G->nc * (2 * (e - a) + 8))) { free(xv); break; }
        if (bp) {   // branch-and-price, depth first: a node whose bound reaches the cutoff or whose LP is whole ends
            int Lw = e - a, integ = 1, bn = -1, bi = -1, Q = G->P, byrest = 0;
            double zl = xv ? zi : mt_objective(L);
            for (int n = 0; n < N; n++) if (G->fix[n] < 0 && val[n] <= 1 - 1e-6) integ = 0;
            if (G->dl > 0 && !found) {   // no leaf yet: past the cap, a share's room a node until the clock's end
                int64_t on = ro_used(G) + lim0;
                limw = cpu_now() >= G->dl ? 0 : on > RO_BPX * lim0 ? on : RO_BPX * lim0;
            }
            double now = cpu_now();
            if (bf && found) limw = now >= G->dl2 ? 0 : INT64_MAX / 4;
            int prune = Ln >= cut || ro_used(G) >= limw;
            if (dstart) prefix = 0;
            // A small increase from the root can still round to a competitive leaf. Allow one more grain.
            if (bf && !cmpl && !tl1 && prefix >= 0 && !prune && !integ && zl < cut &&
                zl <= (ceil(Lb / gr - 1e-6) + 1) * gr + 1e-6) prefix = sp;
            if (cmpl && dstart && (Ln >= cut || (!prune && integ))) { if (Ln < cut) ldone = fmin(ldone, Ln); pend = HUGE_VAL; }
            if (!prune && integ) {
                if (zl < cut) {
                    for (int n = 0; n < N; n++) bfix[n] = G->fix[n] >= 0 ? G->fix[n] : top[n];
                    cut = zl - RO_BPD;
                    if (bf && !cmpl && !tl1) {   // root dives outside the proof tree must save a full grain
                        double next = (round(zl / gr) - 1) * gr;
                        cut = fmax(next + 1e-6 * gr, nextafter(next, HUGE_VAL));   // retain equality at the next cost
                    }
                    found = 1; limw = lim0; tlast = now;
                }
                // the first leaf, with room for RO_BPT more of its time: the open sides on the stack become open nodes,
                // the stack empty
                if (full && found && !bf && G->dl2 - now >= RO_BPT * (now - G->t0)) {
                    bf = 1; tl1 = now - G->t0;
                    RoBack save = {G, ob, &sp, NULL, &open};
                    red_unwind(&stk, &save, ro_bp_undo, NULL);
                }
                if (bf) limw = now >= G->dl2 ? 0 : INT64_MAX / 4;
                G->bfp = bf;
                prune = 1;
            }
            int sp0 = sp, cf = 0, cdn = !prune && bf;
            // Retry a deep dive once with the columns it generated. Protect the incumbent from the purge.
            if (prune && found && prefix > 0 && prefix < sp && 2 * sp >= N && now < G->dl2) {
                RoBack retry = {G, ob, &sp, .keep = prefix};
                red_unwind(&stk, &retry, ro_bp_undo, &retry.stop);
                prefix = -1; js = G->nc; cf = 1;
            }
            if (cdn) {   // best first: a column dive
                if (dstart) {
                    int k = ro_split(G, NULL, 0, 1, &Q, &byrest);
                    if (k >= 0) {
                        int n = k / Q / Lw, d = a + k / Q % Lw;
                        uint64_t r = G->rest[(long)n * D + d];
                        // Reprice the enlarged pool first. If the unrestricted dives stall
                        // several cost steps from the bound, search complementary domains.
                        if (!tl1 && found && cut - Lb > 2 * gr && now - tlast > (G->dl2 - G->t0) / 4) split = 1;
                        uint64_t mask = byrest && !split ? 0 : ro_bp_mask(S, Q, k % Q);
                        if (mask) G->nrest = 1;   // enforce both shift and rest splits on reopening
                        for (int side = 0; side < 2; side++) {
                            uint64_t child = r & (side ? ~mask : mask);
                            if (!child) continue;
                            RoOpen o = {.z = zl, .lb = Ln};
                            ro_open_basis(G, &o, L);
                            ro_open(G, &open, o, n, d, child);
                        }
                        pend = HUGE_VAL;
                    }
                    dstart = 0; js = G->nc;
                }
                int nc = 0;
                cvs = realloc(cvs, sizeof(*cvs) * G->nc);
                for (int j = 0; j < G->nc; j++) {
                    double u = ro_x(G, L, j);
                    if (u > 1e-6 && G->fix[G->cn[j]] < 0) cvs[nc++] = (MtPick){u, j, j};
                }
                RoDive dive = {G, &stk};
                sp += mt_dive(cvs, nc, 0, NULL, &dive, ro_take);
                cf = dive.nt > 0;
                G->ops += (int64_t)nc * 8;
            }
            // with no nurse fixed, past the share, each free nurse whose largest column is whole fixed to it
            if (!cdn && !fr && !prune && ro_used(G) >= lim0) for (int n = 0; n < N; n++) if (G->fix[n] < 0 && val[n] > 1 - 1e-6) {
                ro_bp_fix(G, &stk, n, top[n]); sp++; cf = 1;
            }
            // the (nurse, day, class) of largest fractional value; with no nurse fixed, when every class is whole, the
            // (nurse, day, code)
            if (!prune && !cdn) {
                int k = ro_split(G, xv, !fr, 0, &Q, &byrest);
                if (k >= 0) { bn = k / (Lw * Q); bi = k % (Lw * Q); }
            }
            if (bn >= 0) {
                ro_bp_push(G, &stk, &chl, bn, a + bi / Q, ro_bp_mask(S, Q, bi % Q), 0); sp++;
                if (full) {
                    RoOpen *o = ob + sp - 1;
                    o->z = zl; o->lb = Ln;
                    ro_open_basis(G, o, L);
                }
            }
            if (bn >= 0 && !fr) sp += ro_bp_close(G, &stk, &chl, bn, bi, Q, xv != NULL);
            // a column for each nurse branched; back to the deepest branching with its other side open while one has none
            for (;;) {
                int changed = chl.items.len > 0;
                cf |= changed;
                while (chl.items.len) {
                    int n = red_pop(&chl);
                    if (!cf) continue;
                    if (ro_path(G, n, pr, col) == HUGE_VAL) cf = 0;
                    else ro_cg_add(G, n, col);
                }
                if (cf || G->stopped) break;
                if (!bf || changed) {
                    RoBack back = {G, ob, &sp, &chl};
                    if (!red_unwind(&stk, &back, ro_bp_undo, &back.stop)) { red_last(stk)[2] = 1; continue; }
                    if (!bf) break;
                }
                if (!mh_ready(&open, cut)) break;
                if (cmpl && found && ceil(mh_bound(&open, fmin(pend, ldone)) / gr - 1e-6) * gr >= cut + RO_BPD - 1e-6) break;
                if ((tl1 > 0 && cpu_now() - tlast > tl1) || ro_used(G) >= limw) break;
                if (jmp) ro_open_free(&jo);
                MtNode node = mh_pop(&open);
                jo = *(RoOpen *)node.state; free(node.state);
                jmp = 1; ldone = fmin(ldone, pend); pend = jo.lb;
                for (int n = 0; n < N; n++)   // a column for each free nurse whose restrictions or fix changed
                    if (jo.fix[n] < 0 && (jo.fix[n] != G->fix[n] || memcmp(jo.rest + (long)n * D, G->rest + (long)n * D, sizeof(uint64_t) * D))) red_push(&chl, n);
                memcpy(G->rest, jo.rest, sizeof(uint64_t) * N * D); memcpy(G->fix, jo.fix, sizeof(int) * N);
                stk.len = 0; sp = 0; cf = 1; dstart = 1;
            }
            free(xv);
            if (G->stopped || !cf || ro_used(G) >= limw) break;
            heavy = !fr && G->ipm && !cdn && sp - sp0 >= RO_IPK * N;   // the next node priced by the interior point, else by the simplex
            if (jmp) { ro_cg_lpb(G, limw - G->ops, &jo.basis); ro_open_free(&jo); jmp = 0; }   // from its parent's basis
            else if (cdn) ro_cg_purge(G, RO_IPP, js, 1, limw - G->ops);   // the dive's closed and costly columns out
            else if (!heavy) ro_cg_lp(G, limw - G->ops);
            continue;
        }
        Choice next = CHOICE_EMPTY;
        for (int n = 0; n < N; n++) {
            if (G->fix[n] >= 0) continue;
            if (val[n] > 1 - 1e-6) { G->fix[n] = top[n]; nfree--; }
            else choice_offer(&next, n, 0, -val[n], NULL);
        }
        int nb = next.value;
        if (nb >= 0) { G->fix[nb] = top[nb]; nfree--; }
        if (ro_used(G) >= limw) for (int n = 0; n < N; n++) if (G->fix[n] < 0) { G->fix[n] = top[n]; nfree--; }   // out of budget: the rest rounded
        if (nfree > 0) ro_cg_lp(G, limw - G->ops);
    }
    if (IP) ip_free(IP);
    if (cmpl && !G->stopped && a == 0 && e == D) {   // the whole horizon's bound from what is left: its open nodes, the cutoff
        double g = mh_bound(&open, fmin(fmin(cut, pend), ldone));
        if (g > S->lb) S->lb = g;
    }
    for (int i = 0; ob && i < sp; i++) ro_open_free(ob + i);
    mh_clear(&open);
    if (jmp) ro_open_free(&jo);
    free(ob); free(cvs);
    if (bp) for (int n = 0; n < N; n++) if (!fr || fr[n]) G->fix[n] = found ? bfix[n] : fr ? n : -1;   // column n: her first
    free(bfix); red_free(&chl); free(stk.a); free(smap);
    G->ops = ro_used(G);
    mt_del(G->T); G->T = NULL; G->bfp = 0;
    return kept && (!G->stopped || found);
}

// the column generation and its dive over windows keeping C days each (C = D or bp: its branch-and-price), within
// `left` of the walk's work (each window an equal share of what is left); the walk's state becomes its roster; 0 when the whole
// horizon's root left no room for its dive (nothing kept); secs > 0: the process CPU second the whole horizon's
// branch-and-price with no leaf at its cap goes on until; secs2 > 0: the one it may go on until after its first leaf;
// bp 2: best first from a dual simplex root or early crossover; bp 3: that tree the rest / work tree, its bound kept
int uhps_ro_cg(void *h, long left, int C, int bp, double secs, double secs2) {
    RO *S = h;
    int N = S->N, D = S->D, Lw = C + RO_CGH < D ? C + RO_CGH : D;
    if (cpu_expired() || cap_open(0) < 2L * N * D) return 1;
    RoCG *G = ro_cg_new(S, Lw);
    ro_restore(S);
    G->ipm = C == D && ro_cg_big(S, left);
    G->dl = C == D ? secs : 0;
    G->dl2 = C == D ? secs2 : 0;
    // A fast crossover need not mean fast simplex dives. Reserve half a share of the double cap.
    G->bfr = bp > 1 && (!G->ipm || !ro_cg_big(S, left + left / 2));
    G->rw = bp > 2;
    G->t0 = cpu_now();
    int *X = malloc(sizeof(int) * (long)N * D), kept = 1;
    memcpy(X, S->x, sizeof(int) * (long)N * D);
    int64_t lim = (int64_t)left * RO_CGOPS;
    for (int a = 0; a < D; a += C) {
        if (cpu_expired()) break;
        int e = a + Lw < D ? a + Lw : D, nw = 1;
        for (int b = a + C; b + Lw - C < D; b += C) nw++;   // windows from this one on
        kept = ro_cg_win(G, X, a, e, NULL, C == D || bp, G->ops + (lim - G->ops) / nw);
        if (cpu_expired() || !kept) break;
        int b = e == D ? D : a + C;
        for (int n = 0; n < N; n++) if (G->fix[n] >= 0) memcpy(X + (long)n * D + a, G->cx + (long)G->fix[n] * D + a, sizeof(int) * (b - a));
        if (b == D) break;
    }
    // A partial rolling horizon may conflict with the first shift of the untouched suffix.
    if (kept && !cpu_expired()) for (int n = 0; n < N; n++) ro_set_row(S, n, X + (long)n * D);
    S->c.work += G->ops / RO_CGOPS;
    ro_keep(S);
    if (!S->c.cycles) S->c.cycles = 1;   // the walk on from the dive's roster at a later cycle's temperature
    if (G->stopped) kept = 1;   // no room for a fallback master
    free(X); ro_cg_del(G);
    return kept;
}

// the walk's state (the master's roster), when it misses no minimum cover, re-solved over the days after each week in
// turn ([7, D), [14, D), ...), each within an equal part of what is left of `left` of the walk's work, and then over
// the days before the last week ([0, D - 7)) in the rest, by the branch-and-price, all nurses free, the other days
// kept and a better roster taken; the walk's state becomes the roster
void uhps_ro_suffix(void *h, long left) {
    RO *S = h;
    int N = S->N, D = S->D;
    if (S->miss || cpu_expired()) return;
    RoCG *G = ro_cg_new(S, D);
    G->ipm = ro_cg_big(S, left);
    int *X = malloc(sizeof(int) * (long)N * D);
    memcpy(X, S->x, sizeof(int) * (long)N * D);
    int64_t lim = (int64_t)left * RO_CGOPS;
    for (int a = 7; a <= D && !cpu_expired(); a += 7) {
        int b = a < D ? a : 0, e = a < D ? D : D - 7;
        if (a == D && G->ops >= lim) break;
        if (!ro_cg_win(G, X, b, e, NULL, 1, a < D ? G->ops + (lim - G->ops) / ((D - 1 - a) / 7 + 1) : lim)
            || cpu_expired()) break;
        for (int n = 0; n < N; n++) {
            if (G->fix[n] >= 0) memcpy(X + (long)n * D + b, G->cx + (long)G->fix[n] * D + b, sizeof(int) * (e - b));
            ro_set_row(S, n, X + (long)n * D);
        }
        ro_keep(S);
    }
    S->c.work += G->ops / RO_CGOPS;
    free(X); ro_cg_del(G);
}

// large neighbourhoods of roster x (the walk's state from it) within `left` of the walk's work: each round frees k
// nurses (one drawn and k - 1 drawn from those sharing a skill with her or, half the time, from all) over RO_LNSW days
// from a drawn day, the others' rows and the days outside fixed, solves that master by branch-and-price within `round`
// of the work (a nurse missing below a minimum at the walk's weight) and keeps a better roster; k starts at all the
// nurses, falls by a quarter after a round cut short and grows by a quarter after one done within half of `round`
void uhps_ro_lns(void *h, const int *x, long left, long round) {
    if (cpu_expired()) return;
    RO *S = h;
    int N = S->N, D = S->D, K = S->K, k = N, Lw = RO_LNSW < D ? RO_LNSW : D;
    if (cap_open(0) < (long)N * D) return;
    RoCG *G = ro_cg_new(S, Lw);
    for (int n = 0; n < N; n++) ro_set_row(S, n, x + (long)n * D);
    ro_keep(S);
    G->wlow = RO_W;
    unsigned char *fr = malloc(N);
    int *ord = malloc(sizeof(int) * N), *old = malloc(sizeof(int) * (long)N * D);
    int64_t lim = (int64_t)left * RO_CGOPS, rd = (int64_t)round * RO_CGOPS;
    while (G->ops < lim && !cpu_expired()) {
        int n0 = rng_below(&S->c.rng, N), any = rng_unit(&S->c.rng) < 0.5, c = 0;
        for (int n = 0; n < N; n++) {
            int sh = any;
            for (int q = 0; q < K && !sh; q++) sh = S->nsk[(long)n * K + q] && S->nsk[(long)n0 * K + q];
            fr[n] = n == n0;
            if (n != n0 && sh) ord[c++] = n;
        }
        for (int i = 0; i < k - 1 && i < c; i++) { int j = i + rng_below(&S->c.rng, c - i), t = ord[i]; ord[i] = ord[j]; ord[j] = t; fr[ord[i]] = 1; }
        int64_t u0 = G->ops;
        int a = rng_below(&S->c.rng, D - Lw + 1);
        if (!ro_cg_win(G, S->x, a, a + Lw, fr, 1, u0 + rd < lim ? u0 + rd : lim) || cpu_expired()) break;
        long e0 = ro_energy(S);
        for (int n = 0; n < N; n++) if (fr[n]) {   // the columns' days of the window
            memcpy(old + (long)n * D, S->x + (long)n * D, sizeof(int) * D);
            memcpy(G->col, S->x + (long)n * D, sizeof(int) * D);
            memcpy(G->col + a, G->cx + (long)G->fix[n] * D + a, sizeof(int) * Lw);
            ro_set_row(S, n, G->col);
        }
        if (ro_energy(S) < e0) ro_keep(S);
        else for (int n = 0; n < N; n++) if (fr[n]) ro_set_row(S, n, old + (long)n * D);
        int64_t used = G->ops - u0;
        if (used >= rd) k = k * 3 / 4 > 2 ? k * 3 / 4 : 2; else if (2 * used < rd) k = k + k / 4 + 1 < N ? k + k / 4 + 1 : N;
    }
    S->c.work += G->ops / RO_CGOPS;
    free(fr); free(ord); free(old); ro_cg_del(G);
}

// Scoring a supplied roster needs the request index and coverage counts, but no walk or calibration.
static RO *ro_data(int N, int D, int Sn, int K, int NR, const int *smin, const int *smax, const unsigned char *forb,
                   const unsigned char *nsk, const int *con, const int *cmin, const int *copt, const int *req,
                   const int *hist, const int *w) {
    RO *S = calloc(1, sizeof(RO));
    S->N = N; S->D = D; S->S = Sn; S->K = K;
    S->smin = smin; S->smax = smax; S->forb = forb; S->nsk = nsk; S->con = con; S->cmin = cmin; S->copt = copt; S->hist = hist; S->w = w;
    S->x = malloc(sizeof(int) * (long)N * D);
    S->cov = calloc((long)D * Sn * K, sizeof(int));
    S->rq_off = calloc(N + 1, sizeof(int)); S->rq = malloc(sizeof(int) * (NR + 1));
    for (int i = 0; i < NR; i++) S->rq_off[req[3 * i] + 1]++;
    for (int n = 0; n < N; n++) S->rq_off[n + 1] += S->rq_off[n];
    int *fill = calloc(N, sizeof(int));
    for (int i = 0; i < NR; i++) { int n = req[3 * i]; S->rq[S->rq_off[n] + fill[n]++] = req[3 * i + 1] * (Sn + 1) + req[3 * i + 2] + 1; }
    free(fill);
    return S;
}

static void ro_free(void *h) {
    RO *S = h;
    free(S->rq_off); free(S->rq); free(S->opts); free(S->nopt); free(S->x); free(S->cov); free(S->rc);
    tc_free(&S->c); free(S);
}

// Prefer nurses below their soft total, then lighter loads, then shuffled order.
typedef struct { RO *S; int day, *cnt, *ord; } RoCover;
static void ro_cover_row(void *ctx, int v, int pass, Choice *c) {
    RoCover *r = ctx;
    for (int i = 0; i < r->S->N; i++) {
        int n = r->ord[i];
        if (c->left[n] && ro_has(r->S, n, v) && ro_ok(r->S, n, r->day, v))
            choice_price(c, n, 0, r->cnt[n] + (long)r->S->hist[6L*n + 4] >= r->S->con[8L*n + 1],
                         r->cnt[n], NULL, 0, NULL);
    }
}

void *uhps_ro_new(int N, int D, int Sn, int K, int NR, const int *smin, const int *smax, const unsigned char *forb,
                 const unsigned char *nsk, const int *con, const int *cmin, const int *copt, const int *req, const int *hist,
                 const int *w, uint64_t seed, double T0, double T1, double TR, double swapshare, long cycle) {
    RO *S = ro_data(N, D, Sn, K, NR, smin, smax, forb, nsk, con, cmin, copt, req, hist, w);
    long ND = (long)N * D;
    tc_init(&S->c, ND, 0, seed, T0, T1, TR, swapshare, cycle);
    S->c.keep = ro_keep; S->c.restore = ro_restore; S->c.cross = ro_cross; S->c.move = ro_change; S->c.move2 = ro_swap;
    S->c.book = ro_book; S->c.release = ro_free;
    // A swap prices two rows. Restoring or crossing a roster can price every row.
    S->c.most_move = 2L * D;
    S->c.most_restore = S->c.most_cross = ND;
    S->opts = malloc(sizeof(int) * (long)N * Sn * K); S->nopt = calloc(N, sizeof(int));
    for (int n = 0; n < N; n++) for (int s = 0; s < Sn; s++) for (int k = 0; k < K; k++) if (nsk[(long)n * K + k]) S->opts[(long)n * Sn * K + S->nopt[n]++] = s * K + k;
    S->c.ps = S->x;
    S->rc = calloc(N, sizeof(long));
    for (long i = 0; i < ND; i++) S->x[i] = -1;
    for (long i = 0; i < (long)D * Sn * K; i++) { S->soft += w[0] * ro_under(copt[i], 0); S->miss += cmin[i]; }
    int *cnt = calloc(N, sizeof(int)), *ord = malloc(sizeof(int) * N), *left = malloc(sizeof(int) * N);
    for (int d = 0; d < D; d++) {
        RoCover row = {S, d, cnt, ord};
        for (int n = 0; n < N; n++) left[n] = 1;
        for (int v = 0; v < Sn * K; v++) {
            for (int i = 0; i < N; i++) ord[i] = i;
            rng_shuffle(&S->c.rng, ord, N);
            for (int need = cmin[(long)d * Sn * K + v]; need > 0; need--) {
                int n = choice_complete(&row, v, 0, 1, ro_cover_row, left).value;
                if (n < 0) break;
                ro_cell(S, n, v, d); cnt[n]++;
            }
        }
    }
    free(cnt); free(ord); free(left);
    long end = cap_open(0);
    S->c.beste = RO_NONE;
    if (!cap_fits(0, ND, end)) {   // only the greedy start, scored by the final checker
        memcpy(S->c.bp, S->x, sizeof(int) * ND);
        return S;
    }
    for (int n = 0; n < N; n++) { S->rc[n] = ro_row(S, n); S->soft += S->rc[n]; }
    ro_keep(S);
    double sum = 0; long m = 0;   // the temperatures' unit: the mean rise of a sample of moves
    S->c.temp = 1e-12;
    for (int i = 0; i < 4000 && S->c.work + D <= end; i++) {
        if (!(i & 127) && cpu_expired()) break;
        long s0 = S->soft;
        int n = rng_below(&S->c.rng, N), d = rng_below(&S->c.rng, D), *x = S->x + (long)n * D, old = x[d];
        int k = rng_below(&S->c.rng, S->nopt[n] + 1), v = k == S->nopt[n] ? -1 : S->opts[(long)n * Sn * K + k];
        if (v == old || !ro_ok(S, n, d, v)) continue;
        ro_cell(S, n, v, d);
        long dl = S->soft - s0 + ro_row(S, n) - S->rc[n];   // the soft part only
        if (dl > 0) { sum += dl; m++; }
        ro_cell(S, n, old, d);
    }
    S->c.scale = m ? sum / m : 1.0;
    cap_close(S->c.work);
    return S;
}

// The walk's API is tc.c's uhps_tc_*() with no rooms: its books' seventh entry the cover missing now, its best the
// roster with no cover missing and its penalty (2^60 when there is none). The whole horizon's bound:
double uhps_ro_bound(void *h) { return ((RO *)h)->lb; }

// The penalty of roster x, or the walk's missing-roster value on a hard violation.
long uhps_ro_check(int N, int D, int Sn, int K, int NR, const int *smin, const int *smax, const unsigned char *forb,
                  const unsigned char *nsk, const int *con, const int *cmin, const int *copt, const int *req, const int *hist,
                  const int *w, const int *x) {
    RO *S = ro_data(N, D, Sn, K, NR, smin, smax, forb, nsk, con, cmin, copt, req, hist, w);
    memcpy(S->x, x, sizeof(int) * (long)N * D);
    long out = 0;
    int valid = 1;
    for (int n = 0; n < N && valid; n++) {
        for (int d = 0; d < D; d++) {
            int v = x[(long)n * D + d];
            if (v < -1 || v >= Sn * K || !ro_has(S, n, v)) { valid = 0; break; }
            if (v >= 0) S->cov[(long)d * Sn * K + v]++;
        }
        for (int d = 0; d < D && valid; d++) valid = ro_ok(S, n, d, x[(long)n * D + d]);
        if (valid) out += ro_row(S, n);
    }
    for (long i = 0; i < (long)D * Sn * K && valid; i++) {
        valid = S->cov[i] >= cmin[i];
        out += w[0] * ro_under(copt[i], S->cov[i]);
    }
    ro_free(S);
    return valid ? out : RO_NONE;
}
