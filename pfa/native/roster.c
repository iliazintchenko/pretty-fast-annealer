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
// roster at the start of a cycle. The first walk, after a short slice, goes on from a column-generation master over
// its best, solved by branch-and-price on the whole horizon or, when the whole does not fit, on a rolling horizon's
// windows (dived when it takes over from a whole horizon's root that left no room) (pfa_ro_cg), the whole horizon's
// roster then re-solved after each week and before the last (pfa_ro_suffix); the run's best at the end, large neighbourhoods of it re-solved by branch-and-price (pfa_ro_lns).
// pfa_ro_*().
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include "timetabling.c"

#define RO_W 100000L   // the weight of a nurse missing below a minimum cover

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
    int *tmp;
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

// The master of the branch-and-price schedulers, dived as the walk's start, on a rolling horizon: each window of days
// [a, e) has an LP with one convexity row per nurse and one row per (day, shift, skill) of the window with positive
// optimum cover, its shortfall taken by two slack columns (down to the minimum at the cover weight, below it at
// RO_CGM times more); columns are one nurse's days of the window at her own soft cost, priced by an exact shortest
// path over them under the master's duals (smoothed toward the best Lagrangian bound's, RO_CGA), started from the
// state the days before a leave her (her runs, assignments and worked weekends) and ended by her walk's best days
// after e (their cost from each run state, her totals counting them). The LP is mipt.c's bounded dual simplex,
// rebuilt each round with the new columns appended and the last basis kept; in the best-first column dives (below) it
// is kept in place instead (ro_cg_sync: the pool's open columns in it, closed ones out, bounds from the fixes and
// restrictions; the primal simplex for the columns a round appends, the dual after bound moves). The whole
// horizon's root, where the dual simplex's is expected not to fit, solves its LP instead by the interior point method
// of ipm.c (the master's ~35 degenerate simplex pivots a column avoided), each round to a relative gap of (z - Lb) / (RO_IPD |z|) at most
// RO_IPE, tightened by RO_IPD when no column prices in; each free nurse priced at both the smoothed and the interior
// duals; at the root's end the gap closed to RO_IPX, a crossover (ip_basis) starts the dual simplex the branching
// goes on with, and the nonbasic columns of reduced cost above RO_IPP leave. Once no column prices in, the dive: the
// nurses whose largest column is whole and, of the rest, the one whose largest is closest to whole are fixed to it,
// the others re-priced for up to RO_CGR rounds, until every nurse is fixed; the window's first C days are kept (all
// of it at the last), the next window starting after them with RO_CGH days more. The kept rows become the walk's
// state. The whole horizon (C = D), a window where asked (bp), and a window holding some nurses fixed (their first
// column at 1, so their cover counts), are solved by branch-and-price instead of the dive, a window's best roster
// then giving its kept days (a window with none keeping the walk's): depth first, branching on the (nurse, day,
// class) of largest fractional value (that class only, then every other), the paths and the columns kept to each
// nurse's allowed codes, a node's pricing up to RO_BPR rounds and the node ended once its Lagrangian bound reaches
// the best less RO_BPD. With no nurse fixed (the whole horizon, a window where asked) a node branches on the (nurse,
// day, code) instead when every class is whole, and fixes in the same node, with no other side, every other
// fractional one of value at least RO_BPB or among the largest 1 / RO_BPF of them, none below RO_BPL; there the
// branch-and-price may take RO_BPX times its share until its first leaf, its nodes past the share also fixing each
// free nurse whose largest column is whole to it (pricing her no more); a whole horizon's root whose measured work
// and the gate's whole expected work (pfa_ro_cgwork, about the dive's on the interior point's root) pass that cap
// keeps nothing. Where the root is the interior point's, a node after a branching of at least RO_IPK restrictions per
// nurse is priced by it too (cold at the node, warm across its rounds, the tolerance as at the root), its values
// closed to RO_IPMIN branched on with no simplex (the closed fixes at RO_BPB only: those values are fractional nearly
// everywhere), its own columns of value at most RO_IPS dropped; the simplex goes on from its last basis at the next
// node, or at once where those values look whole. Given a clock, the whole horizon's root past the cap is kept and its
// branch-and-price with no leaf at the cap goes on, a share's room a node, until the clock's end. Given a second clock
// second, the whole horizon's tree is searched best first with column dives (the branch-and-price schedulers' node order
// and dives) until that second (until its first leaf, the clock's end): from the root when allowed and the dual
// simplex solved it or the crossover finished early, else after its first leaf where it has room for RO_BPT
// more of the time that leaf took, the open sides of the first dive becoming open nodes (restrictions and fixes, the
// parent's LP value, bound and basis), and then only until as much CPU time as that leaf took passes with no better
// one; a dive's end goes to the open node of least LP value below the cutoff (its LP from that basis), which branches its
// (nurse, day) of rest value closest to 0.5 (RO_CDW more on weekends, plus a share RO_CDB of the nurse's LP cost and
// columns) rest / work as two open nodes and dives: each node priced to convergence fixes every free nurse's whole
// column and, of the fractional, the largest first while their (1 - value) sum below 1, each of another nurse and
// sharing no (day, shift) worked with those taken, then drops the columns born in the dive that are nonbasic and closed
// or of reduced cost above RO_IPP. Only where the caller asks (bp 3) and the tree starts best first at its root is that
// branching rest / work, the node's columns held to each side's restriction: its open nodes then cover what is left, and
// their least bound (with the bound of a dive start not yet branched, of such a node ended as a leaf, and the cutoff)
// is the whole horizon's, kept, and ends the tree once it rounds up to the best at the weights' greatest common divisor;
// elsewhere a fractional rest reopens the node for another dive with the enlarged pool. The whole horizon's root
// bound, or that tree's, is kept (pfa_ro_bound).
#define RO_CGM 100
#define RO_CGA 0.8
#define RO_CGR 3
#define RO_CGH 7        // a window's days after the ones it keeps
#define RO_CGEPS 0.01
#define RO_IPE 0.1
#define RO_IPD 10
#define RO_IPMIN 1e-6
#define RO_IPX 1e-8
#define RO_IPW 3        // the interior point's flops in a unit of the LP's counted work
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
#define RO_CGKI 900     // it with the interior point root, the windows' RO_CGKW N times their paths (pfa_ro_cgwork)
#define RO_CGKW 2002
#define RO_CGP 4        // an in-place re-solve's primal simplex: at most this many pivots a row
#define RO_CGO 10       // the in-place LP holds a column at its lower bound while its reduced cost stays below this
#define RO_LNSW 14      // a large neighbourhood's days (pfa_ro_lns)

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
    double wlow;                   // a nurse missing below a minimum cover in the master
    double dl;                     // > 0: the whole horizon's branch-and-price with no leaf ends at this CPU second
    double dl2, t0;                // > 0: after its first leaf, at this CPU second; t0: the CPU second it started
    uint64_t *rest; int nrest;     // per nurse and day the codes her columns may take (bit 0 off, 1 + s * K + k), whether
    double *cv, *fv;               // any is restricted; the LP's value of each (nurse, day, class or code)
    double *pr, *y, *ys, *val; int *col, *top;   // prices, duals, the stability centre; the dive's largest columns
    int bfp;                       // best first on: the LP changed in place
    int bfr;                       // best first from the root allowed (pfa_ro_cg's bp 2)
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

// nurse n's cheapest days of the window with each (day, code) at the price pr[d * S * K + code] (her soft cost plus the
// prices): a shortest path over (run state; assignments; worked weekends), into out; returns its value
static double ro_path(RoCG *G, int n, const double *pr, int *out) {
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
            bp[s + 1] = HUGE_VAL; bc[s + 1] = -1;
            for (int k = 0; k < K; k++) if (S->nsk[(long)n * K + k] && rs0 >> (1 + s * K + k) & 1 && pd[s * K + k] < bp[s + 1]) { bp[s + 1] = pd[s * K + k]; bc[s + 1] = s * K + k; }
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
            const double *src = cur + (long)rs * M1 * W1;
            for (int q = 0; q < P; q++) {
                int t = G->tn[rs * P + q];
                if (t < 0 || bp[q] == HUGE_VAL) continue;
                double add = G->tcst[rs * P + q] + bp[q] + rq[q] + (sun && c[7] && (p > 0) != (q > 0) ? w[5] : 0);
                int dm = q > 0, dk = sun && (p > 0 || q > 0), tag = rs * P + q;
                if (!G->actn[t]) { for (int i = 0; i < MW; i++) nxt[(long)t * MW + i] = HUGE_VAL; G->actn[t] = 1; }
                double *dst = nxt + (long)t * M1 * W1 + dm * W1 + dk;
                int *bt = back + (long)t * M1 * W1 + dm * W1 + dk;
                for (int m = 0; m < nm; m++) for (int k = 0; k < nk; k++) {
                    double v = src[m * W1 + k] + add;
                    if (v < dst[m * W1 + k]) { dst[m * W1 + k] = v; bt[m * W1 + k] = tag; }
                }
                ops += nm * nk;
            }
        }
        ops += G->NS;
        double *tv = cur; cur = nxt; nxt = tv;
        int *ta = G->act; G->act = G->actn; G->actn = ta;
    }
    double best = HUGE_VAL; int brs = -1, bm = 0, bkw = 0;
    for (int rs = 0; rs < RS; rs++) if (G->act[rs]) for (int m = 0; m < M1; m++) for (int k = 0; k < W1; k++) {
        double v = cur[((long)rs * M1 + m) * W1 + k];
        if (v == HUGE_VAL) continue;
        v += ro_end(G, n, G->ct[(long)n * RS + rs], m, k);
        if (v < best) { best = v; brs = rs; bm = m; bkw = k; }
    }
    G->ops += ops + G->NS;
    if (brs < 0) return HUGE_VAL;
    for (int d = e - 1; d >= a; d--) {
        int tag = G->bk[(long)(d - a) * G->NS + ((long)brs * M1 + bm) * W1 + bkw], q = tag % P, rs = tag / P, p = rs / (lm * lm);
        out[d] = q > 0 ? G->bcd[(d - a) * P + q] : -1;
        bm -= q > 0; bkw -= d % 7 == 6 && (p > 0 || q > 0); brs = rs;
    }
    return best;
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

// the master over the columns now: rows rlo <= a x <= rup (CSR), the structurals' costs and bounds (each cover row's
// two slacks, then the columns; a fixed nurse's column at 1, her others at 0)
typedef struct { int n, m, *rb, *rc; double *rv, *rlo, *rup, *cost, *lo, *up; uint8_t *isint; } RoMaster;

// whether column j may be above 0: her fixed column for a fixed nurse, else one within her days' restrictions
static int ro_cg_open(const RoCG *G, int j) {
    int f = G->fix[G->cn[j]], D = G->S->D;
    if (f >= 0) return f == j;
    for (int d = G->a; d < G->e && G->nrest; d++) if (!(G->rest[(long)G->cn[j] * D + d] >> (1 + G->cx[(long)j * D + d]) & 1)) return 0;
    return 1;
}

// the LP built over the whole pool: pool column j its LP column j
static void ro_cg_ident(RoCG *G) { for (int j = 0; j < G->nc; j++) G->lj[j] = G->jl[j] = j; }

// pool column j's value in the LP now (0 when out of it)
static inline double ro_x(const RoCG *G, const Mt *L, int j) { return G->lj[j] >= 0 ? mt_val(L, 2 * G->mc + G->lj[j]) : 0; }

static void ro_cg_master(RoCG *G, RoMaster *A) {
    RO *S = G->S;
    int mc = G->mc, N = S->N, D = S->D, SK = S->S * S->K, n = A->n = 2 * mc + G->nc, m = A->m = mc + N;
    int *rb = A->rb = calloc(m + 2, sizeof(int));
    for (int r = 0; r < mc; r++) rb[r + 1] = 2;
    for (int j = 0; j < G->nc; j++) {
        const int *x = G->cx + (long)j * D;
        for (int d = G->a; d < G->e; d++) if (x[d] >= 0 && G->crow[d * SK + x[d]] >= 0) rb[G->crow[d * SK + x[d]] + 1]++;
        rb[mc + G->cn[j] + 1]++;
    }
    for (int r = 0; r < m; r++) rb[r + 1] += rb[r];
    int nz = rb[m], *rc = A->rc = malloc(sizeof(int) * (nz + 1)), *fill = malloc(sizeof(int) * (m + 1));
    A->rv = malloc(sizeof(double) * (nz + 1));
    memcpy(fill, rb, sizeof(int) * (m + 1));
    for (int q = 0; q < nz; q++) A->rv[q] = 1;
    for (int r = 0; r < mc; r++) { rc[fill[r]++] = 2 * r; rc[fill[r]++] = 2 * r + 1; }
    for (int j = 0; j < G->nc; j++) {
        const int *x = G->cx + (long)j * D;
        for (int d = G->a; d < G->e; d++) if (x[d] >= 0 && G->crow[d * SK + x[d]] >= 0) { int r = G->crow[d * SK + x[d]]; rc[fill[r]++] = 2 * mc + j; }
        rc[fill[mc + G->cn[j]]++] = 2 * mc + j;
    }
    free(fill);
    A->rlo = malloc(sizeof(double) * m); A->rup = malloc(sizeof(double) * m); A->cost = malloc(sizeof(double) * n);
    A->lo = malloc(sizeof(double) * n); A->up = malloc(sizeof(double) * n); A->isint = calloc(n, 1);
    for (int r = 0; r < mc; r++) {
        A->rlo[r] = G->need[r]; A->rup[r] = INFINITY;
        A->cost[2 * r] = S->w[0]; A->lo[2 * r] = 0; A->up[2 * r] = G->need[r] - G->low[r];
        A->cost[2 * r + 1] = G->wlow; A->lo[2 * r + 1] = 0; A->up[2 * r + 1] = G->low[r];
    }
    for (int i = 0; i < N; i++) A->rlo[mc + i] = A->rup[mc + i] = 1;
    for (int j = 0; j < G->nc; j++) {
        int k = 2 * mc + j;
        A->cost[k] = G->cc[j]; A->lo[k] = G->fix[G->cn[j]] == j; A->up[k] = ro_cg_open(G, j); A->isint[k] = 1;
    }
    G->ops += 4 * (int64_t)(nz + n + m);
}

static void ro_cg_free(RoMaster *A) {
    free(A->rb); free(A->rc); free(A->rv); free(A->rlo); free(A->rup); free(A->cost); free(A->lo); free(A->up); free(A->isint);
}

// column j of the master into the interior point's
static void ro_ip_col(RoCG *G, Ip *P, int j) {
    int D = G->S->D, SK = G->S->S * G->S->K, rows[D + 1], k = 0;
    double one[D + 1];
    const int *x = G->cx + (long)j * D;
    for (int d = G->a; d < G->e; d++) if (x[d] >= 0 && G->crow[d * SK + x[d]] >= 0) rows[k++] = G->crow[d * SK + x[d]];
    rows[k++] = G->mc + G->cn[j];
    for (int i = 0; i < k; i++) one[i] = 1;
    ip_col(P, G->cc[j], INFINITY, k, rows, one);
}

// the master for the interior point: each cover row's two slacks and its surplus (smap: each one's structural, -1 - r
// the surplus of row r; their count into ns), then the open columns
static Ip *ro_ip_new(RoCG *G, int *smap, int *ns) {
    int mc = G->mc, m = mc + G->S->N;
    double *b = malloc(sizeof(double) * m), one = 1, neg = -1;
    for (int r = 0; r < mc; r++) b[r] = G->need[r];
    for (int i = mc; i < m; i++) b[i] = 1;
    Ip *P = ip_new(m, b);
    free(b);
    for (int r = 0; r < mc; r++) {
        if (G->need[r] > G->low[r]) { smap[P->n] = 2 * r; ip_col(P, G->S->w[0], G->need[r] - G->low[r], 1, &r, &one); }
        if (G->low[r] > 0) { smap[P->n] = 2 * r + 1; ip_col(P, G->wlow, G->low[r], 1, &r, &one); }
        smap[P->n] = -1 - r; ip_col(P, 0, INFINITY, 1, &r, &neg);
    }
    *ns = P->n;
    for (int j = 0; j < G->nc; j++) if (ro_cg_open(G, j)) ro_ip_col(G, P, j);
    return P;
}

// the master's LP from a crossover of the interior point's solution P: its first ns variables the cover rows' slacks
// (smap: each one's structural, -1 - r the surplus of row r, i.e. its logical), then the columns
static void ro_cg_cross(RoCG *G, Ip *P, int ns, const int *smap, int64_t wlim) {
    RoMaster A;
    ro_cg_master(G, &A);
    int n = A.n, m = A.m, *bs = malloc(sizeof(int) * m), p = 0;
    uint8_t *rows = malloc(m);
    Mtree *T = mt_new(n, m, A.rb, A.rc, A.rv, A.rlo, A.rup, A.cost, A.lo, A.up, A.isint, INFINITY, NULL, 0, wlim > 1 ? wlim : 1, 1);
    Mt *L = T->L;
    int k = ip_basis(P, bs, rows);
    for (int q = 0; q < n + m; q++) L->pos[q] = -1;
    for (; p < k; p++) { int v = bs[p], q = v >= ns ? 2 * G->mc + v - ns : smap[v] >= 0 ? smap[v] : n - 1 - smap[v]; L->head[p] = q; L->pos[q] = p; }
    for (int i = 0; i < m; i++) if (!rows[i]) { L->head[p] = n + i; L->pos[n + i] = p++; }
    for (int i = 0; i < m; i++) L->dse[i] = 1;
    L->work = G->T->L->work; L->piv = G->T->L->piv;
    mt_del(G->T);
    if (!mt_factor(L)) mt_slack(L);
    G->T = T;
    ro_cg_ident(G);
    mt_solve(L, ro_until());
    ro_cg_free(&A); free(bs); free(rows);
}

static int ro_cg_open(const RoCG *G, int j);
static int ro_cg_inc(const RoCG *G) { return G->T && G->bfp; }

// pool column j's reduced cost at the LP's duals (the true cost)
static double ro_cg_dj(const RoCG *G, const Mt *L, int j) {
    int D = G->S->D, SK = G->S->S * G->S->K, r = G->mc + G->cn[j];
    const int *x = G->cx + (long)j * D;
    double d = G->cc[j] - L->y[r] * L->sc[r];
    for (int t = G->a; t < G->e; t++) if (x[t] >= 0 && (r = G->crow[t * SK + x[t]]) >= 0) d -= L->y[r] * L->sc[r];
    G->S->c.work += G->e - G->a;
    return d;
}

// the pool's columns with add[j] appended to the LP (nonbasic at their lower bounds; their bounds from the fixes and
// restrictions)
static void ro_cg_append(RoCG *G, const uint8_t *add, int k) {
    Mt *L = G->T->L;
    int mc = G->mc, D = G->S->D, SK = G->S->S * G->S->K, nl = L->n - 2 * mc;
    int *cb = malloc(sizeof(int) * (k + 1)), *ci = malloc(sizeof(int) * ((long)k * (G->e - G->a + 1) + 1)), q = 0, t = 0;
    double *cv, *cost = malloc(sizeof(double) * k), *lo = malloc(sizeof(double) * k), *up = malloc(sizeof(double) * k);
    for (int j = 0; j < G->nc; j++) {
        if (!add[j]) continue;
        const int *x = G->cx + (long)j * D;
        cb[t] = q;
        for (int d = G->a; d < G->e; d++) if (x[d] >= 0 && G->crow[d * SK + x[d]] >= 0) ci[q++] = G->crow[d * SK + x[d]];
        ci[q++] = mc + G->cn[j];
        cost[t] = G->cc[j]; lo[t] = G->fix[G->cn[j]] == j; up[t] = ro_cg_open(G, j);
        G->lj[j] = nl + t; G->jl[nl + t] = j; t++;
    }
    cb[k] = q;
    cv = malloc(sizeof(double) * (q + 1));
    for (int i = 0; i < q; i++) cv[i] = 1;
    mt_grow(L, k, cb, ci, cv, cost, lo, up);
    G->ops += 2 * (int64_t)q + (int64_t)k * (G->e - G->a);
    free(cb); free(ci); free(cv); free(cost); free(lo); free(up);
}

// the master's LP in place, over the pool's open columns of low reduced cost: its closed nonbasic columns out and its
// open ones at their lower bounds of reduced cost above RO_CGO (they stay in the pool), the pool's open columns not in it
// of reduced cost below RO_CGO / 2 at the last duals appended (nonbasic at their lower bounds; every open one when a
// basis is given, and the columns that basis holds though closed now, basic and out of their bounds), each column's
// bounds set from the fixes and restrictions, from the basis given over the whole pool's indices (n0 structurals: the
// slacks and the pool's first columns; st NULL: the LP's own); where no bound moved and no basis was given, the primal
// simplex for the appended columns (at most RO_CGP pivots a row, then the dual simplex), else the dual simplex from exact
// steepest-edge weights; then, while pool columns out of the LP price in at its duals, they are appended and the LP
// solved again (so it is optimal over the whole pool); the LU by Markowitz; until wlim of its counted work
static void ro_cg_sync(RoCG *G, int64_t wlim, int n0, const uint8_t *st, const int32_t *head, const double *dse) {
    Mt *L = G->T->L;
    L->mk = 1;
    int mc = G->mc, mc2 = 2 * mc, nl = L->n - mc2, k = 0, nd = 0, chg = st != NULL;
    uint8_t *op = malloc(G->nc + 1), *drop = calloc(L->n, 1), *add = calloc(G->nc + 1, 1);
    for (int j = 0; j < G->nc; j++) op[j] = ro_cg_open(G, j);
    if (st) for (int p = 0; p < L->m; p++) if (head[p] >= mc2 && head[p] < n0) op[head[p] - mc2] |= 2;   // held by the basis
    for (int t = 0; t < nl; t++) {
        int q = mc2 + t, j = G->jl[t];
        if (L->pos[q] < 0 && (!op[j] || (!st && !L->st[q] && L->dj[q] > RO_CGO && G->fix[G->cn[j]] != j))) { drop[q] = 1; nd++; }
    }
    if (nd) {
        mt_drop(L, drop);
        int u = 0;
        for (int t = 0; t < nl; t++) {
            int j = G->jl[t];
            if (drop[mc2 + t]) G->lj[j] = -1;
            else { G->jl[u] = j; G->lj[j] = u++; }
        }
        nl = u;
    }
    free(drop);
    for (int j = 0; j < G->nc; j++) {
        if (!op[j] || G->lj[j] >= 0) continue;
        if (!st && G->fix[G->cn[j]] != j && ro_cg_dj(G, L, j) >= RO_CGO / 2) continue;
        add[j] = 1; k++;
    }
    if (k > 0) { ro_cg_append(G, add, k); nl += k; }
    if (st) {   // the pool's indices into the LP's: a basic column out of the pool leaves the logicals' basis
        int n = L->n, m = L->m, bad = 0;
        uint8_t *s2 = calloc(n + m, 1); int32_t *h2 = malloc(sizeof(int32_t) * m);
        memcpy(s2, st, mc2); memcpy(s2 + n, st + n0, m);
        for (int v = mc2; v < n0; v++) if (G->lj[v - mc2] >= 0) s2[mc2 + G->lj[v - mc2]] = st[v];
        for (int p = 0; p < m; p++) {
            int v = head[p];
            h2[p] = v < mc2 ? v : v >= n0 ? n + v - n0 : G->lj[v - mc2] >= 0 ? mc2 + G->lj[v - mc2] : -1;
            bad |= h2[p] < 0;
        }
        if (bad) mt_slack(L); else mt_setbasis(L, n, s2, h2, dse);
        free(s2); free(h2);
    }
    for (int t = 0; t < nl; t++) {   // the bounds the fixes and restrictions give now
        int q = mc2 + t, j = G->jl[t];
        double lo = G->fix[G->cn[j]] == j, up = op[j] & 1;
        if (lo == L->blo[q] && up == L->bup[q]) continue;
        L->blo[q] = L->lb[q] = lo; L->bup[q] = L->ub[q] = up; chg = 1;
    }
    free(op);
    G->ops += (int64_t)G->nc * (G->nrest ? G->e - G->a : 1) + nl;
    L->wlim = wlim > 1 ? wlim : 1;
    if (chg) { if (L->stale || st) mt_dsefresh(L); L->fresh = 0; mt_solve(L, ro_until()); }
    else mt_resolve(L, (int64_t)RO_CGP * L->m, ro_until());
    while (!cpu_expired()) {   // append open columns that price in, then solve again
        k = 0;
        for (int j = 0; j < G->nc; j++) { add[j] = G->lj[j] < 0 && ro_cg_open(G, j) && ro_cg_dj(G, L, j) < -1e-6; k += add[j]; }
        if (!k) break;
        ro_cg_append(G, add, k);
        mt_resolve(L, (int64_t)RO_CGP * L->m, ro_until());
    }
    free(add);
}

// drops the nonbasic columns from js on of reduced cost above th (closed: or closed to the node, a fixed column kept)
// from the pool and the LP, the basis kept and the fixes renumbered
static void ro_cg_purge(RoCG *G, double th, int js, int closed, int64_t wlim) {
    Mt *O = G->T->L;
    int mc = G->mc, D = G->S->D, n0 = O->n, *map = malloc(sizeof(int) * G->nc), k = 0, inc = ro_cg_inc(G);
    uint8_t *drop = inc ? calloc(n0, 1) : NULL;
    for (int j = 0; j < G->nc; j++) {
        int q = 2 * mc + (inc ? G->lj[j] : j), out = q >= 2 * mc ? O->pos[q] < 0 && (O->dj[q] > th || (closed && !ro_cg_open(G, j))) : closed && !ro_cg_open(G, j);
        if (inc && q < 2 * mc && !out && j >= js) out = ro_cg_dj(G, O, j) > th;   // open and out of the LP: its reduced
                                                                                  // cost at the LP's duals
        if (j >= js && out && !(closed && G->fix[G->cn[j]] == j)) {
            map[j] = -1;
            if (inc && q >= 2 * mc) drop[q] = 1;
            continue;
        }
        map[j] = k;
        if (k != j) { G->cn[k] = G->cn[j]; G->cc[k] = G->cc[j]; G->lj[k] = G->lj[j]; memcpy(G->cx + (long)k * D, G->cx + (long)j * D, sizeof(int) * D); }
        k++;
    }
    G->nc = k;
    if (closed) for (int i = 0; i < G->S->N; i++) if (G->fix[i] >= js) G->fix[i] = map[G->fix[i]];
    if (inc) {   // the LP's columns renumbered past the dropped
        int *nt = malloc(sizeof(int) * (n0 + 1)), u = 0;
        for (int q = 2 * mc; q < n0; q++) { nt[q - 2 * mc] = u; u += !drop[q]; }
        mt_drop(O, drop);
        for (int j = 0; j < G->nc; j++) if (G->lj[j] >= 0) { G->lj[j] = nt[G->lj[j]]; G->jl[G->lj[j]] = j; }
        free(drop); free(map); free(nt);
        ro_cg_sync(G, wlim, 0, NULL, NULL, NULL);
        return;
    }
    RoMaster A;
    ro_cg_master(G, &A);
    int n = A.n, m = A.m;
    Mtree *T = mt_new(n, m, A.rb, A.rc, A.rv, A.rlo, A.rup, A.cost, A.lo, A.up, A.isint, INFINITY, NULL, 0, wlim > 1 ? wlim : 1, 1);
    Mt *L = T->L;
    for (int q = 0; q < n + m; q++) L->pos[q] = -1;
    for (int q = 0; q < n0 + m; q++) {
        int t = q < 2 * mc ? q : q >= n0 ? q - n0 + n : map[q - 2 * mc] < 0 ? -1 : 2 * mc + map[q - 2 * mc];
        if (t >= 0) L->st[t] = O->st[q];
    }
    for (int p = 0; p < m; p++) {
        int q = O->head[p], t = q < 2 * mc ? q : q >= n0 ? q - n0 + n : 2 * mc + map[q - 2 * mc];
        L->head[p] = t; L->pos[t] = p; L->dse[p] = O->dse[p];
    }
    L->work = O->work; L->piv = O->piv;
    mt_del(G->T);
    if (!mt_factor(L)) mt_slack(L);
    G->T = T;
    ro_cg_ident(G);
    mt_solve(L, ro_until());
    ro_cg_free(&A); free(map);
}

// the master's LP from a basis over its first n0 structurals (st, head, dse; the columns since appended nonbasic),
// solved until wlim of its counted work
static void ro_cg_lpb(RoCG *G, int64_t wlim, int n0, const uint8_t *st, const int32_t *head, const double *dse) {
    if (ro_cg_inc(G)) { ro_cg_sync(G, wlim, n0, st == G->T->L->st ? NULL : st, head, dse); return; }
    RoMaster A;
    ro_cg_master(G, &A);
    int n = A.n, m = A.m;
    Mtree *T = mt_new(n, m, A.rb, A.rc, A.rv, A.rlo, A.rup, A.cost, A.lo, A.up, A.isint, INFINITY, NULL, 0, wlim > 1 ? wlim : 1, 1);
    Mt *L = T->L;
    if (G->T) {
        Mt *O = G->T->L;
        for (int k = 0; k < n + m; k++) L->pos[k] = -1;
        memcpy(L->st, st, n0);
        memcpy(L->st + n, st + n0, m);
        for (int p = 0; p < m; p++) {
            int k = head[p];
            if (k >= n0) k += n - n0;
            L->head[p] = k; L->pos[k] = p; L->dse[p] = dse[p];
        }
        L->work = O->work; L->piv = O->piv;
        mt_del(G->T);
        if (!mt_factor(L)) mt_slack(L);
    }
    G->T = T;
    ro_cg_ident(G);
    mt_solve(L, ro_until());
    ro_cg_free(&A);
}

// the master's LP from the last LP's basis
static void ro_cg_lp(RoCG *G, int64_t wlim) {
    Mt *O = G->T ? G->T->L : NULL;
    ro_cg_lpb(G, wlim, O ? O->n : 0, O ? O->st : NULL, O ? O->head : NULL, O ? O->dse : NULL);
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
long pfa_ro_cgwork(void *h, int C) {
    RO *S = h;
    double N = S->N, w = C < S->D ? RO_CGKW * N : fmin(RO_CGK * N * N, RO_CGKI * N);
    return (long)(w * ro_cg_path(S, C) / RO_CGOPS);
}

// the master's scratch for windows of at most Lw days
static RoCG *ro_cg_new(RO *S, int Lw) {
    int N = S->N, D = S->D, SK = S->S * S->K, lm = ro_cg_lm(S);
    RoCG *G = calloc(1, sizeof(RoCG));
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
typedef struct { double z, lb; uint64_t *rest; int *fix, n0; uint8_t *st; int32_t *head; double *dse; } RoOpen;

static void ro_open_free(RoOpen *o) {
    free(o->rest); free(o->fix); free(o->st); free(o->head); free(o->dse);
    o->rest = NULL; o->fix = NULL; o->st = NULL; o->head = NULL; o->dse = NULL;
}

// the basis of L into o, over the whole pool's indices (the slacks, the pool's columns, the logicals)
static void ro_open_basis(const RoCG *G, RoOpen *o, const Mt *L) {
    int mc2 = 2 * G->mc, n0 = mc2 + G->nc, n = L->n, m = L->m;
    o->n0 = n0;
    o->st = calloc(n0 + m, 1); o->head = malloc(sizeof(int32_t) * m); o->dse = malloc(sizeof(double) * m);
    memcpy(o->st, L->st, mc2); memcpy(o->st + n0, L->st + n, m);
    for (int t = 0; t < n - mc2; t++) o->st[mc2 + G->jl[t]] = L->st[mc2 + t];
    for (int p = 0; p < m; p++) { int k = L->head[p]; o->head[p] = k < mc2 ? k : k >= n ? n0 + k - n : mc2 + G->jl[k - mc2]; }
    memcpy(o->dse, L->dse, sizeof(double) * m);
}

// a new open node with the restrictions and fixes now, nurse n's day d restricted to mask instead
static RoOpen *ro_open_new(RoCG *G, RoOpen **op, int *nop, int *cop, int n, int d, uint64_t mask) {
    long ND = (long)G->S->N * G->S->D;
    if (*nop == *cop) { *cop = *cop ? 2 * *cop : 64; *op = realloc(*op, sizeof(RoOpen) * *cop); }
    RoOpen *o = *op + (*nop)++;
    memset(o, 0, sizeof(RoOpen));
    o->rest = malloc(sizeof(uint64_t) * ND); o->fix = malloc(sizeof(int) * G->S->N);
    memcpy(o->rest, G->rest, sizeof(uint64_t) * ND); memcpy(o->fix, G->fix, sizeof(int) * G->S->N);
    o->rest[(long)n * G->S->D + d] = mask;
    return o;
}

static int ro_vcmp(const void *p, const void *q) { double a = *(const double *)p, b = *(const double *)q; return (a < b) - (a > b); }
static int ro_dcmp(const void *p, const void *q) { double a = *(const double *)p, b = *(const double *)q; return (a > b) - (a < b); }

// restricts nurse n's day d to the codes in mask, pushed as a branching (closed: no other side); chl lists the nurses
// branched
static int ro_bp_push(RoCG *G, int64_t (*stk)[5], int *sp, int *chl, int nch, int n, int d, uint64_t mask, int closed) {
    uint64_t *r = G->rest + (long)n * G->S->D + d;
    int64_t *t = stk[(*sp)++];
    int k = 0;
    t[0] = n; t[1] = d; t[2] = *r; t[3] = *r & ~mask; t[4] = closed;
    *r &= mask; G->nrest++;
    while (k < nch && chl[k] != n) k++;
    if (k == nch) chl[nch++] = n;
    return nch;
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
    double *pr = G->pr, *y = G->y, *ys = G->ys, *val = G->val;
    G->a = a; G->e = e; G->M1 = e - a + 1; G->W1 = e / 7 - a / 7 + 1; G->NS = G->RS * G->M1 * G->W1;
    G->mc = 0;
    for (long i = 0; i < (long)D * SK; i++) {
        G->crow[i] = -1;
        if (i >= (long)a * SK && i < (long)e * SK && S->copt[i] > 0) {
            G->need[G->mc] = S->copt[i]; G->low[G->mc] = S->cmin[i] < S->copt[i] ? S->cmin[i] : S->copt[i]; G->crow[i] = G->mc++;
        }
    }
    int mc = G->mc, m = mc + N, nfree = 0;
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
    Ip *IP = NULL;   // the whole horizon's root (where G->ipm) and its nodes' pricing rounds by the interior point
    int *smap = bp && !fr ? malloc(sizeof(int) * 3 * mc) : NULL, ns = 0;
    double ieps = RO_IPE;
    if (bp && !fr && G->ipm && !cpu_expired()) IP = ro_ip_new(G, smap, &ns);
    int root = 1, stab = 0, sp = 0, heavy = 0, found = 0, kept = 1, nch = 0, *bfix = bp ? malloc(sizeof(int) * N) : NULL, *chl = bp ? malloc(sizeof(int) * N) : NULL;
    // the branchings: nurse, day, her mask before, the other side's mask, whether that side was taken (day -1: the
    // nurse fixed to a column)
    long nstk = (long)N * (e - a) * (1 + SK) + N + 1;
    int64_t (*stk)[5] = bp ? malloc(sizeof(int64_t[5]) * nstk) : NULL;
    // the whole horizon: each branching's other side (ob, by the stack's rows) keeps its node's values and basis; at the
    // first leaf the open sides become open nodes (op) and the column dives start from them
    int full = bp && !fr && e - a == D && G->dl2 > 0, bf = 0, nop = 0, cop = 0, jmp = 0;
    double tl1 = 0, tlast = 0;   // best first after the first leaf: the CPU seconds that leaf took, the last better leaf's
    RoOpen *ob = full ? calloc(nstk, sizeof(RoOpen)) : NULL, *op = NULL, jo;
    int dstart = 0, js = 0, cvn = 0, cmpl = 0;   // best first: a dive's first node, the pool's size there; the columns by
                                                 // value; the rest / work tree from the root (its open nodes cover the rest)
    // there: the bound of the dive start not yet branched (until its sides are open nodes, or it ends by its bound or as
    // a leaf), and the least bound of such a node ended as a leaf or left unbranched
    double pend = -HUGE_VAL, ldone = HUGE_VAL;
    int prefix = 0;   // column fixes to keep on a retry, -1 after it
    double gr = 0;   // the objective's grain: the weights' greatest common divisor (the slacks' costs are multiples)
    for (int i = 0; i < 8; i++) { long u = S->w[i], v = (long)gr; while (v) { long t = u % v; u = v; v = t; } gr = u; }
    if (gr < 1) gr = 1;
    double *cvs = NULL;
    double Lb = -HUGE_VAL, Ln = -HUGE_VAL, cut = HUGE_VAL;
#define RO_CG_USED (G->ops + (G->T ? G->T->L->work : 0))
    while (nfree > 0 && !cpu_expired()) {
        Ln = -HUGE_VAL;
        int nn0 = G->nc, ip0 = 0;    // the node's first column, its interior point's index
        double *xv = NULL, zi = 0;   // a node priced by the interior point: its columns' values, its objective
        if (heavy) { IP = ro_ip_new(G, smap, &ns); ieps = RO_IPE; ip0 = IP->n; }
        for (int round = 0; RO_CG_USED < limw; round++) {   // pricing rounds
            if (cpu_expired()) goto finish;
            Mt *L = G->T->L;
            double z = 0, *yl = L->y;
            for (int k = 0; k < L->n; k++) z += L->cost[k] * mt_val(L, k);
            int added = 0, nc0 = G->nc;
            if (bp && root && round == 0) cut = z - RO_BPD;
            if (IP) {
                int64_t w0 = IP->work;
                ip_solve(IP, ieps, 300);
                G->ops += (IP->work - w0) / RO_IPW;
                if (cpu_expired()) goto finish;
                z = IP->pobj; yl = IP->y;
            }
            for (double al = root && stab ? RO_CGA : 0;; al = 0) {   // priced at the stability centre's mix with the LP's duals
                double Lag = 0;
                for (int r = 0; r < m; r++) y[r] = al > 0 ? al * ys[r] + (1 - al) * yl[r] : yl[r];   // ys unset before stab
                for (int r = 0; r < mc; r++) {
                    double v = y[r] > 0 ? y[r] : 0;
                    Lag += v * G->need[r] + (G->need[r] - G->low[r]) * fmin(0, S->w[0] - v) + G->low[r] * fmin(0, G->wlow - v);
                }
                for (long i = 0; i < (long)D * SK; i++) pr[i] = G->crow[i] >= 0 ? -fmax(y[G->crow[i]], 0) : 0;
                for (int n = 0; n < N; n++) {
                    if (cpu_expired()) goto finish;   // a partial pricing pass gives no bound
                    if (G->fix[n] >= 0) {   // a fixed nurse's column at the prices
                        const int *x = G->cx + (long)G->fix[n] * D;
                        Lag += G->cc[G->fix[n]];
                        for (int t = a; t < e; t++) if (x[t] >= 0) Lag += pr[t * SK + x[t]];
                        continue;
                    }
                    double v = ro_path(G, n, pr, col), d = -yl[mc + n];   // d: her days' reduced cost at the LP's (interior) duals
                    Lag += v;
                    for (int t = a; t < e; t++) if (col[t] >= 0 && G->crow[t * SK + col[t]] >= 0) d -= yl[G->crow[t * SK + col[t]]];
                    if (v == HUGE_VAL) continue;
                    int dup = 0;   // the same days as her column of this round at the other duals
                    for (int j = nc0; j < G->nc && !dup; j++) dup = G->cn[j] == n && !memcmp(G->cx + (long)j * D + a, col + a, sizeof(int) * (e - a));
                    if (dup) continue;
                    ro_cg_add(G, n, col);
                    if (G->cc[G->nc - 1] + d < -RO_CGEPS) added++; else G->nc--;
                }
                if (root && Lag > Lb) { Lb = Lag; stab = 1; memcpy(ys, y, sizeof(double) * m); }
                if (Lag > Ln) Ln = Lag;
                if ((added && !(IP && root)) || al == 0) break;
            }
            if (IP && !added && ieps > RO_IPMIN && Ln < cut && z - Ln >= 1e-4 * fabs(z)) { ieps = fmax(RO_IPMIN, ieps / RO_IPD); continue; }
            if (!added || (bp && Ln >= cut)) break;
            if (IP) {
                ip_restore(IP);
                for (int j = nc0; j < G->nc; j++) ro_ip_col(G, IP, j);
                ieps = fmin(ieps, fmax(RO_IPMIN, (z - Ln) / (RO_IPD * fabs(z))));
            } else ro_cg_lp(G, limw - G->ops);
            if ((root && z - Lb < 1e-4 * fabs(z)) || (!root && bf && z - Ln < 1e-4 * fabs(z)) || (!root && !bf && round + 1 >= (bp ? RO_BPR : RO_CGR))) break;
        }
        if (cpu_expired()) break;
        if (IP && root) {
            int64_t w0 = IP->work;
            ip_solve(IP, RO_IPX, 100);
            if (!cpu_expired()) ro_cg_cross(G, IP, ns, smap, limw - G->ops);
            G->ops += (IP->work - w0) / RO_IPW;
            ip_free(IP); IP = NULL;
            if (cpu_expired()) break;
            ro_cg_purge(G, RO_IPP, 0, 0, limw - G->ops);
        } else if (IP) {   // the interior point's values closed to RO_IPMIN; the node's columns above RO_IPS kept
            int64_t w0 = IP->work;
            ip_solve(IP, RO_IPMIN, 300);
            G->ops += (IP->work - w0) / RO_IPW;
            if (cpu_expired()) break;
            xv = malloc(sizeof(double) * G->nc);
            for (int j = 0, q = ns; j < nn0; j++) xv[j] = ro_cg_open(G, j) ? IP->x[q++] : 0;
            int k = nn0;
            for (int j = nn0; j < G->nc; j++) {
                int q = ip0 + j - nn0;
                if (q < IP->n && IP->x[q] <= RO_IPS) continue;
                if (k != j) { G->cn[k] = G->cn[j]; G->cc[k] = G->cc[j]; memcpy(G->cx + (long)k * D, G->cx + (long)j * D, sizeof(int) * D); }
                xv[k++] = q < IP->n ? IP->x[q] : 0;
            }
            G->nc = k; zi = IP->pobj;
            ip_free(IP); IP = NULL;
        }
        if (root && bp && !fr && e - a == D && G->dl <= 0 && RO_CG_USED + pfa_ro_cgwork(S, D) * (int64_t)RO_CGOPS > RO_BPX * lim0) { kept = 0; break; }
        if (root && bp && !fr && a == 0 && e == D && Lb > S->lb) S->lb = Lb;
        // After crossover the basis is ready for column dives too. Allow a root's time for each of three dives.
        if (root && full && G->bfr && (!G->ipm || G->dl2 - G->t0 > 4 * (cpu_now() - G->t0))) {
            bf = dstart = G->bfp = 1; cmpl = G->rw;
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
            L = G->T->L;
        }
        if (bp) {   // branch-and-price, depth first: a node whose bound reaches the cutoff or whose LP is whole ends
            int P = G->P, Lw = e - a, integ = 1, bn = -1, bi = -1;
            double zl = xv ? zi : 0, *cv = G->cv;   // a simplex re-solve replaces the interior objective
            if (!xv) for (int k = 0; k < L->n; k++) zl += L->cost[k] * mt_val(L, k);
            for (int n = 0; n < N; n++) if (G->fix[n] < 0 && val[n] <= 1 - 1e-6) integ = 0;
            if (G->dl > 0 && !found) {   // no leaf yet: past the cap, a share's room a node until the clock's end
                int64_t on = RO_CG_USED + lim0;
                limw = (double)clock() / CLOCKS_PER_SEC >= G->dl ? 0 : on > RO_BPX * lim0 ? on : RO_BPX * lim0;
            }
            double now = (double)clock() / CLOCKS_PER_SEC;
            if (bf && found) limw = now >= G->dl2 ? 0 : INT64_MAX / 4;
            int prune = Ln >= cut || RO_CG_USED >= limw;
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
                    for (int p = sp - 1; p >= 0; p--) {
                        int64_t *t = stk[p];
                        if (t[1] >= 0 && !t[4]) {
                            RoOpen *o = ro_open_new(G, &op, &nop, &cop, t[0], t[1], t[3]);
                            o->z = ob[p].z; o->lb = ob[p].lb; o->n0 = ob[p].n0; o->st = ob[p].st; o->head = ob[p].head; o->dse = ob[p].dse;
                            ob[p].st = NULL; ob[p].head = NULL; ob[p].dse = NULL;
                        }
                        ro_open_free(ob + p);
                        if (t[1] < 0) G->fix[t[0]] = -1; else G->rest[(long)t[0] * D + t[1]] = t[2];
                    }
                    sp = 0;
                }
                if (bf) limw = now >= G->dl2 ? 0 : INT64_MAX / 4;
                G->bfp = bf;
                prune = 1;
            }
            int sp0 = sp, cf = 0, cdn = !prune && bf;
            // Retry a deep dive once with the columns it generated. Protect the incumbent from the purge.
            if (prune && found && prefix > 0 && prefix < sp && 2 * sp >= N && now < G->dl2) {
                while (sp > prefix) G->fix[stk[--sp][0]] = -1;
                prefix = -1; js = G->nc; cf = 1;
            }
            if (cdn) {   // best first: a column dive
                if (dstart) {   // its first node: the (nurse, day) of rest value closest to 0.5 (weekends +RO_CDW, the
                                // nurse's base score) branched rest / work, both sides open nodes
                    int rn = -1, rd = -1;
                    double rs = -1, *cost = G->fv, *ncol = G->fv + N, cmax = 0, nmax = 0;
                    memset(cv, 0, sizeof(double) * N * Lw * P);
                    for (int n = 0; n < N; n++) cost[n] = ncol[n] = 0;
                    for (int j = 0; j < G->nc; j++) {
                        double u = ro_x(G, L, j);
                        if (u < 1e-9 || G->fix[G->cn[j]] >= 0) continue;
                        cost[G->cn[j]] += G->cc[j] * u; ncol[G->cn[j]]++;
                        for (int d = a; d < e; d++) { int t = G->cx[(long)j * D + d]; cv[((long)G->cn[j] * Lw + d - a) * P + (t < 0 ? 0 : 1 + t / S->K)] += u; }
                    }
                    for (int n = 0; n < N; n++) { cmax = fmax(cmax, cost[n]); nmax = fmax(nmax, ncol[n]); }
                    for (int n = 0; n < N; n++) if (G->fix[n] < 0) for (int d = a; d < e; d++) {
                        double u = cv[((long)n * Lw + d - a) * P];
                        if (u < 1e-6 || u > 1 - 1e-6) continue;
                        double sc = fmin(u, 1 - u) + RO_CDW * (d % 7 >= 5) + (nmax > 0 ? RO_CDB * ((1 + cost[n]) / (1 + cmax)) * (ncol[n] / nmax) / 2 : 0);
                        if (sc > rs) { rs = sc; rn = n; rd = d; }
                    }
                    // Outside the proof tree a fractional rest reopens just the unrestricted side.
                    uint64_t m1 = rn >= 0 && cmpl, m2 = 0;
                    if (rn < 0) {   // no fractional rest: the (nurse, day, class) of largest fractional value against the others
                        for (int n = 0; n < N; n++) if (G->fix[n] < 0) for (int i = 0; i < Lw * P; i++) {
                            double u = cv[(long)n * Lw * P + i];
                            if (u > 1e-6 && u < 1 - 1e-6 && (rn < 0 || u > rs)) { rs = u; rn = n; rd = a + i / P; m1 = ro_bp_mask(S, P, i % P); }
                        }
                    }
                    if (rn >= 0) {
                        uint64_t r0 = G->rest[(long)rn * D + rd];
                        m2 = r0 & ~m1; m1 &= r0;
                        for (int k = 0; k < 2; k++) {
                            if (!(k ? m2 : m1)) continue;   // no legal code: avoid restoring and pricing an empty node
                            RoOpen *u = ro_open_new(G, &op, &nop, &cop, rn, rd, k ? m2 : m1);
                            u->z = zl; u->lb = Ln; ro_open_basis(G, u, L);
                        }
                        pend = HUGE_VAL;
                    }
                    G->ops += (int64_t)G->nc * Lw;
                    dstart = 0; js = G->nc;
                }
                // every free nurse's whole column fixed, then fractional columns largest first while the sum of (1 -
                // value) stays below 1, each of another nurse and sharing no (day, shift) worked with those taken
                cvn = 0; cvs = realloc(cvs, sizeof(double) * (2 * G->nc + 2));
                for (int j = 0; j < G->nc; j++) {
                    double u = ro_x(G, L, j);
                    if (u > 1e-6 && G->fix[G->cn[j]] < 0) { cvs[2 * cvn] = u; cvs[2 * cvn + 1] = j; cvn++; }
                }
                qsort(cvs, cvn, 2 * sizeof(double), ro_vcmp);
                double room = 1 - 1e-6;
                int nt = 0, *tk = G->top;   // the columns taken (top[] not read again at this node)
                for (int i = 0; i < cvn; i++) {
                    double u = cvs[2 * i];
                    int j = (int)cvs[2 * i + 1], n = G->cn[j], ok = G->fix[n] < 0;
                    if (ok && u < 1 - 1e-6) {
                        ok = 1 - u <= room;
                        for (int k = 0; k < nt && ok; k++) {
                            const int *x1 = G->cx + (long)j * D, *x2 = G->cx + (long)tk[k] * D;
                            for (int d = a; d < e && ok; d++) if (x1[d] >= 0 && x2[d] >= 0 && x1[d] / S->K == x2[d] / S->K) ok = 0;
                        }
                        if (ok) room -= 1 - u;
                    }
                    if (!ok) continue;
                    tk[nt++] = j;
                    int64_t *t = stk[sp++];
                    t[0] = n; t[1] = -1; t[4] = 1;
                    G->fix[n] = j; cf = 1;
                }
                G->ops += (int64_t)cvn * 8;
            }
            // with no nurse fixed, past the share, each free nurse whose largest column is whole fixed to it
            if (!cdn && !fr && !prune && RO_CG_USED >= lim0) for (int n = 0; n < N; n++) if (G->fix[n] < 0 && val[n] > 1 - 1e-6) {
                int64_t *t = stk[sp++];
                t[0] = n; t[1] = -1; t[4] = 1;
                G->fix[n] = top[n]; cf = 1;
            }
            // the (nurse, day, class) of largest fractional value; with no nurse fixed, when every class is whole, the
            // (nurse, day, code)
            int Q = P;
            for (int lv = 0; lv < (fr ? 1 : 2) && !prune && !cdn && bn < 0; lv++) {
                Q = lv ? 1 + SK : P;
                memset(cv, 0, sizeof(double) * N * Lw * Q);
                for (int j = 0; j < G->nc; j++) {
                    double u = xv ? xv[j] : ro_x(G, L, j);
                    if (u < 1e-9 || G->fix[G->cn[j]] >= 0) continue;
                    for (int d = a; d < e; d++) { int t = G->cx[(long)j * D + d]; cv[((long)G->cn[j] * Lw + d - a) * Q + (t < 0 ? 0 : 1 + (lv ? t : t / S->K))] += u; }
                }
                G->ops += (int64_t)G->nc * Lw;
                for (int n = 0; n < N; n++) if (G->fix[n] < 0) for (int i = 0; i < Lw * Q; i++) {
                    double u = cv[(long)n * Lw * Q + i];
                    if (u > 1e-6 && u < 1 - 1e-6 && (bn < 0 || u > cv[(long)bn * Lw * Q + bi])) { bn = n; bi = i; }
                }
            }
            nch = 0;
            if (bn >= 0) {
                nch = ro_bp_push(G, stk, &sp, chl, 0, bn, a + bi / Q, ro_bp_mask(S, Q, bi % Q), 0);
                if (full) {
                    RoOpen *o = ob + sp - 1;
                    o->z = zl; o->lb = Ln;
                    ro_open_basis(G, o, L);
                }
            }
            if (bn >= 0 && !fr) {   // with no nurse fixed, closed: every other fractional one of at least RO_BPB or among
                                    // the largest 1 / RO_BPF of them, none below RO_BPL (on the interior point's values,
                                    // fractional nearly everywhere, RO_BPB only)
                int nf = 0;
                double *fv = G->fv, th = RO_BPB;
                for (int i = 0; i < N * Lw * Q && !xv; i++) if (G->fix[i / (Lw * Q)] < 0 && cv[i] > 1e-6 && cv[i] < 1 - 1e-6) fv[nf++] = -cv[i];
                if (nf / RO_BPF > 0) {
                    qsort(fv, nf, sizeof(double), ro_dcmp);
                    if (-fv[nf / RO_BPF - 1] < th) th = -fv[nf / RO_BPF - 1];
                }
                if (th < RO_BPL) th = RO_BPL;
                for (int n = 0; n < N; n++) if (G->fix[n] < 0) for (int i = 0; i < Lw * Q; i++) {
                    double u = cv[(long)n * Lw * Q + i];
                    if (u >= th && u < 1 - 1e-6 && (n != bn || i != bi)) nch = ro_bp_push(G, stk, &sp, chl, nch, n, a + i / Q, ro_bp_mask(S, Q, i % Q), 1);
                }
            }
            // a column for each nurse branched; back to the deepest branching with its other side open while one has none
            for (;;) {
                int bad = nch == 0 && !cf;
                for (int i = 0; i < nch && !bad; i++) {
                    if (ro_path(G, chl[i], pr, col) == HUGE_VAL) bad = 1;
                    else ro_cg_add(G, chl[i], col);
                }
                if (!bad) break;
                int none = nch > 0;   // a nurse with no row
                nch = 0; cf = 0;
                if (!bf || none) {
                    while (sp > 0) {
                        int64_t *t = stk[sp - 1];
                        if (ob) ro_open_free(ob + sp - 1);
                        if (t[1] < 0) { G->fix[t[0]] = -1; sp--; continue; }
                        uint64_t *r = G->rest + (long)t[0] * D + t[1];
                        if (!t[4]) { t[4] = 1; *r = t[3]; chl[nch++] = t[0]; break; }
                        *r = t[2]; sp--;
                    }
                    if (nch > 0 || !bf) { if (nch == 0) break; continue; }
                }
                int k = 0, bo = -1;   // the open node of least LP value below the cutoff
                double mlb = HUGE_VAL;
                for (int i = 0; i < nop; i++) {
                    if (op[i].lb >= cut) { ro_open_free(op + i); continue; }
                    op[k] = op[i];
                    if (bo < 0 || op[k].z <= op[bo].z) bo = k;
                    if (op[k].lb < mlb) mlb = op[k].lb;
                    k++;
                }
                nop = k;
                // a tree best first from its root covers what is left by its open nodes: the best is optimal once their
                // least bound rounds up to it at the objective's grain
                if (cmpl && found && ceil(fmin(fmin(mlb, pend), ldone) / gr - 1e-6) * gr >= cut + RO_BPD - 1e-6) break;
                if (bo < 0 || (tl1 > 0 && (double)clock() / CLOCKS_PER_SEC - tlast > tl1) || RO_CG_USED >= limw) break;
                if (jmp) ro_open_free(&jo);
                jo = op[bo]; jmp = 1; ldone = fmin(ldone, pend); pend = jo.lb;   // a dive start never branched kept
                op[bo] = op[--nop];
                for (int n = 0; n < N; n++)   // a column for each free nurse whose restrictions or fix changed
                    if (jo.fix[n] < 0 && (jo.fix[n] != G->fix[n] || memcmp(jo.rest + (long)n * D, G->rest + (long)n * D, sizeof(uint64_t) * D))) chl[nch++] = n;
                memcpy(G->rest, jo.rest, sizeof(uint64_t) * N * D); memcpy(G->fix, jo.fix, sizeof(int) * N);
                if (cmpl) G->nrest++;   // the pool's columns kept to the node's restrictions (ro_cg_open)
                sp = 0; cf = 1; dstart = 1;
            }
            free(xv);
            if ((nch == 0 && !cf) || RO_CG_USED >= limw) break;
            heavy = !fr && G->ipm && !cdn && sp - sp0 >= RO_IPK * N;   // the next node priced by the interior point, else by the simplex
            if (jmp) { ro_cg_lpb(G, limw - G->ops, jo.n0, jo.st, jo.head, jo.dse); ro_open_free(&jo); jmp = 0; }   // from its parent's basis
            else if (cdn) ro_cg_purge(G, RO_IPP, js, 1, limw - G->ops);   // the dive's closed and costly columns out
            else if (!heavy) ro_cg_lp(G, limw - G->ops);
            continue;
        }
        int nb = -1;
        for (int n = 0; n < N; n++) {
            if (G->fix[n] >= 0) continue;
            if (val[n] > 1 - 1e-6) { G->fix[n] = top[n]; nfree--; }
            else if (nb < 0 || val[n] > val[nb]) nb = n;
        }
        if (nb >= 0) { G->fix[nb] = top[nb]; nfree--; }
        if (RO_CG_USED >= limw) for (int n = 0; n < N; n++) if (G->fix[n] < 0) { G->fix[n] = top[n]; nfree--; }   // out of budget: the rest rounded
        if (nfree > 0) ro_cg_lp(G, limw - G->ops);
    }
finish:
    if (IP) ip_free(IP);
    if (cmpl && a == 0 && e == D) {   // the whole horizon's bound from what is left: its open nodes, the cutoff
        double g = fmin(fmin(cut, pend), ldone);
        for (int i = 0; i < nop; i++) g = fmin(g, op[i].lb);
        if (g > S->lb) S->lb = g;
    }
    for (int i = 0; i < sp; i++) if (stk[i][1] < 0) G->fix[stk[i][0]] = -1;   // the dive's column fixes undone
    if (bf) for (int n = 0; n < N; n++) G->fix[n] = -1;
    for (int i = 0; ob && i < sp; i++) ro_open_free(ob + i);
    for (int i = 0; i < nop; i++) ro_open_free(op + i);
    if (jmp) ro_open_free(&jo);
    free(ob); free(op); free(cvs);
    if (bp) for (int n = 0; n < N; n++) if (G->fix[n] < 0) G->fix[n] = found ? bfix[n] : fr ? n : -1;   // column n: her first
    free(bfix); free(chl); free(stk); free(smap);
    G->ops = RO_CG_USED;
#undef RO_CG_USED
    mt_del(G->T); G->T = NULL; G->bfp = 0;
    return kept;
}

// the column generation and its dive over windows keeping C days each (C = D or bp: its branch-and-price), within
// `left` of the walk's work (each window an equal share of what is left); the walk's state becomes its roster; 0 when the whole
// horizon's root left no room for its dive (nothing kept); secs > 0: the process CPU second the whole horizon's
// branch-and-price with no leaf at its cap goes on until; secs2 > 0: the one it may go on until after its first leaf;
// bp 2: best first from a dual simplex root or early crossover; bp 3: that tree the rest / work tree, its bound kept
int pfa_ro_cg(void *h, long left, int C, int bp, double secs, double secs2) {
    if (cpu_expired()) return 1;
    RO *S = h;
    int N = S->N, D = S->D, Lw = C + RO_CGH < D ? C + RO_CGH : D;
    ro_restore(S);
    RoCG *G = ro_cg_new(S, Lw);
    G->ipm = C == D && ro_cg_big(S, left);
    G->dl = C == D ? secs : 0;
    G->dl2 = C == D ? secs2 : 0;
    // A fast crossover need not mean fast simplex dives. Reserve half a share of the double cap.
    G->bfr = bp > 1 && (!G->ipm || !ro_cg_big(S, left + left / 2));
    G->rw = bp > 2;
    G->t0 = (double)clock() / CLOCKS_PER_SEC;
    int *X = malloc(sizeof(int) * (long)N * D), kept = 1;
    memcpy(X, S->x, sizeof(int) * (long)N * D);
    int64_t lim = (int64_t)left * RO_CGOPS;
    for (int a = 0; a < D; a += C) {
        if (cpu_expired()) break;
        int e = a + Lw < D ? a + Lw : D, nw = 1;
        for (int b = a + C; b + Lw - C < D; b += C) nw++;   // windows from this one on
        kept = ro_cg_win(G, X, a, e, NULL, C == D || bp, G->ops + (lim - G->ops) / nw);
        if (cpu_expired()) break;
        int b = e == D ? D : a + C;
        for (int n = 0; n < N; n++) if (G->fix[n] >= 0) memcpy(X + (long)n * D + a, G->cx + (long)G->fix[n] * D + a, sizeof(int) * (b - a));
        if (b == D) break;
    }
    // A partial rolling horizon may conflict with the first shift of the untouched suffix.
    if (!cpu_expired()) for (int n = 0; n < N; n++) ro_set_row(S, n, X + (long)n * D);
    S->c.work += G->ops / RO_CGOPS;
    ro_keep(S);
    if (!S->c.cycles) S->c.cycles = 1;   // the walk on from the dive's roster at a later cycle's temperature
    free(X); ro_cg_del(G);
    return kept;
}

// the walk's state (the master's roster), when it misses no minimum cover, re-solved over the days after each week in
// turn ([7, D), [14, D), ...), each within an equal part of what is left of `left` of the walk's work, and then over
// the days before the last week ([0, D - 7)) in the rest, by the branch-and-price, all nurses free, the other days
// kept and a better roster taken; the walk's state becomes the roster
void pfa_ro_suffix(void *h, long left) {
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
        ro_cg_win(G, X, b, e, NULL, 1, a < D ? G->ops + (lim - G->ops) / ((D - 1 - a) / 7 + 1) : lim);
        if (cpu_expired()) break;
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
void pfa_ro_lns(void *h, const int *x, long left, long round) {
    if (cpu_expired()) return;
    RO *S = h;
    int N = S->N, D = S->D, K = S->K, k = N, Lw = RO_LNSW < D ? RO_LNSW : D;
    for (int n = 0; n < N; n++) ro_set_row(S, n, x + (long)n * D);
    ro_keep(S);
    RoCG *G = ro_cg_new(S, Lw);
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
        ro_cg_win(G, S->x, a, a + Lw, fr, 1, u0 + rd < lim ? u0 + rd : lim);
        if (cpu_expired()) break;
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

void *pfa_ro_new(int N, int D, int Sn, int K, int NR, const int *smin, const int *smax, const unsigned char *forb,
                 const unsigned char *nsk, const int *con, const int *cmin, const int *copt, const int *req, const int *hist,
                 const int *w, uint64_t seed, double T0, double T1, double TR, double swapshare, long cycle) {
    RO *S = ro_data(N, D, Sn, K, NR, smin, smax, forb, nsk, con, cmin, copt, req, hist, w);
    long ND = (long)N * D;
    tc_init(&S->c, ND, 0, seed, T0, T1, TR, swapshare, cycle);
    S->c.keep = ro_keep; S->c.restore = ro_restore; S->c.cross = ro_cross; S->c.move = ro_change; S->c.move2 = ro_swap;
    S->c.book = ro_book;
    // A swap prices two rows. Restoring or crossing a roster can price every row.
    S->c.most_move = 2L * D;
    S->c.most_restore = S->c.most_cross = ND;
    S->opts = malloc(sizeof(int) * (long)N * Sn * K); S->nopt = calloc(N, sizeof(int));
    for (int n = 0; n < N; n++) for (int s = 0; s < Sn; s++) for (int k = 0; k < K; k++) if (nsk[(long)n * K + k]) S->opts[(long)n * Sn * K + S->nopt[n]++] = s * K + k;
    S->c.ps = S->x; S->tmp = malloc(sizeof(int) * D);
    S->rc = calloc(N, sizeof(long));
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
        if (!(i & 127) && cpu_expired()) break;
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
double pfa_ro_bound(void *h) { return ((RO *)h)->lb; }
long pfa_ro_slice(void *h, long left) { return tc_slice(h, left); }
int pfa_ro_fold(void *h, const int *x, long left) { return tc_fold(h, x, NULL, left); }

// The penalty of roster x, or the walk's missing-roster value on a hard violation.
long pfa_ro_check(int N, int D, int Sn, int K, int NR, const int *smin, const int *smax, const unsigned char *forb,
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
    pfa_ro_free(S);
    return valid ? out : 1L << 60;
}
