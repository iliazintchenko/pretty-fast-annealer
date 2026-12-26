// 0-1 and integer linear programs: minimise c x over integer x in bounds (0-1 by default) subject to rows a x <= b,
// a x >= b, a x = b. The search, all as one move of the loop:
//   - the model: the rows in the caller's order, every equality split into two rows (the
//     negated copy appended), >= rows negated, the objective as row 0;
//   - the zero start; the objective's bound (row 0) at +inf until the first feasible point, then best - 1e-4;
//   - each step: if no row is violated, a new best when the objective broke through, then the lift move (the best
//     objective gain inside every variable's local feasible domain, ties to the oldest); otherwise the neighbourhoods
//     in order, the first with a positive score taken: tight moves over 10 sampled violated rows (with the
//     breakthrough moves once feasible; 2250 operations sampled), tight moves over 1 sampled satisfied row (80),
//     easy moves on 5 sampled variables, and last, after the weights rise on every violated row (and on row 0 when
//     feasible), tight moves over one random violated row (250);
//   - the score: per row of the variable, +2w for a row it satisfies, -2w for one it breaks, +-w for a violated row's
//     gap, +-2w on the objective once feasible (off assignment structure: +-2w times the cost change in units of the
//     mean |cost|, rounded up; on 0-1 programs off it: each row's term times the violation the move ends, makes or
//     moves, in units of the row's mean |coefficient|, rounded up); ties by a bonus (w where the move beats the best)
//     and then by age;
//   - tabu: a variable moved up may not move down for 4 + rng() % 7 steps, and the reverse;
//   - with par[10] on 0-1 programs: a flip also scored with the literals its new value forces through single rows of both
//     signs (the carry), and on a feasible point where the lifts find nothing the carry lift;
//   - restart from the best (weights back to 1) after 1e6 steps without a new best.
//   For integer variables (bounds lo, up per variable; 0-1 everywhere is the 0-1 program): every move
//   clamped to the variable's bounds; a variable outside 0-1 also takes, in the easy moves, one unit either way and the
//   jump (its value of least violated row weight, mp_jump); the pair
//   lift, the assignment and the packing moves only on 0-1 variables (off unless every variable is 0-1).
//   Continuous variables (cont): their steps exact (a row made tight, a bound, the jump's thresholds), no rounding.
//   Once feasible: the restart from the best after par[6]'s short stall (fitted to the steps the last restart took to its
//   best), the row weights kept, then par[7] ejections (objective variables one unit cheaper).
//   The dependent variables (par[8]): continuous ones in few rows follow every move that touches them to their best response
//   (mp_compound, mp_follow); the breakthrough moves also draw a row reached from the objective through them.
//   A quadratic objective (quad, 0-1 variables): row 0's coefficients are each variable's field, kept as moves apply (mp_field).
//   Where the lift move finds nothing on a feasible point:
//   - the pair lift: under an equality row, one variable at 1 down and one at 0 with the same coefficient up, kept
//     if every other row stays satisfied; the largest objective gain;
//   - on assignment structure only (every variable in one equality row with coefficient and right-hand side 1, its
//     job, and in one other row, a <= row of nonnegative integer weights, its agent; every pair of a job and an agent
//     at most one variable; integer costs), in gap.c with its state (MpGap):
//     - SK, the exchange of two jobs' agents, each job's best partner kept and rescanned only where its rows changed;
//     - KICK: at a descent's end, back to the best and three random exchanges that keep both agents within capacity;
//     - with all pairs present, the pool dives once, at the first descent's end past a tenth of the run: Lagrangian prices on the job rows
//       by subgradient with an exact knapsack per agent (its value is the bound), then a dive that fixes, agent by
//       agent, the packing seen most often in the last 50 iterations, re-pricing the rest after each, the leftover
//       jobs placed and the capacities repaired (a pool of the subgradient's packings for its columns); dives at U_0 (1 + k 2e-4), U_0 the best then, k = 0,
//       1, ..., at most 32, each begun only if it ends, at the last one's count, before half of the run (none past
//       half; a dive's subgradients fitted to the room left to half, its repair stopped there); the best dive's point
//       replaces the state if lower.
//   - the steered penalty (par[0] > 0): a share 1 - par[5] of KICKs replaced by a descent under a penalty on
//     excess load that is adapted towards a target share of feasible ends, from the best, a member of a pool of
//     infeasible results, or their child (mp_penalty_kick); the start the cheapest agents descended under it. On packing
//     structure (every row <=, nonnegative coefficients, costs at most 0) the same over flips and swaps once the lifts
//     find nothing.
//   - the ejection chains (gap.c: uhps_mip01_ec_new, uhps_mip01_ec; ec_*): path relinking with ejection chains, a share
//     of the search's work on the same best, the walk's point and capacities left alone (see the block above ec_pen).
// A quadratic objective of some coupling on packing structure of one row holding every variable: hyperplane
// exploration in place of all of the above (qkp.c, hx_*).
// Arithmetic: activities are double on every platform (exact below 2^53 on integral models).
// Entry points: uhps_mip01_new(), uhps_mip01_deadline(), uhps_mip01_first() (the zero start), uhps_mip01_slice() (steps until the clock reads
// `until`), uhps_mip01_best(), uhps_mip01_info(), uhps_mip01_free(); gap.c's uhps_mip01_bound(). The clock is counted work: row
// and column terms touched, the knapsacks' cells, the dives' own array passes. The generator is the handle's own. The
// run stops when its best reaches `stop_at` (a caller's lower bound, or the bound rounded up on assignment structure).
//
// Random draws: mt19937; mp_below() draws in a range of 2^32 or
// less by rejection over the range's bit width.
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint32_t mt[624]; int i; } MpMT;
static void mp_seed(MpMT *r, uint32_t s) {
    r->mt[0] = s;
    for (int i = 1; i < 624; i++) r->mt[i] = 1812433253u * (r->mt[i - 1] ^ (r->mt[i - 1] >> 30)) + (uint32_t)i;
    r->i = 624;
}
static uint32_t mp_next(MpMT *r) {
    if (r->i >= 624) {
        for (int k = 0; k < 624; k++) {
            uint32_t y = (r->mt[k] & 0x80000000u) | (r->mt[(k + 1) % 624] & 0x7fffffffu);
            r->mt[k] = r->mt[(k + 397) % 624] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
        }
        r->i = 0;
    }
    uint32_t y = r->mt[r->i++];
    y ^= y >> 11; y ^= (y << 7) & 0x9d2c5680u; y ^= (y << 15) & 0xefc60000u; y ^= y >> 18;
    return y;
}
// a uniform draw in 0..hi: w = the bits of hi + 1 (rounded up), each draw the low w bits of one
// engine output, redrawn while >= hi + 1 (every caller's range is under 2^32)
static size_t mp_below(MpMT *r, size_t hi) {
    uint64_t rp = (uint64_t)hi + 1;
    if (rp == 1) return 0;
    int w = 63 - __builtin_clzll(rp);
    if (rp & (UINT64_MAX >> (64 - w))) w++;
    uint32_t mask = w == 32 ? 0xffffffffu : ((1u << w) - 1u);
    uint64_t u;
    do u = mp_next(r) & mask; while (u >= rp);
    return (size_t)u;
}

#define MP_INF 1e20
#define MP_FEAS 1e-6
#define MP_OPT 1e-4
#define MP_ZERO 1e-9
static int mp_zero(double v, double t) { return v == 0.0 || fabs(v) < t; }

typedef struct MpHx MpHx;
typedef struct MpEc MpEc;
typedef struct MpGap MpGap;
typedef struct {
    size_t nv, nc, nobj;
    size_t *cb, *cv, *vpc; double *cc;      // row c's terms: cb[c]..cb[c+1): variable, its position in the variable's list, coefficient
    size_t *vb, *vc;                        // variable v's terms: vb[v]..vb[v+1): row (in the row's order of first term)
    double *cost; size_t *obj_term;         // the objective coefficient; its term in row 0 (SIZE_MAX: none)
    double *x, *bx, *act, *cst; size_t *w;
    size_t *unsat, *upos, nu, *sat, *spos, ns;
    size_t *ainc, *adec, *linc, *ldec;
    uint32_t *stamp, token;
    double *lbd, *ubd, *ld;                 // per objective term: the feasible delta's bounds, the lift delta
    size_t *opv, nop; double *opd;          // the operations of the neighbourhood under way
    size_t *bms, *rmv, *rms, rtok;          // the sample and its remap (by stamp)
    size_t *nf_list, nnf;
    unsigned char *touch; size_t *touched, ntouch;
    MpMT rng; size_t step, last_improve;
    int found, breakthrough, keep_feas, has_obj, done;
    double best_obj, best_lift; long best_score, best_sub; size_t best_age, best_var; double best_delta;
    uint64_t work, end; double stop_at;
    size_t *eqcopy; unsigned char *eqrel; double *rd; unsigned char *rmark; size_t *rlist, nrl;   // the pair lift
    int scope; MpGap *gap;                  // assignment structure: the moves on, their state (gap.c)
    int exact, adirty; unsigned char *dflag; size_t *dlist, nd, hits, period;   // activities: exact doubles, or (a
                                            // non-integral model) the rows touched recomputed every `period` moves
    double par[11]; double omag, *rmag; size_t rs;   // last restart step. omag is the mean |cost|, the objective unit in the score
    double lam, lam0; Population infeasible;   // the steered penalty and its pool of infeasible results (assignment and packing)
    double *lo, *up; unsigned char *cont; int gen; double *jq;   // the variables' bounds; gen: some variable not 0-1 (the general moves on); the jump's scratch
    int pack; unsigned char *gx; double *gact;   // packing state and activities
    size_t ndep, nodep, *odep, norow, *orow, m1, *db, *dv, *cdl, ncl, *cy, ny; unsigned char *dep, *hasdep; double *cdd, *cyd; uint32_t *cdm, *cym, cdtok;   // the dependent variables (par[8])
    int quad; const int *qb, *qc; const double *qv; double *c0, *gg;   // borrowed couplings, linear costs, mp_gkick's field
    double cpu_end, cpu_start, now; unsigned tick; int late;   // process CPU deadline (0: none), start and last sample
    size_t *tb; unsigned char *tbx; uint64_t until;   // pg_tabu: each variable's tabu end, the walk's best; the slice's end
    double *gs, gsv;   // the ratio greedy's point and its cost (uhps_mip01_first), the answer while the walk's best is above it
    size_t *fb, *fl; int best_carry;   // the carry (par[10]): literal 2 v + value's forced literals fl[fb[L]..fb[L+1]); the best move carries them
    int lt, ltall; size_t lp, *lta, *ltl, nlt; uint32_t *ltn; double *lts; unsigned char *ltd;   // the lift's tree (mp_lt_*)
    int bxl; size_t *bxv, nbx, cbx; double *bxo;   // bx held lazily (mp_bx)
    MpHx *hx;   // the hyperplane exploration (hx_*, qkp.c)
    MpEc *ec;   // the ejection chains (ec_*, gap.c)
} MpS;
// assignment structure (gap.c)
static void mp_sk_build(MpS *s);
static void pk_build(MpS *s);
static void sk_touch(MpS *s, size_t c);
static void sk_rescan(MpS *s);
static int mp_swap_lift(MpS *s);
static int mp_kick(MpS *s);
static int mp_dive_turn(MpS *s);
static void mp_pkick(MpS *s, const int *mem, int cross);
static int pk_descend(MpS *s, double lam);
static void pk_offer(MpS *s);
static void pk_place(MpS *s);
static void pk_start(MpS *s);
static int ec_aside(const MpS *s, double *v, double *x);
static void ec_refine(MpEc *e, MpS *s);
static void gap_info(const MpS *s, double *out);
static void gap_free(MpS *s);
static void ec_free(MpS *s);
// the quadratic knapsack (qkp.c)
static void hx_build(MpS *s);
static void hx_start(MpS *s);
static int hx_iterate(MpS *s);
static void hx_free(MpS *s);

// the CPU deadline: read every `every` calls (1: each); once past it the slice and the long moves end
static int mp_late(MpS *s, unsigned every) {
    if (s->cpu_end == 0 || s->late) return s->late;
    if (++s->tick % every) return 0;
    s->now = cpu_now();
    s->late = s->now >= s->cpu_end;
    return s->late;
}
// the deadline read in a long move, mp_late's sampling (tick, now) left as it is: the run before the deadline unchanged
static int mp_past(MpS *s) {
    if (s->cpu_end == 0 || s->late) return s->late;
    return s->late = cpu_now() >= s->cpu_end;
}
// the run's end in counted work: end, or under a CPU deadline, when less, `work` done by CPU time `now` carried on at
// that rate up to the deadline
static uint64_t mp_project(const MpS *s, uint64_t work, double now) {
    if (s->cpu_end == 0 || now <= s->cpu_start) return s->end;
    double e = (double)work * (s->cpu_end - s->cpu_start) / (now - s->cpu_start);
    return e < (double)s->end ? (uint64_t)e : s->end;
}
static uint64_t mp_end(const MpS *s) { return mp_project(s, s->work, s->now); }   // at the last clock sample
static void mp_ins(size_t *list, size_t *pos, size_t *n, size_t c) { pos[c] = *n; list[(*n)++] = c; }
static void mp_del(size_t *list, size_t *pos, size_t *n, size_t c) { size_t p = pos[c], last = list[*n - 1]; list[p] = last; pos[last] = p; (*n)--; pos[c] = SIZE_MAX; }
static int mp_sat(const MpS *s, size_t c, double a) { return a - s->cst[c] <= MP_FEAS; }   // every row is an inequality after the split
static double mp_act(MpS *s, size_t c) {
    s->work += s->cb[c + 1] - s->cb[c];
    double a = 0;
    if (c == 0 && s->quad) {   // the objective c x + x P x / 2 as x (c + field) / 2, row 0's coefficients the field
        for (size_t k = s->cb[0]; k < s->cb[1]; k++) a += (s->c0[s->cv[k]] + s->cc[k]) * s->x[s->cv[k]];
        return a / 2;
    }
    for (size_t k = s->cb[c]; k < s->cb[c + 1]; k++) a += s->cc[k] * s->x[s->cv[k]];
    return a;
}
// A quadratic objective (quad): c x + x P x / 2, P symmetric with a zero diagonal. Row 0's coefficient of v, and cost[v], is
// v's field c_v + (P x)_v, so a flip's change of objective is read as in the linear program; the field is moved along v's
// couplings when v moves (mp_field) and recomputed when x is replaced (mp_refresh).
static void mp_field(MpS *s, size_t v, double d) {
    for (size_t k = s->qb[v]; k < s->qb[v + 1]; k++) {
        size_t u = s->qc[k], t = s->obj_term[u]; double g = s->qv[k] * d;
        s->cost[u] += g; s->cc[t] += g;
        s->ld[t] = s->cost[u] > 0 ? s->lbd[t] : s->ubd[t];   // the lift's choice follows the field; its bounds are the rows'
    }
    s->work += s->qb[v + 1] - s->qb[v];
}
static void mp_field_all(MpS *s) {
    for (size_t v = 0; v < s->nv; v++) s->cost[v] = s->c0[v];
    for (size_t v = 0; v < s->nv; v++) if (s->x[v] != 0) for (size_t k = s->qb[v]; k < s->qb[v + 1]; k++) s->cost[s->qc[k]] += s->qv[k] * s->x[v];
    for (size_t k = s->cb[0]; k < s->cb[1]; k++) s->cc[k] = s->cost[s->cv[k]];
    s->work += s->nv + s->qb[s->nv]; s->keep_feas = 0;
}
static void mp_refresh(MpS *s) {
    if (s->quad) mp_field_all(s);
    s->nu = s->ns = 0;
    for (size_t c = 0; c < s->nc; c++) s->upos[c] = s->spos[c] = SIZE_MAX;
    for (size_t c = 0; c < s->nc; c++) {
        double a = mp_act(s, c);
        s->act[c] = a;
        if (c == 0) { s->breakthrough = a <= s->cst[0]; continue; }
        if (mp_sat(s, c, a)) mp_ins(s->sat, s->spos, &s->ns, c); else mp_ins(s->unsat, s->upos, &s->nu, c);
    }
    memset(s->dflag, 0, s->nc); s->nd = 0; s->hits = 0; s->adirty = 0;
    if (s->scope) sk_rescan(s);
}
static void mp_refresh_dirty(MpS *s) {   // the touched rows' activities, in the order they were first touched
    for (size_t i = 0; i < s->nd; i++) {
        size_t c = s->dlist[i]; double a = mp_act(s, c);
        if (c == 0) { s->breakthrough = a <= s->cst[0]; s->act[0] = a; s->dflag[0] = 0; continue; }
        int was = s->spos[c] != SIZE_MAX, now = mp_sat(s, c, a);
        s->act[c] = a;
        if (was && !now) { mp_del(s->sat, s->spos, &s->ns, c); mp_ins(s->unsat, s->upos, &s->nu, c); }
        else if (!was && now) { mp_del(s->unsat, s->upos, &s->nu, c); mp_ins(s->sat, s->spos, &s->ns, c); }
        s->dflag[c] = 0;
    }
    s->nd = 0; s->hits = 0; s->adirty = 0;
}
// The lift's choice from a tree (lt: no Q, every variable 0-1, every cost an integer, at least MP_LIFT_TREE
// objective terms). Each score -cost * delta is then an integer, so the scan's rule (a score above the
// best by MP_OPT, or at least the best and older) picks the highest score, then the oldest, then the first term, over
// the terms of score at least 0: the tree's root. A leaf is redone when its delta or its variable's age changes.
#define MP_LIFT_TREE 1024
static uint32_t mp_lt_pick(const MpS *s, uint32_t a, uint32_t b) {
    if (a == UINT32_MAX) return b;
    if (b == UINT32_MAX) return a;
    if (s->lts[a] != s->lts[b]) return s->lts[a] > s->lts[b] ? a : b;
    if (s->lta[a] != s->lta[b]) return s->lta[a] < s->lta[b] ? a : b;
    return a < b ? a : b;
}
static size_t mp_age(const MpS *s, size_t v);
static void mp_lt_leaf(MpS *s, size_t t) {
    size_t v = s->cv[s->cb[0] + t]; s->lts[t] = -s->cost[v] * s->ld[t]; s->lta[t] = mp_age(s, v);
    s->ltn[s->lp + t] = s->lts[t] >= 0 ? (uint32_t)t : UINT32_MAX;
}
static void mp_lt_mark(MpS *s, size_t t) {   // a leaf to redo before the next choice; past nobj / 8 of them the tree is rebuilt
    if (!s->lt || s->ltall || s->ltd[t]) return;
    if (s->nlt >= s->nobj / 8 + 16) { s->ltall = 1; return; }
    s->ltd[t] = 1; s->ltl[s->nlt++] = t;
}
static void mp_lt_sync(MpS *s) {
    if (s->ltall) {
        for (size_t t = 0; t < s->nobj; t++) mp_lt_leaf(s, t);
        for (size_t i = s->lp - 1; i >= 1; i--) s->ltn[i] = mp_lt_pick(s, s->ltn[2 * i], s->ltn[2 * i + 1]);
        for (size_t k = 0; k < s->nlt; k++) s->ltd[s->ltl[k]] = 0;
    } else for (size_t k = 0; k < s->nlt; k++) {
        size_t t = s->ltl[k]; s->ltd[t] = 0; mp_lt_leaf(s, t);
        for (size_t i = (s->lp + t) >> 1; i; i >>= 1) s->ltn[i] = mp_lt_pick(s, s->ltn[2 * i], s->ltn[2 * i + 1]);
    }
    s->nlt = 0; s->ltall = 0;
}
// bx held lazily: at a new best (mp_update_best) x as it stands, each change after it logged (variable, value before);
// made whole before it is read or x is replaced, or when the log is full
static void mp_bx(MpS *s) {
    if (!s->bxl) return;
    memcpy(s->bx, s->x, s->nv * sizeof *s->x);
    for (size_t k = s->nbx; k-- > 0;) s->bx[s->bxv[k]] = s->bxo[k];
    s->bxl = 0; s->nbx = 0;
}
static void mp_apply(MpS *s, size_t v, double d) {
    if (v == SIZE_MAX || d == 0) return;
    if (!(s->lo[v] - MP_FEAS <= s->x[v] + d && s->x[v] + d <= s->up[v] + MP_FEAS)) { double lo = s->lo[v] - s->x[v], hi = s->up[v] - s->x[v]; d = d < lo ? lo : d > hi ? hi : d; }
    if (s->bxl) { if (s->nbx == s->cbx) mp_bx(s); else { s->bxv[s->nbx] = v; s->bxo[s->nbx++] = s->x[v]; } }
    s->x[v] += d;
    for (size_t k = s->vb[v]; k < s->vb[v + 1]; k++) {
        size_t c = s->vc[k]; double co = s->cc[s->cb[c] + s->vpc[k]];
        if (s->scope) sk_touch(s, c);
        if (!s->exact && !s->dflag[c]) { s->dflag[c] = 1; s->dlist[s->nd++] = c; s->adirty = 1; }
        double na = s->act[c] + co * d;
        if (c == 0) { s->breakthrough = na <= s->cst[0]; s->act[0] = na; continue; }
        int was = s->spos[c] != SIZE_MAX, now = mp_sat(s, c, na);
        s->act[c] = na;
        if (was && !now) { mp_del(s->sat, s->spos, &s->ns, c); mp_ins(s->unsat, s->upos, &s->nu, c); }
        else if (!was && now) { mp_ins(s->sat, s->spos, &s->ns, c); mp_del(s->unsat, s->upos, &s->nu, c); }
    }
    s->work += s->vb[v + 1] - s->vb[v];
    if (s->quad) mp_field(s, v, d);   // after the rows: row 0 moved by d times the field before the move
    if (!s->exact && ++s->hits >= s->period) mp_refresh_dirty(s);
    size_t off = mp_next(&s->rng) % 7;
    if (d > 0) { s->linc[v] = s->step; s->adec[v] = s->step + 4 + off; }
    else { s->ldec[v] = s->step; s->ainc[v] = s->step + 4 + off; }
    if (s->obj_term[v] != SIZE_MAX) mp_lt_mark(s, s->obj_term[v]);
}
static void mp_reset_op(MpS *s, int positive) {
    if (++s->token == 0) { memset(s->stamp, 0, s->nv * sizeof *s->stamp); s->token = 1; }
    s->best_lift = positive ? 0 : -1.7976931348623157e308;
    s->best_score = positive ? 0 : LONG_MIN; s->best_sub = LONG_MIN;
    s->best_var = SIZE_MAX; s->best_delta = 0; s->best_age = SIZE_MAX; s->best_carry = 0;
}
static void mp_update_best(MpS *s) {
    s->last_improve = s->step; s->bxl = 1; s->nbx = 0;
    s->best_obj = s->act[0]; s->cst[0] = s->best_obj - MP_OPT; s->breakthrough = 0;
}
static size_t mp_age(const MpS *s, size_t v) { return s->ldec[v] > s->linc[v] ? s->ldec[v] : s->linc[v]; }
static int mp_tabu(const MpS *s, size_t v, double d) { return (d < 0 && s->step < s->adec[v]) || (d > 0 && s->step < s->ainc[v]); }
static int mp_tabu_latest(const MpS *s, size_t v, double d) { return (d < 0 && s->step == s->linc[v] + 1) || (d > 0 && s->step == s->ldec[v] + 1); }
static void mp_push(MpS *s, size_t v, double d) { if (mp_zero(d, MP_ZERO) || (s->ndep && s->dep[v])) return; s->opv[s->nop] = v; s->opd[s->nop++] = d; }
#define MP_BIN(s, v) (!(s)->cont[v] && (s)->lo[v] == 0 && (s)->up[v] == 1)
#define MP_FL(s, v, d) ((s)->cont[v] ? (d) : floor(d))   // a step down to the variable's grid (integers) or exact (continuous)
#define MP_CL(s, v, d) ((s)->cont[v] ? (d) : ceil(d))
static double mp_clamp(const MpS *s, size_t v, double t) { return t < s->lo[v] ? s->lo[v] : t > s->up[v] ? s->up[v] : t; }
// The sweep: v's value in its bounds, v at x now, that leaves the least weight of its rows violated, the other variables
// held. Each row of v (not the objective) holds v at or below (coefficient > 0) or at or above (< 0) a threshold; the
// weight violated at t is the weight of the "at or below" rows whose threshold is under t plus that of the "at or above"
// rows whose threshold is over t, a step function whose least value is at a threshold or a bound: those read in one sweep
// over the two lists sorted, O(d log d) for d rows.
//   - jump (mp_jump, the easy moves): each threshold moved MP_FEAS outward and, on an integer variable, rounded inward
//     to the grid; ties to the value nearest x;
//   - else (the dependent variables' best response): the thresholds exact, the activities read with the deltas of the
//     rows marked under cdtok when deltas; ties to the cheaper value, then the nearer.
static double mp_sweep(MpS *s, size_t v, double x, int jump, int deltas) {
    size_t nu = 0, nl = 0, d = s->vb[v + 1] - s->vb[v];
    double *U = s->jq, *L = s->jq + 2 * d + 2, lo = s->lo[v], up = s->up[v], cv = s->cost[v];   // (threshold, weight) pairs
    for (size_t k = s->vb[v]; k < s->vb[v + 1]; k++) {
        size_t c = s->vc[k]; if (c == 0) continue;
        double co = s->cc[s->cb[c] + s->vpc[k]], t;
        if (jump) { double r = (s->cst[c] - s->act[c]) / co; t = co > 0 ? x + MP_FL(s, v, r + MP_FEAS) : x + MP_CL(s, v, r - MP_FEAS); }
        else t = x + (s->cst[c] - (s->act[c] + (deltas && s->cdm[c] == s->cdtok ? s->cdd[c] : 0))) / co;
        if (co > 0) { U[2 * nu] = t; U[2 * nu++ + 1] = (double)s->w[c]; } else { L[2 * nl] = t; L[2 * nl++ + 1] = (double)s->w[c]; }
    }
    s->work += 2 * d;
    qsort(U, nu, 2 * sizeof(double), dbl_asc); qsort(L, nl, 2 * sizeof(double), dbl_asc);
    double wl = 0; for (size_t i = 0; i < nl; i++) wl += L[2 * i + 1];
    double best = x, bw = HUGE_VAL, bc = HUGE_VAL, bdist = HUGE_VAL, wu = 0; size_t iu = 0, il = 0, nc = 0; double *C = s->jq + 4 * d + 4;   // candidates
    if (isfinite(lo)) C[nc++] = lo;
    if (isfinite(up)) C[nc++] = up;
    for (size_t i = 0; i < nu; i++) if (U[2 * i] >= lo && U[2 * i] <= up) C[nc++] = U[2 * i];
    for (size_t i = 0; i < nl; i++) if (L[2 * i] >= lo && L[2 * i] <= up) C[nc++] = L[2 * i];
    if (!nc) return x;
    qsort(C, nc, sizeof(double), dbl_asc);
    for (size_t i = 0; i < nc; i++) {
        double t = C[i];
        while (iu < nu && U[2 * iu] < t) wu += U[2 * iu++ + 1];   // "at or below" rows now violated
        while (il < nl && L[2 * il] <= t) wl -= L[2 * il++ + 1];  // "at or above" rows now satisfied
        double w = wu + wl, cc = jump ? 0 : cv * t, dist = fabs(t - x);
        if (w < bw || (w == bw && (jump ? dist < bdist : cc < bc || (cc == bc && dist < bdist)))) { bw = w; bc = cc; bdist = dist; best = t; }
    }
    return best;
}
static double mp_jump(MpS *s, size_t v) { return mp_sweep(s, v, s->x[v], 1, 0); }
// the tight move on row c's term k (an inequality): the step of its variable that makes the row tight, on the variable's
// grid, else to the bound on the row's side
static double mp_tight(const MpS *s, size_t c, size_t k) {
    size_t v = s->cv[k]; double co = s->cc[k];
    if (mp_zero(co, MP_ZERO)) return 0;
    double gap = s->act[c] - s->cst[c], d = -(gap / co);
    d = co > 0 ? MP_FL(s, v, d) : MP_CL(s, v, d);
    if (!(s->lo[v] - MP_FEAS <= s->x[v] + d && s->x[v] + d <= s->up[v] + MP_FEAS)) {
        if (s->upos[c] != SIZE_MAX) d = co > 0 ? s->lo[v] - s->x[v] : s->up[v] - s->x[v];
        else d = co > 0 ? s->up[v] - s->x[v] : s->lo[v] - s->x[v];
    }
    if (!isfinite(d)) return 0;
    return d;
}
static double mp_breakthrough_op(const MpS *s, size_t k) {   // k: the term in row 0
    size_t v = s->cv[k]; double co = s->cc[k];
    if (mp_zero(co, MP_ZERO)) return 0;
    double gap = s->act[0] - s->cst[0], d = -(gap / co);
    d = co > 0 ? MP_FL(s, v, d) : MP_CL(s, v, d);
    if (!(s->lo[v] - MP_FEAS <= s->x[v] + d && s->x[v] + d <= s->up[v] + MP_FEAS)) d = co > 0 ? s->lo[v] - s->x[v] : s->up[v] - s->x[v];
    return isfinite(d) ? d : 0;
}
// max of the list, without replacement (a remap over the list's tail)
static const size_t *mp_sample(MpS *s, const size_t *src, size_t n, size_t max, size_t *out) {
    *out = n;
    if (n <= max) return src;
    *out = max; s->rtok++;
    size_t avail = n;
    for (size_t i = 0; i < max; i++) {
        size_t r = mp_below(&s->rng, avail - 1), actual = s->rms[r] == s->rtok ? s->rmv[r] : r;
        size_t last = avail - 1, ml = s->rms[last] == s->rtok ? s->rmv[last] : last;
        s->rmv[r] = ml; s->rms[r] = s->rtok;
        s->bms[i] = src[actual]; avail--;
    }
    return s->bms;
}
static size_t mp_sample_op(MpS *s, size_t max) {
    size_t avail = s->nop;
    if (!avail || !max) return 0;
    if (avail <= max) return avail;
    for (size_t b = 0; b < max; b++) {
        size_t r = mp_below(&s->rng, avail - b - 1) + b;
        size_t tv = s->opv[r]; s->opv[r] = s->opv[b]; s->opv[b] = tv;
        double td = s->opd[r]; s->opd[r] = s->opd[b]; s->opd[b] = td;
    }
    return max;
}
// The dependent variables (par[8] > 0): a continuous variable in at most par[8] rows is re-set after every move of a
// variable sharing a row with it, to its best response, the value in its bounds of least violated row weight, ties to the
// cheaper and then the nearer; the move is scored with these responses (a row-wise exact step for the continuous part).
static void mp_cd_add(MpS *s, size_t c, double v) { if (s->cdm[c] != s->cdtok) { s->cdm[c] = s->cdtok; s->cdd[c] = 0; s->cdl[s->ncl++] = c; } s->cdd[c] += v; }
static void mp_cd_new(MpS *s) { if (++s->cdtok == 0) { memset(s->cdm, 0, s->nc * sizeof *s->cdm); memset(s->cym, 0, s->nv * sizeof *s->cym); s->cdtok = 1; } s->ncl = 0; s->ny = 0; }
static double mp_dep_best(MpS *s, size_t y, int deltas, double x) { return mp_sweep(s, y, x, 0, deltas); }   // y at x
// v moved by d with its dependent variables' responses: the rows' deltas (cdl, cdd), the responses (cy, cyd); the objective's change
static double mp_compound(MpS *s, size_t v, double d) {
    mp_cd_new(s);
    double od = s->cost[v] * d;
    for (size_t k = s->vb[v]; k < s->vb[v + 1]; k++) {
        size_t c = s->vc[k]; if (c == 0) continue;
        mp_cd_add(s, c, s->cc[s->cb[c] + s->vpc[k]] * d);
        for (size_t q = s->db[c]; q < s->db[c + 1]; q++) { size_t y = s->dv[q]; if (y != v && s->cym[y] != s->cdtok) { s->cym[y] = s->cdtok; s->cy[s->ny++] = y; } }
        s->work += s->db[c + 1] - s->db[c];
    }
    s->work += s->vb[v + 1] - s->vb[v];
    for (size_t i = 0; i < s->ny; i++) s->cyd[i] = 0;
    for (int pass = 0; pass < 2; pass++) for (size_t i = 0; i < s->ny; i++) {   // twice: a response read before a later one moved its rows
        size_t y = s->cy[i]; double base = s->x[y] + s->cyd[i], dy = mp_dep_best(s, y, 1, base) - base;
        if (dy == 0) continue;
        s->cyd[i] += dy; od += s->cost[y] * dy;
        for (size_t k = s->vb[y]; k < s->vb[y + 1]; k++) { size_t c = s->vc[k]; if (!c) continue; mp_cd_add(s, c, s->cc[s->cb[c] + s->vpc[k]] * dy);
            for (size_t q = s->db[c]; q < s->db[c + 1]; q++) { size_t u = s->dv[q]; if (s->cym[u] != s->cdtok) { s->cym[u] = s->cdtok; s->cyd[s->ny] = 0; s->cy[s->ny++] = u; } } }
        s->work += s->vb[y + 1] - s->vb[y];
    }
    return od;
}
// The score's terms. Row c's, its gap pg before the move and ng after: +2w for a row the move satisfies, -2w for one it
// breaks, +-w for a violated row's gap moved; on 0-1 programs (rmag) each times the violation it ends, makes or moves, in
// units of the row's mean |coefficient|.
static long mp_row_term(const MpS *s, size_t c, double pg, double ng) {
    long w = (long)s->w[c], w2 = 2 * w;
    int ps = pg <= MP_FEAS, ns = ng <= MP_FEAS;
    if (s->rmag) {
        double r = s->rmag[c];
        if (!ps && ns) return w2 * (long)ceil(pg / r - 1e-9);
        if (ps && !ns) return -w2 * (long)ceil(ng / r - 1e-9);
        if (!ps && !ns) return (ng < pg ? w : -w) * (long)ceil(fabs(ng - pg) / r - 1e-9);
        return 0;
    }
    if (!ps && ns) return w2;
    if (ps && !ns) return -w2;
    if (!ps && !ns) return ng < pg ? w : -w;
    return 0;
}
// The objective's, a change od (down: it lowers the objective): +-2w times |od| in units of the mean |cost|, rounded
// up; the bonus w where it beats the best.
static void mp_obj_term(const MpS *s, double od, int down, long *sc, long *bonus) {
    long w2 = 2 * (long)s->w[0], q = s->omag > 0 ? (long)ceil(fabs(od) / s->omag) : 1;
    *sc += down ? w2 * q : -w2 * q;
    if (s->act[0] + od < s->best_obj) *bonus += (long)s->w[0];
}
static void mp_take(MpS *s, size_t v, double d, long sc, long bonus, int carry);
// a move with its responses or its carry: the rows' summed changes (cdl, cdd) and the objective's od
static void mp_score_rows(MpS *s, size_t v, double d, double od, int carry) {
    long sc = 0, bonus = 0;
    for (size_t i = 0; i < s->ncl; i++) { size_t c = s->cdl[i]; double pg = s->act[c] - s->cst[c]; sc += mp_row_term(s, c, pg, pg + s->cdd[c]); }
    s->work += s->ncl;
    if (s->found && fabs(od) > 1e-12) mp_obj_term(s, od, od < 0, &sc, &bonus);
    mp_take(s, v, d, sc, bonus, carry);
}
static void mp_score_compound(MpS *s, size_t v, double d) { mp_score_rows(s, v, d, mp_compound(s, v, d), 0); }
static void mp_apply(MpS *s, size_t v, double d);
static void mp_follow(MpS *s, size_t v) {   // after v's move: its dependent variables to their responses, one after the other
    if (v == SIZE_MAX || !s->ndep || !s->hasdep[v] || s->dep[v]) return;
    mp_cd_new(s);
    for (size_t k = s->vb[v]; k < s->vb[v + 1]; k++) { size_t c = s->vc[k]; if (c == 0) continue;
        for (size_t q = s->db[c]; q < s->db[c + 1]; q++) { size_t y = s->dv[q]; if (y != v && s->cym[y] != s->cdtok) { s->cym[y] = s->cdtok; s->cy[s->ny++] = y; } } }
    for (int pass = 0; pass < 2; pass++) for (size_t i = 0; i < s->ny; i++) {
        size_t y = s->cy[i]; double dy = mp_dep_best(s, y, 0, s->x[y]) - s->x[y];
        if (dy == 0) continue;
        mp_apply(s, y, dy);
        for (size_t k = s->vb[y]; k < s->vb[y + 1]; k++) { size_t c = s->vc[k]; if (!c) continue;
            for (size_t q = s->db[c]; q < s->db[c + 1]; q++) { size_t u = s->dv[q]; if (s->cym[u] != s->cdtok) { s->cym[u] = s->cdtok; s->cy[s->ny++] = u; } } }
    }
}
static void mp_take(MpS *s, size_t v, double d, long sc, long bonus, int carry) {
    size_t age = mp_age(s, v);
    int better = s->best_score < sc;
    if (s->best_score == sc) better = s->best_sub < bonus || (s->best_sub == bonus && age < s->best_age);
    if (!better) return;
    s->best_var = v; s->best_delta = d; s->best_score = sc; s->best_sub = bonus; s->best_age = age; s->best_carry = carry;
}
// The carry (par[10] > 0, 0-1 programs off assignment structure): a flip of v with the literals its new value forces
// (mp_carry_build), each one at the other value moved with it, scored as one move by mp_score's rules over the rows'
// summed changes; it competes with the plain flip
static void mp_carry_rows(MpS *s, size_t v, double d, double *od) {
    *od += s->cost[v] * d;
    for (size_t k = s->vb[v]; k < s->vb[v + 1]; k++) { size_t c = s->vc[k]; if (c) mp_cd_add(s, c, s->cc[s->cb[c] + s->vpc[k]] * d); }
    s->work += s->vb[v + 1] - s->vb[v];
}
static void mp_score_carry(MpS *s, size_t v, double d) {
    size_t L = 2 * v + (s->x[v] + d > 0.5); double od = 0; int any = 0;
    if (s->fb[L] == s->fb[L + 1]) return;
    mp_cd_new(s);
    for (size_t i = s->fb[L]; i < s->fb[L + 1]; i++) { size_t u = s->fl[i] >> 1; double t = (double)(s->fl[i] & 1);
        if (s->x[u] != t) { mp_carry_rows(s, u, t - s->x[u], &od); any = 1; } }
    s->work += s->fb[L + 1] - s->fb[L];
    if (!any) return;
    mp_carry_rows(s, v, d, &od);
    mp_score_rows(s, v, d, od, 1);
}
static void mp_carry_apply(MpS *s, size_t v) {   // after v's flip: its forced literals
    size_t L = 2 * v + (s->x[v] > 0.5);
    for (size_t i = s->fb[L]; i < s->fb[L + 1]; i++) { size_t u = s->fl[i] >> 1; double t = (double)(s->fl[i] & 1); if (s->x[u] != t) mp_apply(s, u, t - s->x[u]); }
}
// the carry lift, where the lift and the pair lift find nothing on a feasible point: an objective variable to its cheaper
// value with the literals it forces, kept if every row stays satisfied; the largest gain above the optimality tolerance,
// ties to the oldest
static int mp_carry_lift(MpS *s) {
    double bg = MP_OPT; size_t bv = SIZE_MAX, bage = SIZE_MAX;
    for (size_t t = 0; t < s->nobj; t++) {
        size_t v = s->cv[s->cb[0] + t]; double d = s->cost[v] > 0 ? -s->x[v] : 1.0 - s->x[v];
        size_t L = 2 * v + (s->x[v] + d > 0.5); double od = 0; int any = 0;
        if (d == 0 || s->fb[L] == s->fb[L + 1]) continue;
        mp_cd_new(s);
        for (size_t i = s->fb[L]; i < s->fb[L + 1]; i++) { size_t u = s->fl[i] >> 1; double tv = (double)(s->fl[i] & 1);
            if (s->x[u] != tv) { mp_carry_rows(s, u, tv - s->x[u], &od); any = 1; } }
        if (!any) continue;
        mp_carry_rows(s, v, d, &od);
        size_t age = mp_age(s, v);
        if (!(-od > bg + 1e-12 || (bv != SIZE_MAX && fabs(-od - bg) <= 1e-12 && age < bage))) continue;
        int ok = 1;
        for (size_t i = 0; i < s->ncl && ok; i++) { size_t c = s->cdl[i]; if (s->act[c] + s->cdd[c] - s->cst[c] > MP_FEAS) ok = 0; }
        s->work += s->ncl;
        if (ok) { bg = -od; bv = v; bage = age; }
    }
    if (bv == SIZE_MAX) return 0;
    mp_apply(s, bv, s->cost[bv] > 0 ? -s->x[bv] : 1.0 - s->x[bv]); mp_carry_apply(s, bv);
    return 1;
}
// Literal 2 v + t (v at t). A row a x <= b of both signs (a variable with its switch; packing rows give none) with v at t
// forces u (to 0 if a_u > 0, to 1 if a_u < 0) when |a_u| exceeds the slack b - (v's term + every other term at its least);
// the forced literals closed under the same rule, breadth first, up to par[10] of them; a literal whose closure holds both
// values of a variable (v's own included) carries nothing.
static void mp_carry_build(MpS *s) {
    size_t nv = s->nv, nl = 2 * nv, cap = (size_t)s->par[10], np = 0, mp = 1024, lmax = 0;
    size_t *pa = malloc(mp * sizeof(size_t)), *pb = malloc(mp * sizeof(size_t));
    for (size_t c = 1; c < s->nc; c++) if (s->cb[c + 1] - s->cb[c] > lmax) lmax = s->cb[c + 1] - s->cb[c];
    double *ord = malloc(2 * (lmax + 1) * sizeof(double));
    for (size_t c = 1; c < s->nc; c++) {
        size_t b = s->cb[c], e = s->cb[c + 1], L = e - b; double mn = 0, amax = 0;
        int pos = 0, neg = 0;
        for (size_t q = b; q < e; q++) { double a = s->cc[q]; if (a < 0) { mn += a; neg = 1; } else pos = 1; if (fabs(a) > amax) amax = fabs(a); }
        double S0 = s->cst[c] - mn;
        s->work += L;
        if (!(pos && neg) || S0 < -MP_FEAS || S0 - amax >= amax - MP_FEAS) continue;   // a row of one sign, always violated, or nothing forced
        for (size_t q = b; q < e; q++) { ord[2 * (q - b)] = fabs(s->cc[q]); ord[2 * (q - b) + 1] = (double)(q - b); }
        qsort(ord, L, 2 * sizeof(double), dbl_desc);
        for (size_t q = b; q < e; q++) for (int t = 0; t < 2; t++) {
            size_t v = s->cv[q]; double a = s->cc[q], sl = (a > 0) == (t == 1) ? S0 - fabs(a) : S0;
            if (sl < -MP_FEAS) continue;
            size_t got = 0;
            for (size_t i = 0; i < L && ord[2 * i] > sl + MP_FEAS && got < cap; i++) {
                size_t r = b + (size_t)ord[2 * i + 1], u = s->cv[r]; if (u == v) continue;
                if (np == mp) { mp *= 2; pa = realloc(pa, mp * sizeof(size_t)); pb = realloc(pb, mp * sizeof(size_t)); }
                pa[np] = 2 * v + (size_t)t; pb[np++] = 2 * u + (s->cc[r] < 0); got++;
            }
            s->work += got + 1;
        }
    }
    free(ord);
    size_t *db = calloc(nl + 1, sizeof(size_t)), *dl = malloc((np + 1) * sizeof(size_t)), *fill = malloc((nl + 1) * sizeof(size_t));
    for (size_t i = 0; i < np; i++) db[pa[i] + 1]++;
    for (size_t l = 0; l < nl; l++) db[l + 1] += db[l];
    for (size_t l = 0; l < nl; l++) fill[l] = db[l];
    for (size_t i = 0; i < np; i++) dl[fill[pa[i]]++] = pb[i];
    free(pa); free(pb); free(fill);
    uint32_t *mk = calloc(nl, sizeof(uint32_t)); size_t *qu = malloc((cap + 1) * sizeof(size_t)), nf = 0, mf = 1024;
    s->fb = malloc((nl + 1) * sizeof(size_t)); s->fl = malloc(mf * sizeof(size_t));
    for (size_t l = 0; l < nl; l++) {
        s->fb[l] = nf;
        if (db[l] == db[l + 1]) continue;
        uint32_t tok = (uint32_t)l + 1; size_t nq = 0, h = 0; int bad = 0;
        mk[l] = tok;
        for (size_t i = db[l]; i < db[l + 1] && !bad && nq < cap; i++) { size_t g = dl[i]; if (mk[g ^ 1] == tok) bad = 1; else if (mk[g] != tok) { mk[g] = tok; qu[nq++] = g; } }
        while (h < nq && !bad && nq < cap) { size_t g0 = qu[h++];
            for (size_t i = db[g0]; i < db[g0 + 1] && !bad && nq < cap; i++) { size_t g = dl[i]; if (mk[g ^ 1] == tok) bad = 1; else if (mk[g] != tok) { mk[g] = tok; qu[nq++] = g; } }
            s->work += db[g0 + 1] - db[g0]; }
        if (bad) continue;
        if (nf + nq > mf) { while (nf + nq > mf) mf *= 2; s->fl = realloc(s->fl, mf * sizeof(size_t)); }
        memcpy(s->fl + nf, qu, nq * sizeof(size_t)); nf += nq;
    }
    s->fb[nl] = nf;
    free(db); free(dl); free(mk); free(qu);
    if (!s->cdd) { s->cdd = calloc(s->nc, sizeof(double)); s->cdm = calloc(s->nc, sizeof(uint32_t)); s->cdl = malloc(s->nc * sizeof(size_t)); }
    if (!s->cym) s->cym = calloc(nv, sizeof(uint32_t));
}
// the score with the progress bonus
static void mp_score(MpS *s, size_t v, double d) {
    if (s->stamp[v] == s->token) return;
    s->stamp[v] = s->token;
    if (s->ndep && s->hasdep[v] && !s->dep[v]) { mp_score_compound(s, v, d); return; }
    long sc = 0, bonus = 0;
    if (s->vb[v + 1] == s->vb[v]) return;
    for (size_t k = s->vb[v]; k < s->vb[v + 1]; k++) {
        size_t c = s->vc[k]; double co = s->cc[s->cb[c] + s->vpc[k]];
        if (c == 0 && s->found) mp_obj_term(s, co * d, s->act[0] + co * d < s->act[0], &sc, &bonus);
        else sc += mp_row_term(s, c, s->act[c] - s->cst[c], s->act[c] + co * d - s->cst[c]);
    }
    s->work += s->vb[v + 1] - s->vb[v];
    mp_take(s, v, d, sc, bonus, 0);
    if (s->fb) mp_score_carry(s, v, d);
}
static void mp_ops_row(MpS *s, size_t c, int latest) {
    for (size_t k = s->cb[c]; k < s->cb[c + 1]; k++) {
        size_t v = s->cv[k]; double d = mp_tight(s, c, k);
        if (!(latest ? mp_tabu_latest(s, v, d) : mp_tabu(s, v, d))) mp_push(s, v, d);
    }
    s->work += s->cb[c + 1] - s->cb[c];
}
static void mp_ops_breakthrough(MpS *s, int latest) {
    if (!(s->found && !s->breakthrough)) return;
    if (s->norow) {   // a row reached from a dependent variable of the objective through dependent variables, drawn: its variables move the objective
        size_t c = s->orow[mp_below(&s->rng, s->norow - 1)];
        {
            for (size_t r = s->cb[c]; r < s->cb[c + 1]; r++) { size_t u = s->cv[r]; if (s->cont[u]) continue;
                double ds[2] = {MP_BIN(s, u) ? (s->x[u] > 0.5 ? -1.0 : 1.0) : 1.0, MP_BIN(s, u) ? 0 : -1.0};
                for (int z = 0; z < 2; z++) { double dd = ds[z]; if (dd == 0 || s->x[u] + dd > s->up[u] || s->x[u] + dd < s->lo[u]) continue;
                    if (!(latest ? mp_tabu_latest(s, u, dd) : mp_tabu(s, u, dd))) mp_push(s, u, dd); } }
            s->work += s->cb[c + 1] - s->cb[c];
        }
    }
    for (size_t k = s->cb[0]; k < s->cb[1]; k++) {
        size_t v = s->cv[k]; double d = mp_breakthrough_op(s, k);
        if (latest ? mp_tabu_latest(s, v, d) : mp_tabu(s, v, d)) continue;
        mp_push(s, v, d);
    }
    s->work += s->cb[1] - s->cb[0];
}
static void mp_explore(MpS *s) {
    size_t n;
    mp_reset_op(s, 1);
    for (int nb = 0; nb < 4; nb++) {
        s->nop = 0;
        if (nb == 3) { mp_reset_op(s, 0); for (size_t i = 0; i < s->nu; i++) s->w[s->unsat[i]]++; if (s->found && !s->nu) s->w[0]++; }
        size_t m = 0;
        if (nb == 0) {   // tight moves over 10 violated rows and the breakthrough moves, 2250 of them sampled
            if (s->nu) { const size_t *cs = mp_sample(s, s->unsat, s->nu, 10, &n); for (size_t i = 0; i < n; i++) mp_ops_row(s, cs[i], 0); }
            mp_ops_breakthrough(s, 0); m = mp_sample_op(s, 2250);
        } else if (nb == 1) {   // tight moves over 1 satisfied row, 80 sampled
            if (s->nc <= 1 || !s->found) continue;
            if (s->ns) { const size_t *cs = mp_sample(s, s->sat, s->ns, 1, &n); for (size_t i = 0; i < n; i++) mp_ops_row(s, cs[i], 0); }
            m = mp_sample_op(s, 80);
        } else if (nb == 2) {   // easy (5)
            const size_t *vs = mp_sample(s, s->nf_list, s->nnf, 5, &n);
            for (size_t i = 0; i < n; i++) {
                size_t v = vs[i]; double d = s->lo[v] - s->x[v];
                if (s->ndep && s->dep[v]) continue;
                if (isfinite(d) && fabs(d) > MP_FEAS && !mp_tabu(s, v, d)) { s->opv[s->nop] = v; s->opd[s->nop++] = d; }
                d = s->up[v] - s->x[v]; if (isfinite(d) && fabs(d) > MP_FEAS && !mp_tabu(s, v, d)) { s->opv[s->nop] = v; s->opd[s->nop++] = d; }
                if (s->gen && !MP_BIN(s, v)) {   // a general variable: one unit either way (integers), and the jump
                    double e[3] = {s->cont[v] ? 0 : -1, s->cont[v] ? 0 : 1, mp_jump(s, v) - s->x[v]};
                    for (int q = 0; q < 3; q++) { d = e[q]; if (fabs(d) > MP_FEAS && s->x[v] + d >= s->lo[v] && s->x[v] + d <= s->up[v] && !mp_tabu(s, v, d)) { s->opv[s->nop] = v; s->opd[s->nop++] = d; } }
                }
            }
            m = s->nop;
        } else {   // the weights raised: tight moves over 1 random violated row and the breakthrough moves, 250 sampled
            if (s->nu) { size_t c = s->unsat[mp_below(&s->rng, s->nu - 1)]; mp_ops_row(s, c, 1); }
            mp_ops_breakthrough(s, 1); m = mp_sample_op(s, 250);
        }
        for (size_t i = 0; i < m; i++) mp_score(s, s->opv[i], s->opd[i]);
        if (s->best_score > 0) break;
    }
}
// the lift move (ties to the oldest, strict feasibility)
static double mp_lift_op(MpS *s, size_t t, size_t v) {
    s->lbd[t] = s->lo[v] - s->x[v]; s->ubd[t] = s->up[v] - s->x[v];
    for (size_t k = s->vb[v]; k < s->vb[v + 1]; k++) {
        size_t c = s->vc[k]; double co = s->cc[s->cb[c] + s->vpc[k]];
        if (mp_zero(co, MP_ZERO) || c == 0) continue;
        double gap = s->act[c] - s->cst[c], d = -(gap / co);
        if (gap >= 0) { if (co > 0) s->ubd[t] = 0; else s->lbd[t] = 0; }
        else if (co > 0) { d = MP_FL(s, v, d); if (d < s->ubd[t]) s->ubd[t] = d; }
        else if (co < 0) { d = MP_CL(s, v, d); if (d > s->lbd[t]) s->lbd[t] = d; }
        if (s->lbd[t] >= s->ubd[t]) break;
    }
    s->work += s->vb[v + 1] - s->vb[v];
    double d = s->cost[v] > 0 ? s->lbd[t] : s->ubd[t];
    return isfinite(d) ? d : 0;   // an unbounded lift is not taken
}
static int mp_lift(MpS *s) {
    mp_reset_op(s, 1);
    size_t t0 = s->cb[0];
    if (!s->keep_feas) { for (size_t t = 0; t < s->nobj; t++) s->ld[t] = mp_lift_op(s, t, s->cv[t0 + t]); s->ltall = 1; }
    if (s->lt) {
        mp_lt_sync(s);
        uint32_t t = s->ltn[1];
        if (t != UINT32_MAX) { s->best_var = s->cv[t0 + t]; s->best_delta = s->ld[t]; s->best_lift = s->lts[t]; s->best_age = s->lta[t]; }
    } else for (size_t t = 0; t < s->nobj; t++) {
        size_t v = s->cv[t0 + t]; double d = s->ld[t];
        double sc = -s->cost[v] * d; size_t age = mp_age(s, v);
        if (s->best_lift + MP_OPT < sc || (s->best_lift <= sc && age < s->best_age)) { s->best_var = v; s->best_delta = d; s->best_lift = sc; s->best_age = age; }
    }
    if (s->best_var == SIZE_MAX || s->best_delta == 0.0) { s->keep_feas = 0; return 0; }
    size_t bv = s->best_var;
    mp_apply(s, bv, s->best_delta);
    if (s->obj_term[bv] != SIZE_MAX) { s->ld[s->obj_term[bv]] = mp_lift_op(s, s->obj_term[bv], bv); mp_lt_mark(s, s->obj_term[bv]); }
    s->keep_feas = 1;
    s->ntouch = 0;
    for (size_t k = s->vb[bv]; k < s->vb[bv + 1]; k++) {
        size_t c = s->vc[k]; if (c == 0) continue;
        for (size_t q = s->cb[c]; q < s->cb[c + 1]; q++) { size_t u = s->cv[q]; if (!s->touch[u]) { s->touch[u] = 1; s->touched[s->ntouch++] = u; } }
        s->work += s->cb[c + 1] - s->cb[c];
    }
    for (size_t i = 0; i < s->ntouch; i++) {
        size_t u = s->touched[i]; s->touch[u] = 0;
        if (s->obj_term[u] != SIZE_MAX) { s->ld[s->obj_term[u]] = mp_lift_op(s, s->obj_term[u], u); mp_lt_mark(s, s->obj_term[u]); }
    }
    return 1;
}
// the pair lift: for every equality row e, u in e at 1 and v in e at 0 with the same coefficient; kept if every other
// row of u and v stays satisfied; the largest objective gain cost_u - cost_v + P_uv above the optimality tolerance, ties to
// the older pair; applied as two moves
static void mp_rd_add(MpS *s, size_t v, double sign) {
    for (size_t k = s->vb[v]; k < s->vb[v + 1]; k++) {
        size_t c = s->vc[k]; if (c == 0) continue;
        if (!s->rmark[c]) { s->rmark[c] = 1; s->rd[c] = 0; s->rlist[s->nrl++] = c; }
        s->rd[c] += sign * s->cc[s->cb[c] + s->vpc[k]];
    }
    s->work += s->vb[v + 1] - s->vb[v];
}
static int mp_pair_lift(MpS *s) {
    double bg = MP_OPT; size_t bu = SIZE_MAX, bv = SIZE_MAX, bage = SIZE_MAX;
    for (size_t e = 1; e < s->nc; e++) {
        if (!s->eqcopy[e]) continue;
        s->work += s->cb[e + 1] - s->cb[e];
        for (size_t k = s->cb[e]; k < s->cb[e + 1]; k++) {
            size_t u = s->cv[k]; if (s->x[u] < 0.5 || (s->gen && !MP_BIN(s, u))) continue;
            int p = s->quad ? s->qb[u] : 0, end = s->quad ? s->qb[u + 1] : 0;
            for (size_t q = s->cb[e]; q < s->cb[e + 1]; q++) {
                size_t v = s->cv[q]; if (s->x[v] > 0.5 || s->cc[q] != s->cc[k] || (s->gen && !MP_BIN(s, v))) continue;
                double gain = s->cost[u] - s->cost[v];
                // Both rows are sorted. Remove u's contribution to the entering field.
                while (p < end && (size_t)s->qc[p] <= v) {
                    if ((size_t)s->qc[p] == v) gain += s->qv[p];
                    p++; s->work++;
                }
                size_t au = mp_age(s, u), av = mp_age(s, v), age = au > av ? au : av;
                if (!(gain > bg + 1e-12 || (bu != SIZE_MAX && fabs(gain - bg) <= 1e-12 && age < bage))) continue;
                s->nrl = 0; mp_rd_add(s, u, -1.0); mp_rd_add(s, v, +1.0);
                int ok = 1;
                for (size_t i = 0; i < s->nrl; i++) { size_t c = s->rlist[i]; if (ok && s->act[c] + s->rd[c] - s->cst[c] > MP_FEAS) ok = 0; s->rmark[c] = 0; }
                if (ok) { bg = gain; bu = u; bv = v; bage = age; }
            }
        }
        s->work += s->cb[e + 1] - s->cb[e];
    }
    if (bu == SIZE_MAX) return 0;
    mp_apply(s, bu, -1.0); mp_apply(s, bv, +1.0);
    return 1;
}
// the exchange lift (0-1 programs off assignment structure), where the other lifts find nothing on a feasible
// point: a variable u of the objective to its cheaper value where that breaks exactly one row c, and a variable v of c
// to the value that lowers c's activity, kept if every row of u and v holds after both; the largest gain above the
// optimality tolerance, ties to the older pair
static int mp_exchange_lift(MpS *s) {
    double bg = MP_OPT, bdu = 0, bdv = 0; size_t bu = SIZE_MAX, bv = SIZE_MAX, bage = SIZE_MAX;
    for (size_t t = 0; t < s->nobj; t++) {
        size_t u = s->cv[s->cb[0] + t], br = SIZE_MAX; int nb = 0;
        double du = s->cost[u] > 0 ? -s->x[u] : 1.0 - s->x[u];
        if (du == 0) continue;
        for (size_t k = s->vb[u]; k < s->vb[u + 1] && nb < 2; k++) { size_t c = s->vc[k];
            if (c && s->act[c] + s->cc[s->cb[c] + s->vpc[k]] * du - s->cst[c] > MP_FEAS) { nb++; br = c; } }
        s->work += s->vb[u + 1] - s->vb[u];
        if (nb != 1) continue;
        for (size_t q = s->cb[br]; q < s->cb[br + 1]; q++) {
            size_t v = s->cv[q]; double dv = s->cc[q] > 0 ? -s->x[v] : 1.0 - s->x[v];
            if (v == u || dv == 0) continue;
            double gain = -s->cost[u] * du - s->cost[v] * dv;
            size_t au = mp_age(s, u), av = mp_age(s, v), age = au > av ? au : av;
            if (!(gain > bg + 1e-12 || (bu != SIZE_MAX && fabs(gain - bg) <= 1e-12 && age < bage))) continue;
            s->nrl = 0; mp_rd_add(s, u, du); mp_rd_add(s, v, dv);
            int ok = 1;
            for (size_t i = 0; i < s->nrl; i++) { size_t c = s->rlist[i]; if (ok && s->act[c] + s->rd[c] - s->cst[c] > MP_FEAS) ok = 0; s->rmark[c] = 0; }
            if (ok) { bg = gain; bu = u; bv = v; bdu = du; bdv = dv; bage = age; }
        }
        s->work += s->cb[br + 1] - s->cb[br];
    }
    if (bu == SIZE_MAX) return 0;
    mp_apply(s, bu, bdu); mp_apply(s, bv, bdv);
    return 1;
}

// the steered penalty's start (assignment and packing structure): lam the mean cost over the mean weight, the pool of
// par[1] infeasible results of `width` bytes each
static void mp_penalty_init(MpS *s, size_t width, double sc, double sw) {
    s->lam = s->lam0 = sw > 0 && sc > 0 ? sc / sw : 1.0;
    int n = (int)s->par[1];
    Population *p = &s->infeasible;
    if (n > 0) {
        *p = (Population){.cap=n, .width=width, .rows=malloc(n * width), .cost=malloc(n * sizeof(double))};
        for (int i = 0; i < n; i++) p->cost[i] = INFINITY;
    }
}
// Packing descent over flips (one variable in or out) and swaps (one out, one in).
// Excess is summed over the caller's rows, 1 .. m of the kernel.
static double pg_ex(const MpS *s, size_t c, double a) { double e = a - s->cst[c]; return e > 0 ? e : 0; }
static double pg_flip(MpS *s, const unsigned char *xb, const double *act, size_t v, double lam) {
    double d = xb[v] ? -1.0 : 1.0, de = 0;
    for (size_t k = s->vb[v]; k < s->vb[v + 1]; k++) { size_t c = s->vc[k]; if (!c) continue; double co = s->cc[s->cb[c] + s->vpc[k]];
        de += pg_ex(s, c, act[c] + d * co) - pg_ex(s, c, act[c]); }
    s->work += s->vb[v + 1] - s->vb[v];
    return d * (s->quad ? s->gg[v] : s->cost[v]) + lam * de;
}
static void pg_apply(MpS *s, unsigned char *xb, double *act, size_t v) {
    double d = xb[v] ? -1.0 : 1.0; xb[v] ^= 1;
    for (size_t k = s->vb[v]; k < s->vb[v + 1]; k++) { size_t c = s->vc[k]; if (!c) continue; act[c] += d * s->cc[s->cb[c] + s->vpc[k]]; }
    s->work += s->vb[v + 1] - s->vb[v];
    if (s->quad) { for (size_t k = s->qb[v]; k < s->qb[v + 1]; k++) s->gg[s->qc[k]] += s->qv[k] * d; s->work += s->qb[v + 1] - s->qb[v]; }
}
static void pg_descent(MpS *s, unsigned char *xb, double *act, double lam) {
    size_t n = s->nv;
    while (!mp_late(s, 1)) {
        double bd = -1e-9; size_t bu = SIZE_MAX, bv = SIZE_MAX;
        for (size_t v = 0; v < n; v++) { double d = pg_flip(s, xb, act, v, lam); if (d < bd) { bd = d; bv = v; } }
        if (bv != SIZE_MAX) { pg_apply(s, xb, act, bv); continue; }
        for (size_t u = 0; u < n && !mp_late(s, 16); u++) { if (!xb[u]) continue;   // swaps: u out (applied), then each v in
            double du = pg_flip(s, xb, act, u, lam); pg_apply(s, xb, act, u);
            for (size_t v = 0; v < n; v++) { if (xb[v] || v == u) continue;
                double d = du + pg_flip(s, xb, act, v, lam);
                if (d < bd) { bd = d; bu = u; bv = v; } }
            pg_apply(s, xb, act, u);
        }
        if (bu == SIZE_MAX) return;
        pg_apply(s, xb, act, bu); pg_apply(s, xb, act, bv);
    }
}
// The tabu walk (par[9] > 0, a quadratic objective), in pg_descent's place: each step the best move of cost plus lam times
// the excess, a worse one if none is lower, among every flip and the swaps of the 16 variables at 1 and the 16 at 0 cheapest
// to flip (a swap read exactly: the first applied, the second priced, undone); a variable moved is tabu for n / 100 + 1 +
// rng % 10 steps unless the move reaches a feasible point below the walk's best; it ends par[9] steps after its last
// new best or at the slice's end, at its best feasible point if it found one. Returns whether its last state was over a row (the penalty is
// steered by the walk's last states: a best feasible point is found by almost any walk).
#define PG_K 16
static void pg_acts(MpS *s, const unsigned char *xb, double *act);
static double pg_obj(const MpS *s, const unsigned char *xb, size_t v) { double d = xb[v] ? -1.0 : 1.0; return d * (s->quad ? s->gg[v] : s->cost[v]); }
static double pg_exs(const MpS *s, const double *act) { double e = 0; for (size_t c = 1; c < s->nc; c++) e += pg_ex(s, c, act[c]); return e; }
static void pg_top(size_t *l, double *lv, size_t *nl, size_t v, double d) {   // v into the PG_K lowest, sorted
    if (*nl == PG_K && d >= lv[PG_K - 1]) return;
    size_t i = *nl < PG_K ? (*nl)++ : PG_K - 1;
    while (i > 0 && lv[i - 1] > d) { l[i] = l[i - 1]; lv[i] = lv[i - 1]; i--; }
    l[i] = v; lv[i] = d;
}
static int pg_tabu(MpS *s, unsigned char *xb, double *act, double lam) {
    size_t n = s->nv, it = 0, last = 0, idle = (size_t)s->par[9], ten = n / 100 + 1;
    size_t ci[PG_K], co[PG_K], ni, no; double cv[PG_K], cw[PG_K];
    double obj = 0; for (size_t v = 0; v < n; v++) if (xb[v]) obj += s->quad ? (s->c0[v] + s->gg[v]) / 2 : s->cost[v];
    double ex = pg_exs(s, act), best = HUGE_VAL; int found = 0;
    s->work += n + s->nc;
    if (ex <= MP_FEAS) { best = obj; memcpy(s->tbx, xb, n); found = 1; }
    memset(s->tb, 0, n * sizeof *s->tb);
    while (it - last < idle && s->work < s->until && !mp_late(s, 1)) {
        it++; ni = no = 0;
        double bd = HUGE_VAL; size_t bu = SIZE_MAX, bv = SIZE_MAX;
        for (size_t v = 0; v < n; v++) {
            double dob = pg_obj(s, xb, v), d = pg_flip(s, xb, act, v, lam), de = (d - dob) / (lam > 0 ? lam : 1);
            if (xb[v]) pg_top(ci, cv, &ni, v, d); else pg_top(co, cw, &no, v, d);
            int ok = s->tb[v] <= it || (ex + de <= MP_FEAS && obj + dob < best - 1e-9);
            if (ok && d < bd) { bd = d; bu = v; bv = SIZE_MAX; }
        }
        for (size_t i = 0; i < ni; i++) {   // swaps: u out (applied), then each candidate in
            size_t u = ci[i]; double du = cv[i], ou = pg_obj(s, xb, u);
            pg_apply(s, xb, act, u);
            double exu = pg_exs(s, act); s->work += s->nc;
            for (size_t j = 0; j < no; j++) { size_t v = co[j];
                double dob = pg_obj(s, xb, v), d = pg_flip(s, xb, act, v, lam), de = (d - dob) / (lam > 0 ? lam : 1);
                int ok = (s->tb[u] <= it && s->tb[v] <= it) || (exu + de <= MP_FEAS && obj + ou + dob < best - 1e-9);
                if (ok && du + d < bd) { bd = du + d; bu = u; bv = v; } }
            pg_apply(s, xb, act, u);
        }
        if (bu == SIZE_MAX) break;
        obj += pg_obj(s, xb, bu); pg_apply(s, xb, act, bu); s->tb[bu] = it + ten + mp_next(&s->rng) % 10;
        if (bv != SIZE_MAX) { obj += pg_obj(s, xb, bv); pg_apply(s, xb, act, bv); s->tb[bv] = it + ten + mp_next(&s->rng) % 10; }
        ex = pg_exs(s, act); s->work += s->nc;
        if (ex <= MP_FEAS && obj < best - 1e-9) { best = obj; memcpy(s->tbx, xb, n); found = 1; last = it; s->work += n; }
    }
    int over = ex > MP_FEAS;
    if (found) { memcpy(xb, s->tbx, n); pg_acts(s, xb, act); }
    return over;
}
static void pg_build(MpS *s, double sc) {
    if (s->par[9] > 0) { s->tb = malloc(s->nv * sizeof *s->tb); s->tbx = malloc(s->nv); }
    s->gx = malloc(s->nv); s->gact = calloc(s->nc, sizeof(double));
    double sw = 0;
    for (size_t q = s->cb[1]; q < s->cb[s->nc]; q++) sw += s->cc[q];
    mp_penalty_init(s, s->nv, sc / (double)s->nv, sw / (double)(s->cb[s->nc] - s->cb[1]));
}
static long pg_excess_n(const MpS *s, const double *act) { long e = 0; for (size_t c = 1; c < s->nc; c++) e += act[c] - s->cst[c] > MP_FEAS; return e; }
static void pg_acts(MpS *s, const unsigned char *xb, double *act) {
    for (size_t c = 1; c < s->nc; c++) { double a = 0; for (size_t k = s->cb[c]; k < s->cb[c + 1]; k++) a += s->cc[k] * xb[s->cv[k]]; act[c] = a; }
    s->work += s->cb[s->nc] - s->cb[1];
    if (s->quad) {   // the state's own field
        for (size_t v = 0; v < s->nv; v++) s->gg[v] = s->c0[v];
        for (size_t v = 0; v < s->nv; v++) if (xb[v]) for (size_t k = s->qb[v]; k < s->qb[v + 1]; k++) s->gg[s->qc[k]] += s->qv[k];
        s->work += s->nv + s->qb[s->nv];
    }
}
static void mp_gkick(MpS *s, const unsigned char *mem, int cross) {
    size_t n = s->nv; unsigned char *xb = s->gx;
    if (mem && !cross) memcpy(xb, mem, n);
    else for (size_t v = 0; v < n; v++) xb[v] = s->bx[v] > 0.5;
    if (cross) for (size_t v = 0; v < n; v++) { if (mp_next(&s->rng) & 1u) xb[v] = mem[v]; }   // the child: each variable from the best or the member
    else for (int t = 0; t < 3; t++) { size_t v = mp_below(&s->rng, n - 1); xb[v] ^= 1; }
    pg_acts(s, xb, s->gact);
}

// The tabu walk steers by its last state but returns its best feasible state when it has one.
static int mp_descend(MpS *s, double lam, int *feedback) {
    if (s->scope) return *feedback = pk_descend(s, lam);
    int tabu = s->quad && s->par[9] > 0, over = 0;
    if (tabu) over = pg_tabu(s, s->gx, s->gact, lam);
    else pg_descent(s, s->gx, s->gact, lam);
    int feasible = !pg_excess_n(s, s->gact);
    *feedback = tabu ? !over : feasible;
    return feasible;
}
// Start from the best, an infeasible parent or their child. Steer towards par[0] feasible
// ends before repairing a share par[2] of the failures at ten and a hundred times the new penalty.
static void mp_penalty_kick(MpS *s) {
    mp_bx(s);
    Population *pool = &s->infeasible;
    int from = pool->held && (mp_next(&s->rng) & 1u);
    int cross = from && s->par[3] > 0 && (double)mp_next(&s->rng) / 4294967296.0 < s->par[3];
    const void *mem = from ? pop_member(pool, mp_next(&s->rng) % pool->held) : NULL;
    if (s->scope) mp_pkick(s, mem, cross); else mp_gkick(s, mem, cross);
    int feedback, feasible = mp_descend(s, s->lam, &feedback);
    s->lam *= exp(s->par[4] * (s->par[0] - feedback));
    if (s->lam > 1e4 * s->lam0) s->lam = 1e4 * s->lam0;
    else if (s->lam < 1e-3 * s->lam0) s->lam = 1e-3 * s->lam0;
    if (!feasible && pool->cap) {
        if (s->scope) pk_offer(s);
        else {
            double c = 0;
            for (size_t v = 0; v < s->nv; v++) c += (s->quad ? (s->c0[v] + s->gg[v]) / 2 : s->cost[v]) * s->gx[v];
            s->work += pool->held + s->nv;
            pop_offer(pool, s->gx, c);
        }
    }
    PENALTY_REPAIRS(f, 1, !feasible, (double)mp_next(&s->rng) / 4294967296.0 < s->par[2])
        feasible = mp_descend(s, s->lam * f, &feedback);
    if (!feasible) return;
    if (s->scope) pk_place(s);
    else for (size_t v = 0; v < s->nv; v++) s->x[v] = s->gx[v];
    mp_refresh(s); s->work += s->cb[s->nc] + s->nv;
}

// one turn of the search loop; returns 0 when the search is over
static int mp_iterate(MpS *s) {
    s->work++;   // a turn is counted, so a slice always ends
    if (s->hx) return hx_iterate(s);
    // the stall, 1e6 steps; with a feasible point known, par[6] times the steps the last restart took to its last
    // best (at least 1000), and at the restart par[7] ejections, the row weights kept
    int brief = s->found;
    size_t stall = 1000000;
    if (brief) { stall = (size_t)(s->par[6] * (double)(s->last_improve - s->rs)); if (stall < 1000) stall = 1000; }
    if (s->step > s->last_improve + stall) {   // best restart (random before a feasible point)
        mp_bx(s);
        for (size_t v = 0; v < s->nv; v++) s->x[v] = s->found ? s->bx[v] : mp_clamp(s, v, (double)(mp_next(&s->rng) & 1u));
        if (!brief) for (size_t c = 0; c < s->nc; c++) s->w[c] = 1;
        memset(s->ainc, 0, s->nv * sizeof *s->ainc); memset(s->adec, 0, s->nv * sizeof *s->adec);
        memset(s->linc, 0, s->nv * sizeof *s->linc); memset(s->ldec, 0, s->nv * sizeof *s->ldec); s->ltall = 1;
        s->last_improve = s->rs = s->step; mp_refresh(s);
        if (brief && s->nc > 1 && s->nobj) for (int q = 0; q < (int)s->par[7]; q++) {
            // the ejection kick: a variable of the objective one unit cheaper where its bounds allow, its rows left to the walk
            size_t v = s->cv[s->cb[0] + mp_below(&s->rng, s->nobj - 1)]; double d = s->cost[v] > 0 ? -1.0 : 1.0;
            if (s->x[v] + d <= s->up[v] && s->x[v] + d >= s->lo[v]) mp_apply(s, v, d);
        }
    }
    if (!s->nu) {
        if (s->adirty) { mp_refresh_dirty(s); if (s->nu) { s->keep_feas = 0; return 1; } }
        if (!s->found || s->breakthrough) { mp_update_best(s); s->found = 1; if (!s->has_obj || s->best_obj <= s->stop_at) return 0; }
        int ok = mp_lift(s); s->step++;
        if (ok) return 1;
        if (mp_pair_lift(s)) { s->step++; return 1; }
        if (s->fb && mp_carry_lift(s)) { s->step++; return 1; }
        if (!s->scope && !s->gen && !s->quad && mp_exchange_lift(s)) { s->step++; return 1; }
        int penalty = s->pack;
        if (s->scope) {
            if (mp_swap_lift(s)) { s->step++; return 1; }
            int dived = mp_dive_turn(s);
            if (dived && s->best_obj <= s->stop_at) return 0;
            if (dived == 2) { s->step++; return 1; }
            penalty = s->par[0] > 0 && (s->par[5] <= 0 || (double)mp_next(&s->rng) / 4294967296.0 >= s->par[5]);
        }
        if (penalty) { mp_penalty_kick(s); s->step++; return 1; }
        if (s->scope && mp_kick(s)) { s->step++; return 1; }
    }
    mp_explore(s);
    mp_apply(s, s->best_var, s->best_delta); if (s->best_carry) mp_carry_apply(s, s->best_var);
    mp_follow(s, s->best_var);
    s->keep_feas = 0; s->step++;
    return 1;
}

// The return type depends on the original coefficients: fractional terms can sum to integral couplings.
int uhps_mip01_whole(int64_t nz, const double *q) {
    int whole = 1;
    for (int64_t k = 0; k < nz; k++) {
        if (!isfinite(q[k])) return -1;
        whole &= q[k] == floor(q[k]);
    }
    return whole;
}

// Shared by all lanes: exact activity arithmetic, nonpositive couplings, and the magnitude used by both penalties.
void uhps_mip01_stats(int n, const double *cost, int nz, const double *qv, double *stats) {
    double sum = 0;
    for (int i = 0; i < n; i++) sum += fabs(cost[i]);
    double mag = sum;
    int whole = 1, nonpos = 1;
    for (int k = 0; k < nz; k++) {
        sum += fabs(qv[k]);
        mag += fabs(qv[k]) / 4;   // half the weight at each end, half the variables at 1
        whole &= qv[k] == floor(qv[k]);
        nonpos &= qv[k] <= 0;
    }
    stats[0] = whole && sum <= 9007199254740991.0;
    stats[1] = nonpos;
    stats[2] = mag;
}

// The model: n variables, m rows (row r's terms rb[r]..rb[r+1) of rc (variables, increasing) and rv (coefficients,
// none 0), sense[r] 0 for <=, 1 for >=, 2 for =, right-hand side rhs[r]), cost[n]; at least two terms a row
// (programs.py's _Binary checks it all). par: the steered penalty's target share (0: off), infeasible pool, repaired
// share, crossover share, rate (mp_penalty_kick), the share of KICKs kept, the stall, the ejections, the dependent
// variables' row limit, the tabu walk, the carry's cap. lo, up: the variables' bounds (+-inf allowed; 0-1 everywhere:
// the 0-1 program); cont: the continuous ones. quad: a quadratic objective, cost x + x P x / 2, P's row v
// qb[v]..qb[v+1) of qc (variables) and qv (couplings), symmetric, no diagonal (0-1 variables only); stats from
// uhps_mip01_stats. scope: the assignment moves on (_Binary's scope test held). end: the run's count, whose tenth and
// half bound the dives (under a deadline, mp_end: the count the clock's rate reaches by it, when less). stop_at: the
// run stops when its best is at or below it (-inf: never, until a bound is proven).
void *uhps_mip01_new(int n, int m, const int *rb, const int *rc, const double *rv, const int *sense, const double *rhs,
                    const double *cost, const double *lo, const double *up, const unsigned char *cont, uint64_t seed, int scope, uint64_t end, double stop_at, const double *par,
                    int quad, const int *qb, const int *qc, const double *qv, const double *stats) {
    MpS *s = calloc(1, sizeof(MpS));
    for (int i = 0; i < 11; i++) s->par[i] = par[i];
#define MP_INOBJ(v) (cost[v] != 0 || (quad && qb[(v) + 1] > qb[v]))   // a variable of row 0: a cost, or a coupling
    size_t nobj = 0, neq = 0; for (int v = 0; v < n; v++) nobj += MP_INOBJ(v);
    for (int r = 0; r < m; r++) neq += sense[r] == 2;
    size_t nc = 1 + m + neq, nz = nobj + rb[m];
    for (int r = 0; r < m; r++) if (sense[r] == 2) nz += rb[r + 1] - rb[r];
    s->nv = n; s->nc = nc; s->nobj = nobj; s->has_obj = nobj > 0;
    s->cb = malloc((nc + 1) * sizeof(size_t)); s->cv = malloc(nz * sizeof(size_t)); s->vpc = malloc(nz * sizeof(size_t)); s->cc = malloc(nz * sizeof(double));
    s->cst = calloc(nc, sizeof(double)); s->eqcopy = calloc(nc, sizeof(size_t));
    size_t k = 0, c = 0;   // the rows: the objective, the rows (>= negated), the equalities' copies
    s->cb[0] = 0; for (int v = 0; v < n; v++) if (MP_INOBJ(v)) { s->cv[k] = v; s->cc[k++] = cost[v]; }
    for (int r = 0; r < m; r++) { double g = sense[r] == 1 ? -1.0 : 1.0; s->cb[++c] = k; s->cst[c] = g * rhs[r];
        for (int q = rb[r]; q < rb[r + 1]; q++) { s->cv[k] = rc[q]; s->cc[k++] = g * rv[q]; } }
    for (int r = 0, e = 1; r < m; r++, e++) if (sense[r] == 2) { s->cb[++c] = k; s->cst[c] = -rhs[r]; s->eqcopy[e] = c;
        for (int q = rb[r]; q < rb[r + 1]; q++) { s->cv[k] = rc[q]; s->cc[k++] = -rv[q]; } }
    s->cb[nc] = k;
    s->vb = calloc(n + 1, sizeof(size_t)); s->vc = malloc(nz * sizeof(size_t));   // each variable's terms, in the rows' order
    for (size_t q = 0; q < nz; q++) s->vb[s->cv[q] + 1]++;
    for (int v = 0; v < n; v++) s->vb[v + 1] += s->vb[v];
    size_t *fill = malloc(n * sizeof(size_t)); memcpy(fill, s->vb, n * sizeof(size_t));
    for (c = 0; c < nc; c++) for (size_t q = s->cb[c]; q < s->cb[c + 1]; q++) { size_t v = s->cv[q]; s->vpc[fill[v]] = q - s->cb[c]; s->vc[fill[v]++] = c; }
    free(fill);
    size_t dmax = 0; for (int v = 0; v < n; v++) if (s->vb[v + 1] - s->vb[v] > dmax) dmax = s->vb[v + 1] - s->vb[v];
    s->jq = malloc((5 * dmax + 6) * sizeof(double));   // the jump's two lists and its candidates
    s->cost = calloc(n, sizeof(double)); s->obj_term = malloc(n * sizeof(size_t));
    for (int v = 0; v < n; v++) s->obj_term[v] = SIZE_MAX;
    for (size_t t = 0; t < nobj; t++) { s->cost[s->cv[t]] = s->cc[t]; s->obj_term[s->cv[t]] = t; }
    s->exact = 1;   // exact activities: integral coefficients, every row's bound under 2^53
    for (c = 0; c < nc && s->exact; c++) { double sb = 0; for (size_t q = s->cb[c]; q < s->cb[c + 1]; q++) { double co = s->cc[q]; if (co != floor(co) || fabs(co) >= 9007199254740992.0) { s->exact = 0; break; } sb += fabs(co); } if (sb > 9007199254740991.0) s->exact = 0; }
    if (quad) {   // the couplings; row 0's terms are the field, at the zero start the costs
        s->quad = 1; s->qb = qb; s->qc = qc; s->qv = qv;
        s->c0 = malloc(n * sizeof(double)); s->gg = malloc(n * sizeof(double)); memcpy(s->c0, s->cost, n * sizeof(double));
        s->exact &= stats[0] != 0;
    }
    s->eqrel = calloc(nc, 1);
    for (c = 1; c < nc; c++) if (s->eqcopy[c]) { s->eqrel[c] = 1; s->eqrel[s->eqcopy[c]] = 1; }
    s->rd = calloc(nc, sizeof(double)); s->rmark = calloc(nc, 1); s->rlist = malloc(nc * sizeof(size_t));
    s->dflag = calloc(nc, 1); s->dlist = malloc(nc * sizeof(size_t)); s->period = 100000;
    s->lo = malloc(n * sizeof(double)); s->up = malloc(n * sizeof(double));
    s->cont = malloc(n);
    for (int v = 0; v < n; v++) { s->lo[v] = lo[v]; s->up[v] = up[v]; s->cont[v] = cont[v] != 0; s->gen |= !(lo[v] == 0 && up[v] == 1) || s->cont[v]; if (s->cont[v]) s->exact = 0; }
    s->x = calloc(n, sizeof(double)); s->bx = calloc(n, sizeof(double));
    s->act = calloc(nc, sizeof(double)); s->w = malloc(nc * sizeof(size_t));
    for (int v = 0; v < n; v++) s->x[v] = mp_clamp(s, v, 0.0);   // the zero start, at the nearer bound where 0 is outside
    for (c = 0; c < nc; c++) s->w[c] = 1;
    s->scope = scope; s->end = end; s->stop_at = stop_at;
    if (scope) mp_sk_build(s);
    if (scope && s->par[0] > 0) pk_build(s);
    double mag = quad ? stats[2] : 0;
    if (!scope && !quad) for (size_t q = 0; q < nobj; q++) mag += fabs(s->cc[q]);
    if (!scope && nobj) s->omag = mag / (double)nobj;
    if (!scope && s->par[0] > 0) {   // packing structure: every row <=, every coefficient at least 0, every cost at most 0
        // Both packing constructors extend the empty set, which must itself fit every row.
        s->pack = !s->gen; for (int r = 0; r < m; r++) s->pack &= sense[r] == 0 && rhs[r] >= 0;
        for (int q = 0; q < rb[m]; q++) s->pack &= rv[q] >= 0;
        for (int v = 0; v < n; v++) s->pack &= cost[v] <= 0;
        if (quad) s->pack &= stats[1] != 0;
        if (s->pack && quad && qb[n] > 0 && m == 1 && rb[1] - rb[0] == n) hx_build(s);   // one row holding every variable, a coupling
        else if (s->pack) pg_build(s, mag);
    }
    s->unsat = malloc(nc * sizeof(size_t)); s->upos = malloc(nc * sizeof(size_t)); s->sat = malloc(nc * sizeof(size_t)); s->spos = malloc(nc * sizeof(size_t));
    s->ainc = calloc(n, sizeof(size_t)); s->adec = calloc(n, sizeof(size_t)); s->linc = calloc(n, sizeof(size_t)); s->ldec = calloc(n, sizeof(size_t));
    s->stamp = calloc(n, sizeof(uint32_t));
    s->lbd = calloc(nobj + 1, sizeof(double)); s->ubd = calloc(nobj + 1, sizeof(double)); s->ld = calloc(nobj + 1, sizeof(double));
    s->lt = !quad && !s->gen && nobj >= MP_LIFT_TREE;
    for (size_t q = 0; q < nobj && s->lt; q++) s->lt = s->cost[s->cv[s->cb[0] + q]] == floor(s->cost[s->cv[s->cb[0] + q]]);
    if (s->lt) {
        for (s->lp = 1; s->lp < nobj; s->lp <<= 1) ;
        s->ltn = malloc(2 * s->lp * sizeof(uint32_t)); for (size_t i = 0; i < 2 * s->lp; i++) s->ltn[i] = UINT32_MAX;
        s->lts = malloc(nobj * sizeof(double)); s->lta = malloc(nobj * sizeof(size_t)); s->ltd = calloc(nobj, 1);
        s->ltl = malloc((nobj / 8 + 16) * sizeof(size_t)); s->ltall = 1;
    }
    s->cbx = n / 8 + 16; s->bxv = malloc(s->cbx * sizeof(size_t)); s->bxo = malloc(s->cbx * sizeof(double));
    // one neighbourhood's operations: at most 3 nz + nobj (sampled rows, a drawn row's two moves a term, the objective's
    // terms), or 25 (the easy moves: 5 for each of 5 variables)
    s->opv = malloc((4 * nz + nobj + 32) * sizeof(size_t)); s->opd = malloc((4 * nz + nobj + 32) * sizeof(double));
    size_t big = (nc > (size_t)n ? nc : (size_t)n) + 1;
    s->bms = malloc(big * sizeof(size_t)); s->rmv = malloc(big * sizeof(size_t)); s->rms = calloc(big, sizeof(size_t));
    s->nf_list = malloc(n * sizeof(size_t)); for (int v = 0; v < n; v++) s->nf_list[s->nnf++] = v;
    s->touch = calloc(n, 1); s->touched = malloc(n * sizeof(size_t));
    if (!scope && !s->gen) {   // 0-1 programs: each row's mean |coefficient|, rounded, at least 1 (the violation's unit in the score)
        s->rmag = malloc(nc * sizeof(double)); s->rmag[0] = 1;
        for (c = 1; c < nc; c++) { double t = 0; for (size_t q = s->cb[c]; q < s->cb[c + 1]; q++) t += fabs(s->cc[q]);
            t = round(t / (double)(s->cb[c + 1] - s->cb[c])); s->rmag[c] = t < 1 ? 1 : t; }
    }
    s->m1 = 1 + (size_t)m;
    if (s->par[8] > 0) {   // the dependent variables: continuous, in 1 .. par[8] rows
        s->dep = calloc(n, 1); s->hasdep = calloc(n, 1); s->db = calloc(nc + 1, sizeof(size_t));
        for (int v = 0; v < n; v++) { size_t dg = s->vb[v + 1] - s->vb[v] - (s->obj_term[v] != SIZE_MAX); if (s->cont[v] && dg >= 1 && dg <= (size_t)s->par[8]) { s->dep[v] = 1; s->ndep++; } }
        for (int v = 0; v < n; v++) if (s->dep[v]) for (size_t k = s->vb[v]; k < s->vb[v + 1]; k++) if (s->vc[k]) s->db[s->vc[k] + 1]++;
        for (c = 0; c < nc; c++) s->db[c + 1] += s->db[c];
        s->dv = malloc((s->db[nc] + 1) * sizeof(size_t)); size_t *fl = malloc(nc * sizeof(size_t)); memcpy(fl, s->db, nc * sizeof(size_t));
        for (int v = 0; v < n; v++) if (s->dep[v]) for (size_t k = s->vb[v]; k < s->vb[v + 1]; k++) if (s->vc[k]) s->dv[fl[s->vc[k]]++] = v;
        free(fl);
        for (c = 1; c < nc; c++) if (s->db[c + 1] > s->db[c]) for (size_t q = s->cb[c]; q < s->cb[c + 1]; q++) s->hasdep[s->cv[q]] = 1;
        s->cdd = calloc(nc, sizeof(double)); s->cdm = calloc(nc, sizeof(uint32_t)); s->cdl = malloc(nc * sizeof(size_t));
        s->cy = malloc((s->ndep + 1) * sizeof(size_t)); s->cyd = malloc((s->ndep + 1) * sizeof(double)); s->cym = calloc(n, sizeof(uint32_t));
        if (s->ndep) {   // the objective's unit: the mean |cost| of a variable with its responses' costs, rows read once
            double t = 0; size_t cnt = 0;
            for (int v = 0; v < n; v++) { if (s->dep[v]) continue; double e = fabs(s->cost[v]);
                for (size_t k = s->vb[v]; k < s->vb[v + 1]; k++) { size_t r = s->vc[k]; if (r == 0 || r >= s->m1) continue; double co = s->cc[s->cb[r] + s->vpc[k]];
                    for (size_t q = s->db[r]; q < s->db[r + 1]; q++) { size_t y = s->dv[q]; if (y == (size_t)v || s->cost[y] == 0) continue;
                        for (size_t j = s->vb[y]; j < s->vb[y + 1]; j++) if (s->vc[j] == r) { e += fabs(s->cost[y] * co / s->cc[s->cb[r] + s->vpc[j]]); break; } } }
                if (e > 0) { t += e; cnt++; } }
            if (cnt) s->omag = t / (double)cnt;
        }
        s->odep = malloc((s->ndep + 1) * sizeof(size_t)); for (int v = 0; v < n; v++) if (s->dep[v] && s->cost[v] != 0) s->odep[s->nodep++] = v;
        s->orow = malloc(nc * sizeof(size_t)); unsigned char *rs = calloc(nc, 1), *ys = calloc(n, 1); size_t *qu = malloc((s->ndep + 1) * sizeof(size_t)), nq = 0;
        for (size_t i = 0; i < s->nodep; i++) { ys[s->odep[i]] = 1; qu[nq++] = s->odep[i]; }
        for (size_t i = 0; i < nq; i++) { size_t y = qu[i];   // the caller's rows of the dependent variables reached from the objective's
            for (size_t k = s->vb[y]; k < s->vb[y + 1]; k++) { size_t r = s->vc[k]; if (r == 0 || r >= s->m1 || rs[r]) continue; rs[r] = 1; s->orow[s->norow++] = r;
                for (size_t q = s->db[r]; q < s->db[r + 1]; q++) { size_t u = s->dv[q]; if (!ys[u]) { ys[u] = 1; qu[nq++] = u; } } } }
        free(rs); free(ys); free(qu);
        if (!s->ndep) s->par[8] = 0;
    }
    if (!scope && !s->gen && !quad && s->par[10] > 0) mp_carry_build(s);
    mp_seed(&s->rng, (uint32_t)seed); s->best_obj = MP_INF;
    return s;
}
// the zero start: every variable 0, the objective's bound +inf; the clock after it
// With the steered penalty on assignment structure, the start is instead each job at its cheapest agent, descended
// under the penalty at lam, 10 lam, ... (at most 8 times) until within every capacity; the zero start if never.
// With a quadratic objective on packing structure, the greedy by gain per unit of weight is
// built aside: from zero, each step the variable that fits every row and lowers the objective most per unit of its
// weight (its coefficients over the rows' right-hand sides, summed) goes to 1, its couplings moved into the field, until
// none does. Its point is the answer while the walk's best is above it; the walk keeps the zero start.
uint64_t uhps_mip01_first(void *h) {
    MpS *s = h; s->cst[0] = MP_INF;
    if (s->hx) hx_start(s);
    else if (s->pack && s->quad) {
        size_t n = s->nv, nl = 0, *cand = malloc(n * sizeof(size_t)); double *act = s->gact, *g = s->gg;
        s->gs = calloc(n, sizeof(double)); s->gsv = 0;
        for (size_t v = 0; v < n; v++) { g[v] = s->c0[v]; cand[nl++] = v; }
        memset(act, 0, s->nc * sizeof(double));
        while (!mp_late(s, 1)) {   // a variable at 1 or that no longer fits leaves the candidates for good: the rows only fill
            size_t b = SIZE_MAX, k = 0; double br = 0;
            for (size_t i = 0; i < nl; i++) { size_t v = cand[i]; double wt = 0; int fit = 1;
                for (size_t q = s->vb[v]; q < s->vb[v + 1] && fit; q++) { size_t c = s->vc[q]; if (!c) continue; double co = s->cc[s->cb[c] + s->vpc[q]];
                    fit = act[c] + co - s->cst[c] <= MP_FEAS; wt += co / s->cst[c]; }
                s->work += s->vb[v + 1] - s->vb[v];
                if (!fit) continue;
                cand[k++] = v;
                double r = g[v] >= 0 ? 0 : wt > 0 ? -g[v] / wt : HUGE_VAL;
                if (r > br) { br = r; b = v; }
            }
            nl = k;
            if (b == SIZE_MAX) break;
            s->gs[b] = 1; s->gsv += g[b];
            for (size_t q = s->vb[b]; q < s->vb[b + 1]; q++) { size_t c = s->vc[q]; if (c) act[c] += s->cc[s->cb[c] + s->vpc[q]]; }
            for (size_t q = s->qb[b]; q < s->qb[b + 1]; q++) g[s->qc[q]] += s->qv[q];
            s->work += s->qb[b + 1] - s->qb[b];
            for (size_t i = 0; i < nl; i++) if (cand[i] == b) { cand[i] = cand[--nl]; break; }
        }
        free(cand);
    }
    if (s->scope && s->par[0] > 0) pk_start(s);
    mp_refresh(s); return s->work;
}
// steps until the clock reads `until` or the run is over; the clock after. A step of more than MP_PAST_WORK counted
// work (a scan of every term, a kick) reads the deadline after it (mp_past), not only every 16th.
#define MP_PAST_WORK 100000
uint64_t uhps_mip01_slice(void *h, uint64_t until) {
    MpS *s = h; s->until = until;
    if (s->ec && !s->done && s->work < until) ec_refine(s->ec, s);
    while (!s->done && s->work < until && !mp_late(s, 16)) {
        uint64_t w = s->work;
        if (!mp_iterate(s)) s->done = 1;
        else if (s->work - w > MP_PAST_WORK) mp_past(s);
    }
    return s->work;
}
// the caller's CPU deadline, in process CPU seconds (CLOCK_PROCESS_CPUTIME_ID, Python's time.process_time); 0: none.
void uhps_mip01_deadline(void *h, double cpu_end) {
    MpS *s = h;
    s->cpu_end = cpu_end; s->cpu_start = s->now = cpu_now();
    s->late = cpu_end > 0 && s->now >= cpu_end;
}
// the best's cost (HUGE_VAL: none yet) and, if x is given, the best point. A feasible current state below the
// registered best counts as the best (a dive's point not yet registered); the ratio greedy's point when below both, and
// the chains' point kept aside (ec_note) when below all. The search is left as it is, bx made whole (mp_bx).
double uhps_mip01_best(void *h, double *x) {
    MpS *s = h; mp_bx(s);
    int cur = !s->nu && !s->adirty && (!s->found || s->act[0] <= s->best_obj - MP_OPT);
    const double *p = cur ? s->x : s->bx; double v = cur ? s->act[0] : s->found ? s->best_obj : HUGE_VAL;
    if (s->gs && s->gsv < v - MP_OPT) { p = s->gs; v = s->gsv; }
    if (s->ec && ec_aside(s, &v, x)) return v;   // the chains' point kept aside
    if (x) memcpy(x, p, s->nv * sizeof *x);
    return v;
}
// the run's books, out[0..7): over, steps, the clock, dives, a dive's point used, the stop's value, a point found; then per dive its
// clock at the start, its count and its point (-1: infeasible); returns `over` (the run ended before its budget)
int uhps_mip01_info(void *h, double *out) {
    MpS *s = h;
    if (out) {
        out[0] = s->done; out[1] = (double)s->step; out[2] = (double)s->work; out[3] = 0; out[4] = 0; out[5] = s->stop_at; out[6] = s->found;
        if (s->scope) gap_info(s, out);   // the dives
    }
    return s->done;
}
void uhps_mip01_free(void *h) {
    MpS *s = h;
    void *p[] = {s->cb, s->cv, s->vpc, s->cc, s->vb, s->vc, s->cost, s->obj_term, s->x, s->bx, s->act, s->cst, s->w, s->unsat, s->upos, s->sat,
                 s->spos, s->ainc, s->adec, s->linc, s->ldec, s->stamp, s->lbd, s->ubd, s->ld, s->opv, s->opd, s->bms, s->rmv, s->rms, s->nf_list,
                 s->touch, s->touched, s->eqcopy, s->eqrel, s->rd, s->rmark, s->rlist, s->dflag, s->dlist,
                 s->infeasible.rows, s->infeasible.cost, s->gx, s->gact, s->lo, s->up, s->jq, s->cont,
                 s->dep, s->hasdep, s->db, s->dv, s->cdd, s->cdm, s->cdl, s->cy, s->cyd, s->cym, s->odep, s->orow, s->c0, s->gg, s->gs, s->tb, s->tbx, s->rmag, s->fb, s->fl,
                 s->ltn, s->lts, s->lta, s->ltd, s->ltl, s->bxv, s->bxo};
    for (size_t i = 0; i < sizeof p / sizeof *p; i++) free(p[i]);
    gap_free(s); hx_free(s); ec_free(s);
    free(s);
}
