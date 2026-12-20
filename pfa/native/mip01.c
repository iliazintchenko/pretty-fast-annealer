// 0-1 and integer linear programs: minimise c x over integer x in bounds (0-1 by default) subject to rows a x <= b,
// a x >= b, a x = b. The search is Local-MIP's (Shaowei Cai's group, version 2.0.10,
// github.com/shaowei-cai-group/Local-MIP), its binary path transcribed into C, with moves of PFA's own on top, all as one move of the loop:
//   - the model as Local-MIP prepares it: the rows in the caller's order, every equality split into two rows (the
//     negated copy appended), >= rows negated, the objective as row 0;
//   - the zero start; the objective's bound (row 0) at +inf until the first feasible point, then best - 1e-4;
//   - each step: if no row is violated, a new best when the objective broke through, then the lift move (the best
//     objective gain inside every variable's local feasible domain, ties to the oldest); otherwise the neighbourhoods
//     in order, the first with a positive score taken: tight moves over 10 sampled violated rows (with the
//     breakthrough moves once feasible; 2250 operations sampled), tight moves over 1 sampled satisfied row (80),
//     easy moves on 5 sampled variables, and last, after the weights rise on every violated row (and on row 0 when
//     feasible), tight moves over one random violated row (250);
//   - the score: per row of the variable, +2w for a row it satisfies, -2w for one it breaks, +-w for a violated row's
//     gap, +-2w on the objective once feasible (off assignment structure, PFA's: +-2w times the cost change
//     in units of the mean |cost|, rounded up; on 0-1 programs off it, PFA's: each row's term times the violation the move
//     ends, makes or moves, in units of the row's mean |coefficient|, rounded up); ties by a bonus (w where the move beats the best) and then by age;
//   - tabu: a variable moved up may not move down for 4 + rng() % 7 steps, and the reverse;
//   - PFA's, with par[10] on 0-1 programs: a flip also scored with the literals its new value forces through single rows of both
//     signs (the carry), and on a feasible point where the lifts find nothing the carry lift;
//   - restart from the best (weights back to 1) after 1e6 steps without a new best.
//   PFA's, for integer variables (bounds lo, up per variable; 0-1 everywhere is the 0-1 program, unchanged): every move
//   clamped to the variable's bounds; a variable outside 0-1 also takes, in the easy moves, one unit either way and the
//   jump (Feasibility Jump's: its value of least violated row weight, mp_jump); the pair
//   lift, the assignment and the packing moves only on 0-1 variables (off unless every variable is 0-1).
//   Continuous variables (cont): their steps exact (a row made tight, a bound, the jump's thresholds), no rounding.
//   Once feasible: the restart from the best after par[6]'s short stall (fitted to the steps the last restart took to its
//   best), the row weights kept, then par[7] ejections (objective variables one unit cheaper).
//   The dependent variables (par[8]): continuous ones in few rows follow every move that touches them to their best response
//   (mp_compound, mp_follow); the breakthrough moves also draw a row reached from the objective through them.
//   A quadratic objective (quad, 0-1 variables): row 0's coefficients are each variable's field, kept as moves apply (mp_field).
//   PFA's, where the lift move finds nothing on a feasible point:
//   - the pair lift: under an equality row, one variable at 1 down and one at 0 with the same coefficient up, kept
//     if every other row stays satisfied; the largest objective gain;
//   - on assignment structure only (every variable in one equality row with coefficient and right-hand side 1, its
//     job, and in one other row, a <= row of nonnegative integer weights, its agent; every pair of a job and an agent
//     one variable; integer costs):
//     - SK, the exchange of two jobs' agents, each job's best partner kept and rescanned only where its rows changed;
//     - KICK: at a descent's end, back to the best and three random exchanges that keep both agents within capacity;
//     - the pool dives, once, at the first descent's end past a tenth of the run: Lagrangian prices on the job rows
//       by subgradient with an exact knapsack per agent (its value is the bound), then a dive that fixes, agent by
//       agent, the packing seen most often in the last 50 iterations, re-pricing the rest after each, the leftover
//       jobs placed and the capacities repaired (the dive of Sadykov, Vanderbeck, Pessoa and Uchoa, SBPO 2015, with
//       a pool of the subgradient's packings for its columns); dives at U_0 (1 + k 2e-4), U_0 the best then, k = 0,
//       1, ..., at most 32, each begun only if it ends, at the last one's count, before half of the run (none past
//       half; a dive's subgradients fitted to the room left to half, its repair stopped there); the best dive's point
//       replaces the state if lower.
//   - the steered penalty (par[0] > 0, PFA's routes' rule): a share 1 - par[5] of KICKs replaced by a descent under a penalty on
//     excess load that is adapted towards a target share of feasible ends, from the best, a member of a pool of
//     infeasible results, or their child (mp_pkick); the start the cheapest agents descended under it. On packing
//     structure (every row <=, nonnegative coefficients, costs at most 0) the same over flips and swaps once the lifts
//     find nothing (mp_gkick).
//   - the ejection chains (pfa_mip01_ec_new, pfa_mip01_ec; ec_*): PREC's path relinking with ejection chains, a share of the
//     search's work on the same best, the walk's point and capacities left alone (see the block above ec_pen).
// IHEA's, a quadratic objective of some coupling on packing structure of one row holding every variable: its
// hyperplane exploration in place of all of the above (hx_*, an import of method; Chen and Hao, COR 2017).
// Arithmetic: Local-MIP computes a non-integral model's activities in long double; here they are double on every
// platform, which is Local-MIP's arithmetic where long double is 64 bits (Apple arm64) and on integral models (exact
// below 2^53) the same on any machine.
// Entry points: pfa_mip01_new(), pfa_mip01_deadline(), pfa_mip01_first() (the zero start), pfa_mip01_slice() (steps until the clock reads
// `until`), pfa_mip01_best(), pfa_mip01_bound(), pfa_mip01_info(), pfa_mip01_free(). The clock is counted work: row
// and column terms touched, the knapsacks' cells, the dives' own array passes. The generator is the handle's own. The
// run stops when its best reaches `stop_at` (a caller's lower bound, or the bound rounded up on assignment structure).
//
// The search above is a transcription of Local-MIP's code, and this file carries its notice:
//   MIT License. Copyright (c) 2025 Local-MIP
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
//   documentation files (the "Software"), to deal in the Software without restriction, including without limitation
//   the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
//   to permit persons to whom the Software is furnished to do so, subject to the following conditions:
//   The above copyright notice and this permission notice shall be included in all copies or substantial portions of
//   the Software.
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
//   THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
//   CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
//   IN THE SOFTWARE.
// Its random draws are std::mt19937 (Matsumoto and Nishimura, ACM TOMACS 8(1), 1998) through libc++'s
// std::uniform_int_distribution<size_t>: mp_below() transcribes into C, restricted to ranges of 2^32 or less, the
// rejection sampling over w bits of libc++'s operator() and __independent_bits_engine
// (libcxx/include/__random/uniform_int_distribution.h, the LLVM Project, github.com/llvm/llvm-project). libc++ is
// under the Apache License v2.0 with LLVM Exceptions; THIRD_PARTY.md at the repository's root holds both notices and
// that licence's text.
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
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
// uniform_int_distribution<size_t>(0, hi): w = the bits of hi + 1 (rounded up), each draw the low w bits of one
// engine output, redrawn while >= hi + 1 (anneal.py keeps every range under 2^32)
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
    size_t *eqcopy, *eqrow_of; unsigned char *eqrel; double *rd; unsigned char *rmark; size_t *rlist, nrl;   // the pair lift
    int scope; size_t nj, na, *rowjob, *rowagt, *job_of, *agt_of, *jrow, *arow, *jag, *one, *bk, *bage, *rdl, nrdl, *dl;   // SK, KICK
    double *acoef, *bgain; unsigned char *rdirty, *jd, *ad; int sk_all;
    int *lcap, dk_done, dk_n, ndive; double lbest; uint64_t dk_at[32], dk_cnt[32]; long dk_pt[32];   // the dives
    int exact, adirty; unsigned char *dflag; size_t *dlist, nd, hits, period;   // activities: exact doubles, or (a
                                            // non-integral model) the rows touched recomputed every `period` moves
    double par[11]; double omag, *rmag; size_t rs;   // rs: the step of the last restart   // omag: the mean |cost|, the objective term's unit in the score (0: Local-MIP's sign alone)                          // the steered penalty (mp_pkick, mp_gkick): target share, infeasible pool, repaired share, crossover share, the penalty's rate, KICKs kept
    int *pc, *pw, *pa, *pl, *ip, ipn; double lam, lam0, *ipv;   // costs, weights (job by agent), assignment, loads, the infeasible pool
    double *lo, *up; unsigned char *cont; int gen; double *jq;   // the variables' bounds; gen: some variable not 0-1 (the general moves on); the jump's scratch
    int pack; unsigned char *gx, *gp; double *gact;   // packing structure (mp_gkick): its state, activities, the infeasible pool            // the objective's weight multiplier off assignment structure, its feasible steps, steps
    size_t ndep, nodep, *odep, norow, *orow, m1, *db, *dv, *cdl, ncl, *cy, ny; unsigned char *dep, *hasdep; double *cdd, *cyd; uint32_t *cdm, *cym, cdtok;   // the dependent variables (par[8])
    int quad; const int *qb, *qc; const double *qv; double *c0, *gg;   // borrowed couplings, linear costs, mp_gkick's field
    double cpu_end, cpu_start, now; unsigned tick; int late;   // process CPU deadline (0: none), start and last sample
    size_t *tb; unsigned char *tbx; uint64_t until;   // pg_tabu: each variable's tabu end, the walk's best; the slice's end
    double *gs, gsv;   // the ratio greedy's point and its cost (pfa_mip01_first), the answer while the walk's best is above it
    size_t *fb, *fl; int best_carry;   // the carry (par[10]): literal 2 v + value's forced literals fl[fb[L]..fb[L+1]); the best move carries them
    int lt, ltall; size_t lp, *lta, *ltl, nlt; uint32_t *ltn; double *lts; unsigned char *ltd;   // the lift's tree (mp_lt_*)
    int bxl; size_t *bxv, nbx, cbx; double *bxo;   // bx held lazily (mp_bx)
    MpHx *hx;   // the hyperplane exploration (hx_*)
    MpEc *ec;   // the ejection chains (ec_*)
} MpS;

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
// the run's end in counted work: end, or under a CPU deadline, when less, the work so far at the clock's rate up to it
static uint64_t mp_end(const MpS *s) {
    if (s->cpu_end == 0 || s->now <= s->cpu_start) return s->end;
    double e = (double)s->work * (s->cpu_end - s->cpu_start) / (s->now - s->cpu_start);
    return e < (double)s->end ? (uint64_t)e : s->end;
}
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
// couplings when v moves (mp_field) and recomputed when x is replaced (mp_refresh). A move of two variables read as the sum
// of their changes (the pair lift) leaves out their coupling; the objective is applied exactly, move by move.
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
    if (s->scope) s->sk_all = 1;
}
static void mp_refresh_dirty(MpS *s) {   // Local-MIP's refresh_dirty_activities, the rows in the order they were first touched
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
        if (s->scope && !s->rdirty[c]) { s->rdirty[c] = 1; s->rdl[s->nrdl++] = c; }   // SK: the rows touched since its last call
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
#ifdef MIP01_TRACE   // trace build only: every applied move, in the format of Local-MIP's patched trace
    printf("t %zu %zu %.17g\n", s->step, v, d);
#endif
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
static int mp_dcmp(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
// the jump (Feasibility Jump's, Luteberget and Sartor 2023): v's value in its bounds that leaves the least weight of
// its rows violated, the others held; ties to the value nearest the current one. Each row of v (not the objective)
// holds v at or below (coefficient > 0) or at or above (< 0) a threshold; the weight violated at t is the weight of
// the "at or below" rows whose threshold is under t plus that of the "at or above" rows whose threshold is over t,
// a step function whose least value is at a threshold or a bound: those read in one sweep over the two lists sorted,
// O(d log d) for d rows.
static double mp_jump(MpS *s, size_t v) {
    size_t nu = 0, nl = 0, d = s->vb[v + 1] - s->vb[v];
    double *U = s->jq, *L = s->jq + 2 * d + 2, x = s->x[v], lo = s->lo[v], up = s->up[v];   // (threshold, weight) pairs
    for (size_t k = s->vb[v]; k < s->vb[v + 1]; k++) {
        size_t c = s->vc[k]; if (c == 0) continue;
        double co = s->cc[s->cb[c] + s->vpc[k]], r = (s->cst[c] - s->act[c]) / co;
        if (co > 0) { U[2 * nu] = x + MP_FL(s, v, r + MP_FEAS); U[2 * nu++ + 1] = (double)s->w[c]; }
        else { L[2 * nl] = x + MP_CL(s, v, r - MP_FEAS); L[2 * nl++ + 1] = (double)s->w[c]; }
    }
    s->work += 2 * d;
    qsort(U, nu, 2 * sizeof(double), mp_dcmp); qsort(L, nl, 2 * sizeof(double), mp_dcmp);
    double wl = 0; for (size_t i = 0; i < nl; i++) wl += L[2 * i + 1];
    double best = x, bw = HUGE_VAL, bdist = HUGE_VAL; size_t iu = 0, il = 0; double wu = 0;
    size_t nc = 0; double *C = s->jq + 4 * d + 4;   // candidates
    if (isfinite(lo)) C[nc++] = lo;
    if (isfinite(up)) C[nc++] = up;
    for (size_t i = 0; i < nu; i++) if (U[2 * i] >= lo && U[2 * i] <= up) C[nc++] = U[2 * i];
    for (size_t i = 0; i < nl; i++) if (L[2 * i] >= lo && L[2 * i] <= up) C[nc++] = L[2 * i];
    if (!nc) return x;
    qsort(C, nc, sizeof(double), mp_dcmp);
    for (size_t i = 0; i < nc; i++) {
        double t = C[i];
        while (iu < nu && U[2 * iu] < t) wu += U[2 * iu++ + 1];   // "at or below" rows now violated
        while (il < nl && L[2 * il] <= t) wl -= L[2 * il++ + 1];  // "at or above" rows now satisfied
        double w = wu + wl, dist = fabs(t - x);
        if (w < bw || (w == bw && dist < bdist)) { bw = w; bdist = dist; best = t; }
    }
    return best;
}
// the tight move on row c's term k (an inequality; Local-MIP's inequality_mixed_tight_operation, binary variables)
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
// sample_idxs: max of the list, without replacement (Local-MIP's remap over the list's tail)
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
static double mp_dep_best(MpS *s, size_t y, int deltas, double x) {   // y at x; deltas: the activities read with those of the rows marked under cdtok
    size_t nu = 0, nl = 0, d = s->vb[y + 1] - s->vb[y];
    double *U = s->jq, *L = s->jq + 2 * d + 2, lo = s->lo[y], up = s->up[y], cy = s->cost[y];
    for (size_t k = s->vb[y]; k < s->vb[y + 1]; k++) {
        size_t c = s->vc[k]; if (c == 0) continue;
        double co = s->cc[s->cb[c] + s->vpc[k]], a = s->act[c] + (deltas && s->cdm[c] == s->cdtok ? s->cdd[c] : 0), t = x + (s->cst[c] - a) / co;
        if (co > 0) { U[2 * nu] = t; U[2 * nu++ + 1] = (double)s->w[c]; } else { L[2 * nl] = t; L[2 * nl++ + 1] = (double)s->w[c]; }
    }
    s->work += 2 * d;
    qsort(U, nu, 2 * sizeof(double), mp_dcmp); qsort(L, nl, 2 * sizeof(double), mp_dcmp);
    double wl = 0; for (size_t i = 0; i < nl; i++) wl += L[2 * i + 1];
    double best = x, bw = HUGE_VAL, bc = HUGE_VAL, bdist = HUGE_VAL, wu = 0; size_t iu = 0, il = 0, nc = 0; double *C = s->jq + 4 * d + 4;
    if (isfinite(lo)) C[nc++] = lo;
    if (isfinite(up)) C[nc++] = up;
    for (size_t i = 0; i < nu; i++) if (U[2 * i] >= lo && U[2 * i] <= up) C[nc++] = U[2 * i];
    for (size_t i = 0; i < nl; i++) if (L[2 * i] >= lo && L[2 * i] <= up) C[nc++] = L[2 * i];
    if (!nc) return x;
    qsort(C, nc, sizeof(double), mp_dcmp);
    for (size_t i = 0; i < nc; i++) {
        double t = C[i];
        while (iu < nu && U[2 * iu] < t) wu += U[2 * iu++ + 1];
        while (il < nl && L[2 * il] <= t) wl -= L[2 * il++ + 1];
        double w = wu + wl, cc = cy * t, dist = fabs(t - x);
        if (w < bw || (w == bw && (cc < bc || (cc == bc && dist < bdist)))) { bw = w; bc = cc; bdist = dist; best = t; }
    }
    return best;
}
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
static void mp_score_compound(MpS *s, size_t v, double d) {
    double od = mp_compound(s, v, d);
    long sc = 0, bonus = 0;
    for (size_t i = 0; i < s->ncl; i++) {
        size_t c = s->cdl[i]; long w = (long)s->w[c], w2 = 2 * w;
        double pg = s->act[c] - s->cst[c], ng = pg + s->cdd[c];
        int ps = pg <= MP_FEAS, ns = ng <= MP_FEAS;
        if (!ps && ns) sc += w2; else if (ps && !ns) sc -= w2;
        else if (!ps && !ns) sc += ng < pg ? w : -w;
    }
    s->work += s->ncl;
    if (s->found && fabs(od) > 1e-12) {
        long w2 = 2 * (long)s->w[0], q = s->omag > 0 ? (long)ceil(fabs(od) / s->omag) : 1;
        sc += od < 0 ? w2 * q : -w2 * q;
        if (s->act[0] + od < s->best_obj) bonus += (long)s->w[0];
    }
    size_t age = mp_age(s, v);
    int better = s->best_score < sc;
    if (s->best_score == sc) better = s->best_sub < bonus || (s->best_sub == bonus && age < s->best_age);
    if (!better) return;
    s->best_var = v; s->best_delta = d; s->best_score = sc; s->best_sub = bonus; s->best_age = age;
}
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
    long sc = 0, bonus = 0;
    for (size_t i = 0; i < s->ncl; i++) {
        size_t c = s->cdl[i]; long w = (long)s->w[c], w2 = 2 * w;
        double pg = s->act[c] - s->cst[c], ng = pg + s->cdd[c];
        int ps = pg <= MP_FEAS, ns = ng <= MP_FEAS;
        if (s->rmag) { double r = s->rmag[c];
            if (!ps && ns) sc += w2 * (long)ceil(pg / r - 1e-9); else if (ps && !ns) sc -= w2 * (long)ceil(ng / r - 1e-9);
            else if (!ps && !ns) sc += (ng < pg ? w : -w) * (long)ceil(fabs(ng - pg) / r - 1e-9);
        } else if (!ps && ns) sc += w2; else if (ps && !ns) sc -= w2;
        else if (!ps && !ns) sc += ng < pg ? w : -w;
    }
    s->work += s->ncl;
    if (s->found && fabs(od) > 1e-12) {
        long w2 = 2 * (long)s->w[0], q = s->omag > 0 ? (long)ceil(fabs(od) / s->omag) : 1;
        sc += od < 0 ? w2 * q : -w2 * q;
        if (s->act[0] + od < s->best_obj) bonus += (long)s->w[0];
    }
    mp_take(s, v, d, sc, bonus, 1);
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
static int mp_abscmp(const void *a, const void *b) { double x = ((const double *)a)[0], y = ((const double *)b)[0]; return (x < y) - (x > y); }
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
        qsort(ord, L, 2 * sizeof(double), mp_abscmp);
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
// progress_bonus scoring (Local-MIP's Scoring::progress)
static void mp_score(MpS *s, size_t v, double d) {
    if (s->stamp[v] == s->token) return;
    s->stamp[v] = s->token;
    if (s->ndep && s->hasdep[v] && !s->dep[v]) { mp_score_compound(s, v, d); return; }
    long sc = 0, bonus = 0;
    if (s->vb[v + 1] == s->vb[v]) return;
    for (size_t k = s->vb[v]; k < s->vb[v + 1]; k++) {
        size_t c = s->vc[k]; double co = s->cc[s->cb[c] + s->vpc[k]];
        long w = (long)s->w[c], w2 = 2 * w;
        if (c == 0 && s->found) {
            double no = s->act[0] + co * d;
            long q = s->omag > 0 ? (long)ceil(fabs(co * d) / s->omag) : 1;   // the cost change in units of the mean |cost|, at least 1
            sc += no < s->act[0] ? w2 * q : -w2 * q;
            if (no < s->best_obj) bonus += w;
        } else {
            double na = s->act[c] + co * d, pg = s->act[c] - s->cst[c], ng = na - s->cst[c];
            int ps = pg <= MP_FEAS, ns = ng <= MP_FEAS;
            if (s->rmag) {   // each term times the violation it ends, makes or moves, in units of the row's mean |coefficient|
                double r = s->rmag[c];
                if (!ps && ns) sc += w2 * (long)ceil(pg / r - 1e-9); else if (ps && !ns) sc -= w2 * (long)ceil(ng / r - 1e-9);
                else if (!ps && !ns) sc += (ng < pg ? w : -w) * (long)ceil(fabs(ng - pg) / r - 1e-9);
            } else if (!ps && ns) sc += w2; else if (ps && !ns) sc -= w2;
            else if (!ps && !ns) sc += ng < pg ? w : -w;
        }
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
    for (int nb = 0; nb < 5; nb++) {
        s->nop = 0;
        if (nb == 4) { mp_reset_op(s, 0); for (size_t i = 0; i < s->nu; i++) s->w[s->unsat[i]]++; if (s->found && !s->nu) s->w[0]++; }
        size_t m = 0;
        if (nb == 0) {   // unsat_mtm_bm (10, 2250)
            if (s->nu) { const size_t *cs = mp_sample(s, s->unsat, s->nu, 10, &n); for (size_t i = 0; i < n; i++) mp_ops_row(s, cs[i], 0); }
            mp_ops_breakthrough(s, 0); m = mp_sample_op(s, 2250);
        } else if (nb == 1) {   // sat_mtm (1, 80)
            if (s->nc <= 1 || !s->found) continue;
            if (s->ns) { const size_t *cs = mp_sample(s, s->sat, s->ns, 1, &n); for (size_t i = 0; i < n; i++) {
                size_t c = cs[i];
                for (size_t k = s->cb[c]; k < s->cb[c + 1]; k++) { size_t v = s->cv[k]; double d = mp_tight(s, c, k); if (mp_tabu(s, v, d)) continue; mp_push(s, v, d); }
                s->work += s->cb[c + 1] - s->cb[c]; } }
            m = mp_sample_op(s, 80);
        } else if (nb == 2) {   // flip (0 operations by default)
            continue;
        } else if (nb == 3) {   // easy (5)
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
        } else {   // unsat_mtm_bm_random (250)
            if (s->nu) { size_t c = s->unsat[mp_below(&s->rng, s->nu - 1)]; mp_ops_row(s, c, 1); }
            mp_ops_breakthrough(s, 1); m = mp_sample_op(s, 250);
        }
        for (size_t i = 0; i < m; i++) mp_score(s, s->opv[i], s->opd[i]);
        if (s->best_score > 0) break;
    }
}
// the lift move (Local-MIP's lift_move, lift_age scoring, strict feasibility)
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
// row of u and v stays satisfied; the largest objective gain cost_u - cost_v above the optimality tolerance, ties to
// the older pair; applied as two of the reference's moves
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
            for (size_t q = s->cb[e]; q < s->cb[e + 1]; q++) {
                size_t v = s->cv[q]; if (s->x[v] > 0.5 || s->cc[q] != s->cc[k] || (s->gen && !MP_BIN(s, v))) continue;
                double gain = s->cost[u] - s->cost[v];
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
// SK: on assignment structure, the exchange of jobs j and k: their variables at 1 ua = (j, A) and ub = (k, B), A != B,
// and va = (j, B), vb = (k, A). Each job keeps its best partner; a call rescans only the pairs whose rows were touched
// since the last call. The gain, the feasibility of both agents and ties to the oldest of the four variables.
static void mp_sk_build(MpS *s) {
    s->rowjob = malloc(s->nc * sizeof(size_t)); s->rowagt = malloc(s->nc * sizeof(size_t));
    for (size_t c = 0; c < s->nc; c++) s->rowjob[c] = s->rowagt[c] = SIZE_MAX;
    s->jrow = malloc(s->nc * sizeof(size_t)); s->arow = malloc(s->nc * sizeof(size_t));
    for (size_t c = 1; c < s->nc; c++) {
        if (s->eqcopy[c]) { s->rowjob[c] = s->rowjob[s->eqcopy[c]] = s->nj; s->jrow[s->nj++] = c; }
        else if (!s->eqrel[c]) { s->rowagt[c] = s->na; s->arow[s->na++] = c; }
    }
    s->job_of = malloc(s->nv * sizeof(size_t)); s->agt_of = malloc(s->nv * sizeof(size_t)); s->acoef = malloc(s->nv * sizeof(double));
    s->jag = malloc(s->nj * s->na * sizeof(size_t));
    for (size_t v = 0; v < s->nv; v++) {
        size_t j = 0, a = 0; double co = 0;
        for (size_t k = s->vb[v]; k < s->vb[v + 1]; k++) { size_t c = s->vc[k]; if (!c) continue;
            if (s->eqcopy[c]) j = s->rowjob[c]; else if (s->rowagt[c] != SIZE_MAX) { a = s->rowagt[c]; co = s->cc[s->cb[c] + s->vpc[k]]; } }
        s->job_of[v] = j; s->agt_of[v] = a; s->acoef[v] = co; s->jag[j * s->na + a] = v;
    }
    s->one = malloc(s->nj * sizeof(size_t)); s->bk = malloc(s->nj * sizeof(size_t)); s->bage = malloc(s->nj * sizeof(size_t)); s->bgain = malloc(s->nj * sizeof(double));
    s->dl = malloc(s->nj * sizeof(size_t)); s->jd = calloc(s->nj, 1); s->ad = calloc(s->na, 1);
    s->rdirty = calloc(s->nc, 1); s->rdl = malloc(s->nc * sizeof(size_t)); s->nrdl = 0; s->sk_all = 1;
    s->lcap = malloc(s->na * sizeof(int));
    for (size_t a = 0; a < s->na; a++) s->lcap[a] = (int)floor(s->cst[s->arow[a]] + 1e-9);
}
static void mp_sk_try(MpS *s, size_t j, size_t k, double *bg, size_t *bage, size_t *bk) {   // pair (j, k) against j's running best
    s->work++;
    size_t ua = s->one[j], ub = s->one[k], A = s->agt_of[ua], B = s->agt_of[ub];
    if (k == j || A == B) return;
    size_t va = s->jag[j * s->na + B], vb = s->jag[k * s->na + A];
    s->work += 4;
    double gain = s->cost[ua] + s->cost[ub] - s->cost[va] - s->cost[vb];
    size_t age = mp_age(s, ua); if (mp_age(s, va) > age) age = mp_age(s, va); if (mp_age(s, ub) > age) age = mp_age(s, ub); if (mp_age(s, vb) > age) age = mp_age(s, vb);
    if (!(gain > *bg + 1e-12 || (*bk != SIZE_MAX && fabs(gain - *bg) <= 1e-12 && age < *bage))) return;
    s->work += 4;
    size_t ra = s->arow[A], rb = s->arow[B];
    double da = 0, db = 0; da += -1.0 * s->acoef[ua]; db += 1.0 * s->acoef[va]; db += -1.0 * s->acoef[ub]; da += 1.0 * s->acoef[vb];
    if (s->act[ra] + da - s->cst[ra] > MP_FEAS || s->act[rb] + db - s->cst[rb] > MP_FEAS) return;
    *bg = gain; *bage = age; *bk = k;
}
static int mp_swap_lift(MpS *s) {
    size_t nd = 0;
    if (s->sk_all) { for (size_t j = 0; j < s->nj; j++) s->jd[j] = 1; }
    else for (size_t i = 0; i < s->nrdl; i++) { size_t c = s->rdl[i]; if (s->rowjob[c] != SIZE_MAX) s->jd[s->rowjob[c]] = 1; else if (s->rowagt[c] != SIZE_MAX) s->ad[s->rowagt[c]] = 1; }
    for (size_t j = 0; j < s->nj; j++) if (s->jd[j]) {   // a touched job row: find its variable at 1 again
        size_t e = s->jrow[j]; s->work += s->cb[e + 1] - s->cb[e];
        for (size_t k = s->cb[e]; k < s->cb[e + 1]; k++) if (s->x[s->cv[k]] > 0.5) { s->one[j] = s->cv[k]; break; }
    }
    s->work += s->nj;
    for (size_t j = 0; j < s->nj; j++) { if (s->ad[s->agt_of[s->one[j]]]) s->jd[j] = 1; if (s->jd[j]) s->dl[nd++] = j; }
    for (size_t j = 0; j < s->nj; j++) {
        if (!(j & 63) && mp_past(s)) return 0;   // past the CPU deadline: the run is over
        if (s->sk_all || s->jd[j] || (s->bk[j] != SIZE_MAX && s->jd[s->bk[j]])) {
            s->bgain[j] = MP_OPT; s->bk[j] = SIZE_MAX; s->bage[j] = SIZE_MAX;
            for (size_t k = 0; k < s->nj; k++) mp_sk_try(s, j, k, &s->bgain[j], &s->bage[j], &s->bk[j]);
        } else for (size_t i = 0; i < nd; i++) mp_sk_try(s, j, s->dl[i], &s->bgain[j], &s->bage[j], &s->bk[j]);
    }
    double g = MP_OPT; size_t ga = SIZE_MAX, gj = SIZE_MAX;
    s->work += s->nj;
    for (size_t j = 0; j < s->nj; j++) { if (s->bk[j] == SIZE_MAX) continue;
        if (s->bgain[j] > g + 1e-12 || (gj != SIZE_MAX && fabs(s->bgain[j] - g) <= 1e-12 && s->bage[j] < ga)) { g = s->bgain[j]; ga = s->bage[j]; gj = j; } }
    for (size_t i = 0; i < s->nrdl; i++) s->rdirty[s->rdl[i]] = 0;
    s->nrdl = 0; s->sk_all = 0; memset(s->jd, 0, s->nj); memset(s->ad, 0, s->na);
    if (gj == SIZE_MAX) return 0;
    size_t k = s->bk[gj], ua = s->one[gj], ub = s->one[k];
    size_t va = s->jag[gj * s->na + s->agt_of[ub]], vb = s->jag[k * s->na + s->agt_of[ua]];
    mp_apply(s, ua, -1.0); mp_apply(s, va, 1.0); mp_apply(s, ub, -1.0); mp_apply(s, vb, 1.0);
    return 1;
}
// KICK: x to the best, activities recomputed, then three random exchanges of two jobs on different agents that keep
// both agents within capacity (up to 100 tries each)
static int mp_kick(MpS *s) {
    mp_bx(s); memcpy(s->x, s->bx, s->nv * sizeof *s->x); mp_refresh(s); s->work += s->cb[s->nc] + s->nv;
    for (size_t j = 0; j < s->nj; j++) { size_t e = s->jrow[j];
        for (size_t k = s->cb[e]; k < s->cb[e + 1]; k++) if (s->x[s->cv[k]] > 0.5) { s->one[j] = s->cv[k]; break; } }
    s->work += s->nj;
    int made = 0;
    for (int t = 0; t < 3; t++) for (int tries = 0; tries < 100; tries++) {
        size_t j = mp_below(&s->rng, s->nj - 1), k = mp_below(&s->rng, s->nj - 1); s->work += 4;
        size_t ua = s->one[j], ub = s->one[k], A = s->agt_of[ua], B = s->agt_of[ub];
        if (j == k || A == B) continue;
        size_t va = s->jag[j * s->na + B], vb = s->jag[k * s->na + A];
        size_t ra = s->arow[A], rb = s->arow[B];
        if (s->act[ra] - s->acoef[ua] + s->acoef[vb] - s->cst[ra] > MP_FEAS || s->act[rb] - s->acoef[ub] + s->acoef[va] - s->cst[rb] > MP_FEAS) continue;
        mp_apply(s, ua, -1.0); mp_apply(s, va, 1.0); mp_apply(s, ub, -1.0); mp_apply(s, vb, 1.0);
        s->one[j] = va; s->one[k] = vb; made++; break;
    }
    return made;
}

// The steered penalty (par[0] > 0), on assignment structure in place of a share 1 - par[5] of KICKs: a descent over shifts (a job to another
// agent) and exchanges (two jobs' agents) of cost plus lam times the excess load, from the best or a member of the
// infeasible pool after three random exchanges, or (a share par[3] of the starts from the pool) from the child of the
// best and the member, each job's agent from one of them at random; after each descent lam is multiplied by exp(par[4] (par[0] - 1)) if it
// ended within every capacity, by exp(par[4] par[0]) if not (at rest at a share par[0] of feasible ends). A result over a capacity
// enters the infeasible pool (par[1] members, by cost) and a share par[2] of them is repaired (the descent at 10 lam,
// then 100 lam). A result within every capacity becomes the state.
#define PK_COUNT 2   // counted work per move priced in the descent (two loads and two costs read)
static long pk_ex(const MpS *s, size_t i, long l) { long e = l - s->lcap[i]; return e > 0 ? e : 0; }
static void pk_descent(MpS *s, int *asg, int *load, double lam) {   // ends at the CPU deadline too
    const size_t nj = s->nj, na = s->na; const int *C = s->pc, *A = s->pw;
    for (int any = 1; any && !mp_past(s);) {
        any = 0;
        for (size_t j = 0; j < nj; j++) {   // shifts: j's best
            size_t a = asg[j]; double bd = -1e-9; size_t bb = SIZE_MAX;
            long ea0 = pk_ex(s, a, load[a]), ea1 = pk_ex(s, a, load[a] - A[j * na + a]);
            for (size_t b = 0; b < na; b++) { if (b == a) continue;
                double d = C[j * na + b] - C[j * na + a] + lam * (double)(ea1 - ea0 + pk_ex(s, b, load[b] + A[j * na + b]) - pk_ex(s, b, load[b]));
                if (d < bd) { bd = d; bb = b; } }
            s->work += PK_COUNT * na;
            if (bb != SIZE_MAX) { load[a] -= A[j * na + a]; load[bb] += A[j * na + bb]; asg[j] = (int)bb; any = 1; }
        }
        for (size_t j = 0; j < nj; j++) {   // exchanges: j's best partner
            if (!(j & 63) && mp_past(s)) return;
            size_t a = asg[j]; double bd = -1e-9; size_t bk = SIZE_MAX;
            for (size_t k = j + 1; k < nj; k++) { size_t b = asg[k]; if (b == a) continue;
                long la = load[a] - A[j * na + a] + A[k * na + a], lb = load[b] - A[k * na + b] + A[j * na + b];
                double d = C[j * na + b] + C[k * na + a] - C[j * na + a] - C[k * na + b]
                         + lam * (double)(pk_ex(s, a, la) + pk_ex(s, b, lb) - pk_ex(s, a, load[a]) - pk_ex(s, b, load[b]));
                if (d < bd) { bd = d; bk = k; } }
            s->work += PK_COUNT * (nj - j);
            if (bk != SIZE_MAX) { size_t b = asg[bk];
                load[a] += A[bk * na + a] - A[j * na + a]; load[b] += A[j * na + b] - A[bk * na + b]; asg[j] = (int)b; asg[bk] = (int)a; any = 1; }
        }
    }
}
static long pk_excess(const MpS *s, const int *load) { long e = 0; for (size_t i = 0; i < s->na; i++) e += pk_ex(s, i, load[i]); return e; }
static long pk_cost(const MpS *s, const int *asg) { long c = 0; for (size_t j = 0; j < s->nj; j++) c += s->pc[j * s->na + asg[j]]; return c; }
static void pk_loads(const MpS *s, const int *asg, int *load) { memset(load, 0, s->na * sizeof(int)); for (size_t j = 0; j < s->nj; j++) load[asg[j]] += s->pw[j * s->na + asg[j]]; }
static void pk_build(MpS *s) {
    size_t nj = s->nj, na = s->na, PI = s->par[1] > 0 ? (size_t)s->par[1] : 1;
    s->pc = malloc(nj * na * sizeof(int)); s->pw = malloc(nj * na * sizeof(int)); s->pa = malloc(nj * sizeof(int)); s->pl = malloc(na * sizeof(int));
    s->ip = malloc(PI * nj * sizeof(int)); s->ipv = malloc(PI * sizeof(double)); s->ipn = 0;
    double sc = 0, sw = 0;
    for (size_t j = 0; j < nj; j++) for (size_t i = 0; i < na; i++) { size_t v = s->jag[j * na + i];
        s->pc[j * na + i] = (int)s->cost[v]; s->pw[j * na + i] = (int)s->acoef[v]; sc += fabs(s->cost[v]); sw += s->acoef[v]; }
    s->lam = s->lam0 = sw > 0 && sc > 0 ? sc / sw : 1.0;
}
static int mp_pkick(MpS *s) {
    mp_bx(s);
    size_t nj = s->nj, na = s->na; int *asg = s->pa, *load = s->pl;
    int from = s->ipn && (mp_next(&s->rng) & 1u), cross = from && s->par[3] > 0 && (double)mp_next(&s->rng) / 4294967296.0 < s->par[3];
    const int *mem = from ? s->ip + (size_t)(mp_next(&s->rng) % (uint32_t)s->ipn) * nj : NULL;
    if (from && !cross) memcpy(asg, mem, nj * sizeof(int));
    else for (size_t j = 0; j < nj; j++) { size_t e = s->jrow[j];
        for (size_t k = s->cb[e]; k < s->cb[e + 1]; k++) if (s->bx[s->cv[k]] > 0.5) { asg[j] = (int)s->agt_of[s->cv[k]]; break; } }
    s->work += s->cb[s->nc] + nj;
    if (cross) for (size_t j = 0; j < nj; j++) { if (mp_next(&s->rng) & 1u) asg[j] = mem[j]; }   // the child: each job's agent from the best or the member
    else for (int t = 0; t < 3; t++) { size_t j = mp_below(&s->rng, nj - 1), k = mp_below(&s->rng, nj - 1); int x = asg[j]; asg[j] = asg[k]; asg[k] = x; }
    pk_loads(s, asg, load);
    pk_descent(s, asg, load, s->lam);
    long ex = pk_excess(s, load);
    s->lam *= exp(s->par[4] * (s->par[0] - (ex == 0)));   // steered: at rest when a share par[0] of the descents ends feasible
    if (s->lam > 1e4 * s->lam0) s->lam = 1e4 * s->lam0; else if (s->lam < 1e-3 * s->lam0) s->lam = 1e-3 * s->lam0;
    if (ex) {
        size_t PI = (size_t)s->par[1];
        if (PI) {   // the infeasible pool, by cost; a copy of a member is not taken
            double c = (double)pk_cost(s, asg); size_t worst = 0; int dup = 0;
            for (size_t p = 0; p < (size_t)s->ipn && !dup; p++) { if (s->ipv[p] > s->ipv[worst]) worst = p; dup = s->ipv[p] == c && !memcmp(s->ip + p * nj, asg, nj * sizeof(int)); }
            s->work += (size_t)s->ipn + nj;
            if (!dup && (size_t)s->ipn < PI) { memcpy(s->ip + (size_t)s->ipn * nj, asg, nj * sizeof(int)); s->ipv[s->ipn++] = c; }
            else if (!dup && c < s->ipv[worst]) { memcpy(s->ip + worst * nj, asg, nj * sizeof(int)); s->ipv[worst] = c; }
        }
        if ((double)mp_next(&s->rng) / 4294967296.0 >= s->par[2]) return 1;
        for (int r = 0; r < 2 && ex; r++) { pk_descent(s, asg, load, s->lam * (r ? 100.0 : 10.0)); ex = pk_excess(s, load); }
        if (ex) return 1;
    }
    for (size_t v = 0; v < s->nv; v++) s->x[v] = 0;
    for (size_t j = 0; j < nj; j++) s->x[s->jag[j * na + asg[j]]] = 1;
    mp_refresh(s); s->work += s->cb[s->nc] + s->nv;
    return 1;
}

// The same on packing structure (every row <= with nonnegative coefficients, every cost at most 0; par[0] > 0), in
// Local-MIP's place once feasible and the lifts find nothing: a descent over flips (one variable in or out) and swaps
// (one out, one in) of cost plus lam times the rows' summed excess, from the best or a member of the infeasible pool
// after three random flips, or from their child; lam, the pool and the repair as in mp_pkick. Rows 1 .. m of the kernel are the caller's.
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
    size_t PI = s->par[1] > 0 ? (size_t)s->par[1] : 1;
    if (s->par[9] > 0) { s->tb = malloc(s->nv * sizeof *s->tb); s->tbx = malloc(s->nv); }
    s->gx = malloc(s->nv); s->gact = calloc(s->nc, sizeof(double)); s->gp = malloc(PI * s->nv); s->ipv = malloc(PI * sizeof(double)); s->ipn = 0;
    double sw = 0;
    for (size_t q = s->cb[1]; q < s->cb[s->nc]; q++) sw += s->cc[q];
    sc /= (double)s->nv; sw /= (double)(s->cb[s->nc] - s->cb[1]);
    s->lam = s->lam0 = sw > 0 && sc > 0 ? sc / sw : 1.0;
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
static int mp_gkick(MpS *s) {
    mp_bx(s);
    size_t n = s->nv; unsigned char *xb = s->gx; double *act = s->gact;
    int from = s->ipn && (mp_next(&s->rng) & 1u), cross = from && s->par[3] > 0 && (double)mp_next(&s->rng) / 4294967296.0 < s->par[3];
    const unsigned char *mem = from ? s->gp + (size_t)(mp_next(&s->rng) % (uint32_t)s->ipn) * n : NULL;
    if (from && !cross) memcpy(xb, mem, n);
    else for (size_t v = 0; v < n; v++) xb[v] = s->bx[v] > 0.5;
    if (cross) for (size_t v = 0; v < n; v++) { if (mp_next(&s->rng) & 1u) xb[v] = mem[v]; }   // the child: each variable from the best or the member
    else for (int t = 0; t < 3; t++) { size_t v = mp_below(&s->rng, n - 1); xb[v] ^= 1; }
    pg_acts(s, xb, act);
    int tabu = s->par[9] > 0 && s->quad, over = tabu ? pg_tabu(s, xb, act, s->lam) : 0;
    if (!tabu) pg_descent(s, xb, act, s->lam);
    long ex = pg_excess_n(s, act);
    s->lam *= exp(s->par[4] * (s->par[0] - (tabu ? !over : ex == 0)));
    if (s->lam > 1e4 * s->lam0) s->lam = 1e4 * s->lam0; else if (s->lam < 1e-3 * s->lam0) s->lam = 1e-3 * s->lam0;
    if (ex) {
        size_t PI = (size_t)s->par[1];
        if (PI) {
            double c = 0; for (size_t v = 0; v < n; v++) c += (s->quad ? (s->c0[v] + s->gg[v]) / 2 : s->cost[v]) * xb[v];
            size_t worst = 0; int dup = 0;
            for (size_t p = 0; p < (size_t)s->ipn && !dup; p++) { if (s->ipv[p] > s->ipv[worst]) worst = p; dup = s->ipv[p] == c && !memcmp(s->gp + p * n, xb, n); }
            s->work += (size_t)s->ipn + n;
            if (!dup && (size_t)s->ipn < PI) { memcpy(s->gp + (size_t)s->ipn * n, xb, n); s->ipv[s->ipn++] = c; }
            else if (!dup && c < s->ipv[worst]) { memcpy(s->gp + worst * n, xb, n); s->ipv[worst] = c; }
        }
        if ((double)mp_next(&s->rng) / 4294967296.0 >= s->par[2]) return 1;
        for (int r = 0; r < 2 && ex; r++) { if (tabu) pg_tabu(s, xb, act, s->lam * (r ? 100.0 : 10.0)); else pg_descent(s, xb, act, s->lam * (r ? 100.0 : 10.0)); ex = pg_excess_n(s, act); }
        if (ex) return 1;
    }
    for (size_t v = 0; v < n; v++) s->x[v] = xb[v];
    mp_refresh(s); s->work += s->cb[s->nc] + n;
    return 1;
}

// ---- the pool dive: m agents, n jobs, costs c[i n + j], weights a[i n + j], capacities b[i]; its own count in work ----
typedef struct {
    int m, n, *c, *a, *b, cmax;
    double *dp, *r; int *w, *idx, *x; unsigned char *take;
    int ring_n; unsigned char *ring; long rcount;   // ring[(t % ring_n) m n + i n + j]: agent i's packing at iteration t
    uint64_t work, limit, itc;   // its count, the count at which its subgradients and repair stop, a subgradient iteration's count
} MpDv;
static double dv_knap(MpDv *D, int k, int cap) {   // the knapsack's DP over k items, capacity cap; the chosen items in x
    double *dp = D->dp; const double *r = D->r; const int *w = D->w;   // held here: a store through tk may alias D's fields
    for (int q = 0; q <= cap; q++) dp[q] = 0;
    for (int q = 0; q < k; q++) {
        unsigned char *tk = D->take + (size_t)q * (cap + 1); memset(tk, 0, cap + 1);
        const int wq = w[q]; const double rq = r[q];
        for (int cc = cap; cc >= wq; cc--) { double v = dp[cc - wq] + rq; if (v < dp[cc]) { dp[cc] = v; tk[cc] = 1; } }
    }
    double best = dp[cap]; int cc = cap;
    for (int q = k - 1; q >= 0; q--) { D->x[q] = D->take[(size_t)q * (cap + 1) + cc]; if (D->x[q]) cc -= w[q]; }
    D->work += (uint64_t)(k + 1) * (cap + 1) + k;
    return best;
}
// agent i's knapsack over the open jobs with prices pi: its value; the jobs it may take in idx[0..*kk), chosen where x = 1
static double dv_price(MpDv *D, int i, const double *pi, const unsigned char *open, int *kk) {
    int k = 0, n = D->n;
    for (int j = 0; j < n; j++) { if (!open[j]) continue; double rr = D->c[i * n + j] - pi[j];
        if (rr < 0 && D->a[i * n + j] <= D->b[i]) { D->r[k] = rr; D->w[k] = D->a[i * n + j]; D->idx[k++] = j; } }
    D->work += n;
    *kk = k; return dv_knap(D, k, D->b[i]);
}
// subgradient iterations over the open jobs and agents, at most maxit (0: none), Polyak's step toward U with lambda
// halved after 20 without a better bound; the best bound seen, pi left at its prices
static double dv_subgrad(MpDv *D, double *pi, const unsigned char *open, const unsigned char *aopen, double U, double lambda, long maxit) {
    int m = D->m, n = D->n;
    double *g = malloc(sizeof(double) * n), *bestpi = malloc(sizeof(double) * n), best = -INFINITY; int since = 0; long it = 0;
    memcpy(bestpi, pi, sizeof(double) * n);
    while ((maxit == 0 || it < maxit) && D->work < D->limit) {
        const uint64_t w0 = D->work;
        double L = 0; for (int j = 0; j < n; j++) { g[j] = 0; if (open[j]) { L += pi[j]; g[j] = 1; } }
        unsigned char *rr = D->ring_n ? D->ring + (size_t)(D->rcount % D->ring_n) * m * n : NULL; if (rr) memset(rr, 0, (size_t)m * n);
        D->work += 3 * (uint64_t)n + (rr ? (uint64_t)m * n : 0);
        for (int i = 0; i < m; i++) { if (!aopen[i]) continue; int k; L += dv_price(D, i, pi, open, &k); for (int q = 0; q < k; q++) if (D->x[q]) { g[D->idx[q]] -= 1; if (rr) rr[(size_t)i * n + D->idx[q]] = 1; } }
        if (rr) D->rcount++;
        it++; D->itc = D->work - w0;
        if (L > best + 1e-9) { best = L; since = 0; memcpy(bestpi, pi, sizeof(double) * n); } else if (++since >= 20) { lambda /= 2; since = 0; }
        double gg = 0; for (int j = 0; j < n; j++) gg += g[j] * g[j];
        if (gg == 0 || lambda < 1e-12) break;
        double t = lambda * (U - L) / gg; for (int j = 0; j < n; j++) if (open[j]) pi[j] += t * g[j];
    }
    memcpy(pi, bestpi, sizeof(double) * n); free(g); free(bestpi); return best;
}
// the pool: over the ring's last min(rcount, ring_n) iterations, each open agent's distinct packings with their counts;
// the packing (all of whose jobs are open) seen most often, ties to the lower reduced cost; bi = -1 if none
static void dv_pool(MpDv *D, const double *pi, const unsigned char *open, const unsigned char *aopen, int *bi, const unsigned char **pk) {
    int m = D->m, n = D->n;
    long R = D->rcount < D->ring_n ? D->rcount : D->ring_n; int bestc = 0; double bestrc = INFINITY; *bi = -1; *pk = NULL;
    unsigned long long *h = malloc(sizeof(unsigned long long) * (R + 1));
    for (int i = 0; i < m; i++) {
        if (!aopen[i]) continue;
        for (long t = 0; t < R; t++) { const unsigned char *p = D->ring + (size_t)t * m * n + (size_t)i * n; unsigned long long hh = 1469598103934665603ull;
            for (int j = 0; j < n; j++) { hh ^= p[j]; hh *= 1099511628211ull; } h[t] = hh; }
        D->work += (uint64_t)R * n;
        for (long t = 0; t < R; t++) {
            const unsigned char *p = D->ring + (size_t)t * m * n + (size_t)i * n;
            int first = 1, cnt = 0;
            for (long u = 0; u < R; u++) if (h[u] == h[t] && !memcmp(p, D->ring + (size_t)u * m * n + (size_t)i * n, n)) { if (u < t) { first = 0; break; } cnt++; }
            D->work += R;
            if (!first) continue;
            int ok = 1, any = 0; double rc = 0;
            for (int j = 0; j < n && ok; j++) if (p[j]) { any = 1; if (!open[j]) ok = 0; else rc += D->c[i * n + j] - pi[j]; }
            D->work += n;
            if (!ok || !any) continue;
            if (cnt > bestc || (cnt == bestc && rc < bestrc)) { bestc = cnt; bestrc = rc; *bi = i; *pk = p; }
        }
    }
    free(h);
}
// the dive; asg[j] = agent; returns the cost, *feas set
static long dv_dive(MpDv *D, const double *pi0, double U, int *asg, int *feas) {
    int m = D->m, n = D->n; const int *c = D->c, *a = D->a, *b = D->b;
    double *pi = malloc(sizeof(double) * n); memcpy(pi, pi0, sizeof(double) * n);
    unsigned char *open = malloc(n), *aopen = malloc(m); memset(open, 1, n); memset(aopen, 1, m);
    int *load = calloc(m, sizeof(int)); long fixedcost = 0;
    for (int j = 0; j < n; j++) asg[j] = -1;
    for (int step = 0; step < m; step++) {
        int bi = -1; double bv = INFINITY; const unsigned char *pk = NULL;
        dv_pool(D, pi, open, aopen, &bi, &pk);
        if (bi >= 0) {   // the pool's packing
            for (int j = 0; j < n; j++) if (pk[j]) { asg[j] = bi; open[j] = 0; load[bi] += a[bi * n + j]; fixedcost += c[bi * n + j]; }
            D->work += n;
        } else {   // none: the agent whose priced knapsack is lowest
            for (int i = 0; i < m; i++) { if (!aopen[i]) continue; int k; double v = dv_price(D, i, pi, open, &k); if (v < bv) { bv = v; bi = i; } }
            int k; dv_price(D, bi, pi, open, &k);
            for (int q = 0; q < k; q++) if (D->x[q]) { int j = D->idx[q]; asg[j] = bi; open[j] = 0; load[bi] += a[bi * n + j]; fixedcost += c[bi * n + j]; }
        }
        aopen[bi] = 0;
        if (step + 1 < m) {   // 50 iterations, or as many as the steps left share of the room at the last iteration's count
            long it = 50;
            if (D->itc && D->limit > D->work) { uint64_t per = (D->limit - D->work) / ((uint64_t)(m - 1 - step) * D->itc); if (per < 50) it = per < 1 ? 1 : (long)per; }
            D->ring_n = 50; D->rcount = 0; dv_subgrad(D, pi, open, aopen, U - fixedcost, 0.5, it);
        }
    }
    // the leftover jobs: the cheapest agent that fits, else the one it overflows least
    for (int j = 0; j < n; j++) if (asg[j] < 0) {
        int bi = -1; for (int i = 0; i < m; i++) if (load[i] + a[i * n + j] <= b[i] && (bi < 0 || c[i * n + j] < c[bi * n + j])) bi = i;
        if (bi < 0) for (int i = 0; i < m; i++) if (bi < 0 || load[i] + a[i * n + j] - b[i] < load[bi] + a[bi * n + j] - b[bi]) bi = i;
        asg[j] = bi; load[bi] += a[bi * n + j]; D->work += 2 * (uint64_t)m;
    }
    // the repair: while an agent is over capacity, the shift or exchange that most reduces the total overflow per unit
    // of added cost
    for (long pass = 0; pass < 10L * n && D->work < D->limit; pass++) {
        int over = 0; for (int i = 0; i < m; i++) if (load[i] > b[i]) over = 1;
        D->work += m;
        if (!over) break;
        double best = -INFINITY; int bj = -1, bt = -1, bl = -1;
        for (int j = 0; j < n; j++) { int i = asg[j]; D->work++; if (load[i] <= b[i]) continue;
            int ex_i = load[i] - b[i];
            for (int t = 0; t < m; t++) { if (t == i) continue;
                if (load[t] + a[t * n + j] <= b[t]) {   // a shift
                    int red = ex_i - (load[i] - a[i * n + j] > b[i] ? load[i] - a[i * n + j] - b[i] : 0);
                    double sc = red / (1.0 + fmax(0, c[t * n + j] - c[i * n + j]));
                    if (red > 0 && sc > best) { best = sc; bj = j; bt = t; bl = -1; }
                }
                for (int l = 0; l < n; l++) { if (asg[l] != t) continue;   // an exchange of j (on i) with l (on t)
                    int nt = load[t] - a[t * n + l] + a[t * n + j], ni = load[i] - a[i * n + j] + a[i * n + l];
                    if (nt > b[t]) continue;
                    int red = ex_i - (ni > b[i] ? ni - b[i] : 0); if (red <= 0) continue;
                    double dc = c[t * n + j] + c[i * n + l] - c[i * n + j] - c[t * n + l];
                    double sc = red / (1.0 + fmax(0, dc));
                    if (sc > best) { best = sc; bj = j; bt = t; bl = l; }
                }
                D->work += 1 + (uint64_t)n;
            }
        }
        if (bj < 0) break;
        int i = asg[bj];
        if (bl < 0) { load[i] -= a[i * n + bj]; load[bt] += a[bt * n + bj]; asg[bj] = bt; }
        else { load[i] += a[i * n + bl] - a[i * n + bj]; load[bt] += a[bt * n + bj] - a[bt * n + bl]; asg[bj] = bt; asg[bl] = i; }
    }
    *feas = 1; for (int i = 0; i < m; i++) if (load[i] > b[i]) *feas = 0;
    long cost = 0; for (int j = 0; j < n; j++) cost += c[asg[j] * n + j];
    D->work += m + (uint64_t)n;
    free(pi); free(open); free(aopen); free(load); return cost;
}
// one dive at U: prices from each job's second-lowest cost to the subgradient's end, then the dive; *bound the prices' best
static long dv_run(MpDv *D, double U, int *asg, int *feas, double *bound) {
    int m = D->m, n = D->n;
    double *pi = malloc(sizeof(double) * n);
    for (int j = 0; j < n; j++) { int lo = 1 << 30, lo2 = 1 << 30; for (int i = 0; i < m; i++) { int v = D->c[i * n + j]; if (v < lo) { lo2 = lo; lo = v; } else if (v < lo2) lo2 = v; } pi[j] = m > 1 ? lo2 : lo; }
    D->work += (uint64_t)m * n;
    unsigned char *open = malloc(n), *aopen = malloc(m); memset(open, 1, n); memset(aopen, 1, m);
    D->ring_n = 200; D->rcount = 0;
    const uint64_t lim = D->limit;   // the first subgradient: at most a third of the room, the rest the dive's
    if (lim > D->work) D->limit = D->work + (lim - D->work) / 3;
    *bound = dv_subgrad(D, pi, open, aopen, U, 2, 0);
    D->limit = lim;
    long cost = dv_dive(D, pi, U, asg, feas);
    free(pi); free(open); free(aopen);
    return cost;
}
// the dives at U_0 (1 + k 2e-4) from the best, each begun only if it ends, at the last one's count, before half of the
// run, and none past half; each fitted to the room left to half the run (the first subgradient a third of it, each dive
// step's iterations the steps left's share of the rest, the repair stopped there); the best replaces the state if lower
static void mp_dives(MpS *s) {
    mp_bx(s);
    size_t nj = s->nj, na = s->na;
    MpDv D; memset(&D, 0, sizeof D);
    D.m = (int)na; D.n = (int)nj; D.b = s->lcap;
    D.c = malloc(sizeof(int) * na * nj); D.a = malloc(sizeof(int) * na * nj);
    int *asg = malloc(sizeof(int) * nj), *bestasg = malloc(sizeof(int) * nj);
    for (size_t i = 0; i < na; i++) for (size_t j = 0; j < nj; j++) { size_t v = s->jag[j * na + i]; D.c[i * nj + j] = (int)s->cost[v]; D.a[i * nj + j] = (int)s->acoef[v]; }
    s->work += na * nj;
    for (size_t i = 0; i < na; i++) if (D.b[i] > D.cmax) D.cmax = D.b[i];
    D.dp = malloc(sizeof(double) * (D.cmax + 1)); D.r = malloc(sizeof(double) * nj); D.w = malloc(sizeof(int) * nj); D.idx = malloc(sizeof(int) * nj);
    D.x = malloc(sizeof(int) * nj); D.take = malloc(nj * (size_t)(D.cmax + 1)); D.ring = malloc((size_t)200 * na * nj);
    double U0 = s->best_obj; uint64_t last = 0, half = mp_end(s) / 2; long best = -1; int k;
    for (k = 0; k < 32; k++) {
        if (s->work >= half || (k > 0 && s->work + last > half)) break;
        int feas = 0; double bound = 0; double U = U0 * (1 + k * 2e-4);
        s->dk_at[k] = s->work; D.work = 0; D.limit = half - s->work;
        long cost = dv_run(&D, U, asg, &feas, &bound);
        last = D.work; s->work += D.work; s->dk_cnt[k] = D.work; s->dk_pt[k] = feas ? cost : -1;
        if (bound > s->lbest) s->lbest = bound;
        if (feas && (best < 0 || cost < best)) { best = cost; memcpy(bestasg, asg, nj * sizeof(int)); }
    }
    s->dk_n = k;
    double proof = ceil(s->lbest - 1e-6);   // the bound rounded up: the costs are integers on this structure
    if (proof > s->stop_at) s->stop_at = proof;
    if (best >= 0 && best < s->best_obj - MP_OPT) {
        for (size_t v = 0; v < s->nv; v++) s->x[v] = 0;
        for (size_t j = 0; j < nj; j++) s->x[s->jag[j * na + bestasg[j]]] = 1;
        mp_refresh(s); s->ndive = 1;
    }
    free(D.c); free(D.a); free(asg); free(bestasg); free(D.dp); free(D.r); free(D.w); free(D.idx); free(D.x); free(D.take); free(D.ring);
}
// one turn of Local-MIP's run_search loop; returns 0 when the search is over
// Hyperplane exploration (a quadratic objective of some coupling on packing structure of one row that holds every variable):
// IHEA's search (Chen and Hao, "An iterated 'hyperplane exploration' approach for the quadratic knapsack problem",
// Computers & Operations Research 77, 2017; an import of method) in Local-MIP's place. The start: a greedy randomized
// construction (each step one of the 20 densest items that fit, density its gain over its weight, rank r drawn with
// weight e^-r) and a descent (ADD and SWAP in turn, first improvement in random order). Each iteration: an item added at
// random to the local best (the hyperplane k + 1); the n_f densest selected items fixed (n_f = k_LB + (k - k_LB)(1 -
// 1 / (0.008 n)), k_LB the most of the heaviest items that fit); a tabu search over swaps of the free items among points
// of objective below the local best, least excess first, then lowest objective, the reverse elimination method's tabu
// pairs, ended 300 moves past its last feasible point; again from each better local best; then s = min(3, t) of the
// t = min(10, k - n_f) least dense selected items removed, banned for 1..s iterations, the construction and the descent
// from there the next local best. Each new best is the run's best. The tabu search keeps a dense row of couplings per
// free selected item (a swap replaces one), so a swap is priced in O(1).
typedef struct { unsigned char *x; double *g, f, W; size_t k; } HxS;   // a point, its field (cost plus couplings to the items at 1), objective, weight, size
typedef struct { double d; size_t v; } HxK;
struct MpHx {
    size_t n, kLB, it, *ban, *l0, *l1, n0, n1, *RL, nrl, *rcs, *inr, *tp, ntp, cap1; double *wt, cap, *row, *buf;
    HxS xp, xb, bk, y; unsigned char *fix, *tm; HxK *key;
};
#define HX_RCL 20
#define HX_RUN 300
static void hx_new(MpHx *H, HxS *a) { a->x = calloc(H->n, 1); a->g = malloc(H->n * sizeof(double)); }
static void hx_copy(MpS *s, HxS *d, const HxS *a) {
    memcpy(d->x, a->x, s->nv); memcpy(d->g, a->g, s->nv * sizeof(double)); d->f = a->f; d->W = a->W; d->k = a->k; s->work += s->nv;
}
static void hx_flip(MpS *s, HxS *a, size_t v) {
    double d = a->x[v] ? -1.0 : 1.0;
    a->f += d * a->g[v]; a->W += d * s->hx->wt[v]; a->x[v] ^= 1; if (d > 0) a->k++; else a->k--;
    for (size_t q = s->qb[v]; q < s->qb[v + 1]; q++) a->g[s->qc[q]] += d * s->qv[q];
    s->work += s->qb[v + 1] - s->qb[v] + 1;
}
static int hx_fits(const MpHx *H, const HxS *a, size_t v) { return a->W + H->wt[v] - H->cap <= MP_FEAS; }
static double hx_dens(const MpHx *H, const HxS *a, size_t v) { return -a->g[v] / H->wt[v]; }
static int hx_kcmp(const void *p, const void *q) {   // by density, highest first; ties by index
    const HxK *a = p, *b = q; return a->d != b->d ? (a->d < b->d) - (a->d > b->d) : (a->v > b->v) - (a->v < b->v);
}
static void hx_shuffle(MpS *s, size_t *l, size_t m) { for (size_t i = m; i > 1; i--) { size_t j = mp_below(&s->rng, i - 1), t = l[i - 1]; l[i - 1] = l[j]; l[j] = t; } }
static size_t hx_nfix(const MpHx *H, size_t k1) {
    double a = ((double)k1 - (double)H->kLB) * (1.0 - 1.0 / (0.008 * (double)H->n));
    size_t f = H->kLB + (a > 0 ? (size_t)a : 0);
    return f < k1 ? f : k1;
}
static size_t hx_sorted(MpS *s, const HxS *a) {   // the selected items by density, highest first, in key[]; their count
    MpHx *H = s->hx; size_t m = 0;
    for (size_t v = 0; v < H->n; v++) if (a->x[v]) { H->key[m].d = hx_dens(H, a, v); H->key[m++].v = v; }
    qsort(H->key, m, sizeof *H->key, hx_kcmp);
    s->work += H->n + m;
    return m;
}
static void hx_construct(MpS *s, HxS *a) {
    MpHx *H = s->hx; size_t top[HX_RCL]; double td[HX_RCL];
    while (!mp_late(s, 64)) {
        size_t m = 0;
        for (size_t v = 0; v < H->n; v++) {
            if (a->x[v] || H->ban[v] > H->it || !hx_fits(H, a, v)) continue;
            double d = hx_dens(H, a, v);
            if (m == HX_RCL && d <= td[HX_RCL - 1]) continue;
            size_t i = m < HX_RCL ? m++ : HX_RCL - 1;
            while (i > 0 && td[i - 1] < d) { top[i] = top[i - 1]; td[i] = td[i - 1]; i--; }
            top[i] = v; td[i] = d;
        }
        s->work += H->n;
        if (!m) return;
        double tot = 0, e = 1.0; for (size_t r = 0; r < m; r++) { e *= 0.36787944117144233; tot += e; }
        double u = (double)mp_next(&s->rng) / 4294967296.0 * tot; size_t r = 0; e = 1.0;
        for (; r + 1 < m; r++) { e *= 0.36787944117144233; if ((u -= e) <= 0) break; }
        hx_flip(s, a, top[r]);
    }
}
static void hx_descent(MpS *s, HxS *a) {
    MpHx *H = s->hx; int idle = 0, which = 0;
    while (idle < 2 && !mp_late(s, 16)) {
        int moved = 0; H->n0 = H->n1 = 0;
        for (size_t v = 0; v < H->n; v++) { if (a->x[v]) H->l1[H->n1++] = v; else H->l0[H->n0++] = v; }
        hx_shuffle(s, H->l0, H->n0); s->work += H->n;
        if (!which) {
            for (size_t p = 0; p < H->n0 && !moved; p++) { size_t i = H->l0[p];
                if (H->ban[i] <= H->it && hx_fits(H, a, i) && a->g[i] < -MP_OPT) { hx_flip(s, a, i); moved = 1; } }
        } else {
            hx_shuffle(s, H->l1, H->n1);
            for (size_t p = 0; p < H->n0 && !moved; p++) { size_t i = H->l0[p], j = SIZE_MAX;
                if (!(p & 31) && mp_past(s)) return;
                if (H->ban[i] > H->it) continue;
                for (size_t q = s->qb[i]; q < s->qb[i + 1]; q++) H->buf[s->qc[q]] = s->qv[q];
                for (size_t r = 0; r < H->n1; r++) { size_t u = H->l1[r];
                    if (a->W + H->wt[i] - H->wt[u] - H->cap > MP_FEAS) continue;
                    if (a->g[i] - a->g[u] - H->buf[u] < -MP_OPT) { j = u; s->work += r; break; } }
                for (size_t q = s->qb[i]; q < s->qb[i + 1]; q++) H->buf[s->qc[q]] = 0;
                s->work += 2 * (s->qb[i + 1] - s->qb[i]) + (j == SIZE_MAX ? H->n1 : 0);
                if (j != SIZE_MAX) { hx_flip(s, a, j); hx_flip(s, a, i); moved = 1; }
            }
        }
        idle = moved ? 0 : idle + 1; which ^= 1;
    }
}
static void hx_row(MpS *s, size_t slot, size_t v, double sc) {   // v's couplings into slot's row (sc 1), or out of it (sc 0)
    double *r = s->hx->row + slot * s->nv;
    for (size_t q = s->qb[v]; q < s->qb[v + 1]; q++) r[s->qc[q]] = sc * s->qv[q];
    s->work += s->qb[v + 1] - s->qb[v];
}
// the tabu search from xp over swaps of its free items (fix 0), below bk's objective; bk takes each feasible point below it
static void hx_tabu(MpS *s, HxS *a, HxS *bk) {
    MpHx *H = s->hx; size_t n = H->n; double fmin = bk->f;
    H->n0 = H->n1 = 0;
    for (size_t v = 0; v < n; v++) { if (!a->x[v]) H->l0[H->n0++] = v; else if (!H->fix[v]) H->l1[H->n1++] = v; }
    if (H->n1 > H->cap1) { H->cap1 = H->n1; H->row = realloc(H->row, H->n1 * n * sizeof(double)); }
    memset(H->row, 0, H->n1 * n * sizeof(double)); s->work += n + H->n1 * n;
    for (size_t r = 0; r < H->n1; r++) {
        if (!(r & 31) && mp_past(s)) return;
        hx_row(s, r, H->l1[r], 1.0);
    }
    H->nrl = 0; H->ntp = 0;
    while (!mp_late(s, 16)) {
        double vmin = HUGE_VAL, fb = HUGE_VAL; size_t bi = SIZE_MAX, bj = SIZE_MAX;
        for (size_t r = 0; r < H->n1; r++) {
            if (!(r & 31) && mp_past(s)) { s->work += r * H->n0; return; }
            size_t j = H->l1[r]; const double *rj = H->row + r * n; double base = a->f - a->g[j], wb = a->W - H->wt[j] - H->cap;
            for (size_t p = 0; p < H->n0; p++) {
                size_t i = H->l0[p]; double fr = base + a->g[i] - rj[i];
                if (fr >= fmin - MP_OPT) continue;
                double v = wb + H->wt[i]; if (v < MP_FEAS) v = 0;
                if (v > vmin || (v == vmin && fr >= fb)) continue;
                if (H->tm[i] && H->tm[j]) { int t = 0; for (size_t k = 0; k < H->ntp && !t; k++) t = (H->tp[2 * k] == i && H->tp[2 * k + 1] == j) || (H->tp[2 * k] == j && H->tp[2 * k + 1] == i);
                    if (t) continue; }
                vmin = v; fb = fr; bi = p; bj = r;
            }
        }
        s->work += H->n0 * H->n1 + 1;
        if (bi == SIZE_MAX) return;   // every swap tabu or not below the local best
        size_t i = H->l0[bi], j = H->l1[bj];
        hx_flip(s, a, j); hx_flip(s, a, i);
        H->l0[bi] = j; H->l1[bj] = i; hx_row(s, bj, j, 0.0); hx_row(s, bj, i, 1.0);
        for (size_t k = 0; k < 2 * H->ntp; k++) H->tm[H->tp[k]] = 0;
        H->ntp = 0;
        if (vmin == 0) { H->nrl = 0; fmin = a->f; hx_copy(s, bk, a); continue; }
        H->RL[H->nrl++] = i; H->RL[H->nrl++] = j;
        size_t nr = 0;   // the reverse elimination method: the residual cancellation sequence back along the running list
        for (size_t t = H->nrl; t-- > 0;) {
            size_t u = H->RL[t];
            if (H->inr[u] != SIZE_MAX) { size_t p = H->inr[u], last = H->rcs[--nr]; H->rcs[p] = last; H->inr[last] = p; H->inr[u] = SIZE_MAX; }
            else { H->inr[u] = nr; H->rcs[nr++] = u; }
            if (nr == 2) { H->tp[2 * H->ntp] = H->rcs[0]; H->tp[2 * H->ntp + 1] = H->rcs[1]; H->ntp++; H->tm[H->rcs[0]] = H->tm[H->rcs[1]] = 1; }
        }
        for (size_t k = 0; k < nr; k++) H->inr[H->rcs[k]] = SIZE_MAX;
        s->work += H->nrl;
        if (H->nrl >= HX_RUN) return;
    }
}
static int hx_best(MpS *s, const HxS *a) {   // a feasible point as the run's best when below it; 0 once the stop is reached
    if (s->found && a->f >= s->best_obj - MP_OPT) return 1;
    double f = 0;
    for (size_t v = 0; v < s->nv; v++) { s->bx[v] = a->x[v]; if (a->x[v]) f += (s->c0[v] + a->g[v]) / 2; }
    s->work += s->nv; s->bxl = 0; s->nbx = 0; s->found = 1; s->best_obj = f; s->last_improve = s->step;
    return f > s->stop_at;
}
// At a new best, exchange up to three items on each side of the density cutoff together. Even an exchange
// that preserves weight can have no improving first swap. Keep the chain and its perturbation on their own point.
#define HX_CORE 16
#define HX_SETS (HX_CORE + HX_CORE * (HX_CORE - 1) / 2 + HX_CORE * (HX_CORE - 1) * (HX_CORE - 2) / 6)
typedef struct { double w, f; int a[3]; } HxSet;
static int hx_repack(MpS *s, HxS *y) {
    MpHx *H = s->hx; size_t m = y->k;
    // The selected items are already sorted for the perturbation. Keep the densest unselected ones beside them.
    for (size_t v = 0; v < H->n; v++) if (!y->x[v]) H->key[m++] = (HxK){hx_dens(H, y, v), v};
    qsort(H->key + y->k, m - y->k, sizeof *H->key, hx_kcmp); s->work += m + m - y->k;
    enum { N = 2 * HX_CORE + 1 };   // index zero pads a single or pair to a triple
    size_t v[N]; double w[N] = {0}, f[N] = {0}, q[N][N] = {{0}};
    for (int i = 1; i < N; i++) {
        v[i] = H->key[y->k - HX_CORE + i - 1].v;
        int d = i <= HX_CORE ? -1 : 1;
        w[i] = d * H->wt[v[i]]; f[i] = d * y->g[v[i]];
    }
    for (int i = 1; i < N; i++) {
        for (int p = s->qb[v[i]]; p < s->qb[v[i] + 1]; p++) H->buf[s->qc[p]] = s->qv[p];
        for (int j = 1; j < N; j++) q[i][j] = H->buf[v[j]];
        for (int p = s->qb[v[i]]; p < s->qb[v[i] + 1]; p++) H->buf[s->qc[p]] = 0;
        s->work += 2 * (s->qb[v[i] + 1] - s->qb[v[i]]) + N;
    }
    HxSet sets[2][HX_SETS];
    for (int side = 0; side < 2; side++) {
        int n = 0, first = 1 + side * HX_CORE;
        for (int i = first; i < first + HX_CORE; i++)
            for (int j = 0; j < i; j = j ? j + 1 : first)
                for (int k = 0; !k || k < j; k = k ? k + 1 : first)
                    sets[side][n++] = (HxSet){w[i] + w[j] + w[k], f[i] + f[j] + f[k] + q[i][j] + q[i][k] + q[j][k], {i, j, k}};
        s->work += n;
    }
    // A pair flipped on the same side adds its coupling, one across sides subtracts it. The latter
    // corrections are nonnegative, so only check them for promising pairs of sets.
    double best = -MP_OPT, room = H->cap - y->W + MP_FEAS; HxSet *out = NULL, *in = NULL;
    for (HxSet *a = sets[0]; a < sets[0] + HX_SETS; a++) {
        if (s->work >= s->end || (!((a - sets[0]) & 31) && mp_past(s))) break;
        s->work += HX_SETS;
        for (HxSet *b = sets[1]; b < sets[1] + HX_SETS; b++) {
            double df = a->f + b->f;
            if (df >= best || a->w + b->w > room) continue;
            for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) df -= q[a->a[i]][b->a[j]];
            if (df < best) { best = df; out = a; in = b; }
        }
    }
    if (!out) return 1;
    for (int i = 0; i < 3; i++) if (out->a[i]) hx_flip(s, y, v[out->a[i]]);
    for (int i = 0; i < 3; i++) if (in->a[i]) hx_flip(s, y, v[in->a[i]]);
    return hx_best(s, y);
}
static void hx_build(MpS *s) {
    MpHx *H = s->hx = calloc(1, sizeof(MpHx)); size_t n = s->nv;
    H->n = n; H->cap = s->cst[1]; H->wt = malloc(n * sizeof(double));
    for (size_t q = s->cb[1]; q < s->cb[2]; q++) H->wt[s->cv[q]] = s->cc[q];
    double *ws = malloc(n * sizeof(double)); memcpy(ws, H->wt, n * sizeof(double)); qsort(ws, n, sizeof(double), mp_dcmp);
    double t = 0; for (size_t i = n; i-- > 0 && t + ws[i] - H->cap <= MP_FEAS;) { t += ws[i]; H->kLB++; }
    free(ws);
    hx_new(H, &H->xp); hx_new(H, &H->xb); hx_new(H, &H->bk); hx_new(H, &H->y);
    H->ban = calloc(n, sizeof(size_t)); H->l0 = malloc(n * sizeof(size_t)); H->l1 = malloc(n * sizeof(size_t));
    H->RL = malloc((HX_RUN + 2) * sizeof(size_t)); H->rcs = malloc((HX_RUN + 2) * sizeof(size_t)); H->tp = malloc((HX_RUN + 2) * sizeof(size_t));
    H->inr = malloc(n * sizeof(size_t)); for (size_t v = 0; v < n; v++) H->inr[v] = SIZE_MAX;
    H->buf = calloc(n, sizeof(double)); H->fix = calloc(n, 1); H->tm = calloc(n, 1); H->key = malloc(n * sizeof(HxK));
}
static void hx_free(MpS *s) {
    MpHx *H = s->hx; if (!H) return;
    HxS *p[] = {&H->xp, &H->xb, &H->bk, &H->y}; for (int i = 0; i < 4; i++) { free(p[i]->x); free(p[i]->g); }
    void *q[] = {H->wt, H->ban, H->l0, H->l1, H->RL, H->rcs, H->tp, H->inr, H->buf, H->fix, H->tm, H->key, H->row};
    for (size_t i = 0; i < sizeof q / sizeof *q; i++) free(q[i]);
    free(H);
}
static void hx_start(MpS *s) {   // the construction from zero and the descent: the first local best
    MpHx *H = s->hx; HxS *a = &H->xp;
    memset(a->x, 0, H->n); memcpy(a->g, s->c0, H->n * sizeof(double)); a->f = a->W = 0; a->k = 0; s->work += H->n;
    hx_construct(s, a); hx_descent(s, a); hx_copy(s, &H->xb, a);
    hx_best(s, a);
}
static int hx_iterate(MpS *s) {   // one iteration (cut at the deadline); 0 once the stop is reached
    MpHx *H = s->hx;
    for (;;) {
        size_t m = hx_sorted(s, &H->xp), nf = hx_nfix(H, m);
        memset(H->fix, 0, H->n); for (size_t r = 0; r < nf; r++) H->fix[H->key[r].v] = 1;
        s->work += H->n;
        hx_copy(s, &H->bk, &H->xb);
        hx_tabu(s, &H->xp, &H->bk);
        if (H->bk.f < H->xb.f - MP_OPT) {
            HxS t = H->xb; H->xb = H->bk; H->bk = t;
            if (!hx_best(s, &H->xb)) return 0;
            hx_copy(s, &H->xp, &H->xb);
            if (H->xp.k == H->n) break;
            size_t u = mp_below(&s->rng, H->n - H->xp.k - 1);
            for (size_t v = 0; v < H->n; v++) if (!H->xp.x[v] && !u--) { hx_flip(s, &H->xp, v); break; }
            s->work += H->n;
        } else break;
        if (s->late) return 1;
    }
    if (s->late) return 1;
    HxS *y = &H->y; hx_copy(s, y, &H->xb);   // the perturbation
    size_t m = hx_sorted(s, y), nf = hx_nfix(H, m), t = m - nf < 10 ? m - nf : 10;
    if (s->step == s->last_improve && m >= HX_CORE && H->n - m >= HX_CORE) {
        if (!hx_repack(s, y)) return 0;
        if (s->late) return 1;
        hx_copy(s, y, &H->xb);
    }
    if (t < 1) t = m < 1 ? m : 1;
    size_t sr = t < 3 ? t : 3, cur = H->it + 1;
    for (size_t r = 0; r < t; r++) H->l1[r] = H->key[m - 1 - r].v;   // the t least dense
    hx_shuffle(s, H->l1, t);
    for (size_t r = 0; r < sr; r++) { size_t v = H->l1[r]; hx_flip(s, y, v); H->ban[v] = cur + 1 + mp_below(&s->rng, sr - 1); }
    H->it = cur;
    hx_construct(s, y); hx_descent(s, y);
    HxS sw = H->xb; H->xb = *y; *y = sw;
    hx_copy(s, &H->xp, &H->xb);
    s->step++;
    return hx_best(s, &H->xb);
}

// The ejection chains (assignment structure, pfa_mip01_ec_new; an import of method): PREC, the path relinking with
// ejection chains of Yagiura, Ibaraki and Glover (EJOR 169, 2006), with the probe, subgradient phase, candidate lists
// and penalty control of their TSEC (INFORMS JoC 16, 2004), run on the walk's handle (pfa_mip01_ec, a share of each
// slice after the walk's, from the walk's first point on, else its dives or half the run): the two share the best (a point within capacity below it becomes the run's best, its row 0
// bound moved with it), the dives and the stop. A probe a slice cuts goes on at the next; one that takes more than
// 1 / EC_PROBE of the run (ec_end), or a reference set not full past 1 / EC_FILL of it,
// retires the chains for the run. Once a probe has seen a point within capacity (PREC's first feasible point; the walk's
// do not count), each job's second-lowest cost is its price while the reference set fills; once it is full, pricing
// phases at a new best of the run while the chains' work since the last phase is at least four times its own, a phase
// a slice cuts resumed at the next round before any probe. Its state:
//   - a point (every job at one agent, capacities free), priced at cost plus alpha_i times agent i's excess load;
//     alpha from the least-squares fit of Section 5 (projected Gauss-Seidel, all zero: 1e-3), after each probe raised
//     by 1 + 0.01 (1 + k / EC_RAMP) q_i / max q (q_i the excess over capacity, k the probes before it in a row that saw
//     none) when the probe saw no point within capacity, else
//     multiplied by 1 - 0.1 for agents within capacity (Case 1 / Case 2);
//   - Lagrangian prices v~ on the job rows: subgradient steps (from each job's second-lowest cost, step 2 halved
//     every 20 steps without a rise, at most 300 without one or step < 0.005) on the LP relaxation (each agent a
//     continuous knapsack) against the best's cost, made at each new best of the run until a call fails to raise
//     the bound; the candidate lists: agent i's jobs by c_ij - v~_j ascending (TSEC's jlist, read with its weight filter,
//     a block of EC_BLK positions passed whole when its lightest job does not fit);
//   - the probe: the shift descent (first improvement, jobs in random order, cyclically until a pass finds none), the
//     double shift (j0's agent i0; j1 from i0's list among jobs fitting j0's freed weight, up to max(m, log2 n) of
//     them not on i0: j1 -> i0 and j0 -> j1's agent or i*, i* j0's least priced other agent) and one long chain (from
//     a job, each next job the best-listed fitting one into the agent the last left, trial moves of j0 into the
//     agent the chain's last job left or i*, the first that lowers the price), cyclically until none moves;
//   - the reference set: 20 probed random points, the run's best kept in it (in place of the previous best); each
//     round relinks two members (the second's one job moved to a random agent with probability 1/2): from the first,
//     the move toward the second that prices lowest, step by step; the 10 lowest priced of the single moves and the
//     path's points from 2 steps on are probed in random order, each after a descent over the cyclic double shifts;
//     a probed point replaces the set's highest priced member (not the best) when priced no higher and new.
struct MpEc {
    int m, n, secmax, lc, rho, gam;
    const int *C, *A; const int *cap;           // job-major costs and weights (C[j m + i]), the capacities
    double *alpha, *vt, Lvt; int chksg; double sgub;
    int *jo, *jw, *sa; int jdirty;              // agent i's jobs by c_ij - vt_j (jo[i n + r]), their weights there; i's weights ascending
    int *bw, nb;                                // the least weight in each block of EC_BLK positions of agent i's list (bw[i nb + b])
    int *s; long *load; long cost; int nover, feas, seen, nfq;   // the probe's point; feas: a point within capacity seen in the probe;
                                                    // seen: in any probe; nfq: probes in a row that saw none
    int *perm, *Jp, *mark, markc, *Bo, *Bv, *chJ, *chF, *cand; unsigned char *inJ;
    int *R, Rn, incR; double incv; int *S, Sn; int *path; double *pv; int *pc; int *y;
    int *Bn; double *sgv, *sgs, *sgb, *kr;   // B(j)'s sizes; the subgradient's scratch
    double pbest; int *px;   // the best point within capacity seen while the reference set fills (kept aside), its cost
    int v0, sgrun, sgcnt;   // initial prices made, pricing in progress, iterations without a better bound
    double refined, mu; uint64_t pairw;   // incumbent last searched, price of capacity and total work on pairs
    double sgL, sgLb, sglam;   // current and best bounds, step multiplier
    int inp, kind, cycp, lg, ready;   // ready: ec_init made; a probe under way, of a random point (0) or of S (1), its cyclic double shifts still to make; log2 n
    uint64_t sgw, sgat, own, win, pw0; int retired;
    MpMT rng;   // the chains' own generator, so that the walk draws as it would alone   // the last pricing's work and the clock at its end; the chains' work before this
                                                      // slice, the clock at its start, their work at the probe's start; retired (ec_stop)
};
#define EC_S(e, j, i) ((size_t)(j) * (e)->m + (i))
#define EC_COUNT 2   // the chains' counted work per unit they tally, so that a nominal second of theirs is about one CPU second
#define EC_W(s, x) ((s)->work += EC_COUNT * (uint64_t)(x))
#define EC_FILL 5   // the chains retire once their work passes 1 / EC_FILL of the run before the reference set is full
#define EC_PROBE 10   // the chains retire once a probe takes more than 1 / EC_PROBE of the run (a first probe from a random
                     // point, before the candidate lists are priced, may take a few times a later one)
#define EC_SWEEPS 2000   // the penalty weights' fit: Gauss-Seidel sweeps at most (to a change of 1e-9 of the largest weight)
#define EC_BLK 16   // the candidate lists' blocks: a block none of whose jobs fits is passed whole
#define EC_RAMP 20   // > 0: Case 1's step grows by 1 / EC_RAMP of itself for each probe in a row with no point within capacity; 0: fixed
static inline double ec_pen(const MpEc *e, int i, long l) { long p = l - e->cap[i]; return p > 0 ? e->alpha[i] * (double)p : 0.0; }
static inline double ec_shift_at(const MpEc *e, int j, int fr, int to, long lf, long lt) {
    long af = e->A[EC_S(e, j, fr)], at = e->A[EC_S(e, j, to)];
    return (double)e->C[EC_S(e, j, to)] - e->C[EC_S(e, j, fr)] + ec_pen(e, fr, lf - af) - ec_pen(e, fr, lf)
         + ec_pen(e, to, lt + at) - ec_pen(e, to, lt);
}
static inline double ec_dshift(const MpEc *e, int j, int to) {
    int fr = e->s[j];
    return fr == to ? 0 : ec_shift_at(e, j, fr, to, e->load[fr], e->load[to]);
}
static inline void ec_addload(MpEc *e, int i, long d) { int o = e->load[i] > e->cap[i]; e->load[i] += d; e->nover += (e->load[i] > e->cap[i]) - o; }
static inline void ec_move(MpEc *e, int j, int to) {
    int fr = e->s[j]; if (fr == to) return;
    ec_addload(e, fr, -e->A[EC_S(e, j, fr)]); e->cost -= e->C[EC_S(e, j, fr)];
    e->s[j] = to; ec_addload(e, to, e->A[EC_S(e, j, to)]); e->cost += e->C[EC_S(e, j, to)];
}
static uint64_t ec_end(const MpS *s) {   // mp_end on a clock read now
    double now = s->cpu_end != 0 ? cpu_now() : 0;
    if (s->cpu_end == 0 || now <= s->cpu_start) return s->end;
    double e = (double)s->work * (s->cpu_end - s->cpu_start) / (now - s->cpu_start);
    return e < (double)s->end ? (uint64_t)e : s->end;
}
// the slice's end, the deadline, the stop, or the chains retired: a probe whose own work passes EC_PROBE of the run
// (ec_end) ends them for the rest of the run, its point dropped
static int ec_stop(MpS *s) {
    MpEc *e = s->ec;
    if (e->inp && e->own + (s->work - e->win) - e->pw0 > ec_end(s) / EC_PROBE) e->retired = 1;
    if (e->Rn < e->rho && e->own + (s->work - e->win) > ec_end(s) / EC_FILL) e->retired = 1;
    return e->retired || s->done || s->work >= s->until || mp_past(s);
}
static void ec_build(MpEc *e, const int *x) {   // the probe's point from an assignment
    memcpy(e->s, x, e->n * sizeof(int)); e->cost = 0; e->nover = 0;
    for (int i = 0; i < e->m; i++) e->load[i] = 0;
    for (int j = 0; j < e->n; j++) { e->load[x[j]] += e->A[EC_S(e, j, x[j])]; e->cost += e->C[EC_S(e, j, x[j])]; }
    for (int i = 0; i < e->m; i++) e->nover += e->load[i] > e->cap[i];
}
static double ec_pcost(MpEc *e, MpS *s, const int *x) {   // a member's price (the probe's point as scratch)
    long *ld = e->load; double t = 0;
    for (int i = 0; i < e->m; i++) ld[i] = 0;
    for (int j = 0; j < e->n; j++) { ld[x[j]] += e->A[EC_S(e, j, x[j])]; t += e->C[EC_S(e, j, x[j])]; }
    for (int i = 0; i < e->m; i++) t += ec_pen(e, i, ld[i]);
    EC_W(s, e->n + e->m);
    return t;
}
static void ec_shuffle(MpS *s, int *l, int k) { for (int i = k; i > 1; i--) { int j = (int)mp_below(&s->ec->rng, i - 1), t = l[i - 1]; l[i - 1] = l[j]; l[j] = t; } }
static int ec_kcmp(const void *p, const void *q) { double a = *(const double *)p, b = *(const double *)q; return (a > b) - (a < b); }
// the candidate lists: agent i's jobs by c_ij - vt_j ascending, ties by weight
static void ec_lists(MpEc *e, MpS *s) {
    int m = e->m, n = e->n; double *k = e->kr;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) { k[2 * j] = (double)e->C[EC_S(e, j, i)] - e->vt[j] + 1e-9 * e->A[EC_S(e, j, i)] / (1.0 + e->cap[i]); k[2 * j + 1] = j; }
        qsort(k, n, 2 * sizeof(double), ec_kcmp);
        for (int r = 0; r < n; r++) { int j = (int)k[2 * r + 1]; e->jo[(size_t)i * n + r] = j; e->jw[(size_t)i * n + r] = e->A[EC_S(e, j, i)]; }
        for (int b = 0; b < e->nb; b++) { int lo = INT_MAX, r1 = (b + 1) * EC_BLK < n ? (b + 1) * EC_BLK : n;
            for (int r = b * EC_BLK; r < r1; r++) if (e->jw[(size_t)i * n + r] < lo) lo = e->jw[(size_t)i * n + r];
            e->bw[(size_t)i * e->nb + b] = lo; }
    }
    EC_W(s, (uint64_t)m * n * (2 * (uint64_t)e->lg + 4)); e->jdirty = 0;
}
static int ec_kidx(const MpEc *e, int i, long av) {   // the jobs of weight at most av at agent i
    const int *v = e->sa + (size_t)i * e->n; int lo = 0, hi = e->n;
    while (lo < hi) { int md = (lo + hi) / 2; if (v[md] <= av) lo = md + 1; else hi = md; }
    return lo;
}
// the first position from r of agent i's list whose job weighs at most av there (n: none); a caller charges the
// position after the last one it uses, as many as a scan of every position reads
static inline int ec_next(const MpEc *e, int i, int r, long av) {
    const int *W = e->jw + (size_t)i * e->n, *bw = e->bw + (size_t)i * e->nb;
    while (r < e->n) {
        if (!(r & (EC_BLK - 1)) && bw[r / EC_BLK] > av) { r += EC_BLK; continue; }
        if (W[r] <= av) return r;
        r++;
    }
    return e->n;
}
static inline long ec_avail(const MpEc *e, int j) { int i = e->s[j]; long aj = e->A[EC_S(e, j, i)], p = e->load[i] - e->cap[i]; if (p < 0) p = 0; return aj > p ? aj - p : aj; }
// L(v) and its subgradient: per agent the continuous knapsack over the jobs of c_ij - v_j < 0
static double ec_lagr(MpEc *e, MpS *s, const double *v, double *g) {
    int m = e->m, n = e->n; double L = 0, *k = e->kr;
    for (int j = 0; j < n; j++) { L += v[j]; g[j] = 1.0; }
    for (int i = 0; i < m; i++) {
        int q = 0;
        for (int j = 0; j < n; j++) { double r = (double)e->C[EC_S(e, j, i)] - v[j]; if (r < 0) { k[2 * q] = r / e->A[EC_S(e, j, i)]; k[2 * q + 1] = j; q++; } }
        qsort(k, q, 2 * sizeof(double), ec_kcmp);
        double c = e->cap[i];
        for (int t = 0; t < q && c > 0; t++) { int j = (int)k[2 * t + 1]; double a = e->A[EC_S(e, j, i)], x = c / a < 1 ? c / a : 1;
            L += x * ((double)e->C[EC_S(e, j, i)] - v[j]); g[j] -= x; c -= x * a; }
        EC_W(s, (uint64_t)n * 4 + (uint64_t)q * (2 * (uint64_t)e->lg + 4));
    }
    return L;
}
static void ec_second(MpEc *e, double *v) {   // each job's second-lowest cost (its lowest with one agent)
    for (int j = 0; j < e->n; j++) {
        long m1 = LONG_MAX, m2 = LONG_MAX;
        for (int i = 0; i < e->m; i++) { long x = e->C[EC_S(e, j, i)]; if (x < m1) { m2 = m1; m1 = x; } else if (x < m2) m2 = x; }
        v[j] = (double)(m2 == LONG_MAX ? m1 : m2);
    }
}
// Keep the phase's upper bound and iterates across slices. No probe uses the scratch until pricing finishes.
static void ec_subgradient(MpEc *e, MpS *s) {
    int n = e->n; double *v = e->sgv, *g = e->sgs, *b = e->sgb;
    if (!e->sgrun) {
        e->sgrun = 1; e->sgub = s->best_obj; e->sgat = e->own + (s->work - e->win);
        if (!e->v0) ec_second(e, v); else memcpy(v, e->vt, n * sizeof(double));
        e->sgLb = e->sgL = ec_lagr(e, s, v, g); e->sglam = 2.0; e->sgcnt = 0;
        memcpy(b, v, n * sizeof(double));
    }
    for (;;) {
        if (ec_stop(s)) return;
        double nn = 0; for (int j = 0; j < n; j++) nn += g[j] * g[j];
        if (nn < 1e-12) break;
        double st = e->sglam * (e->sgub - e->sgL) / nn;
        for (int j = 0; j < n; j++) v[j] += st * g[j];
        e->sgL = ec_lagr(e, s, v, g);
        if (e->sgL > e->sgLb) { e->sgLb = e->sgL; memcpy(b, v, n * sizeof(double)); e->sgcnt = 0; } else e->sgcnt++;
        if (e->sgcnt > 0 && e->sgcnt % 20 == 0) e->sglam /= 2;
        if (e->sgcnt >= 300 || e->sglam < 0.005) break;
    }
    uint64_t cw = e->own + (s->work - e->win);
    e->sgrun = 0; e->sgw = cw - e->sgat; e->sgat = cw;
    double Lb = e->sgLb;
    if (Lb > e->Lvt) { memcpy(e->vt, b, n * sizeof(double)); e->v0 = 1; e->Lvt = Lb; e->jdirty = 1; } else e->chksg = 0;
    if (Lb > s->lbest) s->lbest = Lb;
    double proof = ceil(s->lbest - 1e-6); if (proof > s->stop_at) s->stop_at = proof;
}
// a point as the run's best (bx, row 0's bound); 0 once the stop is reached
static int ec_publish(MpEc *e, MpS *s, const int *x, long cost) {
    for (size_t v = 0; v < s->nv; v++) s->bx[v] = 0;
    for (int j = 0; j < e->n; j++) s->bx[s->jag[EC_S(e, j, x[j])]] = 1;
    EC_W(s, s->nv); s->bxl = 0; s->nbx = 0; s->found = 1;
    s->best_obj = (double)cost; s->cst[0] = s->best_obj - MP_OPT; s->breakthrough = s->act[0] <= s->cst[0];
    if (s->best_obj <= s->stop_at) { s->done = 1; return 0; }
    return 1;
}
// a point within capacity below the run's best: the run's best once the reference set is full; before, kept aside
// (pfa_mip01_best reads it) so that a probe's early point does not take the walk from its own; 0 once the stop is reached
static int ec_note(MpEc *e, MpS *s) {
    if (e->nover) return 1;
    e->feas = 1; e->seen = 1;
    if (s->found && (double)e->cost >= s->best_obj - MP_OPT) return 1;
    if (e->Rn == e->rho) return ec_publish(e, s, e->s, e->cost);
    if ((double)e->cost < e->pbest - MP_OPT) { e->pbest = (double)e->cost; memcpy(e->px, e->s, e->n * sizeof(int)); EC_W(s, e->n); }
    return 1;
}
static int ec_istar(MpEc *e, MpS *s, int j0) {   // j0's least c + alpha excess other agent
    int i0 = e->s[j0], bi = -1; double bv = HUGE_VAL;
    for (int i = 0; i < e->m; i++) { if (i == i0) continue; double v = (double)e->C[EC_S(e, j0, i)] + ec_pen(e, i, e->load[i] + e->A[EC_S(e, j0, i)]); if (v < bv) { bv = v; bi = i; } }
    EC_W(s, 2 * (uint64_t)e->m);
    return bi;
}
static int ec_shift_ls(MpEc *e, MpS *s) {
    int n = e->n, any = 0, idle = 0, p = 0;
    ec_shuffle(s, e->perm, n); EC_W(s, n);
    while (idle < n && !s->done) {
        int j = e->perm[p]; p = (p + 1) % n; int imp = 0;
        for (int i = 0; i < e->m; i++) { if (i == e->s[j]) continue;
            if (ec_dshift(e, j, i) < -1e-9) { ec_move(e, j, i); ec_note(e, s); imp = 1; any = 1; break; } }
        EC_W(s, 2 * (uint64_t)e->m);
        idle = imp ? 0 : idle + 1;
        if (!(p & 63) && ec_stop(s)) break;
    }
    return any;
}
static int ec_double_ls(MpEc *e, MpS *s, int cyc) {
    if (e->jdirty) ec_lists(e, s);
    int n = e->n, any = 0, idle = 0, p = 0;
    ec_shuffle(s, e->perm, n); EC_W(s, n);
    while (idle < n && !s->done) {
        int j0 = e->perm[p]; p = (p + 1) % n;
        int i0 = e->s[j0], is = cyc ? -1 : ec_istar(e, s, j0);
        long av = ec_avail(e, j0); int lim = ec_kidx(e, i0, av); if (lim > e->lc) lim = e->lc;
        const int *L = e->jo + (size_t)i0 * n;
        int got = 0, counter = 1, imp = 0, r = 0;
        while (got < lim && counter <= e->secmax && (r = ec_next(e, i0, r, av)) < n) {
            got++;
            int j1 = L[r++], i1 = e->s[j1];
            if (i1 == i0) continue;
            EC_W(s, 8);
            // Price both destinations at the loads after j1 moves, without applying that trial move.
            double d = ec_dshift(e, j1, i0);
            long l0 = e->load[i0] + e->A[EC_S(e, j1, i0)], l1 = e->load[i1] - e->A[EC_S(e, j1, i1)];
            if (d + ec_shift_at(e, j0, i0, i1, l0, l1) < -1e-9) { ec_move(e, j1, i0); ec_move(e, j0, i1); ec_note(e, s); imp = 1; break; }
            if (is >= 0 && is != i1 && d + ec_shift_at(e, j0, i0, is, l0, e->load[is]) < -1e-9) {
                ec_move(e, j1, i0); ec_move(e, j0, is); ec_note(e, s); imp = 1; break;
            }
            counter++;
        }
        s->work += r;
        if (imp) { idle = 0; any = 1; } else idle++;
        if (!(p & 31) && ec_stop(s)) break;
    }
    return any;
}
static int ec_long_chain(MpEc *e, MpS *s) {   // one long chain move that lowers the price, if any
    if (e->jdirty) ec_lists(e, s);
    int n = e->n, nJ = 0, nb = 0;
    for (int j = 0; j < n; j++) {   // J': jobs whose listed fitting jobs include one on another agent
        int i = e->s[j]; long av = ec_avail(e, j); int lim = ec_kidx(e, i, av); if (lim > e->lc) lim = e->lc;
        const int *L = e->jo + (size_t)i * n; e->inJ[j] = 0; int r = 0;
        for (int got = 0; got < lim && (r = ec_next(e, i, r, av)) < n; ) { got++; if (e->s[L[r++]] != i) { e->inJ[j] = 1; break; } }
        s->work += r;
        if (e->inJ[j]) e->Jp[nJ++] = j;
    }
    for (int j = 0; j < n; j++) e->Bo[j] = -1;
    for (int t = 0; t < nJ; t++) {   // B(j): the best listed fitting jobs of J' on another agent (ties all)
        int j = e->Jp[t], i = e->s[j]; long av = ec_avail(e, j); int lim = ec_kidx(e, i, av); if (lim > e->lc) lim = e->lc;
        const int *L = e->jo + (size_t)i * n; double bs = 0; int any = 0, r = 0;
        e->Bo[j] = nb;
        for (int got = 0; got < lim && (r = ec_next(e, i, r, av)) < n; ) { got++;
            int h = L[r++]; if (!e->inJ[h] || e->s[h] == i) continue;
            double rr = (double)e->C[EC_S(e, h, i)] - e->vt[h];
            if (!any) { bs = rr; any = 1; e->Bv[nb++] = h; } else if (rr == bs) e->Bv[nb++] = h; else break; }
        s->work += r;
        e->Bn[j] = nb - e->Bo[j];
    }
    ec_shuffle(s, e->Jp, nJ); EC_W(s, nJ);
    for (int t = 0; t < nJ; t++) {
        if (ec_stop(s)) return 0;
        int j0 = e->Jp[t], i0 = e->s[j0], is = ec_istar(e, s, j0), nch = 0;
        if (++e->markc == INT_MAX) { memset(e->mark, 0, n * sizeof(int)); e->markc = 1; }
        e->mark[j0] = e->markc;
        double acc = 0; int jl = j0, il = i0, ok = 0;
        for (;;) {
            int nc = 0;
            if (e->Bo[jl] >= 0) for (int q = 0; q < e->Bn[jl]; q++) { int h = e->Bv[e->Bo[jl] + q]; if (e->mark[h] != e->markc) e->cand[nc++] = h; }
            EC_W(s, 4 + nc);
            if (!nc) break;
            int jn = e->cand[nc == 1 ? 0 : (int)mp_below(&s->ec->rng, nc - 1)], from = e->s[jn];
            acc += ec_dshift(e, jn, il); ec_move(e, jn, il); e->chJ[nch] = jn; e->chF[nch++] = from; e->mark[jn] = e->markc;
            if (acc + ec_dshift(e, j0, from) < -1e-9) { ec_move(e, j0, from); ec_note(e, s); ok = 1; break; }
            if (is >= 0 && is != from && acc + ec_dshift(e, j0, is) < -1e-9) { ec_move(e, j0, is); ec_note(e, s); ok = 1; break; }
            jl = jn; il = from;
        }
        if (ok) return 1;
        for (int q = nch - 1; q >= 0; q--) ec_move(e, e->chJ[q], e->chF[q]);
        EC_W(s, 2 * (uint64_t)nch);
    }
    return 0;
}
static void ec_alpha0(MpEc *e, MpS *s) {   // TSEC's least-squares start of the penalty weights (Section 5)
    int m = e->m, n = e->n; double *K = calloc(m, sizeof(double)), *M = calloc((size_t)m * m, sizeof(double));
    double *G = calloc((size_t)m * m, sizeof(double)), *h = calloc(m, sizeof(double)), *al = e->alpha;
    for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) for (int i2 = 0; i2 < m; i2++) {
        if (i2 == i) continue;
        if ((double)e->A[EC_S(e, j, i2)] / e->cap[i2] < (double)e->A[EC_S(e, j, i)] / e->cap[i]) {
            K[i] += (double)(e->C[EC_S(e, j, i)] - e->C[EC_S(e, j, i2)]); M[(size_t)i * m + i] += e->A[EC_S(e, j, i)]; M[(size_t)i * m + i2] -= e->A[EC_S(e, j, i2)]; }
    }
    for (int p = 0; p < m; p++) {
        for (int q = 0; q < m; q++) { double t = 0; for (int r = 0; r < m; r++) t += M[(size_t)r * m + p] * M[(size_t)r * m + q]; G[(size_t)p * m + q] = t; }
        double t = 0; for (int r = 0; r < m; r++) t += M[(size_t)r * m + p] * K[r]; h[p] = t;
    }
    EC_W(s, (uint64_t)n * m * m + (uint64_t)m * m * m);
    for (int i = 0; i < m; i++) al[i] = 0;
    for (int it = 0; it < EC_SWEEPS && !mp_past(s); it++) {
        double ch = 0, top = 0;
        for (int p = 0; p < m; p++) { if (G[(size_t)p * m + p] <= 0) continue;
            double t = -h[p]; for (int q = 0; q < m; q++) if (q != p) t -= G[(size_t)p * m + q] * al[q];
            double nv = t / G[(size_t)p * m + p]; if (nv < 0) nv = 0; if (fabs(nv - al[p]) > ch) ch = fabs(nv - al[p]); al[p] = nv; if (nv > top) top = nv; }
        EC_W(s, (uint64_t)m * m);
        if (ch <= 1e-9 * top) break;
    }
    int z = 1; for (int i = 0; i < m; i++) if (al[i] > 0) z = 0;
    if (z) for (int i = 0; i < m; i++) al[i] = 1e-3;
    free(K); free(M); free(G); free(h);
}
static void ec_update_alpha(MpEc *e) {
    int inc = !e->feas, m = e->m; double mx = 0, *q = e->sgb;   // q: scratch of m
    for (int i = 0; i < m; i++) { long p = e->load[i] - e->cap[i]; if (p < 0) p = 0;
        q[i] = inc ? (double)p / e->cap[i] : (p == 0 ? -1.0 : 0.0); if (fabs(q[i]) > mx) mx = fabs(q[i]); }
    if (mx > 0) {
        double D = (inc ? 0.01 * (1.0 + (EC_RAMP > 0 ? (double)e->nfq / EC_RAMP : 0.0)) : 0.1) / mx, mn = HUGE_VAL;
        for (int i = 0; i < m; i++) if (e->cap[i] * e->alpha[i] > 0 && e->cap[i] * e->alpha[i] < mn) mn = e->cap[i] * e->alpha[i];
        for (int i = 0; i < m; i++) {
            if (e->alpha[i] > 0) e->alpha[i] *= 1.0 + D * q[i];
            else if (mn < HUGE_VAL) { double a = D * q[i] * mn / e->cap[i]; e->alpha[i] = a > 0 ? a : 0; }
        }
    }
    e->nfq = inc ? e->nfq + 1 : 0;
    e->feas = 0;
}
// the probe from its point as it stands (resumed where a slice cut it): 1 once it ends (the weights then updated), 0 cut
static int ec_probe(MpEc *e, MpS *s) {
    if (e->cycp) { while (ec_double_ls(e, s, 1)) if (ec_stop(s)) return 0;
        if (ec_stop(s)) return 0;
        e->cycp = 0; }
    for (;;) {
        int a1 = ec_shift_ls(e, s); if (ec_stop(s)) return 0;
        int a2 = ec_double_ls(e, s, 0); if (ec_stop(s)) return 0;
        int a3 = ec_long_chain(e, s); if (ec_stop(s)) return 0;
        if (!(a1 || a2 || a3)) break;
    }
    ec_update_alpha(e);
    return 1;
}
static void ec_incumbent(MpEc *e, MpS *s) {   // the run's best kept in the reference set, in place of the previous best
    if (!s->found || s->best_obj == e->incv) return;
    mp_bx(s); int n = e->n, *y = e->y;
    for (int j = 0; j < n; j++) { size_t ee = s->jrow[j];
        for (size_t k = s->cb[ee]; k < s->cb[ee + 1]; k++) if (s->bx[s->cv[k]] > 0.5) { y[j] = (int)s->agt_of[s->cv[k]]; break; } }
    EC_W(s, s->cb[s->nc]); e->incv = s->best_obj;
    if (e->incR >= 0) { memcpy(e->R + (size_t)e->incR * n, y, n * sizeof(int)); return; }
    for (int r = 0; r < e->Rn; r++) if (!memcmp(e->R + (size_t)r * n, y, n * sizeof(int))) { e->incR = r; return; }
    if (e->Rn < e->rho) { memcpy(e->R + (size_t)e->Rn * n, y, n * sizeof(int)); e->incR = e->Rn++; return; }
    int w = 0; double wp = -HUGE_VAL;
    for (int r = 0; r < e->Rn; r++) { double p = ec_pcost(e, s, e->R + (size_t)r * n); if (p > wp) { wp = p; w = r; } }
    memcpy(e->R + (size_t)w * n, y, n * sizeof(int)); e->incR = w;
}
static void ec_relink(MpEc *e, MpS *s) {   // S from two members of the reference set
    int n = e->n, m = e->m, ia = (int)mp_below(&s->ec->rng, e->Rn - 1), ib = (int)mp_below(&s->ec->rng, e->Rn - 2); if (ib >= ia) ib++;
    const int *A0 = e->R + (size_t)ia * n; int *B = e->y; memcpy(B, e->R + (size_t)ib * n, n * sizeof(int));
    if (mp_next(&s->ec->rng) & 1u) { int j = (int)mp_below(&s->ec->rng, n - 1), i = (int)mp_below(&s->ec->rng, m - 2); if (i >= B[j]) i++; B[j] = i; }
    ec_build(e, A0); int d = 0; for (int j = 0; j < n; j++) d += e->s[j] != B[j];
    EC_W(s, 3 * (uint64_t)n);
    if (d < 1) return;
    double p0 = 0; for (int i = 0; i < m; i++) p0 += ec_pen(e, i, e->load[i]); p0 += (double)e->cost;
    int np = 0;   // the pool: single moves (code j >= 0) and path prefixes (code -k)
    for (int j = 0; j < n; j++) if (e->s[j] != B[j]) { e->pv[np] = p0 + ec_dshift(e, j, B[j]); e->pc[np++] = j; }
    double pk = p0;
    for (int k = 1; k < d; k++) {
        double bd = HUGE_VAL; int bj = -1;
        for (int j = 0; j < n; j++) if (e->s[j] != B[j]) { double dd = ec_dshift(e, j, B[j]); if (dd < bd) { bd = dd; bj = j; } }
        EC_W(s, 2 * (uint64_t)n);
        ec_move(e, bj, B[bj]); e->path[k - 1] = bj; pk += bd;
        if (k >= 2) { e->pv[np] = pk; e->pc[np++] = -k; }
        if (!(k & 15) && mp_past(s)) return;
    }
    int g = np < e->gam ? np : e->gam;
    for (int t = 0; t < g; t++) {   // the g lowest priced, each into S
        int b = t; for (int u = t + 1; u < np; u++) if (e->pv[u] < e->pv[b]) b = u;
        double tv = e->pv[t]; e->pv[t] = e->pv[b]; e->pv[b] = tv; int tc = e->pc[t]; e->pc[t] = e->pc[b]; e->pc[b] = tc;
        int *z = e->S + (size_t)e->Sn * n; memcpy(z, A0, n * sizeof(int));
        if (e->pc[t] >= 0) z[e->pc[t]] = B[e->pc[t]]; else for (int k = 0; k < -e->pc[t]; k++) z[e->path[k]] = B[e->path[k]];
        e->Sn++;
    }
    EC_W(s, (uint64_t)g * (np + n));
}
// Redistribute a pair of agents' jobs together. At a common price for capacity each job has a
// cheaper side. Flipping a subset from those sides adds the sum of its nonnegative reduced costs
// to the pair's lower bound. Only the integer cost and the two loads decide acceptance.
typedef struct { double price; long dc; int j, da, db; } EcFlip;
typedef struct {
    EcFlip *f; int n, nodes, path[64], take[64], nt;
    long best;
} EcPair;
static int ec_by_price(const void *p, const void *q) {
    const EcFlip *a = p, *b = q;
    return a->price == b->price ? a->j - b->j : (a->price < b->price ? -1 : 1);
}
static void ec_subset(EcPair *d, int k, int depth, long a, long b, long dc, double bound) {
    d->nodes++;
    if (a <= 0 && b <= 0 && dc < d->best) {
        d->best = dc; d->nt = depth; memcpy(d->take, d->path, depth * sizeof(int));
    }
    if (depth == 64) return;
    for (; k < d->n; k++) {
        const EcFlip *f = d->f + k;
        if (bound + f->price > d->best - 1 + 1e-6 || d->nodes >= 30000) break;
        d->path[depth] = k;
        ec_subset(d, k + 1, depth + 1, a + f->da, b + f->db, dc + f->dc, bound + f->price);
    }
}
// Price the sum of the capacities by bisection. This works even if the probes retired before pricing.
static double ec_capacity(MpEc *e, MpS *s, uint64_t limit) {
    long cap = 0; int m = e->m;
    for (int i = 0; i < m; i++) cap += e->cap[i];
    double lo = 0, hi = HUGE_VAL, mu = 1;
    for (int t = 0; t < 64 && s->work + 4 * s->nv <= limit && !mp_past(s); t++) {
        long load = 0;
        for (int j = 0; j < e->n; j++) {
            double best = HUGE_VAL; int w = 0;
            for (int i = 0; i < m; i++) {
                size_t v = EC_S(e, j, i); double p = e->C[v] + mu * e->A[v];
                if (p < best) { best = p; w = e->A[v]; }
            }
            load += w;
        }
        EC_W(s, 2 * (uint64_t)e->n * m);
        if (load > cap) lo = mu; else hi = mu;
        mu = hi == HUGE_VAL ? 2 * mu : (lo + hi) / 2;
        if (hi - lo < 1e-8) break;
    }
    return mu;
}
// Once the walk and the chains have had most of the run, search their best even if the chains have
// retired. Use separate scratch so a suspended probe or pricing phase can still resume.
static void ec_refine(MpEc *e, MpS *s) {
    double best = fmin(e->pbest, s->best_obj);
    if ((!s->found && e->pbest == HUGE_VAL) || (e->pairw && best >= e->refined)) return;
    uint64_t w0 = s->work, end = ec_end(s);
    if (w0 < end - end / 10 || w0 >= end || e->pairw >= end / 20) return;
    uint64_t room = end / 20 - e->pairw;
    if (room > end - w0) room = end - w0;
    if (room < 2 * s->nv) return;
    int n = e->n, m = e->m, *x = e->y;
    if (best == e->pbest) memcpy(x, e->px, n * sizeof(int));
    else {
        mp_bx(s);
        for (int j = 0; j < n; j++) for (int i = 0; i < m; i++)
            if (s->bx[s->jag[EC_S(e, j, i)]] > 0.5) { x[j] = i; break; }
    }
    EC_W(s, s->nv);
    if (!e->mu) e->mu = ec_capacity(e, s, w0 + room);
    double mu = e->mu;
    EcFlip *f = malloc(n * sizeof *f);
    long cost = (long)best;
    for (;;) {
        long old = cost;
        for (int i = 0; i < m; i++) for (int h = i + 1; h < m; h++) {
            if (s->work - w0 >= room || mp_past(s)) goto done;
            EcPair d = {.f = f};
            long a = -e->cap[i], b = -e->cap[h], dc = 0;
            for (int j = 0; j < n; j++) {
                if (x[j] != i && x[j] != h) continue;
                size_t u = EC_S(e, j, i), v = EC_S(e, j, h);
                long c = (long)e->C[v] - e->C[u];
                int p = e->A[u], q = e->A[v];
                double r = c + mu * (q - p);
                int side = r == 0 ? x[j] : (r > 0 ? i : h);
                if (side == i) a += p; else b += q;
                if (side != x[j]) dc += side == i ? -c : c;
                int sign = side == i ? 1 : -1;
                f[d.n++] = (EcFlip){fabs(r), sign * c, j, -sign * p, sign * q};
            }
            EC_W(s, n + 8 * (uint64_t)d.n);
            double bound = dc + mu * (a + b);
            if (bound > -1 + 1e-6) continue;
            qsort(f, d.n, sizeof *f, ec_by_price);
            ec_subset(&d, 0, 0, a, b, dc, bound);
            EC_W(s, (uint64_t)d.n * e->lg + 8 * (uint64_t)d.nodes);
            if (d.best < 0) {
                for (int t = 0; t < d.n; t++) x[f[t].j] = f[t].da < 0 ? i : h;
                for (int t = 0; t < d.nt; t++) { int j = f[d.take[t]].j; x[j] = x[j] == i ? h : i; }
                cost += d.best;
                if (cost <= s->stop_at) goto done;
            }
        }
        if (cost == old) break;
    }
done:
    free(f);
    if (cost < s->best_obj) ec_publish(e, s, x, cost);
    e->pairw += s->work - w0;
    e->refined = s->best_obj;
}
// one round: the prices at a new best of the run; a probe of a random point while the reference set fills, else of a
// point of S (relinked when empty); a probe a slice cuts goes on at the next
static void ec_iterate(MpS *s) {
    MpEc *e = s->ec; int n = e->n;
    if (!e->inp) {
        uint64_t cw = e->own + (s->work - e->win);   // the chains' own work
        if (e->seen && e->Rn < e->rho && !e->v0) {   // while the set fills: each job's second-lowest cost as its price
            ec_second(e, e->vt); EC_W(s, (uint64_t)n * e->m); e->v0 = 1; e->jdirty = 1; }
        if (e->sgrun || (e->seen && e->chksg && e->Rn == e->rho && s->best_obj < e->sgub && cw - e->sgat >= 4 * e->sgw)) {   // at most a fifth of the chains' work on prices
            ec_subgradient(e, s);
            if (e->sgrun) return;
            if (s->best_obj <= s->stop_at) { s->done = 1; return; } }
        if (e->Rn < e->rho) {
            int *x = e->y;
            for (int j = 0; j < n; j++) x[j] = (int)mp_below(&s->ec->rng, e->m - 1);
            EC_W(s, n); ec_build(e, x); e->kind = 0; e->cycp = 0;
        } else {
            ec_incumbent(e, s);
            if (!e->Sn) { ec_relink(e, s); if (!e->Sn) return; }
            int pick = (int)mp_below(&s->ec->rng, e->Sn - 1);
            ec_build(e, e->S + (size_t)pick * n);
            if (pick != e->Sn - 1) memcpy(e->S + (size_t)pick * n, e->S + (size_t)(e->Sn - 1) * n, n * sizeof(int));
            e->Sn--; e->kind = 1; e->cycp = 1;
        }
        e->inp = 1; e->feas = 0; e->pw0 = e->own + (s->work - e->win);
        if (!ec_note(e, s)) return;
    }
    if (!ec_probe(e, s)) return;
    e->inp = 0;
    if (e->kind == 0) {
        memcpy(e->R + (size_t)e->Rn * n, e->s, n * sizeof(int)); e->Rn++;
        if (e->Rn == e->rho) {   // the set full: the point kept aside becomes the run's best when below it
            if (e->pbest < s->best_obj - MP_OPT && !ec_publish(e, s, e->px, (long)e->pbest)) return;
            ec_incumbent(e, s);
        }
        return;
    }
    double pl = (double)e->cost; for (int i = 0; i < e->m; i++) pl += ec_pen(e, i, e->load[i]);
    int *keep = e->path; memcpy(keep, e->s, n * sizeof(int));   // ec_incumbent and ec_pcost use the probe's point as scratch
    ec_incumbent(e, s);
    int w = -1, differs = 1; double wp = -HUGE_VAL;
    for (int r = 0; r < e->Rn; r++) { if (!memcmp(e->R + (size_t)r * n, keep, n * sizeof(int))) differs = 0; if (r == e->incR) continue;
        double p = ec_pcost(e, s, e->R + (size_t)r * n); if (p > wp) { wp = p; w = r; } }
    EC_W(s, (uint64_t)e->Rn * n);
    if (w >= 0 && pl <= wp && differs) memcpy(e->R + (size_t)w * n, keep, n * sizeof(int));
}
static void ec_free(MpS *s) {
    MpEc *e = s->ec; if (!e) return;
    void *p[] = {e->alpha, e->vt, e->jo, e->jw, e->sa, e->s, e->load, e->perm, e->Jp, e->mark, e->Bo, e->Bv, e->chJ, e->chF, e->cand, e->inJ,
                 e->R, e->S, e->path, e->pv, e->pc, e->y, e->Bn, e->sgv, e->sgs, e->sgb, e->kr, e->px, e->bw};
    for (size_t i = 0; i < sizeof p / sizeof *p; i++) free(p[i]);
    free(e); s->ec = NULL;
}

// past a tenth of the run by the walk's own work (the chains' left out), the end projected by mp_end's rule on it
static int mp_walk_tenth(const MpS *s) {
    uint64_t w = s->work - (s->ec ? s->ec->own : 0), end = s->end;
    if (s->cpu_end != 0 && s->now > s->cpu_start) { double e = (double)w * (s->cpu_end - s->cpu_start) / (s->now - s->cpu_start); if (e < (double)end) end = (uint64_t)e; }
    return w >= end / 10;
}
static int mp_iterate(MpS *s) {
    s->work++;   // a turn is counted, so a slice always ends
    if (s->hx) return hx_iterate(s);
    // Local-MIP's stall, 1e6 steps; with a feasible point known, par[6] times the steps the last restart took to its last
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
        if (s->pack && mp_gkick(s)) { s->step++; return 1; }
        if (s->scope) {
            if (mp_swap_lift(s)) { s->step++; return 1; }
            if (!s->dk_done && mp_walk_tenth(s)) {   // the dives, at the first descent's end past a tenth of the run
                s->dk_done = 1; mp_dives(s);
                if (s->best_obj <= s->stop_at) return 0;
                if (s->ndive) { s->step++; return 1; }
            }
            if (s->par[0] > 0 && (s->par[5] <= 0 || (double)mp_next(&s->rng) / 4294967296.0 >= s->par[5]) ? mp_pkick(s) : mp_kick(s)) { s->step++; return 1; }
        }
    }
    mp_explore(s);
    mp_apply(s, s->best_var, s->best_delta); if (s->best_carry) mp_carry_apply(s, s->best_var);
    mp_follow(s, s->best_var);
    s->keep_feas = 0; s->step++;
    return 1;
}

// The return type depends on the original coefficients: fractional terms can sum to integral couplings.
int pfa_mip01_whole(int64_t nz, const double *q) {
    int whole = 1;
    for (int64_t k = 0; k < nz; k++) {
        if (!isfinite(q[k])) return -1;
        whole &= q[k] == floor(q[k]);
    }
    return whole;
}

// Shared by all lanes: exact activity arithmetic, nonpositive couplings, and the magnitude used by both penalties.
void pfa_mip01_stats(int n, const double *cost, int nz, const double *qv, double *stats) {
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

// The model: n binary variables, m rows (row r's terms rb[r]..rb[r+1) of rc (variables, increasing) and rv
// (coefficients, none 0), sense[r] 0 for <=, 1 for >=, 2 for =, right-hand side rhs[r]), cost[n]; at least two terms a
// row (anneal.py checks it all). par: the steered penalty's target share (0: off), infeasible pool, repaired share,
// crossover share, rate (mp_pkick, mp_gkick), the share of KICKs kept, the stall, the ejections, the dependent variables'
// row limit, the tabu walk, the carry's cap. lo, up: the
// variables' bounds (+-inf allowed; 0-1 everywhere: the 0-1 program). quad: a quadratic objective, cost x + x P x / 2, P's row v
// qb[v]..qb[v+1) of qc (variables) and qv (couplings), symmetric, no diagonal (0-1 variables only). scope: the assignment moves on (anneal.py's scope test held). end: the run's count,
// whose tenth and half bound the dives (under a deadline, mp_end: the count the clock's rate reaches by it, when less). stop_at: the run stops when its best is at or below it (-inf: never, until a
// bound is proven).
void *pfa_mip01_new(int n, int m, const int *rb, const int *rc, const double *rv, const int *sense, const double *rhs,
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
    size_t k = 0, c = 0;   // the rows as Local-MIP prepares them: the objective, the rows (>= negated), the equalities' copies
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
    s->exact = 1;   // can_use_exact_double_activity: integral coefficients, every row's bound under 2^53
    for (c = 0; c < nc && s->exact; c++) { double sb = 0; for (size_t q = s->cb[c]; q < s->cb[c + 1]; q++) { double co = s->cc[q]; if (co != floor(co) || fabs(co) >= 9007199254740992.0) { s->exact = 0; break; } sb += fabs(co); } if (sb > 9007199254740991.0) s->exact = 0; }
    if (quad) {   // the couplings; row 0's terms are the field, at the zero start the costs
        s->quad = 1; s->qb = qb; s->qc = qc; s->qv = qv;
        s->c0 = malloc(n * sizeof(double)); s->gg = malloc(n * sizeof(double)); memcpy(s->c0, s->cost, n * sizeof(double));
        s->exact &= stats[0] != 0;
    }
    s->eqrel = calloc(nc, 1); s->eqrow_of = calloc(n, sizeof(size_t));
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
    s->scope = scope; s->end = end; s->stop_at = stop_at; s->lbest = -INFINITY;
    if (scope) mp_sk_build(s);
    if (scope && s->par[0] > 0) pk_build(s);
    double mag = quad ? stats[2] : 0;
    if (!scope && !quad) for (size_t q = 0; q < nobj; q++) mag += fabs(s->cc[q]);
    if (!scope && nobj) s->omag = mag / (double)nobj;
    if (!scope && s->par[0] > 0) {   // packing structure: every row <=, every coefficient at least 0, every cost at most 0
        s->pack = !s->gen; for (int r = 0; r < m; r++) s->pack &= sense[r] == 0;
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
    s->opv = malloc((4 * nz + nobj + 16) * sizeof(size_t)); s->opd = malloc((4 * nz + nobj + 16) * sizeof(double));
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
// the zero start (Local-MIP's init_state): every variable 0, the objective's bound +inf; the clock after it
// With the steered penalty on assignment structure, the start is instead each job at its cheapest agent, descended
// under the penalty at lam, 10 lam, ... (at most 8 times) until within every capacity; the zero start if never.
// With a quadratic objective on packing structure, the greedy by gain per unit of weight (Gallo, Hammer and Simeone's) is
// built aside: from zero, each step the variable that fits every row and lowers the objective most per unit of its
// weight (its coefficients over the rows' right-hand sides, summed) goes to 1, its couplings moved into the field, until
// none does. Its point is the answer while the walk's best is above it; the walk keeps the zero start.
uint64_t pfa_mip01_first(void *h) {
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
    if (s->scope && s->par[0] > 0) {
        size_t nj = s->nj, na = s->na; int *asg = s->pa, *load = s->pl; long ex = 1;
        for (size_t j = 0; j < nj; j++) { size_t b = 0; for (size_t i = 1; i < na; i++) if (s->pc[j * na + i] < s->pc[j * na + b]) b = i; asg[j] = (int)b; }
        s->work += nj * na;
        pk_loads(s, asg, load);
        for (int r = 0; r < 8 && ex; r++) { pk_descent(s, asg, load, s->lam0 * pow(10.0, r)); ex = pk_excess(s, load); }
        if (!ex) for (size_t j = 0; j < nj; j++) s->x[s->jag[j * na + asg[j]]] = 1;
    }
    mp_refresh(s); return s->work;
}
// a start of the caller's (before pfa_mip01_first, in place of the zero start): x clamped to the bounds
// steps until the clock reads `until` or the run is over; the clock after. A step of more than MP_PAST_WORK counted
// work (a scan of every term, a kick) reads the deadline after it (mp_past), not only every 16th.
#define MP_PAST_WORK 100000
uint64_t pfa_mip01_slice(void *h, uint64_t until) {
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
void pfa_mip01_deadline(void *h, double cpu_end) {
    MpS *s = h;
    s->cpu_end = cpu_end; s->cpu_start = s->now = cpu_now();
    s->late = cpu_end > 0 && s->now >= cpu_end;
}
// the best's cost (HUGE_VAL: none yet) and, if x is given, the best point. A feasible current state below the
// registered best counts as the best (a dive's point not yet registered); the ratio greedy's point when below both, and
// the chains' point kept aside (ec_note) when below all. Read only.
double pfa_mip01_best(void *h, double *x) {
    MpS *s = h; mp_bx(s);
    int cur = !s->nu && !s->adirty && (!s->found || s->act[0] <= s->best_obj - MP_OPT);
    const double *p = cur ? s->x : s->bx; double v = cur ? s->act[0] : s->found ? s->best_obj : HUGE_VAL;
    if (s->gs && s->gsv < v - MP_OPT) { p = s->gs; v = s->gsv; }
    if (s->ec && s->ec->pbest < v - MP_OPT) {   // the chains' point kept aside
        MpEc *e = s->ec; v = e->pbest;
        if (x) { memset(x, 0, s->nv * sizeof *x); for (int j = 0; j < e->n; j++) x[s->jag[EC_S(e, j, e->px[j])]] = 1; }
        return v;
    }
    if (x) memcpy(x, p, s->nv * sizeof *x);
    return v;
}
// the Lagrangian bound (-HUGE_VAL: none, off assignment structure or before the dives)
double pfa_mip01_bound(void *h) { return ((MpS *)h)->lbest; }
// the run's books, out[0..7): over, steps, the clock, dives, a dive's point used, the stop's value; then per dive its
// clock at the start, its count and its point (-1: infeasible); returns `over` (the run ended before its budget)
int pfa_mip01_info(void *h, double *out) {
    MpS *s = h;
    if (out) {
        out[0] = s->done; out[1] = (double)s->step; out[2] = (double)s->work; out[3] = s->dk_n; out[4] = s->ndive; out[5] = s->stop_at; out[6] = s->found;
        for (int k = 0; k < s->dk_n; k++) { out[7 + 3 * k] = (double)s->dk_at[k]; out[8 + 3 * k] = (double)s->dk_cnt[k]; out[9 + 3 * k] = (double)s->dk_pt[k]; }
    }
    return s->done;
}
void pfa_mip01_free(void *h) {
    MpS *s = h;
    void *p[] = {s->cb, s->cv, s->vpc, s->cc, s->vb, s->vc, s->cost, s->obj_term, s->x, s->bx, s->act, s->cst, s->w, s->unsat, s->upos, s->sat,
                 s->spos, s->ainc, s->adec, s->linc, s->ldec, s->stamp, s->lbd, s->ubd, s->ld, s->opv, s->opd, s->bms, s->rmv, s->rms, s->nf_list,
                 s->touch, s->touched, s->eqcopy, s->eqrow_of, s->eqrel, s->rd, s->rmark, s->rlist, s->rowjob, s->rowagt, s->job_of, s->agt_of,
                 s->jrow, s->arow, s->jag, s->one, s->bk, s->bage, s->rdl, s->dl, s->acoef, s->bgain, s->rdirty, s->jd, s->ad, s->lcap, s->dflag, s->dlist,
                 s->pc, s->pw, s->pa, s->pl, s->ip, s->ipv, s->gx, s->gp, s->gact, s->lo, s->up, s->jq, s->cont,
                 s->dep, s->hasdep, s->db, s->dv, s->cdd, s->cdm, s->cdl, s->cy, s->cyd, s->cym, s->odep, s->orow, s->c0, s->gg, s->gs, s->tb, s->tbx, s->rmag, s->fb, s->fl,
                 s->ltn, s->lts, s->lta, s->ltd, s->ltl, s->bxv, s->bxo};
    for (size_t i = 0; i < sizeof p / sizeof *p; i++) free(p[i]);
    hx_free(s); ec_free(s);
    free(s);
}

// the ejection chains on this handle (assignment structure): their state (made whole at their first round, ec_init)
void pfa_mip01_ec_new(void *h) {
    MpS *s = h;
    if (!s->pc) pk_build(s);
    MpEc *e = s->ec = calloc(1, sizeof(MpEc)); int m = (int)s->na, n = (int)s->nj, lg = (int)ceil(log2((double)n));
    e->m = m; e->n = n; e->C = s->pc; e->A = s->pw; e->cap = s->lcap; e->rho = 20; e->gam = 10; e->lg = lg;
    e->secmax = m > lg ? m : lg; e->lc = 2 * e->secmax + 64; if (e->lc < 128) e->lc = 128; if (e->lc > n) e->lc = n;
    int big = n > m ? n : m;
    e->alpha = calloc(m, sizeof(double)); e->vt = calloc(n, sizeof(double)); e->Lvt = 0; e->chksg = 1; e->sgub = HUGE_VAL; e->incR = -1; e->incv = HUGE_VAL; e->pbest = HUGE_VAL; e->px = malloc(n * sizeof(int));
    e->jo = malloc((size_t)m * n * sizeof(int)); e->jw = malloc((size_t)m * n * sizeof(int)); e->sa = malloc((size_t)m * n * sizeof(int));
    e->nb = (n + EC_BLK - 1) / EC_BLK; e->bw = malloc((size_t)m * e->nb * sizeof(int));
    e->s = malloc(n * sizeof(int)); e->load = malloc(m * sizeof(long)); e->perm = malloc(n * sizeof(int)); e->Jp = malloc(n * sizeof(int));
    e->mark = calloc(n, sizeof(int)); e->Bo = malloc(n * sizeof(int)); e->Bn = malloc(n * sizeof(int)); e->Bv = malloc((size_t)n * e->lc * sizeof(int));
    e->chJ = malloc(n * sizeof(int)); e->chF = malloc(n * sizeof(int)); e->cand = malloc(n * sizeof(int)); e->inJ = calloc(n, 1);
    e->R = malloc((size_t)e->rho * n * sizeof(int)); e->S = malloc((size_t)e->gam * n * sizeof(int)); e->path = malloc(n * sizeof(int));
    e->pv = malloc((2 * (size_t)n + 2) * sizeof(double)); e->pc = malloc((2 * (size_t)n + 2) * sizeof(int)); e->y = malloc(n * sizeof(int));
    e->sgv = malloc(n * sizeof(double)); e->sgs = malloc(n * sizeof(double)); e->sgb = malloc(big * sizeof(double)); e->kr = malloc(2 * (size_t)n * sizeof(double));
    for (int j = 0; j < n; j++) e->perm[j] = j;
    mp_seed(&e->rng, s->rng.mt[0] ^ 0x9E3779B9u);   // from the walk's state, none of its draws taken
}
// the chains' start, at their first round: each agent's weights sorted, the penalty weights' fit, the lists
static void ec_init(MpEc *e, MpS *s) {
    int m = e->m, n = e->n; double *k = e->kr;
    for (int i = 0; i < m; i++) { for (int j = 0; j < n; j++) k[j] = e->A[EC_S(e, j, i)]; qsort(k, n, sizeof(double), mp_dcmp);
        for (int j = 0; j < n; j++) e->sa[(size_t)i * n + j] = (int)k[j]; }
    EC_W(s, (uint64_t)m * n * (2 * (uint64_t)e->lg + 4));
    ec_alpha0(e, s);
    ec_lists(e, s);
    e->ready = 1;
}
// rounds of the ejection chains until the clock reads `until` or the run is over, none before the walk holds a point
// (or its dives, or half the run) or once retired; the clock after
int pfa_mip01_ec_on(void *h) {   // the chains take their share now: the walk holds a point (or its dives made, or half the run past), not retired
    MpS *s = h; return !s->ec->retired && (s->found || s->dk_done || s->work >= mp_end(s) / 2);
}
uint64_t pfa_mip01_ec(void *h, uint64_t until) {
    MpS *s = h; MpEc *e = s->ec; s->until = until; e->win = s->work;
    if (!pfa_mip01_ec_on(h)) return s->work;
    if (!e->ready) { ec_init(e, s); if (s->work - e->win > ec_end(s) / EC_PROBE) e->retired = 1; }   // a start dearer than a probe may be: retired
    while (!e->retired && !s->done && s->work < until && !mp_past(s)) { s->work++; ec_iterate(s); }
    if (e->retired) e->inp = 0;
    e->own += s->work - e->win;
    return s->work;
}
