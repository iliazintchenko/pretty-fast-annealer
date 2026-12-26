// Partial Max-SAT, with or without weights, as moves of the loop (loop.c): the flip search (maxsat.c) and the
// conflict-driven search (cd.c), which holds the hard clauses and every soft clause with a relaxation variable (true:
// the clause is given up). The clock is counted work (MS_W_*, CD_W_*, LP_W_*), LP_SEC units a nominal second; the
// clocks are read only for the optional deadline (process CPU) and the times reported (wall), so a run is a function of
// the seed and budget.
// The first assignment is the first model of the hard clauses from either side: the flip search on the hard clauses
// alone (the break-count pick) and the conflict-driven search share the stage by falls (the flip side's in the count of
// false hard clauses), with a lucky assignment (cd.c) and an index-order search as fallbacks; without hard clauses it
// is the flip kernel's own start. Then cycles of LP_CYCLE: the flip trajectory, and conflict-driven moves in this
// order: the polarity search (each soft clause the best falsifies tried satisfied) while it yields LP_POLO_RATE improving models a second, then order passes; beside
// them the cost bound (a totalizer over the relaxation variables) where it fits. Before these, when the bound's
// encoding is large or there are weights, the disjoint cores. Moves
// share the cycle by loop.c's rule. Every conflict-driven call has its first values forced to the best.
// The flip side is one trajectory continued across slices and moved to the best when the other side improves it;
// a try that did not improve is followed by one from the best, the tries growing from LP_GEO to LP_TRY flips.
// uhps_maxsat_on_best, when set, is called with every new best cost the moment it is found.
// The hard clauses are preprocessed once (cd_xor.c: parity constraints by Gaussian elimination; cd_elim.c: units,
// equivalent literals, variable elimination, subsumption; no variable of a soft clause is eliminated or replaced). The
// conflict-driven side's variables are the kn left, then the relaxation variables, then the totalizer's; the flip side
// keeps the original formula. Before all of it, where the soft weights are unequal, a soft unit that relaxes a hard
// clause is read back as that soft clause (lp_relaxations).

#include "loop.c"
#include "sat.c"

#define LP_TOT 3000000             // soft clauses times cost above which no totalizer is built
#define LP_CORES_FROM 1000000      // twice the soft clauses times (cost - 1) from which the cores' stage is entered
#define LP_CALL 1000               // conflicts of one polarity-search or pass call
#define LP_BOUND 20000             // of one call under the bound
#define LP_CORE 5000               // of one call of the cores' stage after the first, which has LP_CALL
#define LP_ORDERED 1000000000       // work of the ordered search tried when the first search and the lucky assignments have no model
#define LP_LUCKY 1000000000         // work of the first search after which, without a model, the lucky assignments are tried (0: never)
#define LP_SEC 1e9                 // work units of one nominal second
#define LP_FLIP_LEAST 0.05         // nominal seconds: the flip move's shortest slice (loop.c's least)
#define LP_FIRST_SLICE 0.1         // nominal seconds: the flip move's first slice in the first assignment's stage
#define LP_FIRST_PATIENCE 2        // the flip move's slices in a row without halving its least count of false hard clauses that
                                   // stall it in the first assignment's stage
#define LP_CYCLE 4.0               // nominal seconds of a flip slice and a conflict-driven slice together
#define LP_POLO_RATE 2.5           // the polarity search's improving models per nominal second, counted from one, under which it is over for good
#define LP_POLO_FROM 1.0           // nominal seconds the polarity search runs in all before the rate is judged (see lp_polosat)
#define LP_WR_FALSE 32             // soft clauses the best falsifies when the polarity search ends, at most, for the passes' weighted rules (lp_moves)
#define LP_SW(P, s) ((P)->sw ? (P)->sw[s] : 1)   // soft clause s's weight
#define LP_UNITS(P) ((P)->coarse ? (P)->cub : (P)->best / (P)->gcd)   // the cost in the totalizer's units (at a coarse resolution: the bound's own count)
#define LP_FITS(P) ((double)(P)->nleaf * (double)LP_UNITS(P) <= LP_TOT)   // the bound's totalizer can be built
#define LP_BIG(P) ((P)->weighted || 2.0 * (double)(P)->nleaf * (double)(LP_UNITS(P) - 1) >= LP_CORES_FROM)   // the cores' stage is entered: the bound's encoding large, or weights
#define LP_W_VAR 2                 // the loop's own work: a variable of a pass over an assignment or a list of soft clauses,
#define LP_W_LIT 3                 // a literal of a pass over the soft clauses,
#define LP_W_ELIM 4                // a literal read by the preprocessing (its ticks)
#define LP_GEO 100000              // the flip trajectory: the shortest try in flips,
#define LP_TRY 10000000            // the longest
#define LP_F_FLIP 1                // flags: the flip side alone after the first model
#define LP_F_CD 2                  // the conflict-driven side alone
#define LP_F_ASIS 4                // the soft clauses as given (no relaxation read back as a soft clause) and the passes' unweighted rules

void (*uhps_maxsat_on_best)(int64_t cost);

typedef struct {
    int n, nh, ns; const int32_t *off, *lits;   // clause c is lits[off[c]..off[c+1]), soft clause s is clause nh + s
    double t0, deadline; uint64_t seed, rng;            // the start (wall_now) and the deadline (process CPU, cpu_now; 0: none)
    SatClock clock;
    uint64_t wend, w_best; int64_t softlits, target;   // limit on all work (UINT64_MAX: none), work at the best
    void *scratch, *aux;            // transient arrays held across charges
    uint8_t *last;                 // a final improvement returned directly from its kernel
    int ended;                     // a step was cut at the run's end (lp_left): the run is over
    double polo_ran;                                    // nominal seconds the polarity search has run
    int cores_off; int64_t ncores; uint8_t *relaxed; int32_t *cas;   // the cores' stage: over, the cores found (a lower bound), the soft clauses in one, its assumptions
    int64_t gcd0, nleaf0, cub, res_max, lv_no; int coarse;   // the bound's resolution (lp_level): gcd and nleaf as first computed; the coarse cost bound; the resolution refuted (0: none); the best at which no level fitted (-1: none); gcd is coarser than gcd0
    const int64_t *sw; int weighted; int64_t lb;        // the soft clauses' weights (NULL: all one), whether they differ; the cores' lower bound
    int64_t unit;                                       // the soft clauses' one weight where they share one (sw then NULL), else 1: costs given out are times it
    int64_t gcd, nleaf;                                 // the weights' greatest common divisor (1 without weights); the totalizer's leaves, a soft clause weight/gcd of them
    uint64_t core_end, call_end;                        // the work the stage ends at (0: not begun); the work a conflict-driven call ends at (UINT64_MAX: the run's)
    uint64_t until, cd_open, probe_w, open[2]; int cut; // the conflict-driven slice's until (UINT64_MAX outside one); the move's opening (twice the work
                                                        // of the step a slice's end cut, 0 otherwise); the probe's work so far, the openings per move;
                                                        // the last call was cut at the slice's until (made again, first, next slice)
    CD *cd; int root;                                   // the conflict-driven side; the totalizer's first output, -1 before it is built
    EL *el; int kn; uint8_t *xo;                        // the preprocessing (NULL: none), the kernel's count of original variables, the kernel's model over the original ones
    int64_t best; uint8_t *bx, *bsat; int bsat_ok, pref_ok;   // the best cost (-1: none) and assignment, the soft clauses it satisfies
    int mfalse, bfalse;                                 // the soft clauses falsified by lp_mask's last assignment, by the best
    uint8_t *x, *xsat, *pref;                           // a model over the conflict-driven side's variables, the soft clauses it satisfies, the forced values
    int32_t *as, *rem;                                  // assumptions, the polarity search's list
    int polo_off, pos, pass, nheld; int64_t bad;        // the polarity search over; the pass under way: its position, passes done
    int64_t polo_won;                                   // the best's improvements by the polarity search
    int32_t *order, *ord, *held, *tmp; uint8_t *csat, *osat;   // the passes' order, this pass's, the clauses held; satisfied by the pass's model, by the best when the polarity search ended
    MS *ms; int64_t *kw; uint8_t *fx; int64_t jumps;    // the flip trajectory, its weights (0 hard, 1 soft), its best assignment, its moves
    double *trace; long ntrace, ktrace;
    int64_t shown;                                      // the last cost given to uhps_maxsat_on_best (-1: none)
    int64_t slices, calls, models; double t_flip, t_cd, t_best;
    int done, refuted;                                  // the best proven optimal or the hard clauses refuted
    // the fold move: on (both kernels run); the lowest model the conflict-driven side dropped since the move's last
    // slice, whether set, its cost, the copies that kept it; the child
    int fold, dset; int64_t dcost; uint64_t dcopies; uint8_t *dx, *cx;
    int cycling;                                        // the main loop's cycle is under way: a flip try's start is held to its slice's end
    int alone;                                          // the flip move is the loop's only move after the first model (LP_F_FLIP)
    int bits;                                           // a binary cost: every soft clause a unit, the weights over their gcd distinct powers of two
    int asis, wrules;                                   // LP_F_ASIS given; the passes' rules are the weighted ones (lp_beaver)
} LP;

// The loop's clock: the work counted by the two kernels and the loop itself.
static inline uint64_t lp_work(const LP *P) { return P->clock.work; }
static void lp_release(LP *P) {
    free(P->scratch); free(P->aux); P->scratch = P->aux = NULL;
}
static inline double lp_now(const LP *P) { return (double)lp_work(P) / LP_SEC; }
static inline double lp_wall(const LP *P) { return wall_now() - P->t0; }
// The run stops before the first charge that would exceed its limit. Inside the loop a conflict-driven
// call or probe stopped at the end of a slice is cut, not failed, and is resumed first in the move's next slice, which the move
// asks to be longer by twice what the cut step took (its opening, loop.c).
static inline uint64_t lp_left(const LP *P) { uint64_t w = lp_work(P); return P->wend == UINT64_MAX ? UINT64_MAX : w < P->wend ? P->wend - w : 0; }
static inline uint64_t lp_left_in(const LP *P, uint64_t unit) { uint64_t l = lp_left(P); return l == UINT64_MAX ? UINT64_MAX : l / unit; }   // in counts of `unit`
// lp_left as a count of a kernel whose own clock reads `at` (UINT64_MAX: none)
static inline uint64_t lp_end_at(const LP *P, uint64_t at) { uint64_t l = lp_left(P); return l == UINT64_MAX ? UINT64_MAX : at + l; }
static inline int lp_spent(const LP *P) { return lp_left(P) == 0 || P->ended || (P->cd && P->cd->spent); }
static inline int lp_over(const LP *P) { return lp_spent(P) || (P->deadline != 0 && cpu_now() >= P->deadline); }
static inline int32_t lp_keep(const LP *P, int s) { return 2 * (P->kn + s) + 1; }   // the literal: soft clause s is not given up
static inline int lp_hit(const LP *P) { return P->best >= 0 && P->best <= P->target; }   // the target reached: the run is over

// Which soft clauses x satisfies, into sat; returns the weight of those it does not (their count without weights).
static int64_t lp_mask(LP *P, const uint8_t *x, uint8_t *sat) {
    int64_t cost = 0; int nf = 0;
    WORK_ADD(&P->clock, LP_W_LIT * (uint64_t)P->softlits);
    for (int s = 0; s < P->ns; s++) {
        int t = 0;
        for (int32_t p = P->off[P->nh + s]; p < P->off[P->nh + s + 1] && !t; p++) t = lit_true(x, P->lits[p]);
        sat[s] = (uint8_t)t; if (!t) { cost += LP_SW(P, s); nf++; }
    }
    P->mfalse = nf;
    return cost;
}
static void lp_bsat(LP *P) { if (!P->bsat_ok) { lp_mask(P, P->bx, P->bsat); P->bfalse = P->mfalse; P->bsat_ok = 1; } }

// The cost to uhps_maxsat_on_best if it is below the last one given. The flip kernel calls it at each of its improvements.
static void lp_show(void *ctx, int64_t cost) {
    LP *P = ctx;
    if (uhps_maxsat_on_best && (P->shown < 0 || cost < P->shown)) { P->shown = cost; uhps_maxsat_on_best(cost * P->unit); }
}

// who: 0 first model, 1 flip, 2 polarity search, 3 pass, 4 bound, 5 cores, 6 a lucky assignment, 7 the fold; at, work: the time (reported only) and the work it was found at
static int lp_record_at(LP *P, int64_t cost, uint8_t *x, int who, double at, uint64_t work) {
    if (!inc_better((Rank){0, cost}, (Rank){P->best < 0, P->best}, 0)) {
        if (P->fold && who != 1 && who != 7 && (!P->dset || cost < P->dcost)) {   // a model dropped: kept for the fold move, the copy its work
            memcpy(P->dx, x, (size_t)P->n); if (P->el) el_replay(P->el, P->dx);
            P->dcost = cost; P->dset = 1; P->dcopies++;
        }
        return 0;
    }
    lp_show(P, cost);
    P->best = cost; P->bsat_ok = P->pref_ok = 0; P->t_best = at; P->w_best = work;
    uint64_t copy = LP_W_VAR * (uint64_t)P->n;
    if (P->ended || copy > lp_left(P)) P->last = x;
    else { WORK_ADD(&P->clock, copy); memcpy(P->bx, x, (size_t)P->n); }
    if (P->el && who != 1 && who != 7) el_replay(P->el, P->last ? P->last : P->bx);   // a model of the kernel's: the eliminated variables set (no soft clause holds one)
    if (P->ktrace < P->ntrace) { double *t = P->trace + 3 * P->ktrace; t[0] = P->t_best; t[1] = (double)(cost * P->unit); t[2] = who; }
    P->ktrace++;
    if (P->last && !P->ended) longjmp(P->clock.limit.stop, 1);
    return 1;
}
static int lp_record(LP *P, int64_t cost, uint8_t *x, int who) { return lp_record_at(P, cost, x, who, lp_wall(P), lp_work(P)); }

// The forced first values from the best: the original variables the kernel has as in it (the best satisfies the
// kernel's clauses: they follow from the hard ones), no soft clause given up, the totalizer's variables as unit
// propagation from it implies. Recomputed when the best changed or the totalizer arrived.
static void lp_prefer(LP *P) {
    if (P->pref_ok) return;
    int kn = P->kn, nv = P->cd->n, k = 0;
    WORK_ADD(&P->clock, LP_W_VAR * (uint64_t)(2 * nv));
    if (P->el) for (int v = 0; v < kn; v++) P->pref[v] = P->bx[P->el->k2o[v]];
    else memcpy(P->pref, P->bx, (size_t)kn);
    memset(P->pref + kn, 0, (size_t)(nv - kn));
    if (P->root >= 0) {
        lp_bsat(P);
        for (int v = 0; v < kn; v++) P->as[k++] = 2 * v + !P->pref[v];
        for (int s = 0; s < P->ns; s++) if (P->bsat[s]) P->as[k++] = lp_keep(P, s);
        cd_propagate_until(P->cd, P->as, k, P->x, lp_end_at(P, P->cd->work));
        for (int v = kn + P->ns; v < nv; v++) P->pref[v] = P->x[v] == 1;
    }
    uhps_cd_prefer(P->cd, P->pref, nv);
    P->pref_ok = 1;
}

// The kernel's model P->x as values of the original variables, in P->xo: the eliminated ones are set only when the
// model is recorded as the best (lp_record_at); no soft clause holds one.
static void lp_orig(LP *P) {
    if (P->el) el_extend(P->el, P->x, P->xo); else memcpy(P->xo, P->x, (size_t)P->n);
}

// A conflict-driven call from the best under the assumptions, to at most `conflicts` conflicts, the
// run's work limit and the deadline: 1 with a model (the kernel's in P->x, over the original variables in P->xo),
// 0 refuted, -1 at a limit.
static int lp_solve(LP *P, const int32_t *as, int nas, int64_t conflicts) {
    P->cut = 0;
    if (lp_over(P)) return -1;
    double t = lp_wall(P);
    uint64_t w0 = lp_work(P);
    lp_prefer(P);
    uint64_t w = lp_work(P);
    uint64_t lim = P->call_end < P->wend ? P->call_end : P->wend;
    int at_until = P->until < lim;   // the slice ends before the call's own limit and the run: a call stopped there is cut
    if (at_until) lim = P->until;
    P->cd->run_end = lp_end_at(P, P->cd->work);
    int r = w >= lim ? -1 : uhps_cd_solve(P->cd, as, nas, conflicts, lim == UINT64_MAX ? 0 : P->cd->work + (lim - w), P->deadline);
    if (r == -1 && at_until && lp_work(P) >= P->until && !lp_over(P)) {   // cut: made again as the next call, at twice its work
        P->cut = 1; P->cd_open = 2 * (lp_work(P) - w0);
        P->t_cd += lp_wall(P) - t;
        return -1;
    }
    P->cd_open = 0;
    P->calls++;
    if (r == 1) { WORK_ADD(&P->clock, LP_W_VAR * (uint64_t)(P->cd->n + P->n)); uhps_cd_model(P->cd, P->x); lp_orig(P); P->models++; }
    P->t_cd += lp_wall(P) - t;
    return r;
}

// The totalizer over the relaxation variables, built from the leaves up: the nodes wait in a queue, the relaxation
// variables first; the two at the front are merged into a node that goes to the back, until one is left. A node over
// L leaves has outputs k = 1..min(L, cap), consecutive variables, output k implied true when at least k of its leaves
// are (that direction only): from the merged nodes' outputs a_i and b_j, b_j -> o_j, a_i -> o_i, a_i and b_j ->
// o_(i+j). Returns the last node's first output.
static int lp_tot(LP *P, int cap) {
    int ns = (int)P->nleaf, head = 0, tail = ns;   // with weights a soft clause is weight/gcd leaves: the outputs count the cost in units of the gcd
    int32_t *first = P->scratch = malloc(4 * (size_t)ns * sizeof *first), *size = first + 2 * ns, c[3];
    for (int s = 0, at = 0; s < P->ns; s++) for (int64_t k = 0; k < LP_SW(P, s) / P->gcd; k++) {
        if (cpu_poll(P->deadline, at)) goto cut;
        first[at] = P->kn + s; size[at++] = 1;
    }
    uint64_t pairs = 0;
    for (; tail - head > 1; head += 2) {
        if (cpu_poll(P->deadline, head)) goto cut;
        int a = first[head], na = size[head], b = first[head + 1], nb = size[head + 1];
        int k = na + nb < cap ? na + nb : cap, o = P->cd->n;
        for (int i = 0; i < k; i++) uhps_cd_new_var(P->cd);
        for (int j = 1; j <= nb; j++) { c[0] = 2 * (b + j - 1) + 1; c[1] = 2 * (o + j - 1); uhps_cd_add(P->cd, c, 2); }
        for (int i = 1; i <= na; i++) { c[0] = 2 * (a + i - 1) + 1; c[1] = 2 * (o + i - 1); uhps_cd_add(P->cd, c, 2); }
        for (int i = 1; i <= na; i++)
            for (int j = 1; j <= nb && i + j <= k; j++) {
                if (cpu_poll(P->deadline, pairs++)) goto cut;
                c[0] = 2 * (a + i - 1) + 1; c[1] = 2 * (b + j - 1) + 1; c[2] = 2 * (o + i + j - 1);
                uhps_cd_add(P->cd, c, 3);
            }
        first[tail] = o; size[tail++] = k;
    }
    int root = first[head];
    lp_release(P);
    return root;
cut:
    lp_release(P);
    return -1;
}

// The bound's resolution (varying resolution, a linear search): with weights
// the counting encoding has weight/gcd leaves per soft clause, too many when the weights are large. At resolution r a
// soft clause counts as floor(weight / r) leaves and the bound is on that coarse cost. The level taken is the finest
// r = 2 gcd, 4 gcd, ... whose leaves times the best's coarse cost fit LP_TOT, used only where the exact bound (r = gcd)
// does not fit. A model under a coarse bound is recorded only if it beats the best; a refutation at a coarse level
// proves nothing and ends the level. Returns whether the bound can be built; sets gcd, nleaf, coarse, cub.
static int lp_level(LP *P) {
    if (P->root >= 0) return 1;
    P->gcd = P->gcd0; P->nleaf = P->nleaf0; P->coarse = 0;   // a level not yet built is chosen again from the current best
    if (!P->weighted || LP_FITS(P)) return LP_FITS(P);       // the exact bound where it fits
    if (P->lv_no == P->best) return 0;
    lp_bsat(P);
    for (int64_t res = 2 * P->gcd0; !P->res_max || res < P->res_max; res *= 2) {
        if (P->deadline && cpu_now() >= P->deadline) return 0;
        double leaves = 0; int64_t units = 0;
        WORK_ADD(&P->clock, LP_W_VAR * (uint64_t)P->ns);
        for (int s = 0; s < P->ns; s++) { int64_t k = P->sw[s] / res; leaves += (double)k; if (!P->bsat[s]) units += k; }
        if (units == 0) break;   // the best gives up no clause this heavy: nothing to bound from here up
        if (leaves * (double)units <= LP_TOT) { P->gcd = res; P->nleaf = (int64_t)leaves; P->coarse = 1; P->cub = units; return 1; }
    }
    P->lv_no = P->best;
    return 0;
}
// The coarse level is over (refuted, or its count at zero): its totalizer is used no longer (its clauses stay, they
// only imply its outputs), and a finer level is taken if one fits.
static void lp_level_end(LP *P) {
    P->res_max = P->gcd; P->root = -1; P->coarse = 0; P->pref_ok = 0; P->gcd = P->gcd0; P->nleaf = P->nleaf0;
    lp_level(P);
}


// One improving attempt from the best under the bound, cost < best, its totalizer built first if not yet (lp_level
// has found one that fits). 1 if the best improved, 0 if it is proven optimal, -1 otherwise.
static int lp_bound(LP *P) {
    int32_t a; int r;
    if (P->root < 0) {
        double t = lp_wall(P);
        P->root = lp_tot(P, (int)LP_UNITS(P) + 1);
        P->x = realloc(P->x, (size_t)P->cd->n); P->pref = realloc(P->pref, (size_t)P->cd->n);
        P->pref_ok = 0; P->t_cd += lp_wall(P) - t;
        if (P->root < 0) { P->ended = 1; return -1; }   // cut at the run's end: no bound (its clauses only imply its outputs)
    }
    a = 2 * (P->root + (int)LP_UNITS(P) - 1) + 1;
    r = lp_solve(P, &a, 1, LP_BOUND);
    if (P->cut) return -1;   // cut at the slice's end: the same call at the next slice
    if (r == 1) {
        int64_t cost = lp_mask(P, P->xo, P->xsat); int over = 0;
        if (P->coarse) {   // the bound moves below this model's coarse cost, whether or not the model is a better assignment
            int64_t units = 0;
            for (int s = 0; s < P->ns; s++) if (!P->xsat[s]) units += P->sw[s] / P->gcd;
            assert(units < P->cub);
            P->cub = units; WORK_ADD(&P->clock, LP_W_VAR * (uint64_t)P->ns);
            over = units == 0;   // nothing left to bound at this level
        }
        int better = lp_record(P, cost, P->xo, 4);
        if (over) lp_level_end(P);
        return better ? 1 : -1;
    }
    if (r == 0 && P->coarse) { lp_level_end(P); return -1; }   // refuted at a coarse level: no proof of anything about the best
    return r == 0 ? 0 : -1;
}

// First keep the other assumptions. The polarity search may release them and retry
// the last one alone. A pass keeps its prefix and pays for the missed row.
// A slice cut is neither a failed assumption nor permission to relax it.
typedef struct { LP *P; const int32_t *as; int n, release; } LPHold;
static inline void lp_hold(void *ctx, int s, int pass, Choice *pick) {
    LPHold *h = ctx;
    LP *P = h->P;
    if (pass && P->cut) return;
    if (pass && !h->release) { choice_rank(pick, 0, 0, LP_SW(P, s)); return; }
    int n = pass ? 1 : h->n;
    if (lp_solve(P, h->as + (h->n - n), n, LP_CALL) == 1) choice_rank(pick, 1, 0, 0);
}

// The polarity search until `until` (an lp_work count, as every `until` below): epochs over the soft clauses the best falsifies,
// the last first; each is tried satisfied in a call from the best, first with every later soft clause the best
// satisfies held satisfied, then alone; a model of lower cost becomes the best, and the list keeps what the model
// still falsifies. Ends when an epoch gains nothing or when this call's improving models per nominal second, counted
// from one, fall under LP_POLO_RATE: returns whether they did. The rate is judged only once the polarity search has run
// LP_POLO_FROM nominal seconds in all.
static int lp_polosat(LP *P, uint64_t until) {
    double t1 = lp_now(P); int64_t models = 1; int good = 1, ns = P->ns;
#define LP_SLOW() (P->polo_ran + lp_now(P) - t1 >= LP_POLO_FROM && (double)models / fmax(lp_now(P) - t1, 1e-9) < LP_POLO_RATE)
    while (good && !LP_SLOW() && lp_work(P) < until && !lp_over(P) && !lp_hit(P)) {
        int nrem = 0;
        good = 0; lp_bsat(P);
        for (int s = 0; s < ns; s++) if (!P->bsat[s]) P->rem[nrem++] = s;
        while (nrem && !LP_SLOW() && lp_work(P) < until && !lp_over(P)) {
            int i = P->rem[--nrem], k = 0;
            lp_bsat(P); WORK_ADD(&P->clock, LP_W_VAR * (uint64_t)(ns - i));
            for (int s = i + 1; s < ns; s++) if (P->bsat[s]) P->as[k++] = lp_keep(P, s);
            P->as[k++] = lp_keep(P, i);
            if (choice_complete(&(LPHold){P, P->as, k, 1}, i, 0, 2, lp_hold, NULL).value < 0) {
                if (P->cut) break;   // cut at the slice's end: the next slice starts a new epoch
                continue;
            }
            if (lp_record(P, lp_mask(P, P->xo, P->xsat), P->xo, 2)) { good = 1; models++; P->polo_won++; }
            for (int j = k = 0; j < nrem; j++) if (!P->xsat[P->rem[j]]) P->rem[k++] = P->rem[j];
            nrem = k;
        }
    }
    int slow = LP_SLOW();
    P->polo_ran += lp_now(P) - t1;
    return slow;
#undef LP_SLOW
}

// An order pass until `until`, resumable: the soft clauses in the pass's order; one the pass's model
// satisfies is held satisfied from then on; one it falsifies is tried satisfied under everything held, in a call from
// the best, and held if a model comes back, which becomes the pass's model, given up otherwise; the pass ends when as
// many are given up as the best costs. Passes 0 and 1 of every four start from the best and after each model move the
// clauses it satisfies to the front; the others start from the best the polarity search ended with. The order is reversed between
// passes, shuffled before every fourth. With unequal weights, once the polarity search has improved the best and leaves it
// falsifying at most LP_WR_FALSE soft clauses (a pass then makes few calls, so passes end and their order rules act;
// not with LP_F_ASIS), weighted rules instead: every pass from the best, no clause moved to
// the front, the order reversed within each run of one weight and then adjacent clauses of weights found once there
// swapped (the heaviest stay first), shuffled before every fourth in proportion to the weights. Returns 1 when the
// pass is over.
static _Thread_local const double *lp_sort_k;
static int lp_by_key(const void *a, const void *b) { double x = lp_sort_k[*(const int32_t *)a], y = lp_sort_k[*(const int32_t *)b]; return x > y ? -1 : x < y; }
static int lp_beaver(LP *P, uint64_t until) {
    int ns = P->ns, wr = P->wrules, front = P->pass % 4 < 2 && !wr;
    if (P->pos == 0) {
        if (front || wr) lp_bsat(P);
        memcpy(P->csat, front || wr ? P->bsat : P->osat, (size_t)ns);
        memcpy(P->ord, P->order, (size_t)ns * sizeof *P->ord);
        P->nheld = 0; P->bad = 0;
    }
    while (P->pos < ns && lp_work(P) < until && !lp_over(P) && !lp_hit(P)) {
        int i = P->ord[P->pos++];
        P->held[P->nheld] = lp_keep(P, i);
        if (P->csat[i]) { P->nheld++; continue; }
        Choice r = choice_complete(&(LPHold){P, P->held, P->nheld + 1, 0}, i, 0, 2, lp_hold, NULL);
        if (r.value < 0) { P->pos--; return 0; }   // retry this clause first in the next slice
        if (r.value) {
            P->nheld++; if (front) WORK_ADD(&P->clock, LP_W_VAR * (uint64_t)(ns - P->pos));
            lp_record(P, lp_mask(P, P->xo, P->csat), P->xo, 3);
            if (front) {
                int k = P->pos, nt = 0;
                for (int j = P->pos; j < ns; j++) { int s = P->ord[j]; if (P->csat[s]) P->ord[k++] = s; else P->tmp[nt++] = s; }
                memcpy(P->ord + k, P->tmp, (size_t)nt * sizeof *P->ord);
            }
        } else if ((P->bad += r.key) >= P->best) P->pos = ns;
    }
    if (P->pos < ns) return 0;
    P->pass++; P->pos = 0;
    int32_t *o = P->order; const int64_t *w = wr ? P->sw : NULL;
    if ((P->pass - 1) % 4 || P->pass == 1) {   // without weights the order is one run
        if (wr) WORK_ADD(&P->clock, LP_W_VAR * (uint64_t)ns);
        for (int a = 0, b; a < ns; a = b) {
            for (b = a + 1; b < ns && (!w || w[o[b]] == w[o[a]]); b++) {}
            for (int i = a, j = b - 1; i < j; i++, j--) { int32_t t = o[i]; o[i] = o[j]; o[j] = t; }
        }
        if (!wr) return 1;
#define LP_LONE(i) (((i) == 0 || w[o[(i) - 1]] != w[o[i]]) && ((i) + 1 == ns || w[o[(i) + 1]] != w[o[i]]))
        for (int i = 0; i + 1 < ns; i++) if (LP_LONE(i) && LP_LONE(i + 1)) { int32_t t = o[i]; o[i] = o[i + 1]; o[i + 1] = t; i++; }
#undef LP_LONE
    } else if (wr) {   // a weight-proportional order: soft clause s first by the key log(u) / w
        WORK_ADD(&P->clock, LP_W_VAR * (uint64_t)ns * (uint64_t)(1 + log2((double)ns + 1)));
        double *key = malloc((size_t)ns * sizeof *key);
        for (int s = 0; s < ns; s++) key[s] = log(rng_unit(&P->rng) + 0x1p-54) / (double)w[s];
        lp_sort_k = key;
        if (!sort_polled(o, (size_t)ns, sizeof *o, lp_by_key, P->deadline)) P->ended = 1;
        free(key);
    } else rng_shuffle(&P->rng, o, ns);
    return 1;
}

// The disjoint cores until `until`: every soft clause not yet in a core is assumed satisfied; the failed assumptions of
// a refutation are a core, which is trimmed (refuted again under its own assumptions alone, the failed ones of that
// the core, while it shrinks by a tenth or more, at most three times), its clauses are assumed no longer and the
// lower bound rises by the core's lightest weight. A model ends the stage: it satisfies every soft clause outside the
// cores. A call at its limit ends it too. The stage is entered only if a probe finds a conflict by unit propagation
// alone under every soft clause assumed (lp_moves), which leaves no learned state behind. The stage's budget is as
// much work as the run did before it. The calls' restarts keep the assumptions' levels (cd->keep). Returns 0 when the
// lower bound reaches the best.
static int lp_cores(LP *P, uint64_t until) {
    int ns = P->ns;
    if (!P->core_end) P->core_end = 2 * lp_work(P);
    P->call_end = P->core_end;
    while (!P->cores_off && lp_work(P) < until && !lp_over(P) && !lp_hit(P)) {
        if (lp_work(P) >= P->core_end) { P->cores_off = 1; break; }
        int k = 0;
        WORK_ADD(&P->clock, LP_W_VAR * (uint64_t)ns);
        for (int s = 0; s < ns; s++) if (!P->relaxed[s]) P->cas[k++] = lp_keep(P, s);
        P->cd->keep = 1;
        int r = lp_solve(P, P->cas, k, P->ncores ? LP_CORE : LP_CALL);
        if (r == 1) { lp_record(P, lp_mask(P, P->xo, P->xsat), P->xo, 5); P->cores_off = 1; }
        else if (r == 0) {
            const int32_t *c; int n = uhps_cd_core(P->cd, &c);
            int32_t *cur = P->cas; memcpy(cur, c, (size_t)n * sizeof *cur);
            for (int round = 0; round < 3 && n > 1; round++) {
                if (lp_solve(P, cur, n, LP_CALL) != 0) { if (P->cut) P->cd_open = 0; break; }   // not refuted, or cut: the core as it is (a cut trim is not resumed)
                int m = uhps_cd_core(P->cd, &c), small = m * 10 <= n * 9;
                memcpy(cur, c, (size_t)m * sizeof *cur); n = m;
                if (!small) break;
            }
            int64_t least = INT64_MAX;   // the core's lightest clause: what the core adds to the lower bound
            for (int i = 0; i < n; i++) { int s = (cur[i] >> 1) - P->kn; if (s >= 0 && s < ns) { P->relaxed[s] = 1; if (LP_SW(P, s) < least) least = LP_SW(P, s); } }
            P->ncores++; if (least != INT64_MAX) P->lb += least;
            if (P->best >= 0 && P->lb >= P->best) { P->cd->keep = 0; P->call_end = UINT64_MAX; return 0; }
        } else if (!P->cut && !lp_over(P)) P->cores_off = 1;   // a call at its own limit ends the stage; one cut at the slice's end is made again
        P->cd->keep = 0;
    }
    P->call_end = UINT64_MAX;
    return 1;
}

// Whether some clause of n literals has n (n - 1) / 2 above the formula's literal count: the watches' replacement
// search could then read it for more than a pass over the formula, so the probe counts instead (cd_probe_counts).
// Not charged to the clock.
static int lp_long(const LP *P) {
    int m = P->nh + P->ns; uint64_t F = (uint64_t)P->off[m];
    for (int c = 0; c < m; c++) { uint64_t k = (uint64_t)(P->off[c + 1] - P->off[c]); if (k * (k - 1) / 2 > F) return 1; }
    return 0;
}

// The cores' stage, the polarity search and then the passes until `until`, their place kept. Returns 0 once the best is proven optimal.
static int lp_moves(LP *P, uint64_t until) {
    if (!P->cores_off && !P->ncores && !LP_BIG(P)) P->cores_off = 1;   // the bound's encoding fits: no cores
    if (P->cores_off && !P->core_end) cd_probe_drop(P->cd);   // a cut probe not taken up: its assumptions off the trail
    if (!P->cores_off && !P->core_end && !lp_over(P)) {   // the probe: every soft clause assumed satisfied must conflict by unit propagation alone
        CD *S = P->cd; uint64_t w0 = lp_work(P);
        for (int s = 0; s < P->ns; s++) P->cas[s] = lp_keep(P, s);
        WORK_ADD(&P->clock, LP_W_VAR * (uint64_t)P->ns);
        // cut at the run's end: no conflict found reads as none. With a long clause (lp_long) the probe counts
        // (cd_probe_counts): the same answer in linear time. Cut at the slice's end: resumed at the move's next slice
        uint64_t end = lp_end_at(P, S->work), w = lp_work(P);
        uint64_t at = P->until == UINT64_MAX ? UINT64_MAX : S->work + (P->until > w ? P->until - w : 0);
        int at_until = at < end, longc = lp_long(P);
        int r = longc ? cd_probe_counts(S, P->cas, P->ns, at_until ? at : end) : cd_propagate_keep(S, P->cas, P->ns, P->x, at_until ? at : end, at_until);
        P->probe_w += lp_work(P) - w0;
        if (at_until && S->probe_cut) {   // resumed at the next slice, opening at twice its work so far (or its next part)
            P->cd_open = 2 * P->probe_w > S->probe_need ? 2 * P->probe_w : S->probe_need;
            // an opening above what is left of the run: given up as at the run's end (no cores' stage)
            if (P->wend != UINT64_MAX && P->cd_open > lp_left(P)) { cd_probe_drop(S); P->cores_off = 1; P->cd_open = 0; }
            return 1;
        }
        P->cd_open = 0;
        if (r) P->cores_off = 1;
    }
    if (!P->cores_off) {
        if (!lp_cores(P, until)) return 0;
        if (!P->cores_off) return 1;
    }
    if (!P->polo_off) {
        int slow = lp_polosat(P, until);
        P->polo_off = slow || (lp_work(P) < until && !lp_over(P));   // too slow, or an epoch without gain: over for good
        if (P->polo_off) { lp_bsat(P); memcpy(P->osat, P->bsat, (size_t)P->ns); P->wrules = P->weighted && P->polo_won > 0 && P->bfalse <= LP_WR_FALSE && !P->asis; }
    }
    while (P->polo_off && lp_work(P) < until && !lp_over(P) && !lp_hit(P)) lp_beaver(P, until);
    return 1;
}

// The flip side as a move of the loop (loop.c). The hand-over (lp_flip_take) opens the trajectory on the original
// formula the first time, and afterwards moves it to the best when the conflict-driven side has improved it; before
// its first start it just points that start at the best.
// The work of opening the trajectory: the occurrence lists and their weights' pass, then the first try's start as
// ms_start_count reads it, with the trajectory opened as lp_flip_take opens it.
static uint64_t lp_flip_open_count(const LP *P) {
    int nh = P->nh, m = nh + P->ns, init = nh ? 1 : P->best >= 0, stay = nh != 0;
    uint64_t L = (uint64_t)P->off[m], H = (uint64_t)P->off[nh];
    return LP_W_VAR * L + 2 * MS_W_PASS * L
         + MS_W_SOFT * (uint64_t)m + MS_W_PASS * L + MS_W_PASS * H * (uint64_t)(init + (nh ? 1 : 0)) + (!stay && !init ? 2 * MS_W_PASS * L : 0);
}
// The flip move's opening (loop.c): the uncut work before its next flip. Before the trajectory exists,
// lp_flip_open_count; after, the move to the best by a pass when one is due, and a try's start when one comes next.
static uint64_t lp_flip_opening(void *ctx) {
    LP *P = ctx; MS *S = P->ms;
    if (!S) return lp_flip_open_count(P);
    uint64_t o = ms_start_count(S);
    if (S->status != 3 && P->best >= 0 && (uint64_t)P->best < S->best_cost) o += ms_jump_pass(S, P->bx);
    return o;
}
static int lp_flip_take(void *ctx) {
    LP *P = ctx; int nh = P->nh, m = nh + P->ns, taken = 1; double t = lp_wall(P);
    MS *S = P->ms;
    // declined (returns 0) when the opening cannot end before the run's end; beside other moves, also when the
    // opening and the first try's start (lp_flip_open_count) cannot
    uint64_t open_cost = LP_W_VAR * (uint64_t)P->off[m] + 2 * MS_W_PASS * (uint64_t)P->off[m], now = lp_work(P);
    uint64_t need = P->alone ? open_cost : lp_flip_open_count(P);
    if (!S && P->wend != UINT64_MAX && (now >= P->wend || P->wend - now < need)) return 0;
    if (!S) {
        P->kw = malloc((size_t)(m + 1) * sizeof *P->kw);
        for (int c = 0; c < m; c++) P->kw[c] = c >= nh ? LP_SW(P, c - nh) : 0;
        WORK_ADD(&P->clock, LP_W_VAR * (uint64_t)P->off[m]);
        S = P->ms = ms_open(P->n, m, nh, P->off, P->lits, P->kw, LP_TRY, P->seed, P->fx,
                            P->best >= 0 ? P->bx : NULL, nh && !P->weighted, lp_show, P, P->deadline);
        if (!S) { P->ended = 1; return 0; }
        S->clock = &P->clock; WORK_ADD(S->clock, S->work);   // opening already checked above
        if (nh) { S->p.max_tries_wo = UINT64_MAX; S->geo = LP_GEO; }
        if (P->fold) ms_fold_open(S);
    } else if (S->status == 3) { memcpy(S->val, P->bx, (size_t)P->n); S->init_set = 1; S->hard = 0; WORK_ADD(&P->clock, LP_W_VAR * (uint64_t)P->n); }   // no model of its own: its next start from the best (a try on the hard clauses alone dropped)
    else if ((uint64_t)P->best < S->best_cost) {
        uint64_t pass = ms_jump_pass(S, P->bx);   // by a pass: declined when it cannot end before the run's end
        if (pass && pass > lp_left(P)) taken = 0;
        else if (ms_jump(S, P->bx, pass, lp_end_at(P, S->work))) P->jumps++;
        else P->ended = 1;   // its flips cut at the run's end: the trajectory is not at the best, and the run is over
    }
    P->t_flip += lp_wall(P) - t;
    return taken;
}
// The slice: the trajectory continued until the clock reads `until`. Returns how far the best fell.
static double lp_flip_slice(void *ctx, uint64_t until) {
    LP *P = ctx; MS *S = P->ms; double t = lp_wall(P); int64_t b0 = P->best;
    if (!S || P->ended) return 0;   // not opened: the opening did not fit before the run's end; or the run is over
    if (until > P->wend) until = P->wend;   // no slice past the run's end
    P->slices++;
    S->run_end = P->wend == UINT64_MAX ? UINT64_MAX : S->work + (P->wend > lp_work(P) ? P->wend - lp_work(P) : 0);
    uint64_t at = S->work + (until - lp_work(P));
    S->slice_end = P->cycling ? at : UINT64_MAX;   // inside the cycle a try's start is not begun past the slice's end
    ms_go(S, 1ULL << 62, at, P->target);
    S->slice_end = UINT64_MAX;
    if (S->over) P->ended = 1;   // a weight update declined or cut at the run's end
    if (S->status != 3) lp_record_at(P, (int64_t)S->best_cost, P->fx, 1, S->t0 - P->t0 + S->best_time, lp_work(P) - S->work + S->best_work);   // status 3: the slice ended before the first flip
    P->t_flip += lp_wall(P) - t;
    return (double)(b0 - P->best);
}
// The kernel's two moves, one group of the loop, each with its own opening: 0 the conflict-driven moves (lp_moves);
// 1 the bound, ready once the polarity search is over and a totalizer fits (lp_level). Both read the best through the forced
// values, so neither has a hand-over. A slice that proves the best optimal ends the run (lp_stop).
static double lp_kslice(LP *P, int k, uint64_t until) {
    int64_t b0 = P->best;
    P->cd_open = P->open[k]; P->until = until;
    if (k == 0) P->done = !lp_moves(P, until);
    else while (lp_work(P) < until && !lp_over(P) && !lp_hit(P) && lp_level(P))
        if (lp_bound(P) == 0) { P->done = 1; break; }
    P->until = UINT64_MAX; P->open[k] = P->cd_open;
    return (double)(b0 - P->best);
}
static double lp_cd_slice(void *ctx, uint64_t until) { return lp_kslice(ctx, 0, until); }
static double lp_bound_slice(void *ctx, uint64_t until) { return lp_kslice(ctx, 1, until); }
static uint64_t lp_cd_opening(void *ctx) { return ((LP *)ctx)->open[0]; }   // the step a slice's end cut, at twice its work
static uint64_t lp_bound_opening(void *ctx) { return ((LP *)ctx)->open[1]; }
static int lp_bound_ready(void *ctx) { LP *P = ctx; return P->polo_off && lp_level(P); }
static uint64_t lp_clock(void *ctx) { return lp_work(ctx); }
// The fold as the loop's third move: folds into the best, while the clock is under `until`, the trajectory's last
// try's end state, the lowest model the conflict-driven side dropped since the last slice, and the trajectory's
// current state (ms_fold: the best takes every group of differing variables the other has lower without breaking a
// hard clause). The child is recorded as who 7; copies and folds are charged here.
static double lp_fold_slice(void *ctx, uint64_t until) {
    LP *P = ctx; MS *S = P->ms; int64_t b0 = P->best;
    if (!S || S->status == 3 || P->best < 0) return 0;
    int folds = 0;   // folds made in this slice: the first is made whatever its cost, a later one only if it fits before until
    for (int k = 0; k < 3 && lp_work(P) < until && !lp_over(P) && !lp_hit(P); k++) {
        const uint8_t *b = NULL; int bs = 0;
        if (k == 0 && S->kept_set) { b = S->kept; S->kept_set = 0; WORK_ADD(&P->clock, MS_W_SCAN * (uint64_t)S->n * S->kept_copies); S->kept_copies = 0; }
        else if (k == 1 && P->dset) { b = P->dx; P->dset = 0; WORK_ADD(&P->clock, LP_W_VAR * (uint64_t)P->n * P->dcopies); P->dcopies = 0; }
        else if (k == 2 && !S->hard) { b = S->val; bs = 1; }
        if (!b) continue;
        WORK_ADD(&P->clock, LP_W_VAR * (uint64_t)P->n); memcpy(P->cx, P->bx, (size_t)P->n);
        uint64_t now = lp_work(P), won = ms_fold(S, P->cx, b, bs, folds == 0 ? lp_left(P) : (now < until ? until - now : 0));
        if (S->f_skipped) { if (k == 0) S->kept_set = 1; else if (k == 1) P->dset = 1; break; }   // does not fit: pending for the next slice
        folds++;
        if (won) lp_record(P, P->best - (int64_t)won, P->cx, 7);
    }
    return (double)(b0 - P->best);
}
static int lp_stop(void *ctx) { LP *P = ctx; return (P->deadline != 0 && cpu_now() >= P->deadline) || lp_hit(P) || P->done || P->ended || (P->cd && P->cd->spent); }

// The first assignment as four moves of the loop:
//   search   the conflict-driven search by activity, no forced value; first slice LP_LUCKY of work (with the flip
//            move at most the cycle's longest, 1 / LOOP_CYCLES of the budget; without it, stalled when a slice ends
//            without a model); after a lucky assignment it keeps half of what was left. A model ends the stage.
//   flips    the flip trajectory (lp_flip_*) on the hard clauses alone, one try not restarted, by the break-count pick
//            (ms_prob); first slice LP_FIRST_SLICE; a fall is the least count of false hard clauses halved
//            (progress to none on a log scale), and LP_FIRST_PATIENCE slices in a row without one stall it (loop.c's
//            wait, doubled at each return that brings none); asked only while there is no assignment. Its model ends
//            the stage, and the trajectory goes on from it.
//   lucky    the lucky passes (cd.c), made once; its assignment does not end the stage.
//   ordered  the search in index order from every variable false, the target forgotten, for LP_ORDERED of work; the
//            search's activities, and without a model its values and target, are put back after it. A model ends
//            the stage. Made once while there is no assignment where the cost is binary (P->bits: the objective a
//            number written in bits by the hard clauses, as a translation of an arithmetic model gives it, whose
//            variables come before those that follow from them); elsewhere asked only until the best first falls.
// The last two are asked once the search has had LP_LUCKY of work.
// A model of a search, an assignment at the target, the budget, or the formula refuted ends the stage. With the flip move the cycle starts at two
// LP_FIRST_SLICE and doubles after each slice of the search up to the main loop's (so the wait for a model either side
// would find alone is at most a few times that), and the yield is off (the search has no fall before the model that
// ends the stage); without it, one slice each, uncut.
typedef struct { LP *P; uint64_t end; double until; int r, found, refuted, flips; uint64_t cdw; Loop *L; double cmax; uint32_t mark; int dry, smark; } LPFirst;   // cdw: the search's work; the stage's loop and its longest cycle; the flip move's least at its last fall, its slices since
static double lpf_search(void *ctx, uint64_t until) {
    LPFirst *F = ctx; LP *P = F->P; CD *S = P->cd;
    if (lp_over(P)) { F->r = -1; return 0; }
    uint64_t lim = until == UINT64_MAX ? UINT64_MAX : S->work + (until - lp_work(P));   // the loop's count in the kernel's own
    if (F->end && F->end < lim) lim = F->end;
    if (lim == UINT64_MAX) lim = 0;
    S->run_end = lp_end_at(P, S->work);
    uint64_t w0 = S->work;
    F->r = uhps_cd_solve(S, NULL, 0, -1, lim, F->until);
    F->cdw += S->work - w0;
    if (F->flips && 2 * F->L->cycle <= F->cmax) F->L->cycle *= 2;
    if (F->r == 0) { F->refuted = 1; return 0; }
    if (F->r != 1) {   // a fall: the variables its longest conflict-free trail leaves open halved (the flips' measure on its side)
        int open = S->n - S->most;
        if (2 * open > F->smark) return 0;
        double fell = F->smark - open; F->smark = open;
        return fell;
    }
    uhps_cd_model(S, P->x); lp_orig(P); lp_record(P, lp_mask(P, P->xo, P->xsat), P->xo, 0);
    F->found = 1;
    return 1;
}
static int lpf_search_stalled(void *ctx) { LPFirst *F = ctx; return F->r == -1 && !F->flips; }
static int lpf_late_ready(void *ctx) { LPFirst *F = ctx; return !F->flips || F->cdw >= (uint64_t)LP_LUCKY; }
static int lpf_ordered_ready(void *ctx) { LPFirst *F = ctx; return lpf_late_ready(ctx) && F->P->best < 0; }
static double lpf_flips(void *ctx, uint64_t until) {
    LPFirst *F = ctx; LP *P = F->P; MS *S = P->ms;
    if (!S) return 0;   // declined: its opening does not fit before the run's end
    uint32_t l0 = S->fh_least;
    S->max_flips = 1ULL << 62;   // one try on the hard clauses, by the break-count pick
    if (!S->prob) ms_prob_open(S);
    lp_flip_slice(P, until);
    if (P->best >= 0) { F->found = 1; return INFINITY; }
    if (S->fh_least == MS_NONE) return 0;
    if (l0 != MS_NONE && 2 * (uint64_t)S->fh_least > F->mark) { F->dry++; return 0; }
    double fell = l0 == MS_NONE ? INFINITY : (double)(F->mark - S->fh_least);   // a first count, or the least at most half the last fall's
    F->mark = S->fh_least; F->dry = 0;
    // a fall: the trajectory's assignment the search's saved values (walk rephasing, here at the loop's falls)
    int kn = P->kn;
    for (int v = 0; v < kn; v++) P->x[v] = S->val[P->el ? P->el->k2o[v] : v];
    uhps_cd_rephase(P->cd, P->x, kn);
    WORK_ADD(&P->clock, LP_W_VAR * (uint64_t)kn);
    return fell;
}
static int lpf_flips_stalled(void *ctx) { return ((LPFirst *)ctx)->dry >= LP_FIRST_PATIENCE; }
static int lpf_flips_take(void *ctx) { LP *P = ((LPFirst *)ctx)->P; return P->ms ? 1 : lp_flip_take(P); }   // opened once; no hand-over before a model
static int lpf_flips_ready(void *ctx) { return ((LPFirst *)ctx)->P->best < 0; }
static uint64_t lpf_flips_opening(void *ctx) { return lp_flip_opening(((LPFirst *)ctx)->P); }
static double lpf_lucky(void *ctx, uint64_t until) {
    LPFirst *F = ctx; LP *P = F->P; CD *S = P->cd; (void)until;
    if (!cd_lucky_until(S, lp_end_at(P, S->work))) return 0;   // cut at the run's end: no assignment
    uhps_cd_model(S, P->x); lp_orig(P); lp_record(P, lp_mask(P, P->xo, P->xsat), P->xo, 6);
    if (F->end) F->end = S->work + (F->end - S->work) / 2;   // the search keeps half of what is left
    if (F->until != 0) F->until = cpu_now() + (F->until - cpu_now()) / 2;
    return 1;
}
static double lpf_ordered(void *ctx, uint64_t until) {
    LPFirst *F = ctx; LP *P = F->P; CD *S = P->cd; (void)until;
    uint64_t o_end = S->work + (uint64_t)LP_ORDERED;
    if (F->end && F->end < o_end) o_end = F->end;
    int n = S->n, tl = S->target_len;
    uint8_t *keep = P->scratch = malloc(2 * (size_t)n);   // the search's values and target, put back without a model
    double *act = P->aux = malloc((size_t)(n + 1) * sizeof *act);   // its activities, put back (uhps_cd_order)
    memcpy(keep, S->phase, (size_t)n); memcpy(keep + n, S->target, (size_t)n);
    memset(S->phase, 0, (size_t)n); memset(S->target, 2, (size_t)n); S->target_len = 0;
    WORK_ADD(&P->clock, 3 * LP_W_VAR * (uint64_t)n);
    uhps_cd_order(S, 1, act);
    S->run_end = lp_end_at(P, S->work);
    int r = uhps_cd_solve(S, NULL, 0, -1, o_end, P->deadline);
    uhps_cd_order(S, 0, act);
    if (r != 1) { memcpy(S->phase, keep, (size_t)n); memcpy(S->target, keep + n, (size_t)n); S->target_len = tl; WORK_ADD(&P->clock, 2 * LP_W_VAR * (uint64_t)n); }
    lp_release(P);
    if (r == 0) { F->refuted = 1; return 0; }
    if (r != 1) return 0;
    uhps_cd_model(S, P->x); lp_orig(P); lp_record(P, lp_mask(P, P->xo, P->xsat), P->xo, 0);
    F->found = 1;
    return 1;
}
static int lpf_stop(void *ctx) { LPFirst *F = ctx; return F->found || F->refuted || lp_hit(F->P) || lp_over(F->P); }   // a lucky assignment at the target ends it too
static uint64_t lpf_clock(void *ctx) { return lp_work(((LPFirst *)ctx)->P); }

static _Thread_local const int64_t *lp_sort_w;
static int lp_by_weight(const void *a, const void *b) {   // heavier first, then by index
    int32_t i = *(const int32_t *)a, j = *(const int32_t *)b; int64_t x = lp_sort_w[i], y = lp_sort_w[j];
    return x > y ? -1 : x < y ? 1 : (i > j) - (i < j);
}

// n variables, m clauses, the nh hard ones first, as literal ranges off[m + 1] into lits (a literal is 2 v + negated);
// sw the soft clauses' positive weights in their order, NULL when every one is 1; no clause empty or with a repeated
// variable. The cost is the weight of the soft clauses falsified; where every soft clause has the same weight, the
// count of those falsified is minimised and the costs given out are times that weight. With weights that differ the
// bound's totalizer counts a soft clause as many times as its weight over the weights' greatest common divisor (so
// the bound exists where the weights are small integers), the passes hold the heaviest soft clauses first and come
// before the bound, the flip kernel runs its weighted rules, and a core adds its lightest clause to the lower bound.
// Runs until `work` units of work are counted (0: no limit), the absolute process CPU deadline (0: none), a
// feasible assignment of cost at most target, or the proof that the best is optimal; writes the best
// assignment to best_out (0/1 per variable) and returns its cost, -1 if no assignment satisfying the hard clauses was
// found. trace: the first ntrace improvements as (seconds, cost, who: 0 first model, 1 flip, 2 polarity search, 3 pass,
// 4 bound, 5 cores, 6 a lucky assignment as the first, 7 the fold). flags: LP_F_*. stats[20]: 0 flips, 1 conflicts, 2 propagations, 3 proven optimal (or the hard clauses refuted), 4 seconds at the best,
// the work 5 in all, 6 of the flip side, 7 of the conflict-driven side, 8 of the loop itself, 9 at the best, 10 flip
// slices, 11 conflict-driven calls, 12 their models, the flip trajectory's 13 moves to the other side's assignment,
// 14 tries, 15 starts from a random assignment, 16 own best cost (-1: none), 17 seconds in flip slices, 18 in
// conflict-driven calls, 19 improvements.
static void lp_search(LP *P, int n, int m, int nh, const int32_t *off, const int32_t *lits, const int64_t *sw, int weighted, uint64_t work, double deadline, int64_t target,
                      uint64_t seed, int flags, double *trace, long ntrace) {
    if (setjmp(P->clock.limit.stop)) {
        P->ended = 1;
        MS *F = P->ms;
        if (F && F->status != 3 && (P->best < 0 || (int64_t)F->best_cost < P->best))
            lp_record_at(P, (int64_t)F->best_cost, P->fx, 1, F->t0 - P->t0 + F->best_time, lp_work(P) - F->work + F->best_work);
        return;
    }
    int ns = m - nh;
    CD *S = NULL;
    EL *E = NULL;
    P->n = n; P->nh = nh; P->ns = ns; P->off = off; P->lits = lits; P->target = target; P->sw = sw;
    P->weighted = weighted; P->deadline = deadline; P->best = -1;
    P->unit = 1;
    if (sw && !P->weighted) {   // one weight: the unweighted formula, its target floored in units of that weight
        if (ns) P->unit = sw[0];
        P->sw = sw = NULL; P->target = target / P->unit - (target % P->unit < 0);
    }
    P->gcd = 1; P->nleaf = ns; P->lv_no = -1;
    if (P->weighted) {   // the totalizer's leaves: a soft clause counted weight/gcd times
        int64_t g = 0; double leaves = 0;
        for (int s = 0; s < ns && g != 1; s++) {
            if (cpu_poll(deadline, s)) return;
            int64_t x = sw[s], y = g; while (y) { int64_t t = x % y; x = y; y = t; } g = x;
        }
        for (int s = 0; s < ns; s++) leaves += (double)(sw[s] / g);
        P->gcd = g; P->nleaf = leaves < 4e18 ? (int64_t)leaves : INT64_MAX / 4;
    }
    P->gcd0 = P->gcd; P->nleaf0 = P->nleaf;
    if (P->weighted) {   // a binary cost (read at no counted work)
        P->bits = ns <= 62;
        for (int s = 0; s < ns && P->bits; s++) { int64_t q = sw[s] / P->gcd; P->bits = off[nh + s + 1] - off[nh + s] == 1 && (q & (q - 1)) == 0; }
        for (int s = 0; s < ns && P->bits; s++) for (int t = s + 1; t < ns && P->bits; t++) P->bits = sw[s] != sw[t];
    }
    P->t0 = wall_now(); P->wend = work ? work : UINT64_MAX; P->clock.limit.end = P->wend; P->seed = seed; P->rng = (seed << 1) | 1;
    P->softlits = off[m] - off[nh];
    P->trace = trace; P->ntrace = ntrace; P->root = -1; P->shown = -1; P->call_end = UINT64_MAX; P->until = UINT64_MAX;
    size_t sz = (size_t)ns + 1;
    P->fold = !(flags & (LP_F_CD | LP_F_FLIP));   // the fold is a move where both kernels run
    P->alone = (flags & LP_F_FLIP) != 0; P->asis = (flags & LP_F_ASIS) != 0;
    if (P->fold) { P->dx = malloc((size_t)n + 1); P->cx = malloc((size_t)n + 1); }
    P->bx = malloc((size_t)n + 1); P->fx = malloc((size_t)n + 1); P->xo = malloc((size_t)n + 1); P->x = malloc((size_t)n + sz); P->pref = malloc((size_t)n + sz);
    P->bsat = malloc(sz); P->xsat = malloc(sz); P->csat = malloc(sz); P->osat = malloc(sz);
    P->as = malloc(((size_t)n + sz) * sizeof *P->as); P->rem = malloc(sz * sizeof *P->rem);
    P->order = malloc(sz * sizeof *P->order); P->ord = malloc(sz * sizeof *P->ord);
    P->held = malloc(sz * sizeof *P->held); P->tmp = malloc(sz * sizeof *P->tmp);
    for (int s = 0; s < ns; s++) P->order[s] = s;
    if (P->weighted) {
        lp_sort_w = sw;
        if (!sort_polled(P->order, (size_t)ns, sizeof *P->order, lp_by_weight, deadline)) return;
    }
    P->relaxed = calloc(sz, 1); P->cas = malloc(sz * sizeof *P->cas);

    // without a hard clause the first assignment is the flip kernel's, from its own start, at once
    LoopMove flip_move = {"flips", P, lp_flip_slice, lp_flip_take, NULL, LP_FLIP_LEAST}, fold_move = {"fold", P, lp_fold_slice, NULL, NULL, 0},
             cd_move = {"conflict-driven", P, lp_cd_slice, .opening = lp_cd_opening, .group = 1},
             bound_move = {"bound", P, lp_bound_slice, .ready = lp_bound_ready, .opening = lp_bound_opening, .group = 1};
    flip_move.opening = lp_flip_opening;   // the uncut steps, added to its slice (loop.c)
    Loop Lo;
    if (!nh && !(flags & LP_F_CD) && !lp_over(P)) {   // one slice of the flip move before the cycle (its books start with the cycle, below)
        loop_init(&Lo, lp_clock, lp_stop, P, LP_SEC, P->wend, &flip_move, 1);
        loop_slice(&Lo, &flip_move, LP_CYCLE * 0.5);
    }
    // the preprocessing of the hard clauses (cd_elim.c), every variable of a soft clause frozen
    if (lp_over(P)) return;
    P->kn = n;
    if (nh) {
        uint8_t *frozen = calloc((size_t)n + 1, 1);
        for (int32_t q = off[nh]; q < off[m]; q++) frozen[lits[q] >> 1] = 1;
        // the parity constraints among the hard clauses solved as a linear system first (cd_xor.c): the units and
        // equalities it gives are clauses implied by the hard ones, handed to the preprocessing with them
        int32_t *xoff, *xlits, *hoff = NULL, *hlits = NULL; uint64_t xw = 0;
        int nx = xr_run(n, nh, off, lits, &xoff, &xlits, &xw, lp_left_in(P, LP_W_VAR), deadline);
        WORK_ADD(&P->clock, LP_W_VAR * xw);
        if (nx < 0) { nx = 0; P->ended = 1; }   // cut at the run's end: nothing after it is begun
        if (nx) {
            hoff = malloc(((size_t)nh + nx + 1) * sizeof *hoff); hlits = malloc(((size_t)off[nh] + xoff[nx]) * sizeof *hlits);
            memcpy(hoff, off, ((size_t)nh + 1) * sizeof *hoff); memcpy(hlits, lits, (size_t)off[nh] * sizeof *hlits);
            for (int c = 1; c <= nx; c++) hoff[nh + c] = off[nh] + xoff[c];
            memcpy(hlits + off[nh], xlits, (size_t)xoff[nx] * sizeof *hlits);
            free(xoff); free(xlits);
        }
        if (!lp_over(P)) {
            E = P->el = el_run(n, nh + nx, nx ? hoff : off, nx ? hlits : lits, frozen, lp_left_in(P, LP_W_ELIM), deadline);
            P->kn = E->kn; WORK_ADD(&P->clock, LP_W_ELIM * E->work);
            if (E->cut) P->ended = 1;
        }
        free(hoff); free(hlits);
        if (!E) free(frozen);
        if (lp_over(P)) return;
    }
    int kn = P->kn;
    S = P->cd = cd_new(kn + ns, deadline);
    S->clock = &P->clock;
    int32_t *buf = NULL; int cap = 0;
    uint64_t loaded = 0;
    #define LP_LOAD_CUT() cpu_poll(deadline, loaded++)
    int cut = S->cut || lp_over(P);
    if (!cut && E && !E->ok) uhps_cd_add(S, NULL, 0);
    else if (!cut && E) for (uint64_t at = 0; at < E->na && !(cut = LP_LOAD_CUT()); ) {   // the clauses left, over the kernel's variables
        if (E->arena[at] == EL_FILL) { at++; continue; }
        uint32_t *h = E->arena + at, k = h[0] >> EL_SHIFT;
        at += 2 + k;
        if (h[0] & EL_DEAD) continue;
        GROW(buf, cap, k); P->scratch = buf;
        for (uint32_t i = 0; i < k; i++) buf[i] = 2 * E->o2k[h[2 + i] >> 1] + (int32_t)(h[2 + i] & 1);
        uhps_cd_add(S, buf, (int)k);
    }
    for (int s = 0; s < ns && !cut && !(cut = LP_LOAD_CUT()); s++) {   // a soft clause with a literal fixed true is left out, its literals fixed false dropped
        int k = 0, sat = 0;
        GROW(buf, cap, off[nh + s + 1] - off[nh + s] + 1); P->scratch = buf;
        for (int32_t q = off[nh + s]; q < off[nh + s + 1] && !sat; q++) {
            int32_t l = lits[q];
            if (!E) buf[k++] = l;
            else if (E->val[l] == 1) sat = 1;
            else if (E->val[l] == 2) buf[k++] = 2 * E->o2k[l >> 1] + (l & 1);
        }
        if (sat) continue;
        buf[k] = 2 * (kn + s);
        uhps_cd_add(S, buf, k + 1);
    }
    lp_release(P);
    if (!cut) cut = LP_LOAD_CUT();
    #undef LP_LOAD_CUT
    if (cut) P->ended = 1;
    if (E) el_trim(E);
    // the first model: the stages of the first assignment as moves of the loop (above)
    if (P->best < 0) {
        int fl = !(flags & LP_F_CD);   // the flip move, where the flip side runs
        LPFirst F = {P, P->wend == UINT64_MAX ? 0 : S->work + (P->wend - lp_work(P)), P->deadline, -1, 0, 0, fl, 0, .mark = MS_NONE, .smark = S->n};
        F.cmax = P->wend == UINT64_MAX ? LP_CYCLE : fmin(LP_CYCLE, (double)lp_left(P) / LP_SEC / LOOP_CYCLES);
        LoopMove st[4] = {{"search", &F, lpf_search, NULL, lpf_search_stalled, 0, fl ? fmin((double)LP_LUCKY / LP_SEC, F.cmax) : (double)LP_LUCKY / LP_SEC},
                          {"flips", &F, lpf_flips, lpf_flips_take, lpf_flips_stalled, LP_FLIP_LEAST, LP_FIRST_SLICE, .ready = lpf_flips_ready, .opening = lpf_flips_opening},
                          {"lucky", &F, lpf_lucky, NULL, NULL, 0, 0, 1, 0, lpf_late_ready},
                          {"ordered", &F, lpf_ordered, NULL, NULL, 0, 0, 1, !P->bits, lpf_ordered_ready}};
        if (!fl) st[1] = st[2], st[2] = st[3];
        Loop Lf;
        loop_init(&Lf, lpf_clock, lpf_stop, &F, LP_SEC, P->wend, st, (LP_LUCKY ? 3 : 1) + fl);
        Lf.cycle = fl ? 2 * LP_FIRST_SLICE : INFINITY; Lf.midstop = 1;
        if (fl) Lf.yield = 0;
        F.L = &Lf;
        if (!lp_over(P)) loop_run(&Lf);
        P->t_cd = lp_wall(P); P->refuted = F.refuted;
    }
    if (P->best >= 0) {
        // LP_F_FLIP: the flip move alone. LP_F_CD: the kernel's two moves alone.
        LoopMove mv[4]; int nm = 0;
        if (!(flags & LP_F_CD)) mv[nm++] = flip_move;
        if ((flags & LP_F_CD) || !(flags & LP_F_FLIP)) { mv[nm++] = cd_move; mv[nm++] = bound_move; }
        if (P->fold) mv[nm++] = fold_move;
        loop_init(&Lo, lp_clock, lp_stop, P, LP_SEC, P->wend, mv, nm);
        Lo.cycle = LP_CYCLE; P->cycling = 1; loop_run(&Lo);
    }
}

static int64_t lp_run(int n, int m, int nh, const int32_t *off, const int32_t *lits, const int64_t *sw, int weighted, uint64_t work, double deadline, int64_t target,
                      uint64_t seed, int flags, uint8_t *best_out, double *trace, long ntrace, double *stats) {
    LP L = {0}, *P = &L;
    lp_search(P, n, m, nh, off, lits, sw, weighted, work, deadline, target, seed, flags, trace, ntrace);
    CD *S = P->cd;
    if (P->best >= 0) memcpy(best_out, P->last ? P->last : P->bx, (size_t)n);
    if (stats) {
        MS *F = P->ms;
        uint64_t own = lp_work(P) - (S ? S->work : 0) - (F ? F->work : 0);
        double st[20] = {F ? (double)F->total_flips : 0, S ? (double)S->conflicts : 0, S ? (double)S->props : 0, P->done || P->best == 0 || P->refuted, P->t_best, (double)lp_work(P), F ? (double)F->work : 0,
                         S ? (double)S->work : 0, (double)own, (double)P->w_best, (double)P->slices, (double)P->calls, (double)P->models, (double)P->jumps,
                         F ? (double)(F->tries + (uint64_t)(F->in_try || F->hard)) : 0, F ? (double)F->nrandom : 0,
                         F && F->status != 3 ? (double)(F->best_cost * (uint64_t)P->unit) : -1, P->t_flip, P->t_cd, (double)P->ktrace};
        memcpy(stats, st, sizeof st);
    }
    int64_t best = P->best >= 0 ? P->best * P->unit : -1;
    if (P->ms) ms_close(P->ms);
    if (S) uhps_cd_free(S);
    if (P->el) el_free(P->el);
    lp_release(P);
    free(P->fx); free(P->xo); free(P->kw); free(P->dx); free(P->cx);
    free(P->bx); free(P->x); free(P->pref); free(P->bsat); free(P->xsat); free(P->csat); free(P->osat); free(P->as); free(P->rem);
    free(P->order); free(P->ord); free(P->held); free(P->tmp); free(P->relaxed); free(P->cas);
    return best;
}

// The soft clauses given as relaxations: a soft unit u whose variable is in no other soft clause and in one hard
// clause, there as not u, is that clause's other literals as a soft clause of u's weight (u true only where they
// hold). rel[s] is the hard clause soft clause s stands for, -1 where none; returns how many. Read at no counted work.
static int lp_relaxations(int n, int m, int nh, const int32_t *off, const int32_t *lits, int32_t *rel, double deadline) {
    uint8_t *cnt = calloc((size_t)n + 1, 1), *used = calloc((size_t)nh + 1, 1);
    int32_t *hc = malloc(((size_t)n + 1) * sizeof *hc);
    memset(hc, 0xff, ((size_t)n + 1) * sizeof *hc);
    int r = 0;
    for (int c = 0; c < m; c++) {
        if (cpu_poll(deadline, c)) goto close;
        for (int32_t q = off[c]; q < off[c + 1]; q++) { int v = lits[q] >> 1; if (cnt[v] < 3) cnt[v]++; if (c < nh) hc[v] = c; }
    }
    for (int s = 0; s < m - nh; s++) {
        if (cpu_poll(deadline, s)) goto close;
        rel[s] = -1;
        if (off[nh + s + 1] - off[nh + s] != 1) continue;
        int32_t u = lits[off[nh + s]], c = hc[u >> 1];
        if (cnt[u >> 1] != 2 || c >= nh || c < 0 || used[c] || off[c + 1] - off[c] < 2) continue;
        int k = off[c];
        while ((lits[k] >> 1) != (u >> 1)) k++;
        if (lits[k] != (u ^ 1)) continue;
        rel[s] = c; used[c] = 1; r++;
    }
close:
    free(cnt); free(used); free(hc);
    return r;
}

// The entry, as lp_run above: with unequal soft weights the relaxations read back first (not with LP_F_ASIS), the
// variables set after the run; with equal weights lp_run on the formula as given
int64_t uhps_maxsat_solve(int n, int m, int nh, const int32_t *off, const int32_t *lits, const int64_t *sw, uint64_t work, double seconds, int64_t target,
                         uint64_t seed, int flags, uint8_t *best_out, double *trace, long ntrace, double *stats) {
    double deadline = seconds > 0 ? cpu_now() + seconds : 0;
    int ns = m - nh, r = 0, weighted = 0;
    int32_t *rel = NULL, *noff = NULL, *nlits = NULL;
    uint8_t *gone = NULL;
    int64_t best = -1;
    if (stats) { memset(stats, 0, 20 * sizeof *stats); stats[16] = -1; }
    for (int s = 0; sw && s < ns && !weighted; s++) {
        if (cpu_poll(deadline, s)) return -1;
        weighted = sw[s] != sw[0];
    }
    if (weighted && nh && !(flags & LP_F_ASIS)) {
        rel = malloc((size_t)ns * sizeof *rel);
        r = lp_relaxations(n, m, nh, off, lits, rel, deadline);
        if (cpu_poll(deadline, 0)) goto close;
        if (r == nh) r = 0;   // retain an all-relaxation formula so the hard search can prove the optimum
    }
    if (!r) {
        free(rel);
        return lp_run(n, m, nh, off, lits, sw, weighted, work, deadline, target, seed, flags, best_out, trace, ntrace, stats);
    }
    // the formula with each relaxation's hard clause dropped and its soft unit replaced by the clause's other literals
    noff = malloc(((size_t)m - r + 1) * sizeof *noff); nlits = malloc((size_t)off[m] * sizeof *nlits);
    gone = calloc((size_t)nh + 1, 1);
    for (int s = 0; s < ns; s++) if (rel[s] >= 0) gone[rel[s]] = 1;
    int c2 = 0; int32_t q2 = 0;
    noff[0] = 0;
    for (int c = 0; c < nh; c++) {
        if (cpu_poll(deadline, c)) goto close;
        if (gone[c]) continue;
        for (int32_t q = off[c]; q < off[c + 1]; q++) nlits[q2++] = lits[q];
        noff[++c2] = q2;
    }
    for (int s = 0; s < ns; s++) {
        if (cpu_poll(deadline, s)) goto close;
        int c = rel[s] >= 0 ? rel[s] : nh + s;
        int32_t v = lits[off[nh + s]] >> 1;
        for (int32_t q = off[c]; q < off[c + 1]; q++) if (rel[s] < 0 || (lits[q] >> 1) != v) nlits[q2++] = lits[q];
        noff[++c2] = q2;
    }
    best = lp_run(n, m - r, nh - r, noff, nlits, sw, weighted, work, deadline, target, seed, flags, best_out, trace, ntrace, stats);
    if (best >= 0)   // each relaxation variable true where its clause holds
        for (int s = 0; s < ns; s++) {
            if (rel[s] < 0) continue;
            int32_t u = lits[off[nh + s]], sat = 0;
            for (int32_t q = noff[nh - r + s]; q < noff[nh - r + s + 1] && !sat; q++) sat = lit_true(best_out, nlits[q]);
            best_out[u >> 1] = (uint8_t)(sat ? !(u & 1) : (u & 1));
        }
close:
    free(rel); free(noff); free(nlits); free(gone);
    return best;
}
