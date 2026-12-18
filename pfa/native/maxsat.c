// (Weighted partial) Max-SAT: an assignment of n Boolean variables; the hard clauses must hold, the energy is the
// weight of the soft clauses falsified. The state keeps per clause the count of its true literals and the XOR of
// their variables (the one variable satisfying it when that count is one), per variable its score (the weighted
// change in falsified clauses if it flips, positive when flipping helps) and the hard clauses it alone satisfies, the
// variables of positive score as a list with positions, and the falsified hard and soft clauses as two lists with
// positions, so a flip's update is one pass over the variable's clauses. The kernel is noSAT-MaxSATv3's (Lübke, MSE
// 2024), the NuWLS-c-2023 local search without a SAT solver: the variable of greatest score, sampled from the
// positive-score list when that list is longer than the sample size (best from multiple selections), ties to the
// first drawn; at a local optimum every falsified hard clause's weight rises by h_inc and, when every hard clause
// holds, every soft clause's by its increment (its weight over the mean weight in the weighted case), and a falsified
// clause is drawn at random, hard first, and its least-flipped variable is flipped. A try is max_flips flips from a
// start by decimation (unit propagation with random choices, best-of-sample on the variables longest unassigned in
// the previous decimation) of the best assignment, or of a random one after three tries without improvement; a try
// that improved continues without a restart.
// ms_open builds the state, ms_go runs it to a limit and returns with everything kept, so a run can be continued;
// ms_close frees it. Partial formulas start directly from a feasible assignment or solve the hard clauses first.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"
#include "loop.c"                 // loop_past: the one test of a step past the run's end
#include "fold_one.c"
#include "fw.c"

#define MS_NONE UINT32_MAX

static inline int ms_poll(double deadline, uint64_t i) {
    return deadline && !(i & 4095) && cpu_now() >= deadline;
}

// A large sort can consume the whole deadline. Sort short runs and poll while merging them.
static int ms_sort(void *a, size_t n, size_t width, int (*cmp)(const void *, const void *), double deadline) {
    if (!deadline) { qsort(a, n, width, cmp); return 1; }
    size_t run = 4096;
    uint8_t *src = a;
    for (size_t i = 0; i < n; i += run) {
        if (cpu_now() >= deadline) return 0;
        qsort(src + i * width, n - i < run ? n - i : run, width, cmp);
    }
    if (n <= run) return 1;
    uint8_t *tmp = malloc(n * width), *dst = tmp;
    for (; run < n; run *= 2) {
        for (size_t base = 0; base < n; base += 2 * run) {
            size_t i = base, j = base + run, mid = j, end = j + run < n ? j + run : n;
            for (size_t k = base; k < end; k++) {
                if (ms_poll(deadline, k)) { free(tmp); return 0; }
                size_t from = j >= end || (i < mid && cmp(src + i * width, src + j * width) <= 0) ? i++ : j++;
                memcpy(dst + k * width, src + from * width, width);
            }
        }
        uint8_t *swap = src; src = dst; dst = swap;
    }
    if (src != a) memcpy(a, src, n * width);
    free(tmp);
    return 1;
}

// Both searches charge the same clock. Their own counts still determine slice ends and the work breakdown.
typedef struct { WorkLimit limit; uint64_t work; } SatClock;
static inline void sat_charge(SatClock *clock, uint64_t *count, uint64_t cost) {
    if (clock) WORK_ADD(clock, cost);
    *count += cost;
}

enum { MS_BACK = 54 };
typedef struct {
    SatClock *clock;
    uint32_t n, m, nh;             // variables, clauses in use (hard first), hard clauses
    const int32_t *off, *lits;     // clauses as literal ranges: lits[off[c]..off[c+1]), a literal 2v + negated
    const int64_t *w;              // original weights, 0 for hard
    int32_t *voff;                 // per variable the range of occurrences in vcl (CSR), in clause order
    uint32_t *vcl;                 // 2 * clause + negated
    uint8_t *val;                  // the assignment
    uint64_t *cw, *tuned;          // clause weights (fixed point), the soft increments
    struct MSCl { uint32_t nsat, satx; } *cl;   // per clause its true literals and the XOR of their variables (the one
                                                // satisfying variable when nsat == 1), side by side for the flip's pass
    uint32_t *brk;                 // per variable the hard clauses it alone satisfies (ms_prob's break count)
    int64_t *score;
    uint32_t *dec, *decpos, ndec;                   // positive-score variables
    uint32_t *fh, nfh, *fs, nfs;                    // falsified hard and soft clauses
    uint32_t *fpos;                                 // position of each false clause in its list, hard for c < nh
    uint32_t *hw, *hwpos, nhw;                      // soft clauses of raised weight (non-partial only)
    // the soft rise kept lazily (weighted partial, ms_rise) while the soft clauses the eager rises visit outnumber the
    // occurrences the flips visit MS_LAZY-fold (sv, fo): a soft clause's weight is cw + rises * tuned; a variable's
    // score lacks (rises - rv) * (ka - kr) until brought up to date (ms_due), ka the increments of the false soft
    // clauses it is in, kr those of the soft clauses it alone satisfies; every variable of the positive-score list is up
    // to date. A variable of ka > 0 is either in the heap hpq by key, the rise its score turns positive at (kr = 0), or
    // in the list mxl (kr > 0). Either way the same scores: only the CPU differs
    int lazy; uint64_t rises, sv, fo, *ev;          // ev: a rise's list moves
    struct MSLz { uint64_t rv, kr, ka, key; uint32_t hp, mx; } *lz;
    uint32_t *hpq, nhp, *mxl, nmx, *rep;
    int32_t *svoff;                                // per variable the first soft occurrence in vcl
    uint64_t *flips;                                // flip counts
    uint64_t cost;                                  // weight of the soft clauses falsified now
    // decimation
    uint32_t *un, *unpos, nun;                      // unassigned variables
    struct MSUnit { uint32_t c; int32_t lit; } *unit;
    uint32_t *upos, nunit;                          // a unit clause's index and the number of units
    uint32_t *prevdec;                              // the step a variable was assigned at in the previous decimation
    uint32_t *cnl;                                 // literals left, zero for a removed clause
    // parameters (nsms_params)
    int partial, weighted;
    uint64_t bms, hinc, sinc, sprob, scoef, soff, max_tries_wo;
    unsigned shift;
    // the result
    uint8_t *best; uint64_t best_cost; int status;  // 0 optimum, 1 feasible, 3 infeasible
    uint64_t total_flips, budget, tries; double best_time;
    uint64_t work, work_end, best_work;             // the work counted (MS_W_*), ms_go's limit on it, the work at the best
    uint64_t run_end;              // the run's end in this count (UINT64_MAX: none): a try's start is not begun past it
    uint64_t slice_end;            // the end of the caller's slice in this count (UINT64_MAX: none): likewise
    int over;                      // a weight update was declined or cut at the run's end: the run is over
    uint64_t rng;
    double t0, until; uint64_t polled;              // opened at (wall_now), CPU deadline and work at the last clock read
    // the trajectory's place between calls of ms_go
    int own;                       // the try under way improved the best by its own flips (a move to the other side's assignment does not count)
    uint64_t geo, cap_flips;        // tries of geo * 4^(tries without improvement) flips, at most cap_flips (0: every try max_flips)
    uint64_t max_flips, f, wo, avg;                 // flips of a try, flips into the try under way, tries without improvement, the mean soft weight
    uint64_t total; uint32_t nsoft; int big;        // the soft weights' sum and count; the sum past 2^31 (ms_share)
    int reuse, skip, in_try;                        // a decimation was made, the try improved (no restart after it), a try is under way
    int hard; uint64_t hf, nrandom;                 // a try of ms_solve_hard is under way, its flips; starts from a random assignment
    uint32_t fh_least;                              // the fewest hard clauses false in any state of ms_solve_hard (MS_NONE: none yet)
    int prob; double ptab[5][65], *pw;              // ms_solve_hard picks by probSAT's rule (ms_prob); its weights by clause length and break count; a clause's candidates
    int init_set;                  // a given start assignment stands in for the first random one
    uint64_t *stamp;               // the flip a variable was last flipped at (unweighted partial only)
    double *cscore, discount[MS_BACK]; uint32_t *ctimes, sel[MS_BACK]; uint64_t ltimes, pre_cost;   // the bandit
    void (*on_best)(void *, int64_t); void *on_ctx;   // called with the cost the moment a better feasible assignment is recorded
    // the fold (ms_fold, opened by ms_fold_open): its arrays, the state each try ends in (kept), the copies made
    PfaFold *F; int32_t *fdv; int64_t *fgain; uint8_t *fbad, *kept; int kept_set, f_skipped; uint64_t kept_copies;
    uint32_t *fstamp;              // per clause, the fold's pass that read it last (pfa_fold_term_once)
} MS;

// The work counted (S->work), the search's clock, per: flip, occurrence of the flipped variable, literal of a clause
// scanned, variable sampled or scanned at the pick, soft clause of the weight update, literal of a pass over the whole
// formula. Same unit as cd.c's CD_W_*.
#define MS_W_FLIP 30
#define MS_W_OCC 10
#define MS_W_SCAN 1
#define MS_W_PICK 4
#define MS_W_SOFT 4
#define MS_W_PASS 16
#define MS_LAZY 16                // the soft rise lazy past this many soft clauses visited per occurrence flipped
#define MS_CACHED 131072          // clauses whose state (8 bytes each) fits a 1 MB cache
#define MS_WORK(S, K, cnt) sat_charge((S)->clock, &(S)->work, MS_W_##K * (uint64_t)(cnt))

static inline uint32_t ms_rnd(MS *S, uint32_t n) { return (uint32_t)(((rng_next(&S->rng) >> 32) * (uint64_t)n) >> 32); }
static inline int ms_coin(MS *S, uint64_t bias) { return ms_rnd(S, 100000000u) < bias; }   // bias in 1e-8

static inline uint32_t ms_var(int32_t lit) { return (uint32_t)lit >> 1; }
static inline int ms_true(const MS *S, int32_t lit) { return S->val[lit >> 1] != (lit & 1); }
static inline int ms_hard(const MS *S, uint32_t c) { return c < S->nh; }

static inline void ms_ladd(uint32_t x, uint32_t *list, uint32_t *pos, uint32_t *n) { list[*n] = x; pos[x] = (*n)++; }
static inline void ms_ldel(uint32_t x, uint32_t *list, uint32_t *pos, uint32_t *n) {
    uint32_t p = pos[x]; pos[x] = MS_NONE; (*n)--;
    if (p < *n) { uint32_t y = list[*n]; list[p] = y; pos[y] = p; }
}
// The helpers take lz, whether the rise is lazy (S->lazy), so that the flip is compiled for each.
static inline void ms_due(MS *S, uint32_t v, int lz) {
    struct MSLz *z = S->lz + v;
    if (lz && z->rv != S->rises) { S->score[v] += (int64_t)((S->rises - z->rv) * (z->ka - z->kr)); z->rv = S->rises; }
}
static inline void ms_kr(MS *S, uint32_t v, uint32_t c, int on, int lz) {   // v alone satisfies soft clause c from now (on) or no longer
    if (lz && c >= S->nh) { if (on) S->lz[v].kr += S->tuned[c]; else S->lz[v].kr -= S->tuned[c]; }
}
static inline void ms_ka(MS *S, uint32_t v, uint32_t c, int on, int lz) {   // soft clause c, which holds v, false from now (on) or no longer
    if (lz && c >= S->nh) { if (on) S->lz[v].ka += S->tuned[c]; else S->lz[v].ka -= S->tuned[c]; }
}
static void ms_hp_up(MS *S, uint32_t i) {
    uint32_t v = S->hpq[i]; uint64_t k = S->lz[v].key;
    while (i > 0) { uint32_t p = (i - 1) / 2, u = S->hpq[p]; if (S->lz[u].key <= k) break; S->hpq[i] = u; S->lz[u].hp = i; i = p; }
    S->hpq[i] = v; S->lz[v].hp = i;
}
static void ms_hp_down(MS *S, uint32_t i) {
    uint32_t v = S->hpq[i]; uint64_t k = S->lz[v].key;
    for (;;) {
        uint32_t l = 2 * i + 1, r = l + 1, c;
        if (l >= S->nhp) break;
        c = r < S->nhp && S->lz[S->hpq[r]].key < S->lz[S->hpq[l]].key ? r : l;
        if (S->lz[S->hpq[c]].key >= k) break;
        S->hpq[i] = S->hpq[c]; S->lz[S->hpq[i]].hp = i; i = c;
    }
    S->hpq[i] = v; S->lz[v].hp = i;
}
static void ms_hp_del(MS *S, uint32_t v) {
    uint32_t i = S->lz[v].hp, last = S->hpq[--S->nhp]; S->lz[v].hp = MS_NONE;
    if (i < S->nhp) { S->hpq[i] = last; S->lz[last].hp = i; ms_hp_up(S, i); ms_hp_down(S, S->lz[last].hp); }
}
// v, up to date, to the heap, the list or neither by its ka and kr (after every change of its score, ka or kr)
static void ms_class_(MS *S, uint32_t v) {
    struct MSLz *z = S->lz + v;
    int pure = z->ka > 0 && z->kr == 0, mixed = z->ka > 0 && z->kr > 0;
    if (mixed && z->mx == MS_NONE) { S->mxl[S->nmx] = v; z->mx = S->nmx++; }
    else if (!mixed && z->mx != MS_NONE) {
        uint32_t p = z->mx; z->mx = MS_NONE;
        if (p < --S->nmx) { uint32_t y = S->mxl[S->nmx]; S->mxl[p] = y; S->lz[y].mx = p; }
    }
    if (pure) {
        int64_t sc = S->score[v];
        z->key = sc > 0 ? S->rises + 1 : S->rises + (uint64_t)(-sc) / z->ka + 1;
        if (z->hp == MS_NONE) { S->hpq[S->nhp] = v; z->hp = S->nhp++; ms_hp_up(S, z->hp); }
        else { ms_hp_up(S, z->hp); ms_hp_down(S, z->hp); }
    } else if (z->hp != MS_NONE) ms_hp_del(S, v);
}
static inline void ms_class(MS *S, uint32_t v, int lz) { if (lz) ms_class_(S, v); }
static inline uint64_t ms_cw(const MS *S, uint32_t c, int lz) { return lz && c >= S->nh ? S->cw[c] + S->rises * S->tuned[c] : S->cw[c]; }
static inline void ms_dec_add(MS *S, uint32_t v) { if (S->decpos[v] == MS_NONE && S->score[v] > 0) ms_ladd(v, S->dec, S->decpos, &S->ndec); }
static inline void ms_dec_del(MS *S, uint32_t v) { if (S->decpos[v] != MS_NONE && S->score[v] <= 0) ms_ldel(v, S->dec, S->decpos, &S->ndec); }

static int ms_feasible(const MS *S) {
    for (uint32_t c = 0; c < S->nh; c++) {
        if (ms_poll(S->until, c)) return 0;
        int sat = 0;
        for (int32_t p = S->off[c]; p < S->off[c + 1] && !sat; p++) sat = ms_true(S, S->lits[p]);
        if (!sat) return 0;
    }
    return 1;
}

static int ms_feasible_w(MS *S) { MS_WORK(S, PASS, (uint64_t)S->off[S->nh]); return ms_feasible(S); }

static int ms_done(const MS *S) { return S->status == 0 || (S->nfh == 0 && S->nfs == 0); }

static int ms_update_result(MS *S, int infeasible) {
    if (!infeasible && S->cost < S->best_cost) {
        memcpy(S->best, S->val, S->n);
        S->best_cost = S->cost; S->best_time = wall_now() - S->t0; S->best_work = S->work;   // the time: reported only
        S->status = S->cost == 0 ? 0 : 1;
        if (S->on_best) S->on_best(S->on_ctx, (int64_t)S->cost);
        return 1;
    }
    return 0;
}

static void ms_init_vars(MS *S, int force_random) {
    if (!force_random && S->status != 3) memcpy(S->val, S->best, S->n);
    else if (S->init_set) S->init_set = 0;
    else { S->nrandom++; for (uint32_t v = 0; v < S->n; v++) S->val[v] = (uint8_t)ms_coin(S, 50000000u); }
}

// Decimation only runs on formulas without hard clauses.
static void ms_unit_add(MS *S, uint32_t c, int32_t lit) {
    S->upos[c] = S->nunit;
    S->unit[S->nunit++] = (struct MSUnit){c, lit};
}
static void ms_unit_del(MS *S, uint32_t c) {
    uint32_t p = S->upos[c];
    S->unit[p] = S->unit[--S->nunit];
    S->upos[S->unit[p].c] = p;
}

static int ms_decimation(MS *S, int reuse) {
    MS_WORK(S, PASS, 2 * ((uint64_t)S->off[S->m]));
    S->nun = S->n;
    for (uint32_t v = 0; v < S->n; v++) { S->un[v] = v; S->unpos[v] = v; if (!reuse) S->prevdec[v] = MS_NONE; }
    S->nunit = 0;
    for (uint32_t c = 0; c < S->m; c++) {
        if (ms_poll(S->until, c)) return 0;
        S->cnl[c] = (uint32_t)(S->off[c + 1] - S->off[c]);
        if (S->cnl[c] == 1) ms_unit_add(S, c, S->lits[S->off[c]]);
    }
    for (uint32_t it = 0; it < S->n; it++) {
        if (ms_poll(S->until, it)) return 0;
        uint32_t v;
        if (S->nunit) {
            int32_t lit = S->unit[ms_rnd(S, S->nunit)].lit; uint32_t pd = S->prevdec[ms_var(lit)];
            for (uint64_t i = 1; i < S->bms; i++) {
                int32_t cl = S->unit[ms_rnd(S, S->nunit)].lit; uint32_t cd = S->prevdec[ms_var(cl)];
                if (cd > pd) { pd = cd; lit = cl; }
            }
            v = ms_var(lit); S->val[v] = (uint8_t)!(lit & 1);
        } else {
            v = S->un[ms_rnd(S, S->nun)]; uint32_t pd = S->prevdec[v];
            for (uint64_t i = 1; i < S->bms; i++) {
                uint32_t cv = S->un[ms_rnd(S, S->nun)], cd = S->prevdec[cv];
                if (cd > pd) { pd = cd; v = cv; }
            }
        }
        ms_ldel(v, S->un, S->unpos, &S->nun);
        S->prevdec[v] = it;
        for (int32_t i = S->voff[v]; i < S->voff[v + 1]; i++) {        // simplify
            if (ms_poll(S->until, i)) return 0;
            uint32_t occ = S->vcl[i], c = occ >> 1;
            if (!S->cnl[c]) continue;
            if (S->cnl[c] == 1 || S->val[v] != (occ & 1)) {
                if (S->cnl[c] == 1) ms_unit_del(S, c);
                S->cnl[c] = 0;
            } else if (--S->cnl[c] == 1) {
                for (int32_t p = S->off[c]; p < S->off[c + 1]; p++) {
                    int32_t lit = S->lits[p];
                    if (S->unpos[ms_var(lit)] != MS_NONE) { ms_unit_add(S, c, lit); break; }
                }
            }
        }
    }
    return 1;
}

// ---- weights ----
static inline uint64_t ms_udiv(uint64_t a, uint64_t b, unsigned shift) { return a / (b >> shift); }
static inline uint64_t ms_umul(uint64_t a, uint64_t b, unsigned shift) { if (a >= b) a >>= shift; else b >>= shift; return a * b; }

// A soft weight over the mean soft weight, in the fixed point (one = 1 << shift). The shift leaves the weights' sum 32
// bits of room; once the sum passes 2^31 that would be no shift, and every clause lighter than the mean would weigh
// nothing: the shift is then set by the soft clauses' count (the ratios sum to it) and the ratio taken in 128 bits.
static inline uint64_t ms_share(const MS *S, uint64_t w, uint64_t avg) {
    return S->big ? (uint64_t)(((unsigned __int128)w * S->nsoft << S->shift) / S->total) : ms_udiv(w << S->shift, avg, S->shift);
}

static void ms_hw_reset(MS *S) { S->nhw = 0; for (uint32_t c = 0; c < S->m; c++) S->hwpos[c] = MS_NONE; }

static void ms_init_weights(MS *S, uint64_t avg) {
    MS_WORK(S, SOFT, (uint64_t)S->m);
    S->rises = 0;
    uint64_t one = 1ULL << S->shift, sinc = S->sinc << S->shift, coef = S->scoef << S->shift;
    if (S->partial) {
        for (uint32_t c = 0; c < S->nh; c++) S->cw[c] = one;
        for (uint32_t c = S->nh; c < S->m; c++) {
            if (S->weighted) { S->tuned[c] = ms_share(S, (uint64_t)S->w[c], avg); S->cw[c] = 0; }
            else S->cw[c] = one;
        }
    } else {
        ms_hw_reset(S);
        for (uint32_t c = 0; c < S->m; c++) {
            S->tuned[c] = S->weighted ? ms_umul(coef, ms_share(S, (uint64_t)S->w[c], avg), S->shift) : coef;
            S->cw[c] = S->tuned[c];
            if (S->cw[c] > sinc) ms_ladd(c, S->hw, S->hwpos, &S->nhw);
        }
    }
}

static void ms_update_scores(MS *S, uint32_t c, int64_t inc) {
    if (S->cl[c].nsat == 0) {
        for (int32_t p = S->off[c]; p < S->off[c + 1]; p++) { uint32_t v = ms_var(S->lits[p]); S->score[v] += inc; ms_dec_add(S, v); }
    } else if (S->cl[c].nsat == 1) { uint32_t v = S->cl[c].satx; S->score[v] -= inc; ms_dec_del(S, v); }
}

// The hard clauses' weights are fw.c's failure weights by the increment h_inc; a rise reaches the score of every
// variable in the clause. At the run's end (S->run_end) an update of known count is not begun if it would pass the
// end, and the rises stop between two clauses once it has passed; either way no flip is made and S->over is set (a
// clause cut from a rise keeps its new weight without its scores: the state is not read again).
#define MS_PAST(S, cost) loop_past((S)->work, (S)->run_end, (cost))
static void ms_hard_risen(void *ctx, uint32_t c, uint64_t inc) {
    MS *S = ctx;
    if (S->over || MS_PAST(S, 0)) { S->over = 1; return; }
    MS_WORK(S, SCAN, (uint64_t)(S->off[c + 1] - S->off[c]));
    for (int32_t p = S->off[c]; p < S->off[c + 1]; p++) { uint32_t v = ms_var(S->lits[p]); ms_due(S, v, S->lazy); S->score[v] += (int64_t)inc; ms_dec_add(S, v); ms_class(S, v, S->lazy); }
}

// A soft clause's rise, numbered from the first soft clause: the scores that read its weight follow.
static void ms_soft_risen(void *ctx, uint32_t s, uint64_t inc) {
    MS *S = ctx;
    if (S->over || MS_PAST(S, 0)) { S->over = 1; return; }
    ms_update_scores(S, S->nh + s, (int64_t)inc);
}

// The soft rise kept lazily: the positive-score list is empty here (a local optimum), so a variable can enter it only
// if it is in a false soft clause, and without a soft clause it alone satisfies only at the rise its key names. Those
// and the variables of the list mxl are brought up to date and their changes of this rise (a false soft clause: up by
// its increment; a soft clause it alone satisfies: down) made in the order of their soft occurrences; where one moves
// a variable into or out of the list, that step is kept with its literal position, and the steps are made in that
// order, as the eager pass makes them. Every other variable's change stays owed.
static int ms_ev_cmp(const void *a, const void *b) { uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return (x > y) - (x < y); }
static void ms_rise(MS *S) {
    uint32_t ne = 0, nr = 0;
    while (S->nhp && S->lz[S->hpq[0]].key <= S->rises + 1) { uint32_t v = S->hpq[0]; ms_hp_del(S, v); S->rep[nr++] = v; }
    for (uint32_t i = 0; i < S->nmx; i++) S->rep[nr++] = S->mxl[i];
    for (uint32_t i = 0; i < nr; i++) {
        uint32_t v = S->rep[i]; ms_due(S, v, S->lazy);
        int64_t sc = S->score[v]; int in = 0;
        for (int32_t k = S->svoff[v]; k < S->voff[v + 1]; k++) {
            uint32_t d = S->vcl[k] >> 1, mv = 0;
            if (d >= S->m) continue;
            if (S->cl[d].nsat == 0) { sc += (int64_t)S->tuned[d]; if (!in && sc > 0) in = mv = 1; }
            else if (S->cl[d].nsat == 1 && S->cl[d].satx == v) { sc -= (int64_t)S->tuned[d]; if (in && sc <= 0) { in = 0; mv = 1; } }
            if (mv) { int32_t q = S->off[d]; while (ms_var(S->lits[q]) != v) q++; S->ev[ne++] = (uint64_t)q << 32 | v; }
        }
        S->score[v] = sc; S->lz[v].rv = S->rises + 1;
    }
    S->rises++;
    if (ne > 1) qsort(S->ev, ne, sizeof *S->ev, ms_ev_cmp);
    for (uint32_t i = 0; i < ne; i++) {   // in and out alternate per variable: each step is an add when it is out
        uint32_t v = (uint32_t)S->ev[i];
        if (S->decpos[v] == MS_NONE) ms_ladd(v, S->dec, S->decpos, &S->ndec); else ms_ldel(v, S->dec, S->decpos, &S->ndec);
    }
    for (uint32_t i = 0; i < nr; i++) ms_class(S, S->rep[i], S->lazy);
}

// The heap and the list from the variables' ka and kr (lazy on, every variable up to date).
static void ms_classes(MS *S) {
    S->nhp = S->nmx = 0;
    for (uint32_t v = 0; v < S->n; v++) S->lz[v].hp = S->lz[v].mx = MS_NONE;
    for (uint32_t v = 0; v < S->n; v++) if (S->lz[v].ka) ms_class(S, v, S->lazy);
}
// The lazy rise on (the scores up to date, the soft weights as they are) or off (every score and weight brought up to date).
static void ms_lazy(MS *S, int on) {
    if (on) {
        S->rises = 0; S->lazy = 1;
        for (uint32_t v = 0; v < S->n; v++) { S->lz[v].kr = S->lz[v].ka = 0; S->lz[v].rv = 0; }
        for (uint32_t c = S->nh; c < S->m; c++)
            if (S->cl[c].nsat == 1) S->lz[S->cl[c].satx].kr += S->tuned[c];
            else if (S->cl[c].nsat == 0) for (int32_t p = S->off[c]; p < S->off[c + 1]; p++) S->lz[ms_var(S->lits[p])].ka += S->tuned[c];
        ms_classes(S);
    } else {
        for (uint32_t v = 0; v < S->n; v++) ms_due(S, v, S->lazy);
        for (uint32_t c = S->nh; c < S->m; c++) S->cw[c] += S->rises * S->tuned[c];
        S->rises = 0; S->lazy = 0;
    }
}

static void ms_update_weights(MS *S) {
    if (S->partial) {
        uint64_t inc = S->hinc << S->shift;
        if (S->nfh == 0) {
            if (MS_PAST(S, MS_W_SOFT * (uint64_t)(S->m - S->nh))) { S->over = 1; return; }
            MS_WORK(S, SOFT, (uint64_t)(S->m - S->nh));
        }
        FW hard; fw_open(&hard, S->m, S->cw, 0, 0, 0);   // no limit: the hard clauses' weights only grow
        fw_rise(&hard, S->fh, S->nfh, inc, NULL, ms_hard_risen, S);
        if (S->nfh == 0) {   // every soft clause rises by its own increment (fw.c: the items all of them, in order)
            if (S->lz) { S->sv += S->m - S->nh; if ((S->sv > MS_LAZY * S->fo) != S->lazy) ms_lazy(S, S->sv > MS_LAZY * S->fo); }
            if (S->lazy) ms_rise(S);
            else {
                FW soft; fw_open(&soft, S->m - S->nh, S->cw + S->nh, 0, 0, 0);
                fw_rise(&soft, NULL, S->m - S->nh, S->sinc << S->shift, S->weighted ? S->tuned + S->nh : NULL, ms_soft_risen, S);
            }
        }
    } else if (ms_coin(S, S->sprob)) {               // smooth
        uint64_t dec = S->sinc << S->shift;
        if (MS_PAST(S, MS_W_SOFT * (uint64_t)S->nhw)) { S->over = 1; return; }   // the pass's count, known once the coin chose it
        MS_WORK(S, SOFT, (uint64_t)S->nhw);
        for (long i = 0; i < (long)S->nhw; i++) {
            uint32_t c = S->hw[i];
            if (S->cl[c].nsat != 0) {
                S->cw[c] -= dec;
                if (S->cw[c] < dec) { ms_ldel(c, S->hw, S->hwpos, &S->nhw); i--; }
                if (S->cl[c].nsat == 1) { uint32_t v = S->cl[c].satx; S->score[v] += (int64_t)dec; ms_dec_add(S, v); }
            }
        }
    } else {                                           // increase the falsified soft clauses under their bounds
        uint64_t inc = S->sinc << S->shift, offb = S->soff << S->shift;
        if (MS_PAST(S, MS_W_SCAN * (uint64_t)S->nfs)) { S->over = 1; return; }
        MS_WORK(S, SCAN, (uint64_t)S->nfs);
        for (uint32_t i = 0; i < S->nfs; i++) {
            if (MS_PAST(S, 0)) { S->over = 1; return; }
            uint32_t c = S->fs[i];
            if (S->cw[c] >= S->tuned[c] + offb) continue;
            S->cw[c] += inc;
            if (S->hwpos[c] == MS_NONE) ms_ladd(c, S->hw, S->hwpos, &S->nhw);
            ms_update_scores(S, c, (int64_t)inc);
        }
    }
}

// ---- the state from the assignment and the weights ----
static int ms_init_algo(MS *S) {
    MS_WORK(S, PASS, (uint64_t)S->off[S->m]);
    S->cost = 0; S->ndec = 0; S->nfh = 0; S->nfs = 0;
    for (uint32_t v = 0; v < S->n; v++) { S->score[v] = 0; S->decpos[v] = MS_NONE; S->brk[v] = 0; }
    if (S->lazy) for (uint32_t v = 0; v < S->n; v++) { S->lz[v].kr = S->lz[v].ka = 0; S->lz[v].rv = S->rises; }
    for (uint32_t c = 0; c < S->m; c++) {
        if (ms_poll(S->until, c)) return 0;
        uint32_t k = 0, x = 0;
        for (int32_t p = S->off[c]; p < S->off[c + 1]; p++) if (ms_true(S, S->lits[p])) { k++; x ^= ms_var(S->lits[p]); }
        S->cl[c].nsat = k; S->cl[c].satx = x;
        int64_t cs = (int64_t)ms_cw(S, c, S->lazy);
        if (k == 1) { S->score[x] -= cs; ms_kr(S, x, c, 1, S->lazy); if (ms_hard(S, c)) S->brk[x]++; }
        else if (k == 0) {
            for (int32_t p = S->off[c]; p < S->off[c + 1]; p++) { S->score[ms_var(S->lits[p])] += cs; ms_ka(S, ms_var(S->lits[p]), c, 1, S->lazy); }
            if (ms_hard(S, c)) ms_ladd(c, S->fh, S->fpos, &S->nfh);
            else { ms_ladd(c, S->fs, S->fpos, &S->nfs); S->cost += (uint64_t)S->w[c]; }
        }
    }
    for (uint32_t v = 0; v < S->n; v++) ms_dec_add(S, v);
    if (S->lazy) ms_classes(S);
    return 1;
}

// SPB-MaxSAT-c-Band's clause at a local optimum with the hard clauses holding (pick_var, update_clause_scores)
static uint32_t ms_bandit(MS *S) {
    enum { ARMS = 12 }; const double lambda = 0.15, cap = 81 * 20;
    uint32_t smp[ARMS];
    MS_WORK(S, PICK, (ARMS + MS_BACK));
    for (int i = 0; i < ARMS; i++) smp[i] = S->fs[ms_rnd(S, S->nfs)];
    double mn = S->cscore[smp[0]], mx = mn;
    for (int i = 1; i < ARMS; i++) { double x = S->cscore[smp[i]]; if (x < mn) mn = x; if (x > mx) mx = x; }
    uint32_t c = smp[0];
    if (mx == mn) {
        for (int i = 1; i < ARMS; i++) {
            if (S->ctimes[smp[i]] < S->ctimes[c]) c = smp[i];
            else if (S->ctimes[smp[i]] == S->ctimes[c] && S->cw[smp[i]] > S->cw[c]) c = smp[i];
        }
    } else {
        double lg = log((double)(S->ltimes + 1)), best = S->cscore[c] + lambda * sqrt(lg / (double)(S->ctimes[c] + 1));
        for (int i = 1; i < ARMS; i++) {
            double x = S->cscore[smp[i]] + lambda * sqrt(lg / (double)(S->ctimes[smp[i]] + 1));
            if (x > best) { best = x; c = smp[i]; }
        }
    }
    uint64_t slot = S->ltimes % MS_BACK;
    S->sel[slot] = c; S->ctimes[c]++;
    if (S->ltimes > 0) {
        uint64_t opt = S->best_cost < S->cost ? S->best_cost : S->cost;
        double r = (double)((int64_t)S->pre_cost - (int64_t)S->cost) / (double)((int64_t)S->pre_cost - (int64_t)opt + 1);
        int exceed = 0;
        // A clause may occur repeatedly. Apply its rewards in slot order, with age measured around the ring.
        uint64_t n = S->ltimes < MS_BACK ? S->ltimes : MS_BACK;
        for (uint64_t i = 0; i < n; i++) if (i != slot) {
            uint64_t age = (i < slot ? slot : slot + MS_BACK) - 1 - i;
            double *score = S->cscore + S->sel[i];
            *score += S->discount[age] * r;
            if (fabs(*score) > cap) exceed = 1;
        }
        if (exceed) for (uint32_t k = S->nh; k < S->m; k++) S->cscore[k] /= 2.0;
    }
    S->pre_cost = S->cost; S->ltimes++;
    return c;
}


// Unweighted partial formulas use SPB-MaxSAT-c's noise and break score ties by the oldest flip.
static inline int ms_better(const MS *S, uint32_t v, uint32_t b) {
    return S->score[v] > S->score[b] || (S->stamp && S->score[v] == S->score[b] && S->stamp[v] < S->stamp[b]);
}
static uint32_t ms_select(MS *S) {
    if (S->ndec > 0) {
        MS_WORK(S, PICK, (S->ndec > S->bms ? S->bms : S->ndec));
        if (S->stamp && ms_coin(S, 8900000)) return S->dec[ms_rnd(S, S->ndec)];
        if (S->ndec > S->bms) {
            uint32_t b = S->dec[ms_rnd(S, S->ndec)];
            for (uint64_t i = 1; i < S->bms; i++) {
                uint32_t v = S->dec[ms_rnd(S, S->ndec)];
                if (ms_better(S, v, b)) b = v;
            }
            return b;
        }
        uint32_t b = S->dec[0];
        for (uint32_t i = 1; i < S->ndec; i++) if (ms_better(S, S->dec[i], b)) b = S->dec[i];
        return b;
    }
    ms_update_weights(S);
    if (S->over) return MS_NONE;
    uint32_t c;
    if (S->nfh > 0) c = S->fh[ms_rnd(S, S->nfh)];
    else if (S->stamp && S->m >= 12) c = ms_bandit(S);
    else c = S->fs[ms_rnd(S, S->nfs)];
    int32_t p0 = S->off[c], p1 = S->off[c + 1];
    MS_WORK(S, PICK, (uint64_t)(p1 - p0));
    if (S->stamp && ms_coin(S, 9100000)) return ms_var(S->lits[p0 + (int32_t)ms_rnd(S, (uint32_t)(p1 - p0))]);
    uint32_t b = ms_var(S->lits[p0]);
    for (int32_t p = p0 + 1; p < p1; p++) {
        uint32_t v = ms_var(S->lits[p]);
        if (S->stamp ? ms_better(S, v, b) : S->flips[v] < S->flips[b]) b = v;
    }
    return b;
}

// probSAT uses only break counts and the false hard list. The full score search initializes its
// own scores when it takes over. Both charge the same transitions of each clause.
static inline __attribute__((always_inline)) void ms_flip_k(MS *S, uint32_t v, const int lazy, const int prob) {
    MS_WORK(S, FLIP, 1); MS_WORK(S, OCC, S->voff[v + 1] - S->voff[v]);
    S->val[v] = !S->val[v];
    const uint32_t *vcl = S->vcl; const uint32_t now = S->val[v];
    ms_due(S, v, lazy);
    for (int32_t i = S->voff[v]; i < S->voff[v + 1]; i++) {
        uint32_t c = vcl[i] >> 1; int tr = now != (vcl[i] & 1);
        if (c >= S->m) break;   // occurrences in clause order, soft suffix inactive during the hard search
        struct MSCl *k = S->cl + c;
        k->satx ^= v;
        int64_t cs = prob ? 0 : (int64_t)ms_cw(S, c, lazy);
        if (tr) {
            if (++k->nsat == 1) {
                MS_WORK(S, SCAN, (uint64_t)(S->off[c + 1] - S->off[c]));
                if (prob) S->brk[v]++;
                else {
                    S->score[v] -= cs;
                    for (int32_t p = S->off[c]; p < S->off[c + 1]; p++) {
                        uint32_t u = ms_var(S->lits[p]);
                        ms_due(S, u, lazy); ms_ka(S, u, c, 0, lazy); S->score[u] -= cs; ms_dec_del(S, u); ms_class(S, u, lazy);
                    }
                    ms_kr(S, v, c, 1, lazy);
                }
                if (prob || ms_hard(S, c)) ms_ldel(c, S->fh, S->fpos, &S->nfh);
                else { S->cost -= (uint64_t)S->w[c]; ms_ldel(c, S->fs, S->fpos, &S->nfs); }
            } else if (k->nsat == 2) {
                uint32_t u = k->satx ^ v;
                if (prob) S->brk[u]--;
                else { ms_due(S, u, lazy); ms_kr(S, u, c, 0, lazy); S->score[u] += cs; ms_dec_add(S, u); ms_class(S, u, lazy); }
            }
        } else {
            if (--k->nsat == 1) {   // the one left: the XOR (the work counted as the scan to it, half the clause)
                MS_WORK(S, SCAN, (uint64_t)(S->off[c + 1] - S->off[c]) / 2 + 1);
                uint32_t u = k->satx;
                if (prob) S->brk[u]++;
                else { ms_due(S, u, lazy); ms_kr(S, u, c, 1, lazy); S->score[u] -= cs; ms_dec_del(S, u); ms_class(S, u, lazy); }
            } else if (k->nsat == 0) {
                MS_WORK(S, SCAN, (uint64_t)(S->off[c + 1] - S->off[c]));
                if (prob) S->brk[v]--;
                else {
                    ms_kr(S, v, c, 0, lazy); S->score[v] += cs;
                    for (int32_t p = S->off[c]; p < S->off[c + 1]; p++) {
                        uint32_t u = ms_var(S->lits[p]);
                        ms_due(S, u, lazy); ms_ka(S, u, c, 1, lazy); S->score[u] += cs; ms_dec_add(S, u); ms_class(S, u, lazy);
                    }
                }
                if (prob || ms_hard(S, c)) ms_ladd(c, S->fh, S->fpos, &S->nfh);
                else { S->cost += (uint64_t)S->w[c]; ms_ladd(c, S->fs, S->fpos, &S->nfs); }
            }
        }
    }
    ms_class(S, v, lazy);
    S->flips[v]++; S->total_flips++;
    if (S->stamp) S->stamp[v] = S->total_flips;
    S->fo += (uint64_t)(S->voff[v + 1] - S->voff[v]);
}
static void ms_flip(MS *S, uint32_t v) { if (S->lazy) ms_flip_k(S, v, 1, 0); else ms_flip_k(S, v, 0, 0); }

// Poll by work as well as flips because one variable may occur in most clauses.
static inline int ms_stop(MS *S) {
    if (S->over || S->total_flips >= S->budget || S->work >= S->work_end) return 1;
    if (!S->until || ((S->total_flips & 1023) && S->work - S->polled < 262144)) return 0;
    S->polled = S->work;
    return cpu_now() >= S->until;
}

static void ms_reset_x(MS *S) {                       // the stamps and the bandit, cleared with the weights
    if (S->stamp) memset(S->stamp, 0, S->n * sizeof(uint64_t));
    if (S->cscore) { for (uint32_t c = S->nh; c < S->m; c++) { S->cscore[c] = 1.0; S->ctimes[c] = 0; } S->ltimes = 0; }
}

// nsms_params: the reference's settings by the instance's kind
static void ms_params(MS *S) {
    S->max_tries_wo = S->partial ? 3 : 2;
    if (!S->weighted) {
        S->sinc = 1; S->hinc = 1;
        if (S->nh == 0) { S->bms = 94; S->sprob = 200000; S->scoef = 397; S->soff = 550; }
        else { S->bms = 50; S->sprob = 0; S->scoef = 0; S->soff = 0; }
    } else {
        if (S->nh == 0) { S->bms = 22; S->hinc = 0; S->sinc = 3; S->sprob = 100000; S->scoef = 1000; S->soff = 10; }
        else { S->bms = 50; S->hinc = 5; S->sinc = 0; S->sprob = 0; S->scoef = 0; S->soff = 0; }
    }
}

// probSAT's pick (Balint and Schoening 2012; an import), set by ms_prob_open for every try on the hard clauses alone: a false hard clause drawn at random, and of its variables one
// drawn with weight (eps + break)^-cb, break the hard clauses the flip would leave false (brk, kept by the flips), cb
// and eps by the clause's length as probSAT sets them, over every variable of the clause. ms_prob_open fills the
// table of the weights of break counts to 64 and the room for the longest hard clause's.
static const double ms_cb[5] = {2.06, 3.0, 3.7, 5.1, 5.4}, ms_eps[5] = {0.9, 1, 1, 1, 1};
static void ms_prob_open(MS *S) {
    for (int k = 0; k < 5; k++) for (int b = 0; b <= 64; b++) S->ptab[k][b] = pow(ms_eps[k] + b, -ms_cb[k]);
    int32_t len = 0;
    for (uint32_t c = 0; c < S->nh; c++) if (S->off[c + 1] - S->off[c] > len) len = S->off[c + 1] - S->off[c];
    S->pw = malloc(((size_t)len + 1) * sizeof(double));
    S->prob = 1;
}
static uint32_t ms_prob(MS *S) {
    uint32_t c = S->fh[ms_rnd(S, S->nfh)], n = (uint32_t)(S->off[c + 1] - S->off[c]); int k = n <= 3 ? 0 : n >= 7 ? 4 : (int)n - 3;
    double *w = S->pw, sum = 0;
    MS_WORK(S, PICK, n);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t v = ms_var(S->lits[S->off[c] + (int32_t)i]), b = S->brk[v];
        // Each break count costs two reads of a clause's state per occurrence, priced as a flip beyond the cache.
        sat_charge(S->clock, &S->work, (S->m > MS_CACHED ? MS_W_OCC : MS_W_SCAN) * (uint64_t)(S->voff[v + 1] - S->voff[v]));
        sum += w[i] = b <= 64 ? S->ptab[k][b] : pow(ms_eps[k] + b, -ms_cb[k]);
    }
    double r = (double)(rng_next(&S->rng) >> 11) * 0x1.0p-53 * sum;
    uint32_t i = 0;
    while (i + 1 < n && (r -= w[i]) >= 0) i++;
    return ms_var(S->lits[S->off[c] + (int32_t)i]);
}

// The hard clauses alone until they hold (p_initVars → solveHard): the clauses in use are the hard ones, the
// parameters the unweighted partial ones, random starts, each try max_flips flips. Returns whether they hold; stopped
// inside a try (S->hard), the next call continues it.
static int ms_solve_hard(MS *S, int force_random) {
    uint32_t m = S->m; S->m = S->nh;
    MS saved = *S;                                    // parameters only; the arrays are shared
    S->weighted = 0; S->partial = 1; ms_params(S);
    if (!S->hard) S->nfh = MS_NONE;                   // ms_done false on the first check
    for (;;) {
        if (!S->hard) {
            if (ms_done(S) || ms_stop(S)) break;
            ms_init_vars(S, force_random);
            MS_WORK(S, SOFT, (uint64_t)S->m);
            for (uint32_t c = 0; c < S->m; c++) S->cw[c] = 1ULL << S->shift;
            if (!ms_init_algo(S)) { S->over = 1; break; }
            if (S->nfh < S->fh_least) S->fh_least = S->nfh;
            S->hf = 0; S->hard = 1;
        }
        for (; S->hf < S->max_flips && !ms_done(S) && !ms_stop(S); S->hf++) {
            uint32_t v = S->prob ? ms_prob(S) : ms_select(S); if (v == MS_NONE) break;
            if (S->prob) ms_flip_k(S, v, 0, 1);
            else ms_flip(S, v);
            if (S->nfh < S->fh_least) S->fh_least = S->nfh;
        }
        if (S->hf < S->max_flips && !ms_done(S)) break;   // stopped inside the try
        S->tries++; S->hard = 0;
    }
    S->weighted = saved.weighted; S->partial = saved.partial; S->bms = saved.bms; S->hinc = saved.hinc; S->sinc = saved.sinc;
    S->sprob = saved.sprob; S->scoef = saved.scoef; S->soff = saved.soff; S->max_tries_wo = saved.max_tries_wo;
    S->m = m;
    return !S->over && !S->hard && S->nfh == 0;
}

static void ms_close(MS *S);

// The state built: n variables, m clauses with hard ones first (nh of them), as literal ranges off[m + 1] into lits (a
// literal is 2 v + negated); w[m] the weights, 0 for hard. Clauses are nonempty, with distinct variables and
// positive soft weights. The clause arrays and best_out are the caller's
// and must outlive the state. A try is max_flips flips. best_out receives the best assignment (0/1 per variable) at
// every improvement. init, if given, is the first try's start in place of a
// random one (kept as it is if it satisfies the hard clauses, else the hard clauses are solved alone from it).
// on_best, if given, is called with on_ctx and the cost at every improvement of the best. No flip is made here.
static MS *ms_open(int n, int m, int nh, const int32_t *off, const int32_t *lits, const int64_t *w,
                   long max_flips, uint64_t seed, uint8_t *best_out, const uint8_t *init, int spb,
                   void (*on_best)(void *, int64_t), void *on_ctx, double deadline) {
    MS *S = calloc(1, sizeof *S); S->on_best = on_best; S->on_ctx = on_ctx;
    S->n = (uint32_t)n; S->m = (uint32_t)m; S->nh = (uint32_t)nh; S->off = off; S->lits = lits; S->w = w;
    S->t0 = wall_now(); S->until = deadline; S->max_flips = (uint64_t)max_flips;
    S->cap_flips = S->max_flips;
    S->rng = (seed << 1) | 1;
    int32_t L = off[m];
    S->partial = nh > 0;
    uint64_t total = 0;
    for (int c = nh; c < m; c++) { total += (uint64_t)w[c]; if (w[c] != 1) S->weighted = 1; }
    S->voff = calloc(n + 1, sizeof(int32_t)); S->vcl = malloc(L * sizeof(uint32_t));
    for (int32_t p = 0; p < L; p++) {
        if (ms_poll(deadline, p)) { ms_close(S); return NULL; }
        S->voff[ms_var(lits[p]) + 1]++;
    }
    for (int v = 0; v < n; v++) S->voff[v + 1] += S->voff[v];
    // The insertion cursors at the hard/soft boundary delimit the soft suffix of each variable's list.
    for (int c = 0; c < m; c++) {
        if (ms_poll(deadline, c)) { ms_close(S); return NULL; }
        if (c == nh && nh && S->weighted) {
            S->svoff = malloc(n * sizeof(int32_t));
            memcpy(S->svoff, S->voff, n * sizeof(int32_t));
        }
        for (int32_t p = off[c]; p < off[c + 1]; p++)
            S->vcl[S->voff[ms_var(lits[p])]++] = (uint32_t)c << 1 | (uint32_t)(lits[p] & 1);
    }
    for (int v = n; v > 0; v--) S->voff[v] = S->voff[v - 1];
    S->voff[0] = 0;
    S->val = calloc(n, 1); S->best = best_out;
    if (init) { memcpy(S->val, init, n); S->init_set = 1; }
    S->cw = malloc(m * sizeof(uint64_t));
    if (!nh || S->weighted) S->tuned = malloc(m * sizeof(uint64_t));
    S->cl = malloc(m * sizeof *S->cl); S->brk = calloc(n, sizeof(uint32_t));
    S->score = malloc(n * sizeof(int64_t));
    S->dec = malloc(n * sizeof(uint32_t)); S->decpos = malloc(n * sizeof(uint32_t));
    S->fh = malloc(nh * sizeof(uint32_t)); S->fs = malloc((m - nh) * sizeof(uint32_t));
    S->fpos = malloc(m * sizeof(uint32_t));
    S->flips = calloc(n, sizeof(uint64_t));
    if (!nh) {
        S->hw = malloc(m * sizeof(uint32_t)); S->hwpos = malloc(m * sizeof(uint32_t));
        S->un = malloc(n * sizeof(uint32_t)); S->unpos = malloc(n * sizeof(uint32_t));
        S->unit = malloc(m * sizeof *S->unit); S->upos = malloc(m * sizeof(uint32_t));
        S->prevdec = malloc(n * sizeof(uint32_t)); S->cnl = malloc(m * sizeof(uint32_t));
    }
    ms_params(S);
    uint32_t nsoft = (uint32_t)(m - nh);
    S->shift = 0; S->total = total; S->nsoft = nsoft;
    if (S->weighted) {
        unsigned msb = 32; uint64_t t = total; while (t >>= 1) msb++; int r = 63 - (int)msb;
        if (r > 0) S->shift = (unsigned)r;
        else { unsigned b = 0; for (uint32_t k = nsoft; k >>= 1; ) b++; S->big = 1; S->shift = 31 - b; }
    }
    if (spb) {
        if (S->weighted || !S->partial) abort();
        for (int i = 0; i < MS_BACK; i++) S->discount[i] = pow(0.72, (double)i);
        S->stamp = calloc(n, sizeof(uint64_t));
        S->cscore = malloc(m * sizeof(double)); S->ctimes = malloc(m * sizeof(uint32_t));
        if (!S->stamp || !S->cscore || !S->ctimes) abort();
    }
    if (S->partial && S->weighted) {
        S->lz = calloc(n, sizeof *S->lz); S->hpq = malloc(n * sizeof(uint32_t)); S->mxl = malloc(n * sizeof(uint32_t)); S->rep = malloc(n * sizeof(uint32_t));
        for (int v = 0; v < n; v++) S->lz[v].hp = S->lz[v].mx = MS_NONE;
        S->ev = malloc((size_t)(L - off[nh]) * sizeof(uint64_t));
    }
    S->avg = nsoft > 0 && !S->big ? ms_udiv(total << S->shift, (uint64_t)nsoft << S->shift, S->shift) : 0;

    S->status = 3; S->best_cost = UINT64_MAX; S->fh_least = MS_NONE;
    S->nfh = MS_NONE;                                    // ms_done false before the first start
    MS_WORK(S, PASS, 2 * (uint64_t)L); S->work_end = UINT64_MAX; S->run_end = UINT64_MAX; S->slice_end = UINT64_MAX;   // the occurrence lists built
    return S;
}

// The fold of two assignments (fold_one.c) in the Max-SAT class's terms: the variables are the Boolean variables, the
// terms the clauses; a clause's change of cost is its weight when it turns false and minus its weight when it turns
// true; a hard clause false in the giving assignment marks its group as not to be taken. a, which satisfies the hard
// clauses, takes from b every group of differing variables b has lower; b_state: b is the trajectory's state, its
// clauses' truth read from the counts (not valid inside a try of the hard clauses alone).
// Returns the cost a fell by. Fold work belongs to the loop.
typedef struct { MS *S; const uint8_t *a, *b; int b_state; } MSF;
static inline int msf_true(const MS *S, const uint8_t *x, uint32_t c) {
    for (int32_t p = S->off[c]; p < S->off[c + 1]; p++) if (x[S->lits[p] >> 1] != (S->lits[p] & 1)) return 1;
    return 0;
}
static void msf_terms(void *ctx, int32_t v, PfaFold *F) {
    MS *S = ((MSF *)ctx)->S;
    for (int32_t k = S->voff[v]; k < S->voff[v + 1]; k++) {
        uint32_t c = S->vcl[k] >> 1;
        if (c >= S->m) continue;
        int n = S->off[c + 1] - S->off[c];
        WORK_ADD(S->clock, MS_W_SCAN * (uint64_t)(S->fstamp[c] == F->epoch ? 1 : n));
        pfa_fold_term_once(F, S->lits + S->off[c], n, 1, (int64_t)c, S->fstamp + c);
    }
}
static void msf_charge(void *ctx, int64_t term, int32_t root, int32_t u) {   // u is always -1: a clause links its differing variables
    MSF *X = ctx; MS *S = X->S; uint32_t c = (uint32_t)term; (void)u;
    if (!ms_hard(S, c)) WORK_ADD(S->clock, MS_W_SCAN * (uint64_t)(S->off[c + 1] - S->off[c]) * (X->b_state ? 1 : 2));
    int tb = X->b_state ? S->cl[c].nsat > 0 : msf_true(S, X->b, c);
    if (ms_hard(S, c)) { if (!tb) S->fbad[root] = 1; return; }
    S->fgain[root] += (int64_t)S->w[c] * (!tb - !msf_true(S, X->a, c));
}
static const PfaFoldClass msf_class = {msf_terms, msf_charge, NULL};
// room: the work the fold may use (UINT64_MAX: any); when the passes' least cost after the scan does not fit, no fold
// is made, only the scan is charged.
static uint64_t ms_fold(MS *S, uint8_t *a, const uint8_t *b, int b_state, uint64_t room) {
    MSF X = {S, a, b, b_state};
    int32_t nd = 0; uint64_t occ = 0, won = 0;
    WORK_ADD(S->clock, MS_W_SCAN * (uint64_t)S->n);
    for (uint32_t v = 0; v < S->n; v++) if (a[v] != b[v]) { S->fdv[nd++] = (int32_t)v; S->fgain[v] = 0; S->fbad[v] = 0; occ += (uint64_t)(S->voff[v + 1] - S->voff[v]); }
    S->f_skipped = 0;
    if (MS_W_SCAN * ((uint64_t)S->n + 2 * (uint64_t)nd) + MS_W_OCC * 2 * occ > room) { S->f_skipped = 1; return 0; }
    if (nd) {
        WORK_ADD(S->clock, MS_W_SCAN * 2 * (uint64_t)nd + MS_W_OCC * 2 * occ);
        pfa_fold(S->F, &msf_class, &X, S->fdv, nd);
        for (int32_t i = 0; i < nd; i++) {
            uint32_t v = (uint32_t)S->fdv[i], r = pfa_fold_root(S->F, v);
            if (S->fbad[r] || S->fgain[r] >= 0) continue;
            if (v == r) won += (uint64_t)-S->fgain[r];
            a[v] = b[v];
        }
        pfa_fold_end(S->F, S->fdv, nd);
    }
    return won;
}
static void ms_fold_open(MS *S) {   // the loop has a fold move: the arrays, and every try's end state kept for it
    S->F = pfa_fold_new((int32_t)S->n);
    S->fdv = malloc(S->n * sizeof *S->fdv); S->fgain = malloc(S->n * sizeof *S->fgain); S->fbad = malloc(S->n); S->kept = malloc(S->n);
    S->fstamp = calloc(S->m, sizeof *S->fstamp);
}

static int ms_hit(const MS *S, int64_t target) { return S->status != 3 && (int64_t)S->best_cost <= target; }

// The trajectory continued until `budget` flips in all since ms_open, S->work reaches work_end, the CPU deadline,
// or a feasible assignment of cost at most target. Stopped inside a try, the try stays open and
// the next call makes the flip this one would have made next: any cut of a run into calls is the same flips.
// The work of the next try's start as ms_go charges it: the hard clauses checked, the weights set, the state built,
// and decimation on a soft-only formula without a supplied start. 0 when no
// start comes next.
static uint64_t ms_start_count(const MS *S) {
    if (S->in_try || S->skip) return 0;
    return MS_W_SOFT * (uint64_t)S->m + MS_W_PASS * (uint64_t)S->off[S->m]
         + MS_W_PASS * (uint64_t)S->off[S->nh] * ((S->init_set ? 1u : 0u) + (S->partial && !S->hard ? 1u : 0u))
         + (!S->partial && !S->init_set ? 2 * MS_W_PASS * (uint64_t)S->off[S->m] : 0);
}

static void ms_go(MS *S, uint64_t budget, uint64_t work_end, int64_t target) {
    S->budget = budget; S->work_end = work_end;
    for (;;) {
        if (!S->in_try) {
            if (ms_done(S) || ms_stop(S)) return;
            if (!S->skip) {
                // a try's start is not begun when it cannot end before run_end or slice_end; the next call begins it
                uint64_t start = ms_start_count(S);
                if (loop_past(S->work, S->run_end, start) || loop_past(S->work, S->slice_end, start)) return;
                int force = S->wo >= S->max_tries_wo;
                int given = S->init_set && ms_feasible_w(S);   // a given feasible start is kept as it is, not decimated
                if (S->partial && !S->hard && S->status != 3) memcpy(S->val, S->best, S->n);   // a try that did not improve is followed by one from the best
                if (S->partial) {                            // p_initVars: the current assignment stands when feasible
                    if ((S->hard || !ms_feasible_w(S)) && !ms_solve_hard(S, force)) return;   // stopped before they held: continued at the next call
                } else {
                    ms_init_vars(S, force);
                    if (!given && !ms_decimation(S, S->reuse)) { S->over = 1; return; }
                    if (!given) S->reuse = 1;
                }
                ms_init_weights(S, S->avg);
                ms_reset_x(S);
                if (!ms_init_algo(S)) { S->over = 1; return; }
                S->init_set = 0;
            }
            S->skip = 0; S->f = 0; S->in_try = 1; S->own = 0;
            if (S->geo) { uint64_t L = S->geo; for (uint64_t k = 0; k < S->wo && L < S->cap_flips; k++) L *= 4; S->max_flips = L < S->cap_flips ? L : S->cap_flips; }
        }
        for (; S->f < S->max_flips && !ms_done(S) && !ms_stop(S); S->f++) {
            { int u = ms_update_result(S, S->nfh > 0); S->skip |= u; S->own |= u; }
            if (ms_hit(S, target)) return;
            uint32_t v = ms_select(S);
            if (v == MS_NONE) return;   // the weight update at the run's end: no flip
            ms_flip(S, v);
        }
        { int u = ms_update_result(S, S->nfh > 0); S->skip |= u; S->own |= u; }
        if (ms_hit(S, target)) return;
        if (S->f < S->max_flips && !ms_done(S)) return;   // stopped inside the try
        if (S->F) { memcpy(S->kept, S->val, S->n); S->kept_set = 1; S->kept_copies++; }   // the try's end state, for the loop's fold move
        S->wo = S->own ? 0 : S->wo + 1; S->tries++; S->in_try = 0;   // only the try's own improvement resets the length
    }
}

// The state moved to the assignment x, which satisfies the hard clauses and costs less than the best: x is the best
// from here. The weights, the flip counts and stamps, the bandit's values and the generator stay; the try under way
// counts as one that improved (a try of ms_solve_hard under way is dropped); the bandit's last cost is the new
// state's, so the move is no reward. Not before the first start (the weights are set there).
// The work of the move to x when ms_jump makes it by a pass over the formula, else 0 (flipped one by one). Charges
// nothing.
static uint64_t ms_jump_pass(const MS *S, const uint8_t *x) {
    uint64_t occ = 0, nd = 0;
    for (uint32_t v = 0; v < S->n; v++) if (S->val[v] != x[v]) { nd++; occ += (uint64_t)(S->voff[v + 1] - S->voff[v]); }
    if (!S->hard && 2 * (MS_W_FLIP * nd + 2 * MS_W_OCC * occ) < MS_W_PASS * (uint64_t)S->off[S->m]) return 0;
    return MS_W_SCAN * (uint64_t)S->n + MS_W_PASS * (uint64_t)S->off[S->m];
}
// work_end: flipping one by one stops once the count has passed it (UINT64_MAX: none), returning 0 with the state
// whole but not at x and the best as it was; returns 1 once at x.
static int ms_jump(MS *S, const uint8_t *x, uint64_t pass, uint64_t work_end) {
    MS_WORK(S, SCAN, (uint64_t)S->n);   // charge the scan in ms_jump_pass only once the move is accepted
    if (!pass) {
        for (uint32_t v = 0; v < S->n; v++) if (S->val[v] != x[v]) {
            if (S->work > work_end) return 0;
            uint64_t st = S->stamp ? S->stamp[v] : 0;
            ms_flip(S, v);
            S->flips[v]--; S->total_flips--; if (S->stamp) S->stamp[v] = st;
        }
    } else { memcpy(S->val, x, S->n); if (!ms_init_algo(S)) return 0; }
    if (S->nfh || S->cost >= S->best_cost) abort();
    memcpy(S->best, x, S->n); S->best_cost = S->cost; S->status = S->cost == 0 ? 0 : 1;
    S->pre_cost = S->cost; S->skip = 1; S->hard = 0;
    return 1;
}

static void ms_close(MS *S) {
    if (S->F) { pfa_fold_free(S->F); free(S->fdv); free(S->fgain); free(S->fbad); free(S->kept); free(S->fstamp); }
    free(S->stamp); free(S->cscore); free(S->ctimes);
    free(S->lz); free(S->hpq); free(S->mxl); free(S->rep); free(S->ev); free(S->svoff);
    free(S->voff); free(S->val); free(S->tuned);
    free(S->score); free(S->decpos);
    free(S->cw); free(S->cl); free(S->brk); free(S->pw);
    free(S->vcl);
    free(S->dec); free(S->fh); free(S->fs); free(S->fpos); free(S->hw); free(S->hwpos); free(S->flips);
    free(S->un); free(S->unpos); free(S->unit); free(S->upos); free(S->prevdec); free(S->cnl);
    free(S);
}



