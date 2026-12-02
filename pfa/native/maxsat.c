// (Weighted partial) Max-SAT: an assignment of n Boolean variables; the hard clauses must hold, the energy is the
// weight of the soft clauses falsified. The state keeps per clause the count of its true literals and the one variable
// satisfying it when that count is one, per variable its score (the weighted change in falsified clauses if it
// flips, positive when flipping helps), the variables of positive score as a list with positions, and the falsified
// hard and soft clauses as two lists with positions, so a flip's update is one pass over the variable's clauses. The
// kernel is noSAT-MaxSATv3's (Lübke, MSE 2024), the NuWLS-c-2023 local search written without a SAT solver, as its
// code runs it: at zero temperature the variable of greatest score, sampled from the positive-score list when that
// list is longer than the sample size (best from multiple selections), ties to the first drawn; at a local optimum
// every falsified hard clause's weight rises by h_inc and, when every hard clause holds, every soft clause's by its
// increment (its weight over the mean weight in the weighted case), and a falsified clause is drawn at random, hard
// first, and its least-flipped variable is flipped (frequency fitness). A try is max_flips flips from a start by
// decimation (unit propagation with random choices under a best-of-sample rule on the variables longest unassigned
// in the previous decimation) of the best assignment, or of a random one after three tries without improvement; a
// try that improved continues without a restart. The weights are the search's memory in place of a tabu.
// The search is one trajectory that can be stopped and continued: ms_open builds the state, ms_go runs it to a limit
// and returns with everything kept (the assignment, the weights, the scores, the flip counts and stamps, the bandit,
// the try's counters, the generator), ms_close frees it. The one-call entry points are these three in a row.
// Three rules beyond the reference's, each a flag the loop (maxsat_loop.c) sets: MS_F_STAY, MS_F_NOISE, MS_F_BANDIT
// (below). Two more are fields the loop sets after ms_open: from_best (a try that did not improve is followed by one
// from the best assignment) and geo (the tries' lengths grow).
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"
#include "loop.c"                 // loop_past: the one test of a step past the run's end
#include "fold_one.c"
#include "fw.c"

#define MS_NONE UINT32_MAX

// The flip's memory: an occurrence of a variable carries its clause and its sign (vcl), so the flip's pass reads
// neither the clause of the literal position (pcl) nor the literal itself (lits), two lines at random per
// occurrence, and the branch on "the literal is now true" waits for neither. Measured at
// fixed work, same run: a third of the flip seconds where they are occurrence passes. A clause record and a variable
// record of 16 bytes and a prefetch along the occurrences were measured too and gained nothing.

typedef struct {
    uint32_t n, m, mall, nh;       // variables, clauses in use (hard first), clauses in all, hard clauses
    const int32_t *off, *lits;     // clauses as literal ranges: lits[off[c]..off[c+1]), a literal 2v + negated
    const int64_t *w;              // original weights, 0 for hard
    int32_t *pcl;                  // the clause of each literal position
    int32_t *voff, *vlit;          // per variable the literal positions it occurs at (CSR), in the order given
    uint8_t *val;                  // the assignment
    uint64_t *cw, *tuned;          // clause weights (fixed point), the soft increments
    uint32_t *nsat, *satvar;       // true literals per clause, the one satisfying variable when nsat == 1
    uint32_t *vcl;                 // per occurrence, in vlit's order: 2 * its clause + (1 if the literal is negated)
    int64_t *score;
    uint32_t *dec, *decpos, ndec;                   // positive-score variables
    uint32_t *fh, *fhpos, nfh;                      // falsified hard clauses
    uint32_t *fs, *fspos, nfs;                      // falsified soft clauses
    uint32_t *hw, *hwpos, nhw;                      // soft clauses of raised weight (non-partial only)
    uint64_t *flips;                                // flip counts
    uint64_t cost;                                  // weight of the soft clauses falsified now
    // decimation
    uint32_t *un, *unpos, nun;                      // unassigned variables
    int32_t *hu, *huposc; uint32_t nhu;             // hard unit clauses as literal positions, the position per clause
    int32_t *su, *suposc; uint32_t nsu;             // soft unit clauses likewise
    uint32_t *prevdec;                              // the step a variable was assigned at in the previous decimation
    uint8_t *crem; uint32_t *cnl;                   // clause removed, literals left
    // parameters (nsms_params)
    int partial, weighted;
    uint64_t bms, hinc, sinc, sprob, scoef, soff, max_tries_wo;
    unsigned shift;
    // the result
    uint8_t *best; uint64_t best_cost; int status;  // 0 optimum, 1 feasible, 3 infeasible
    uint64_t total_flips, best_flip, budget, tries; double best_time;
    uint64_t work, work_end, best_work;             // the work counted (MS_W_*), ms_go's limit on it, the work at the best
    uint64_t run_end;              // the run's end in this count (UINT64_MAX: none): a try's start, a pass over the formula, is not begun past it
    uint64_t slice_end;            // the end of the caller's slice in this count (UINT64_MAX: none): a try's start is not begun past it
                                   // either (the loop's move, maxsat_loop.c, which names the start as its opening, loop.c)
    int over;                      // a weight update was declined or cut at the run's end (ms_update_weights): the run is over
    int32_t *trace; long ntrace, ktrace;
    uint64_t rng;
    double t0, until; int seconds;                  // opened at; ms_go's limit as a time of wall_now, when seconds is set
    // the trajectory's place between calls of ms_go
    int from_best;                 // a try that did not improve is followed by one from the best assignment (0: from where it is)
    int own;                       // the try under way improved the best by its own flips (a move to the other side's assignment does not count)
    uint64_t geo, cap_flips;        // tries of geo * 4^(tries without improvement) flips, at most cap_flips (0: every try max_flips)
    uint64_t max_flips, f, wo, avg;                 // flips of a try, flips into the try under way, tries without improvement, the mean soft weight
    int reuse, skip, in_try;                        // a decimation was made, the try improved (no restart after it), a try is under way
    int hard; uint64_t hf, nrandom;                 // a try of ms_solve_hard is under way, its flips; starts from a random assignment
    int init_set;                  // a given start assignment stands in for the first random one
    int flags;                     // MS_F_*
    uint64_t *stamp;               // the flip a variable was last flipped at (MS_F_NOISE)
    uint64_t rd, rw;               // the noise, in 1e-8
    double *cscore; uint32_t *ctimes; uint32_t sel[54]; uint64_t ltimes, pre_cost;   // the bandit
    void (*on_best)(void *, int64_t); void *on_ctx;   // called with the cost the moment a better feasible assignment is recorded
    // the fold (ms_fold, for the loop's fold move): its arrays, opened when the loop has a fold move (ms_fold_open); the
    // state each try ends in, kept for that move (keep), and the copies made since the move last read it
    PfaFold *F; int32_t *fdv; int64_t *fgain; uint8_t *fbad, *kept; int keep, kept_set, f_skipped; uint64_t kept_copies, f_scan, f_work;
    uint32_t *fstamp;              // per clause, the fold's pass that read it last (pfa_fold_term_once)
} MS;
// The rules beyond the reference's, NOISE and BANDIT unweighted partial only (ms_open aborts otherwise):
//   MS_F_STAY    no decimation at any start: a restart continues from the assignment it has, the weights reset
//   MS_F_NOISE   SPB-MaxSAT-c's pick (Alg_nuweighting.h): with probability rd a random positive-score variable, and at
//                a local optimum with probability rw a random variable of the drawn clause, otherwise the clause's
//                variable of greatest score in place of its least-flipped; ties to the variable flipped longest ago
//   MS_F_BANDIT  SPB-MaxSAT-c-Band's clause at a local optimum with the hard clauses holding: of 12 sampled falsified
//                soft clauses the one of greatest value + 0.15 sqrt(ln t / n), rewarded over the last 54 picks with
//                discount 0.72
#define MS_F_STAY 1
#define MS_F_NOISE 4
#define MS_F_BANDIT 8

// The work counted (S->work), the search's clock: a flip, an occurrence of the flipped variable (its clause's count,
// weight and literal read: the memory touched at random), a literal of a clause scanned, a variable sampled or
// scanned at the pick, a soft clause of the weight update, a literal of a pass over the whole formula (the state
// built from an assignment, the hard clauses checked, the decimation). The weights are fixed numbers: nanoseconds per
// count fitted once to sixteen instances, under which a unit took 0.77 to 1.78 ns there, median 1.05; the
// conflict-driven kernel's CD_W_* are in the same unit.
#define MS_W_FLIP 30
#define MS_W_OCC 10
#define MS_W_SCAN 1
#define MS_W_PICK 4
#define MS_W_SOFT 4
#define MS_W_PASS 16
#define MS_WORK(S, K, cnt) ((S)->work += MS_W_##K * (uint64_t)(cnt))

#ifdef PFA_MAXSAT_LIBC_RAND   // the certificate build: the C library's generator in the reference's call order
static inline uint32_t ms_rnd(MS *S, uint32_t n) { (void)S; return (uint32_t)(rand() % n); }
#else
static inline uint32_t ms_rnd(MS *S, uint32_t n) { return (uint32_t)(((rng_next(&S->rng) >> 32) * (uint64_t)n) >> 32); }
#endif
static inline int ms_coin(MS *S, uint64_t bias) { return ms_rnd(S, 100000000u) < bias; }   // bias in 1e-8

static inline uint32_t ms_var(int32_t lit) { return (uint32_t)lit >> 1; }
static inline int ms_true(const MS *S, int32_t lit) { return S->val[lit >> 1] != (lit & 1); }
static inline int ms_hard(const MS *S, uint32_t c) { return c < S->nh; }
static inline uint32_t ms_clause_of(const MS *S, int32_t pos) { return (uint32_t)S->pcl[pos]; }

static inline void ms_ladd(uint32_t x, uint32_t *list, uint32_t *pos, uint32_t *n) { list[*n] = x; pos[x] = (*n)++; }
static inline void ms_ldel(uint32_t x, uint32_t *list, uint32_t *pos, uint32_t *n) {
    uint32_t p = pos[x]; pos[x] = MS_NONE; (*n)--;
    if (p < *n) { uint32_t y = list[*n]; list[p] = y; pos[y] = p; }
}
static inline void ms_dec_add(MS *S, uint32_t v) { if (S->decpos[v] == MS_NONE && S->score[v] > 0) ms_ladd(v, S->dec, S->decpos, &S->ndec); }
static inline void ms_dec_del(MS *S, uint32_t v) { if (S->decpos[v] != MS_NONE && S->score[v] <= 0) ms_ldel(v, S->dec, S->decpos, &S->ndec); }

static int ms_feasible(const MS *S) {
    for (uint32_t c = 0; c < S->nh; c++) {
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
        S->best_cost = S->cost; S->best_flip = S->total_flips; S->best_time = wall_now() - S->t0; S->best_work = S->work;   // the time: reported only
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

// ---- decimation (nsms_decimation) ----
static void ms_unit_add(MS *S, int32_t pos) {
    uint32_t c = ms_clause_of(S, pos);
    if (ms_hard(S, c)) { S->hu[S->nhu] = pos; S->huposc[c] = (int32_t)S->nhu++; }
    else { S->su[S->nsu] = pos; S->suposc[c] = (int32_t)S->nsu++; }
}
static void ms_unit_del(MS *S, uint32_t c) {
    int32_t *list, *posc; uint32_t *n;
    if (ms_hard(S, c)) { list = S->hu; posc = S->huposc; n = &S->nhu; } else { list = S->su; posc = S->suposc; n = &S->nsu; }
    int32_t p = posc[c]; posc[c] = -1; (*n)--;
    if ((uint32_t)p < *n) { int32_t mv = list[*n]; list[p] = mv; posc[ms_clause_of(S, mv)] = p; }
}

static void ms_decimation(MS *S, int reuse) {
    MS_WORK(S, PASS, 2 * ((uint64_t)S->off[S->m]));
    S->nun = S->n;
    for (uint32_t v = 0; v < S->n; v++) { S->un[v] = v; S->unpos[v] = v; if (!reuse) S->prevdec[v] = MS_NONE; }
    S->nhu = S->nsu = 0;
    for (uint32_t c = 0; c < S->m; c++) {
        S->huposc[c] = S->suposc[c] = -1; S->crem[c] = 0; S->cnl[c] = (uint32_t)(S->off[c + 1] - S->off[c]);
        if (S->cnl[c] == 1) ms_unit_add(S, S->off[c]);
    }
    for (uint32_t it = 0; it < S->n; it++) {
        uint32_t v;
        if (S->nhu > 0 || S->nsu > 0) {
            int32_t *list = S->nhu > 0 ? S->hu : S->su; uint32_t nl = S->nhu > 0 ? S->nhu : S->nsu;
            int32_t lit = S->lits[list[ms_rnd(S, nl)]]; uint32_t pd = S->prevdec[ms_var(lit)];
            for (uint64_t i = 1; i < S->bms; i++) {
                int32_t cl = S->lits[list[ms_rnd(S, nl)]]; uint32_t cd = S->prevdec[ms_var(cl)];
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
            int32_t pos = S->vlit[i]; uint32_t c = ms_clause_of(S, pos);
            if (c >= S->m || S->crem[c]) continue;
            if (ms_true(S, S->lits[pos])) {
                S->crem[c] = 1;
                if (S->cnl[c] == 1) ms_unit_del(S, c);
            } else {
                S->cnl[c]--;
                if (S->cnl[c] == 1) {
                    int32_t unit = -1;
                    for (int32_t p = S->off[c]; p < S->off[c + 1]; p++) if (S->unpos[ms_var(S->lits[p])] != MS_NONE) { unit = p; break; }
                    if (unit >= 0) ms_unit_add(S, unit); else S->crem[c] = 1;
                } else if (S->cnl[c] == 0) { S->crem[c] = 1; ms_unit_del(S, c); }
            }
        }
    }
}

// ---- weights ----
static inline uint64_t ms_udiv(uint64_t a, uint64_t b, unsigned shift) { return a / (b >> shift); }
static inline uint64_t ms_umul(uint64_t a, uint64_t b, unsigned shift) { if (a >= b) a >>= shift; else b >>= shift; return a * b; }

static void ms_hw_reset(MS *S) { S->nhw = 0; for (uint32_t c = 0; c < S->m; c++) S->hwpos[c] = MS_NONE; }

static void ms_init_weights(MS *S, uint64_t avg) {
    MS_WORK(S, SOFT, (uint64_t)S->m);
    uint64_t one = 1ULL << S->shift, sinc = S->sinc << S->shift, coef = S->scoef << S->shift;
    if (S->partial) {
        for (uint32_t c = 0; c < S->nh; c++) S->cw[c] = one;
        for (uint32_t c = S->nh; c < S->m; c++) {
            if (S->weighted) { S->tuned[c] = ms_udiv((uint64_t)S->w[c] << S->shift, avg, S->shift); S->cw[c] = 0; }
            else S->cw[c] = one;
        }
    } else {
        ms_hw_reset(S);
        for (uint32_t c = 0; c < S->m; c++) {
            S->tuned[c] = S->weighted ? ms_umul(coef, ms_udiv((uint64_t)S->w[c] << S->shift, avg, S->shift), S->shift) : coef;
            S->cw[c] = S->tuned[c];
            if (S->cw[c] > sinc) ms_ladd(c, S->hw, S->hwpos, &S->nhw);
        }
    }
}

static void ms_update_scores(MS *S, uint32_t c, int64_t inc) {
    if (S->fspos[c] != MS_NONE) {
        for (int32_t p = S->off[c]; p < S->off[c + 1]; p++) { uint32_t v = ms_var(S->lits[p]); S->score[v] += inc; ms_dec_add(S, v); }
    } else if (S->nsat[c] == 1) { uint32_t v = S->satvar[c]; S->score[v] -= inc; ms_dec_del(S, v); }
}

// The hard clauses' weights are fw.c's failure weights by the increment h_inc, never forgotten: a falsified hard
// clause's rise is on the clock and reaches the score of every variable in it.
// A weight update at the run's end (S->run_end): one whose count is known once it is chosen is not begun when that
// count would pass the end; the rises, whose count is not, stop between two clauses once it has passed. Either way the
// step makes no flip and the run is over (S->over; the class ends it). A clause cut from a rise of fw.c keeps fw.c's
// new weight without its scores: the state is not read again. A run that keeps its budget never meets this: each of
// its updates ended at or before the run's end, the coin that chose it drawn as before.
#define MS_PAST(S, cost) loop_past((S)->work, (S)->run_end, (cost))
static void ms_hard_risen(void *ctx, uint32_t c, uint64_t inc) {
    MS *S = ctx;
    if (S->over || MS_PAST(S, 0)) { S->over = 1; return; }
    MS_WORK(S, SCAN, (uint64_t)(S->off[c + 1] - S->off[c]));
    for (int32_t p = S->off[c]; p < S->off[c + 1]; p++) { uint32_t v = ms_var(S->lits[p]); S->score[v] += (int64_t)inc; ms_dec_add(S, v); }
}

// A soft clause's rise, numbered from the first soft clause: the scores that read its weight follow.
static void ms_soft_risen(void *ctx, uint32_t s, uint64_t inc) {
    MS *S = ctx;
    if (S->over || MS_PAST(S, 0)) { S->over = 1; return; }
    ms_update_scores(S, S->nh + s, (int64_t)inc);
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
            FW soft; fw_open(&soft, S->m - S->nh, S->cw + S->nh, 0, 0, 0);
            fw_rise(&soft, NULL, S->m - S->nh, S->sinc << S->shift, S->weighted ? S->tuned + S->nh : NULL, ms_soft_risen, S);
        }
    } else if (ms_coin(S, S->sprob)) {               // smooth
        uint64_t dec = S->sinc << S->shift;
        if (MS_PAST(S, MS_W_SOFT * (uint64_t)S->nhw)) { S->over = 1; return; }   // the pass's count, known once the coin chose it
        MS_WORK(S, SOFT, (uint64_t)S->nhw);
        for (long i = 0; i < (long)S->nhw; i++) {
            uint32_t c = S->hw[i];
            if (S->fspos[c] == MS_NONE) {
                S->cw[c] -= dec;
                if (S->cw[c] < dec) { ms_ldel(c, S->hw, S->hwpos, &S->nhw); i--; }
                if (S->nsat[c] == 1) { uint32_t v = S->satvar[c]; S->score[v] += (int64_t)dec; ms_dec_add(S, v); }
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
static void ms_init_algo(MS *S) {
    MS_WORK(S, PASS, (uint64_t)S->off[S->m]);
    S->cost = 0; S->ndec = 0; S->nfh = 0; S->nfs = 0;
    for (uint32_t v = 0; v < S->n; v++) { S->score[v] = 0; S->decpos[v] = MS_NONE; }
    for (uint32_t c = 0; c < S->m; c++) {
        S->fhpos[c] = S->fspos[c] = MS_NONE;
        uint32_t k = 0;
        for (int32_t p = S->off[c]; p < S->off[c + 1]; p++) if (ms_true(S, S->lits[p])) { if (++k == 1) S->satvar[c] = ms_var(S->lits[p]); }
        S->nsat[c] = k;
        int64_t cs = (int64_t)S->cw[c];
        if (k == 1) S->score[S->satvar[c]] -= cs;
        else if (k == 0) {
            for (int32_t p = S->off[c]; p < S->off[c + 1]; p++) S->score[ms_var(S->lits[p])] += cs;
            if (ms_hard(S, c)) ms_ladd(c, S->fh, S->fhpos, &S->nfh);
            else { ms_ladd(c, S->fs, S->fspos, &S->nfs); S->cost += (uint64_t)S->w[c]; }
        }
    }
    for (uint32_t v = 0; v < S->n; v++) ms_dec_add(S, v);
}

// SPB-MaxSAT-c-Band's clause at a local optimum with the hard clauses holding (pick_var, update_clause_scores)
static uint32_t ms_bandit(MS *S) {
    enum { ARMS = 12, BACK = 54 }; const double lambda = 0.15, gamma = 0.72, cap = 81 * 20;
    uint32_t smp[ARMS];
    MS_WORK(S, PICK, (ARMS + BACK));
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
    uint64_t slot = S->ltimes % BACK;
    S->sel[slot] = c; S->ctimes[c]++;
    if (S->ltimes > 0) {
        uint64_t opt = S->best_cost < S->cost ? S->best_cost : S->cost;
        double r = (double)((int64_t)S->pre_cost - (int64_t)S->cost) / (double)((int64_t)S->pre_cost - (int64_t)opt + 1);
        int exceed = 0;
        if (S->ltimes < BACK) {
            for (uint64_t i = 0; i < S->ltimes; i++) {
                S->cscore[S->sel[i]] += pow(gamma, (double)(S->ltimes - 1 - i)) * r;
                if (fabs(S->cscore[S->sel[i]]) > cap) exceed = 1;
            }
        } else {
            for (uint64_t i = 0; i < BACK; i++) {
                if (i == slot) continue;
                double d = i < slot ? pow(gamma, (double)(slot - 1 - i)) : pow(gamma, (double)(slot + BACK - 1 - i));
                S->cscore[S->sel[i]] += d * r;
                if (fabs(S->cscore[S->sel[i]]) > cap) exceed = 1;
            }
        }
        if (exceed) for (uint32_t k = S->nh; k < S->m; k++) S->cscore[k] /= 2.0;
    }
    S->pre_cost = S->cost; S->ltimes++;
    return c;
}


static uint32_t ms_select_x(MS *S) {                  // the pick under MS_F_NOISE, MS_F_BANDIT (SPB pick_var)
    int tie = (S->flags & MS_F_NOISE) != 0;
    if (S->ndec > 0) {
        MS_WORK(S, PICK, (S->ndec > S->bms ? S->bms : S->ndec));
        if ((S->flags & MS_F_NOISE) && ms_coin(S, S->rd)) return S->dec[ms_rnd(S, S->ndec)];
        if (S->ndec > S->bms) {
            uint32_t b = S->dec[ms_rnd(S, S->ndec)]; int64_t bs = S->score[b];
            for (uint64_t i = 1; i < S->bms; i++) {
                uint32_t v = S->dec[ms_rnd(S, S->ndec)];
                if (S->score[v] > bs || (tie && S->score[v] == bs && S->stamp[v] < S->stamp[b])) { b = v; bs = S->score[v]; }
            }
            return b;
        }
        uint32_t b = S->dec[0]; int64_t bs = S->score[b];
        for (uint32_t i = 1; i < S->ndec; i++) {
            uint32_t v = S->dec[i];
            if (S->score[v] > bs || (tie && S->score[v] == bs && S->stamp[v] < S->stamp[b])) { b = v; bs = S->score[v]; }
        }
        return b;
    }
    ms_update_weights(S);
    if (S->over) return MS_NONE;
    uint32_t c;
    if (S->nfh > 0) c = S->fh[ms_rnd(S, S->nfh)];
    else if ((S->flags & MS_F_BANDIT) && S->m >= 12) c = ms_bandit(S);
    else c = S->fs[ms_rnd(S, S->nfs)];
    int32_t p0 = S->off[c], p1 = S->off[c + 1];
    MS_WORK(S, PICK, (uint64_t)(p1 - p0));
    if ((S->flags & MS_F_NOISE) && ms_coin(S, S->rw)) return ms_var(S->lits[p0 + (int32_t)ms_rnd(S, (uint32_t)(p1 - p0))]);
    uint32_t b = ms_var(S->lits[p0]);
    if (S->flags & MS_F_NOISE) {
        for (int32_t p = p0 + 1; p < p1; p++) {
            uint32_t v = ms_var(S->lits[p]);
            if (S->score[v] > S->score[b] || (tie && S->score[v] == S->score[b] && S->stamp[v] < S->stamp[b])) b = v;
        }
    } else for (int32_t p = p0 + 1; p < p1; p++) { uint32_t v = ms_var(S->lits[p]); if (S->flips[v] < S->flips[b]) b = v; }
    return b;
}

static uint32_t ms_select(MS *S) {
    if (S->flags & ~MS_F_STAY) return ms_select_x(S);
    MS_WORK(S, PICK, (S->ndec > S->bms ? S->bms : S->ndec));
    if (S->ndec > S->bms) {
        uint32_t b = S->dec[ms_rnd(S, S->ndec)]; int64_t bs = S->score[b];
        for (uint64_t i = 1; i < S->bms; i++) { uint32_t v = S->dec[ms_rnd(S, S->ndec)]; if (S->score[v] > bs) { b = v; bs = S->score[v]; } }
        return b;
    }
    if (S->ndec > 0) {
        uint32_t b = S->dec[0]; int64_t bs = S->score[b];
        for (uint32_t i = 1; i < S->ndec; i++) { uint32_t v = S->dec[i]; if (S->score[v] > bs) { b = v; bs = S->score[v]; } }
        return b;
    }
    ms_update_weights(S);
    if (S->over) return MS_NONE;
    uint32_t c = S->nfh > 0 ? S->fh[ms_rnd(S, S->nfh)] : S->fs[ms_rnd(S, S->nfs)];
    uint32_t b = ms_var(S->lits[S->off[c]]);
    MS_WORK(S, PICK, (uint64_t)(S->off[c + 1] - S->off[c]));
    for (int32_t p = S->off[c] + 1; p < S->off[c + 1]; p++) { uint32_t v = ms_var(S->lits[p]); if (S->flips[v] < S->flips[b]) b = v; }
    return b;
}

static void ms_flip(MS *S, uint32_t v) {
    S->val[v] = !S->val[v]; S->flips[v]++; S->total_flips++;
    if (S->stamp) S->stamp[v] = S->total_flips;
    if (S->trace && S->ktrace < S->ntrace) S->trace[S->ktrace++] = (int32_t)v;
    uint64_t scan = 0;
    const uint32_t *vcl = S->vcl; const uint32_t now = S->val[v];
    for (int32_t i = S->voff[v]; i < S->voff[v + 1]; i++) {
        uint32_t c = vcl[i] >> 1; int tr = now != (vcl[i] & 1);
        if (c >= S->m) continue;
        int64_t cs = (int64_t)S->cw[c];
        if (tr) {
            if (++S->nsat[c] == 1) {
                S->score[v] -= cs; scan += (uint64_t)(S->off[c + 1] - S->off[c]);
                for (int32_t p = S->off[c]; p < S->off[c + 1]; p++) { uint32_t u = ms_var(S->lits[p]); S->score[u] -= cs; ms_dec_del(S, u); }
                S->satvar[c] = v;
                if (ms_hard(S, c)) ms_ldel(c, S->fh, S->fhpos, &S->nfh);
                else { S->cost -= (uint64_t)S->w[c]; ms_ldel(c, S->fs, S->fspos, &S->nfs); }
            } else if (S->nsat[c] == 2) { uint32_t u = S->satvar[c]; S->score[u] += cs; ms_dec_add(S, u); }
        } else {
            if (--S->nsat[c] == 1) {
                scan += (uint64_t)(S->off[c + 1] - S->off[c]) / 2 + 1;   // to the true literal: half on average, counted not measured
                for (int32_t p = S->off[c]; p < S->off[c + 1]; p++) if (ms_true(S, S->lits[p])) {
                    uint32_t u = ms_var(S->lits[p]); S->score[u] -= cs; ms_dec_del(S, u); S->satvar[c] = u; break;
                }
            } else if (S->nsat[c] == 0) {
                S->score[S->satvar[c]] += cs; scan += (uint64_t)(S->off[c + 1] - S->off[c]);
                for (int32_t p = S->off[c]; p < S->off[c + 1]; p++) { uint32_t u = ms_var(S->lits[p]); S->score[u] += cs; ms_dec_add(S, u); }
                S->satvar[c] = MS_NONE;
                if (ms_hard(S, c)) ms_ladd(c, S->fh, S->fhpos, &S->nfh);
                else { S->cost += (uint64_t)S->w[c]; ms_ladd(c, S->fs, S->fspos, &S->nfs); }
            }
        }
    }
    MS_WORK(S, FLIP, 1); MS_WORK(S, OCC, S->voff[v + 1] - S->voff[v]); MS_WORK(S, SCAN, scan);
}

// The limits: flips, work, and the deadline (the one place the search reads the clock: it ends the run, it decides
// nothing before).
static inline int ms_stop(const MS *S) {
    return S->over || S->total_flips >= S->budget || S->work >= S->work_end || (S->seconds && (S->total_flips & 1023) == 0 && wall_now() >= S->until);
}

static void ms_reset_x(MS *S) {                       // the stamps and the bandit, cleared with the weights
    if (S->stamp) memset(S->stamp, 0, S->n * sizeof(uint64_t));
    if (S->cscore) { for (uint32_t c = 0; c < S->m; c++) { S->cscore[c] = 1.0; S->ctimes[c] = 0; } S->ltimes = 0; }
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
            if (!(S->flags & MS_F_STAY)) { ms_decimation(S, S->reuse); S->reuse = 1; }
            MS_WORK(S, SOFT, (uint64_t)S->m);
            for (uint32_t c = 0; c < S->m; c++) S->cw[c] = 1ULL << S->shift;
            ms_init_algo(S);
            S->hf = 0; S->hard = 1;
        }
        for (; S->hf < S->max_flips && !ms_done(S) && !ms_stop(S); S->hf++) { uint32_t v = ms_select(S); if (v == MS_NONE) break; ms_flip(S, v); }
        if (S->hf < S->max_flips && !ms_done(S)) break;   // stopped inside the try
        S->tries++; S->hard = 0;
    }
    S->weighted = saved.weighted; S->partial = saved.partial; S->bms = saved.bms; S->hinc = saved.hinc; S->sinc = saved.sinc;
    S->sprob = saved.sprob; S->scoef = saved.scoef; S->soff = saved.soff; S->max_tries_wo = saved.max_tries_wo;
    S->m = m;
    return !S->hard && S->nfh == 0;
}

// The state built: n variables, m clauses with hard ones first (nh of them), as literal ranges off[m + 1] into lits (a
// literal is 2 v + negated); w[m] the weights, 0 for hard; occ_order, if given, the order the clauses' literals are
// appended to the variables' occurrence lists (the reference appends in file order; NULL for 0..m-1); no clause is
// empty, has a repeated variable, and every soft weight is positive. The clause arrays and best_out are the caller's
// and must outlive the state. A try is max_flips flips. best_out receives the best assignment (0/1 per variable) at
// every improvement, trace the first ntrace flipped variables. init, if given, is the assignment the first try starts
// from in place of the random one (kept if it satisfies the hard clauses, else the hard clauses are solved alone from
// it; a start that satisfies them is recorded as it is, any other goes through the start's decimation). on_best, if
// given, is called with on_ctx and the cost at every improvement of the best, when it is found. No flip is made here.
static MS *ms_open(int n, int m, int nh, const int32_t *off, const int32_t *lits, const int64_t *w, const int32_t *occ_order,
                   long max_flips, uint64_t seed, uint8_t *best_out, int32_t *trace, long ntrace, const uint8_t *init, int flags,
                   void (*on_best)(void *, int64_t), void *on_ctx) {
    MS *S = calloc(1, sizeof *S); S->flags = flags; S->on_best = on_best; S->on_ctx = on_ctx;
    S->n = (uint32_t)n; S->m = S->mall = (uint32_t)m; S->nh = (uint32_t)nh; S->off = off; S->lits = lits; S->w = w;
    S->t0 = wall_now(); S->trace = trace; S->ntrace = ntrace; S->max_flips = (uint64_t)max_flips;
    S->cap_flips = S->max_flips;
    S->rng = (seed << 1) | 1;
#ifdef PFA_MAXSAT_LIBC_RAND
    srand((unsigned)seed);
#endif
    int32_t L = off[m];
    S->pcl = malloc(L * sizeof(int32_t));
    for (int c = 0; c < m; c++) for (int32_t p = off[c]; p < off[c + 1]; p++) S->pcl[p] = c;
    S->voff = calloc(n + 1, sizeof(int32_t)); S->vlit = malloc(L * sizeof(int32_t));
    for (int32_t p = 0; p < L; p++) S->voff[ms_var(lits[p]) + 1]++;
    for (int v = 0; v < n; v++) S->voff[v + 1] += S->voff[v];
    int32_t *fill = malloc(n * sizeof(int32_t)); memcpy(fill, S->voff, n * sizeof(int32_t));
    for (int i = 0; i < m; i++) {
        int c = occ_order ? occ_order[i] : i;
        for (int32_t p = off[c]; p < off[c + 1]; p++) S->vlit[fill[ms_var(lits[p])]++] = p;
    }
    free(fill);
    S->val = calloc(n, 1); S->best = best_out;
    if (init) { memcpy(S->val, init, n); S->init_set = 1; }
    S->cw = malloc(m * sizeof(uint64_t)); S->tuned = malloc(m * sizeof(uint64_t));
    S->nsat = malloc(m * sizeof(uint32_t)); S->satvar = malloc(m * sizeof(uint32_t));
    S->vcl = malloc(L * sizeof(uint32_t));
    for (int32_t i = 0; i < L; i++) { int32_t p = S->vlit[i]; S->vcl[i] = (uint32_t)S->pcl[p] << 1 | (uint32_t)(lits[p] & 1); }
    S->score = malloc(n * sizeof(int64_t));
    S->dec = malloc(n * sizeof(uint32_t)); S->decpos = malloc(n * sizeof(uint32_t));
    S->fh = malloc(m * sizeof(uint32_t)); S->fhpos = malloc(m * sizeof(uint32_t));
    S->fs = malloc(m * sizeof(uint32_t)); S->fspos = malloc(m * sizeof(uint32_t));
    S->hw = malloc(m * sizeof(uint32_t)); S->hwpos = malloc(m * sizeof(uint32_t));
    S->flips = calloc(n, sizeof(uint64_t));
    S->un = malloc(n * sizeof(uint32_t)); S->unpos = malloc(n * sizeof(uint32_t));
    S->hu = malloc(m * sizeof(int32_t)); S->huposc = malloc(m * sizeof(int32_t));
    S->su = malloc(m * sizeof(int32_t)); S->suposc = malloc(m * sizeof(int32_t));
    S->prevdec = malloc(n * sizeof(uint32_t)); S->crem = malloc(m); S->cnl = malloc(m * sizeof(uint32_t));

    S->partial = nh > 0; S->weighted = 0;
    uint64_t total = 0;
    for (int c = nh; c < m; c++) { total += (uint64_t)w[c]; if (w[c] != 1) S->weighted = 1; }
    ms_params(S);
    S->shift = 0;
    if (S->weighted) { unsigned msb = 32; uint64_t t = total; while (t >>= 1) msb++; int r = 63 - (int)msb; S->shift = r > 0 ? (unsigned)r : 0; }
    if (flags & ~MS_F_STAY) {
        if (S->weighted || !S->partial) abort();         // those rules are written for the unweighted partial case only
        if (flags & MS_F_NOISE) { S->stamp = calloc(n, sizeof(uint64_t)); S->rd = 8900000; S->rw = 9100000; }
        if (flags & MS_F_BANDIT) { S->cscore = malloc(m * sizeof(double)); S->ctimes = malloc(m * sizeof(uint32_t)); }
    }
    uint32_t nsoft = (uint32_t)(m - nh);
    S->avg = nsoft > 0 ? ms_udiv(total << S->shift, (uint64_t)nsoft << S->shift, S->shift) : 0;

    S->status = 3; S->best_cost = UINT64_MAX;
    S->nfh = MS_NONE;                                    // ms_done false before the first start
    MS_WORK(S, PASS, 2 * (uint64_t)L); S->work_end = UINT64_MAX; S->run_end = UINT64_MAX; S->slice_end = UINT64_MAX;   // the occurrence lists built
    return S;
}

// The fold of two assignments (fold_one.c) in the Max-SAT class's terms: the variables are the Boolean variables, the
// terms the clauses; a clause's change of cost is its weight when it turns false and minus its weight when it turns
// true; a hard clause false in the giving assignment marks its group as not to be taken. a, which satisfies the hard
// clauses, takes from b every group of differing variables b has lower; b_state: b is the trajectory's state, its
// clauses' truth read from the counts (not inside a try of the hard clauses alone, where the soft counts are not kept).
// Returns the cost a fell by; S->f_work is the work it took, for the caller to charge.
typedef struct { MS *S; const uint8_t *a, *b; int b_state; } MSF;
static inline int msf_true(const MS *S, const uint8_t *x, uint32_t c) {
    for (int32_t p = S->off[c]; p < S->off[c + 1]; p++) if (x[S->lits[p] >> 1] != (S->lits[p] & 1)) return 1;
    return 0;
}
static void msf_terms(void *ctx, int32_t v, PfaFold *F) {
    MS *S = ((MSF *)ctx)->S;
    for (int32_t k = S->voff[v]; k < S->voff[v + 1]; k++) {
        uint32_t c = ms_clause_of(S, S->vlit[k]);
        if (c < S->m) pfa_fold_term_once(F, S->lits + S->off[c], S->off[c + 1] - S->off[c], 1, (int64_t)c, S->fstamp + c);   // a clause read once a pass
    }
}
static void msf_charge(void *ctx, int64_t term, int32_t root, int32_t u) {   // u is always -1: a clause links its differing variables
    MSF *X = ctx; MS *S = X->S; uint32_t c = (uint32_t)term; (void)u;
    int tb = X->b_state ? S->nsat[c] > 0 : msf_true(S, X->b, c);
    if (ms_hard(S, c)) { if (!tb) S->fbad[root] = 1; return; }
    S->fgain[root] += (int64_t)S->w[c] * (!tb - !msf_true(S, X->a, c));
    S->f_scan += (uint64_t)(S->off[c + 1] - S->off[c]) * (X->b_state ? 1 : 2);
}
static const PfaFoldClass msf_class = {msf_terms, msf_charge, NULL};
// room: the work the fold may use (UINT64_MAX: any); when the passes' least cost after the scan does not fit, no fold
// is made, S->f_skipped is set and S->f_work is the scan's.
static uint64_t ms_fold(MS *S, uint8_t *a, const uint8_t *b, int b_state, uint64_t room) {
    MSF X = {S, a, b, b_state};
    int32_t nd = 0; uint64_t occ = 0, read0 = S->F->read, won = 0;
    for (uint32_t v = 0; v < S->n; v++) if (a[v] != b[v]) { S->fdv[nd++] = (int32_t)v; S->fgain[v] = 0; S->fbad[v] = 0; occ += (uint64_t)(S->voff[v + 1] - S->voff[v]); }
    S->f_scan = 0; S->f_skipped = 0;
    if (MS_W_SCAN * ((uint64_t)S->n + 2 * (uint64_t)nd) + MS_W_OCC * 2 * occ > room) { S->f_skipped = 1; S->f_work = MS_W_SCAN * (uint64_t)S->n; return 0; }
    if (nd) {
        pfa_fold(S->F, &msf_class, &X, S->fdv, nd);
        for (int32_t i = 0; i < nd; i++) {
            uint32_t v = (uint32_t)S->fdv[i], r = pfa_fold_root(S->F, v);
            if (S->fbad[r] || S->fgain[r] >= 0) continue;
            if (v == r) won += (uint64_t)-S->fgain[r];
            a[v] = b[v];
        }
        pfa_fold_end(S->F, S->fdv, nd);
    }
    S->f_work = MS_W_SCAN * ((uint64_t)S->n + 2 * (uint64_t)nd + (S->F->read - read0) + S->f_scan) + MS_W_OCC * 2 * occ;
    return won;
}
static void ms_fold_open(MS *S) {   // the loop has a fold move: the arrays, and every try's end state kept for it
    if (S->F) return;
    S->F = pfa_fold_new((int32_t)S->n);
    S->fdv = malloc(S->n * sizeof *S->fdv); S->fgain = malloc(S->n * sizeof *S->fgain); S->fbad = malloc(S->n); S->kept = malloc(S->n);
    S->fstamp = calloc(S->mall, sizeof *S->fstamp);
    S->keep = 1;
}

static int ms_hit(const MS *S, int64_t target) { return S->status != 3 && (int64_t)S->best_cost <= target; }

// The trajectory continued until `budget` flips in all since ms_open, S->work reaches work_end, the deadline `until`
// (of wall_now; 0: none), or a feasible assignment of cost at most target. Stopped inside a try, the try stays open and
// the next call makes the flip this one would have made next: any cut of a run into calls is the same flips.
// A try's start reads the formula whole. Its count, as the start in ms_go charges it: the hard clauses checked (a
// given start: once more), the weights set, the state built; the decimation when a start is not a given feasible one
// and MS_F_STAY is off (left out where the start is given: whether it is feasible is not known before, so the count is
// the least it can be). 0 when no start comes next: a try under way, or one that improved (no restart after it).
static uint64_t ms_start_count(const MS *S) {
    if (S->in_try || S->skip) return 0;
    return MS_W_SOFT * (uint64_t)S->m + MS_W_PASS * (uint64_t)S->off[S->m]
         + MS_W_PASS * (uint64_t)S->off[S->nh] * ((S->init_set ? 1u : 0u) + (S->partial && !S->hard ? 1u : 0u))
         + (!(S->flags & MS_F_STAY) && !S->init_set ? 2 * MS_W_PASS * (uint64_t)S->off[S->m] : 0);
}

static void ms_go(MS *S, uint64_t budget, uint64_t work_end, double until, int64_t target) {
    S->budget = budget; S->work_end = work_end; S->seconds = until > 0; S->until = until;
    for (;;) {
        if (!S->in_try) {
            if (ms_done(S) || ms_stop(S)) return;
            if (!S->skip) {
                // a try's start: not begun when it cannot end before the run's end, nor before the caller's slice's
                // end (slice_end); it is then the first thing the next call makes, so the flips are the same however
                // the run is cut into calls
                uint64_t start = ms_start_count(S);
                if (loop_past(S->work, S->run_end, start) || loop_past(S->work, S->slice_end, start)) return;   // start >= 1 (a soft clause read): as at work >= run_end before
                int force = S->wo >= S->max_tries_wo;
                int given = S->init_set && ms_feasible_w(S);   // a given start that satisfies the hard clauses is the state: recorded as it is, not decimated first
                if (S->from_best && S->partial && !S->hard && S->status != 3) memcpy(S->val, S->best, S->n);   // a try that did not improve is followed by one from the best
                if (S->partial) {                            // p_initVars: the current assignment stands when feasible
                    if ((S->hard || !ms_feasible_w(S)) && !ms_solve_hard(S, force)) return;   // stopped before they held: continued at the next call
                } else ms_init_vars(S, force);
                if (!given && !(S->flags & MS_F_STAY)) { ms_decimation(S, S->reuse); S->reuse = 1; }
                ms_init_weights(S, S->avg);
                ms_reset_x(S);
                ms_init_algo(S);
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
        if (S->keep) { memcpy(S->kept, S->val, S->n); S->kept_set = 1; S->kept_copies++; }   // the state the try ends in, for the loop's fold move (the copy is that move's work)
        S->wo = S->own ? 0 : S->wo + 1; S->tries++; S->in_try = 0;   // only the try's own improvement brings the length back to the shortest
    }
}

// The state moved to the assignment x, which satisfies the hard clauses and costs less than the best: x is the best
// from here. The weights, the flip counts and stamps, the bandit's values and the generator stay; the try under way
// counts as one that improved (a try of ms_solve_hard under way is dropped); the bandit's last cost is the new
// state's, so the move is no reward. Not before the first start (the weights are set there).
// The move to x's count when it is made by a pass over the formula (ms_jump's second branch), else 0 (the first
// branch: the differing variables flipped one by one, a count not known before they are, under half a pass). The
// differing variables are counted as ms_jump counts them, uncharged: ms_jump charges them when it is made.
static uint64_t ms_jump_pass(const MS *S, const uint8_t *x) {
    uint64_t occ = 0, nd = 0;
    for (uint32_t v = 0; v < S->n; v++) if (S->val[v] != x[v]) { nd++; occ += (uint64_t)(S->voff[v + 1] - S->voff[v]); }
    if (!S->hard && 2 * (MS_W_FLIP * nd + 2 * MS_W_OCC * occ) < MS_W_PASS * (uint64_t)S->off[S->m]) return 0;
    return MS_W_SCAN * (uint64_t)S->n + MS_W_PASS * (uint64_t)S->off[S->m];
}
// work_end: the flips of the first branch stop once the count has passed it (UINT64_MAX: none): each flip leaves the
// state whole, but not at x, and the move returns 0 with the best as it was; 1 once at x. A run that keeps its budget
// never stops one: its move ends before the run's end, and the count only grows.
static int ms_jump(MS *S, const uint8_t *x, uint64_t work_end) {
    // the variables that differ are flipped one by one when their occurrences are few against a pass over the formula
    // (the counts of true literals, the scores and the lists follow as in any flip; the flip counts, the stamps and
    // the flips made stay as they were): on a large formula a pass at every move costs more than a short slice
    uint64_t occ = 0, nd = 0;
    for (uint32_t v = 0; v < S->n; v++) if (S->val[v] != x[v]) { nd++; occ += (uint64_t)(S->voff[v + 1] - S->voff[v]); }
    MS_WORK(S, SCAN, (uint64_t)S->n);
    if (!S->hard && 2 * (MS_W_FLIP * nd + 2 * MS_W_OCC * occ) < MS_W_PASS * (uint64_t)S->off[S->m]) {
        for (uint32_t v = 0; v < S->n; v++) if (S->val[v] != x[v]) {
            if (S->work > work_end) return 0;
            uint64_t st = S->stamp ? S->stamp[v] : 0;
            ms_flip(S, v);
            S->flips[v]--; S->total_flips--; if (S->stamp) S->stamp[v] = st;
        }
    } else { memcpy(S->val, x, S->n); ms_init_algo(S); }
    if (S->nfh || S->cost >= S->best_cost) abort();
    memcpy(S->best, x, S->n); S->best_cost = S->cost; S->status = S->cost == 0 ? 0 : 1;
    S->pre_cost = S->cost; S->skip = 1; S->hard = 0;
    return 1;
}

static void ms_close(MS *S) {
    if (S->F) { pfa_fold_free(S->F); free(S->fdv); free(S->fgain); free(S->fbad); free(S->kept); free(S->fstamp); }
    free(S->stamp); free(S->cscore); free(S->ctimes);
    free(S->pcl); free(S->voff); free(S->vlit); free(S->val); free(S->tuned);
    free(S->score); free(S->decpos);
    free(S->cw); free(S->nsat); free(S->satvar);
    free(S->vcl);
    free(S->dec); free(S->fh); free(S->fhpos); free(S->fs); free(S->fspos); free(S->hw); free(S->hwpos); free(S->flips);
    free(S->un); free(S->unpos); free(S->hu); free(S->huposc); free(S->su); free(S->suposc); free(S->prevdec); free(S->crem); free(S->cnl);
    free(S);
}

// One call: the state built, run and freed. The search runs max_flips flips per try until budget flips in all,
// `work` units of work after the building (0: no limit), the deadline seconds from the call (0: none), or a feasible
// assignment of cost at most target. Writes the best assignment to best_out and the first ntrace flipped variables to
// trace, returns the best cost (-1 if no feasible assignment). stats[8]: flips, tries, the flip of the best, seconds,
// status, seconds at the best, the work counted, the work at the best. init as in ms_open.
static int64_t ms_run(int n, int m, int nh, const int32_t *off, const int32_t *lits, const int64_t *w, const int32_t *occ_order,
                      long max_flips, long budget, uint64_t work, double seconds, int64_t target, uint64_t seed,
                      uint8_t *best_out, int32_t *trace, long ntrace, double *stats, const uint8_t *init) {
    MS *S = ms_open(n, m, nh, off, lits, w, occ_order, max_flips, seed, best_out, trace, ntrace, init, 0, NULL, NULL);
    ms_go(S, (uint64_t)budget, work > 0 ? S->work + work : UINT64_MAX, seconds > 0 ? S->t0 + seconds : 0, target);
    if (stats) {   // a try the limit cut counts as a try
        stats[0] = (double)S->total_flips; stats[1] = (double)(S->tries + ((S->in_try || S->hard) && !ms_hit(S, target))); stats[2] = (double)S->best_flip;
        stats[3] = wall_now() - S->t0; stats[4] = S->status; stats[5] = S->best_time; stats[6] = (double)S->work; stats[7] = (double)S->best_work;
    }
    int64_t best = S->status == 3 ? -1 : (int64_t)S->best_cost;
    ms_close(S);
    return best;
}

int64_t pfa_maxsat_run(int n, int m, int nh, const int32_t *off, const int32_t *lits, const int64_t *w, const int32_t *occ_order,
                       long max_flips, long budget, uint64_t work, double seconds, int64_t target, uint64_t seed,
                       uint8_t *best_out, int32_t *trace, long ntrace, double *stats) {
    return ms_run(n, m, nh, off, lits, w, occ_order, max_flips, budget, work, seconds, target, seed, best_out, trace, ntrace, stats, NULL);
}

// The same from a given assignment (init, 0/1 per variable).
int64_t pfa_maxsat_run_from(int n, int m, int nh, const int32_t *off, const int32_t *lits, const int64_t *w, const int32_t *occ_order,
                            long max_flips, long budget, uint64_t work, double seconds, int64_t target, uint64_t seed,
                            uint8_t *best_out, int32_t *trace, long ntrace, double *stats, const uint8_t *init) {
    return ms_run(n, m, nh, off, lits, w, occ_order, max_flips, budget, work, seconds, target, seed, best_out, trace, ntrace, stats, init);
}
