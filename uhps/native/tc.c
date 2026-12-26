// The timetabling core, shared by ctt.c, exams.c, courses.c and roster.c (each includes it; each prices its own
// constraints): the walk's state, its annealing in cycles (T0 -> T1 geometrically over a cycle's work, the cycle's
// length doubling; T1 at most TC_END of the light rise (the lower tenth of the rises moves offer, never below the
// smallest), so a cycle ends as a descent on the lightest term; a later cycle starts from the walk's best at TR, or
// from its fold with another state; a timed walk instead runs one cycle, T0 -> T1 over a span of process CPU, faster
// while more than a set share of the priced moves are accepted and started over from its best when stalled, where a
// class sets these), its
// books, best, slice and fold; and, for the classes whose items take a (period, room), the unassigned items, the move's
// log and its undo, and the Kempe chain between two periods and its swap. A class's state begins with a Tc and sets its
// hooks.
#ifndef UHPS_TC_C
#define UHPS_TC_C
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "common.c"

#define TC_END 0.125 // a cycle's end temperature at most this share of the light rise
#define TC_Q 0.1      // the light rise: this quantile of the rises offered (tracked in log steps of TC_QS)
#define TC_QS 0.01

typedef struct Tc Tc;
struct Tc {
    int n;                               // items: lectures, exams, a roster's cells
    int *ps, *rs;                        // the class's state: period and room of each item, -1 unassigned (rs NULL: one array)
    int *un, *unpos, nun;                // the unassigned items
    int *ol, *op, *or_, nlog, logcap;    // inverse edits, by default item, old period and room (-1 if unassigned)
    int *A, *B, *inA, *inB, na, nb;      // the Kempe chain's two sides
    long *tabu;                          // insert-and-eject's (item, period) tabu
    int *bp, *br, partial; long beste;   // the walk's best, possibly a partial state for repair
    int *fp, *fr, fpend, fcyc; Rank fb0; // the other state a fold takes at the next cycle's start; that cycle's start best
    double T0, T1, TR, mix, scale, temp; // first cycle's temperatures, a later cycle's start, move2's share, their unit
    double low, light;                   // the smallest rise a move has offered; the rises' TC_Q quantile
    long cyc_len, cyc_at;                // this cycle's length and the work into it
    double clk0, clk1;                   // a timed walk's one cycle: its span in process CPU (clk1 0: cycles by work)
    double mixw; long wm[2], nm[2];      // move2's share of the counted work (0: mix is its share of the draws), the
                                         // work and count of each kind
    double ratio, f, ft; long priced, pri0, acc0;   // a timed walk's cooling sped up where more than ratio of the
                                         // priced moves are accepted (0: none): its share f of the cycle at CPU ft
    double reheat, bt;                   // a timed walk starts over from its best at this temperature (in the unit)
                                         // once stalled (0: never); the CPU of its last new best
    uint64_t rng;
    long work, moves, accepted, folds, fold_falls, cycles;
    // the run's end (common.c's cap): the count a slice may reach (LONG_MAX outside one) and whether a unit was refused
    // there (the slice stops); the class's most work of a unit, set when its walk is made: the restore to the best, the
    // fold's cross, one round of insert-and-eject, one move of either kind (most_move_timed in a timed walk where set)
    long end; int capped;
    long most_restore, most_cross, most_round, most_move, most_move_timed;
    // the class: an item placed and lifted; the energy moves are priced by; the best kept; the state set to the walk's
    // best at a cycle's start; the fold; insert-and-eject; the two moves; the room of period p an item of a Kempe chain
    // takes, r its old one (-1: none fits); the books' last entry; the items of period p linked to x marked on a side;
    // the state freed
    void (*put)(void *, int, int, int), (*lift)(void *, int), (*keep)(void *), (*restore)(void *), (*cross)(void *),
         (*eject)(void *, long), (*move)(void *), (*move2)(void *), (*links)(void *, int, int, int), (*release)(void *);
    double (*search)(void *);
    int (*home)(void *, int, int, int);
    long (*book)(void *);
};

// the walk's settings and generator; its best and the fold's arrays for n items, two arrays each when two
static void tc_init(Tc *W, int n, int two, uint64_t seed, double T0, double T1, double TR, double mix, long cycle) {
    W->end = LONG_MAX;
    W->n = n; W->T0 = T0; W->T1 = T1; W->TR = TR; W->mix = mix; W->scale = 1.0; W->cyc_len = cycle > 0 ? cycle : 1;
    W->low = HUGE_VAL; W->light = 0;
    W->rng = seed * 2 + 1;
    for (int i = 0; i < 4; i++) rng_next(&W->rng);
    W->bp = malloc(sizeof(int) * n); W->fp = malloc(sizeof(int) * n);
    if (two) { W->br = malloc(sizeof(int) * n); W->fr = malloc(sizeof(int) * n); }
    for (int i = 0; i < n; i++) { W->bp[i] = -1; if (two) W->br[i] = -1; }
}

// a deadline in process CPU seconds (Python's time.process_time; 0: none) for a class's greedy start and
// insert-and-eject, set by its caller for one run
static _Thread_local double tc_cpu_end;
void uhps_tc_deadline(double t) { tc_cpu_end = t; }
static int tc_late(void) { return tc_cpu_end > 0 && cpu_now() >= tc_cpu_end; }

static int tc_fits(Tc *W, long most) { return cap_try(W->work, most, W->end, &W->capped); }

static void tc_list(Tc *W, int i) { W->unpos[i] = W->nun; W->un[W->nun++] = i; }
static void tc_unlist(Tc *W, int i) { int k = W->unpos[i], m = W->un[--W->nun]; W->un[k] = m; W->unpos[m] = k; W->unpos[i] = -1; }

// Complete a fixed order, or sample the live unassigned list. Lift returns
// displaced items to that list and put retires the winner, even during repair.
static inline void tc_repair(Tc *W, long rounds, long most, const int *order, int draws, const double *key,
                             int first, int end, void (*row)(void *, int, int, Choice *), void (*take)(void *, int, Choice)) {
    for (long it = 0; it < rounds && W->nun && ((it & 63) || !tc_late()) && tc_fits(W, most); it++) {
        Choice item = CHOICE_EMPTY;
        for (int k = 0; k < draws; k++) {
            int j = W->un[rng_below(&W->rng, W->nun)];
            choice_offer(&item, j, 0, key ? key[j] : 0, NULL);
        }
        int i = order ? order[it] : item.value;
        Choice place = choice_complete(W, i, first, end, row, NULL);
        if (place.value >= 0) take(W, i, place);
    }
}

// the (period, room) state ps, rs of n items, all unassigned; the log, the chain's sides and the tabu over P periods
static void tc_items(Tc *W, int n, int *ps, int *rs, int P) {
    W->n = n; W->ps = ps; W->rs = rs;
    W->un = malloc(sizeof(int) * n); W->unpos = malloc(sizeof(int) * n);
    W->logcap = 4 * n + 8;
    W->ol = malloc(sizeof(int) * W->logcap); W->op = malloc(sizeof(int) * W->logcap); W->or_ = malloc(sizeof(int) * W->logcap);
    W->A = malloc(sizeof(int) * n); W->B = malloc(sizeof(int) * n); W->inA = calloc(n, sizeof(int)); W->inB = calloc(n, sizeof(int));
    W->tabu = calloc((long)n * P, sizeof(long));
    for (int i = 0; i < n; i++) { ps[i] = rs[i] = -1; tc_list(W, i); }
}

static void tc_free(Tc *W) {
    free(W->un); free(W->unpos); free(W->ol); free(W->op); free(W->or_); free(W->A); free(W->B); free(W->inA); free(W->inB);
    free(W->tabu); free(W->bp); free(W->br); free(W->fp); free(W->fr);
}

// logged lifts and puts, undone in reverse by tc_undo
static void tc_log(Tc *W, int i, int p, int r) {
    if (W->nlog == W->logcap) {
        W->logcap = W->logcap ? 2 * W->logcap : 4;
        W->ol = realloc(W->ol, sizeof(int) * W->logcap); W->op = realloc(W->op, sizeof(int) * W->logcap); W->or_ = realloc(W->or_, sizeof(int) * W->logcap);
    }
    W->ol[W->nlog] = i; W->op[W->nlog] = p; W->or_[W->nlog++] = r;
}
static void tc_lift_log(Tc *W, int i) { tc_log(W, i, W->ps[i], W->rs[i]); W->lift(W, i); }
static void tc_put_log(Tc *W, int i, int p, int r) { tc_log(W, i, -1, -1); W->put(W, i, p, r); }
typedef void (*TcEdit)(void *, int, int, int);
static inline void tc_rewind(Tc *W, TcEdit restore) {
    while (W->nlog > 0) {
        int k = --W->nlog;
        restore(W, W->ol[k], W->op[k], W->or_[k]);
    }
}
static void tc_restore_item(void *h, int i, int p, int r) {
    Tc *W = h;
    if (p < 0) W->lift(W, i); else W->put(W, i, p, r);
}
static void tc_undo(Tc *W) { tc_rewind(W, tc_restore_item); }

// Keep partial states for repair until the first complete feasible one. The fixed repair
// cost drops out on a feasible state, leaving the exact objective in beste.
static Rank tc_rank(const Tc *W) { return (Rank){W->partial, W->beste}; }
int uhps_tc_partial(void *h) { return ((Tc *)h)->partial; }
static int tc_record(Tc *W, Rank rank) {
    if (!inc_better(rank, tc_rank(W), 0)) return 0;
    if (W->reheat > 0) W->bt = cpu_now();
    W->partial = rank.hard; W->beste = rank.primary;
    memcpy(W->bp, W->ps, sizeof(int) * W->n);
    if (W->rs) memcpy(W->br, W->rs, sizeof(int) * W->n);
    return 1;
}
static void tc_keep(Tc *W, int ok, long e) { tc_record(W, (Rank){!ok, e}); }
// no best yet: the next state kept, partial or not, becomes it
static void tc_unset(Tc *W) { W->partial = 1; W->beste = LONG_MAX; }

static inline int tc_accept(Tc *W, double d) {
    W->priced++;
    if (d <= 0) return 1;
    if (d < W->low) W->low = d;
    if (W->light == 0) W->light = d;
    else W->light *= d < W->light ? exp(-TC_QS * (1 - TC_Q)) : exp(TC_QS * TC_Q);
    return rng_unit(&W->rng) < exp(-d / W->temp);
}

// Price a logged move by its steering delta. Only an accepted state competes for the record.
static inline int tc_trial(Tc *W, double delta, TcEdit restore) {
    if (tc_accept(W, delta)) { W->accepted++; W->keep(W); return 1; }
    tc_rewind(W, restore);
    return 0;
}
static void tc_offer(Tc *W, double delta) { tc_trial(W, delta, tc_restore_item); }

// A priced exchange offers a room and an optional partner for the drawn
// destination. The price includes returning the partner to the vacated place.
typedef struct { Tc *w; Choice place; int room; } TcKick;
static int tc_return(void *h, int i, int p) {
    TcKick *k = h;
    k->w->put(k->w, i, p, i == k->place.detail ? k->room : k->place.value);
    return 1;
}

static inline void tc_kick(Tc *W, int periods, int (*price)(void *, int, int)) {
    int item[2], site[2];
    TcKick k = {W, CHOICE_EMPTY};
    Ruin b = ruin_draw((Ruin){item, 0, site}, 1, W->n, periods, &W->rng, &k, price);
    if (!b.n || !tc_accept(W, k.place.key)) return;
    int i = item[0], j = k.place.detail;
    if (j >= 0) { item[b.n] = j; site[b.n++] = W->ps[i]; k.room = W->rs[i]; }
    if (W->ps[i] >= 0) W->lift(W, i);
    if (j >= 0) W->lift(W, j);
    ruin_rebuild(b, &k, tc_return, NULL);
    W->accepted++;
    W->keep(W);
}

// x onto the chain's side B (side 1) or A, unless there
static void tc_mark(Tc *W, int x, int side) {
    int *in = side ? W->inB : W->inA;
    if (in[x]) return;
    in[x] = 1;
    if (side) W->B[W->nb++] = x; else W->A[W->na++] = x;
}

// the Kempe chain between periods p1 and p2 from the items marked on A: each item of a side marks the items of the
// other period linked to it onto the other side, until neither grows
static void tc_chain(Tc *W, int p1, int p2) {
    for (int ha = 0, hb = 0; ha < W->na || hb < W->nb;) {
        for (; ha < W->na; ha++) W->links(W, W->A[ha], p2, 1);
        for (; hb < W->nb; hb++) W->links(W, W->B[hb], p1, 0);
    }
}

// Append one chain to a move. All lifts precede placement, so both sides
// can reuse the vacated rooms. Price the move only after its last chain.
static int tc_shift(Tc *W, int p1, int p2, int rooms) {
    int na = W->na, nb = W->nb, start = W->nlog;
    for (int i = 0; i < na; i++) tc_lift_log(W, W->A[i]);
    for (int i = 0; i < nb; i++) tc_lift_log(W, W->B[i]);
    for (int side = 0; side < 2; side++) {
        int *X = side ? W->A : W->B, nx = side ? na : nb, p = side ? p2 : p1;
        for (int i = 0; i < nx; i++) {
            int x = X[i], old = start + (side ? i : na + i);
            if (rooms) { tc_put_log(W, x, W->op[old], p); continue; }
            int r = W->home(W, x, p, W->or_[old]);
            if (r < 0) return 0;
            tc_put_log(W, x, p, r);
        }
    }
    return 1;
}

static void tc_swap(Tc *W, int p1, int p2) {
    double e0 = W->search(W);
    W->nlog = 0;
    if (tc_shift(W, p1, p2, 0)) tc_offer(W, W->search(W) - e0);
    else tc_undo(W);
}

static void tc_unmark(Tc *W) {
    for (int i = 0; i < W->na; i++) W->inA[W->A[i]] = 0;
    for (int i = 0; i < W->nb; i++) W->inB[W->B[i]] = 0;
    W->na = W->nb = 0;
}

// a step of the walk: at a cycle's end the next starts (from the walk's best, or its fold); insert-and-eject every 64
// moves while items are unassigned; move2 at its share, else move. Each part is made only if its most work fits under
// the slice's end (a class's insert-and-eject reads tc_fits before each round).
static void tc_step(Tc *W) {
    if (W->cyc_at >= W->cyc_len) {
        if (!tc_fits(W, W->most_restore + (W->fpend ? W->most_cross : 0))) return;
        W->cycles++; W->cyc_at = 0; W->cyc_len *= 2;
        W->restore(W);
        if (W->fcyc && inc_better(tc_rank(W), W->fb0, 0)) W->fold_falls++;
        W->fcyc = W->fpend; W->fb0 = tc_rank(W);
        if (W->fpend) { W->cross(W); W->folds++; W->fpend = 0; }
        if (W->nun) W->eject(W, 50L * W->n);
    }
    if ((W->moves & 255) == 0) {
        double T0 = (W->cycles ? (W->clk1 > 0 && W->reheat > 0 ? W->reheat : W->TR) : W->T0) * W->scale, T1 = fmin(W->T1 * W->scale, TC_END * fmax(W->low, W->light));
        double f = W->clk1 > 0 ? fmin(1.0, fmax(0.0, (cpu_now() - W->clk0) / (W->clk1 - W->clk0)))
                               : (double)W->cyc_at / W->cyc_len;
        if (W->clk1 > 0 && W->reheat > 0 && W->temp < W->reheat * W->scale && W->bt > W->clk0) {   // below it, a walk with a
            double t = cpu_now();   // new best in this cycle but none since for as long as the cycle took to it, and a
            if (t - W->bt > fmax(W->bt - W->clk0, 0.05 * (W->clk1 - W->clk0)) && t < W->clk1) {   // twentieth of the span, starts over
                if (!tc_fits(W, W->most_restore)) return;
                W->restore(W); W->cycles++;
                W->clk0 = W->ft = W->bt = t; W->f = 0;   // (bt = clk0: no new best yet in the new cycle)
                T0 = W->reheat * W->scale; f = 0;
            }
        }
        if (W->clk1 > 0 && W->ratio > 0) {   // the rest of the cycle spread over the CPU left, b times faster while a
            double t = cpu_now(), b = 1.0;   // share a > ratio of the moves priced since accepted (b = a / ratio)
            long dp = W->priced - W->pri0, da = W->accepted - W->acc0;
            if (dp > 0 && da > W->ratio * dp) b = da / (W->ratio * dp);
            if (t > W->ft) W->f = W->ft >= W->clk1 ? 1.0 : fmin(1.0, W->f + fmin(1.0, b * (t - W->ft) / (W->clk1 - W->ft)) * (1 - W->f));
            W->ft = t; W->pri0 = W->priced; W->acc0 = W->accepted;
            f = W->f;
        }
        W->temp = T0 * pow(T1 / T0, f);
    }
    if (!tc_fits(W, 1 + W->most_move + (W->nun && ((W->moves + 1) & 63) == 0 ? W->most_round : 0))) return;
    long w0 = W->work;
    W->moves++; W->work++;
    if (W->nun && (W->moves & 63) == 0) W->eject(W, 1);
    int two = rng_unit(&W->rng) < W->mix;
    long w1 = W->work;
    if (two) W->move2(W); else W->move(W);
    W->wm[two] += W->work - w1; W->nm[two]++;
    if (W->mixw > 0 && (W->moves & 255) == 0 && W->nm[0] && W->nm[1]) {   // draws that give move2 mixw of the work
        double a0 = (double)W->wm[0] / W->nm[0], a1 = (double)W->wm[1] / W->nm[1];
        W->mix = W->mixw * a0 / (W->mixw * a0 + (1 - W->mixw) * a1);
    }
    W->cyc_at += W->work - w0;
}

// a timed walk: one cycle cooling T0 -> T1 as the process CPU goes from t0 to t1, its move's most work the timed one's
static void tc_clock(Tc *W, double t0, double t1) {
    W->clk0 = W->ft = W->bt = t0; W->clk1 = t1; W->cyc_len = LONG_MAX;
    if (W->most_move_timed) W->most_move = W->most_move_timed;
}

// the walk for `left` work or to a best of zero, no step past the run's end (common.c's cap)
static long tc_slice(Tc *W, long left) {
    long until = W->work + (left > 0 ? left : 1), w0 = W->work;
    W->end = cap_open(W->work); W->capped = 0;
    WorkClock timer = {cpu_deadline, W->work};
    while (W->work < until && W->beste > 0 && !W->capped) {
        if (work_late(&timer, W->work)) { W->capped = 1; break; }
        tc_step(W);
    }
    // Only a work-based cycle advances to the slice boundary. A timed walk pays for completed steps.
    if (!W->clk1 && W->work < until && !W->capped) W->work = until < W->end ? until : W->end;
    cap_close(W->work - w0);
    W->end = LONG_MAX;
    return W->beste;
}

// the fold with another state (P, R): the walk's next cycle starts from the fold of its best with it instead of its
// best; annealing for `left` work. Returns 1 when the walk's best fell.
static int tc_fold(Tc *W, const int *P, const int *R, long left) {
    Rank b0 = tc_rank(W);
    memcpy(W->fp, P, sizeof(int) * W->n);
    if (R) memcpy(W->fr, R, sizeof(int) * W->n);
    W->fpend = 1;
    tc_slice(W, left);
    return inc_better(tc_rank(W), b0, 0);
}

// the best state into P (and R); returns its energy
static long tc_best(Tc *W, int *P, int *R) {
    memcpy(P, W->bp, sizeof(int) * W->n);
    if (R) memcpy(R, W->br, sizeof(int) * W->n);
    return W->beste;
}

// books: moves, accepted, folds, cycles started from a fold that lowered the walk's best, cycles, work, the class's entry
static void tc_books(Tc *W, int64_t *out) {
    out[0] = W->moves; out[1] = W->accepted; out[2] = W->folds; out[3] = W->fold_falls; out[4] = W->cycles; out[5] = W->work;
    out[6] = W->book(W);
}

// the walk's API for every class (the handle is the class's state, which begins with its Tc): the state freed, the
// work, the books (the seventh: the class's entry), the best state into P and, where the class has rooms, R (NULL
// otherwise) and its energy, a slice, the fold with another state, the walk timed (tc_clock)
void uhps_tc_free(void *h) { ((Tc *)h)->release(h); }
long uhps_tc_work(void *h) { return ((Tc *)h)->work; }
void uhps_tc_books(void *h, int64_t *out) { tc_books(h, out); }
long uhps_tc_best(void *h, int *P, int *R) { return tc_best(h, P, R); }
long uhps_tc_slice(void *h, long left) { return tc_slice(h, left); }
int uhps_tc_fold(void *h, const int *P, const int *R, long left) { return tc_fold(h, P, R, left); }
void uhps_tc_clock(void *h, double t0, double t1) { tc_clock(h, t0, t1); }
#endif
