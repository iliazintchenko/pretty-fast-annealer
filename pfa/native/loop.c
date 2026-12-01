// The loop, once, for every class: moves on one best state under one clock of counted work.
// A class gives the loop its clock (the count of the memory its kernels touch, in one unit for all of them, `unit` of
// them a nominal second) and a table of moves. A move is three functions on the class's own context:
//   slice(until) -> gain   work from the state the move is in until the clock reads `until`, or until its own end;
//                          returns how far the common best fell in the slice, in the class's unit of cost
//   take() -> taken        the hand-over: bring the move's state to the common best. Returns 0 when the move
//                          declines (it cannot use the best yet, or its own state is better in its own terms), and
//                          the offer then stands (NULL: the move reads the best by itself at no cost worth a rule)
//   stalled()              nonzero when the slice ended because the move brings nothing more from where it stands,
//                          by the kernel's own sign of it (NULL: the kernel has none)
// Everything that is not a class's state or move is here and nowhere else:
//   The clock. Every length, share and rate is read off the count, so a run is a function of the seed and the budget.
//       What a count of each kind of touch is worth is the clock's too (loop_weight, below).
//   The cycle. Each cycle every move is asked, in the table's order, for its share of `cycle` nominal seconds. A
//       move's first slice may have a length of its own (`first`: the class knows what a first state costs).
//   The share. A move's gain is its slices' gain per nominal second of the work they took, smoothed by halves; its
//       share is its gain over the sum of all the moves', with a floor under every move (1 / 4n: an eighth for two
//       moves, so the other has at most seven eighths); the last move of the table has what the others leave. With
//       `value` given the gain is the fall as a part of the best's cost, so the cost's unit drops out.
//   The hand-over. A best is offered to a move at its first slice and whenever the best has fallen by another move's
//       slice since the move last took it; an offer declined is made again at the move's next slice. take() is on
//       the slice's clock, but at most half of the slice: where the hand-over is longer than a short slice, the slice
//       would hold no move at all whenever another move had improved, the move would show no gain and keep the floor
//       for the whole run. A move with a hand-over is given a count of work (the hand-over's cost is taken from it);
//       a move without one is given the time the cycle allots.
//   The move that cannot be cut. A slice may end late: a move whose step is a whole restart ignores `until`. With
//       `carry` set the loop keeps a balance for each move, what it took beyond what it was given over all its
//       turns: a slice is shortened by the balance, and a move whose balance covers the whole of its next slice sits
//       that turn out. Over the run every move has its share of the work, and the longest uncuttable step sets the
//       real length of a cycle (the rule "the next pull to the move furthest behind its share", in cycles). With
//       carry 0 a late end is forgiven at once: the Max-SAT cycle as it was written.
//   The stall. A move is stalled when it says so after a slice, or, with `patience` set, when that many of its
//       slices in a row brought nothing. It is then not asked, and its share of the cycle goes to the moves that are,
//       until the best has fallen by another move's slice (the hand-over gives it the new state) or until the work
//       since is `back` times what its last slice took, `back` doubling at every return that brings nothing and
//       going back to one at a gain of its own. When every move is stalled, the one whose wait is shortest is
//       asked again at once (the waits go on doubling, so the loop spends less and less on moves that bring
//       nothing, and never stops before the budget); with `giveup` the loop ends instead (LOOP_STALLED) and what a
//       fresh start is, is the class's.
//   The end. The count reaching `end`, or stop() (the class's target reached, its optimum proven, a wall deadline),
//       both read at the top of a cycle: a cycle that began is finished, every move seeing the end in its own slice
//       (the Max-SAT cycle's way, whose moves read the end themselves); with `midstop`, stop() is read before every
//       slice, for moves that do not know the class's target.
// The constants of the Max-SAT cycle are the defaults of loop_init(): a cycle of 4 nominal seconds, gains started
// at 1 unit of cost a second with a floor of a thousandth under them, halves for the smoothing, no ledger, no
// patience. With them, and two moves that never report a stall, this is that cycle to the last count of work.
#ifndef PFA_LOOP_C
#define PFA_LOOP_C
#include <math.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#ifdef LOOP_TRACE
#include <stdio.h>
#endif

enum { LOOP_BUDGET = 1, LOOP_STOP = 2, LOOP_STALLED = 3 };   // why loop_run() returned

// The clock's unit. A kernel counts its touches by kind (a flip, an occurrence, a watch visited, a literal scanned);
// what one count of a kind is worth on the clock is the loop's rule, the same for every kernel of every class, so that
// a unit is about a nanosecond wherever it is counted and the shares are shares of time. A kind has a weight in the
// cache, `base` (what the kernels' fixed weights are today), and `mu`, how much dearer a count is when the reads it
// makes at random lie in a structure that does not fit the cache; `bytes` is that structure's size, known when the
// class has loaded its instance:
//     weight = base * (1 + mu * miss(bytes)),     miss = 0 up to LOOP_MISS_FROM, 1 from LOOP_MISS_TO, linear in log2 between
// The curve is a fixed model of a machine, the same numbers on every machine, so a run stays a function of the seed
// and the budget. The class calls loop_weight() once per kind after loading and adds weight * count as it works: the
// clock stays an integer count. First reading of mu from five files (clock_fit.py): about 11 for a conflict-driven
// kernel's propagation events on the bytes of its value array, about 14 for a flip kernel's scanned literal on the
// bytes of its per-variable scores, about 1 for an occurrence; to be fitted on the calibration's fourteen files
// before any kernel is given these weights. No kernel uses them yet.
#define LOOP_MISS_FROM ((double)(2 << 20))
#define LOOP_MISS_TO ((double)(1 << 30))
static inline double loop_miss(uint64_t bytes) {
    double b = (double)bytes;
    return b <= LOOP_MISS_FROM ? 0 : b >= LOOP_MISS_TO ? 1 : log2(b / LOOP_MISS_FROM) / log2(LOOP_MISS_TO / LOOP_MISS_FROM);
}
static inline uint32_t loop_weight(double base, double mu, uint64_t bytes) {
    double w = base * (1 + mu * loop_miss(bytes));
    return w < 1 ? 1 : (uint32_t)(w + 0.5);
}

typedef struct LoopMove {
    const char *name;
    void *ctx;
    double (*slice)(void *ctx, uint64_t until);
    int (*take)(void *ctx);
    int (*stalled)(void *ctx);
    double least;                 // the shortest slice the move is ever asked for, in nominal seconds (0: none)
    double first;                 // the length of its first slice, in nominal seconds (0: its share of the cycle)
    // the loop's own
    double gain, share;           // the smoothed gain per nominal second; the share of the cycle now
    uint64_t used, debt;          // the work of its slices in all; what it took beyond what it was given (carry)
    long slices, sat_out, takes;  // slices made, turns passed over, hand-overs taken
    int offer, dry;               // the best is on offer to it; its slices in a row without a gain
    int out; uint64_t out_at, wake; double back;   // stalled: the count of falls of the best then, the count at which it is asked again, the factor of that wait
} LoopMove;

typedef struct Loop {
    uint64_t (*clock)(void *ctx); // the work counted so far, by every kernel of the class and by the class's own passes
    int (*stop)(void *ctx);       // nonzero: the run is over for a reason of the class's (NULL: never)
    double (*value)(void *ctx);   // the best's cost (NULL: the gains are in the cost's own unit)
    void *ctx;
    double unit, cycle;           // counts of work in a nominal second; nominal seconds of a cycle (INFINITY: one slice each, uncut)
    double gain0, floor;          // the gain every move starts with; the floor under a gain in the shares, as a part of gain0
    int carry, patience;          // late ends are taken off the next slices; slices in a row without a gain that make a stall (0: the kernel's sign alone)
    int midstop;                  // stop() is read before every slice, not only at the top of a cycle (0: the Max-SAT cycle's way)
    int giveup;                   // every move stalled ends the loop (LOOP_STALLED); 0: the move whose wait is shortest is asked again at once
    uint64_t end;                 // the count the run ends at (UINT64_MAX: none)
    LoopMove *moves; int n;
    long cycles; uint64_t falls;  // cycles made; slices in which the best fell
} Loop;

static void loop_init(Loop *L, uint64_t (*clock)(void *), int (*stop)(void *), void *ctx, double unit, uint64_t end, LoopMove *moves, int n) {
    memset(L, 0, sizeof *L);
    L->clock = clock; L->stop = stop; L->ctx = ctx; L->unit = unit; L->end = end; L->moves = moves; L->n = n;
    L->cycle = 4.0; L->gain0 = 1.0; L->floor = 1e-3;
    for (int i = 0; i < n; i++) {
        LoopMove *m = &moves[i];
        m->gain = L->gain0; m->share = 1.0 / n; m->used = m->debt = 0; m->slices = m->sat_out = m->takes = 0;
        m->offer = 1; m->dry = 0; m->out = 0; m->out_at = m->wake = 0; m->back = 1;
    }
}

static inline double loop_now(const Loop *L) { return (double)L->clock(L->ctx) / L->unit; }   // the clock in nominal seconds

// The count at which a slice of `ask` nominal seconds that starts at the count w1 ends: the first count whose
// nominal time is `ask` past w1's (so "the clock reads less than t1 + ask" and "the count is under this" are one
// test). UINT64_MAX when ask is infinite.
static uint64_t loop_until(const Loop *L, uint64_t w1, double ask) {
    double until = (double)w1 / L->unit + ask;
    if (!(until * L->unit < 1.8e19)) return UINT64_MAX;
    uint64_t c = (uint64_t)(until * L->unit);
    if (c < w1) c = w1;
    while (c > w1 && (double)(c - 1) / L->unit >= until) c--;
    while ((double)c / L->unit < until) c++;
    return c;
}

// One slice of move m, asked for `ask` nominal seconds: the hand-over, then the move, then the books (the gain
// smoothed, the work, the balance, the offer to the others, the stall). Returns the gain of the slice. Also the
// class's way to make a slice outside the cycle (a first state that is one move's own).
static double loop_slice(Loop *L, LoopMove *m, double ask) {
    double t1 = loop_now(L), want = fmax(m->least, ask), v0 = L->value ? L->value(L->ctx) : 0;
    uint64_t w0 = L->clock(L->ctx), until, given;
    if (m->take) {
        // a count of work, the hand-over's cost taken from it, but half of it left to the move whatever that cost
        uint64_t w = want * L->unit < 1.8e19 ? (uint64_t)(want * L->unit) : UINT64_MAX;
        if (L->end - w0 < w) w = L->end - w0;
        given = w;
        if (L->carry) { if (m->debt >= w) { m->debt -= w; m->sat_out++; return 0; } w -= m->debt; }
        if (m->offer && m->take(m->ctx)) { m->offer = 0; m->takes++; }
        uint64_t now = L->clock(L->ctx), used = now - w0, left = used < w / 2 ? w - used : w / 2;
        if (L->end - now < left) left = L->end - now;
        until = now + left;
#ifdef LOOP_ONE_ROUNDING
    } else if (1) {   // the test of one conversion for both: a move without a hand-over given a count the same way
        uint64_t w = want * L->unit < 1.8e19 ? (uint64_t)(want * L->unit) : UINT64_MAX;
        given = w;
        if (L->carry) { if (m->debt >= w) { m->debt -= w; m->sat_out++; return 0; } w -= m->debt; }
        until = w > UINT64_MAX - w0 ? UINT64_MAX : w0 + w;
#endif
    } else {
        // the time the cycle allots, as a count
        until = loop_until(L, w0, want);
        given = until - w0;
        if (L->carry && until != UINT64_MAX) {
            if (m->debt >= given) { m->debt -= given; m->sat_out++; return 0; }
            until -= m->debt;
        }
    }
    double gain = m->slice(m->ctx, until);
    uint64_t took = L->clock(L->ctx) - w0;
    m->gain = 0.5 * m->gain + 0.5 * (L->value ? gain / fmax(fabs(v0), 1e-300) : gain) / fmax(loop_now(L) - t1, 1e-3);
    m->used += took; m->slices++;
    if (L->carry) m->debt = m->debt + took > given ? m->debt + took - given : 0;   // the balance over all its turns (an early end is not credited)
    if (gain > 0) {   // the best fell: it is on offer to every other move, and this move's waits start again
        L->falls++; m->dry = 0; m->back = 1;
        for (int i = 0; i < L->n; i++) if (&L->moves[i] != m) L->moves[i].offer = 1;
    } else m->dry++;
    if ((m->stalled && m->stalled(m->ctx)) || (L->patience && m->dry >= L->patience)) {
        m->out = 1; m->out_at = L->falls;
        m->wake = L->clock(L->ctx) + (uint64_t)(m->back * (double)(took ? took : 1));
        if (m->back < 1e6) m->back *= 2;
    }
    return gain;
}

// The shares from the gains: each move's gain over the sum, every one but the last within the floor 1 / 4n and what
// the floors of the others leave, the last with the rest. With more than two moves the clipped shares of the first
// n - 1 can leave the last under its floor; they are then scaled down to leave it exactly the floor.
static void loop_shares(Loop *L) {
    int n = L->n; double eps = L->floor * L->gain0, sum = 0, lo = 1.0 / (4 * n), hi = 1.0 - (n - 1) * lo, head = 0;
    for (int i = 0; i < n; i++) sum += L->moves[i].gain;
    sum += n * eps;
    for (int i = 0; i < n - 1; i++) { L->moves[i].share = fmin(hi, fmax(lo, (L->moves[i].gain + eps) / sum)); head += L->moves[i].share; }
    if (n > 2 && head > 1.0 - lo) { for (int i = 0; i < n - 1; i++) L->moves[i].share *= (1.0 - lo) / head; head = 1.0 - lo; }
    L->moves[n - 1].share = 1.0 - head;
}

// The loop. Returns why it ended (LOOP_*).
static int loop_run(Loop *L) {
    int n = L->n, idle = 0;
    for (;;) {
        uint64_t at_top = L->clock(L->ctx);
        if (L->clock(L->ctx) >= L->end) return LOOP_BUDGET;
        if (L->stop && L->stop(L->ctx)) return LOOP_STOP;
        // the stalled moves that are asked again; the share of the cycle held by the moves that are asked
        int asked = 0, nout = 0; double live = 0, head = 0;
        for (int i = 0; i < n; i++) {
            LoopMove *m = &L->moves[i];
            if (m->out && (L->falls != m->out_at || L->clock(L->ctx) >= m->wake)) { m->out = 0; m->wake = 0; }
            if (m->out) nout++; else live += i < n - 1 ? m->share : 1.0 - head;
            head += m->share;
        }
        head = 0;   // the shares of the moves before this one, as the cycle hands them out: the last has 1 - head
        for (int i = 0; i < n; i++) {
            LoopMove *m = &L->moves[i];
            double share = i < n - 1 ? m->share : 1.0 - head;
            head += m->share;
            if (m->out) {   // stalled: back within the cycle when an earlier move has just lowered the best
                if (L->falls == m->out_at) { m->sat_out++; continue; }
                m->out = 0; m->wake = 0;
            }
            if (m->take && L->clock(L->ctx) >= L->end) continue;   // the budget ended inside this cycle: no hand-over for nothing
            if (L->midstop && asked && L->stop && L->stop(L->ctx)) break;
            double ask = n == 1 ? L->cycle : L->cycle * share;
            if (nout && live > 0) ask /= live;                      // the stalled moves' part of the cycle to the others
            if (m->first > 0 && m->slices == 0) ask = m->first;
            loop_slice(L, m, ask);
            asked++;
        }
        L->cycles++;
        if (!asked) {   // every move is stalled
            if (L->giveup) return LOOP_STALLED;
            LoopMove *w = &L->moves[0];
            for (int i = 1; i < n; i++) if (L->moves[i].wake < w->wake) w = &L->moves[i];
            w->out = 0; w->wake = 0;
            continue;
        }
        if (L->clock(L->ctx) == at_top && ++idle >= 2) return LOOP_STALLED;   // two cycles in a row in which no move counted any work: nothing more can happen
        if (L->clock(L->ctx) != at_top) idle = 0;
        if (n > 1) loop_shares(L);
#ifdef LOOP_TRACE   // a line a cycle on stderr: the count, then each move's smoothed gain, next share and work so far
        fprintf(stderr, "loop cycle %ld at %llu:", L->cycles, (unsigned long long)L->clock(L->ctx));
        for (int i = 0; i < n; i++) fprintf(stderr, " %s gain %.6g share %.4f used %llu%s", L->moves[i].name, L->moves[i].gain, L->moves[i].share, (unsigned long long)L->moves[i].used, L->moves[i].out ? " stalled" : "");
        fprintf(stderr, "\n");
#endif
    }
}

// The same loop for a caller that is not C (pfa/anneal.py through ctypes, its moves Python functions): the table as
// arrays of the three functions, the contexts NULL (a Python function carries its own). least and first may be NULL.
// out, when given, receives per move its work, slices, turns passed over, hand-overs taken, last share and gain
// (6 doubles a move). Returns why the loop ended.
int pfa_loop(uint64_t (*clock)(void *), int (*stop)(void *), double (*value)(void *), double unit, double cycle, double gain0, int carry, int patience,
             uint64_t end, int n, double (**slice)(void *, uint64_t), int (**take)(void *), int (**stalled)(void *), const double *least, const double *first, double *out) {   // midstop on
    LoopMove mv[16]; Loop L;
    if (n < 1 || n > 16) abort();   // the table holds 1 to 16 moves
    memset(mv, 0, sizeof mv);
    for (int i = 0; i < n; i++) { mv[i].name = "move"; mv[i].slice = slice[i]; mv[i].take = take ? take[i] : NULL; mv[i].stalled = stalled ? stalled[i] : NULL; mv[i].least = least ? least[i] : 0; mv[i].first = first ? first[i] : 0; }
    loop_init(&L, clock, stop, NULL, unit, end, mv, n);
    L.value = value; L.cycle = cycle; L.gain0 = gain0; L.carry = carry; L.patience = patience; L.midstop = 1;
    for (int i = 0; i < n; i++) mv[i].gain = gain0;
    int why = loop_run(&L);
    for (int i = 0; out && i < n; i++) {
        double *o = out + 6 * i;
        o[0] = (double)mv[i].used; o[1] = (double)mv[i].slices; o[2] = (double)mv[i].sat_out; o[3] = (double)mv[i].takes; o[4] = mv[i].share; o[5] = mv[i].gain;
    }
    return why;
}
#endif
