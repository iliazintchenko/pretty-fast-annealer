// The loop, once, for every class: moves on one best state under one clock of counted work.
// A class gives the loop its clock (the count of the memory its kernels touch, in one unit for all of them, `unit` of
// them a nominal second) and a table of moves. A move is three functions on the class's own context:
//   slice(until) -> gain   work from the state the move is in until the clock reads `until`, or until its own end;
//                          returns how far the common best fell in the slice, in the class's unit of cost (infinite
//                          for a fall from a best of no cost yet; the loop reads only whether it is above 0). A
//                          move reports, at each slice's end, the best it holds: a state lower than the common
//                          best becomes the common best at that slice's end, not at the end of a longer step of
//                          its own. A gain that shows only when a long step ends looks to the shares like no gain
//                          and to the hand-over like nothing to give, and the loop cannot tell the two apart
//   take() -> taken        the hand-over: bring the move's state to the common best. Returns 0 when the move
//                          declines (it cannot use the best yet, or its own state is better in its own terms), and
//                          the offer then stands (NULL: the move reads the best by itself at no cost worth a rule)
//   stalled()              nonzero when the slice ended because the move brings nothing more from where it stands,
//                          by the kernel's own sign of it (NULL: the kernel has none)
// Everything that is not a class's state or move is here and nowhere else:
//   The clock. Every length, share and rate is read off the count, so a run is a function of the seed and the budget.
//   The cycle. Each cycle every move is asked, in the table's order, for its share of `cycle` nominal seconds. A
//       move's first slice may have a length of its own (`first`: the class knows what a first state costs), given
//       as that many nominal seconds of counted work to the count. A move may be one the class makes at most once
//       (`once`: after its first slice it is never asked again, and its share goes to the others), and a move may
//       be one for the class's first state only (`until_fall`: it is not asked once a slice has lowered the best).
//   The share. A move's gain is the rate at which its slices lower the best: its falls (one for a slice that lowered
//       it, none for one that did not) over the time it held the run (the nominal seconds of the slices the cycle sized
//       for it, a balance paid taken off, or what a slice took when it ran past that), each smoothed by halves, and
//       the one over the other: a ratio of the two sums, so a fall weighs one fall whatever its slice's length (a mean
//       of per-slice rates would make a fall in a short slice count as a high rate, and a move held at a small share
//       has short slices). The time is the time held, not only the time taken: a share is a claim on the cycle, and a
//       slice that ends early does not hand the rest to the others in that cycle (their slices were sized before it
//       ran), so what is rated is the return on the time reserved, and a slice that runs past it held the run longer.
//       A slice that does no work is then a slice without a fall over its whole claim, not a rate over no time. It
//       starts as one fall at the level it joins (the moves of its group's mean gain, else all moves', else one fall a
//       parity time, the cycle over the groups): Laplace's add-one, its credit until its first slice, whenever it starts.
//       The falls are counted, not sized: the size of a fall shrinks by orders of magnitude over a run, so a credit
//       in the cost's unit lets one early fall (a descent from a start any move would make) outweigh every later one
//       for the whole run, and no unit of the cost sets the scale at which moves should be compared. A count has no
//       unit, and needs no start-up gain in the cost's unit. Its start is a count too: a credit that started at none
//       would let one fall take a move from the floor to the whole share, a weight no single observation carries;
//       one prior fall, the least a count can be, gives the first real fall the weight of one more, no more. Its
//       share is its gain over the sum of all the moves', with a floor under every move (1 / 4n: an eighth for two
//       moves, so the other has at most seven eighths); the last move of the table has what the others leave.
//       The shares do not depend on how a class cuts its work into moves. Moves that work one state of the class (one
//       kernel, the steps of one side) name one `group`, and the cycle is shared between the groups first, each group's
//       gain the summed falls over the summed time held of its moves sliced in the cycle just made (the group rated as a
//       move is, however it is cut), then within a group between its moves by their gains (floor 1 / 4k for k moves).
//       The first cycle is equal between the groups, then between a group's moves. In a cycle a group's part goes to its
//       moves that are asked (not stalled, ready, not gone), split between them by their own gains: a move not asked
//       makes no claim, and its gain, which no slice updates, says nothing of the cycle; only a group with none asked
//       leaves its part to the others. A move with no group is a group of its own: then this is the share above.
//   The hand-over. A best is offered to a move at its first slice and whenever the best has fallen by another move's
//       slice since the move last took it or itself lowered it; an offer declined is made again at the move's next
//       slice, until the move takes it or lowers the best itself. A best the move made is never offered back to it: it
//       is behind the move, and taking it would undo the move's own way from it. take() is on
//       the slice's clock, but at most half of the slice: where the hand-over is longer than a short slice, the slice
//       would hold no move at all whenever another move had improved, the move would show no gain and keep the floor
//       for the whole run. A move with a hand-over is given a count of work (the hand-over's cost is taken from it);
//       a move without one is given the time the cycle allots.
//   The opening. A move may name the step it must make before it can go on, one it cannot cut and that a slice too
//       short for it leaves undone (`opening`: its count, read before each of its slices; NULL or 0: none). Such a
//       step is not begun when it cannot end before the slice's `until` (the class's rule), so a move whose step is
//       longer than its share would never make it. The loop adds the step to the slice: the step does not take the
//       move's share, and the move goes on past it in the same slice. The step's count is the class's to know (a
//       restart's start, a pass over the formula) or to bound (a step a slice cut once is named again at twice what it
//       took, so a step of unknown count is made after a few slices, in at most twice its count wasted). The opening
//       is added to the move's share of the cycle; the move's least slice bounds the sum from below, not the share
//       alone, so a step longer than the least is not paid twice. It is the cycle's: a slice the class makes outside
//       the cycle (loop_slice called before loop_run, its length the class's) is as asked, and the cap on the cycle,
//       which does not bound such a slice, is not undone by an opening added to it. Nor is it added to a move's first
//       slice: there the step is the move's first start, and a move that comes first in the cycle would, with it, run
//       ahead of the moves after it by the whole step before any of them has had its slice (the first falls, and the
//       hand-over they make, would be set by the table's order and the step's length); the move makes what its share
//       holds, and its next slice names the rest.
//   The move that cannot be cut. A slice may end late: a move whose step is a whole restart ignores `until`. With
//       `carry` set the loop keeps a balance for each move, what it took beyond what it was given over all its
//       turns: a slice is shortened by the balance, and a move whose balance covers the whole of its next slice sits
//       that turn out. Over the run every move has its share of the work, and the longest uncuttable step sets the
//       real length of a cycle (the rule "the next pull to the move furthest behind its share", in cycles). With
//       carry 0 a late end is forgiven at once (the Max-SAT cycle's way).
//   The stall. A move is stalled when it says so after a slice, or, with `patience` set, when that many of its
//       slices in a row brought nothing. It is then not asked, and its share of the cycle goes to the moves that are,
//       until the best has fallen by another move's slice (the hand-over gives it the new state) or until the work
//       since is `back` times what its last slice took, `back` doubling at every return that brings nothing and
//       going back to one at a gain of its own. When every move is stalled, the one whose wait is shortest is
//       asked again at once (the waits go on doubling, so the loop spends less and less on moves that bring
//       nothing, and never stops before the budget); with `giveup` the loop ends instead (LOOP_STALLED) and what a
//       fresh start is, is the class's. A wait is a count of work: when a move is out at the end of the second
//       cycle in a row in which the moves asked did no work, the clock would never reach its wait, so the moves out
//       are asked again rather than the loop ending (once in an idle stretch). A stalled move whose only partners do
//       no work is then asked again at every idle stretch: there the loop no longer spends less and less on it, since
//       nothing else can use the time.
//   The end. The count reaching `end`, or stop() (the class's target reached, its optimum proven, a wall deadline),
//       both read at the top of a cycle: a cycle that began is finished, every move seeing the end in its own slice,
//       whose `until` is never past `end` (a slice asked for after the end is given none); with `midstop`, stop() is
//       read before every slice, for moves that do not know the class's target. A move that can run only at times
//       says so through `ready`: one not ready is passed over that cycle.
//   The fall log. Off unless a caller opens it (pfa_loop_log): every slice of every loop then writes one line, for
//       readers of a run (which move fell when, what it was given and took, the share it held). The loop's choices
//       never read it.
//   The lanes. A class may open its table again as a lane: fresh copies of its moves (new handles, a generator of
//       their own) in the same table, under the same clock and the same shares (pfa_loop_lanes; off unless the class
//       gives `open`). A lane's credit counts the falls of its own best, not the common best's (a fresh lane climbs
//       from a start every older lane is below, and would show no fall), read through the class's `fell`; the
//       hand-over, the stall and the fall log go on counting the common best's. The newest lane is read at every
//       cycle's top: when it has gone without a fall of its own for as much work as it took to reach its last one (its
//       slices' work W since it opened, at least twice F, W at the end of that fall's slice), the next lane opens, its
//       moves joining at the others' level as any move does. The table's size bounds the lanes. With `cross` 0 a fall
//       is offered to the moves of its own lane only, and new lanes have no hand-over: lanes never pass a best; with
//       `cross` 1 the hand-over is as above, across lanes.
// The defaults of loop_init() are the Max-SAT cycle's (maxsat_loop.c: the flips, the conflict-driven moves and the
// fold): a cycle of 4 nominal seconds, halves for the smoothing, no ledger, no patience.
#ifndef PFA_LOOP_C
#define PFA_LOOP_C
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

enum { LOOP_BUDGET = 1, LOOP_STOP = 2, LOOP_STALLED = 3 };   // why loop_run() returned

typedef struct LoopMove {
    const char *name;
    void *ctx;
    double (*slice)(void *ctx, uint64_t until);
    int (*take)(void *ctx);
    int (*stalled)(void *ctx);
    double least;                 // the shortest slice the move is ever asked for, in nominal seconds (0: none)
    double first;                 // the length of its first slice, in nominal seconds (0: its share of the cycle)
    int once;                     // asked at most once (a step that has nothing to give a second time)
    int until_fall;               // asked only while no slice has lowered the best (a way to a first state)
    int (*ready)(void *ctx);      // NULL: always; else the class's word, read once a cycle, that the move can run now: a
                                  // move not ready is passed over that cycle (its share to the others, its stall's books
                                  // as they are), and when no move can run, the loop ends (LOOP_STALLED)
    uint64_t (*opening)(void *ctx);   // NULL: none; else the count of the step the move must make before it can go on,
                                  // which it cannot cut (the opening, above): added to its slice
    int group;                    // 0: a group of its own; else the moves naming the same group work one state of the
                                  // class (one kernel), and share one part of the cycle (the share, above)
    int lane;                     // the lane it belongs to (0: the class's own table; the lanes, above)
    // the loop's own
    double gain, share;           // the smoothed gain per nominal second; the share of the cycle now
    double fsum, gsum, join;      // the falls and the seconds held, smoothed by halves: gain = fsum / gsum (gsum 0: no slice yet); the prior's rate set at the cycle's top
    uint64_t used, debt;          // the work of its slices in all; what it took beyond what it was given (carry)
    uint64_t cyc;                 // the work of its slices in the cycle under way (and, at its end, in the cycle just made)
    long slices, sat_out, takes;  // slices made, turns passed over, hand-overs taken
    int offer, dry, cs;           // the best is on offer to it; its slices in a row without a gain; its slices in the cycle under way (at its end, the cycle just made)
    int notready;                 // ready() said no at the top of this cycle
    int out; uint64_t out_at, wake; double back;   // stalled: the count of falls of the best then, the count at which it is asked again, the factor of that wait
} LoopMove;

typedef struct Loop {
    uint64_t (*clock)(void *ctx); // the work counted so far, by every kernel of the class and by the class's own passes
    int (*stop)(void *ctx);       // nonzero: the run is over for a reason of the class's (NULL: never)
    void *ctx;
    double unit, cycle;           // counts of work in a nominal second; nominal seconds of a cycle (INFINITY: one slice each, uncut)
    int carry, patience;          // late ends are taken off the next slices; slices in a row without a gain that make a stall (0: the kernel's sign alone)
    int midstop;                  // stop() is read before every slice, not only at the top of a cycle (0: the Max-SAT cycle's way)
    int giveup;                   // every move stalled ends the loop (LOOP_STALLED); 0: the move whose wait is shortest is asked again at once
    uint64_t end;                 // the count the run ends at (UINT64_MAX: none)
    LoopMove *moves; int n;
    uint64_t falls;               // slices in which the best fell
    long paid;                    // turns sat out that paid some of a balance (carry): progress, though the clock does not move
    int cycling;                  // loop_run is under way: a move's opening is added to its slices there, not to a slice the class makes outside the cycle
    int grouped;                  // the class names groups (loop_groups): the cycle's parts are handed out by group
    long log_id, log_cycle;       // the fall log's number for this loop (its order in the process) and the cycle under way (0: before loop_run)
    int (*lane_open)(void *ctx, int lane);   // NULL: no lanes; else the class opens lane `lane` (0: declined, no more lanes)
    int (*lane_fell)(void *ctx, int move);   // the class's word that the move's last slice lowered its lane's own best
    int nb, lanes, cap, cross;    // moves a lane, lanes open, the table's room, the hand-over across lanes (the lanes, above)
    uint64_t lane_w[16], lane_f[16], lane_at[16]; long lane_falls[16];   // per lane: W, F, the clock at its opening, its own falls
} Loop;

// The fall log (above): NULL, off. pfa_loop_log(path) opens `path` for appending (one path per process: several
// processes appending to one file can interleave), pfa_loop_log(NULL) closes it. One line a slice, after the slice's
// books: the loop, the cycle (0: a slice the class made before the cycle), the move's index in the table and its name,
// the clock at the slice's start, the nominal seconds asked, the cycle's nominal seconds, the count given (before a
// balance and the hand-over), the count taken, 1 if the best fell in the slice and 0 if not, how far it fell (the
// class's unit), the move's share as the shares last set it, its credit after the slice, and the process CPU seconds the
// slice took (clock(), read only while the log is open: a move's price is its CPU over its counts taken, read from the log).
static FILE *loop_log; static long loop_log_loops;
void pfa_loop_log(const char *path) {
    if (loop_log) { fclose(loop_log); loop_log = NULL; }
    if (!path) return;
    loop_log = fopen(path, "a");
    if (!loop_log) abort();
    setvbuf(loop_log, NULL, _IOLBF, 0);
    fprintf(loop_log, "# loop cycle move name w0 ask cycle given took fell gain share credit cpu\n");
}

static void loop_init(Loop *L, uint64_t (*clock)(void *), int (*stop)(void *), void *ctx, double unit, uint64_t end, LoopMove *moves, int n) {
    memset(L, 0, sizeof *L);
    L->log_id = ++loop_log_loops;
    L->clock = clock; L->stop = stop; L->ctx = ctx; L->unit = unit; L->end = end; L->moves = moves; L->n = n;
    L->cycle = 4.0;
    for (int i = 0; i < n; i++) {
        LoopMove *m = &moves[i];
        m->gain = m->fsum = m->gsum = m->join = 0; m->share = 1.0 / n; m->used = m->debt = 0; m->slices = m->sat_out = m->takes = 0;
        m->offer = 1; m->dry = 0; m->out = 0; m->out_at = m->wake = 0; m->back = 1;
    }
}

// The count at which a slice of `ask` nominal seconds that starts at the count w1 ends: the first count whose
// nominal time is `ask` past w1's (so "the clock reads less than w1's time + ask" and "the count is under this" are
// one test). UINT64_MAX when ask is infinite.
static uint64_t loop_until(const Loop *L, uint64_t w1, double ask) {
    double until = (double)w1 / L->unit + ask;
    if (!(until * L->unit < 1.8e19)) return UINT64_MAX;
    uint64_t c = (uint64_t)(until * L->unit);
    if (c < w1) c = w1;
    while (c > w1 && (double)(c - 1) / L->unit >= until) c--;
    while ((double)c / L->unit < until) c++;
    return c;
}

// Whether a step that cannot be cut, of `cost` counts, begun when a clock reads `at`, would end past `end` (UINT64_MAX:
// no end): the one test of "not begun past the run's end", for the loop's slices and for the steps inside a class's
// kernels, each in the kernel's own count. A step of no count is past only once the clock is past the end.
static inline int loop_past(uint64_t at, uint64_t end, uint64_t cost) { return end != UINT64_MAX && (at > end || end - at < cost); }

// One slice of move m, asked for `ask` nominal seconds: the hand-over, then the move, then the books (the gain
// smoothed, the work, the balance, the offer to the others, the stall). Returns the gain of the slice. Also the
// class's way to make a slice outside the cycle (a first state that is one move's own).
// A move that is never asked again: made once already, or for a first state when the best has fallen.
static inline int loop_gone(const Loop *L, const LoopMove *m) { return (m->once && m->slices > 0) || (m->until_fall && L->falls > 0); }
static inline int loop_same(const LoopMove *a, const LoopMove *b) { return a == b || (a->group > 0 && a->group == b->group); }
// The level a move joins at (the share, above: the others'); its credit, that level before its first slice, its gain after,
// and a stalled move's no higher than the level it returns to (loop_back makes that its record: it joins as a new move).
static double loop_level(const Loop *L, const LoopMove *m) {
    double sg = 0, sa = 0; int kg = 0, ka = 0, ng = 0;
    for (int i = 0; i < L->n; i++) { const LoopMove *q = &L->moves[i]; int j = 0; while (j < i && !loop_same(&L->moves[j], q)) j++; ng += j == i;
        if (q != m && q->gsum > 0 && !loop_gone(L, q)) { sa += q->gain; ka++; if (loop_same(m, q)) { sg += q->gain; kg++; } } }
    return kg && sg > 0 ? sg / kg : ka && sa > 0 ? sa / ka : ng / L->cycle;
}
static inline double loop_credit(const Loop *L, const LoopMove *m) { return m->gsum <= 0 ? loop_level(L, m) : m->out ? fmin(m->gain, loop_level(L, m)) : m->gain; }
static void loop_back(const Loop *L, LoopMove *m) { double l = loop_credit(L, m); m->out = 0; m->wake = 0; if (m->gsum > 0 && l < m->gain) { m->gain = l; m->fsum = l * m->gsum; } }
static double loop_slice(Loop *L, LoopMove *m, double ask) {
    double want = fmax(m->least, ask + (m->opening && L->cycling && m->slices ? (double)m->opening(m->ctx) / L->unit : 0));   // (the best's cost before the slice is no longer read: a fall is counted, not sized)
    clock_t c0 = loop_log ? clock() : 0;   // the slice's CPU, for the log only
    uint64_t w0 = L->clock(L->ctx), now = w0, until, given, held;   // now: the clock after the hand-over, when there is one; held: the slice's count after a balance (the credit's time)
    if (m->take) {
        // a count of work, the hand-over's cost taken from it, but half of it left to the move whatever that cost
        uint64_t w = want * L->unit < 1.8e19 ? (uint64_t)(want * L->unit) : UINT64_MAX;
        given = w;
        // a balance is paid with the whole turn the cycle offers: near the end of the budget, a turn first cut to what
        // is left would pay a little at a time, for as many empty cycles as the balance is long
        if (L->carry) { if (m->debt >= w) { m->debt -= w; m->sat_out++; L->paid += w > 0; return 0; } w -= m->debt; }   // a turn that pays nothing (a slice of no work) is not progress
        held = w;
        if (L->end - w0 < w) w = L->end - w0;
        if (m->offer && m->take(m->ctx)) { m->offer = 0; m->takes++; }
        now = L->clock(L->ctx);
        uint64_t used = now - w0, left = used < w / 2 ? w - used : w / 2;
        if (now >= L->end) left = 0;   // a hand-over that ended at or past the end leaves the slice no room (L->end - now would wrap)
        else if (L->end - now < left) left = L->end - now;
        until = now + left;
    } else if (m->first > 0 && m->slices == 0) {
        // the first slice: `first` nominal seconds as a count, to the count (the time the cycle allots is read off
        // the clock in nominal seconds, and can end a count past it)
        uint64_t w = want * L->unit < 1.8e19 ? (uint64_t)(want * L->unit) : UINT64_MAX;
        given = w;
        if (L->carry) { if (m->debt >= w) { m->debt -= w; m->sat_out++; L->paid += w > 0; return 0; } w -= m->debt; }
        held = w;
        until = w > UINT64_MAX - w0 ? UINT64_MAX : w0 + w;
    } else {
        // the time the cycle allots, as a count
        until = loop_until(L, w0, want);
        given = until - w0;
        if (L->carry && until != UINT64_MAX) {
            if (m->debt >= given) { m->debt -= given; m->sat_out++; L->paid += given > 0; return 0; }
            until -= m->debt;
        }
        held = until - w0;
    }
    if (until > L->end) until = L->end > now ? L->end : now;   // no slice past the loop's end, nor an until below the clock
    double gain = m->slice(m->ctx, until);
    uint64_t took = L->clock(L->ctx) - w0;
    int own = L->lane_open ? L->lane_fell(L->ctx, (int)(m - L->moves)) : gain > 0;
    if (L->lane_open) { L->lane_w[m->lane] += took; if (own) { L->lane_f[m->lane] = L->lane_w[m->lane]; L->lane_falls[m->lane]++; } }
    {   double g = (double)(took > held ? took : held) / L->unit;   // the time the move held the run: its slice as the cycle sized it (its opening and hand-over included, a balance paid taken off), or what it took when it ran past that
        if (g > 0) {   // a slice of no time (a hand-over's slice whose count rounds to none) is no evidence: nothing is updated
            if (m->gsum == 0) { double j = m->join > 0 ? m->join : loop_level(L, m); m->fsum = 1.0; m->gsum = 1.0 / j; }   // the start: one fall at the level it joins
            m->fsum = 0.5 * m->fsum + 0.5 * (own ? 1.0 : 0.0);   // a fall counted, not sized (its lane's own with lanes)
            m->gsum = 0.5 * m->gsum + 0.5 * g;
            m->gain = m->fsum / m->gsum;
        }
    }
    m->used += took; m->cyc += took; m->cs++; m->slices++;
    if (loop_log)
        fprintf(loop_log, "%ld %ld %d %s %llu %.17g %.17g %llu %llu %d %.17g %.17g %.17g %.6f\n", L->log_id, L->log_cycle, (int)(m - L->moves), m->name ? m->name : "-",
                (unsigned long long)w0, ask, L->cycle, (unsigned long long)given, (unsigned long long)took, gain > 0, gain, m->share, m->gain,
                (double)(clock() - c0) / CLOCKS_PER_SEC);
    if (L->carry) m->debt = m->debt + took > given ? m->debt + took - given : 0;   // the balance over all its turns (an early end is not credited)
    if (gain > 0) {   // the best fell: it is this move's, so no offer stands for it, it is on offer to every other move, and this move's waits start again
        L->falls++; m->dry = 0; m->back = 1; m->offer = 0;
        for (int i = 0; i < L->n; i++) if (&L->moves[i] != m && (L->cross || L->moves[i].lane == m->lane)) L->moves[i].offer = 1;
    } else m->dry++;
    if ((m->stalled && m->stalled(m->ctx)) || (L->patience && m->dry >= L->patience)) {
        m->out = 1; m->out_at = L->falls;
        m->wake = L->clock(L->ctx) + (uint64_t)(m->back * (double)(took ? took : 1));
        if (m->back < 1e6) m->back *= 2;
    }
    return gain;
}

// The shares from the gains: each move's gain over the sum (equal while all are zero; nothing under them), every one but
// the last within the floor 1 / 4n and what the others' floors leave, the last with the rest. With more than two moves the
// clipped shares of the first n - 1 can leave the last under its floor; they are then scaled down to leave it the floor.
// The shares of n parts from their gains g, into s (the rule above for one level).
static void loop_split(int n, const double *g, double *s) {
    double sum = 0, lo = 1.0 / (4 * n), hi = 1.0 - (n - 1) * lo, head = 0;
    for (int i = 0; i < n; i++) sum += g[i];
    for (int i = 0; i < n - 1; i++) { s[i] = sum > 0 ? fmin(hi, fmax(lo, g[i] / sum)) : 1.0 / n; head += s[i]; }
    if (n > 2 && head > 1.0 - lo) { for (int i = 0; i < n - 1; i++) s[i] *= (1.0 - lo) / head; head = 1.0 - lo; }
    s[n - 1] = 1.0 - head;
}
// The shares from the gains, by groups (the share, above): between the groups, then within each.
static void loop_shares(Loop *L) {
    int n = L->n, ng = 0, lead[n], of[n]; double gg[n], sg[n];
    for (int i = 0; i < n; i++) {   // the groups in the table's order, each led by its first move
        int j = 0; while (j < ng && !loop_same(&L->moves[lead[j]], &L->moves[i])) j++;
        if (j == ng) lead[ng++] = i;
        of[i] = j;
    }
    for (int j = 0; j < ng; j++) {   // a group's gain: its moves sliced last cycle, summed falls over summed time; else the mean
        double fs = 0, gs = 0, plain = 0, pl = 0; int k = 0, kl = 0;
        for (int i = 0; i < n; i++) if (of[i] == j) {
            LoopMove *m = &L->moves[i];
            if (m->cs) { fs += m->fsum; gs += m->gsum; }
            plain += loop_credit(L, m); k++;
            if (!loop_gone(L, m)) { pl += loop_credit(L, m); kl++; }
        }
        gg[j] = k == 1 ? plain : gs > 0 ? fs / gs : kl > 0 ? pl / kl : plain / k;   // one move: its gain as it is
    }
    loop_split(ng, gg, sg);
    for (int j = 0; j < ng; j++) {
        int k = 0, idx[n]; double g[n], s[n];
        for (int i = 0; i < n; i++) if (of[i] == j) { idx[k] = i; g[k] = loop_credit(L, &L->moves[i]); k++; }
        if (k == 1) { L->moves[idx[0]].share = sg[j]; continue; }
        loop_split(k, g, s);
        for (int t = 0; t < k; t++) L->moves[idx[t]].share = sg[j] * s[t];
    }
}

// The first cycle's shares when the class names groups (after loop_init, the table's groups set): equal between the
// groups, then within each. Without groups loop_init's 1 / n stands.
static void loop_groups(Loop *L) {
    int any = 0; for (int i = 0; i < L->n; i++) any |= L->moves[i].group > 0;
    L->grouped = any;
    if (any) loop_shares(L);
}


// The next lane: the class opens it (its moves' slots in the table are filled), and its moves join as any move does.
static void loop_lane(Loop *L) {
    int l = L->lanes;
    if (!L->lane_open(L->ctx, l)) { L->cap = L->n; return; }   // declined: no lane opens again
    for (int i = L->n; i < L->n + L->nb; i++) { LoopMove *m = &L->moves[i]; m->lane = l; m->offer = 1; m->back = 1; if (!L->cross) m->take = NULL; }
    L->lane_at[l] = L->clock(L->ctx); L->n += L->nb; L->lanes++;
    loop_shares(L);
}

// The fewest cycles a run of two moves or more is cut into. The first cycle runs at equal shares in the table's order
// (no move has a credit yet), and from the second the counted falls set the shares. With 8 cycles the first is an
// eighth of the run; with 4 it would be a quarter, and the table's order this cap removes would weigh again. With 16 a
// cycle a sixteenth of a short run gives each move a slice of 1/(16 n) of it, too short to show a fall on a formula
// whose single step is a sizeable part of the run. (Set when the start-up gain still carried weight for three cycles;
// kept, as its other reason stands.)
#define LOOP_CYCLES 8
// The loop. Returns why it ended (LOOP_*).
static int loop_run(Loop *L) {
    L->cycling = 1;
    loop_groups(L);
    int n = L->n, idle = 0, woken = 0; long paid0;   // n: the moves now (lanes open add to it)
    // With two moves or more, a cycle is at most an eighth of what is left of the budget when the loop starts: the
    // first cycle, at equal shares in the table's order, is then an eighth of the run, and the measured gains set the
    // rest, however short the budget (with a cycle longer than the run, the table's order was the schedule). A cycle of
    // INFINITY (one uncut slice each) and a loop with no end are as they are.
    if (n > 1 && isfinite(L->cycle) && L->end != UINT64_MAX) {
        uint64_t now = L->clock(L->ctx);
        double span = now < L->end ? (double)(L->end - now) / L->unit : 0;
        if (L->cycle > span / LOOP_CYCLES) L->cycle = span / LOOP_CYCLES;
    }
    for (;;) {
        uint64_t at_top = L->clock(L->ctx); paid0 = L->paid;
        L->log_cycle++;
        if (L->clock(L->ctx) >= L->end) return LOOP_BUDGET;
        if (L->stop && L->stop(L->ctx)) return LOOP_STOP;
        if (L->lane_open && L->n + L->nb <= L->cap) { int l = L->lanes - 1; if (L->lane_f[l] > 0 && L->lane_w[l] >= 2 * L->lane_f[l]) loop_lane(L); }
        n = L->n;
        // the stalled moves that are asked again; the share of the cycle held by the moves that are asked
        int asked = 0, nout = 0; double live = 0, head = 0, eff[n];
        for (int i = 0; i < n; i++) {
            LoopMove *m = &L->moves[i];
            int gone = loop_gone(L, m);
            m->notready = !gone && m->ready && !m->ready(m->ctx);
            if (!gone && !m->notready && m->out && (L->falls != m->out_at || L->clock(L->ctx) >= m->wake)) loop_back(L, m);
            if (gone || m->notready || m->out) nout++; else live += i < n - 1 ? m->share : 1.0 - head;
            head += m->share;
            m->cyc = 0; m->cs = 0; if (m->gsum == 0) m->join = loop_level(L, m);
        }
        if (L->grouped && nout) {   // a group's part to its moves asked, by their gains; none asked: to all (the share, above)
            live = 0;
            for (int i = 0; i < n; i++) {
                LoopMove *m = &L->moves[i]; eff[i] = 0;
                if (loop_gone(L, m) || m->notready || m->out) continue;
                double in = 0, all = 0, g[n], s[n]; int k = 0, at = 0;
                for (int j = 0; j < n; j++) if (loop_same(m, &L->moves[j])) {
                    LoopMove *q = &L->moves[j]; all += q->share;
                    if (!loop_gone(L, q) && !q->notready && !q->out) { in += q->share; if (q == m) at = k; g[k++] = loop_credit(L, q); }
                }
                if (in == all || k == 1) eff[i] = in == all ? m->share : all;   // none of its group absent: its share as set
                else { loop_split(k, g, s); eff[i] = all * s[at]; } live += eff[i];
            }
        }
        head = 0;   // the shares of the moves before this one, as the cycle hands them out: the last has 1 - head
        for (int i = 0; i < n; i++) {
            LoopMove *m = &L->moves[i];
            double share = i < n - 1 ? m->share : 1.0 - head;
            head += m->share;
            if (loop_gone(L, m)) { m->sat_out++; continue; }   // made once already, or for a first state that is there
            if (m->notready) { m->sat_out++; continue; }        // the class says it cannot run now
            if (m->out) {   // stalled: back within the cycle when an earlier move has just lowered the best
                if (L->falls == m->out_at) { m->sat_out++; continue; }
                loop_back(L, m);
            }
            if (m->take && L->clock(L->ctx) >= L->end) continue;   // the budget ended inside this cycle: no hand-over for nothing
            if (L->midstop && asked && L->stop && L->stop(L->ctx)) break;
            if (L->grouped && nout) share = eff[i] > 0 ? eff[i] : share;   // by group (above); a move back from a stall mid-cycle keeps its own
            double ask = n == 1 ? L->cycle : L->cycle * share;
            if (nout && live > 0) ask /= live;                      // the stalled moves' part of the cycle to the others
            if (m->first > 0 && m->slices == 0) ask = m->first;
            loop_slice(L, m, ask);
            asked++;
        }
        if (!asked) {   // every move is stalled
            if (L->giveup) return LOOP_STALLED;
            LoopMove *w = NULL;
            for (int i = 0; i < n; i++) if (!loop_gone(L, &L->moves[i]) && !L->moves[i].notready && (!w || L->moves[i].wake < w->wake)) w = &L->moves[i];
            if (!w) return LOOP_STALLED;   // no move is left to ask, or none can run
            loop_back(L, w);
            continue;
        }
        // two cycles in a row in which no move counted any work and no balance was paid: nothing more can happen (a
        // cycle in which every move sits out its balance is not idle: the balances fall, and a move works again).
        // Unless a move is out: its wait is a count of work, which an idle clock never reaches, so the moves out are
        // asked again, once in an idle stretch (until the clock moves); idle again after that, the loop ends.
        if (L->clock(L->ctx) == at_top && L->paid == paid0 && ++idle >= 2) {
            int woke = 0;
            if (!woken) for (int i = 0; i < n; i++) { LoopMove *m = &L->moves[i]; if (m->out && !loop_gone(L, m)) { loop_back(L, m); woke = 1; } }
            if (!woke) return LOOP_STALLED;
            woken = 1; idle = 0;
            continue;
        }
        if (L->clock(L->ctx) != at_top || L->paid != paid0) idle = woken = 0;
        if (n > 1) loop_shares(L);
    }
}

// The same loop for a caller that is not C (pfa/anneal.py through ctypes, its moves Python functions): the table as
// arrays of the three functions, the contexts NULL (a Python function carries its own). least and first may be NULL;
// giveup: every move stalled ends the loop (LOOP_STALLED), its fresh start the caller's (0: the shortest wait is asked).
// out, when given, receives per move its work, slices, turns passed over, hand-overs taken, last share and gain
// (6 doubles a move). Returns why the loop ended.
// pfa_loop_lanes: the same with lanes (above). The table has room for `cap` moves, the first n the class's own (lane
// 0); the slots of lane k, [k n, (k + 1) n), are filled by open(NULL, k) before the loop asks them. fell(NULL, i): move
// i's last slice lowered its lane's own best. lanes_out, when given, receives the lanes opened, then per lane its
// clock at opening, W, F and its own falls (1 + 4 x 16 doubles); out has room for cap moves. open NULL: no lanes.
int pfa_loop_lanes(uint64_t (*clock)(void *), int (*stop)(void *), double unit, double cycle, int carry, int patience, int giveup,
                   uint64_t end, int n, int cap, double (**slice)(void *, uint64_t), int (**take)(void *), int (**stalled)(void *),
                   const double *least, const double *first, int (*open)(void *, int), int (*fell)(void *, int), int cross,
                   double *out, double *lanes_out) {   // midstop on
    LoopMove mv[16]; Loop L;
    if (n < 1 || cap < n || cap > 16) abort();   // the table holds 1 to 16 moves
    memset(mv, 0, sizeof mv);
    for (int i = 0; i < cap; i++) { mv[i].name = "move"; mv[i].slice = slice[i]; mv[i].take = take ? take[i] : NULL; mv[i].stalled = stalled ? stalled[i] : NULL; mv[i].least = least ? least[i] : 0; mv[i].first = first ? first[i] : 0; }
    loop_init(&L, clock, stop, NULL, unit, end, mv, n);
    L.cycle = cycle; L.carry = carry; L.patience = patience; L.giveup = giveup; L.midstop = 1;
    if (open) { L.lane_open = open; L.lane_fell = fell; L.nb = n; L.lanes = 1; L.cap = cap; L.cross = cross; }
    for (int i = 0; i < n; i++) mv[i].gain = 0;   // a count needs no start-up gain (the share, above)
    int why = loop_run(&L);
    for (int i = 0; out && i < L.n; i++) {
        double *o = out + 6 * i;
        o[0] = (double)mv[i].used; o[1] = (double)mv[i].slices; o[2] = (double)mv[i].sat_out; o[3] = (double)mv[i].takes; o[4] = mv[i].share; o[5] = mv[i].gain;
    }
    if (lanes_out) { lanes_out[0] = L.lanes; for (int l = 0; l < L.lanes; l++) { double *o = lanes_out + 1 + 4 * l; o[0] = (double)L.lane_at[l]; o[1] = (double)L.lane_w[l]; o[2] = (double)L.lane_f[l]; o[3] = (double)L.lane_falls[l]; } }
    return why;
}
int pfa_loop(uint64_t (*clock)(void *), int (*stop)(void *), double unit, double cycle, int carry, int patience,
             int giveup, uint64_t end, int n, double (**slice)(void *, uint64_t), int (**take)(void *), int (**stalled)(void *), const double *least, const double *first, double *out) {
    return pfa_loop_lanes(clock, stop, unit, cycle, carry, patience, giveup, end, n, n, slice, take, stalled, least, first, NULL, NULL, 0, out, NULL);
}
#endif
