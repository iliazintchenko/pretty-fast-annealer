// The loop, for every class: moves on one common best state under one clock of counted work.
// A class gives the loop its clock (the work its kernels count, in one unit; `unit` of them make a nominal second) and a
// table of moves. A move is three functions on the class's context:
//   slice(until) -> gain   work until the clock reads `until` or the move's own end; returns how far the common best fell
//                          in the slice, in the class's cost unit (infinite for a first best; the loop reads only gain > 0).
//                          A move reports its best at each slice's end: a fall seen only when a longer step of its own
//                          ends is invisible to the shares and the hand-over.
//   take() -> taken        the hand-over: bring the move's state to the common best; 0 when the move declines, and the
//                          offer then stands (NULL: the move reads the best by itself)
//   stalled()              nonzero when the move has nothing more to bring from where it stands (NULL: never); 2
//                          when it has nothing more to bring at all (its search is complete): it is done, never
//                          asked again, and the loop ends once no move is left
// The loop owns:
//   The clock. Every length, share and rate is read off the count, so a run is a function of the seed and the budget.
//   The cycle. Each cycle every move is asked, in table order, for its share of `cycle` nominal seconds. `first`: the
//       length of a move's first slice; `once`: asked at most once; `until_fall`: asked only until the best first falls.
//   The share. A move's gain is its falls (1 per slice that lowered the best, not sized) over the nominal seconds it held
//       the run (its slice as the cycle sized it, less a balance paid, or what it took when more), both sums smoothed by
//       halves. A move starts with one fall at the level it joins: the mean gain of its group, else of all moves, else the
//       number of groups over the cycle. Shares are proportional to gains with a floor of 1 / 4n; the last move takes what
//       the others leave. Moves naming the same `group` work one state: the cycle is split between groups first (a group's
//       gain its summed falls over its summed time), then within a group (floor 1 / 4k). A group's part goes to its moves
//       that are asked; only a group with none asked leaves its part to the others. The first cycle is equal.
//   The hand-over. A best is offered to a move at its first slice and whenever another move's slice has lowered it since
//       the move last took it or lowered it itself; a declined offer is made again at the next slice. take() runs on the
//       slice's clock, but leaves at least half of the slice to the move.
//   The opening. `opening` (NULL or 0: none) gives the count of a step the move cannot cut and must make before it can go
//       on. Inside loop_run it is added to every slice but the first, on top of the share; `least` bounds the sum below.
//   The carry. With `carry` set, work a slice takes past what it was given is a balance taken off the move's next slices;
//       a move whose balance covers a whole slice sits that turn out (a slice is then at least one count, so every
//       balance is paid). With carry 0 a late end is forgiven.
//   The stall. A move is stalled when stalled() says so or, with `patience`, after that many slices in a row without a
//       fall. It is not asked until another move lowers the best or the work since reaches `back` times its last slice's
//       (`back` doubles at each return that brings nothing, and resets at a fall of its own). When every move is stalled,
//       the one with the shortest wait is asked again, or with `giveup` the loop ends (LOOP_STALLED). After two cycles in
//       a row with no work done the stalled moves are asked again, once; idle again, the loop ends.
//   The yield. With `yield` (loop_yield, pfa_loop_yield), a move that has made that many slices without a fall of its
//       own (a first best from none not counted; with lanes, its lane's own), while another move has made `evidence`
//       (a move's own; one when 0 or 1), is stalled as above: with few falls in a run every move keeps its turn. A move
//       made once or only for a first state never yields.
//   The lead. On a cost whose higher level comes first (routes, then length), a move flagged `lead` (route elimination,
//       the move aimed at that level) holds the run while what it does pays: once every move has made its first slice,
//       the others yield after each slice of theirs (stalled as above, their waits doubling whatever they bring: their
//       falls, of either level, never take the lead). top(move) says whether the move's last fall lowered the higher level. The lead ends once the lead move's
//       work since its last such fall reaches the larger of its work up to that fall and the other moves' work so far
//       (its own share); a later fall of that level by it holds the run again. Without a lead move, none of this.
//   The end. The count reaching `end`, or stop(), read at the top of each cycle (with `midstop`, before every slice); no
//       slice runs past `end`. A move whose `ready` says no is passed over that cycle.
//   The lanes. A class may open fresh copies of its moves as a lane (pfa_loop_lanes; `open`), under the same clock and
//       shares. A lane's credit counts the falls of its own best (the class's `fell`). The newest lane is read at each
//       cycle's top: once its work W since opening is at least twice F (W at its last own fall), the next lane opens. A fall
//       is offered only to its own lane, and new lanes have no hand-over.
// loop_init()'s defaults are the Max-SAT cycle's (maxsat_loop.c): a cycle of 4 nominal seconds, no carry, no patience.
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
    int once;                     // asked at most once
    int until_fall;               // asked only while no slice has lowered the best (a way to a first state)
    int (*ready)(void *ctx);      // NULL: always; else read once a cycle: 0 passes the move over that cycle; when no
                                  // move can run, the loop ends (LOOP_STALLED)
    uint64_t (*opening)(void *ctx);   // NULL: none; else the count of the uncuttable step the move must make before it
                                  // can go on (the opening, above)
    int group;                    // 0: a group of its own; else the moves naming the same group work one state and
                                  // share one part of the cycle
    int evidence;                 // the falls of its own another move must have made before this one yields (0: one)
    int lead;                     // nonzero: the move aimed at the higher level of the cost (the lead, above)
    int lane;                     // the lane it belongs to (0: the class's own table)
    // the loop's own
    double gain, share;           // the smoothed gain per nominal second; the share of the cycle now
    double fsum, gsum, join;      // falls and seconds held, smoothed by halves: gain = fsum / gsum (gsum 0: no slice yet); the join level set at the cycle's top
    uint64_t used, debt;          // the work of its slices in all; what it took beyond what it was given (carry)
    long slices, sat_out, takes;  // slices made, turns passed over, hand-overs taken
    int offer, dry, cs;           // the best is on offer to it; its slices in a row without a gain; its slices in the cycle under way (at its end, the cycle just made)
    int notready;                 // ready() said no at the top of this cycle
    int out; uint64_t out_at, wake; double back;   // stalled: the count of falls then, the count at which it is asked again, the wait's factor
    long owned;                   // its own falls, as the yield counts them
    int done;                     // stalled() returned 2: never asked again
} LoopMove;

enum { LOOP_SLOTS = 16 };
int pfa_loop_slots(void) { return LOOP_SLOTS; }

typedef struct Loop {
    uint64_t (*clock)(void *ctx); // the work counted so far, by every kernel of the class and by its own passes
    int (*stop)(void *ctx);       // nonzero: the run is over for a reason of the class's (NULL: never)
    void *ctx;
    double unit, cycle;           // counts of work in a nominal second; nominal seconds of a cycle (INFINITY: one slice each, uncut)
    int carry, patience;          // late ends are taken off the next slices; slices in a row without a gain that make a stall (0: stalled() alone)
    int midstop;                  // stop() is read before every slice, not only at the top of a cycle
    int giveup;                   // every move stalled ends the loop (LOOP_STALLED); 0: the move whose wait is shortest is asked again at once
    int yield; long most;         // slices without a fall of its own before a move yields (0: never); the most falls of its own a move has made
    uint64_t end;                 // the count the run ends at (UINT64_MAX: none)
    LoopMove *moves; int n;
    uint64_t falls;               // slices in which the best fell
    long paid;                    // turns sat out that paid some of a balance (carry): progress, though the clock does not move
    int cycling;                  // loop_run is under way: openings are added to slices only then
    int grouped;                  // the class names groups (loop_groups): the cycle's parts are handed out by group
    int (*lane_open)(void *ctx, int lane);   // NULL: no lanes; else the class opens lane `lane` (0: declined, no more lanes)
    int (*lane_fell)(void *ctx, int move);   // nonzero: the move's last slice lowered its lane's own best
    int (*top)(void *ctx, int move);   // nonzero: the move's last fall lowered the cost's higher level (the lead; NULL: none)
    int lead_on;                  // the lead holds the run
    uint64_t lead_w, lead_f, lead_since, others_w;   // the lead move's work, its work at its last higher-level fall, its work since, the others'
    int nb, lanes, cap;           // moves a lane, lanes open, the table's room
    uint64_t lane_w[LOOP_SLOTS], lane_f[LOOP_SLOTS], lane_at[LOOP_SLOTS];
    long lane_falls[LOOP_SLOTS];
} Loop;

// The yield every loop starts with (pfa_loop_yield sets it).
static _Thread_local int loop_yield = 2;
void pfa_loop_yield(int y) { loop_yield = y; }

static void loop_init(Loop *L, uint64_t (*clock)(void *), int (*stop)(void *), void *ctx, double unit, uint64_t end, LoopMove *moves, int n) {
    memset(L, 0, sizeof *L);
    L->clock = clock; L->stop = stop; L->ctx = ctx; L->unit = unit; L->end = end; L->moves = moves; L->n = n;
    L->cycle = 4.0; L->yield = loop_yield;
    for (int i = 0; i < n; i++) {
        LoopMove *m = &moves[i];
        m->gain = m->fsum = m->gsum = m->join = 0; m->share = 1.0 / n; m->used = m->debt = 0; m->slices = m->sat_out = m->takes = 0;
        m->offer = 1; m->dry = 0; m->out = 0; m->out_at = m->wake = 0; m->back = 1; m->owned = 0; m->done = 0;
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

// Whether an uncuttable step of `cost` counts, begun when a clock reads `at`, would end past `end` (UINT64_MAX: no
// end); for the loop's slices and for the steps inside a class's kernels. A step of no count is past only once the
// clock is past the end.
static inline int loop_past(uint64_t at, uint64_t end, uint64_t cost) { return end != UINT64_MAX && (at > end || end - at < cost); }

// A move that is never asked again: done, made once already, or for a first state when the best has fallen.
static inline int loop_gone(const Loop *L, const LoopMove *m) { return m->done || (m->once && m->slices > 0) || (m->until_fall && L->falls > 0); }
static inline int loop_same(const LoopMove *a, const LoopMove *b) { return a == b || (a->group > 0 && a->group == b->group); }
// The level a move joins at (the share, above). A move's credit: that level before its first slice, its gain after, and
// for a stalled move no higher than the level (loop_back makes that its gain on return).
static double loop_level(const Loop *L, const LoopMove *m) {
    double sg = 0, sa = 0; int kg = 0, ka = 0, ng = 0;
    for (int i = 0; i < L->n; i++) { const LoopMove *q = &L->moves[i]; int j = 0; while (j < i && !loop_same(&L->moves[j], q)) j++; ng += j == i;
        if (q != m && q->gsum > 0 && !loop_gone(L, q)) { sa += q->gain; ka++; if (loop_same(m, q)) { sg += q->gain; kg++; } } }
    return kg && sg > 0 ? sg / kg : ka && sa > 0 ? sa / ka : ng / L->cycle;
}
static inline double loop_credit(const Loop *L, const LoopMove *m) { return m->gsum <= 0 ? loop_level(L, m) : m->out ? fmin(m->gain, loop_level(L, m)) : m->gain; }
static void loop_back(const Loop *L, LoopMove *m) { double l = loop_credit(L, m); m->out = 0; m->wake = 0; if (m->gsum > 0 && l < m->gain) { m->gain = l; m->fsum = l * m->gsum; } }
// One slice of move m, asked for `ask` nominal seconds: the hand-over, then the move, then the books (the gain
// smoothed, the work, the balance, the offer to the others, the stall). Returns the gain of the slice. Also the
// class's way to make a slice outside the cycle.
static double loop_slice(Loop *L, LoopMove *m, double ask) {
    double want = fmax(m->least, ask + (m->opening && L->cycling && m->slices ? (double)m->opening(m->ctx) / L->unit : 0));
    uint64_t w0 = L->clock(L->ctx), now = w0, until, given, held;   // now: the clock after the hand-over, when there is one; held: the slice's count after a balance (the credit's time)
    if (m->take) {
        // a count of work, the hand-over's cost taken from it, but half of it left to the move whatever that cost
        uint64_t w = want * L->unit < 1.8e19 ? (uint64_t)(want * L->unit) : UINT64_MAX;
        if (L->carry && w == 0) w = 1;   // with a balance, a turn of at least one count, so the balance is paid
        given = w;
        // a balance is paid with the whole turn, before it is cut to what is left of the budget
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
        // the first slice: `first` nominal seconds as an exact count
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
    {   double g = (double)(took > held ? took : held) / L->unit;   // the time the move held the run: its slice as sized (a balance paid taken off), or what it took when more
        if (g > 0) {   // a slice of no time (a hand-over's slice whose count rounds to none) is no evidence: nothing is updated
            if (m->gsum == 0) { double j = m->join > 0 ? m->join : loop_level(L, m); m->fsum = 1.0; m->gsum = 1.0 / j; }   // the start: one fall at the level it joins
            m->fsum = 0.5 * m->fsum + 0.5 * (own ? 1.0 : 0.0);   // a fall counted, not sized (its lane's own with lanes)
            m->gsum = 0.5 * m->gsum + 0.5 * g;
            m->gain = m->fsum / m->gsum;
        }
    }
    m->used += took; m->cs++; m->slices++;
    if (L->carry) m->debt = m->debt + took > given ? m->debt + took - given : 0;   // the balance over all its turns (an early end is not credited)
    if (gain > 0) {   // the best fell: it is this move's, so no offer stands for it, it is on offer to every other move, and this move's waits start again
        L->falls++; m->dry = 0; m->offer = 0; if (!L->lead_on || m->lead) m->back = 1;   // under the lead the others' waits keep doubling
        for (int i = 0; i < L->n; i++) if (&L->moves[i] != m && L->moves[i].lane == m->lane) L->moves[i].offer = 1;
    } else m->dry++;
    if (L->lane_open ? own : gain > 0 && isfinite(gain)) { if (++m->owned > L->most) L->most = m->owned; }
    int yields = L->yield && !m->owned && m->slices >= L->yield && L->most >= (m->evidence > 1 ? m->evidence : 1) && !m->once && !m->until_fall;
    if (L->lead_on || m->lead) {   // the lead (above)
        if (m->lead) {
            L->lead_w += took;
            if (gain > 0 && isfinite(gain) && L->top && L->top(L->ctx, (int)(m - L->moves))) { L->lead_f = L->lead_w; L->lead_since = 0; L->lead_on = 1; }
            else { L->lead_since += took; if (L->lead_on && L->lead_since >= (L->lead_f > L->others_w ? L->lead_f : L->others_w)) L->lead_on = 0; }
        } else L->others_w += took;
        int seeded = 1;
        for (int j = 0; j < L->n; j++) seeded &= L->moves[j].slices > 0;
        if (L->lead_on) yields = !m->lead && seeded && !m->once && !m->until_fall;
    }
    const int stalled = m->stalled ? m->stalled(m->ctx) : 0;
    if (stalled == 2) m->done = 1;
    if (stalled || (L->patience && m->dry >= L->patience) || yields) {
        m->out = 1; m->out_at = L->falls;
        m->wake = L->clock(L->ctx) + (uint64_t)(m->back * (double)(took ? took : 1));
        if (m->back < 1e6) m->back *= 2;
    }
    return gain;
}

// The shares of n parts from their gains g, into s: each gain over the sum (equal while all are zero), every part but the
// last clipped to [1 / 4n, what the others' floors leave], the last the rest; when the first n - 1 leave the last under
// its floor, they are scaled down to leave it the floor.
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
    for (int i = L->n; i < L->n + L->nb; i++) { LoopMove *m = &L->moves[i]; m->lane = l; m->offer = 1; m->back = 1; m->take = NULL; }
    L->lane_at[l] = L->clock(L->ctx); L->n += L->nb; L->lanes++;
    loop_shares(L);
}

// The fewest cycles a run of two moves or more is cut into, so the first cycle (equal shares, in table order) is at
// most that fraction of the run.
#define LOOP_CYCLES 8
// The loop. Returns why it ended (LOOP_*).
static int loop_run(Loop *L) {
    L->cycling = 1;
    loop_groups(L);
    int n = L->n, idle = 0, woken = 0; long paid0;   // n: the moves now (lanes open add to it)
    // with two moves or more, a cycle is at most 1 / LOOP_CYCLES of the budget left (an INFINITY cycle or no end: as is)
    if (n > 1 && isfinite(L->cycle) && L->end != UINT64_MAX) {
        uint64_t now = L->clock(L->ctx);
        double span = now < L->end ? (double)(L->end - now) / L->unit : 0;
        if (L->cycle > span / LOOP_CYCLES) L->cycle = span / LOOP_CYCLES;
    }
    for (;;) {
        uint64_t at_top = L->clock(L->ctx); paid0 = L->paid;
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
            m->cs = 0; if (m->gsum == 0) m->join = loop_level(L, m);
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
            if (loop_gone(L, m)) { m->sat_out++; continue; }   // done, made once already, or for a first state that is there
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
        // two cycles in a row with no work counted and no balance paid: the stalled moves (whose waits an idle clock
        // never reaches) are asked again, once per idle stretch; idle again after that, the loop ends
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

// The same loop for a caller through ctypes (pfa/anneal.py, its moves Python functions): the table as arrays of the
// three functions, the contexts NULL. least, first, evidence, lead and top may be NULL. out, when given, receives per move its work, slices, turns passed over, hand-overs taken, last share and gain
// (6 doubles a move). Returns why the loop ended.
// pfa_loop_lanes: the same with lanes (above). The table has room for `cap` moves, the first n the class's own (lane
// 0); the slots of lane k, [k n, (k + 1) n), are filled by open(NULL, k) before the loop asks them. fell(NULL, i): move
// i's last slice lowered its lane's own best. lanes_out, when given, receives the lanes opened, then per lane its
// clock at opening, W, F and its own falls (1 + 4 per lane). out has room for cap moves. open NULL: no lanes.
int pfa_loop_lanes(uint64_t (*clock)(void *), int (*stop)(void *), double unit, double cycle, int carry, int patience, int giveup,
                   uint64_t end, int n, int cap, double (**slice)(void *, uint64_t), int (**take)(void *), int (**stalled)(void *),
                   const double *least, const double *first, const int *evidence, const int *lead, int (*top)(void *, int),
                   int (*open)(void *, int), int (*fell)(void *, int), double *out, double *lanes_out) {   // midstop on
    LoopMove mv[LOOP_SLOTS]; Loop L;
    if (n < 1 || cap < n || cap > LOOP_SLOTS) abort();
    memset(mv, 0, sizeof mv);
    for (int i = 0; i < cap; i++) { mv[i].name = "move"; mv[i].slice = slice[i]; mv[i].take = take ? take[i] : NULL; mv[i].stalled = stalled ? stalled[i] : NULL; mv[i].least = least ? least[i] : 0; mv[i].first = first ? first[i] : 0; mv[i].evidence = evidence ? evidence[i] : 0; mv[i].lead = lead ? lead[i] : 0; }
    loop_init(&L, clock, stop, NULL, unit, end, mv, n);
    L.cycle = cycle; L.carry = carry; L.patience = patience; L.giveup = giveup; L.midstop = 1; L.top = top;
    for (int i = 0; i < n; i++) L.lead_on |= mv[i].lead != 0;
    if (open) { L.lane_open = open; L.lane_fell = fell; L.nb = n; L.lanes = 1; L.cap = cap; }
    for (int i = 0; i < n; i++) mv[i].gain = 0;
    int why = loop_run(&L);
    for (int i = 0; out && i < L.n; i++) {
        double *o = out + 6 * i;
        o[0] = (double)mv[i].used; o[1] = (double)mv[i].slices; o[2] = (double)mv[i].sat_out; o[3] = (double)mv[i].takes; o[4] = mv[i].share; o[5] = mv[i].gain;
    }
    if (lanes_out) { lanes_out[0] = L.lanes; for (int l = 0; l < L.lanes; l++) { double *o = lanes_out + 1 + 4 * l; o[0] = (double)L.lane_at[l]; o[1] = (double)L.lane_w[l]; o[2] = (double)L.lane_f[l]; o[3] = (double)L.lane_falls[l]; } }
    return why;
}
int pfa_loop(uint64_t (*clock)(void *), int (*stop)(void *), double unit, double cycle, int carry, int patience,
             int giveup, uint64_t end, int n, double (**slice)(void *, uint64_t), int (**take)(void *), int (**stalled)(void *), const double *least, const double *first,
             const int *evidence, const int *lead, int (*top)(void *, int), double *out) {
    return pfa_loop_lanes(clock, stop, unit, cycle, carry, patience, giveup, end, n, n, slice, take, stalled, least, first, evidence, lead, top, NULL, NULL, out, NULL);
}
#endif
