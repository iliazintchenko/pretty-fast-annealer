// Permutations under insertion, shared by the classes whose state is an order (flowshop.c, lop.c): the insertion
// descent (every item taken out and put back at its best position, in a random order, until a pass gains nothing),
// destruction and construction as a kick (d items out at random, put back one by one at their best positions) with
// its acceptance at a constant temperature, and the fold of two permutations (the items whose predecessor differs are
// taken out of the first and put back one by one at their best positions). A class gives three functions: the best
// position of an item in a partial sequence, the cost of a partial sequence without one of its items, and the cost of
// a partial sequence; each adds its own work. Costs are minimised. Items from mov on are fixed: never taken out, kept in
// their order (separators of a sequence cut into parts). A class whose move prices a partial sequence may have the kick
// descend the partial sequence before its items go back (local search on partial solutions, Dubois-Lacoste, Pagnozzi
// and Stuetzle). A class may give a second neighbourhood, tried when an insertion
// pass gains nothing; the descent goes on while either gains. A class may give the change of a move confined to each block
// of positions i .. j; perm_dyna then combines block moves on disjoint blocks by a dynamic programme over positions
// (dynasearch), a compound move for any permutation class, exact where the class's block changes add. A class with a move
// may keep don't-look bits: the descent skips an item that gained nothing until a move lands near it; after a kick it
// looks first near the items put back or exchanged. A class may price the exchange of two items, so the swap kick does
// not price the whole sequence. Where block changes add, a part of positions holding one set of items in two sequences
// costs the same whatever the rest: a kick's or fold's sequence is crossed with best part by part (partition
// crossover).
// The run's end (common.c's cap): a class's kernel entry opens the walk's end (perm_open) and shuts it (perm_shut); in
// between no step passes it. A class function checks its own work with perm_fits before counting it and, refused,
// returns at once (any value); perm.c's loops unwind on P->capped, the walk left as it stood (cur, best and their
// costs whole). Outside an open call the end is none.
#ifndef PFA_PERM_C
#define PFA_PERM_C
#include "choice.c"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

typedef struct Perm Perm;
// the best position (0 .. k) of x in seq[0 .. k) of cost base, first of the ties; the cost with x there in *val
typedef int (*perm_pos_fn)(Perm *P, const int *seq, int k, int x, long base, long *val);
// the cost of seq[0 .. k) (of cost base) without seq[at]
typedef long (*perm_out_fn)(Perm *P, const int *seq, int k, int at, long base);
// the cost of seq[0 .. k)
typedef long (*perm_cost_fn)(Perm *P, const int *seq, int k);
// optional, in the descent: the best change of cost (below 0, else 0) moving seq[at] of a whole sequence, its new
// position in *to
typedef long (*perm_move_fn)(Perm *P, const int *seq, int at, int *to);
// optional, in the descent: a second neighbourhood on a whole sequence of cost *c, applied in place; returns whether it gained
typedef int (*perm_more_fn)(Perm *P, int *seq, long *c);
// optional: the class's own descent of a whole sequence of cost *c, applied in place, in place of the insertion passes
// and the second neighbourhood (it stops as they do: at a local optimum, past the deadline, or refused at the walk's end)
typedef void (*perm_vnd_fn)(Perm *P, int *seq, long *c);
// optional, with don't-look bits: perm_move_fn on the partial sequence seq[0 .. k); given, the kick descends its partial
// sequence before the items go back
typedef long (*perm_kmove_fn)(Perm *P, const int *seq, int k, int at, int *to);
// optional, in the kick: the position of the next item taken out of seq[0 .. k) (a movable one)
typedef int (*perm_pick_fn)(Perm *P, const int *seq, int k);
// optional, in the swap kick: the change of cost exchanging seq[i] and seq[j] (i < j) of a whole sequence
typedef long (*perm_swap_fn)(Perm *P, const int *seq, int i, int j);
// For perm_dyna: offer the improving block moves starting at i to perm_relax. Kind 0 exchanges the ends,
// 2 l - 1 puts the first l items after seq[j], 2 l the last l before seq[i] (l < j - i + 1, l <= 16).
typedef struct { long delta; int i, j, kind; } PermBlock;
typedef void (*perm_blocks_fn)(Perm *P, const int *seq, int i, PermBlock *single);

struct Perm {
    int n;
    perm_pos_fn pos;
    perm_out_fn out;
    perm_cost_fn cost;
    perm_move_fn move;
    perm_more_fn more;
    perm_vnd_fn vnd;
    perm_pick_fn pick;
    perm_swap_fn swap;
    perm_kmove_fn kmove;
    int additive;            // the changes of moves on disjoint blocks add (perm_dyna); parts cross (perm_px)
    PermBlock *F;            // perm_dyna's least change and last block per prefix
    long dynas, dyna_moves;  // compound moves that lowered the cost; block moves in them
    int mov;                 // items 0 .. mov - 1 move; the rest are fixed
    unsigned char *dl;       // with move: don't-look bits (set: the item gained nothing since a move near it); NULL: none
    int dl_reach;            // a move clears the bits of the items within this many positions of its ends
    int *cur, *best, *tmp, *rem, *ord, *pa, *pb;
    long cc, bc;             // the costs of cur and best
    int d;                   // items taken out by the kick
    int swap_kick;           // 1: the kick exchanges d drawn pairs of items instead
    double T;                // the acceptance's temperature
    uint64_t rng;
    long work, kicks, folds, fold_falls;
    long tick;               // the work at which perm_late next reads the clock
    int late;                // the deadline has passed
    long end, w0;            // the count the walk's steps may reach (LONG_MAX: none); the work at perm_open
    int capped;              // a step was refused at end: nothing more is counted in this call
};

static _Thread_local double perm_cpu_end;   // process CPU seconds (CLOCK_PROCESS_CPUTIME_ID, Python's time.process_time); 0: none
void pfa_perm_deadline(double t) { perm_cpu_end = t; }

// whether the deadline has passed, the clock read once the work has grown by 2^16 since the last read
static int perm_late(Perm *P) {
    if (perm_cpu_end <= 0.0 || P->work < P->tick) return P->late;
    P->tick = P->work + (1L << 16);
    return P->late = cpu_now() >= perm_cpu_end;
}

// whether `most` more counted work fits under the walk's end; a refusal marks the walk capped, after which nothing fits
static inline int perm_fits(Perm *P, long most) { return cap_try(P->work, most, P->end, &P->capped); }

// Pair costs in the two possible orders. A dense row stores the forward cost and difference,
// a sparse row only the differences in key order. Computed pairs charge as they are read.
typedef struct {
    Perm *p; int x;
    const int *base, *diff;
    const long *sorted, *weight;
    void (*read)(void *, int, int, long *, long *);
    int window; long cut;
} PairRow;

static inline long pair_delta(PairRow r, int y, long *base, int *stop, int d) {
    if (!r.read) {
        if (base) *base = r.base[y];
        return r.diff[y];
    }
    long a, b, w = r.weight[r.x] * r.weight[y];
    r.read(r.p, r.x, y, &a, &b);
    if (base) *base = w * a;
    if (stop) *stop = d > 0 ? !a && b : !b && a;
    return w * (b - a);
}

// Insert from the front (at < 0) or remove at its current position.
static inline int pair_price(PairRow r, const int *seq, int k, int at, long *value) {
    long total = 0, delta = 0;
    Choice best = {0};
    for (int j = 0; j < k; j++) if (j != at) {
        long a, change = pair_delta(r, seq[j], &a, NULL, 1);
        if (r.p->capped) return 0;
        total += a;
        if (at < 0) { delta += change; choice_rank(&best, j + 1, 0, delta); }
        else if (j < at) total += change;
    }
    *value += at < 0 ? total + best.key : -total;
    return best.value;
}

// Cross neighbours right then left. A sparse row omits the moving item, so at is its right neighbour.
static inline long pair_move(PairRow r, const int *seq, int n, int at, int *to) {
    Choice best = {.value = at, .ties = 1};
    for (int d = 1; d >= -1; d -= 2) {
        long c = 0;
        int q = at + d - (d > 0 && r.sorted), stop = 0;
        for (int i = 0; q >= 0 && q < n && (r.window <= 0 || i < r.window); i++, q += d) {
            int y = r.sorted ? (int)r.sorted[2 * q + 1] : seq[q];
            c += d * pair_delta(r, y, NULL, &stop, d);
            if (r.read && r.p->capped) return 0;
            if (stop || !choice_step(&best, q, d, c, r.cut, r.read ? &r.p->rng : NULL)) break;
        }
    }
    *to = best.value;
    return best.key;
}

// a kernel call's start: its end from what is left of the run's budget (common.c's cap)
static inline void perm_open(Perm *P) { P->w0 = P->work; P->end = cap_open(P->work); P->capped = 0; }

// a kernel call's end: its work taken off what is left; no end outside a call
static inline void perm_shut(Perm *P) { cap_close(P->work - P->w0); P->end = LONG_MAX; P->capped = 0; }

// Keep the whole operation under one cap, including any incumbent update.
// P must be a stable pointer. The operation runs once and may return early.
static inline long perm_result(Perm *P, long result) { perm_shut(P); return result; }
#define PERM_CALL(P, operation) (perm_open(P), perm_result(P, (operation)))

static void perm_init(Perm *P, int n, int d, uint64_t seed) {
    P->n = n; P->mov = n; P->d = d < n ? d : n - 1; P->rng = seed * 2 + 1; P->tick = 0; P->late = 0;
    P->end = LONG_MAX; P->capped = 0;
    for (int i = 0; i < 4; i++) rng_next(&P->rng);
    P->cur = malloc(sizeof(int) * n); P->best = malloc(sizeof(int) * n); P->tmp = malloc(sizeof(int) * n);
    P->rem = malloc(sizeof(int) * n); P->ord = malloc(sizeof(int) * n);
    P->pa = malloc(sizeof(int) * n); P->pb = malloc(sizeof(int) * n);
}

static void perm_release(Perm *P) {
    free(P->dl);
    free(P->cur); free(P->best); free(P->tmp); free(P->rem); free(P->ord); free(P->pa); free(P->pb);
    free(P->F);
}

static void perm_block(int *a, int i, int j, int kind) {   // a block move on a[i .. j] (kinds as perm_blocks_fn's)
    if (kind == 0) { int x = a[i]; a[i] = a[j]; a[j] = x; return; }
    int l = (kind + 1) / 2, t[16];
    size_t r = sizeof(int) * (j - i + 1 - l), b = sizeof(int) * l;
    if (kind & 1) { memcpy(t, a + i, b); memmove(a + i, a + i + l, r); memcpy(a + j + 1 - l, t, b); }
    else { memcpy(t, a + j + 1 - l, b); memmove(a + i + l, a + i, r); memcpy(a + i, t, b); }
}

// Extend the best prefix of length i by the move on i .. j. Ties prefer the earliest end, then the earliest start.
static inline void perm_relax(Perm *P, PermBlock *single, int i, int j, int kind, long delta) {
    if (delta < single->delta || (delta == single->delta && j < single->j))
        *single = (PermBlock){delta, i, j, kind};
    long v = P->F[i].delta + delta;
    if (v < P->F[j + 1].delta) P->F[j + 1] = (PermBlock){v, i, j, kind};
}

// the compound move on seq (cost *c): block moves on disjoint blocks chosen together by F(j + 1) = min(F(j), min over i of
// F(i) + delta(i, j)) (Congram, Potts and van de Velde's dynasearch over the class's block moves). Where the changes add,
// the compound's change is F(n); otherwise the compound is priced whole and, when it does not lower the cost, the best
// single block move is tried. Applied when it lowers the cost; returns whether it did.
static int perm_dyna(Perm *P, int *seq, long *c, perm_blocks_fn blocks) {
    int n = P->n, *a = P->pa;   // fold and crossover scratch is free during descent
    if (!P->F) P->F = malloc(sizeof(PermBlock) * (n + 1));
    PermBlock *F = P->F, single = {0};
    memset(F, 0, sizeof(PermBlock) * (n + 1));
    for (int i = 0; i < n; i++) {
        // Every block ending at i starts before i. Finish this prefix by considering leaving i alone.
        if (F[i].delta <= F[i + 1].delta) F[i + 1] = F[i];
        blocks(P, seq, i, &single);
        if (P->capped) return 0;
    }
    if (!perm_fits(P, (long)n * n / 2)) return 0;
    P->work += (long)n * n / 2;
    if (F[n].delta >= 0) return 0;
    memcpy(a, seq, sizeof(int) * n);
    int moves = 0;
    for (PermBlock b = F[n]; b.delta < 0; b = F[b.i]) {
        perm_block(a, b.i, b.j, b.kind);
        moves++;
    }
    long s = P->additive ? *c + F[n].delta : P->cost(P, a, n);
    if (P->capped) return 0;
    if (s >= *c) {
        memcpy(a, seq, sizeof(int) * n);
        perm_block(a, single.i, single.j, single.kind);
        s = P->cost(P, a, n); moves = 1;
        if (P->capped || s >= *c) return 0;
    }
    memcpy(seq, a, sizeof(int) * n);
    *c = s;
    P->dynas++; P->dyna_moves += moves;
    return 1;
}

// the partition crossover of a and b (whole sequences) into out, where block changes add: cut where the first t items
// of a and of b are one set, each part from the parent whose part costs less (the prefix through it priced with the
// parts already chosen). Returns the cost of out (LONG_MAX: a step refused at the walk's end).
static long perm_px(Perm *P, const int *a, const int *b, int *out) {
    int n = P->n, *cnt = P->pa, open = 0, s = 0;
    memset(cnt, 0, sizeof(int) * n);
    for (int t = 0; t < n; t++) {
        int x = a[t], y = b[t];
        cnt[x]++; open += cnt[x] == 1 ? 1 : cnt[x] == 0 ? -1 : 0;
        cnt[y]--; open += cnt[y] == -1 ? 1 : cnt[y] == 0 ? -1 : 0;
        if (open) continue;
        size_t len = sizeof(int) * (t + 1 - s);
        memcpy(out + s, a + s, len);
        if (memcmp(a + s, b + s, len)) {
            long ca = P->cost(P, out, t + 1);
            memcpy(out + s, b + s, len);
            long cb = P->cost(P, out, t + 1);
            if (P->capped) return LONG_MAX;
            if (ca <= cb) memcpy(out + s, a + s, len);
        }
        s = t + 1;
    }
    if (!perm_fits(P, n)) return LONG_MAX;
    P->work += n;
    long c = P->cost(P, out, n);
    return P->capped ? LONG_MAX : c;
}

static void perm_put(int *seq, int k, int pos, int x) {   // x into seq[0 .. k) at pos
    memmove(seq + pos + 1, seq + pos, sizeof(int) * (k - pos));
    seq[pos] = x;
}

typedef struct { Perm *P; int *seq, k; long *cost; } PermBuild;

// Complete the sequence. Past the deadline append all but the last item, then
// price that one normally (the model may need it to price a whole sequence).
static int perm_insert(void *model, int x, int site) {
    PermBuild *b = model;
    Perm *P = b->P;
    int k = b->k++;
    if (k < P->n - 1 && perm_late(P)) {
        b->seq[k] = x;
        if (k == P->n - 2) *b->cost = P->cost(P, b->seq, k + 1);
    } else {
        int pos = P->pos(P, b->seq, k, x, *b->cost, b->cost);
        if (!P->capped) perm_put(b->seq, k, pos, x);
    }
    return !P->capped;
}

static void perm_build(Perm *P, int *seq, int k, int *add, int r, long *c) {
    ruin_rebuild((Ruin){add, r}, &(PermBuild){P, seq, k, c}, perm_insert, NULL);
}

// the don't-look bits of the items at positions lo - dl_reach .. hi + dl_reach of seq[0 .. k) cleared
static void perm_lookk(Perm *P, const int *seq, int k, int lo, int hi) {
    lo = lo > P->dl_reach ? lo - P->dl_reach : 0; hi = hi + P->dl_reach < k - 1 ? hi + P->dl_reach : k - 1;
    for (int t = lo; t <= hi; t++) P->dl[seq[t]] = 0;
}

// Insertion passes on a whole order or a kick's partial sequence. Only the
// latter shuffles the remaining items instead of the movable item numbers.
static void perm_passes(Perm *P, int *seq, int n, long *c, int partial) {
    int *ord = P->ord, mov = partial ? n : P->mov;
    if (partial) memset(P->dl, 0, P->n);
    else if (P->vnd) { P->vnd(P, seq, c); return; }
    for (int gain = 1; gain;) {
        gain = 0;
        if (P->capped) return;
        if (partial) memcpy(ord, seq, sizeof(int) * n);
        else for (int i = 0; i < mov; i++) ord[i] = i;
        rng_shuffle(&P->rng, ord, mov);
        for (int i = 0; i < mov; i++) {
            int x = ord[i], at = 0;
            if (perm_late(P)) return;
            if (x >= P->mov || ((partial || P->move) && P->dl && P->dl[x])) continue;
            while (seq[at] != x) at++;
            if (partial || P->move) {
                int to;
                long dl = partial ? P->kmove(P, seq, n, at, &to) : P->move(P, seq, at, &to);
                if (P->capped) return;
                if (dl < 0) {
                    int lo = at < to ? at : to, hi = at < to ? to : at;
                    perm_block(seq, lo, hi, at < to ? 1 : 2);
                    *c += dl; gain = 1;
                    if (P->dl) perm_lookk(P, seq, n, lo, hi);
                } else if (P->dl) P->dl[x] = 1;
                continue;
            }
            long base = P->out(P, seq, n, at, *c), s;
            if (P->capped) return;
            memmove(seq + at, seq + at + 1, sizeof(int) * (n - 1 - at));
            int pos = P->pos(P, seq, n - 1, x, base, &s);
            if (P->capped) { perm_put(seq, n - 1, at, x); return; }
            perm_put(seq, n - 1, pos, x);
            if (s < *c) { *c = s; gain = 1; }
        }
        if (!gain && !partial && P->more) {
            gain = P->more(P, seq, c);
            if (P->capped) return;
            if (gain && P->dl) memset(P->dl, 0, n);   // the second neighbourhood moved: every item looked at again
        }
    }
}

static void perm_descend(Perm *P, int *seq, long *c) { perm_passes(P, seq, P->n, c, 0); }

static inline void perm_keep(Perm *P) {
    if (P->cc < P->bc) { P->bc = P->cc; memcpy(P->best, P->cur, sizeof(int) * P->n); }
}

// cur <- tmp (cost s) by the acceptance at temperature T; best follows. Where block changes add, tmp is first
// replaced by its partition crossover with best, descended, when that lowers best (not once a step was refused at the
// walk's end; the acceptance counts no work).
static void perm_accept(Perm *P, long s) {
    int n = P->n;
    long x;
    if (P->additive && s != P->bc && (x = perm_px(P, P->tmp, P->best, P->pb)) < P->bc) {
        memcpy(P->tmp, P->pb, sizeof(int) * n);
        s = x;
        perm_descend(P, P->tmp, &s);
    }
    if (s < P->cc || (s > P->cc ? exp(-(double)(s - P->cc) / P->T) > rng_unit(&P->rng) : 1)) {
        memcpy(P->cur, P->tmp, sizeof(int) * n);
        P->cc = s;
        perm_keep(P);
    }
}

// cur <- the first keep items of order as they stand, the rest put one by one at their best positions, then the
// descent; best <- cur
static void perm_start(Perm *P, int *order, int keep) {
    memcpy(P->cur, order, sizeof(int) * keep);
    long s = P->cost(P, P->cur, keep);
    perm_build(P, P->cur, keep, order + keep, P->n - keep, &s);
    if (P->capped) return;   // a partial order cannot replace the incumbent
    if (P->dl) memset(P->dl, 0, P->n);
    perm_descend(P, P->cur, &s);
    P->cc = P->bc = s;
    memcpy(P->best, P->cur, sizeof(int) * P->n);
}

// A drawn position leaves the sequence, or exchanges with a drawn destination.
static int perm_remove(void *model, int i, int j) {
    PermBuild *b = model;
    Perm *P = b->P;
    int *seq = b->seq;
    if (j >= 0) {
        if (P->swap && i != j) *b->cost += i < j ? P->swap(P, seq, i, j) : P->swap(P, seq, j, i);
        if (P->capped) return RUIN_STOP;
        perm_block(seq, i, j, 0);
        return i;
    }
    if (i < 0) i = P->pick(P, seq, b->k);
    if (P->capped) return RUIN_STOP;
    while (seq[i] >= P->mov) i = rng_below(&P->rng, b->k);
    *b->cost = P->out(P, seq, b->k, i, *b->cost);
    if (P->capped) return RUIN_STOP;
    int x = seq[i];
    b->k--;
    memmove(seq + i, seq + i + 1, sizeof(int) * (b->k - i));
    return x;
}

// After all exchanges, look near both ends in the final order.
static int perm_wake(void *model, int i, int j) {
    Perm *P = model;
    perm_lookk(P, P->tmp, P->n, i, i); perm_lookk(P, P->tmp, P->n, j, j);
    return 1;
}

// Drop a kick refused before descent. Once descent starts the order is whole.
static long perm_slice(Perm *P, long left) {
    int n = P->n;
    long until = P->work + (left > 0 ? left : 1);
    while (P->work < until && !perm_late(P) && !P->capped) {
        memcpy(P->tmp, P->cur, sizeof(int) * n);
        long s = P->cc;
        PermBuild b = {P, P->tmp, n, &s};
        Ruin q = {P->rem, 0, P->swap_kick ? P->ord : NULL};
        q = ruin_draw(q, P->d, P->pick && !P->swap_kick ? 0 : n, P->swap_kick ? n : 0, &P->rng, &b, perm_remove);
        if (P->capped) break;
        if (P->swap_kick) {
            if (!P->swap) s = P->cost(P, P->tmp, n);
        } else {
            if (P->kmove) perm_passes(P, P->tmp, b.k, &s, 1);
            if (!P->capped) ruin_rebuild(q, &b, perm_insert, NULL);
        }
        if (P->capped) break;
        if (P->dl) {
            memset(P->dl, 1, n);
            if (P->swap_kick) ruin_rebuild(q, P, perm_wake, NULL);
            else for (int t = 0; t < n; t++)
                for (int r = 0; r < q.n; r++) if (P->tmp[t] == q.item[r]) perm_lookk(P, P->tmp, n, t, t);
        }
        perm_descend(P, P->tmp, &s);
        P->kicks++;
        perm_accept(P, s);
    }
    return P->bc;
}

// the fold of cur with other (a permutation): the items whose predecessor differs taken out of cur, put back in a
// random order at their best positions, the descent, the acceptance. Returns the items taken out (0: the same
// predecessors throughout or past the deadline, nothing done; refused at the walk's end before its descent, dropped).
static int perm_fold(Perm *P, const int *other) {
    if (perm_cpu_end > 0.0 && !P->late) P->late = cpu_now() >= perm_cpu_end;   // the clock read at each fold
    if (perm_late(P) || P->capped) return 0;
    int n = P->n, *pa = P->pa, *pb = P->pb;
    for (int j = 0; j < n; j++) { pa[P->cur[j]] = j ? P->cur[j - 1] : -1; pb[other[j]] = j ? other[j - 1] : -1; }
    int k = 0, r = 0;
    for (int j = 0; j < n; j++) {
        int x = P->cur[j];
        if (pa[x] == pb[x] || x >= P->mov) P->tmp[k++] = x; else P->rem[r++] = x;
    }
    if (!r) return 0;
    rng_shuffle(&P->rng, P->rem, r);
    long s = P->cost(P, P->tmp, k);
    if (P->capped) return r;
    perm_build(P, P->tmp, k, P->rem, r, &s);
    if (P->capped) return r;
    if (P->dl) memset(P->dl, 0, P->n);
    perm_descend(P, P->tmp, &s);
    P->folds++;
    if (s < P->cc) P->fold_falls++;
    perm_accept(P, s);
    return r;
}

static long perm_run_slice(Perm *P, long left) { return PERM_CALL(P, perm_slice(P, left)); }
static int perm_run_fold(Perm *P, const int *other) { return PERM_CALL(P, perm_fold(P, other)); }

// cur <- x (cost s) when s is below cur's; returns whether taken
static int perm_take(Perm *P, const int *x, long s) {
    if (s >= P->cc) return 0;
    memcpy(P->cur, x, sizeof(int) * P->n);
    P->cc = s;
    if (s < P->bc) { P->bc = s; memcpy(P->best, x, sizeof(int) * P->n); }
    return 1;
}
#endif
