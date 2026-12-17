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
// optional, for perm_dyna: for every block i < j of a whole sequence the least change of cost of a move confined to
// positions i .. j into delta[i n + j] (0 or above: none), the move into kind[i n + j]: 0 the ends exchanged; 2 l - 1 the
// first l items put after seq[j]; 2 l the last l items put before seq[i] (l < j - i + 1, l <= 16). A move that would carry
// a fixed item is reported as none.
typedef void (*perm_blocks_fn)(Perm *P, const int *seq, long *delta, unsigned char *kind);

struct Perm {
    int n;
    perm_pos_fn pos;
    perm_out_fn out;
    perm_cost_fn cost;
    perm_move_fn move;
    perm_more_fn more;
    perm_vnd_fn vnd;
    perm_pick_fn pick;
    perm_blocks_fn blocks;
    perm_swap_fn swap;
    perm_kmove_fn kmove;
    int additive;            // the changes of moves on disjoint blocks add (perm_dyna); parts cross (perm_px)
    long *bd, *F;            // perm_dyna's block changes and programme (allocated on first use)
    unsigned char *bk;
    int *arg, *dseq;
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
static inline int perm_fits(Perm *P, long most) {
    if (P->capped) return 0;
    if (cap_fits(P->work, most, P->end)) return 1;
    P->capped = 1;
    return 0;
}

// a kernel call's start: its end from what is left of the run's budget (common.c's cap)
static inline void perm_open(Perm *P) { P->w0 = P->work; P->end = cap_open(P->work); P->capped = 0; }

// a kernel call's end: its work taken off what is left; no end outside a call
static inline void perm_shut(Perm *P) { cap_close(P->work - P->w0); P->end = LONG_MAX; P->capped = 0; }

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
    free(P->bd); free(P->F); free(P->bk); free(P->arg); free(P->dseq);
}

static void perm_block(int *a, int i, int j, int kind) {   // a block move on a[i .. j] (kinds as perm_blocks_fn's)
    if (kind == 0) { int x = a[i]; a[i] = a[j]; a[j] = x; return; }
    int l = (kind + 1) / 2, t[16];
    size_t r = sizeof(int) * (j - i + 1 - l), b = sizeof(int) * l;
    if (kind & 1) { memcpy(t, a + i, b); memmove(a + i, a + i + l, r); memcpy(a + j + 1 - l, t, b); }
    else { memcpy(t, a + j + 1 - l, b); memmove(a + i + l, a + i, r); memcpy(a + i, t, b); }
}

// the compound move on seq (cost *c): block moves on disjoint blocks chosen together by F(j + 1) = min(F(j), min over i of
// F(i) + delta(i, j)) (Congram, Potts and van de Velde's dynasearch over the class's block moves). Where the changes add,
// the compound's change is F(n); otherwise the compound is priced whole and, when it does not lower the cost, the best
// single block move is tried. Applied when it lowers the cost; returns whether it did.
static int perm_dyna(Perm *P, int *seq, long *c) {
    int n = P->n;
    if (!P->bd) {
        P->bd = malloc(sizeof(long) * n * n); P->bk = malloc((size_t)n * n); P->F = malloc(sizeof(long) * (n + 1));
        P->arg = malloc(sizeof(int) * (n + 1)); P->dseq = malloc(sizeof(int) * n);
    }
    long *bd = P->bd, *F = P->F;
    int *arg = P->arg, *a = P->dseq, bi = -1, bj = -1;
    P->blocks(P, seq, bd, P->bk);
    if (P->capped || !perm_fits(P, (long)n * n / 2)) return 0;
    F[0] = 0;
    long b1 = 0;
    for (int j = 0; j < n; j++) {
        F[j + 1] = F[j]; arg[j + 1] = -1;
        for (int i = 0; i < j; i++) {
            long v = bd[(long)i * n + j];
            if (v >= 0) continue;
            if (v < b1) { b1 = v; bi = i; bj = j; }
            if (F[i] + v < F[j + 1]) { F[j + 1] = F[i] + v; arg[j + 1] = i; }
        }
    }
    P->work += (long)n * n / 2;
    if (F[n] >= 0) return 0;
    memcpy(a, seq, sizeof(int) * n);
    int moves = 0;
    for (int j = n; j > 0;) {
        if (arg[j] < 0) { j--; continue; }
        perm_block(a, arg[j], j - 1, P->bk[(long)arg[j] * n + j - 1]);
        moves++;
        j = arg[j];
    }
    long s = P->additive ? *c + F[n] : P->cost(P, a, n);
    if (P->capped) return 0;
    if (s >= *c) {
        memcpy(a, seq, sizeof(int) * n);
        perm_block(a, bi, bj, P->bk[(long)bi * n + bj]);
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

// the items of add[0 .. r) put one by one at their best positions into seq[0 .. k) of cost *c; past the deadline the
// rest but the last go last, the last to its best position (a class's pos may price the whole sequence, its cost not).
// Refused at the walk's end, seq is left short (the caller drops it)
static void perm_build(Perm *P, int *seq, int k, const int *add, int r, long *c) {
    for (int i = 0; i < r; i++) {
        if (i < r - 1 && perm_late(P)) {
            memcpy(seq + k, add + i, sizeof(int) * (r - 1 - i));
            k += r - 1 - i; i = r - 1;
            *c = P->cost(P, seq, k);
            if (P->capped) return;
        }
        int pos = P->pos(P, seq, k, add[i], *c, c);
        if (P->capped) return;
        perm_put(seq, k, pos, add[i]);
        k++;
    }
}

// the don't-look bits of the items at positions lo - dl_reach .. hi + dl_reach of seq[0 .. k) cleared
static void perm_lookk(Perm *P, const int *seq, int k, int lo, int hi) {
    lo = lo > P->dl_reach ? lo - P->dl_reach : 0; hi = hi + P->dl_reach < k - 1 ? hi + P->dl_reach : k - 1;
    for (int t = lo; t <= hi; t++) P->dl[seq[t]] = 0;
}

// perm_lookk on a whole sequence
static void perm_look(Perm *P, const int *seq, int lo, int hi) { perm_lookk(P, seq, P->n, lo, hi); }

// the descent of the partial sequence seq[0 .. k) (cost *c) by the class's kmove with don't-look bits, every item looked
// at first: passes in a random order of its items until one gains nothing, the deadline passes or a step is refused at
// the walk's end
static void perm_kdescend(Perm *P, int *seq, int k, long *c) {
    int *ord = P->ord;
    memset(P->dl, 0, P->n);
    for (int gain = 1; gain;) {
        gain = 0;
        memcpy(ord, seq, sizeof(int) * k);
        rng_shuffle(&P->rng, ord, k);
        for (int i = 0; i < k; i++) {
            int x = ord[i], at = 0, to;
            if (perm_late(P)) return;
            if (P->dl[x] || x >= P->mov) continue;
            while (seq[at] != x) at++;
            long dl = P->kmove(P, seq, k, at, &to);
            if (P->capped) return;
            if (dl < 0) {
                if (to > at) memmove(seq + at, seq + at + 1, sizeof(int) * (to - at));
                else memmove(seq + to + 1, seq + to, sizeof(int) * (at - to));
                seq[to] = x; *c += dl; gain = 1;
                perm_lookk(P, seq, k, at < to ? at : to, at < to ? to : at);
            } else {
                P->dl[x] = 1;
            }
        }
    }
}

// the insertion descent on seq (n items) of cost *c: passes in a random order of items until one gains nothing, the
// deadline passes or a step is refused at the walk's end (seq and *c then as the last move left them); the class's vnd
// instead where given
static void perm_descend(Perm *P, int *seq, long *c) {
    int n = P->n, *ord = P->ord, mov = P->mov;
    if (P->vnd) { P->vnd(P, seq, c); return; }
    for (int gain = 1; gain;) {
        gain = 0;
        if (P->capped) return;
        for (int i = 0; i < mov; i++) ord[i] = i;
        rng_shuffle(&P->rng, ord, mov);
        for (int i = 0; i < mov; i++) {
            int x = ord[i], at = 0;
            if (perm_late(P)) return;
            if (P->move && P->dl && P->dl[x]) continue;
            while (seq[at] != x) at++;
            if (P->move) {
                int to;
                long dl = P->move(P, seq, at, &to);
                if (P->capped) return;
                if (dl < 0) {
                    if (to > at) memmove(seq + at, seq + at + 1, sizeof(int) * (to - at));
                    else memmove(seq + to + 1, seq + to, sizeof(int) * (at - to));
                    seq[to] = x; *c += dl; gain = 1;
                    if (P->dl) perm_look(P, seq, at < to ? at : to, at < to ? to : at);
                } else if (P->dl) {
                    P->dl[x] = 1;
                }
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
        if (!gain && P->more) {
            gain = P->more(P, seq, c);
            if (P->capped) return;
            if (gain && P->dl) memset(P->dl, 0, n);   // the second neighbourhood moved: every item looked at again
        }
    }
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
        if (s < P->bc) { P->bc = s; memcpy(P->best, P->cur, sizeof(int) * n); }
    }
}

// cur <- the first keep items of order as they stand, the rest put one by one at their best positions, then the
// descent; best <- cur
static void perm_start(Perm *P, const int *order, int keep) {
    memcpy(P->cur, order, sizeof(int) * keep);
    long s = P->cost(P, P->cur, keep);
    perm_build(P, P->cur, keep, order + keep, P->n - keep, &s);
    if (P->dl) memset(P->dl, 0, P->n);
    perm_descend(P, P->cur, &s);
    P->cc = P->bc = s;
    memcpy(P->best, P->cur, sizeof(int) * P->n);
}

// kicks (d items out at random, with kmove the partial sequence descended, put back one by one at their best positions),
// each followed by the descent and the acceptance, until `left` more counted work, the deadline, or a step refused at the walk's end (a kick cut before its
// descent is dropped; one cut in its descent is accepted as it stands); returns the best cost
static long perm_slice(Perm *P, long left) {
    int n = P->n;
    long until = P->work + (left > 0 ? left : 1);
    while (P->work < until && !perm_late(P) && !P->capped) {
        memcpy(P->tmp, P->cur, sizeof(int) * n);
        if (P->swap_kick) {
            long s = P->cc;
            for (int r = 0; r < P->d; r++) {
                int i = rng_below(&P->rng, n), j = rng_below(&P->rng, n), t = P->tmp[i];
                if (P->swap && i != j) s += i < j ? P->swap(P, P->tmp, i, j) : P->swap(P, P->tmp, j, i);
                if (P->capped) return P->bc;
                P->tmp[i] = P->tmp[j]; P->tmp[j] = t;
                P->rem[r] = i; P->ord[r] = j;
            }
            if (!P->swap) s = P->cost(P, P->tmp, n);
            if (P->capped) return P->bc;
            if (P->dl) {   // the descent looks first near the exchanged positions
                memset(P->dl, 1, P->n);
                for (int r = 0; r < P->d; r++) {
                    perm_look(P, P->tmp, P->rem[r], P->rem[r]); perm_look(P, P->tmp, P->ord[r], P->ord[r]);
                }
            }
            perm_descend(P, P->tmp, &s);
            P->kicks++;
            perm_accept(P, s);
            continue;
        }
        int k = n;
        long s = P->cc;
        for (int r = 0; r < P->d; r++) {
            int at = P->pick ? P->pick(P, P->tmp, k) : rng_below(&P->rng, k);
            if (P->capped) return P->bc;
            while (P->tmp[at] >= P->mov) at = rng_below(&P->rng, k);
            s = P->out(P, P->tmp, k, at, s);
            if (P->capped) return P->bc;
            P->rem[r] = P->tmp[at];
            memmove(P->tmp + at, P->tmp + at + 1, sizeof(int) * (k - 1 - at));
            k--;
        }
        if (P->kmove) {
            perm_kdescend(P, P->tmp, k, &s);
            if (P->capped) return P->bc;
        }
        perm_build(P, P->tmp, k, P->rem, P->d, &s);
        if (P->capped) return P->bc;
        if (P->dl) {   // the descent looks first near the items put back
            memset(P->dl, 1, P->n);
            for (int t = 0; t < n; t++)
                for (int r = 0; r < P->d; r++) if (P->tmp[t] == P->rem[r]) perm_look(P, P->tmp, t, t);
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

// cur <- x (cost s) when s is below cur's; returns whether taken
static int perm_take(Perm *P, const int *x, long s) {
    if (s >= P->cc) return 0;
    memcpy(P->cur, x, sizeof(int) * P->n);
    P->cc = s;
    if (s < P->bc) { P->bc = s; memcpy(P->best, x, sizeof(int) * P->n); }
    return 1;
}
#endif
