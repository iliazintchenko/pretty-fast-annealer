// Permutations under insertion, shared by the classes whose state is an order (flowshop.c, lop.c): the insertion
// descent (every item taken out and put back at its best position, in a random order, until a pass gains nothing),
// destruction and construction as a kick (d items out at random, put back one by one at their best positions) with
// its acceptance at a constant temperature, and the fold of two permutations (the items whose predecessor differs are
// taken out of the first and put back one by one at their best positions). A class gives three functions: the best
// position of an item in a partial sequence, the cost of a partial sequence without one of its items, and the cost of
// a partial sequence; each adds its own work. Costs are minimised. Items from mov on are fixed: never taken out, kept in
// their order (separators of a sequence cut into parts). A class may give a second neighbourhood, tried when an insertion
// pass gains nothing; the descent goes on while either gains.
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
// optional, in the kick: the position of the next item taken out of seq[0 .. k) (a movable one)
typedef int (*perm_pick_fn)(Perm *P, const int *seq, int k);

struct Perm {
    int n;
    perm_pos_fn pos;
    perm_out_fn out;
    perm_cost_fn cost;
    perm_move_fn move;
    perm_more_fn more;
    perm_pick_fn pick;
    int mov;                 // items 0 .. mov - 1 move; the rest are fixed
    int *cur, *best, *tmp, *rem, *ord, *pa, *pb;
    long cc, bc;             // the costs of cur and best
    int d;                   // items taken out by the kick
    int swap_kick;           // 1: the kick exchanges d drawn pairs of items instead
    double T;                // the acceptance's temperature
    uint64_t rng;
    long work, kicks, folds, fold_falls;
};

static void perm_init(Perm *P, int n, int d, uint64_t seed) {
    P->n = n; P->mov = n; P->d = d < n ? d : n - 1; P->rng = seed * 2 + 1;
    for (int i = 0; i < 4; i++) rng_next(&P->rng);
    P->cur = malloc(sizeof(int) * n); P->best = malloc(sizeof(int) * n); P->tmp = malloc(sizeof(int) * n);
    P->rem = malloc(sizeof(int) * n); P->ord = malloc(sizeof(int) * n);
    P->pa = malloc(sizeof(int) * n); P->pb = malloc(sizeof(int) * n);
}

static void perm_release(Perm *P) {
    free(P->cur); free(P->best); free(P->tmp); free(P->rem); free(P->ord); free(P->pa); free(P->pb);
}

static void perm_put(int *seq, int k, int pos, int x) {   // x into seq[0 .. k) at pos
    memmove(seq + pos + 1, seq + pos, sizeof(int) * (k - pos));
    seq[pos] = x;
}

// the items of add[0 .. r) put one by one at their best positions into seq[0 .. k) of cost *c
static void perm_build(Perm *P, int *seq, int k, const int *add, int r, long *c) {
    for (int i = 0; i < r; i++) {
        int pos = P->pos(P, seq, k, add[i], *c, c);
        perm_put(seq, k, pos, add[i]);
        k++;
    }
}

// the insertion descent on seq (n items) of cost *c: passes in a random order of items until one gains nothing
static void perm_descend(Perm *P, int *seq, long *c) {
    int n = P->n, *ord = P->ord, mov = P->mov;
    for (int gain = 1; gain;) {
        gain = 0;
        for (int i = 0; i < mov; i++) ord[i] = i;
        rng_shuffle(&P->rng, ord, mov);
        for (int i = 0; i < mov; i++) {
            int x = ord[i], at = 0;
            while (seq[at] != x) at++;
            if (P->move) {
                int to;
                long dl = P->move(P, seq, at, &to);
                if (dl < 0) {
                    if (to > at) memmove(seq + at, seq + at + 1, sizeof(int) * (to - at));
                    else memmove(seq + to + 1, seq + to, sizeof(int) * (at - to));
                    seq[to] = x; *c += dl; gain = 1;
                }
                continue;
            }
            long base = P->out(P, seq, n, at, *c), s;
            memmove(seq + at, seq + at + 1, sizeof(int) * (n - 1 - at));
            int pos = P->pos(P, seq, n - 1, x, base, &s);
            perm_put(seq, n - 1, pos, x);
            if (s < *c) { *c = s; gain = 1; }
        }
        if (!gain && P->more) gain = P->more(P, seq, c);
    }
}

// cur <- tmp (cost s) by the acceptance at temperature T; best follows
static void perm_accept(Perm *P, long s) {
    int n = P->n;
    if (s < P->cc || (s > P->cc ? exp(-(double)(s - P->cc) / P->T) > rng_unit(&P->rng) : 1)) {
        memcpy(P->cur, P->tmp, sizeof(int) * n);
        P->cc = s;
        if (s < P->bc) { P->bc = s; memcpy(P->best, P->cur, sizeof(int) * n); }
    }
}

// cur <- the items of order put one by one at their best positions, then the descent; best <- cur
static void perm_start(Perm *P, const int *order) {
    long s = P->cost(P, P->cur, 0);
    perm_build(P, P->cur, 0, order, P->n, &s);
    perm_descend(P, P->cur, &s);
    P->cc = P->bc = s;
    memcpy(P->best, P->cur, sizeof(int) * P->n);
}

// kicks (d items out at random, put back one by one at their best positions), each followed by the descent and the
// acceptance, until `left` more counted work; returns the best cost
static long perm_slice(Perm *P, long left) {
    int n = P->n;
    long until = P->work + (left > 0 ? left : 1);
    while (P->work < until) {
        memcpy(P->tmp, P->cur, sizeof(int) * n);
        if (P->swap_kick) {
            for (int r = 0; r < P->d; r++) {
                int i = rng_below(&P->rng, n), j = rng_below(&P->rng, n), t = P->tmp[i];
                P->tmp[i] = P->tmp[j]; P->tmp[j] = t;
            }
            long s = P->cost(P, P->tmp, n);
            perm_descend(P, P->tmp, &s);
            P->kicks++;
            perm_accept(P, s);
            continue;
        }
        int k = n;
        long s = P->cc;
        for (int r = 0; r < P->d; r++) {
            int at = P->pick ? P->pick(P, P->tmp, k) : rng_below(&P->rng, k);
            while (P->tmp[at] >= P->mov) at = rng_below(&P->rng, k);
            s = P->out(P, P->tmp, k, at, s);
            P->rem[r] = P->tmp[at];
            memmove(P->tmp + at, P->tmp + at + 1, sizeof(int) * (k - 1 - at));
            k--;
        }
        perm_build(P, P->tmp, k, P->rem, P->d, &s);
        perm_descend(P, P->tmp, &s);
        P->kicks++;
        perm_accept(P, s);
    }
    return P->bc;
}

// the fold of cur with other (a permutation): the items whose predecessor differs taken out of cur, put back in a
// random order at their best positions, the descent, the acceptance. Returns the items taken out (0: the same
// predecessors throughout, nothing done).
static int perm_fold(Perm *P, const int *other) {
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
    perm_build(P, P->tmp, k, P->rem, r, &s);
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
