// The linear ordering problem as a cost to minimise: the weight a[j][i] of every pair with i before j (the feedback
// arcs of the order). The best position of an item in a partial sequence in O(k) by a running sum (Schiavinotto and
// Stuetzle's insertion): at the front, x costs the sum of a[j][x]; moving it past j changes that by a[x][j] - a[j][x].
// perm.c's insertion kernel (descent, kick, fold) on top. pfa_lop_*().
#include <stdlib.h>
#include <string.h>
#include "perm.c"

typedef struct {
    Perm P;                  // first: a Perm * is a Lop *
    const int *D, *AT;       // D[x n + y] = a[x][y] - a[y][x]; AT[x n + y] = a[y][x]
} Lop;

static int lop_pos(Perm *P, const int *seq, int k, int x, long base, long *val) {
    Lop *L = (Lop *)P;
    long n = P->n;
    const int *dx = L->D + x * n, *ax = L->AT + x * n;
    long c0 = 0, c = 0, bc = 0;
    int bp = 0;
    for (int j = 0; j < k; j++) {
        int y = seq[j];
        c0 += ax[y];
        c += dx[y];
        if (c < bc) { bc = c; bp = j + 1; }
    }
    P->work += 2L * k + 1;
    *val = base + c0 + bc;
    return bp;
}

static long lop_out(Perm *P, const int *seq, int k, int at, long base) {
    Lop *L = (Lop *)P;
    long n = P->n;
    int x = seq[at];
    const int *dx = L->D + x * n, *ax = L->AT + x * n;
    long c = 0;
    for (int j = 0; j < at; j++) c += ax[seq[j]] + dx[seq[j]];
    for (int j = at + 1; j < k; j++) c += ax[seq[j]];
    P->work += k;
    return base - c;
}

// the best insertion of seq[at] in the whole order: the running sum of D[x][.] to the right, its negation to the left
static long lop_move(Perm *P, const int *seq, int at, int *to) {
    Lop *L = (Lop *)P;
    int n = P->n;
    const int *dx = L->D + (long)seq[at] * n;
    long c = 0, bc = 0;
    int bq = at;
    for (int q = at + 1; q < n; q++) { c += dx[seq[q]]; if (c < bc) { bc = c; bq = q; } }
    c = 0;
    for (int q = at - 1; q >= 0; q--) { c -= dx[seq[q]]; if (c < bc) { bc = c; bq = q; } }
    P->work += n;
    *to = bq;
    return bc;
}

// exchanging seq[i] and seq[j] (i < j): seq[i] moved past seq[i + 1 .. j], then seq[j] back past seq[i + 1 .. j - 1]
static long lop_swap(Perm *P, const int *seq, int i, int j) {
    Lop *L = (Lop *)P;
    long n = P->n, c = 0;
    const int *dx = L->D + seq[i] * n, *dy = L->D + seq[j] * n;
    for (int q = i + 1; q < j; q++) c += dx[seq[q]] - dy[seq[q]];
    P->work += j - i;
    return c + dx[seq[j]];
}

static long lop_cost(Perm *P, const int *seq, int k) {
    Lop *L = (Lop *)P;
    long n = P->n, c = 0;
    for (int i = 0; i < k; i++) {
        const int *ai = L->AT + seq[i] * n;
        for (int j = i + 1; j < k; j++) c += ai[seq[j]];
    }
    P->work += (long)k * k / 2 + 1;
    return c;
}

// a walk: the items in order of decreasing sum of a[x][y] - a[y][x] (ties by index), or in a random order when
// shuffle, each put at its best position, then the descent. swap_kick: the kick exchanges d drawn pairs. reach >= 0:
// don't-look bits, a move clearing those within reach positions of its ends.
void *pfa_lop_new(int n, const int *D, const int *AT, uint64_t seed, int d, double Tp, int shuffle, int swap_kick,
                  int reach) {
    Lop *L = calloc(1, sizeof(Lop));
    Perm *P = &L->P;
    perm_init(P, n, d, seed);
    P->pos = lop_pos; P->out = lop_out; P->cost = lop_cost; P->move = lop_move; P->swap = lop_swap;
    L->D = D; L->AT = AT; P->swap_kick = swap_kick;
    if (reach >= 0) { P->dl = calloc(n, 1); P->dl_reach = reach; }
    long *sum = malloc(sizeof(long) * n);
    double mean = 0;
    for (int x = 0; x < n; x++) {
        sum[x] = 0;
        for (int y = 0; y < n; y++) { sum[x] += D[(long)x * n + y]; mean += labs((long)D[(long)x * n + y]); }
    }
    for (int j = 0; j < n; j++) P->ord[j] = j;
    if (shuffle) {
        rng_shuffle(&P->rng, P->ord, n);
    } else {
        for (int a = 1; a < n; a++) {   // insertion sort: decreasing sum, stable
            int x = P->ord[a], b = a;
            while (b > 0 && sum[P->ord[b - 1]] < sum[x]) { P->ord[b] = P->ord[b - 1]; b--; }
            P->ord[b] = x;
        }
    }
    free(sum);
    P->T = Tp * (mean / ((double)n * (n > 1 ? n - 1 : 1)) + 1e-9);
    memcpy(P->rem, P->ord, sizeof(int) * n);
    perm_start(P, P->rem, 0);
    return L;
}

void pfa_lop_free(void *h) {
    perm_release(&((Lop *)h)->P);
    free(h);
}

long pfa_lop_work(void *h) { return ((Lop *)h)->P.work; }

// books: kicks, folds, folds that lowered the current, work
void pfa_lop_books(void *h, int64_t *out) {
    Perm *P = &((Lop *)h)->P;
    out[0] = P->kicks; out[1] = P->folds; out[2] = P->fold_falls; out[3] = P->work;
}

long pfa_lop_best(void *h, int *out) {
    Perm *P = &((Lop *)h)->P;
    memcpy(out, P->best, sizeof(int) * P->n);
    return P->bc;
}

long pfa_lop_slice(void *h, long left) { return perm_slice(&((Lop *)h)->P, left); }

int pfa_lop_fold(void *h, const int *other) { return perm_fold(&((Lop *)h)->P, other); }

int pfa_lop_take(void *h, const int *x, long s) { return perm_take(&((Lop *)h)->P, x, s); }
