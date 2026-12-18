// The linear ordering problem as a cost to minimise: the weight a[j][i] of every pair with i before j (the feedback
// arcs of the order). The best position of an item in a partial sequence in O(k) by a running sum (Schiavinotto and
// Stuetzle's insertion): at the front, x costs the sum of a[j][x]; moving it past j changes that by a[x][j] - a[j][x].
// perm.c's insertion kernel (descent, kick, fold) on top; each pricing checks its work against the walk's end
// (perm_fits) first. pfa_lop_*().
#include <stdlib.h>
#include <string.h>
#include "perm.c"

typedef struct {
    Perm P;                  // first: a Perm * is a Lop *
    const int *D, *AT;       // D[x n + y] = a[x][y] - a[y][x]; AT[x n + y] = a[y][x]
    int np, nc;              // the pool's size (0: no pool, the walk), children a generation
    int *pool, *kid;         // np orders (lowest cost first), nc children
    long *pc, *kc;           // their costs
    int held, still;         // orders in the pool; generations with the pool's mean unchanged
    double mean;
    unsigned char *mk, *in;  // the crossover's chosen positions and items
} Lop;

static int lop_pos(Perm *P, const int *seq, int k, int x, long base, long *val) {
    Lop *L = (Lop *)P;
    long n = P->n;
    const int *dx = L->D + x * n, *ax = L->AT + x * n;
    long c0 = 0, c = 0, bc = 0;
    int bp = 0;
    if (!perm_fits(P, 2L * k + 1)) return 0;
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
    if (!perm_fits(P, k)) return base;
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
    if (!perm_fits(P, n)) return 0;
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
    if (!perm_fits(P, j - i)) return 0;
    for (int q = i + 1; q < j; q++) c += dx[seq[q]] - dy[seq[q]];
    P->work += j - i;
    return c + dx[seq[j]];
}

// Sum the ordered pairs directly, for a partial order in the walk or the final permutation.
long pfa_lop_cost(int n, const int *AT, const int *seq, int k) {
    long c = 0;
    for (int i = 0; i < k; i++) {
        const int *ai = AT + (long)seq[i] * n;
        for (int j = i + 1; j < k; j++) c += ai[seq[j]];
    }
    return c;
}

static long lop_cost(Perm *P, const int *seq, int k) {
    long work = (long)k * k / 2 + 1;
    if (!perm_fits(P, work)) return 0;
    P->work += work;
    return pfa_lop_cost(P->n, ((Lop *)P)->AT, seq, k);
}

// MA-LOP's order-based crossover (Schiavinotto and Stuetzle, an import): son = father, then the items at 2 .. n - 2 drawn
// positions (with repeats) put back at those positions in the mother's order
static void lop_ob(Lop *L, const int *mother, const int *father, int *son) {
    Perm *P = &L->P;
    int n = P->n, fk = 2 + rng_below(&P->rng, n - 3);
    memcpy(son, father, sizeof(int) * n);
    memset(L->mk, 0, n); memset(L->in, 0, n);
    for (int r = 0; r < fk; r++) L->mk[rng_below(&P->rng, n)] = 1;
    for (int i = 0; i < n; i++) if (L->mk[i]) L->in[son[i]] = 1;
    for (int i = 0, q = 0; i < n; i++) if (L->mk[i]) { while (!L->in[mother[q]]) q++; son[i] = mother[q++]; }
    P->work += 2L * n;
}

// a random order and its full descent into seq; its cost
static long lop_fresh(Lop *L, int *seq) {
    Perm *P = &L->P;
    int n = P->n;
    for (int j = 0; j < n; j++) seq[j] = j;
    rng_shuffle(&P->rng, seq, n);
    long s = lop_cost(P, seq, n);
    if (P->dl) memset(P->dl, 0, n);
    perm_descend(P, seq, &s);
    return s;
}

// x (cost s) into the pool when it differs from every member and beats the last (or the pool is not full); kept sorted
static void lop_offer(Lop *L, const int *x, long s) {
    int n = L->P.n, k = L->held;
    for (int i = 0; i < k; i++) if (L->pc[i] == s && !memcmp(L->pool + (long)i * n, x, sizeof(int) * n)) return;
    if (k == L->np) { if (s >= L->pc[k - 1]) return; k--; } else L->held++;
    while (k > 0 && L->pc[k - 1] > s) {
        memcpy(L->pool + (long)k * n, L->pool + (long)(k - 1) * n, sizeof(int) * n); L->pc[k] = L->pc[k - 1]; k--;
    }
    memcpy(L->pool + (long)k * n, x, sizeof(int) * n); L->pc[k] = s;
}

// the pool filled with random orders descended, up to np, the deadline, np descents in a row that each ended on a
// member, or a step refused at the walk's end (that order dropped)
static void lop_fill(Lop *L) {
    Perm *P = &L->P;
    for (int miss = 0; L->held < L->np && miss < L->np && !perm_late(P) && !P->capped;) {
        int k = L->held;
        long s = lop_fresh(L, P->tmp);
        if (P->capped) return;
        lop_offer(L, P->tmp, s);
        miss = L->held > k ? 0 : miss + 1;
    }
}

// one generation of MA-LOP's memetic algorithm on the pool: nc children of two distinct members by the order-based
// crossover, each descended; the np lowest distinct of members and children kept; after 30 generations with the same
// mean, all but the lowest replaced by random orders descended. The walk takes the pool's lowest when below its own. A
// child cut by a step refused at the walk's end is dropped.
static void lop_gen(Lop *L) {
    Perm *P = &L->P;
    int n = P->n;
    lop_fill(L);
    if (L->held < 2) return;
    int c = 0;
    for (; c < L->nc && !perm_late(P) && perm_fits(P, 2L * n); c++) {
        int j = rng_below(&P->rng, L->held), k;
        do k = rng_below(&P->rng, L->held); while (k == j);
        int *kid = L->kid + (long)c * n;
        lop_ob(L, L->pool + (long)k * n, L->pool + (long)j * n, kid);
        long s = lop_cost(P, kid, n);
        if (P->dl) memset(P->dl, 0, n);
        perm_descend(P, kid, &s);
        if (P->capped) break;
        L->kc[c] = s;
    }
    for (int i = 0; i < c; i++) lop_offer(L, L->kid + (long)i * n, L->kc[i]);
    double m = 0;
    for (int i = 0; i < L->held; i++) m += L->pc[i];
    m /= L->held;
    if (fabs(m - L->mean) < 1e-6) L->still++; else L->mean = m;
    if (L->still > 30) { L->still = 0; L->held = 1; lop_fill(L); }
    if (L->pc[0] < P->cc) perm_take(P, L->pool, L->pc[0]);
}

// generations until `left` more counted work or the deadline, the walk's best offered to the pool first; the best cost
static long lop_gens(Lop *L, long left) {
    Perm *P = &L->P;
    long until = P->work + (left > 0 ? left : 1);
    lop_offer(L, P->best, P->bc);
    while (P->work < until && !perm_late(P) && !P->capped) lop_gen(L);
    return P->bc;
}

// a walk: the items in order of decreasing sum of a[x][y] - a[y][x] (ties by index), or in a random order when
// shuffle, each put at its best position, then the descent. The kick exchanges d drawn pairs. reach >= 0:
// don't-look bits, a move clearing those within reach positions of its ends. np >= 2 (and n >= 8): the walk's slices
// are generations of a pool of np orders with nc children each, the walk's start its first member.
void *pfa_lop_new(int n, const int *D, const int *AT, uint64_t seed, int d, double Tp, int shuffle, int reach,
                  int np, int nc) {
    Lop *L = calloc(1, sizeof(Lop));
    Perm *P = &L->P;
    perm_init(P, n, d, seed);
    P->pos = lop_pos; P->out = lop_out; P->cost = lop_cost; P->move = lop_move; P->swap = lop_swap;
    L->D = D; L->AT = AT; P->swap_kick = 1;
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
    if (np >= 2 && n >= 8) {
        L->np = np; L->nc = nc;
        L->pool = malloc(sizeof(int) * n * np); L->kid = malloc(sizeof(int) * n * nc);
        L->pc = malloc(sizeof(long) * np); L->kc = malloc(sizeof(long) * nc);
        L->mk = malloc(n); L->in = malloc(n);
        lop_offer(L, P->best, P->bc);
    }
    return L;
}

void pfa_lop_free(void *h) {
    Lop *L = h;
    free(L->pool); free(L->kid); free(L->pc); free(L->kc); free(L->mk); free(L->in);
    perm_release(&L->P);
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

// kicks (with the pool: its generations) until `left` more counted work, no step past the run's end (common.c's cap);
// the best cost
long pfa_lop_slice(void *h, long left) {
    Lop *L = h;
    perm_open(&L->P);
    long b = L->np ? lop_gens(L, left) : perm_slice(&L->P, left);
    perm_shut(&L->P);
    return b;
}

// the pool's size set to np >= 2 orders before its first generation (a walk without a pool unchanged)
void pfa_lop_pool(void *h, int np) {
    Lop *L = h;
    if (!L->np) return;
    L->np = np;
    L->pool = realloc(L->pool, sizeof(int) * L->P.n * np);
    L->pc = realloc(L->pc, sizeof(long) * np);
}

// the pool's generations with x (cost s) offered first, no step past the run's end; the best cost
long pfa_lop_gens(void *h, const int *x, long s, long left) {
    Lop *L = h;
    perm_open(&L->P);
    lop_offer(L, x, s);
    long b = lop_gens(L, left);
    perm_shut(&L->P);
    return b;
}

// the fold of the walk's order with other, no step past the run's end; the items taken out (0: nothing done)
int pfa_lop_fold(void *h, const int *other) {
    Perm *P = &((Lop *)h)->P;
    perm_open(P);
    int r = perm_fold(P, other);
    perm_shut(P);
    return r;
}

int pfa_lop_take(void *h, const int *x, long s) { return perm_take(&((Lop *)h)->P, x, s); }
