// The hybrid flow shop, makespan: stages 0 .. s - 1 in turn, stage g with mc[g] identical machines. The state is the
// order of the jobs at the first stage; it decodes by list scheduling: at each stage the jobs in order of their arrival
// (the first stage's order, then the previous stage's completions, ties kept in order), each on the machine free first.
// perm.c's insertion kernel runs on it, every position of a job priced by a decode that stops once a bound reaches the
// best price so far; the descent prices a job within a window of its own position. The cost is the makespan times W
// (above any sum of completions) plus the sum of completions. A walk may read the shop backwards (stages in reverse): its
// schedules turned in time are the shop's. pfa_hfs_*().
#include <stdlib.h>
#include <string.h>
#include "perm.c"

typedef struct {
    Perm P;                  // first: a Perm * is a Hfs *
    int s;                   // stages
    int win;                 // the descent's window (positions each way)
    const int *p, *mc;       // p[j s + g]; mc[g] machines at stage g
    long W;                  // the makespan's weight
    long cut, cuts;          // a decode stops once its bound reaches cut; decodes stopped
    long *tail;              // tail[j s + g]: job j's time after stage g
    int *rp, *rmc;           // a walk on the reversed shop: its own times and machine counts, stages in reverse
    long *rel, *mf;          // per job its arrival at the stage in hand; per machine the time it is free
    int *ord, *ins, *bseq;   // the stage's order; scratch; the best sequence
    long bestC, improved;
} Hfs;

// the list schedule of seq[0 .. k): the makespan into *span, the sum of completions returned; starts and machines into
// st and mach (j s + g) when given
static long hfs_decode(Hfs *H, const int *seq, int k, long *span, int *st, int *mach) {
    int s = H->s, *ord = H->ord;
    long *rel = H->rel, *mf = H->mf;
    memcpy(ord, seq, sizeof(int) * k);
    for (int a = 0; a < k; a++) rel[seq[a]] = 0;
    for (int g = 0; g < s; g++) {
        int m = H->mc[g];
        memset(mf, 0, sizeof(long) * m);
        for (int a = 0; a < k; a++) {
            int j = ord[a], i = 0;
            for (int b = 1; b < m; b++) if (mf[b] < mf[i]) i = b;
            long t = mf[i] > rel[j] ? mf[i] : rel[j];
            if (st) { st[(long)j * s + g] = (int)t; mach[(long)j * s + g] = i; }
            mf[i] = rel[j] = t + H->p[(long)j * s + g];
        }
        H->P.work += k;
        if (g + 1 == s) break;
        for (int a = 1; a < k; a++) {   // insertion sort by arrival, stable
            int x = ord[a], b = a;
            while (b > 0 && rel[ord[b - 1]] > rel[x]) { ord[b] = ord[b - 1]; b--; }
            ord[b] = x;
        }
        if (H->cut < 0x7fffffffffffffffL) {   // every job ends no sooner than its arrival plus its time to go: a bound
            long mx = 0, sum = 0;
            for (int a = 0; a < k; a++) {
                long c = rel[ord[a]] + H->tail[(long)ord[a] * s + g];
                sum += c; if (c > mx) mx = c;
            }
            if (mx * H->W + sum >= H->cut) { H->cuts++; *span = -1; return 0; }
        }
    }
    long mx = 0, sum = 0;
    for (int a = 0; a < k; a++) { long c = rel[seq[a]]; sum += c; if (c > mx) mx = c; }
    *span = mx;
    return sum;
}

// the cost of seq[0 .. k); at or above H->cut (unset: none) a decode may stop early and return H->cut
static long hfs_cost(Perm *P, const int *seq, int k) {
    Hfs *H = (Hfs *)P;
    long mx, sum = hfs_decode(H, seq, k, &mx, NULL, NULL);
    return mx < 0 ? H->cut : mx * H->W + sum;
}

static int hfs_pos(Perm *P, const int *seq, int k, int x, long base, long *val) {
    Hfs *H = (Hfs *)P;
    int *ins = H->ins, bp = 0;
    (void)base;
    if (P->late) {   // past the deadline (perm_build's last item): the end, one decode
        memcpy(ins, seq, sizeof(int) * k); ins[k] = x;
        *val = hfs_cost(P, ins, k + 1);
        return k;
    }
    ins[0] = x; memcpy(ins + 1, seq, sizeof(int) * k);
    long bc = hfs_cost(P, ins, k + 1);
    for (int pos = 1; pos <= k; pos++) {
        ins[pos - 1] = ins[pos]; ins[pos] = x;
        H->cut = bc;
        long c = hfs_cost(P, ins, k + 1);
        if (c < bc) { bc = c; bp = pos; }
    }
    H->cut = 0x7fffffffffffffffL;
    *val = bc;
    return bp;
}

static long hfs_out(Perm *P, const int *seq, int k, int at, long base) {
    Hfs *H = (Hfs *)P;
    (void)base;
    memcpy(H->ins, seq, sizeof(int) * at); memcpy(H->ins + at, seq + at + 1, sizeof(int) * (k - 1 - at));
    return hfs_cost(P, H->ins, k - 1);
}

// the descent's move with a window: seq[at] priced at the positions within win of its own, the best change of cost
// (below 0, else 0) and its position in *to
static long hfs_move(Perm *P, const int *seq, int at, int *to) {
    Hfs *H = (Hfs *)P;
    int n = P->n, x = seq[at], lo = at > H->win ? at - H->win : 0, hi = at + H->win < n - 1 ? at + H->win : n - 1, *ins = H->ins;
    long c0 = hfs_cost(P, seq, n), bc = c0;
    memcpy(ins, seq, sizeof(int) * at); memcpy(ins + at, seq + at + 1, sizeof(int) * (n - 1 - at));
    memmove(ins + lo + 1, ins + lo, sizeof(int) * (n - 1 - lo)); ins[lo] = x;
    *to = at;
    for (int pos = lo; pos <= hi; pos++) {
        if (pos > lo) { ins[pos - 1] = ins[pos]; ins[pos] = x; }
        if (pos == at) continue;
        H->cut = bc;
        long c = hfs_cost(P, ins, n);
        if (c < bc) { bc = c; *to = pos; }
    }
    H->cut = 0x7fffffffffffffffL;
    return bc - c0;
}

// after a step: a current makespan below the best is recorded
static void hfs_check(Hfs *H) {
    Perm *P = &H->P;
    long c;
    hfs_decode(H, P->cur, P->n, &c, NULL, NULL);
    if (c >= H->bestC) return;
    H->bestC = c; H->improved++;
    memcpy(H->bseq, P->cur, sizeof(int) * P->n);
}

// a walk: jobs in a random order (shuffle) or by decreasing total time (NEH's), each at its best position, then the
// descent; rev: on the shop read backwards
void *pfa_hfs_new(int nj, int s, const int *p, const int *mc, uint64_t seed, int d, double Tp, int shuffle, int win, int look, int rev) {
    Hfs *H = calloc(1, sizeof(Hfs));
    if (rev) {   // the shop read backwards: a schedule of it turned in time is one of the shop, of the same makespan
        H->rp = malloc(sizeof(int) * nj * s); H->rmc = malloc(sizeof(int) * s);
        for (int g = 0; g < s; g++) {
            H->rmc[g] = mc[s - 1 - g];
            for (int j = 0; j < nj; j++) H->rp[(long)j * s + g] = p[(long)j * s + s - 1 - g];
        }
        p = H->rp; mc = H->rmc;
    }
    Perm *P = &H->P;
    perm_init(P, nj, d, seed);
    P->pos = hfs_pos; P->out = hfs_out; P->cost = hfs_cost;
    H->win = win; P->move = win > 0 && 2 * win < nj ? hfs_move : NULL;
    if (P->move && look) { P->dl = calloc(nj, 1); P->dl_reach = win; }
    H->s = s; H->p = p; H->mc = mc;
    int mm = 1;
    for (int g = 0; g < s; g++) if (mc[g] > mm) mm = mc[g];
    H->rel = malloc(sizeof(long) * nj); H->mf = malloc(sizeof(long) * mm);
    H->ord = malloc(sizeof(int) * nj); H->ins = malloc(sizeof(int) * (nj + 1)); H->bseq = malloc(sizeof(int) * nj);
    H->cut = 0x7fffffffffffffffL; H->tail = malloc(sizeof(long) * nj * s);
    for (int j = 0; j < nj; j++) for (int g = s - 1, t = 0; g >= 0; t += p[(long)j * s + g], g--) H->tail[(long)j * s + g] = t;
    long tot = 0, *sum = malloc(sizeof(long) * nj);
    for (int j = 0; j < nj; j++) { sum[j] = 0; for (int g = 0; g < s; g++) sum[j] += p[(long)j * s + g]; tot += sum[j]; }
    H->W = (long)nj * tot + 1;
    P->T = Tp * (double)H->W * (double)tot / (10.0 * nj * s);
    for (int j = 0; j < nj; j++) P->ord[j] = j;
    if (shuffle) {
        rng_shuffle(&P->rng, P->ord, nj);
    } else {
        for (int a = 1; a < nj; a++) {   // insertion sort: decreasing total time, stable
            int x = P->ord[a], b = a;
            while (b > 0 && sum[P->ord[b - 1]] < sum[x]) { P->ord[b] = P->ord[b - 1]; b--; }
            P->ord[b] = x;
        }
    }
    free(sum);
    long c = hfs_cost(P, P->cur, 0);
    perm_build(P, P->cur, 0, P->ord, nj, &c);
    if (P->dl) memset(P->dl, 0, nj);
    perm_descend(P, P->cur, &c);
    hfs_decode(H, P->cur, nj, &H->bestC, NULL, NULL);
    memcpy(H->bseq, P->cur, sizeof(int) * nj);
    P->cc = P->bc = c;
    memcpy(P->best, P->cur, sizeof(int) * nj);
    return H;
}

void pfa_hfs_free(void *h) {
    Hfs *H = h;
    free(H->rel); free(H->mf); free(H->ord); free(H->ins); free(H->bseq); free(H->tail); free(H->rp); free(H->rmc);
    perm_release(&H->P);
    free(H);
}

long pfa_hfs_work(void *h) { return ((Hfs *)h)->P.work; }

// books: kicks, folds, folds that lowered the current, new bests, decodes stopped by their bound, work
void pfa_hfs_books(void *h, int64_t *out) {
    Hfs *H = h;
    out[0] = H->P.kicks; out[1] = H->P.folds; out[2] = H->P.fold_falls; out[3] = H->improved; out[4] = H->cuts; out[5] = H->P.work;
}

// the best order into out; returns its makespan
long pfa_hfs_best(void *h, int *out) {
    Hfs *H = h;
    memcpy(out, H->bseq, sizeof(int) * H->P.n);
    return H->bestC;
}

// kicks, each followed by the descent and the acceptance, until `left` more counted work; returns the best makespan
long pfa_hfs_slice(void *h, long left) {
    Hfs *H = h;
    long until = H->P.work + (left > 0 ? left : 1);
    while (H->P.work < until && !perm_late(&H->P)) { perm_slice(&H->P, 1); hfs_check(H); }
    return H->bestC;
}

int pfa_hfs_fold(void *h, const int *other) {
    Hfs *H = h;
    int r = perm_fold(&H->P, other);
    hfs_check(H);
    return r;
}

// cur <- x when its makespan s is below the walk's best; returns whether taken
int pfa_hfs_take(void *h, const int *x, long s) {
    Hfs *H = h;
    Perm *P = &H->P;
    if (s >= H->bestC) return 0;
    memcpy(P->cur, x, sizeof(int) * P->n);
    P->cc = hfs_cost(P, P->cur, P->n);
    hfs_check(H);
    if (P->cc < P->bc) { P->bc = P->cc; memcpy(P->best, P->cur, sizeof(int) * P->n); }
    return 1;
}

// the list schedule of an order: starts and machines into st and mach (nj x s); returns the makespan
long pfa_hfs_schedule(int nj, int s, const int *p, const int *mc, const int *seq, int *st, int *mach) {
    Hfs H = {0};
    int mm = 1;
    for (int g = 0; g < s; g++) if (mc[g] > mm) mm = mc[g];
    H.s = s; H.p = p; H.mc = mc; H.cut = 0x7fffffffffffffffL;
    H.rel = malloc(sizeof(long) * nj); H.mf = malloc(sizeof(long) * mm); H.ord = malloc(sizeof(int) * nj);
    long c;
    hfs_decode(&H, seq, nj, &c, st, mach);
    free(H.rel); free(H.mf); free(H.ord);
    return c;
}
