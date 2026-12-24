// The hybrid flow shop, makespan: stages 0 .. s - 1 in turn, stage g with mc[g] identical machines. The state is the
// order of the jobs at the first stage; it decodes by list scheduling: at each stage the jobs in order of their arrival
// (the first stage's order, then the previous stage's completions, ties kept in order), each on the machine free first.
// perm.c's insertion kernel runs on it, every position of a job priced by a decode that stops once a bound reaches the
// best price so far; the descent prices a job within a window of its own position. The cost is the makespan times W
// (above any sum of completions) plus the sum of completions. A walk may read the shop backwards (stages in reverse): its
// schedules turned in time are the shop's. pfa_hfs_*(). Below, a tabu search on every stage's machine sequences
// (pfa_hfs_tabu), which reaches schedules no list schedule gives.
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
    if (!perm_fits(P, (long)k * H->s)) return LONG_MAX;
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
    long c = P->cc / H->W;
    if (c >= H->bestC) return;
    H->bestC = c; H->improved++;
    memcpy(H->bseq, P->cur, sizeof(int) * P->n);
}

// a walk: jobs in a random order (shuffle) or by decreasing total time (NEH's), each at its best position, then the
// descent; rev: on the shop read backwards
void *pfa_hfs_new(int nj, int s, const int *p, const int *mc, uint64_t seed, int d, double Tp, int shuffle, int win, int rev,
                  long floor) {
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
    if (P->move) { P->dl = calloc(nj, 1); P->dl_reach = win; }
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
    order_init(P->ord, nj, shuffle ? &P->rng : NULL);
    if (!shuffle) order_rank(P->ord, nj, (OrderKeys){sum});
    free(sum);
    perm_open(P);
    H->bestC = LONG_MAX;
    if (!shuffle) {   // a complete schedule each way, even if insertion cannot finish
        if (!rev) P->end -= (long)nj * s;   // reserve the reverse decode
        order_init(H->bseq, nj, NULL);
        hfs_decode(H, H->bseq, nj, &H->bestC, NULL, NULL);
    }
    if (H->bestC > floor) {
        long c = 0;
        perm_build(P, P->cur, 0, P->ord, nj, &c);
        if (!P->capped) {
            perm_descend(P, P->cur, &c);
            P->cc = P->bc = c;
            memcpy(P->best, P->cur, sizeof(int) * nj);
            hfs_check(H);
            H->improved = 0;
        }
    }
    perm_shut(P);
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
    perm_open(&H->P);
    while (H->P.work < until && !H->P.capped && !perm_late(&H->P)) { perm_slice(&H->P, 1); hfs_check(H); }
    perm_shut(&H->P);
    return H->bestC;
}

int pfa_hfs_fold(void *h, const int *other) {
    Hfs *H = h;
    perm_open(&H->P);
    int r = perm_fold(&H->P, other);
    perm_shut(&H->P);
    hfs_check(H);
    return r;
}

// cur <- x when its makespan s is below the walk's best; returns whether taken
int pfa_hfs_take(void *h, const int *x, long s) {
    Hfs *H = h;
    Perm *P = &H->P;
    if (s >= H->bestC) return 0;
    perm_open(P);
    long c = hfs_cost(P, x, P->n);
    perm_shut(P);
    if (!perm_take(P, x, c)) return 0;
    hfs_check(H);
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

// The schedule's search, beside the order's: the state is every stage's machines' job sequences (each semi-active
// schedule is one), timed by heads (starts) and tails (time from an end to the makespan). Every path from the first
// stage to the last crosses each stage once, so a move within stage g changes only stage g's heads and tails: its
// makespan is the largest head + time + tail over stage g, the completions of stage g - 1 and the tails of stage g + 1
// kept (PR-TS's stage-local evaluation, Zhou et al. 2024, import). A tabu search over the operations on a longest path
// (head + time + tail the makespan): N7 within critical blocks (Zhang et al. 2007, import), insertion on another machine
// of the stage within Mastrolilli and Gambardella's window (import), swaps with an operation of that window (PR-TS's
// swap, import); the best move not tabu, or tabu and below the search's best, ties at random; tabu: placing an
// operation back at a place (machine, predecessor) it left within `tenure` iterations. After `stall` iterations without
// a new best the search goes back to its best and makes `kick` random insertions within a stage.
#define HTS_RING 4
typedef struct {
    int n, s, *mcg, *off, *arr, *mach, *pos, *r, *q, *hb, *ba, *bo, *A, *B, *tk, *tp, *pm, *sm;
    const int *p;
    long *tu, *top, it, work;
    int cmax, co, cv;   // co: the operation whose removal value cv is held (-1: none)
    uint64_t rng;
} Hts;

// heads, tails, each stage's three largest machine maxima of head + time + tail (top: value * 2^20 + machine), makespan
static void hts_eval(Hts *T) {
    int n = T->n, s = T->s;
    const int *p = T->p;
    for (int g = 0; g < s; g++)
        for (int k = 0; k < T->mcg[g]; k++) {
            int t = 0, a = T->off[g * (n + 1) + k], b = T->off[g * (n + 1) + k + 1];
            for (int i = a; i < b; i++) {
                int o = T->arr[g * n + i] * s + g, c = g ? T->r[o - 1] + p[o - 1] : 0;
                T->mach[o] = k; T->pos[o] = i - a;
                T->r[o] = t > c ? t : c; t = T->r[o] + p[o];
            }
        }
    T->cmax = 0;
    for (int g = s - 1; g >= 0; g--) {
        long *tp = T->top + 3 * g;
        tp[0] = tp[1] = tp[2] = -1;
        for (int k = 0; k < T->mcg[g]; k++) {
            int t = 0, a = T->off[g * (n + 1) + k], b = T->off[g * (n + 1) + k + 1], mx = 0;
            for (int i = b - 1; i >= a; i--) {   // tails; sm: the largest head + time + tail from here to the end
                int o = T->arr[g * n + i] * s + g, c = g < s - 1 ? T->q[o + 1] + p[o + 1] : 0;
                T->q[o] = t > c ? t : c; t = T->q[o] + p[o];
                if (T->r[o] + p[o] + T->q[o] > mx) mx = T->r[o] + p[o] + T->q[o];
                T->sm[o] = mx;
            }
            for (int i = a, x = 0; i < b; i++) {   // pm: from the start to here
                int o = T->arr[g * n + i] * s + g, v = T->r[o] + p[o] + T->q[o];
                if (v > x) x = v;
                T->pm[o] = x;
            }
            long v = ((long)mx << 20) | k;
            if (v > tp[0]) { tp[2] = tp[1]; tp[1] = tp[0]; tp[0] = v; }
            else if (v > tp[1]) { tp[2] = tp[1]; tp[1] = v; }
            else if (v > tp[2]) tp[2] = v;
        }
    }
    for (int j = 0; j < n; j++) { int o = j * s + s - 1; if (T->r[o] + p[o] > T->cmax) T->cmax = T->r[o] + p[o]; }
    T->work += 3L * n * s;
    T->co = -1;
}

// the largest head + time + tail over stage g's machines other than k1 and k2
static inline int hts_rest(const Hts *T, int g, int k1, int k2) {
    for (int a = 0; a < 3; a++) {
        long v = T->top[3 * g + a];
        if (v < 0) return 0;
        int k = (int)(v & 0xfffff);
        if (k != k1 && k != k2) return (int)(v >> 20);
    }
    return 0;
}

// the longest path through the machine sequence sq[0 .. L) of stage g
static int hts_seq(Hts *T, int g, const int *sq, int L) {
    int s = T->s, t = 0, best = 0;
    const int *p = T->p;
    for (int i = 0; i < L; i++) {
        int o = sq[i] * s + g, c = g ? T->r[o - 1] + p[o - 1] : 0;
        T->hb[i] = t > c ? t : c; t = T->hb[i] + p[o];
    }
    t = 0;
    for (int i = L - 1; i >= 0; i--) {
        int o = sq[i] * s + g, c = g < s - 1 ? T->q[o + 1] + p[o + 1] : 0, qq = t > c ? t : c;
        if (T->hb[i] + p[o] + qq > best) best = T->hb[i] + p[o] + qq;
        t = qq + p[o];
    }
    T->work += 2 * L;
    return best;
}

// the longest path through machine sequence sq[0 .. L) of stage g after v is put between sq[b - 1] and sq[b]: the heads
// before b and the tails from b on are kept, the shift propagated until it is absorbed (the rest read from pm, sm)
static int hts_ins(Hts *T, int g, const int *sq, int L, int v, int b) {
    int s = T->s, o = v * s + g;
    const int *p = T->p;
    int rv = g ? T->r[o - 1] + p[o - 1] : 0, qv = g < s - 1 ? T->q[o + 1] + p[o + 1] : 0;
    if (b > 0) { int x = sq[b - 1] * s + g; if (T->r[x] + p[x] > rv) rv = T->r[x] + p[x]; }
    if (b < L) { int x = sq[b] * s + g; if (T->q[x] + p[x] > qv) qv = T->q[x] + p[x]; }
    int val = rv + p[o] + qv, t = rv + p[o], i;
    for (i = b; i < L; i++) {
        int x = sq[i] * s + g, c = g ? T->r[x - 1] + p[x - 1] : 0, h = t > c ? t : c;
        if (h == T->r[x]) { if (T->sm[x] > val) val = T->sm[x]; break; }
        if (h + p[x] + T->q[x] > val) val = h + p[x] + T->q[x];
        t = h + p[x];
    }
    T->work += i - b + 1;
    t = qv + p[o];
    for (i = b - 1; i >= 0; i--) {
        int x = sq[i] * s + g, c = g < s - 1 ? T->q[x + 1] + p[x + 1] : 0, u = t > c ? t : c;
        if (u == T->q[x]) { if (T->pm[x] > val) val = T->pm[x]; break; }
        if (T->r[x] + p[x] + u > val) val = T->r[x] + p[x] + u;
        t = u + p[x];
    }
    T->work += b - i;
    return val;
}

// the longest path through machine sequence sq[0 .. L) of stage g with sq[i1] taken out (kept as above)
static int hts_out(Hts *T, int g, const int *sq, int L, int i1) {
    int s = T->s, val = 0, i;
    const int *p = T->p;
    int t = 0;
    if (i1 > 0) { int x = sq[i1 - 1] * s + g; t = T->r[x] + p[x]; }
    for (i = i1 + 1; i < L; i++) {
        int x = sq[i] * s + g, c = g ? T->r[x - 1] + p[x - 1] : 0, h = t > c ? t : c;
        if (h == T->r[x]) { if (T->sm[x] > val) val = T->sm[x]; break; }
        if (h + p[x] + T->q[x] > val) val = h + p[x] + T->q[x];
        t = h + p[x];
    }
    T->work += i - i1;
    t = 0;
    if (i1 < L - 1) { int x = sq[i1 + 1] * s + g; t = T->q[x] + p[x]; }
    for (i = i1 - 1; i >= 0; i--) {
        int x = sq[i] * s + g, c = g < s - 1 ? T->q[x + 1] + p[x + 1] : 0, u = t > c ? t : c;
        if (u == T->q[x]) { if (T->pm[x] > val) val = T->pm[x]; break; }
        if (T->r[x] + p[x] + u > val) val = T->r[x] + p[x] + u;
        t = u + p[x];
    }
    T->work += i1 - i;
    return val;
}

static inline int hts_tabu(const Hts *T, int o, int k, int pred) {
    for (int a = 0; a < HTS_RING; a++)
        if (T->tu[o * HTS_RING + a] > T->it && T->tk[o * HTS_RING + a] == k && T->tp[o * HTS_RING + a] == pred) return 1;
    return 0;
}

static inline void hts_forbid(Hts *T, int o, int k, int pred, int tenure) {
    int a = 0;
    for (int b = 1; b < HTS_RING; b++) if (T->tu[o * HTS_RING + b] < T->tu[o * HTS_RING + a]) a = b;
    T->tk[o * HTS_RING + a] = k; T->tp[o * HTS_RING + a] = pred; T->tu[o * HTS_RING + a] = T->it + tenure;
}

typedef struct { int type, g, v, k2, b, w; } HtsMove;   // type 0: v to index b of machine k2 (v left out); 1: swap v, w

// the move's makespan; the moved operations' new predecessors into pv, pw
static int hts_value(Hts *T, const HtsMove *m, int *pv, int *pw) {
    int n = T->n, s = T->s, g = m->g, o = m->v * s + g, k1 = T->mach[o], i1 = T->pos[o];
    const int *s1 = T->arr + g * n + T->off[g * (n + 1) + k1], *s2 = T->arr + g * n + T->off[g * (n + 1) + m->k2];
    const int *of = T->off + g * (n + 1);
    int L1 = of[k1 + 1] - of[k1], L2 = of[m->k2 + 1] - of[m->k2];
    int rest = hts_rest(T, g, k1, m->k2), v1, v2;
    if (m->type == 1) {
        int i2 = T->pos[m->w * s + g];
        memcpy(T->A, s1, sizeof(int) * L1); T->A[i1] = m->w;
        memcpy(T->B, s2, sizeof(int) * L2); T->B[i2] = m->v;
        *pv = i2 ? s2[i2 - 1] : -1; *pw = i1 ? s1[i1 - 1] : -1;
        v1 = hts_seq(T, g, T->A, L1); v2 = hts_seq(T, g, T->B, L2);
    } else if (m->k2 == k1) {
        int L = 0;
        for (int i = 0; i < L1; i++) {
            if (i == i1) continue;
            if (L == m->b) T->A[L++] = m->v;
            T->A[L++] = s1[i];
        }
        if (L < L1) T->A[L++] = m->v;
        *pv = m->b ? T->A[m->b - 1] : -1;
        v1 = hts_seq(T, g, T->A, L1); v2 = 0;
    } else {   // to another machine: the removal's value held per operation, the insertion's propagated
        if (T->co != o) { T->co = o; T->cv = hts_out(T, g, s1, L1, i1); }
        *pv = m->b ? s2[m->b - 1] : -1;
        v1 = T->cv; v2 = hts_ins(T, g, s2, L2, m->v, m->b);
    }
    if (v2 > v1) v1 = v2;
    return rest > v1 ? rest : v1;
}

static void hts_apply(Hts *T, const HtsMove *m, int tenure) {
    int n = T->n, s = T->s, g = m->g, o = m->v * s + g, k1 = T->mach[o], i1 = T->pos[o];
    int *off = T->off + g * (n + 1), *a = T->arr + g * n;
    hts_forbid(T, o, k1, i1 ? a[off[k1] + i1 - 1] : -1, tenure);
    if (m->type == 1) {
        int ow = m->w * s + g, i2 = T->pos[ow];
        hts_forbid(T, ow, m->k2, i2 ? a[off[m->k2] + i2 - 1] : -1, tenure);
        a[off[k1] + i1] = m->w; a[off[m->k2] + i2] = m->v;
    } else {
        int at = off[k1] + i1;
        memmove(a + at, a + at + 1, sizeof(int) * (n - 1 - at));
        for (int k = k1 + 1; k <= T->mcg[g]; k++) off[k]--;
        int to = off[m->k2] + m->b;
        memmove(a + to + 1, a + to, sizeof(int) * (n - 1 - to));
        a[to] = m->v;
        for (int k = m->k2 + 1; k <= T->mcg[g]; k++) off[k]++;
    }
    hts_eval(T);
}

typedef struct { int k, st, e, j; } HtsOp;
static int hts_cmp(const void *x, const void *y) {
    const HtsOp *a = x, *b = y;
    if (a->k != b->k) return a->k < b->k ? -1 : 1;
    if (a->st != b->st) return a->st < b->st ? -1 : 1;
    if (a->e != b->e) return a->e < b->e ? -1 : 1;
    return a->j < b->j ? -1 : a->j > b->j;
}

// the tabu search from the schedule st, ma (nj x s: starts, machines) until *work (budget in, spent out, operations
// timed), perm.c's deadline or a makespan at `floor`; the best schedule found back into st and ma; returns its makespan
long pfa_hfs_tabu(int nj, int s, const int *p, const int *mc, int *st, int *ma, int64_t *work, uint64_t seed, int tenure, int stall,
                  int kick, long floor) {
    Hts T = {0};
    int n = nj;
    T.n = n; T.s = s; T.p = p; T.rng = seed * 2 + 1;
    T.mcg = malloc(sizeof(int) * s); T.off = calloc((size_t)s * (n + 1), sizeof(int)); T.arr = malloc(sizeof(int) * n * s);
    T.mach = malloc(sizeof(int) * n * s); T.pos = malloc(sizeof(int) * n * s); T.r = malloc(sizeof(int) * n * s);
    T.q = malloc(sizeof(int) * n * s); T.hb = malloc(sizeof(int) * (n + 1)); T.A = malloc(sizeof(int) * (n + 1));
    T.B = malloc(sizeof(int) * (n + 1)); T.ba = malloc(sizeof(int) * n * s); T.bo = malloc(sizeof(int) * s * (n + 1));
    T.tk = malloc(sizeof(int) * n * s * HTS_RING); T.tp = malloc(sizeof(int) * n * s * HTS_RING);
    T.tu = calloc((size_t)n * s * HTS_RING, sizeof(long)); T.top = malloc(sizeof(long) * 3 * s);
    T.pm = malloc(sizeof(int) * n * s); T.sm = malloc(sizeof(int) * n * s);
    HtsOp *ops = malloc(sizeof(HtsOp) * n);
    for (int g = 0; g < s; g++) {   // the machine sequences: by machine, start, end (a zero time first)
        T.mcg[g] = mc[g] < n ? mc[g] : n;
        for (int j = 0; j < n; j++) {
            int k = ma[(long)j * s + g];
            ops[j] = (HtsOp){k < T.mcg[g] ? k : T.mcg[g] - 1, st[(long)j * s + g], st[(long)j * s + g] + p[(long)j * s + g], j};
        }
        qsort(ops, n, sizeof(HtsOp), hts_cmp);
        for (int i = 0; i < n; i++) { T.arr[g * n + i] = ops[i].j; T.off[g * (n + 1) + ops[i].k + 1]++; }
        for (int k = 0; k < T.mcg[g]; k++) T.off[g * (n + 1) + k + 1] += T.off[g * (n + 1) + k];
    }
    free(ops);
    for (long a = 0; a < (long)n * s * HTS_RING; a++) T.tk[a] = -1;
    hts_eval(&T);
    int best = T.cmax, since = 0;
    memcpy(T.ba, T.arr, sizeof(int) * n * s); memcpy(T.bo, T.off, sizeof(int) * s * (n + 1));
    long eval = T.work, until = *work - eval, tick = T.work + 65536;   // reserve the final evaluation
    long scan = until - eval - (2L * n + 3);   // one more price on two sequences and the chosen move
    int late = 0;
    while (!late && T.work <= scan && best > floor) {
        HtsMove pick = {0}, m;
        int bv = 0x7fffffff, cnt = 0;
        for (int g = 0; g < s && !late; g++) {
            int *off = T.off + g * (n + 1), *a = T.arr + g * n;
            for (int k = 0; k < T.mcg[g]; k++) {   // N7 on the critical blocks of machine k
                int i = off[k], e;
                while (i < off[k + 1]) {
                    int o = a[i] * s + g;
                    if (T.r[o] + p[o] + T.q[o] != T.cmax) { i++; continue; }
                    for (e = i; e + 1 < off[k + 1]; e++) {
                        int x = a[e] * s + g, y = a[e + 1] * s + g;
                        if (T.r[y] + p[y] + T.q[y] != T.cmax || T.r[y] != T.r[x] + p[x]) break;
                    }
                    int len = e - i + 1, b0 = i - off[k];
                    for (int c = 0; len >= 2 && c < 4 * len; c++) {
                        // kind 0: an inner one to the front; 1: to the end; 2: the first after u; 3: the last before u
                        int u = c / 4, kind = c % 4;
                        if (kind == 0 && (u == 0 || u == len - 1)) continue;
                        if (kind == 1 && (u == 0 || u == len - 1)) continue;
                        if (kind == 2 && u == 0) continue;
                        if (kind == 3 && u == len - 1) continue;
                        m = (HtsMove){0, g, kind == 2 ? a[i] : kind == 3 ? a[e] : a[i + u], k,
                                      kind == 0 ? b0 : kind == 1 ? b0 + len - 1 : b0 + u, -1};
                        if (T.work > scan) goto select_move;
                        int pv, pw, val = hts_value(&T, &m, &pv, &pw);
                        if (hts_tabu(&T, m.v * s + g, k, pv) && val >= best) continue;
                        if (val < bv) { bv = val; cnt = 1; pick = m; }
                        else if (val == bv && rng_below(&T.rng, ++cnt) == 0) pick = m;
                    }
                    i = e + 1;
                }
            }
            for (int v = 0; v < n && T.mcg[g] > 1; v++) {   // each critical operation to the other machines: insertions, swaps
                int o = v * s + g;
                if (T.r[o] + p[o] + T.q[o] != T.cmax) continue;
                int k1 = T.mach[o], rin = g ? T.r[o - 1] + p[o - 1] : 0, qo = g < s - 1 ? T.q[o + 1] + p[o + 1] : 0;
                for (int k2 = 0; k2 < T.mcg[g]; k2++) {
                    if (k2 == k1) continue;
                    const int *sq = a + off[k2];
                    int L = off[k2 + 1] - off[k2], blo = 0, bhi = 0;
                    while (blo < L && T.r[sq[blo] * s + g] + p[sq[blo] * s + g] <= rin) blo++;
                    while (bhi < L && p[sq[bhi] * s + g] + T.q[sq[bhi] * s + g] > qo) bhi++;
                    int lo = blo < bhi ? blo : bhi, hi = blo < bhi ? bhi : blo;
                    for (int c = lo; c <= hi + 1; c++) {   // insertions at lo .. hi, swaps with the ones at lo - 1 .. hi
                        for (int t = 0; t < 2; t++) {
                            int wi = c - 1;
                            if ((t == 0 && c > hi) || (t == 1 && (wi < 0 || wi >= L))) continue;
                            m = t == 0 ? (HtsMove){0, g, v, k2, c, -1} : (HtsMove){1, g, v, k2, -1, sq[wi]};
                            if (T.work > scan) goto select_move;
                            int pv, pw, val = hts_value(&T, &m, &pv, &pw);
                            if (val >= best && (hts_tabu(&T, o, k2, pv) || (t == 1 && hts_tabu(&T, sq[wi] * s + g, k1, pw))))
                                continue;
                            if (val < bv) { bv = val; cnt = 1; pick = m; }
                            else if (val == bv && rng_below(&T.rng, ++cnt) == 0) pick = m;
                        }
                    }
                }
                if (perm_cpu_end > 0.0 && T.work >= tick) {
                    tick = T.work + 65536; late = cpu_now() >= perm_cpu_end;
                    if (late) break;
                }
            }
        }
select_move:
        if (late || !cnt) break;
        hts_apply(&T, &pick, tenure);
        T.it++;
        if (T.cmax < best) {
            best = T.cmax; since = 0;
            memcpy(T.ba, T.arr, sizeof(int) * n * s); memcpy(T.bo, T.off, sizeof(int) * s * (n + 1));
        } else if (++since >= stall) {   // back to the best, then `kick` random insertions within a stage
            if (T.work + (kick + 1) * eval > until) break;
            since = 0;
            memcpy(T.arr, T.ba, sizeof(int) * n * s); memcpy(T.off, T.bo, sizeof(int) * s * (n + 1));
            hts_eval(&T);
            for (int a = 0; a < kick; a++) {
                int g = rng_below(&T.rng, s), v = rng_below(&T.rng, n), k1 = T.mach[v * s + g], k2 = rng_below(&T.rng, T.mcg[g]);
                int L = T.off[g * (n + 1) + k2 + 1] - T.off[g * (n + 1) + k2] - (k2 == k1);
                m = (HtsMove){0, g, v, k2, rng_below(&T.rng, L + 1), -1};
                hts_apply(&T, &m, 0);
            }
        }
        if (perm_cpu_end > 0.0 && T.work >= tick) { tick = T.work + 65536; late = cpu_now() >= perm_cpu_end; }
    }
    memcpy(T.arr, T.ba, sizeof(int) * n * s); memcpy(T.off, T.bo, sizeof(int) * s * (n + 1));
    hts_eval(&T);
    *work = T.work;
    for (int j = 0; j < n; j++)
        for (int g = 0; g < s; g++) { st[(long)j * s + g] = T.r[j * s + g]; ma[(long)j * s + g] = T.mach[j * s + g]; }
    free(T.mcg); free(T.off); free(T.arr); free(T.mach); free(T.pos); free(T.r); free(T.q); free(T.hb); free(T.A); free(T.B);
    free(T.ba); free(T.bo); free(T.tk); free(T.tp); free(T.tu); free(T.top); free(T.pm); free(T.sm);
    return best;
}
