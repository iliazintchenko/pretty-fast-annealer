// Unrelated parallel machines with sequence-dependent setup times, makespan (Rm|sij|Cmax). The state is one sequence of
// the n jobs and m - 1 fixed separators (items n .. n + m - 2, in order): machine i runs the jobs between separators
// i - 1 and i. perm.c's insertion kernel runs on it, so insertion within and between machines is one move: a job's every
// position is priced in O(1) each from the machine loads (its processing time and the setups it adds and removes). A
// second neighbourhood exchanges a job of a machine at the bottleneck with a job of another machine.
// The cost is bottleneck-aware: in the decision form (PMS form 1), as p-center's decision versions and bin packing's
// overflow, the target is one below the best makespan found and the cost is the load over the target summed over the
// machines (times W, which exceeds any sum of loads) plus the sum of loads; a state at zero overflow is a new best and
// the target drops below it. Form 0 is lexicographic: the makespan times W plus the sum of loads. pfa_pms_*().
#include <stdlib.h>
#include <string.h>
#include "perm.c"

typedef struct {
    Perm P;                  // first: a Perm * is a Pms *
    int nj, m, form, lex;    // jobs, machines; lex: the cost read lexicographically (a start, or form 0)
    const int *p, *s, *s0;   // p[i n + j]; s[(i n + a) n + b] after a; s0[i n + b] first on machine i
    long W, T;               // the overflow's weight; the target
    long *L;                 // m loads
    int *mach, *bseq;        // per position its machine; the best sequence
    long bestC;              // the best makespan
    long improved;
} Pms;

// the setup on machine i from a to b (a < 0: b first; b < 0: none)
static inline long pms_set(const Pms *M, int i, int a, int b) {
    return b < 0 ? 0 : a < 0 ? M->s0[(long)i * M->nj + b] : M->s[((long)i * M->nj + a) * M->nj + b];
}

// the loads of seq[0 .. k) into M->L, each position's machine into M->mach
static void pms_loads(Pms *M, const int *seq, int k) {
    int nj = M->nj, i = 0, prev = -1;
    memset(M->L, 0, sizeof(long) * M->m);
    for (int t = 0; t < k; t++) {
        int x = seq[t];
        M->mach[t] = i;
        if (x >= nj) { i++; prev = -1; continue; }
        M->L[i] += M->p[(long)i * nj + x] + pms_set(M, i, prev, x);
        prev = x;
    }
    M->P.work += k;
}

static long pms_eval(Pms *M) {   // the cost of the loads M->L
    long sum = 0, mx = 0, ex = 0;
    for (int i = 0; i < M->m; i++) { sum += M->L[i]; if (M->L[i] > mx) mx = M->L[i]; if (M->L[i] > M->T) ex += M->L[i] - M->T; }
    return (M->lex ? mx : ex) * M->W + sum;
}

static long pms_cost(Perm *P, const int *seq, int k) {
    Pms *M = (Pms *)P;
    pms_loads(M, seq, k);
    return pms_eval(M);
}

static void pms_top(const long *L, int m, int skip, long *t1, int *a1, long *t2) {   // the two largest loads but skip
    *t1 = *t2 = 0; *a1 = -1;
    for (int i = 0; i < m; i++) {
        if (i == skip) continue;
        if (L[i] > *t1) { *t2 = *t1; *t1 = L[i]; *a1 = i; } else if (L[i] > *t2) *t2 = L[i];
    }
}

// the cost change when machine i's load moves by d (and, in form lex, the largest other load is o)
static inline long pms_delta(Pms *M, int i, long d, long o) {
    long l = M->L[i], v = l + d;
    if (M->lex) {
        long a = l > o ? l : o, b = v > o ? v : o;
        return (b - a) * M->W + d;
    }
    long ea = l > M->T ? l - M->T : 0, eb = v > M->T ? v - M->T : 0;
    return (eb - ea) * M->W + d;
}

static int pms_pos(Perm *P, const int *seq, int k, int x, long base, long *val) {
    Pms *M = (Pms *)P;
    int nj = M->nj;
    (void)base;
    pms_loads(M, seq, k);
    long c0 = pms_eval(M), t1, t2, bd = 0;
    int a1, bp = -1;
    pms_top(M->L, M->m, -1, &t1, &a1, &t2);
    for (int pos = 0; pos <= k; pos++) {
        int i = pos < k ? M->mach[pos] : M->m - 1;
        int a = pos > 0 && seq[pos - 1] < nj ? seq[pos - 1] : -1, b = pos < k && seq[pos] < nj ? seq[pos] : -1;
        long d = M->p[(long)i * nj + x] + pms_set(M, i, a, x) + pms_set(M, i, x, b) - pms_set(M, i, a, b);
        long dc = pms_delta(M, i, d, i == a1 ? t2 : t1);
        if (bp < 0 || dc < bd) { bd = dc; bp = pos; }
    }
    P->work += 2L * (k + 1);
    *val = c0 + bd;
    return bp;
}

static long pms_out(Perm *P, const int *seq, int k, int at, long base) {
    Pms *M = (Pms *)P;
    (void)base;
    pms_loads(M, seq, k);
    int nj = M->nj, i = M->mach[at], x = seq[at];
    int a = at > 0 && seq[at - 1] < nj ? seq[at - 1] : -1, b = at + 1 < k && seq[at + 1] < nj ? seq[at + 1] : -1;
    M->L[i] -= M->p[(long)i * nj + x] + pms_set(M, i, a, x) + pms_set(M, i, x, b) - pms_set(M, i, a, b);
    return pms_eval(M);
}

// the exchange of a job on a machine at the bottleneck (over the target; at the makespan in form lex) with a job of
// another machine, the best over all such pairs; applied when it lowers the cost
static int pms_swap(Perm *P, int *seq, long *c) {
    Pms *M = (Pms *)P;
    int n = P->n, nj = M->nj, m = M->m;
    pms_loads(M, seq, n);
    long top[3] = {0, 0, 0};   // the three largest loads and their machines
    int at[3] = {-1, -1, -1};
    for (int i = 0; i < m; i++) {
        long l = M->L[i];
        for (int r = 0; r < 3; r++) if (at[r] < 0 || l > top[r]) {
            for (int q = 2; q > r; q--) { top[q] = top[q - 1]; at[q] = at[q - 1]; }
            top[r] = l; at[r] = i; break;
        }
    }
    long mx = top[0], bd = 0;
    int ba = -1, bb = -1;
    for (int u = 0; u < n; u++) {
        int xa = seq[u], i = M->mach[u];
        if (xa >= nj || (M->lex ? M->L[i] < mx : M->L[i] <= M->T)) continue;
        int pa = u > 0 && seq[u - 1] < nj ? seq[u - 1] : -1, na = u + 1 < n && seq[u + 1] < nj ? seq[u + 1] : -1;
        long outa = M->p[(long)i * nj + xa] + pms_set(M, i, pa, xa) + pms_set(M, i, xa, na);
        for (int v = 0; v < n; v++) {
            int xb = seq[v], k = M->mach[v];
            if (xb >= nj || k == i) continue;
            int pb = v > 0 && seq[v - 1] < nj ? seq[v - 1] : -1, nb = v + 1 < n && seq[v + 1] < nj ? seq[v + 1] : -1;
            long di = M->p[(long)i * nj + xb] + pms_set(M, i, pa, xb) + pms_set(M, i, xb, na) - outa, dc;
            long dk = M->p[(long)k * nj + xa] + pms_set(M, k, pb, xa) + pms_set(M, k, xa, nb)
                    - M->p[(long)k * nj + xb] - pms_set(M, k, pb, xb) - pms_set(M, k, xb, nb);
            if (M->lex) {
                long o = 0;
                for (int r = 0; r < 3; r++) if (at[r] >= 0 && at[r] != i && at[r] != k) { o = top[r]; break; }
                long a = mx, vi = M->L[i] + di, vk = M->L[k] + dk, b = vi > vk ? vi : vk;
                if (o > b) b = o;
                dc = (b - a) * M->W + di + dk;
            } else {
                dc = pms_delta(M, i, di, 0) + pms_delta(M, k, dk, 0);
            }
            if (dc < bd) { bd = dc; ba = u; bb = v; }
        }
        P->work += n;
    }
    if (ba < 0) return 0;
    int t = seq[ba]; seq[ba] = seq[bb]; seq[bb] = t;
    *c += bd;
    return 1;
}

// the kick's pick: with probability one half a job of a machine at the bottleneck (over the target; at the makespan in
// form lex), else any position
static int pms_pick(Perm *P, const int *seq, int k) {
    Pms *M = (Pms *)P;
    if (rng_below(&P->rng, 2)) return rng_below(&P->rng, k);
    pms_loads(M, seq, k);
    long mx = 0;
    for (int i = 0; i < M->m; i++) if (M->L[i] > mx) mx = M->L[i];
    int c = 0, at = rng_below(&P->rng, k);
    for (int t = 0; t < k; t++) {   // a uniform draw among the bottleneck's jobs, by reservoir
        if (seq[t] >= M->nj || (M->lex ? M->L[M->mach[t]] < mx : M->L[M->mach[t]] <= M->T)) continue;
        if (rng_below(&P->rng, ++c) == 0) at = t;
    }
    return at;
}

// the makespan of seq (whole)
static long pms_span(Pms *M, const int *seq) {
    pms_loads(M, seq, M->P.n);
    long mx = 0;
    for (int i = 0; i < M->m; i++) if (M->L[i] > mx) mx = M->L[i];
    return mx;
}

// after a step: a current makespan below the best is recorded; in the decision form the target drops below it and the
// costs of cur and best are read again
static void pms_check(Pms *M) {
    Perm *P = &M->P;
    long c = pms_span(M, P->cur);
    if (c >= M->bestC) return;
    M->bestC = c; M->improved++;
    memcpy(M->bseq, P->cur, sizeof(int) * P->n);
    if (M->form == 1) {
        M->T = c - 1;
        P->cc = pms_cost(P, P->cur, P->n);
        P->bc = pms_cost(P, P->best, P->n);
        if (P->cc < P->bc) { P->bc = P->cc; memcpy(P->best, P->cur, sizeof(int) * P->n); }
    }
}

// a walk: jobs in a random order (shuffle) or by decreasing least processing time, each at its best position (read
// lexicographically), then the descent; then the walk's form
void *pfa_pms_new(int nj, int m, const int *p, const int *s, const int *s0, uint64_t seed, int d, double Tp, int form,
                  int shuffle, int swap, int pick) {
    Pms *M = calloc(1, sizeof(Pms));
    Perm *P = &M->P;
    int n = nj + m - 1;
    perm_init(P, n, d < nj ? d : nj - 1, seed);
    P->mov = nj;
    P->pos = pms_pos; P->out = pms_out; P->cost = pms_cost; P->more = swap ? pms_swap : NULL; P->pick = pick ? pms_pick : NULL;
    M->nj = nj; M->m = m; M->p = p; M->s = s; M->s0 = s0; M->form = form; M->lex = 1;
    M->L = malloc(sizeof(long) * m); M->mach = malloc(sizeof(int) * (n + 1)); M->bseq = malloc(sizeof(int) * n);
    long W = 1, sp = 0;
    int *least = malloc(sizeof(int) * nj);
    for (int j = 0; j < nj; j++) {
        int pm = 0, sm = 0, pl = 0x7fffffff;
        for (int i = 0; i < m; i++) {
            int v = p[(long)i * nj + j];
            if (v > pm) pm = v;
            if (v < pl) pl = v;
            if (s0[(long)i * nj + j] > sm) sm = s0[(long)i * nj + j];
            for (int a = 0; a < nj; a++) if (s[((long)i * nj + a) * nj + j] > sm) sm = s[((long)i * nj + a) * nj + j];
        }
        W += pm + sm; sp += pl; least[j] = pl;
    }
    M->W = W; M->T = 0;
    P->T = Tp * (double)W * (double)sp / nj;
    for (int j = 0; j < nj; j++) P->ord[j] = j;
    if (shuffle) {
        rng_shuffle(&P->rng, P->ord, nj);
    } else {
        for (int a = 1; a < nj; a++) {   // insertion sort: decreasing least time, stable
            int x = P->ord[a], b = a;
            while (b > 0 && least[P->ord[b - 1]] < least[x]) { P->ord[b] = P->ord[b - 1]; b--; }
            P->ord[b] = x;
        }
    }
    free(least);
    for (int i = 0; i < m - 1; i++) P->cur[i] = nj + i;
    long c = pms_cost(P, P->cur, m - 1);
    perm_build(P, P->cur, m - 1, P->ord, nj, &c);
    perm_descend(P, P->cur, &c);
    M->bestC = pms_span(M, P->cur);
    memcpy(M->bseq, P->cur, sizeof(int) * n);
    if (form == 1) { M->lex = 0; M->T = M->bestC - 1; c = pms_cost(P, P->cur, n); }
    P->cc = P->bc = c;
    memcpy(P->best, P->cur, sizeof(int) * n);
    return M;
}

void pfa_pms_free(void *h) {
    Pms *M = h;
    free(M->L); free(M->mach); free(M->bseq); perm_release(&M->P);
    free(M);
}

long pfa_pms_work(void *h) { return ((Pms *)h)->P.work; }

// books: kicks, folds, folds that lowered the current, new bests, work
void pfa_pms_books(void *h, int64_t *out) {
    Pms *M = h;
    out[0] = M->P.kicks; out[1] = M->P.folds; out[2] = M->P.fold_falls; out[3] = M->improved; out[4] = M->P.work;
}

// the best sequence (jobs and separators) into out; returns its makespan
long pfa_pms_best(void *h, int *out) {
    Pms *M = h;
    memcpy(out, M->bseq, sizeof(int) * M->P.n);
    return M->bestC;
}

// kicks, each followed by the descent and the acceptance, until `left` more counted work; returns the best makespan
long pfa_pms_slice(void *h, long left) {
    Pms *M = h;
    long until = M->P.work + (left > 0 ? left : 1);
    while (M->P.work < until) { perm_slice(&M->P, 1); pms_check(M); }
    return M->bestC;
}

int pfa_pms_fold(void *h, const int *other) {
    Pms *M = h;
    int r = perm_fold(&M->P, other);
    pms_check(M);
    return r;
}

// cur <- x when its makespan s is below the walk's best; returns whether taken
int pfa_pms_take(void *h, const int *x, long s) {
    Pms *M = h;
    Perm *P = &M->P;
    if (s >= M->bestC) return 0;
    memcpy(P->cur, x, sizeof(int) * P->n);
    P->cc = pms_cost(P, P->cur, P->n);
    pms_check(M);
    if (P->cc < P->bc) { P->bc = P->cc; memcpy(P->best, P->cur, sizeof(int) * P->n); }
    return 1;
}

// the makespan of a sequence of jobs and separators
long pfa_pms_makespan(int nj, int m, const int *p, const int *s, const int *s0, const int *seq) {
    Pms M = {0};
    M.nj = nj; M.m = m; M.p = p; M.s = s; M.s0 = s0; M.P.n = nj + m - 1;
    M.L = malloc(sizeof(long) * m); M.mach = malloc(sizeof(int) * (nj + m));
    long c = pms_span(&M, seq);
    free(M.L); free(M.mach);
    return c;
}
