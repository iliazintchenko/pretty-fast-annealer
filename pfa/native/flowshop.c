// The permutation flow shop, makespan: Taillard's acceleration (every insertion position of one job in O(k m)) as the
// best position of perm.c's insertion kernel (its descent, destruction-construction kick with acceptance at a constant
// temperature as in Ruiz and Stuetzle's iterated greedy, and fold of two permutations), and NEH's construction.
// Blocking (no buffers: a job leaves a machine only when the next one is free) on the same kernel: heads are departure
// times, D_i = max(D_(i-1) + p_i, a_(i+1)) from the machines' free times a (D_(-1) = a_0); the schedule is max-plus linear
// in a, so the tails are the longest paths from each machine's free time to the end and an insertion's makespan is
// max_i (D_i + tail_i), exact, every position in O(k m). pfa_flow_*().
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "perm.c"

typedef struct {
    Perm P;                  // first: a Perm * is a Flow *
    int m, blocking;
    const int *p;            // p[j m + i]: job j on machine i
    int *e, *q, *d;          // heads (row 0 zeros) and tails (row k zeros) of a partial sequence, (n + 1) m each; scratch
    int *E, *Q, *ts;         // the descent's moves: heads and tails of the whole sequence ts, (n + 1) m each
} Flow;

// a job of times pj after machine free times a (departures under blocking) into d: completions, or departures
static inline void flow_row(int m, int blocking, const int *pj, const int *a, int *d) {
    int t = blocking ? a[0] : 0;
    if (blocking)
        for (int i = 0; i < m; i++) { t += pj[i]; if (i + 1 < m && a[i + 1] > t) t = a[i + 1]; d[i] = t; }
    else
        for (int i = 0; i < m; i++) { t = (t > a[i] ? t : a[i]) + pj[i]; d[i] = t; }
}

// a job of times pj before tails r (from each machine's free time to the end) into q: the tails with the job first
static inline void flow_tail(int m, int blocking, const int *pj, const int *r, int *q) {
    int t = 0;
    if (blocking)
        for (int i = m - 1; i >= 0; i--) {
            t = (i == m - 1 || r[i] > t ? r[i] : t) + pj[i];
            q[i] = i && r[i - 1] > t ? r[i - 1] : t;
        }
    else
        for (int i = m - 1; i >= 0; i--) { t = (t > r[i] ? t : r[i]) + pj[i]; q[i] = t; }
}

// the makespan of seq[0 .. k), O(k m); c is m ints of scratch
static int flow_span(int m, int blocking, const int *p, const int *seq, int k, int *c) {
    memset(c, 0, sizeof(int) * m);
    for (int j = 0; j < k; j++) flow_row(m, blocking, p + (long)seq[j] * m, c, c);
    return m ? c[m - 1] : 0;
}

// Taillard: the best position (0 .. k) of job x in seq[0 .. k), first of the ties; its makespan in *span, the makespan
// with x at position keep in *kept (keep < 0: none)
static int flow_scan(Flow *F, const int *seq, int k, int x, int keep, long *span, long *kept) {
    Perm *P = &F->P;
    int m = F->m, *e = F->e, *q = F->q, b = F->blocking, *d = F->d;
    memset(e, 0, sizeof(int) * m);
    for (int j = 0; j < k; j++) flow_row(m, b, F->p + (long)seq[j] * m, e + (long)j * m, e + (long)(j + 1) * m);
    memset(q + (long)k * m, 0, sizeof(int) * m);
    for (int j = k - 1; j >= 0; j--) flow_tail(m, b, F->p + (long)seq[j] * m, q + (long)(j + 1) * m, q + (long)j * m);
    const int *px = F->p + (long)x * m;
    int bp = 0, bs = 0x7fffffff;
    for (int pos = 0; pos <= k; pos++) {
        const int *tl = q + (long)pos * m;
        int s = 0;
        flow_row(m, b, px, e + (long)pos * m, d);
        for (int i = 0; i < m; i++) if (d[i] + tl[i] > s) s = d[i] + tl[i];
        if (s < bs) { bs = s; bp = pos; }
        if (pos == keep) *kept = s;
    }
    P->work += 3L * (k + 1) * m;
    *span = bs;
    return bp;
}

// the best position recomputes the makespan, base is not read
static int flow_best_pos(Perm *P, const int *seq, int k, int x, long base, long *span) {
    (void)base;
    return flow_scan((Flow *)P, seq, k, x, -1, span, NULL);
}

// the descent's move with don't-look bits: seq[at] to its best position in the whole sequence, the change in makespan.
// The whole sequence's heads and tails are kept while it is unchanged: without seq[at] the heads before it and the tails
// after it are the same, so only the heads after and the tails before are recomputed: 2 n - 1 rows a move, not 3 n
static long flow_move(Perm *P, const int *seq, int at, int *to) {
    Flow *F = (Flow *)P;
    int n = P->n, m = F->m, b = F->blocking, x = seq[at], *E = F->E, *Q = F->Q, *e = F->e, *q = F->q, *d = F->d;
    const int *p = F->p;
    if (memcmp(F->ts, seq, sizeof(int) * n)) {
        memset(E, 0, sizeof(int) * m);
        for (int j = 0; j < n; j++) flow_row(m, b, p + (long)seq[j] * m, E + (long)j * m, E + (long)(j + 1) * m);
        memset(Q + (long)n * m, 0, sizeof(int) * m);
        for (int j = n - 1; j >= 0; j--) flow_tail(m, b, p + (long)seq[j] * m, Q + (long)(j + 1) * m, Q + (long)j * m);
        memcpy(F->ts, seq, sizeof(int) * n);
        P->work += 2L * n * m;
    }
    // without seq[at]: head row j is E's for j <= at, else e's; tail row j is Q's row j + 1 for j >= at, else q's
    for (int j = at + 1; j < n; j++)
        flow_row(m, b, p + (long)seq[j] * m, j - 1 == at ? E + (long)at * m : e + (long)(j - 1) * m, e + (long)j * m);
    for (int j = at - 1; j >= 0; j--)
        flow_tail(m, b, p + (long)seq[j] * m, j + 1 == at ? Q + (long)(at + 1) * m : q + (long)(j + 1) * m, q + (long)j * m);
    const int *px = p + (long)x * m;
    int bp = 0, bs = 0x7fffffff, now = 0;
    for (int pos = 0; pos < n; pos++) {
        const int *hd = pos <= at ? E + (long)pos * m : e + (long)pos * m, *tl = pos >= at ? Q + (long)(pos + 1) * m : q + (long)pos * m;
        int s = 0;
        flow_row(m, b, px, hd, d);
        for (int i = 0; i < m; i++) if (d[i] + tl[i] > s) s = d[i] + tl[i];
        if (s < bs) { bs = s; bp = pos; }
        if (pos == at) now = s;
    }
    P->work += (2L * n - 1) * m;
    *to = bp;
    return bs < now ? (long)bs - now : 0;
}

// the best position recomputes the makespan: a partial sequence's cost is not kept
static long flow_out(Perm *P, const int *seq, int k, int at, long base) { (void)P; (void)seq; (void)k; (void)at; return base; }
static long flow_cost(Perm *P, const int *seq, int k) { (void)P; (void)seq; (void)k; return 0; }

// NEH: jobs by decreasing total time (ties by index), each put at its best position; then the descent. reach > 0: the
// descent by moves with don't-look bits, a move clearing the bits within reach positions of its ends
void *pfa_flow_new(int n, int m, const int *p, uint64_t seed, int d, double Tp, int blocking, int reach) {
    Flow *F = calloc(1, sizeof(Flow));
    Perm *P = &F->P;
    perm_init(P, n, d, seed);
    P->pos = flow_best_pos; P->out = flow_out; P->cost = flow_cost;
    F->m = m; F->p = p; F->blocking = blocking;
    F->e = malloc(sizeof(int) * (n + 1) * m); F->q = malloc(sizeof(int) * (n + 1) * m); F->d = malloc(sizeof(int) * m);
    if (reach > 0) {
        P->move = flow_move; P->dl = calloc(n, 1); P->dl_reach = reach;
        F->E = malloc(sizeof(int) * (n + 1) * m); F->Q = malloc(sizeof(int) * (n + 1) * m); F->ts = malloc(sizeof(int) * n);
        for (int j = 0; j < n; j++) F->ts[j] = -1;
    }
    long tot = 0;
    long *sum = malloc(sizeof(long) * n);
    for (int j = 0; j < n; j++) { sum[j] = 0; for (int i = 0; i < m; i++) sum[j] += p[(long)j * m + i]; tot += sum[j]; }
    for (int j = 0; j < n; j++) P->ord[j] = j;
    for (int a = 1; a < n; a++) {   // insertion sort: decreasing sum, stable
        int x = P->ord[a], b = a;
        while (b > 0 && sum[P->ord[b - 1]] < sum[x]) { P->ord[b] = P->ord[b - 1]; b--; }
        P->ord[b] = x;
    }
    free(sum);
    P->T = Tp * (double)tot / (10.0 * n * m);
    memcpy(P->rem, P->ord, sizeof(int) * n);
    perm_start(P, P->rem);
    return F;
}

void pfa_flow_free(void *h) {
    Flow *F = h;
    free(F->e); free(F->q); free(F->d); free(F->E); free(F->Q); free(F->ts); perm_release(&F->P);
    free(F);
}

long pfa_flow_work(void *h) { return ((Flow *)h)->P.work; }

// books: kicks, folds, folds that lowered the current, work
void pfa_flow_books(void *h, int64_t *out) {
    Perm *P = &((Flow *)h)->P;
    out[0] = P->kicks; out[1] = P->folds; out[2] = P->fold_falls; out[3] = P->work;
}

// the best permutation into out; returns its makespan
int pfa_flow_best(void *h, int *out) {
    Perm *P = &((Flow *)h)->P;
    memcpy(out, P->best, sizeof(int) * P->n);
    return (int)P->bc;
}

// kicks, each followed by the descent and the acceptance, until `left` more counted work; returns the best makespan
int pfa_flow_slice(void *h, long left) { return (int)perm_slice(&((Flow *)h)->P, left); }

// the fold of the current permutation with other; returns the jobs taken out (0: nothing done)
int pfa_flow_fold(void *h, const int *other) { return perm_fold(&((Flow *)h)->P, other); }

// cur <- x (makespan s) when s is below cur's; returns whether taken
int pfa_flow_take(void *h, const int *x, int s) { return perm_take(&((Flow *)h)->P, x, s); }

// the makespan of seq (n jobs), blocking or not
int pfa_flow_makespan(int n, int m, const int *p, const int *seq, int blocking) {
    int *c = malloc(sizeof(int) * m), s = flow_span(m, blocking, p, seq, n, c);
    free(c);
    return s;
}
