// The permutation flow shop, makespan: Taillard's acceleration (every insertion position of one job in O(k m)) as the
// best position of perm.c's insertion kernel (its descent, destruction-construction kick with acceptance at a constant
// temperature as in Ruiz and Stuetzle's iterated greedy, and fold of two permutations), and NEH's construction.
// pfa_flow_*().
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "perm.c"

typedef struct {
    Perm P;                  // first: a Perm * is a Flow *
    int m;
    const int *p;            // p[j m + i]: job j on machine i
    int *e, *q;              // heads (row 0 zeros) and tails (row k zeros) of a partial sequence, (n + 1) m each
} Flow;

// the makespan of seq[0 .. k), O(k m); c is m ints of scratch
static int flow_span(int m, const int *p, const int *seq, int k, int *c) {
    memset(c, 0, sizeof(int) * m);
    for (int j = 0; j < k; j++) {
        const int *pj = p + (long)seq[j] * m;
        int t = 0;
        for (int i = 0; i < m; i++) { t = (t > c[i] ? t : c[i]) + pj[i]; c[i] = t; }
    }
    return m ? c[m - 1] : 0;
}

// Taillard: the best position (0 .. k) of job x in seq[0 .. k), first of the ties; its makespan in *span (the
// makespan is recomputed, base is not read)
static int flow_best_pos(Perm *P, const int *seq, int k, int x, long base, long *span) {
    Flow *F = (Flow *)P;
    int m = F->m;
    int *e = F->e, *q = F->q;
    (void)base;
    memset(e, 0, sizeof(int) * m);
    for (int j = 0; j < k; j++) {
        const int *pj = F->p + (long)seq[j] * m;
        int *prev = e + (long)j * m, *row = e + (long)(j + 1) * m, t = 0;
        for (int i = 0; i < m; i++) { t = (t > prev[i] ? t : prev[i]) + pj[i]; row[i] = t; }
    }
    memset(q + (long)k * m, 0, sizeof(int) * m);
    for (int j = k - 1; j >= 0; j--) {
        const int *pj = F->p + (long)seq[j] * m;
        int *next = q + (long)(j + 1) * m, *row = q + (long)j * m, t = 0;
        for (int i = m - 1; i >= 0; i--) { t = (t > next[i] ? t : next[i]) + pj[i]; row[i] = t; }
    }
    const int *px = F->p + (long)x * m;
    int bp = 0, bs = 0x7fffffff;
    for (int pos = 0; pos <= k; pos++) {
        const int *h = e + (long)pos * m, *tl = q + (long)pos * m;
        int t = 0, s = 0;
        for (int i = 0; i < m; i++) {
            t = (t > h[i] ? t : h[i]) + px[i];
            if (t + tl[i] > s) s = t + tl[i];
        }
        if (s < bs) { bs = s; bp = pos; }
    }
    P->work += 3L * (k + 1) * m;
    *span = bs;
    return bp;
}

// the best position recomputes the makespan: a partial sequence's cost is not kept
static long flow_out(Perm *P, const int *seq, int k, int at, long base) { (void)P; (void)seq; (void)k; (void)at; return base; }
static long flow_cost(Perm *P, const int *seq, int k) { (void)P; (void)seq; (void)k; return 0; }

// NEH: jobs by decreasing total time (ties by index), each put at its best position; then the descent
void *pfa_flow_new(int n, int m, const int *p, uint64_t seed, int d, double Tp) {
    Flow *F = calloc(1, sizeof(Flow));
    Perm *P = &F->P;
    perm_init(P, n, d, seed);
    P->pos = flow_best_pos; P->out = flow_out; P->cost = flow_cost;
    F->m = m; F->p = p;
    F->e = malloc(sizeof(int) * (n + 1) * m); F->q = malloc(sizeof(int) * (n + 1) * m);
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
    free(F->e); free(F->q); perm_release(&F->P);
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

// the makespan of seq (n jobs)
int pfa_flow_makespan(int n, int m, const int *p, const int *seq) {
    int *c = malloc(sizeof(int) * m), s = flow_span(m, p, seq, n, c);
    free(c);
    return s;
}
