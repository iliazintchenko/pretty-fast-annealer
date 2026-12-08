// The permutation flow shop, makespan: Taillard's acceleration (every insertion position of one job in O(k m)), NEH's
// construction, the insertion descent (every job removed and put back at its best position, in a random order, until a
// pass gains nothing), destruction and construction as a kick (Ruiz and Stuetzle's iterated greedy) with their
// acceptance at a constant temperature, and the fold of two permutations: the jobs whose predecessor differs between
// them are taken out of the first and put back one by one at their best positions. pfa_flow_*().
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

typedef struct {
    int n, m;
    const int *p;            // p[j m + i]: job j on machine i
    int *e, *q;              // heads (row 0 zeros) and tails (row k zeros) of a partial sequence, (n + 1) m each
    int *cur, *best, *tmp, *rem, *ord, *pa, *pb;
    int cc, bc;              // the makespans of cur and best
    int d;                   // jobs taken out by the kick
    double T;                // the acceptance's temperature
    uint64_t rng;
    long work, kicks, folds, fold_falls;
} Flow;

// the makespan of seq[0 .. k), O(k m); c is m ints of scratch
static int flow_span(const Flow *F, const int *seq, int k, int *c) {
    int m = F->m;
    memset(c, 0, sizeof(int) * m);
    for (int j = 0; j < k; j++) {
        const int *pj = F->p + (long)seq[j] * m;
        int t = 0;
        for (int i = 0; i < m; i++) { t = (t > c[i] ? t : c[i]) + pj[i]; c[i] = t; }
    }
    return m ? c[m - 1] : 0;
}

// Taillard: the best position (0 .. k) of job x in seq[0 .. k), first of the ties; its makespan in *span
static int flow_best_pos(Flow *F, const int *seq, int k, int x, int *span) {
    int m = F->m;
    int *e = F->e, *q = F->q;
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
    F->work += 3L * (k + 1) * m;
    *span = bs;
    return bp;
}

static void flow_put(int *seq, int k, int pos, int x) {   // x into seq[0 .. k) at pos
    memmove(seq + pos + 1, seq + pos, sizeof(int) * (k - pos));
    seq[pos] = x;
}

// the insertion descent on seq (n jobs) of makespan *span: passes in a random order of jobs until one gains nothing
static void flow_descend(Flow *F, int *seq, int *span) {
    int n = F->n, *ord = F->ord;
    for (int gain = 1; gain;) {
        gain = 0;
        for (int i = 0; i < n; i++) ord[i] = i;
        for (int i = n - 1; i > 0; i--) { int r = rng_below(&F->rng, i + 1), t = ord[i]; ord[i] = ord[r]; ord[r] = t; }
        for (int i = 0; i < n; i++) {
            int x = ord[i], at = 0;
            while (seq[at] != x) at++;
            memmove(seq + at, seq + at + 1, sizeof(int) * (n - 1 - at));
            int s, pos = flow_best_pos(F, seq, n - 1, x, &s);
            flow_put(seq, n - 1, pos, x);
            if (s < *span) { *span = s; gain = 1; }
        }
    }
}

// cur <- tmp (makespan s) by the acceptance at temperature T; best follows
static void flow_accept(Flow *F, int s) {
    int n = F->n;
    if (s < F->cc || (s > F->cc ? exp(-(s - F->cc) / F->T) > (rng_next(&F->rng) >> 11) * 0x1.0p-53 : 1)) {
        memcpy(F->cur, F->tmp, sizeof(int) * n);
        F->cc = s;
        if (s < F->bc) { F->bc = s; memcpy(F->best, F->cur, sizeof(int) * n); }
    }
}

// NEH: jobs by decreasing total time (ties by index), each put at its best position; then the descent
void *pfa_flow_new(int n, int m, const int *p, uint64_t seed, int d, double Tp) {
    Flow *F = calloc(1, sizeof(Flow));
    F->n = n; F->m = m; F->p = p; F->d = d < n ? d : n - 1; F->rng = seed * 2 + 1;
    for (int i = 0; i < 4; i++) rng_next(&F->rng);
    F->e = malloc(sizeof(int) * (n + 1) * m); F->q = malloc(sizeof(int) * (n + 1) * m);
    F->cur = malloc(sizeof(int) * n); F->best = malloc(sizeof(int) * n); F->tmp = malloc(sizeof(int) * n);
    F->rem = malloc(sizeof(int) * n); F->ord = malloc(sizeof(int) * n);
    F->pa = malloc(sizeof(int) * n); F->pb = malloc(sizeof(int) * n);
    long tot = 0;
    long *sum = malloc(sizeof(long) * n);
    for (int j = 0; j < n; j++) { sum[j] = 0; for (int i = 0; i < m; i++) sum[j] += p[(long)j * m + i]; tot += sum[j]; }
    for (int j = 0; j < n; j++) F->ord[j] = j;
    for (int a = 1; a < n; a++) {   // insertion sort: decreasing sum, stable
        int x = F->ord[a], b = a;
        while (b > 0 && sum[F->ord[b - 1]] < sum[x]) { F->ord[b] = F->ord[b - 1]; b--; }
        F->ord[b] = x;
    }
    free(sum);
    F->T = Tp * (double)tot / (10.0 * n * m);
    int s = 0;
    memcpy(F->rem, F->ord, sizeof(int) * n);
    for (int k = 0; k < n; k++) {
        int pos = flow_best_pos(F, F->cur, k, F->rem[k], &s);
        flow_put(F->cur, k, pos, F->rem[k]);
    }
    flow_descend(F, F->cur, &s);
    F->cc = F->bc = s;
    memcpy(F->best, F->cur, sizeof(int) * n);
    return F;
}

void pfa_flow_free(void *h) {
    Flow *F = h;
    free(F->e); free(F->q); free(F->cur); free(F->best); free(F->tmp); free(F->rem); free(F->ord); free(F->pa); free(F->pb);
    free(F);
}

long pfa_flow_work(void *h) { return ((Flow *)h)->work; }

// books: kicks, folds, folds that lowered the current, work
void pfa_flow_books(void *h, int64_t *out) {
    Flow *F = h;
    out[0] = F->kicks; out[1] = F->folds; out[2] = F->fold_falls; out[3] = F->work;
}

// the best permutation into out; returns its makespan
int pfa_flow_best(void *h, int *out) {
    Flow *F = h;
    memcpy(out, F->best, sizeof(int) * F->n);
    return F->bc;
}

// kicks (d jobs out at random, put back one by one at their best positions), each followed by the descent and the
// acceptance, until `left` more counted work; returns the best makespan
int pfa_flow_slice(void *h, long left) {
    Flow *F = h;
    int n = F->n;
    long until = F->work + (left > 0 ? left : 1);
    while (F->work < until) {
        memcpy(F->tmp, F->cur, sizeof(int) * n);
        int k = n;
        for (int r = 0; r < F->d; r++) {
            int at = rng_below(&F->rng, k);
            F->rem[r] = F->tmp[at];
            memmove(F->tmp + at, F->tmp + at + 1, sizeof(int) * (k - 1 - at));
            k--;
        }
        int s = 0;
        for (int r = 0; r < F->d; r++) {
            int pos = flow_best_pos(F, F->tmp, k, F->rem[r], &s);
            flow_put(F->tmp, k, pos, F->rem[r]);
            k++;
        }
        flow_descend(F, F->tmp, &s);
        F->kicks++;
        flow_accept(F, s);
    }
    return F->bc;
}

// the fold of cur with other (a permutation): the jobs whose predecessor differs taken out of cur, put back in a
// random order at their best positions, the descent, the acceptance. Returns the jobs taken out (0: the same
// predecessors throughout, nothing done).
int pfa_flow_fold(void *h, const int *other) {
    Flow *F = h;
    int n = F->n, *pa = F->pa, *pb = F->pb;
    for (int j = 0; j < n; j++) { pa[F->cur[j]] = j ? F->cur[j - 1] : -1; pb[other[j]] = j ? other[j - 1] : -1; }
    int k = 0, r = 0;
    for (int j = 0; j < n; j++) {
        int x = F->cur[j];
        if (pa[x] == pb[x]) F->tmp[k++] = x; else F->rem[r++] = x;
    }
    if (!r) return 0;
    for (int i = r - 1; i > 0; i--) { int u = rng_below(&F->rng, i + 1), t = F->rem[i]; F->rem[i] = F->rem[u]; F->rem[u] = t; }
    int s = 0;
    for (int i = 0; i < r; i++) {
        int pos = flow_best_pos(F, F->tmp, k, F->rem[i], &s);
        flow_put(F->tmp, k, pos, F->rem[i]);
        k++;
    }
    flow_descend(F, F->tmp, &s);
    F->folds++;
    if (s < F->cc) F->fold_falls++;
    flow_accept(F, s);
    return r;
}

// cur <- x (makespan s) when s is below cur's; returns whether taken
int pfa_flow_take(void *h, const int *x, int s) {
    Flow *F = h;
    if (s >= F->cc) return 0;
    memcpy(F->cur, x, sizeof(int) * F->n);
    F->cc = s;
    if (s < F->bc) { F->bc = s; memcpy(F->best, x, sizeof(int) * F->n); }
    return 1;
}

// the makespan of seq (n jobs)
int pfa_flow_makespan(int n, int m, const int *p, const int *seq) {
    Flow F = {0};
    F.n = n; F.m = m; F.p = p;
    int *c = malloc(sizeof(int) * m), s = flow_span(&F, seq, n, c);
    free(c);
    return s;
}
