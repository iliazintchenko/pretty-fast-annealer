// setcover_swap.c (THE LIBRARY FORM proposed for commit; Loop seat, round 78, S/loop/r92/DESIGN_commit79.txt §4; R78.21): SET COVERING'S
// SECOND HALF ON A UNIT-COST KERNEL. The round-76 exchange (loop/r90/frz76/patchb/pfa/native/setcover_swap.c, de75c4a6: cover.c's
// two-stage exchange on rows of any length) with WEIGHTS ON ROWS AND THE SPARSE BUMP Root's hitting-set search uses (its sparse branch,
// ls_solver.cpp 587-597 and 715-719), exactly as the seat code read on the box ran it (loop/r92/bsw78c/setcover_swapw.c, dba1be52, mode 1,
// w0 16: bsw78q, bswl78b1). Everything else is de75c4a6's, line for line (the heap, the conf rule, the tabu, the level drop, the count).
//  - WEIGHTS: every row starts at 16; a column's score is in weight: outside C the weight of the uncovered rows it covers, inside C minus
//    the weight of the rows only it covers.
//  - THE BUMP: after a step whose uncovered count did not fall, +1 to ONE row drawn uniformly (from the run's own stream) from the uncovered
//    rows; every column of it is outside C, so only their scores move. Its memory traffic is counted in common.c's unit as every other
//    operation: a run is still a function of the seed, the start and the budget.
//  - THE SET-UP STAT (stats[12]): the work counted before the first step (the incidence built, the rescore, the heap, the greedy). The
//    gate's floor (anneal.py _setcover_swap_setup) is a lower bound of it read off this code: 101 nnz + 11 m + 28 n (its terms are the
//    data-independent charges at 267, 140, 78 and 207: 68 nnz + 6 (m + n); 5 m + 33 nnz + 2 n; 2 n; 18 n); the test stage compares.
// SETCOVER_SWAP_TEST: scs_check() (weighted) after the greedy, after every step, every bump and every drop. SETCOVER_SWAPW_MUTANT (the
// tests' planted fault): the bump skips the score update of its row's last column.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"
#define SCS_W0 16   // every row's first weight (Root's ELEMENT_INITIAL_WEIGHT, ls_solver.h 58)

typedef struct {
    int m, n;
    long *roff; int *rcol;      // CSR rows
    long *coff; int *crow;      // CSC columns
    int *inc, *cnt;
    int64_t *csum;
    int64_t *sc;
    int64_t *w;
    int *conf;
    long *ts;
    int *ulist, *upos, nu;
    int *heap, *hpos, nc;
    int tabu;
    long step, ccfall, drops, bumps;
    uint64_t rng, work;
} Scs;

static inline int scs_better(const Scs *S, int a, int b) {   // a before b in the heap's order
    if (S->sc[a] != S->sc[b]) return S->sc[a] > S->sc[b];
    if (S->ts[a] != S->ts[b]) return S->ts[a] < S->ts[b];
    return a < b;
}
static void scs_up(Scs *S, int p) {
    int j = S->heap[p];
    while (p > 0) {
        int q = (p - 1) / 2, k = S->heap[q];
        S->work += 3 * MEM_LINE;
        if (!scs_better(S, j, k)) break;
        S->heap[p] = k; S->hpos[k] = p; p = q;
    }
    S->heap[p] = j; S->hpos[j] = p;
}
static void scs_down(Scs *S, int p) {
    int j = S->heap[p];
    for (;;) {
        int c = 2 * p + 1;
        if (c >= S->nc) break;
        S->work += 4 * MEM_LINE;
        if (c + 1 < S->nc && scs_better(S, S->heap[c + 1], S->heap[c])) c++;
        if (!scs_better(S, S->heap[c], j)) break;
        S->heap[p] = S->heap[c]; S->hpos[S->heap[p]] = p; p = c;
    }
    S->heap[p] = j; S->hpos[j] = p;
}
static void scs_insert(Scs *S, int j) { S->heap[S->nc] = j; S->hpos[j] = S->nc; S->nc++; S->work += 2 * MEM_LINE; scs_up(S, S->nc - 1); }
static void scs_delete(Scs *S, int j) {
    int p = S->hpos[j], last = S->heap[--S->nc];
    S->hpos[j] = -1; S->work += 3 * MEM_LINE;
    if (p == S->nc) return;
    S->heap[p] = last; S->hpos[last] = p;
    scs_up(S, p); scs_down(S, S->hpos[last]);
}
static void scs_update(Scs *S, int j) { int p = S->hpos[j]; S->work += MEM_LINE; scs_up(S, p); scs_down(S, S->hpos[j]); }
static void scs_build(Scs *S) {
    S->nc = 0;
    for (int j = 0; j < S->n; j++) { S->hpos[j] = -1; if (S->inc[j]) { S->heap[S->nc] = j; S->hpos[j] = S->nc; S->nc++; } }
    S->work += (uint64_t)S->n * (2 * MEM_SEQ);
    for (int p = S->nc / 2 - 1; p >= 0; p--) scs_down(S, p);
}

static inline void scs_uncover(Scs *S, int i) { S->upos[i] = S->nu; S->ulist[S->nu++] = i; S->work += 2 * MEM_LINE; }
static inline void scs_covered(Scs *S, int i) {
    int p = S->upos[i], f = S->ulist[--S->nu]; S->ulist[p] = f; S->upos[f] = p; S->upos[i] = -1; S->work += 5 * MEM_LINE;
}

static void scs_add(Scs *S, int j) {
    S->inc[j] = 1; S->sc[j] = -S->sc[j];
    S->work += 4 * MEM_LINE;                                             // inc, sc, coff twice
    for (long p = S->coff[j]; p < S->coff[j + 1]; p++) {
        int i = S->crow[p], c = S->cnt[i];
        long a = S->roff[i], b = S->roff[i + 1];
        S->work += MEM_SEQ + 4 * MEM_LINE + (uint64_t)(b - a) * (MEM_SEQ + MEM_LINE);   // crow; cnt, csum, roff twice; the conf loop
        if (c == 0) {   // i was uncovered: now covered by j alone; every other column of i is outside C and gains w[i] less
            scs_covered(S, i);
            for (long q = a; q < b; q++) { int k = S->rcol[q]; if (k != j) S->sc[k] -= S->w[i]; }
            S->work += (uint64_t)(b - a) * (MEM_SEQ + MEM_LINE);
        } else if (c == 1) {   // its lone coverer no longer loses i if it leaves
            int k = (int)S->csum[i];
            S->sc[k] += S->w[i]; S->work += MEM_LINE; scs_update(S, k);
        }
        S->cnt[i] = c + 1; S->csum[i] += j;
        for (long q = a; q < b; q++) { int k = S->rcol[q]; if (k != j) S->conf[k] = 1; }
    }
    scs_insert(S, j);
}

static void scs_remove(Scs *S, int j) {
    scs_delete(S, j);
    S->inc[j] = 0; S->sc[j] = -S->sc[j]; S->conf[j] = 0;
    S->work += 5 * MEM_LINE;                                             // inc, sc, conf, coff twice
    for (long p = S->coff[j]; p < S->coff[j + 1]; p++) {
        int i = S->crow[p], c = S->cnt[i];
        long a = S->roff[i], b = S->roff[i + 1];
        S->work += MEM_SEQ + 4 * MEM_LINE + (uint64_t)(b - a) * (MEM_SEQ + MEM_LINE);
        S->cnt[i] = c - 1; S->csum[i] -= j;
        if (c == 1) {   // i becomes uncovered: every other column of i (outside C) gains w[i]
            scs_uncover(S, i);
            for (long q = a; q < b; q++) { int k = S->rcol[q]; if (k != j) S->sc[k] += S->w[i]; }
            S->work += (uint64_t)(b - a) * (MEM_SEQ + MEM_LINE);
        } else if (c == 2) {   // the other coverer becomes the lone one: it now loses i if it leaves
            int k = (int)S->csum[i];
            S->sc[k] -= S->w[i]; S->work += MEM_LINE; scs_update(S, k);
        }
        for (long q = a; q < b; q++) { int k = S->rcol[q]; if (k != j) S->conf[k] = 1; }
    }
}

// cnt, csum, the uncovered list, every score and the heap from inc.
static void scs_rescore(Scs *S) {
    for (int j = 0; j < S->n; j++) S->sc[j] = 0;
    S->nu = 0;
    for (int i = 0; i < S->m; i++) {
        int c = 0; int64_t s = 0;
        for (long q = S->roff[i]; q < S->roff[i + 1]; q++) { int k = S->rcol[q]; if (S->inc[k]) { c++; s += k; } }
        S->cnt[i] = c; S->csum[i] = s; S->upos[i] = -1;
        if (c == 0) { scs_uncover(S, i); for (long q = S->roff[i]; q < S->roff[i + 1]; q++) S->sc[S->rcol[q]] += S->w[i]; }
        else if (c == 1) S->sc[s] -= S->w[i];
    }
    S->work += (uint64_t)S->m * (MEM_SEQ8 + 3 * MEM_SEQ) + (uint64_t)S->roff[S->m] * (MEM_SEQ + 2 * MEM_LINE) + (uint64_t)S->n * MEM_SEQ8;
    scs_build(S);
}

// THE BUMP; called only after a step whose uncovered count did not fall (so a row is uncovered). bsw78c's mode 1, line for line (its
// covered-row branches are unreachable from mode 1 and are left out).
static void scs_bump(Scs *S) {
    int i;
    if (S->nu == 0) return;
    i = S->ulist[rng_below(&S->rng, S->nu)];
    long a = S->roff[i], b = S->roff[i + 1];
    S->w[i] += 1; S->bumps++;
    S->work += 3 * MEM_LINE;                                             // the draw, w, cnt
    if (S->cnt[i] == 0) {   // uncovered: every column of i is outside C and gains 1
#ifdef SETCOVER_SWAPW_MUTANT
        b -= 1;             // the planted fault: the row's last column is not updated
#endif
        for (long q = a; q < b; q++) S->sc[S->rcol[q]] += 1;
        S->work += (uint64_t)(b - a) * (MEM_SEQ + MEM_LINE);
    }
}

#ifdef SETCOVER_SWAP_TEST
// 0 if every kept quantity equals its value recomputed from scratch (weighted), else a code naming the first mismatch.
static int scs_check(const Scs *S) {
    int nc = 0, nu = 0;
    for (int j = 0; j < S->n; j++) {
        nc += S->inc[j] != 0;
        if ((S->hpos[j] >= 0) != (S->inc[j] != 0)) return 10;
        if (S->hpos[j] >= 0 && (S->hpos[j] >= S->nc || S->heap[S->hpos[j]] != j)) return 11;
    }
    if (nc != S->nc) return 12;
    for (int p = 1; p < S->nc; p++) if (scs_better(S, S->heap[p], S->heap[(p - 1) / 2])) return 13;
    int64_t *sc = calloc(S->n, sizeof(int64_t));
    int bad = 0;
    for (int i = 0; i < S->m && !bad; i++) {
        int c = 0; int64_t s = 0;
        for (long q = S->roff[i]; q < S->roff[i + 1]; q++) { int k = S->rcol[q]; if (S->inc[k]) { c++; s += k; } }
        if (c != S->cnt[i]) bad = 20;
        else if (s != S->csum[i]) bad = 21;
        else if ((c == 0) != (S->upos[i] >= 0)) bad = 22;
        else if (c == 0 && (S->upos[i] >= S->nu || S->ulist[S->upos[i]] != i)) bad = 23;
        if (c == 0) { nu++; for (long q = S->roff[i]; q < S->roff[i + 1]; q++) sc[S->rcol[q]] += S->w[i]; }
        else if (c == 1) sc[s] -= S->w[i];
    }
    if (!bad && nu != S->nu) bad = 25;
    for (int j = 0; j < S->n && !bad; j++) if (sc[j] != S->sc[j]) bad = 26;
    free(sc);
    return bad;
}
int scs_fail = 0;   // the first scs_check code seen in a run (0: none); the tests read it through pfa_setcover_swap_fail()
int pfa_setcover_swap_fail(void) { int f = scs_fail; scs_fail = 0; return f; }
#define SCS_CHECK(S) do { if (!scs_fail) scs_fail = scs_check(S); } while (0)
#else
#define SCS_CHECK(S) do { } while (0)
#endif

// The greedy completion: setcover_swap.c's, unchanged (a score only falls while it runs; no bump runs before it ends).
static void scs_greedy(Scs *S) {
    uint64_t *h = malloc(((size_t)S->n + 1) * sizeof(uint64_t));
    long hn = 0;
    for (int j = 0; j < S->n; j++) {
        uint64_t k = (uint64_t)(uint32_t)S->sc[j] << 32 | (uint32_t)(0xFFFFFFFFu - (uint32_t)j);
        long i = hn++;
        while (i > 0 && h[(i - 1) / 2] < k) { h[i] = h[(i - 1) / 2]; i = (i - 1) / 2; }
        h[i] = k;
    }
    S->work += (uint64_t)S->n * (MEM_SEQ8 + MEM_LINE);
    while (S->nu > 0 && hn > 0) {
        uint64_t top = h[0], k = h[--hn];
        long i = 0;
        for (;;) { long c = 2 * i + 1; if (c >= hn) break; if (c + 1 < hn && h[c + 1] > h[c]) c++; if (h[c] <= k) break; h[i] = h[c]; i = c; S->work += MEM_LINE; }
        if (hn > 0) h[i] = k;
        S->work += 3 * MEM_LINE;
        int j = (int)(0xFFFFFFFFu - (uint32_t)top);
        int64_t s = (int64_t)(top >> 32);
        if (S->inc[j]) continue;
        if (s != S->sc[j]) {
            uint64_t kk = (uint64_t)(uint32_t)S->sc[j] << 32 | (uint32_t)(0xFFFFFFFFu - (uint32_t)j);
            long ii = hn++;
            while (ii > 0 && h[(ii - 1) / 2] < kk) { h[ii] = h[(ii - 1) / 2]; ii = (ii - 1) / 2; S->work += MEM_LINE; }
            h[ii] = kk;
            continue;
        }
        scs_add(S, j);
    }
    free(h);
}

static int scs_best_remove(const Scs *S) {
    int top = S->heap[0];
    if (top != S->tabu || S->nc == 1) return top;
    int b = S->heap[1];
    if (S->nc > 2 && scs_better(S, S->heap[2], b)) b = S->heap[2];
    return b;
}

static int scs_choose(Scs *S, int i) {   // the column to add for the uncovered row i
    int b = -1;
    S->work += 2 * MEM_LINE + (uint64_t)(S->roff[i + 1] - S->roff[i]) * (MEM_SEQ + MEM_LINE);
    for (long q = S->roff[i]; q < S->roff[i + 1]; q++) { int k = S->rcol[q]; if (S->conf[k] && (b < 0 || scs_better(S, k, b))) b = k; }
    if (b >= 0) return b;
    S->ccfall++;
    S->work += (uint64_t)(S->roff[i + 1] - S->roff[i]) * (MEM_SEQ + 2 * MEM_LINE);
    for (long q = S->roff[i]; q < S->roff[i + 1]; q++) { int k = S->rcol[q]; if (b < 0 || scs_better(S, k, b)) b = k; }
    return b;
}

// The run on the kernel of m rows and n columns given by nnz distinct entries (ri[e], cj[e]), every row non-empty. Returns the
// smallest cover's size (best_out, n ints, gets it), or -1 when a row has no column (the caller's fault). start: NULL (the greedy
// from the empty set) or n ints, nonzero for a column in the start. stats (13): steps, the best size, the step of the best, the
// completed start's size, ccfall, level drops, uncovered rows at the end, |C| at the end, the work counted, the start's size (-1
// with no start), whether the start covered every row (-1 with no start), the bumps, the work counted at the end of set-up.
long pfa_setcover_swap(int m, int n, long nnz, const int *ri, const int *cj, uint64_t seed, uint64_t budget, long target,
                       const int *start, int *best_out, double *stats) {
    Scs S; memset(&S, 0, sizeof S);
    uint64_t setup = 0;
    S.m = m; S.n = n;
    S.roff = calloc(m + 1, sizeof(long)); S.coff = calloc(n + 1, sizeof(long));
    S.rcol = malloc((nnz ? nnz : 1) * sizeof(int)); S.crow = malloc((nnz ? nnz : 1) * sizeof(int));
    for (long e = 0; e < nnz; e++) { S.roff[ri[e] + 1]++; S.coff[cj[e] + 1]++; }
    for (int i = 0; i < m; i++) S.roff[i + 1] += S.roff[i];
    for (int j = 0; j < n; j++) S.coff[j + 1] += S.coff[j];
    long *fr = malloc((m + 1) * sizeof(long)), *fc = malloc((n + 1) * sizeof(long));
    memcpy(fr, S.roff, (m + 1) * sizeof(long)); memcpy(fc, S.coff, (n + 1) * sizeof(long));
    for (long e = 0; e < nnz; e++) { S.rcol[fr[ri[e]]++] = cj[e]; S.crow[fc[cj[e]]++] = ri[e]; }
    free(fr); free(fc);
    S.work += (uint64_t)nnz * (4 * MEM_SEQ + 4 * MEM_LINE) + (uint64_t)(m + n) * (3 * MEM_SEQ8);
    long ret = 0;
    for (int i = 0; i < m; i++) if (S.roff[i + 1] == S.roff[i]) ret = -1;
    S.inc = calloc(n, sizeof(int)); S.cnt = calloc(m, sizeof(int)); S.csum = calloc(m, sizeof(int64_t));
    S.sc = calloc(n, sizeof(int64_t)); S.conf = malloc(n * sizeof(int));
    S.w = malloc((m ? m : 1) * sizeof(int64_t));
    for (int i = 0; i < m; i++) S.w[i] = SCS_W0;
    S.ts = calloc(n, sizeof(long)); S.ulist = malloc((m ? m : 1) * sizeof(int)); S.upos = malloc((m ? m : 1) * sizeof(int));
    S.heap = malloc(n * sizeof(int)); S.hpos = malloc(n * sizeof(int));
    for (int j = 0; j < n; j++) S.conf[j] = 1;
    S.tabu = -1;
    S.rng = (seed << 1) | 1;
    long best = n + 1, best_step = 0, greedy = 0, st_size = -1, st_covers = -1;
    if (ret == 0) {
        if (start) for (int j = 0; j < n; j++) S.inc[j] = start[j] != 0;
        scs_rescore(&S);
        if (start) {
            st_size = 0;
            for (int j = 0; j < n; j++) st_size += start[j] != 0;
            st_covers = S.nu == 0;
        }
        scs_greedy(&S);
        SCS_CHECK(&S);
        greedy = S.nc;
        setup = S.work;
        for (;;) {
            if (S.nu == 0) {
                if (S.nc < best) { best = S.nc; best_step = S.step; for (int j = 0; j < n; j++) best_out[j] = S.inc[j]; S.work += (uint64_t)n * (2 * MEM_SEQ); }
                if (S.nc <= target || S.nc <= 1) break;
                scs_remove(&S, S.heap[0]);   // one level down: the column of least loss (the heap's top)
                S.drops++;
                SCS_CHECK(&S);
                continue;
            }
            if (S.work >= budget) break;
            int nu0 = S.nu;
            int rv = scs_best_remove(&S);
            S.work += 3 * MEM_LINE;
            scs_remove(&S, rv);
            int i = S.ulist[rng_below(&S.rng, S.nu)];
            int av = scs_choose(&S, i);
            scs_add(&S, av);
            S.ts[av] = S.ts[rv] = S.step; S.work += 2 * MEM_LINE; scs_update(&S, av);
            S.tabu = av;
            S.step++;
            SCS_CHECK(&S);
            if (S.nu >= nu0) { scs_bump(&S); SCS_CHECK(&S); }
        }
        ret = best;
    }
    if (stats) {
        stats[0] = (double)S.step; stats[1] = (double)best; stats[2] = (double)best_step; stats[3] = (double)greedy;
        stats[4] = (double)S.ccfall; stats[5] = (double)S.drops; stats[6] = (double)S.nu; stats[7] = (double)S.nc;
        stats[8] = (double)S.work; stats[9] = (double)st_size; stats[10] = (double)st_covers; stats[11] = (double)S.bumps;
        stats[12] = (double)setup;
    }
    free(S.roff); free(S.coff); free(S.rcol); free(S.crow); free(S.inc); free(S.cnt); free(S.csum); free(S.sc); free(S.w);
    free(S.conf); free(S.ts); free(S.ulist); free(S.upos); free(S.heap); free(S.hpos);
    return ret;
}
