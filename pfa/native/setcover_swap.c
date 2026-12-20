// Set covering by local search on a unit-cost kernel: weighted rows, a sparse bump, a heap of the in-cover columns by
// score, and the joint pair move of team Root's hitting-set solver (PACE 2025, ls_solver.cpp find_pair). One step:
//  (i)   one uncovered row r drawn uniformly;
//  (ii)  the candidate adds a: every column of r except the column removed last, unless it is r's only column; with probability 1/20
//        only one such column, drawn uniformly;
//  (iii) for each a, the relief: each in-C column b that is the lone coverer of a row of a would no longer lose that row if a enters;
//        b's adjusted loss is its loss minus the weight of those rows;
//  (iv)  b for that a: the least adjusted loss among the relieved columns and the cheapest unrelieved column (the column added last
//        excepted), scanned best-first from the heap of in-C columns, at most JSCAN pops;
//  (v)   the pair minimising the uncovered weight after the swap; ties to the older a (smaller stamp), then the lower index;
//  (vi)  a enters, b leaves; then, if the uncovered count did not fall, the bump (+1 to one uniformly drawn uncovered row);
//  (vii) at a cover the run records it and removes one column drawn uniformly from C.
// When no pair exists, a two-stage step is taken instead (the heap's best leaves, a column chosen by configuration checking
// enters; counted in stats[4], ccfall). The joint step has no configuration checking.
// Work is counted in common.c's units, so a run is a function of the seed, the start and the budget. The fallback step's reads in
// scs_best_remove and its two stamps are not counted.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"
#define SCS_W0 16   // every row's first weight (Root's ELEMENT_INITIAL_WEIGHT)
#define JSCAN 16    // the most heap nodes step (iv) pops for one a before it stops looking for an unrelieved column
static _Thread_local double scs_cpu_end;   // process CPU seconds (CLOCK_PROCESS_CPUTIME_ID, Python's time.process_time); 0: none
void pfa_setcover_deadline(double t) { scs_cpu_end = t; }
static int scs_late(void) {   // read every 1024 steps
    if (scs_cpu_end <= 0.0) return 0;
    return cpu_now() >= scs_cpu_end;
}

typedef struct {
    int m, n;
    long *roff; int *rcol;      // CSR rows
    long *coff; int *crow;      // CSC columns
    int *inc, *cnt;
    int64_t *csum;
    int64_t *sc;
    int64_t *w;
    long *rtouch, *crem, ev;    // configuration checking, read lazily (scs_conf): each row's last event, each column's removal, events
    long *ts;
    int *ulist, *upos, nu;
    int *heap, *hpos, nc;
    int tabu;
    long step, ccfall, drops, bumps;
    uint64_t rng, work;
    WorkLimit limit;
    int tabu_add;               // the column removed last: not added next step unless it is r's only column
    long *rmark, rstamp;        // the relief's stamp per column
    int64_t *ramt;              // the relief's weight per column
    int *rlist;                 // the relieved columns of the current a
    int *cand;                  // the candidate adds of the current step
    int *fr;                    // the best-first frontier over heap positions
    int *rpart, *cpart;         // NULL, or each row's and column's part (dom.c), whose
    long *punc, *pcnt;          // uncovered rows and columns in C are counted per part
    int *dnext, *dhead;         // NULL, or per part the columns changed since the walk last entered it (dom.c): a list through
                                // dnext, -2 off it
    char *anc;                  // each such column's value when it went onto that list
    int *rnext, *rhead;         // per part the columns changed since its record (dom.c), listed the same way
    double cpu_end;             // the greedy's process-CPU deadline (0: none)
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
        WORK_ADD(S, 3 * MEM_LINE);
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
        WORK_ADD(S, 4 * MEM_LINE);
        if (c + 1 < S->nc && scs_better(S, S->heap[c + 1], S->heap[c])) c++;
        if (!scs_better(S, S->heap[c], j)) break;
        S->heap[p] = S->heap[c]; S->hpos[S->heap[p]] = p; p = c;
    }
    S->heap[p] = j; S->hpos[j] = p;
}
static inline void scs_dirty(Scs *S, int j, int was) {   // j changed from was: onto its part's list, once
    if (S->dnext && S->dnext[j] == -2) { int c = S->cpart[j]; S->dnext[j] = S->dhead[c]; S->dhead[c] = j; S->anc[j] = (char)was; WORK_ADD(S, 2 * MEM_LINE); }
    if (S->rnext && S->rnext[j] == -2) { int c = S->cpart[j]; S->rnext[j] = S->rhead[c]; S->rhead[c] = j; WORK_ADD(S, 2 * MEM_LINE); }
}
static void scs_insert(Scs *S, int j) { if (S->pcnt) S->pcnt[S->cpart[j]]++; scs_dirty(S, j, 0); S->heap[S->nc] = j; S->hpos[j] = S->nc; S->nc++; WORK_ADD(S, 2 * MEM_LINE); scs_up(S, S->nc - 1); }
static void scs_delete(Scs *S, int j) {
    int p = S->hpos[j], last = S->heap[--S->nc];
    if (S->pcnt) S->pcnt[S->cpart[j]]--;
    scs_dirty(S, j, 1);
    S->hpos[j] = -1; WORK_ADD(S, 3 * MEM_LINE);
    if (p == S->nc) return;
    S->heap[p] = last; S->hpos[last] = p;
    scs_up(S, p); scs_down(S, S->hpos[last]);
}
// A lower score or a later stamp can only sink a column. A higher score can only lift it.
// Charge the single failed comparison in the other direction when the neighbour exists.
static void scs_update(Scs *S, int j) {
    int p = S->hpos[j];
    WORK_ADD(S, MEM_LINE);
    if (p) WORK_ADD(S, 3 * MEM_LINE);
    scs_down(S, p);
}
static void scs_raise(Scs *S, int j) {
    WORK_ADD(S, MEM_LINE);
    scs_up(S, S->hpos[j]);
    if (S->hpos[j] < S->nc / 2) WORK_ADD(S, 4 * MEM_LINE);
}
static void scs_build(Scs *S) {
    S->nc = 0;
    WORK_ADD(S, (uint64_t)S->n * (2 * MEM_SEQ));
    for (int j = 0; j < S->n; j++) { S->hpos[j] = -1; if (S->inc[j]) { S->heap[S->nc] = j; S->hpos[j] = S->nc; S->nc++; } }
    for (int p = S->nc / 2 - 1; p >= 0; p--) scs_down(S, p);
}

static inline void scs_uncover(Scs *S, int i) { if (S->punc) S->punc[S->rpart[i]]++; S->upos[i] = S->nu; S->ulist[S->nu++] = i; WORK_ADD(S, 2 * MEM_LINE); }
static inline void scs_covered(Scs *S, int i) {
    if (S->punc) S->punc[S->rpart[i]]--;
    int p = S->upos[i], f = S->ulist[--S->nu]; S->ulist[p] = f; S->upos[f] = p; S->upos[i] = -1; WORK_ADD(S, 5 * MEM_LINE);
}

// A column outside C has its configuration changed (scs_choose) when it never left C or a row of it took an event (a column's add
// or removal) after it left: the per-row stamp stands for setting a flag on every column of the row.
static void scs_conf_init(Scs *S) {
    S->rtouch = calloc(S->m ? S->m : 1, sizeof(long)); S->crem = malloc((S->n ? S->n : 1) * sizeof(long)); S->ev = 0;
    for (int j = 0; j < S->n; j++) S->crem[j] = -1;
}
static int scs_conf(Scs *S, int k) {
    WORK_ADD(S, MEM_LINE);
    if (S->crem[k] < 0) return 1;
    for (long p = S->coff[k]; p < S->coff[k + 1]; p++) { WORK_ADD(S, MEM_SEQ + MEM_LINE); if (S->rtouch[S->crow[p]] > S->crem[k]) return 1; }
    return 0;
}

static void scs_add(Scs *S, int j) {
    S->inc[j] = 1; S->sc[j] = -S->sc[j]; S->ev++;
    WORK_ADD(S, 4 * MEM_LINE);                                             // inc, sc, coff twice
    for (long p = S->coff[j]; p < S->coff[j + 1]; p++) {
        int i = S->crow[p], c = S->cnt[i];
        WORK_ADD(S, MEM_SEQ + 3 * MEM_LINE);                               // crow, cnt, csum, rtouch
        if (c == 0) {   // i was uncovered: now covered by j alone; every other column of i is outside C and gains w[i] less
            scs_covered(S, i);
            long a = S->roff[i], b = S->roff[i + 1];
            WORK_ADD(S, 2 * MEM_LINE + (uint64_t)(b - a) * (MEM_SEQ + MEM_LINE));
            for (long q = a; q < b; q++) { int k = S->rcol[q]; if (k != j) S->sc[k] -= S->w[i]; }
        } else if (c == 1) {   // its lone coverer no longer loses i if it leaves
            int k = (int)S->csum[i];
            S->sc[k] += S->w[i]; WORK_ADD(S, MEM_LINE); scs_raise(S, k);
        }
        S->cnt[i] = c + 1; S->csum[i] += j; S->rtouch[i] = S->ev;
    }
    scs_insert(S, j);
}

static void scs_remove(Scs *S, int j) {
    scs_delete(S, j);
    S->inc[j] = 0; S->sc[j] = -S->sc[j]; S->crem[j] = ++S->ev;
    WORK_ADD(S, 5 * MEM_LINE);                                             // inc, sc, crem, coff twice
    for (long p = S->coff[j]; p < S->coff[j + 1]; p++) {
        int i = S->crow[p], c = S->cnt[i];
        WORK_ADD(S, MEM_SEQ + 3 * MEM_LINE);
        S->cnt[i] = c - 1; S->csum[i] -= j; S->rtouch[i] = S->ev;
        if (c == 1) {   // i becomes uncovered: every other column of i (outside C) gains w[i]
            scs_uncover(S, i);
            long a = S->roff[i], b = S->roff[i + 1];
            WORK_ADD(S, 2 * MEM_LINE + (uint64_t)(b - a) * (MEM_SEQ + MEM_LINE));
            for (long q = a; q < b; q++) { int k = S->rcol[q]; if (k != j) S->sc[k] += S->w[i]; }
        } else if (c == 2) {   // the other coverer becomes the lone one: it now loses i if it leaves
            int k = (int)S->csum[i];
            S->sc[k] -= S->w[i]; WORK_ADD(S, MEM_LINE); scs_update(S, k);
        }
    }
}

// cnt, csum, the uncovered list, every score and the heap from inc.
static void scs_rescore(Scs *S) {
    WORK_ADD(S, (uint64_t)S->m * (MEM_SEQ8 + 3 * MEM_SEQ) + (uint64_t)S->roff[S->m] * (MEM_SEQ + 2 * MEM_LINE) + (uint64_t)S->n * MEM_SEQ8);
    for (int j = 0; j < S->n; j++) S->sc[j] = 0;
    S->nu = 0;
    for (int i = 0; i < S->m; i++) {
        int c = 0; int64_t s = 0;
        for (long q = S->roff[i]; q < S->roff[i + 1]; q++) { int k = S->rcol[q]; if (S->inc[k]) { c++; s += k; } }
        S->cnt[i] = c; S->csum[i] = s; S->upos[i] = -1;
        if (c == 0) { scs_uncover(S, i); for (long q = S->roff[i]; q < S->roff[i + 1]; q++) S->sc[S->rcol[q]] += S->w[i]; }
        else if (c == 1) S->sc[s] -= S->w[i];
    }
    scs_build(S);
}

static void scs_bump(Scs *S, int i) {   // i is uncovered
    long a = S->roff[i], b = S->roff[i + 1];
    S->w[i] += 1; S->bumps++;
    WORK_ADD(S, 3 * MEM_LINE);                                             // the draw, w, cnt
    WORK_ADD(S, (uint64_t)(b - a) * (MEM_SEQ + MEM_LINE));
    for (long q = a; q < b; q++) S->sc[S->rcol[q]] += 1;
}

// The greedy completion over every column (lazy heap: a score only falls while it runs). Past cpu_end (read every 1024 pops) each
// uncovered row takes its first column instead.
static void scs_greedy(Scs *S) {
    uint64_t *h = (uint64_t *)S->ramt;   // the relief array is idle until the first joint step
    WORK_ADD(S, (uint64_t)S->n * (MEM_SEQ8 + MEM_LINE));
    long hn = 0;
    for (int j = 0; j < S->n; j++) {
        uint64_t k = (uint64_t)(uint32_t)S->sc[j] << 32 | (uint32_t)(0xFFFFFFFFu - (uint32_t)j);
        long i = hn++;
        while (i > 0 && h[(i - 1) / 2] < k) { h[i] = h[(i - 1) / 2]; i = (i - 1) / 2; }
        h[i] = k;
    }
    for (long pops = 0; S->nu > 0 && hn > 0; pops++) {
        if (S->cpu_end > 0 && (pops & 1023) == 0 && cpu_now() >= S->cpu_end) {
            while (S->nu > 0) scs_add(S, S->rcol[S->roff[S->ulist[0]]]);
            break;
        }
        uint64_t top = h[0], k = h[--hn];
        long i = 0;
        for (;;) { long c = 2 * i + 1; if (c >= hn) break; if (c + 1 < hn && h[c + 1] > h[c]) c++; if (h[c] <= k) break; h[i] = h[c]; i = c; WORK_ADD(S, MEM_LINE); }
        if (hn > 0) h[i] = k;
        WORK_ADD(S, 3 * MEM_LINE);
        int j = (int)(0xFFFFFFFFu - (uint32_t)top);
        int64_t s = (int64_t)(top >> 32);
        if (S->inc[j]) continue;
        if (s != S->sc[j]) {
            uint64_t kk = (uint64_t)(uint32_t)S->sc[j] << 32 | (uint32_t)(0xFFFFFFFFu - (uint32_t)j);
            long ii = hn++;
            while (ii > 0 && h[(ii - 1) / 2] < kk) { h[ii] = h[(ii - 1) / 2]; ii = (ii - 1) / 2; WORK_ADD(S, MEM_LINE); }
            h[ii] = kk;
            continue;
        }
        scs_add(S, j);
    }
}

static int scs_best_remove(const Scs *S) {
    int top = S->heap[0];
    if (top != S->tabu || S->nc == 1) return top;
    int b = S->heap[1];
    if (S->nc > 2 && scs_better(S, S->heap[2], b)) b = S->heap[2];
    return b;
}

static int scs_choose(Scs *S, int i) {   // the column to add for the uncovered row i (the fallback step)
    int b = -1;
    WORK_ADD(S, 2 * MEM_LINE + (uint64_t)(S->roff[i + 1] - S->roff[i]) * (MEM_SEQ + MEM_LINE));
    for (long q = S->roff[i]; q < S->roff[i + 1]; q++) { int k = S->rcol[q]; if ((b < 0 || scs_better(S, k, b)) && scs_conf(S, k)) b = k; }
    if (b >= 0) return b;
    S->ccfall++;
    WORK_ADD(S, (uint64_t)(S->roff[i + 1] - S->roff[i]) * (MEM_SEQ + 2 * MEM_LINE));
    for (long q = S->roff[i]; q < S->roff[i + 1]; q++) { int k = S->rcol[q]; if (b < 0 || scs_better(S, k, b)) b = k; }
    return b;
}

// ------------------------------------------------------------------------------------------------------------ the joint pair step
// Step (iii): the relief of each in-C column by the add a. Fills rlist (S->rstamp marks this a) and returns its length.
static int scs_relief(Scs *S, int a) {
    int nr = 0;
    S->rstamp++;
    WORK_ADD(S, 2 * MEM_LINE);
    for (long p = S->coff[a]; p < S->coff[a + 1]; p++) {
        int i = S->crow[p];
        WORK_ADD(S, MEM_SEQ + 2 * MEM_LINE);                               // crow; cnt, csum
        if (S->cnt[i] != 1) continue;
        int b = (int)S->csum[i];
        if (S->rmark[b] != S->rstamp) { S->rmark[b] = S->rstamp; S->ramt[b] = 0; S->rlist[nr++] = b; WORK_ADD(S, 2 * MEM_LINE); }
        S->ramt[b] += S->w[i];
        WORK_ADD(S, MEM_LINE);
    }
    return nr;
}

// Step (iv): for the add a whose relief is in rlist[0..nr), the removal of least adjusted loss (-sc - relief), the column added last
// excepted. *loss gets that adjusted loss. -1 if no column may leave.
static int scs_best_pair_remove(Scs *S, int a, int nr, int64_t *loss) {
    int bb = -1; int64_t bl = 0;
    for (int t = 0; t < nr; t++) {
        int b = S->rlist[t];
        if (b == S->tabu && S->nc > 1) continue;
        int64_t l = -S->sc[b] - S->ramt[b];
        WORK_ADD(S, 2 * MEM_LINE);
        if (bb < 0 || l < bl || (l == bl && scs_better(S, b, bb))) { bb = b; bl = l; }
    }
    // the cheapest unrelieved column, best-first over the heap (its order is by unadjusted loss), at most JSCAN pops
    int nf = 0, pops = 0;
    if (S->nc > 0) S->fr[nf++] = 0;
    while (nf > 0 && pops < JSCAN) {
        int bi = 0;
        for (int t = 1; t < nf; t++) if (scs_better(S, S->heap[S->fr[t]], S->heap[S->fr[bi]])) bi = t;
        int p = S->fr[bi]; S->fr[bi] = S->fr[--nf]; pops++;
        int h = S->heap[p];
        WORK_ADD(S, 2 * MEM_LINE);
        if (h != a && !(h == S->tabu && S->nc > 1) && S->rmark[h] != S->rstamp) {
            int64_t l = -S->sc[h];
            if (bb < 0 || l < bl || (l == bl && scs_better(S, h, bb))) { bb = h; bl = l; }
            break;   // every later heap node has an unadjusted loss at least this one's
        }
        if (2 * p + 1 < S->nc) S->fr[nf++] = 2 * p + 1;
        if (2 * p + 2 < S->nc) S->fr[nf++] = 2 * p + 2;
    }
    *loss = bl;
    return bb;
}

// A walk can require the worst-case cost of each part to fit in advance (p-center).
static long scs_upd_most(const Scs *S) {
    long d = 0; while ((1L << d) <= S->nc + 2) d++;
    return MEM_LINE + 7 * MEM_LINE * d;
}
static long scs_change_most(const Scs *S, int j, int remove) {
    long upd = scs_upd_most(S), w = (remove ? 8 : 6) * MEM_LINE + upd;
    for (long p = S->coff[j]; p < S->coff[j + 1]; p++) {
        int i = S->crow[p], c = S->cnt[i] - remove;
        w += MEM_SEQ + 5 * MEM_LINE;
        if (c == 0) w += (remove ? 2 : 5) * MEM_LINE + (S->roff[i + 1] - S->roff[i]) * (MEM_SEQ + MEM_LINE);
        else if (c == 1) w += MEM_LINE + upd;
    }
    return w;
}

// Joint exchange or, without a pair, a two-stage step. With end < 0 use only the walk's own WORK_ADD limit.
static int scs_swap(Scs *S, long end) {
    int r = S->ulist[rng_below(&S->rng, S->nu)];
    long ra = S->roff[r], rb = S->roff[r + 1];
    int nca = 0;
    long draw = 2 * MEM_LINE + (rb - ra) * (MEM_SEQ + MEM_LINE);
    if (end >= 0 && !cap_fits(S->work, draw, end)) return 0;
    WORK_ADD(S, draw);
    for (long q = ra; q < rb; q++) { int k = S->rcol[q]; if (k != S->tabu_add || rb - ra == 1) S->cand[nca++] = k; }
    if (nca == 0) for (long q = ra; q < rb; q++) S->cand[nca++] = S->rcol[q];
    if (rng_below(&S->rng, 20) == 0) { S->cand[0] = S->cand[rng_below(&S->rng, nca)]; nca = 1; }
    int ba = -1, bb = -1; int64_t bv = 0;
    for (int t = 0; t < nca; t++) {
        int a = S->cand[t];
        if (end >= 0) {
            long most = 2 * MEM_LINE + (S->coff[a + 1] - S->coff[a]) * (MEM_SEQ + 2 * MEM_LINE);
            for (long p = S->coff[a]; p < S->coff[a + 1]; p++) if (S->cnt[S->crow[p]] == 1) most += 3 * MEM_LINE;
            if (!cap_fits(S->work, most, end)) return 0;
        }
        int nr = scs_relief(S, a);
        if (end >= 0 && !cap_fits(S->work, (long)(nr + JSCAN) * 2 * MEM_LINE, end)) return 0;
        int64_t loss;
        int b = scs_best_pair_remove(S, a, nr, &loss);
        if (b < 0) continue;
        int64_t v = S->sc[a] - loss;                                     // the fall of the uncovered weight if (a, b) is made
        if (ba < 0 || v > bv || (v == bv && scs_better(S, a, ba))) { ba = a; bb = b; bv = v; }
    }
    if (ba >= 0) {
        if (end >= 0 && !cap_fits(S->work, scs_change_most(S, ba, 0), end)) return 0;
        scs_add(S, ba);
        if (end >= 0 && !cap_fits(S->work, scs_change_most(S, bb, 1), end)) return 0;
        scs_remove(S, bb);
        if (end >= 0 && !cap_fits(S->work, 2 * MEM_LINE + scs_upd_most(S), end)) return 0;
        WORK_ADD(S, 2 * MEM_LINE);
    } else {
        S->ccfall++;
        bb = scs_best_remove(S);
        if (end >= 0 && !cap_fits(S->work, scs_change_most(S, bb, 1), end)) return 0;
        scs_remove(S, bb);
        int i = S->ulist[rng_below(&S->rng, S->nu)];
        if (end >= 0) {
            long w = 2 * MEM_LINE + (S->roff[i + 1] - S->roff[i]) * (2 * MEM_SEQ + 3 * MEM_LINE);
            for (long q = S->roff[i]; q < S->roff[i + 1]; q++) {
                int k = S->rcol[q]; w += MEM_LINE + (S->coff[k + 1] - S->coff[k]) * (MEM_SEQ + MEM_LINE);
            }
            if (!cap_fits(S->work, w, end)) return 0;
        }
        ba = scs_choose(S, i);
        if (end >= 0 && !cap_fits(S->work, scs_change_most(S, ba, 0) + scs_upd_most(S), end)) return 0;
        scs_add(S, ba);
    }
    S->ts[ba] = S->ts[bb] = S->step; scs_update(S, ba);
    S->tabu = ba; S->tabu_add = bb;
    S->step++;
    return 1;
}

static void scs_step(Scs *S) {
    int nu = S->nu;
    scs_swap(S, -1);
    if (S->nu >= nu) scs_bump(S, S->ulist[rng_below(&S->rng, S->nu)]);
}

static void scs_drop(Scs *S) {   // at a cover, a uniformly drawn column leaves
    WORK_ADD(S, 2 * MEM_LINE);
    int v = S->heap[rng_below(&S->rng, S->nc)];
    scs_remove(S, v);
    S->tabu_add = v; S->drops++;
}

// The incidence and uncovered list. Returns -1 for a bare row or -2 if the incidence cannot fit.
static long scs_rows(Scs *P, int m, int n, long nnz, const int *ri, const int *cj, uint64_t budget) {
    Scs S = {0};
    S.work = (uint64_t)nnz * (4 * MEM_SEQ + 4 * MEM_LINE) + (uint64_t)(m + n) * (3 * MEM_SEQ8);
    if (budget && S.work > budget) return -2;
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
    long ret = 0;
    for (int i = 0; i < m; i++) if (S.roff[i + 1] == S.roff[i]) ret = -1;
    S.inc = calloc(n, sizeof(int)); S.cnt = calloc(m, sizeof(int));
    S.ulist = malloc((m ? m : 1) * sizeof(int)); S.upos = malloc((m ? m : 1) * sizeof(int));
    *P = S;
    return ret;
}

static void scs_workspace(Scs *S, int maxrow, uint64_t seed) {
    int m = S->m, n = S->n;
    S->csum = calloc(m, sizeof(int64_t));
    S->sc = calloc(n, sizeof(int64_t));
    S->w = malloc((m ? m : 1) * sizeof(int64_t));
    for (int i = 0; i < m; i++) S->w[i] = SCS_W0;
    S->ts = calloc(n, sizeof(long));
    S->heap = malloc(n * sizeof(int)); S->hpos = malloc(n * sizeof(int));
    S->rmark = calloc(n ? n : 1, sizeof(long)); S->ramt = calloc(n ? n : 1, sizeof(int64_t)); S->rlist = malloc((n ? n : 1) * sizeof(int));
    S->cand = malloc((size_t)maxrow * sizeof(int)); S->fr = malloc((2 * JSCAN + 2) * sizeof(int));
    scs_conf_init(S);
    S->tabu = S->tabu_add = -1;
    S->rng = (seed << 1) | 1;
}

static long scs_open(Scs *P, int m, int n, long nnz, const int *ri, const int *cj, uint64_t seed, uint64_t budget) {
    long ret = scs_rows(P, m, n, nnz, ri, cj, budget);
    if (ret) return ret;
    int maxrow = 1;
    for (int i = 0; i < m; i++) if (P->roff[i + 1] - P->roff[i] > maxrow) maxrow = (int)(P->roff[i + 1] - P->roff[i]);
    scs_workspace(P, maxrow, seed);
    return 0;
}

static void scs_close(Scs *S) {
    free(S->roff); free(S->coff); free(S->rcol); free(S->crow); free(S->inc); free(S->cnt); free(S->csum); free(S->sc); free(S->w);
    free(S->rtouch); free(S->crem); free(S->ts); free(S->ulist); free(S->upos); free(S->heap); free(S->hpos);
    free(S->rmark); free(S->ramt); free(S->rlist); free(S->cand); free(S->fr);
}

// At expiry the open parts need only scs_greedy's first-column rule and dom_trim. Keep the same
// uncovered-list order. With all stamps equal, redundant columns leave in ascending index order.
int pfa_setcover_complete(int m, int n, long nnz, const int *ri, const int *cj, int *done) {
    Scs S = {0};
    if (scs_rows(&S, m, n, nnz, ri, cj, 0)) { scs_close(&S); return -1; }
    for (int i = 0; i < m; i++) if (!done[S.rcol[S.roff[i]]]) scs_uncover(&S, i);
    while (S.nu) {
        int j = S.rcol[S.roff[S.ulist[0]]];
        S.inc[j] = 1;
        for (long p = S.coff[j]; p < S.coff[j + 1]; p++) {
            int i = S.crow[p];
            if (!S.cnt[i]++) scs_covered(&S, i);
        }
    }
    for (int j = 0; j < n; j++) if (S.inc[j]) {
        for (long p = S.coff[j]; p < S.coff[j + 1]; p++) if (S.cnt[S.crow[p]] == 1) { done[j] = 1; break; }
        if (!done[j]) for (long p = S.coff[j]; p < S.coff[j + 1]; p++) S.cnt[S.crow[p]]--;
    }
    scs_close(&S);
    return 0;
}

// The weighted exchange
// Columns of unequal costs: the decision form on cost. A step draws an uncovered row r and adds its column of most gain per
// cost (configuration checking first, the column removed last excepted unless r has no other; ties to the older), then removes
// the column of least loss per cost (the column just added excepted, ties to the older) while C's cost is at least the best
// cover's; every row still uncovered gains 1 in weight. At a cover the run records it and removes the column of least loss
// per cost until C's cost is below it.
static inline int scs_ratio_better(const Scs *S, const int64_t *c, int a, int b) {   // sc[a]/c[a] above sc[b]/c[b]; ties to the older
    __int128 l = (__int128)S->sc[a] * c[b], r = (__int128)S->sc[b] * c[a];
    if (l != r) return l > r;
    if (S->ts[a] != S->ts[b]) return S->ts[a] < S->ts[b];
    return a < b;
}
static int scs_cheapest_loss(Scs *S, const int64_t *c, int keep) {   // the in-C column of least loss per cost, keep excepted
    int b = -1;
    WORK_ADD(S, (uint64_t)S->nc * (MEM_SEQ + 2 * MEM_LINE));
    for (int p = 0; p < S->nc; p++) { int j = S->heap[p]; if (j != keep && (b < 0 || scs_ratio_better(S, c, j, b))) b = j; }
    return b;
}
static int scs_bump_all(Scs *S, long end) {   // p-center charges the row draw as well
    for (int u = 0; u < S->nu; u++) {
        int i = S->ulist[u];
        long cost = (end < 0 ? 2 : 3) * MEM_LINE + (S->roff[i + 1] - S->roff[i]) * (MEM_SEQ + MEM_LINE);
        if (end >= 0 && !cap_fits(S->work, cost, end)) return 0;
        S->w[i] += 1; S->bumps++;
        WORK_ADD(S, cost);
        for (long q = S->roff[i]; q < S->roff[i + 1]; q++) S->sc[S->rcol[q]] += 1;
    }
    return 1;
}

// The incumbent and the figures to publish survive a cut anywhere in the working state.
typedef struct {
    int64_t best, value, greedy;
    long best_step, start, covers, uncovered;
    uint64_t setup;
} ScsResult;

static void scs_walk(Scs *S, const int64_t *cost, uint64_t budget, int64_t target, const int *start,
                     int *best_out, ScsResult *R) {
    S->limit.end = budget;
    if (setjmp(S->limit.stop)) return;
    if (start) for (int j = 0; j < S->n; j++) S->inc[j] = start[j] != 0;
    scs_rescore(S);
    if (start && !cost) { R->start = S->nc; R->covers = S->nu == 0; }
    scs_greedy(S);
    int64_t K = 0;
    if (cost) { for (int j = 0; j < S->n; j++) if (S->inc[j]) K += cost[j]; }
    else K = S->nc;
    R->greedy = K; R->setup = S->work;
    int last_out = -1;
    for (;;) {
        R->value = K; R->uncovered = S->nu;
        if (S->nu == 0) {
            if (K < R->best) {
                WORK_ADD(S, (uint64_t)S->n * (2 * MEM_SEQ));
                memcpy(best_out, S->inc, (size_t)S->n * sizeof *best_out);
                R->best = K; R->best_step = S->step;
            }
            if (K <= target || !budget || (!cost && K <= 1)) break;
            if (!cost) { scs_drop(S); K = S->nc; }
            else while (K >= R->best && S->nc > 0) {
                int v = scs_cheapest_loss(S, cost, -1);
                scs_remove(S, v); K -= cost[v]; S->ts[v] = S->step; S->drops++; last_out = v;
            }
            continue;
        }
        if (S->work >= budget || ((S->step & 1023) == 0 && scs_late())) break;
        if (!cost) { scs_step(S); K = S->nc; continue; }
        int r = S->ulist[rng_below(&S->rng, S->nu)], a = -1, any = -1;
        long ra = S->roff[r], rb = S->roff[r + 1];
        WORK_ADD(S, 2 * MEM_LINE + (uint64_t)(rb - ra) * (MEM_SEQ + 2 * MEM_LINE));
        for (long q = ra; q < rb; q++) {
            int k = S->rcol[q];
            if (k == last_out && rb - ra > 1) continue;
            if (any < 0 || scs_ratio_better(S, cost, k, any)) any = k;
            if ((a < 0 || scs_ratio_better(S, cost, k, a)) && scs_conf(S, k)) a = k;
        }
        if (a < 0) { a = any >= 0 ? any : S->rcol[ra]; S->ccfall++; }
        scs_add(S, a); K += cost[a]; S->ts[a] = S->step; scs_update(S, a);
        while (K >= R->best && S->nc > 1) {
            int v = scs_cheapest_loss(S, cost, a);
            if (v < 0) break;
            scs_remove(S, v); K -= cost[v]; S->ts[v] = S->step; last_out = v;
        }
        S->step++;
        scs_bump_all(S, -1);
    }
}

// Minimum cover of the kernel (ri, cj), from start or the greedy. A zero budget requests the completed start alone.
// Returns -1 for an empty row, -2 when a positive budget cannot pay for the start. Stats are steps, best cost,
// best step, greedy cost, configuration fallbacks, drops, uncovered rows, current cost, work, start size and
// feasibility (unit costs only), bumps and setup work.
static long scs_exchange(int m, int n, long nnz, const int *ri, const int *cj, const int64_t *cost, uint64_t seed,
                         uint64_t budget, int64_t target, const int *start, int *best_out, double *stats) {
    Scs S = {0};
    long ret = scs_open(&S, m, n, nnz, ri, cj, seed, budget);
    S.cpu_end = scs_cpu_end;
    ScsResult R = {.best = INT64_MAX, .start = -1, .covers = -1};
    if (!ret) {
        scs_walk(&S, cost, budget, target, start, best_out, &R);
        ret = R.best == INT64_MAX ? -2 : R.best;
    }
    if (stats) {
        double st[13] = {S.step, ret, R.best_step, R.greedy, S.ccfall, S.drops, R.uncovered, R.value, S.work,
                         R.start, R.covers, S.bumps, R.setup};
        memcpy(stats, st, sizeof st);
    }
    scs_close(&S);
    return ret;
}

long pfa_setcover_swap(int m, int n, long nnz, const int *ri, const int *cj, uint64_t seed, uint64_t budget, long target,
                       const int *start, int *best_out, double *stats) {
    return scs_exchange(m, n, nnz, ri, cj, NULL, seed, budget, target, start, best_out, stats);
}

long pfa_setcover_wswap(int m, int n, long nnz, const int *ri, const int *cj, const int64_t *cost, uint64_t seed, uint64_t budget,
                        int64_t target, const int *start, int *best_out, double *stats) {
    return scs_exchange(m, n, nnz, ri, cj, cost, seed, budget, target, start, best_out, stats);
}

// The most columns in one connected part of the kernel of m rows and n columns given by nnz entries (ri[e], cj[e]): the parts by
// union-find over each row's columns.
static int scs_root(int *up, int j) { while (up[j] != j) j = up[j] = up[up[j]]; return j; }
long pfa_setcover_largest_part(int m, int n, long nnz, const int *ri, const int *cj) {
    int *up = malloc((n ? n : 1) * sizeof(int)), *first = malloc((m ? m : 1) * sizeof(int));
    long *size = calloc(n ? n : 1, sizeof(long)), most = 0;
    for (int j = 0; j < n; j++) up[j] = j;
    for (int i = 0; i < m; i++) first[i] = -1;
    for (long e = 0; e < nnz; e++) {
        int k = scs_root(up, cj[e]);
        if (first[ri[e]] < 0) { first[ri[e]] = k; continue; }
        int r = scs_root(up, first[ri[e]]);
        if (r != k) up[k] = r;
    }
    for (int j = 0; j < n; j++) { long t = ++size[scs_root(up, j)]; if (t > most) most = t; }
    free(up); free(first); free(size);
    return most;
}

// Small parts solved exactly (Root's exact solve of small components, an import, by depth-first search): each connected part of at
// most k <= 64 columns, its rows as bit masks over its columns. A node takes the uncovered row with the fewest columns still allowed
// and branches on each (a column tried is barred from its later siblings); it is cut when its size plus a bound (uncovered rows
// pairwise disjoint in their allowed columns, scanned fewest-first) reaches the best. A part whose search passes `nodes` nodes stays
// open, and no part is searched once the parts' nodes pass `total` or the deadline (pfa_setcover_deadline) has passed. out[j]:
// 0 open, 1 closed and in its part's optimum, 2 closed and out. Returns the parts closed.
typedef struct { const uint64_t *mk; int nr; long nodes, cap; int best; uint64_t bestc; WorkClock clock; } Sxp;
static void sxp_dfs(Sxp *X, uint64_t C, uint64_t F, int k) {
    if (++X->nodes > X->cap) return;
    // Charge a full row scan per node for clock polling. A cut leaves the whole part open.
    if (work_late(&X->clock, (uint64_t)X->nodes * X->nr)) { X->cap = 0; return; }
    int pick = -1, pc = 65, lb = 0; uint64_t used = 0;
    for (int r = 0; r < X->nr; r++) {
        if (X->mk[r] & C) continue;
        uint64_t av = X->mk[r] & ~F;
        if (!av) return;   // a row no allowed column covers
        int c = __builtin_popcountll(av);
        if (c < pc) { pc = c; pick = r; }
        if (!(av & used)) { lb++; used |= av; }
    }
    if (pick < 0) { if (k < X->best) { X->best = k; X->bestc = C; } return; }
    if (k + lb >= X->best) return;
    for (uint64_t av = X->mk[pick] & ~F; av && X->nodes <= X->cap; av &= av - 1) {
        uint64_t b = av & -av;
        sxp_dfs(X, C | b, F, k + 1);
        F |= b;
    }
}
long pfa_setcover_small_parts(int m, int n, long nnz, const int *ri, const int *cj, int k, long nodes, long total, int *out) {
    int *up = malloc((n ? n : 1) * sizeof(int)), *first = malloc((m ? m : 1) * sizeof(int));
    for (int j = 0; j < n; j++) { up[j] = j; out[j] = 0; }
    for (int i = 0; i < m; i++) first[i] = -1;
    for (long e = 0; e < nnz; e++) {
        int r = scs_root(up, cj[e]);
        if (first[ri[e]] < 0) { first[ri[e]] = r; continue; }
        int q = scs_root(up, first[ri[e]]);
        if (q != r) up[r] = q;
    }
    long *cs = calloc((size_t)n + 1, sizeof(long)), *rs = calloc((size_t)n + 1, sizeof(long));   // per root: columns, rows (offsets)
    for (int j = 0; j < n; j++) cs[scs_root(up, j) + 1]++;
    for (int i = 0; i < m; i++) if (first[i] >= 0) rs[scs_root(up, first[i]) + 1]++;
    for (int j = 0; j < n; j++) { cs[j + 1] += cs[j]; rs[j + 1] += rs[j]; }
    int *pc = malloc((n ? n : 1) * sizeof(int)), *pr = malloc((m ? m : 1) * sizeof(int)), *loc = malloc((n ? n : 1) * sizeof(int));
    long *ac = malloc(((size_t)n + 1) * sizeof(long)), *ar = malloc(((size_t)n + 1) * sizeof(long));
    memcpy(ac, cs, ((size_t)n + 1) * sizeof(long)); memcpy(ar, rs, ((size_t)n + 1) * sizeof(long));
    for (int j = 0; j < n; j++) { int r = scs_root(up, j); loc[j] = (int)(ac[r] - cs[r]); pc[ac[r]++] = j; }
    for (int i = 0; i < m; i++) if (first[i] >= 0) { int r = scs_root(up, first[i]); pr[ar[r]++] = i; }
    long *roff = calloc((size_t)m + 1, sizeof(long));
    for (long e = 0; e < nnz; e++) roff[ri[e] + 1]++;
    for (int i = 0; i < m; i++) roff[i + 1] += roff[i];   // entries ascending by row: row i is [roff[i], roff[i + 1])
    uint64_t *mk = malloc((2 * (size_t)m + 1) * sizeof(uint64_t));
    long closed = 0, spent = 0;
    for (int r = 0; r < n && spent <= total; r++) {
        long nc = cs[r + 1] - cs[r], nr = rs[r + 1] - rs[r];
        if (nc == 0 || nc > k || nc > 64) continue;
        if (scs_late()) break;
        // Stable counting sort by mask size keeps the first row of each size first in the search.
        int end[65] = {0};
        uint64_t *raw = mk + nr;
        for (long t = 0; t < nr; t++) {
            int i = pr[rs[r] + t]; uint64_t v = 0;
            for (long e = roff[i]; e < roff[i + 1]; e++) v |= 1ULL << loc[cj[e]];
            raw[t] = v;
            end[__builtin_popcountll(v)]++;
        }
        for (int i = 1; i <= nc; i++) end[i] += end[i - 1];
        for (long t = nr; t-- > 0;) mk[--end[__builtin_popcountll(raw[t])]] = raw[t];
        Sxp X = { mk, (int)nr, 0, nodes, (int)nc + 1, 0, {scs_cpu_end, 65536} };
        sxp_dfs(&X, 0, 0, 0);
        spent += X.nodes;
        if (X.nodes > X.cap || X.best > nc) continue;
        for (long t = 0; t < nc; t++) out[pc[cs[r] + t]] = (X.bestc >> t & 1) ? 1 : 2;
        closed++;
    }
    free(up); free(first); free(cs); free(rs); free(pc); free(pr); free(loc); free(ac); free(ar); free(roff); free(mk);
    return closed;
}
