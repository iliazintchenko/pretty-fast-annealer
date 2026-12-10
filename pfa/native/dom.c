// Minimum dominating set on setcover()'s kernel (a row per vertex left after the presolve, a column per candidate): setcover_swap.c's
// exchange (Scs: weighted rows, the joint pair move, the bump) as a walk of the loop in slices. The kernel's connected parts are
// independent, so the best is kept per part: a part covered with fewer columns than its record replaces that part of the best (the
// best's size the sum of the records). The decision form per part: when a step lowers a part's record, one of that part's columns
// drawn uniformly leaves; at a cover of every row one column drawn uniformly leaves. A part whose steps since its record fell (or
// since that drop took one of its columns) reach DOM_REST per column goes back to its record, so the walk leaves the parts it cannot
// lower (else every part ever lowered holds uncovered rows and takes steps) and the drop at a cover picks the next; not a part that
// holds every uncovered row (its rest would free no steps for another, only restart it). The fold with the run's best keeps the columns
// both bests hold (after each part of the run's best below the walk's record is taken), completes them by the greedy under the walk's
// present row weights, drops columns whose rows are all covered twice, and goes on from that cover. The walk reaches a new state
// (a fold's or a take's) column by column from where it is, and the greedy reads only the uncovered rows' columns, so the move
// costs what the two states differ by. Each part lists its columns changed since its record, so a record or a rest costs what
// changed, not the part's size. Work is counted in common.c's units (scs_* count their own).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    Scs S;
    int *best;          // the walk's best cover
    long bsize;         // its size, the sum of pbest
    int np;             // parts
    long *pbest;        // each part's record
    long *poff; int *pcol;   // each part's columns
    long *pidle;        // each part's steps since its record last fell or a drop at a cover took one of its columns
    long folds, fold_falls, takes, pdrops, rests;
} Dom;

#define DOM_REST 64     // a part whose steps since then reach this many per column goes back to its record

static void dom_clean(Dom *D, int c) {   // part c's list emptied (its columns as in its record)
    Scs *S = &D->S;
    for (int j = S->dhead[c], k; j >= 0; j = k) { k = S->dnext[j]; S->dnext[j] = -2; S->work += MEM_LINE; }
    S->dhead[c] = -1;
}

static void dom_part(Dom *D, int c) {   // part c into the best when covered below its record: its changed columns copied
    Scs *S = &D->S;
    S->work += 2 * MEM_LINE;
    if (S->punc[c] || S->pcnt[c] >= D->pbest[c]) return;
    for (int j = S->dhead[c]; j >= 0; j = S->dnext[j]) { D->best[j] = S->inc[j]; S->work += 2 * MEM_LINE; }
    dom_clean(D, c);
    D->bsize += S->pcnt[c] - D->pbest[c]; D->pbest[c] = S->pcnt[c]; D->pidle[c] = 0;
}

static void dom_rest(Dom *D, int c) {   // part c back to its record's columns: its changed columns reverted
    Scs *S = &D->S;
    for (int j = S->dhead[c]; j >= 0; j = S->dnext[j]) { if (S->inc[j] && !D->best[j]) scs_remove(S, j); }
    for (int j = S->dhead[c]; j >= 0; j = S->dnext[j]) { if (!S->inc[j] && D->best[j]) scs_add(S, j); S->work += 2 * MEM_LINE; }
    dom_clean(D, c);
    if (S->tabu >= 0 && S->cpart[S->tabu] == c) S->tabu = -1;
    if (S->tabu_add >= 0 && S->cpart[S->tabu_add] == c) S->tabu_add = -1;
    D->pidle[c] = 0; D->rests++;
}

static void dom_step_part(Dom *D, int c) {   // a part's record after a step; when it falls, one of its columns leaves
    Scs *S = &D->S; long b0 = D->pbest[c];
    dom_part(D, c);
    if (D->pbest[c] < b0 && S->pcnt[c] > 1) {
        long nc = D->poff[c + 1] - D->poff[c]; int v;
        do { v = D->pcol[D->poff[c] + (long)rng_below(&S->rng, nc)]; S->work += 2 * MEM_LINE; } while (!S->inc[v]);
        scs_remove(S, v);
        S->tabu_add = v;
        D->pdrops++;
    }
}

static void dom_record(Dom *D) {   // every part
    for (int c = 0; c < D->np; c++) dom_part(D, c);
}

static void dom_trim(Scs *S) {   // columns whose leaving uncovers no row leave, the heap's best first
    while (S->nc > 1 && S->sc[S->heap[0]] == 0) scs_remove(S, S->heap[0]);
}

// The walk on the kernel, from the greedy (cut at process CPU time cpu_end > 0: each row then left takes its first column).
void *pfa_dom_new(int m, int n, long nnz, const int *ri, const int *cj, uint64_t seed, double cpu_end) {
    Dom *D = calloc(1, sizeof(Dom)); Scs *S = &D->S;
    S->m = m; S->n = n; S->cpu_end = cpu_end;
    S->roff = calloc(m + 1, sizeof(long)); S->coff = calloc(n + 1, sizeof(long));
    S->rcol = malloc((nnz ? nnz : 1) * sizeof(int)); S->crow = malloc((nnz ? nnz : 1) * sizeof(int));
    for (long e = 0; e < nnz; e++) { S->roff[ri[e] + 1]++; S->coff[cj[e] + 1]++; }
    for (int i = 0; i < m; i++) S->roff[i + 1] += S->roff[i];
    for (int j = 0; j < n; j++) S->coff[j + 1] += S->coff[j];
    long *fr = malloc((m + 1) * sizeof(long)), *fc = malloc((n + 1) * sizeof(long));
    memcpy(fr, S->roff, (m + 1) * sizeof(long)); memcpy(fc, S->coff, (n + 1) * sizeof(long));
    for (long e = 0; e < nnz; e++) { S->rcol[fr[ri[e]]++] = cj[e]; S->crow[fc[cj[e]]++] = ri[e]; }
    free(fr); free(fc);
    S->work += (uint64_t)nnz * (4 * MEM_SEQ + 4 * MEM_LINE) + (uint64_t)(m + n) * (3 * MEM_SEQ8);
    S->inc = calloc(n, sizeof(int)); S->cnt = calloc(m, sizeof(int)); S->csum = calloc(m, sizeof(int64_t));
    S->sc = calloc(n, sizeof(int64_t));
    S->w = malloc((m ? m : 1) * sizeof(int64_t));
    for (int i = 0; i < m; i++) S->w[i] = SCS_W0;
    S->ts = calloc(n, sizeof(long)); S->ulist = malloc((m ? m : 1) * sizeof(int)); S->upos = malloc((m ? m : 1) * sizeof(int));
    S->heap = malloc(n * sizeof(int)); S->hpos = malloc(n * sizeof(int));
    int maxrow = 1;
    for (int i = 0; i < m; i++) if (S->roff[i + 1] - S->roff[i] > maxrow) maxrow = (int)(S->roff[i + 1] - S->roff[i]);
    S->rmark = calloc(n ? n : 1, sizeof(long)); S->ramt = calloc(n ? n : 1, sizeof(int64_t)); S->rlist = malloc((n ? n : 1) * sizeof(int));
    S->cand = malloc((size_t)maxrow * sizeof(int)); S->fr = malloc((2 * JSCAN + 2) * sizeof(int));
    scs_conf_init(S);
    S->tabu = -1; S->tabu_add = -1;
    S->rng = (seed << 1) | 1;
    D->best = calloc(n, sizeof(int));
    int *up = malloc(n * sizeof(int)), *pid = malloc(n * sizeof(int));   // the parts by union-find over each row's columns
    for (int j = 0; j < n; j++) up[j] = j;
    for (int i = 0; i < m; i++) {
        int r0 = S->rcol[S->roff[i]];
        while (up[r0] != r0) r0 = up[r0] = up[up[r0]];
        for (long q = S->roff[i] + 1; q < S->roff[i + 1]; q++) {
            int k = S->rcol[q];
            while (up[k] != k) k = up[k] = up[up[k]];
            if (k != r0) up[k] = r0;
        }
    }
    D->np = 0;
    for (int j = 0; j < n; j++) { int k = j; while (up[k] != k) k = up[k]; pid[j] = k == j ? D->np++ : -1; }
    S->cpart = malloc(n * sizeof(int)); S->rpart = malloc((m ? m : 1) * sizeof(int));
    for (int j = 0; j < n; j++) { int k = j; while (up[k] != k) k = up[k]; S->cpart[j] = pid[k]; }
    for (int i = 0; i < m; i++) S->rpart[i] = S->cpart[S->rcol[S->roff[i]]];
    free(up); free(pid);
    D->poff = calloc(D->np + 1, sizeof(long)); D->pcol = malloc(n * sizeof(int));
    for (int j = 0; j < n; j++) D->poff[S->cpart[j] + 1]++;
    for (int c = 0; c < D->np; c++) D->poff[c + 1] += D->poff[c];
    long *at = malloc((D->np + 1) * sizeof(long)); memcpy(at, D->poff, (D->np + 1) * sizeof(long));
    for (int j = 0; j < n; j++) D->pcol[at[S->cpart[j]]++] = j;
    free(at);
    S->punc = calloc(D->np, sizeof(long)); S->pcnt = calloc(D->np, sizeof(long)); D->pidle = calloc(D->np, sizeof(long));
    S->dnext = malloc(n * sizeof(int)); S->dhead = malloc((D->np ? D->np : 1) * sizeof(int));   // every column on its part's list
    for (int c = 0; c < D->np; c++) S->dhead[c] = -1;
    for (int j = n - 1; j >= 0; j--) { S->dnext[j] = S->dhead[S->cpart[j]]; S->dhead[S->cpart[j]] = j; }
    D->pbest = malloc(D->np * sizeof(long));
    for (int c = 0; c < D->np; c++) D->pbest[c] = D->poff[c + 1] - D->poff[c] + 1;
    D->bsize = (long)n + D->np;
    S->work += (uint64_t)nnz * (MEM_SEQ + 2 * MEM_LINE) + (uint64_t)n * (6 * MEM_LINE) + (uint64_t)m * (2 * MEM_LINE);
    scs_rescore(S);
    scs_greedy(S);
    dom_trim(S);
    dom_record(D);
    return D;
}

static void *dom_dup(const void *p, size_t k) { void *q = malloc(k ? k : 1); memcpy(q, p, k); return q; }

// A copy of walk h with its rng drawn afresh from seed (equal to pfa_dom_new on h's kernel with that seed, when h has not walked).
void *pfa_dom_copy(void *h, uint64_t seed) {
    const Dom *A = h; const Scs *T = &A->S;
    size_t m = (size_t)T->m, n = (size_t)T->n, np = (size_t)A->np, nnz = (size_t)T->roff[m], maxrow = 1;
    for (size_t i = 0; i < m; i++) if ((size_t)(T->roff[i + 1] - T->roff[i]) > maxrow) maxrow = (size_t)(T->roff[i + 1] - T->roff[i]);
    Dom *D = malloc(sizeof(Dom)); *D = *A; Scs *S = &D->S;
    S->roff = dom_dup(T->roff, (m + 1) * sizeof(long)); S->coff = dom_dup(T->coff, (n + 1) * sizeof(long));
    S->rcol = dom_dup(T->rcol, nnz * sizeof(int)); S->crow = dom_dup(T->crow, nnz * sizeof(int));
    S->inc = dom_dup(T->inc, n * sizeof(int)); S->cnt = dom_dup(T->cnt, m * sizeof(int)); S->csum = dom_dup(T->csum, m * sizeof(int64_t));
    S->sc = dom_dup(T->sc, n * sizeof(int64_t)); S->w = dom_dup(T->w, m * sizeof(int64_t));
    S->rtouch = dom_dup(T->rtouch, m * sizeof(long)); S->crem = dom_dup(T->crem, n * sizeof(long)); S->ts = dom_dup(T->ts, n * sizeof(long));
    S->ulist = dom_dup(T->ulist, m * sizeof(int)); S->upos = dom_dup(T->upos, m * sizeof(int));
    S->heap = dom_dup(T->heap, n * sizeof(int)); S->hpos = dom_dup(T->hpos, n * sizeof(int));
    S->rmark = dom_dup(T->rmark, n * sizeof(long)); S->ramt = dom_dup(T->ramt, n * sizeof(int64_t)); S->rlist = dom_dup(T->rlist, n * sizeof(int));
    S->cand = dom_dup(T->cand, maxrow * sizeof(int)); S->fr = dom_dup(T->fr, (2 * JSCAN + 2) * sizeof(int));
    S->cpart = dom_dup(T->cpart, n * sizeof(int)); S->rpart = dom_dup(T->rpart, m * sizeof(int));
    S->punc = dom_dup(T->punc, np * sizeof(long)); S->pcnt = dom_dup(T->pcnt, np * sizeof(long));
    S->dnext = dom_dup(T->dnext, n * sizeof(int)); S->dhead = dom_dup(T->dhead, np * sizeof(int));
    D->best = dom_dup(A->best, n * sizeof(int)); D->pbest = dom_dup(A->pbest, np * sizeof(long));
    D->poff = dom_dup(A->poff, (np + 1) * sizeof(long)); D->pcol = dom_dup(A->pcol, n * sizeof(int)); D->pidle = dom_dup(A->pidle, np * sizeof(long));
    S->rng = (seed << 1) | 1;
    return D;
}

// The walk for `left` counted work; returns its best size.
long pfa_dom_slice(void *h, long left) {
    Dom *D = h; Scs *S = &D->S;
    uint64_t end = S->work + (uint64_t)(left > 0 ? left : 1);
    for (;;) {
        if (S->nu == 0) {
            if (S->nc <= 1) { S->work = end; break; }   // no smaller cover: the slice is spent
            int v = S->heap[rng_below(&S->rng, S->nc)];   // one level down: a column drawn uniformly from C leaves
            S->work += 2 * MEM_LINE;
            D->pidle[S->cpart[v]] = 0;
            scs_remove(S, v);
            S->tabu_add = v;
            S->drops++;
            continue;
        }
        if (S->work >= end) break;
        int nu0 = S->nu;
        if (scs_joint_step(S) < 0) {   // no column may leave: the two-stage step
            S->ccfall++;
            int rv = scs_best_remove(S);
            scs_remove(S, rv);
            int i = S->ulist[rng_below(&S->rng, S->nu)];
            int av = scs_choose(S, i);
            scs_add(S, av);
            S->ts[av] = S->ts[rv] = S->step; scs_update(S, av);
            S->tabu = av; S->tabu_add = rv;
        }
        S->step++;
        if (S->nu >= nu0) scs_bump(S);
        int ca = S->cpart[S->tabu], cb = S->cpart[S->tabu_add];   // the parts of the column added and the column removed
        dom_step_part(D, ca);
        if (cb != ca) dom_step_part(D, cb);
        if (++D->pidle[ca] >= DOM_REST * (D->poff[ca + 1] - D->poff[ca]) && S->punc[ca] < S->nu
            && (S->punc[ca] || S->pcnt[ca] > D->pbest[ca])) dom_rest(D, ca);
    }
    return D->bsize;
}

static void dom_go(Dom *D, const int *a, const int *b) {   // the walk to the columns in a (and in b, unless NULL), completed and trimmed
    Scs *S = &D->S; long k = 0;
    for (int j = 0; j < S->n; j++) if (S->inc[j] && !(a[j] && (!b || b[j]))) scs_remove(S, j);
    for (int j = 0; j < S->n; j++) if (!S->inc[j] && a[j] && (!b || b[j])) scs_add(S, j);
    S->work += (uint64_t)S->n * (4 * MEM_SEQ);
    S->rstamp++;   // the uncovered rows' columns, once each (rmark is the relief's, stamped afresh)
    for (int t = 0; t < S->nu; t++) {
        int i = S->ulist[t];
        for (long q = S->roff[i]; q < S->roff[i + 1]; q++) { int j = S->rcol[q]; if (S->rmark[j] != S->rstamp) { S->rmark[j] = S->rstamp; S->rlist[k++] = j; } }
        S->work += MEM_LINE + (uint64_t)(S->roff[i + 1] - S->roff[i]) * (MEM_SEQ + MEM_LINE);
    }
    scs_greedy_on(S, S->rlist, k);
    dom_trim(S);
    S->tabu = -1; S->tabu_add = -1;
}

// The fold with x (n ints, the run's best, a cover): first each part where x holds fewer columns than the walk's record takes x's
// columns there (a part's rows are covered by its own columns alone); then the child. Returns 1 when either lowered the walk's best,
// else 0 (the walk then goes on from the child); 0 at once when x equals the walk's best.
int pfa_dom_fold(void *h, const int *x) {
    Dom *D = h; Scs *S = &D->S; int differ = 0;
    long b0 = D->bsize;
    for (int c = 0; c < D->np; c++) {
        long k = 0;
        for (long q = D->poff[c]; q < D->poff[c + 1]; q++) k += x[D->pcol[q]] != 0;
        if (k < D->pbest[c]) {   // the part's columns where the record now differs from the walk go onto its list
            for (long q = D->poff[c]; q < D->poff[c + 1]; q++) { int j = D->pcol[q]; D->best[j] = x[j] != 0; if (D->best[j] != S->inc[j]) scs_dirty(S, j); }
            D->bsize += k - D->pbest[c]; D->pbest[c] = k;
        }
    }
    S->work += (uint64_t)S->n * (MEM_SEQ + 3 * MEM_LINE);
    for (int j = 0; j < S->n && !differ; j++) differ = (D->best[j] != 0) != (x[j] != 0);
    S->work += (uint64_t)S->n * (2 * MEM_SEQ);
    if (!differ) return D->bsize < b0;
    dom_go(D, D->best, x);
    D->folds++;
    dom_record(D);
    if (D->bsize < b0) { D->fold_falls++; return 1; }
    return 0;
}

// x (n ints, size s) taken as the walk's state when below its best; returns whether taken.
int pfa_dom_take(void *h, const int *x, long s) {
    Dom *D = h; Scs *S = &D->S;
    if (s >= D->bsize) return 0;
    dom_go(D, x, NULL);
    D->takes++;
    dom_record(D);
    return 1;
}

long pfa_dom_work(void *h) { return (long)((Dom *)h)->S.work; }
long pfa_dom_best(void *h, int *out) { Dom *D = h; if (out) memcpy(out, D->best, sizeof(int) * D->S.n); return D->bsize; }   // out NULL: the size
void pfa_dom_books(void *h, int64_t *out) {   // steps, bumps, drops, fallback steps, folds, fold falls, takes, work, part drops, rests
    Dom *D = h; Scs *S = &D->S;
    out[0] = S->step; out[1] = S->bumps; out[2] = S->drops; out[3] = S->ccfall;
    out[4] = D->folds; out[5] = D->fold_falls; out[6] = D->takes; out[7] = (int64_t)S->work; out[8] = D->pdrops; out[9] = D->rests;
}
void pfa_dom_free(void *h) {
    Dom *D = h; Scs *S = &D->S;
    free(S->roff); free(S->coff); free(S->rcol); free(S->crow); free(S->inc); free(S->cnt); free(S->csum); free(S->sc); free(S->w);
    free(S->rtouch); free(S->crem); free(S->ts); free(S->ulist); free(S->upos); free(S->heap); free(S->hpos);
    free(S->rmark); free(S->ramt); free(S->rlist); free(S->cand); free(S->fr);
    free(S->rpart); free(S->cpart); free(S->punc); free(S->pcnt); free(S->dnext); free(S->dhead);
    free(D->best); free(D->pbest); free(D->pidle); free(D->poff); free(D->pcol); free(D);
}
