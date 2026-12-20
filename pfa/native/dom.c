// Minimum dominating set on setcover()'s kernel (a row per vertex left after the presolve, a column per candidate): setcover_swap.c's
// exchange (Scs: weighted rows, the joint pair move, the bump) as a walk of the loop in slices. The kernel's connected parts are
// independent, so the best is kept per part: a part covered with fewer columns than its record replaces that part of the best (the
// best's size the sum of the records). The decision form per part: when a step lowers a part's record, one of that part's columns
// drawn uniformly leaves; at a cover of every row one column drawn uniformly leaves. The walk enters a covered part when a step
// removes one of its columns and adds in another. When a step adds a column of a part that keeps uncovered rows and removes a column
// of another part, the first part goes back to its cover when the walk entered it (or its record, if not entered since: Root's
// per-component revert, an import), so one part at a time is short and the walk moves on when the weights make a removal elsewhere
// cheaper; a part covered again at its old count by a step that removes elsewhere keeps its new columns, so such moves add up across
// visits. A part entered while short keeps its earlier start, so a part is only ever put back to a cover. Each part lists its
// columns changed since that start and those changed since its record, so a rest or a record costs what changed, not its size.
// pfa_dom_reset puts the walk back on its best with every row weight at its first (the caller's restart of a stalled walk).
// Work is counted in common.c's units (scs_* count their own).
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
    long pdrops, rests;
} Dom;

static void dom_clean(Dom *D, int c) {   // part c's list since the walk entered it emptied
    Scs *S = &D->S;
    for (int j = S->dhead[c], k; j >= 0; j = k) { k = S->dnext[j]; S->dnext[j] = -2; WORK_ADD(S, MEM_LINE); }
    S->dhead[c] = -1;
}

static void dom_part(Dom *D, int c) {   // part c into the best when covered below its record: its changed columns copied
    Scs *S = &D->S;
    WORK_ADD(S, 2 * MEM_LINE);
    if (S->punc[c] || S->pcnt[c] >= D->pbest[c]) return;
    // Reserve the entire copy before changing the saved cover.
    long changes = 0;
    for (int j = S->rhead[c]; j >= 0; j = S->rnext[j]) { WORK_ADD(S, MEM_LINE); changes++; }
    WORK_ADD(S, 2 * MEM_LINE * changes);
    for (int j = S->rhead[c], k; j >= 0; j = k) {
        D->best[j] = S->inc[j];
        k = S->rnext[j]; S->rnext[j] = -2;
    }
    S->rhead[c] = -1;
    D->bsize += S->pcnt[c] - D->pbest[c]; D->pbest[c] = S->pcnt[c];
    dom_clean(D, c);
}

static void dom_rest(Dom *D, int c) {   // part c back to its columns when its list began: its changed columns reverted
    Scs *S = &D->S;
    for (int j = S->dhead[c]; j >= 0; j = S->dnext[j]) { if (S->inc[j] && !S->anc[j]) scs_remove(S, j); }
    for (int j = S->dhead[c]; j >= 0; j = S->dnext[j]) { if (!S->inc[j] && S->anc[j]) scs_add(S, j); WORK_ADD(S, 2 * MEM_LINE); }
    dom_clean(D, c);
    if (S->walk.a >= 0 && S->cpart[S->walk.a] == c) S->walk.a = -1;
    if (S->walk.b >= 0 && S->cpart[S->walk.b] == c) S->walk.b = -1;
    D->rests++;
}

static void dom_enter(Dom *D, int c, int b) {   // the walk enters part c as b leaves it (b alone changed in c): c's list restarts
    Scs *S = &D->S;                             // if c was covered before, so a part is only ever put back to a cover
    long un = 0;
    WORK_ADD(S, (uint64_t)(S->coff[b + 1] - S->coff[b]) * (MEM_SEQ + MEM_LINE));
    for (long p = S->coff[b]; p < S->coff[b + 1]; p++) un += S->cnt[S->crow[p]] == 0;
    if (un != S->punc[c]) return;   // c was short already: its list keeps its covered start
    dom_clean(D, c);
    S->dnext[b] = S->dhead[c]; S->dhead[c] = b; S->anc[b] = 1; WORK_ADD(S, 2 * MEM_LINE);
}

static void dom_step_part(Dom *D, int c) {   // a part's record after a step; when it falls, one of its columns leaves
    Scs *S = &D->S; long b0 = D->pbest[c];
    dom_part(D, c);
    if (D->pbest[c] < b0 && S->pcnt[c] > 1) {
        long nc = D->poff[c + 1] - D->poff[c]; int v;
        do { v = D->pcol[D->poff[c] + (long)rng_below(&S->rng, nc)]; WORK_ADD(S, 2 * MEM_LINE); } while (!S->inc[v]);
        scs_remove(S, v);
        S->walk.b = v;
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
    if (scs_open(S, m, n, nnz, ri, cj, seed, 0)) abort();   // every closed neighbourhood is nonempty
    S->cpu_end = cpu_end;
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
    S->punc = calloc(D->np, sizeof(long)); S->pcnt = calloc(D->np, sizeof(long));
    S->anc = calloc(n ? n : 1, 1);
    S->dnext = malloc(n * sizeof(int)); S->dhead = malloc((D->np ? D->np : 1) * sizeof(int));   // every column on its part's lists
    S->rnext = malloc(n * sizeof(int)); S->rhead = malloc((D->np ? D->np : 1) * sizeof(int));
    for (int c = 0; c < D->np; c++) S->dhead[c] = S->rhead[c] = -1;
    for (int j = n - 1; j >= 0; j--) {
        int c = S->cpart[j];
        S->dnext[j] = S->dhead[c]; S->dhead[c] = j; S->rnext[j] = S->rhead[c]; S->rhead[c] = j;
    }
    D->pbest = malloc(D->np * sizeof(long));
    for (int c = 0; c < D->np; c++) D->pbest[c] = D->poff[c + 1] - D->poff[c] + 1;
    D->bsize = (long)n + D->np;
    S->work += (uint64_t)nnz * (MEM_SEQ + 2 * MEM_LINE) + (uint64_t)n * (8 * MEM_LINE) + (uint64_t)m * (2 * MEM_LINE);
    scs_rescore(S);
    scs_greedy(S);
    dom_trim(S);
    dom_record(D);
    return D;
}

// The walk for `left` counted work; returns its best size.
long pfa_dom_slice(void *h, long left) {
    Dom *D = h; Scs *S = &D->S;
    uint64_t w0 = S->work, end = w0 + (uint64_t)left;
    S->limit.end = cap_open((long)w0);
    if (setjmp(S->limit.stop)) pfa_cap_refuse();
    else for (;;) {
        if (S->nu == 0) {
            if (S->nc <= 1) break;
            scs_drop(S);
            continue;
        }
        if (S->work >= end) break;
        scs_step(S);
        int ca = S->cpart[S->walk.a], cb = S->cpart[S->walk.b];   // the parts of the column added and the column removed
        int away = cb != ca && S->punc[ca];   // the step left a part short for another
        if (cb != ca) dom_enter(D, cb, S->walk.b);
        dom_step_part(D, ca);
        if (cb != ca) dom_step_part(D, cb);
        if (away) dom_rest(D, ca);
    }
    cap_close((long)(S->work - w0));
    return D->bsize;
}

// The walk put back on its best with every row's weight at its first (SCS_W0) and every stamp cleared: a restart from the
// best cover that keeps its columns and forgets the weights. Called between slices; its work is counted in the walk's total.
void pfa_dom_reset(void *h) {
    Dom *D = h; Scs *S = &D->S;
    S->limit.end = 0;   // outside a slice: no cut (a cut slice's partial step is rebuilt here from the best)
    for (int c = 0; c < D->np; c++) {
        dom_clean(D, c);
        for (int j = S->rhead[c], k; j >= 0; j = k) { k = S->rnext[j]; S->rnext[j] = -2; WORK_ADD(S, MEM_LINE); }
        S->rhead[c] = -1; S->punc[c] = 0; S->pcnt[c] = 0;
    }
    WORK_ADD(S, (uint64_t)S->n * (4 * MEM_SEQ) + (uint64_t)S->m * MEM_SEQ8);
    for (int j = 0; j < S->n; j++) { S->inc[j] = D->best[j]; S->walk.stamp[j] = 0; S->pcnt[S->cpart[j]] += S->inc[j]; }
    for (int i = 0; i < S->m; i++) S->w[i] = SCS_W0;
    S->walk.a = S->walk.b = -1;
    scs_rescore(S);
}

long pfa_dom_work(void *h) { return (long)((Dom *)h)->S.work; }
long pfa_dom_best(void *h, int *out) { Dom *D = h; if (out) memcpy(out, D->best, sizeof(int) * D->S.n); return D->bsize; }   // out NULL: the size
void pfa_dom_books(void *h, int64_t *out) {   // steps, bumps, drops, fallback steps, work, part drops, rests
    Dom *D = h; Scs *S = &D->S;
    out[0] = S->walk.step; out[1] = S->bumps; out[2] = S->drops; out[3] = S->ccfall;
    out[4] = (int64_t)S->work; out[5] = D->pdrops; out[6] = D->rests;
}
void pfa_dom_free(void *h) {
    Dom *D = h; Scs *S = &D->S;
    scs_close(S);
    free(S->rpart); free(S->cpart); free(S->punc); free(S->pcnt); free(S->dnext); free(S->dhead); free(S->anc); free(S->rnext); free(S->rhead);
    free(D->best); free(D->pbest); free(D->poff); free(D->pcol); free(D);
}
