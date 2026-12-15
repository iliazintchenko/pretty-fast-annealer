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
    for (int j = S->dhead[c], k; j >= 0; j = k) { k = S->dnext[j]; S->dnext[j] = -2; S->work += MEM_LINE; }
    S->dhead[c] = -1;
}

static void dom_rclean(Dom *D, int c) {   // part c's list since its record emptied
    Scs *S = &D->S;
    for (int j = S->rhead[c], k; j >= 0; j = k) { k = S->rnext[j]; S->rnext[j] = -2; S->work += MEM_LINE; }
    S->rhead[c] = -1;
}

static void dom_part(Dom *D, int c) {   // part c into the best when covered below its record: its changed columns copied
    Scs *S = &D->S;
    S->work += 2 * MEM_LINE;
    if (S->punc[c] || S->pcnt[c] >= D->pbest[c]) return;
    for (int j = S->rhead[c]; j >= 0; j = S->rnext[j]) { D->best[j] = S->inc[j]; S->work += 2 * MEM_LINE; }
    dom_rclean(D, c);
    dom_clean(D, c);
    D->bsize += S->pcnt[c] - D->pbest[c]; D->pbest[c] = S->pcnt[c];
}

static void dom_rest(Dom *D, int c) {   // part c back to its columns when its list began: its changed columns reverted
    Scs *S = &D->S;
    for (int j = S->dhead[c]; j >= 0; j = S->dnext[j]) { if (S->inc[j] && !S->anc[j]) scs_remove(S, j); }
    for (int j = S->dhead[c]; j >= 0; j = S->dnext[j]) { if (!S->inc[j] && S->anc[j]) scs_add(S, j); S->work += 2 * MEM_LINE; }
    dom_clean(D, c);
    if (S->tabu >= 0 && S->cpart[S->tabu] == c) S->tabu = -1;
    if (S->tabu_add >= 0 && S->cpart[S->tabu_add] == c) S->tabu_add = -1;
    D->rests++;
}

static void dom_enter(Dom *D, int c, int b) {   // the walk enters part c as b leaves it (b alone changed in c): c's list restarts
    Scs *S = &D->S;                             // if c was covered before, so a part is only ever put back to a cover
    long un = 0;
    for (long p = S->coff[b]; p < S->coff[b + 1]; p++) un += S->cnt[S->crow[p]] == 0;
    S->work += (uint64_t)(S->coff[b + 1] - S->coff[b]) * (MEM_SEQ + MEM_LINE);
    if (un != S->punc[c]) return;   // c was short already: its list keeps its covered start
    dom_clean(D, c);
    S->dnext[b] = S->dhead[c]; S->dhead[c] = b; S->anc[b] = 1; S->work += 2 * MEM_LINE;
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
    uint64_t end = S->work + (uint64_t)(left > 0 ? left : 1);
    for (;;) {
        if (S->nu == 0) {
            if (S->nc <= 1) { S->work = end; break; }   // no smaller cover: the slice is spent
            int v = S->heap[rng_below(&S->rng, S->nc)];   // one level down: a column drawn uniformly from C leaves
            S->work += 2 * MEM_LINE;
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
        int away = cb != ca && S->punc[ca];   // the step left a part short for another
        if (cb != ca) dom_enter(D, cb, S->tabu_add);
        dom_step_part(D, ca);
        if (cb != ca) dom_step_part(D, cb);
        if (away) dom_rest(D, ca);
    }
    return D->bsize;
}

long pfa_dom_work(void *h) { return (long)((Dom *)h)->S.work; }
long pfa_dom_best(void *h, int *out) { Dom *D = h; if (out) memcpy(out, D->best, sizeof(int) * D->S.n); return D->bsize; }   // out NULL: the size
void pfa_dom_books(void *h, int64_t *out) {   // steps, bumps, drops, fallback steps, work, part drops, rests
    Dom *D = h; Scs *S = &D->S;
    out[0] = S->step; out[1] = S->bumps; out[2] = S->drops; out[3] = S->ccfall;
    out[4] = (int64_t)S->work; out[5] = D->pdrops; out[6] = D->rests;
}
void pfa_dom_free(void *h) {
    Dom *D = h; Scs *S = &D->S;
    free(S->roff); free(S->coff); free(S->rcol); free(S->crow); free(S->inc); free(S->cnt); free(S->csum); free(S->sc); free(S->w);
    free(S->rtouch); free(S->crem); free(S->ts); free(S->ulist); free(S->upos); free(S->heap); free(S->hpos);
    free(S->rmark); free(S->ramt); free(S->rlist); free(S->cand); free(S->fr);
    free(S->rpart); free(S->cpart); free(S->punc); free(S->pcnt); free(S->dnext); free(S->dhead); free(S->anc); free(S->rnext); free(S->rhead);
    free(D->best); free(D->pbest); free(D->poff); free(D->pcol); free(D);
}
