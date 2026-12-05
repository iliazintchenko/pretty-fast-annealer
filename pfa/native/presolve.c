// presolve.c (Loop seat, round 65; S/loop/r79/DESIGN_scp66.txt): EXACT SET-COVER REDUCTIONS for scp64, the field's own
// technique (setcoveringsolver reduces ds087 from 232,411 x 232,411 to 32,128 x 34,126 and fixes 66,010 sets:
// READ_own65_ds2). Not in the library: appended to a COPY of pfa.c on the box, after scp.c. Three rules, each exact (the
// kernel's optimum plus the fixed cost is the instance's optimum), iterated to a fixed point:
//   R1 MANDATORY: a live row with one live column: the column is fixed in; every live row it covers is removed.
//   R2 ROW DOMINATION: live rows i, i2 with cols(i2) a subset of cols(i) (live columns): row i is implied: removed. Equal
//      rows: the one of larger index is removed.
//   R3 COLUMN DOMINATION BY COST: live columns j, k with rows(j) a subset of rows(k) (live rows) and c_j >= c_k: some
//      optimum avoids j: removed. Equal columns of equal cost: the larger index is removed.
// A column left covering no live row is removed (it is never needed). The domination tests read each candidate against
// a stamped marker array, the candidates drawn from the pivot (the live column of fewest live rows for R2, the live row of
// fewest live columns for R3), at most cand_cap of them per test: skipping a candidate is always sound (fewer reductions,
// never a wrong one). THE MUTANT (mutant = 1, for the test only): R2 removes the DOMINATING row i2 instead of i, which can
// drop a constraint a cover needs: the test must catch it.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

typedef struct {
    int m, n; const int *roff, *rcol, *coff, *crow; const int64_t *c;
    char *rlive, *cst;            // rows: 1 live; columns: 1 live, 2 fixed in, 0 removed
    int *rdeg, *cdeg;             // live columns of a live row; live rows of a live column
    int *mk, stamp;               // markers (by column for R2, by row for R3: sized max(m, n))
    long r1, r2, r3, czero; uint64_t work; int bad;
} Pre;

static void pre_remove_row(Pre *P, int i) {
    P->rlive[i] = 0;
    for (int t = P->roff[i]; t < P->roff[i + 1]; t++) {
        int k = P->rcol[t];
        if (P->cst[k] == 1 && --P->cdeg[k] == 0) { P->cst[k] = 0; P->czero++; }
    }
    P->work += (uint64_t)(P->roff[i + 1] - P->roff[i]) * (MEM_SEQ + 2 * MEM_LINE);
}

static void pre_remove_col(Pre *P, int j) {
    P->cst[j] = 0;
    for (int t = P->coff[j]; t < P->coff[j + 1]; t++) {
        int r = P->crow[t];
        if (P->rlive[r] && --P->rdeg[r] == 0) P->bad = 1;   // a live row left bare: cannot happen when R3 is sound
    }
    P->work += (uint64_t)(P->coff[j + 1] - P->coff[j]) * (MEM_SEQ + 2 * MEM_LINE);
}

static void pre_fix_col(Pre *P, int j) {
    P->cst[j] = 2;
    for (int t = P->coff[j]; t < P->coff[j + 1]; t++) { int r = P->crow[t]; if (P->rlive[r]) pre_remove_row(P, r); }
    P->work += (uint64_t)(P->coff[j + 1] - P->coff[j]) * (MEM_SEQ + MEM_LINE);
}

static int pre_r1(Pre *P) {
    int ch = 0;
    for (int i = 0; i < P->m; i++) {
        if (!P->rlive[i] || P->rdeg[i] != 1) continue;
        int j = -1;
        for (int t = P->roff[i]; t < P->roff[i + 1]; t++) if (P->cst[P->rcol[t]] == 1) { j = P->rcol[t]; break; }
        P->work += (uint64_t)(P->roff[i + 1] - P->roff[i]) * MEM_SEQ;
        if (j < 0) { P->bad = 1; continue; }
        pre_fix_col(P, j); P->r1++; ch = 1;
    }
    return ch;
}

static int pre_r2(Pre *P, int cand_cap, int mutant) {
    int ch = 0;
    for (int i2 = 0; i2 < P->m; i2++) {
        if (!P->rlive[i2] || P->rdeg[i2] < 1) continue;
        int p = -1;
        P->stamp++;
        for (int t = P->roff[i2]; t < P->roff[i2 + 1]; t++) {
            int k = P->rcol[t];
            if (P->cst[k] != 1) continue;
            P->mk[k] = P->stamp;
            if (p < 0 || P->cdeg[k] < P->cdeg[p]) p = k;
        }
        P->work += (uint64_t)(P->roff[i2 + 1] - P->roff[i2]) * (MEM_SEQ + 2 * MEM_LINE);
        if (p < 0) continue;
        int seen = 0;
        for (int t = P->coff[p]; t < P->coff[p + 1] && seen < cand_cap; t++) {
            int i = P->crow[t];
            if (i == i2 || !P->rlive[i]) continue;
            if (P->rdeg[i] < P->rdeg[i2] || (P->rdeg[i] == P->rdeg[i2] && i < i2)) continue;
            seen++;
            int cnt = 0;
            for (int u = P->roff[i]; u < P->roff[i + 1]; u++) { int k = P->rcol[u]; if (P->cst[k] == 1 && P->mk[k] == P->stamp) cnt++; }
            P->work += (uint64_t)(P->roff[i + 1] - P->roff[i]) * (MEM_SEQ + 2 * MEM_LINE);
            if (cnt == P->rdeg[i2]) {                         // cols(i2) within cols(i): row i implied
                if (mutant) { pre_remove_row(P, i2); P->r2++; ch = 1; break; }   // THE MUTANT: the wrong row
                pre_remove_row(P, i); P->r2++; ch = 1;
            }
        }
    }
    return ch;
}

static int pre_r3(Pre *P, int cand_cap) {
    int ch = 0;
    for (int j = 0; j < P->n; j++) {
        if (P->cst[j] != 1) continue;
        int q = -1;
        P->stamp++;
        for (int t = P->coff[j]; t < P->coff[j + 1]; t++) {
            int r = P->crow[t];
            if (!P->rlive[r]) continue;
            P->mk[r] = P->stamp;
            if (q < 0 || P->rdeg[r] < P->rdeg[q]) q = r;
        }
        P->work += (uint64_t)(P->coff[j + 1] - P->coff[j]) * (MEM_SEQ + 2 * MEM_LINE);
        if (q < 0) continue;
        int seen = 0;
        for (int t = P->roff[q]; t < P->roff[q + 1] && seen < cand_cap; t++) {
            int k = P->rcol[t];
            if (k == j || P->cst[k] != 1) continue;
            if (P->cdeg[k] < P->cdeg[j] || P->c[k] > P->c[j]) continue;
            if (P->c[k] == P->c[j] && P->cdeg[k] == P->cdeg[j] && k > j) continue;   // equal: the larger index goes
            seen++;
            int cnt = 0;
            for (int u = P->coff[k]; u < P->coff[k + 1]; u++) { int r = P->crow[u]; if (P->rlive[r] && P->mk[r] == P->stamp) cnt++; }
            P->work += (uint64_t)(P->coff[k + 1] - P->coff[k]) * (MEM_SEQ + 2 * MEM_LINE);
            if (cnt == P->cdeg[j]) { pre_remove_col(P, j); P->r3++; ch = 1; break; }
        }
    }
    return ch;
}

// The presolve. rlive (m) and cst (n) are written: rows 1 live / 0 removed; columns 1 live / 2 fixed in / 0 removed.
// stats (10): fixed (R1), rows removed by R2, columns removed by R3, columns removed as covering nothing, passes, work,
// seconds, stopped (1: the seconds or the passes ran out before a fixed point), bad (1: a row left bare: a fault),
// live rows. Returns the live columns.
int pfa_scp_presolve(int m, int n, const int *roff, const int *rcol, const int *coff, const int *crow, const int64_t *c,
                     int mutant, int max_passes, int cand_cap, double seconds, char *rlive, char *cst, double *stats) {
    Pre P = {0};
    P.m = m; P.n = n; P.roff = roff; P.rcol = rcol; P.coff = coff; P.crow = crow; P.c = c; P.rlive = rlive; P.cst = cst;
    P.rdeg = malloc((size_t)m * sizeof(int)); P.cdeg = malloc((size_t)n * sizeof(int));
    P.mk = calloc((size_t)(m > n ? m : n), sizeof(int));
    for (int i = 0; i < m; i++) { rlive[i] = 1; P.rdeg[i] = roff[i + 1] - roff[i]; }
    for (int j = 0; j < n; j++) { P.cdeg[j] = coff[j + 1] - coff[j]; cst[j] = P.cdeg[j] > 0; if (!P.cdeg[j]) P.czero++; }
    double t0 = wall_now(); int passes = 0, stopped = 0;
    for (;;) {
        if (passes >= max_passes || (seconds > 0 && wall_now() - t0 > seconds)) { stopped = 1; break; }
        passes++;
        int ch = pre_r1(&P);
        ch |= pre_r2(&P, cand_cap, mutant);
        ch |= pre_r1(&P);
        ch |= pre_r3(&P, cand_cap);
        if (!ch) break;
    }
    long live_rows = 0, live_cols = 0;
    for (int i = 0; i < m; i++) live_rows += rlive[i];
    for (int j = 0; j < n; j++) live_cols += cst[j] == 1;
    if (stats) {
        stats[0] = (double)P.r1; stats[1] = (double)P.r2; stats[2] = (double)P.r3; stats[3] = (double)P.czero;
        stats[4] = passes; stats[5] = (double)P.work; stats[6] = wall_now() - t0; stats[7] = stopped; stats[8] = P.bad;
        stats[9] = (double)live_rows;
    }
    free(P.rdeg); free(P.cdeg); free(P.mk);
    return (int)live_cols;
}
