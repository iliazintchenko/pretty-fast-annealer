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
// THE INCREMENTAL SCAN (incremental = 1; S/loop/r95/PRE_ip82.txt, READ_ip82.txt; S/loop/r96/PRE_ps82.txt): R2 and R3 test, in the
// same index order, only the rows and columns marked since their last test; every row and column starts marked. A test's answer
// reads only state the marks follow: R2 of row i2 reads i2's live columns and their live degrees (the pivot), and the pivot
// column's rows (live, their degree, their live columns); R3 of column j the transposed state. Every row or column that leaves
// marks, two hops out, every row and column whose test could read the change, so a row or column left unmarked since a test that
// found nothing would find nothing again: the same removals in the same order as the full scan (incremental = 0), the same
// kernel and the same stats but the counted work.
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
    char *rd, *cd; int inc;       // the incremental scan: rows (R2) and columns (R3) marked since their last test; inc 1 reads them
} Pre;

static void pre_row_gone(Pre *P, int i) {   // row i leaves (before its columns' degrees fall): R2 one hop, R3 two hops
    for (int t = P->roff[i]; t < P->roff[i + 1]; t++) {
        int k = P->rcol[t];
        if (P->cst[k] != 1) continue;
        P->cd[k] = 1;                                         // R3: k's live rows and degree change
        for (int u = P->coff[k]; u < P->coff[k + 1]; u++) {
            int r = P->crow[u];
            if (r == i || !P->rlive[r]) continue;
            P->rd[r] = 1;                                     // R2: k's degree (a pivot) and i as a candidate, for the rows on k
            for (int v = P->roff[r]; v < P->roff[r + 1]; v++) { int q = P->rcol[v]; if (P->cst[q] == 1) P->cd[q] = 1; }   // R3: k as a candidate of the columns sharing r
        }
    }
}

static void pre_col_gone(Pre *P, int j) {   // column j leaves (before its rows' degrees fall): R2 two hops, R3 one hop
    for (int t = P->coff[j]; t < P->coff[j + 1]; t++) {
        int r = P->crow[t];
        if (!P->rlive[r]) continue;
        P->rd[r] = 1;                                         // R2: r's live columns and degree change
        for (int v = P->roff[r]; v < P->roff[r + 1]; v++) {
            int q = P->rcol[v];
            if (q == j || P->cst[q] != 1) continue;
            P->cd[q] = 1;                                     // R3: r's degree (a pivot) and j as a candidate, for the columns on r
            for (int u = P->coff[q]; u < P->coff[q + 1]; u++) { int s = P->crow[u]; if (P->rlive[s]) P->rd[s] = 1; }   // R2: r as a candidate of the rows sharing q
        }
    }
}

static void pre_remove_row(Pre *P, int i) {
    if (P->inc) pre_row_gone(P, i);
    P->rlive[i] = 0;
    for (int t = P->roff[i]; t < P->roff[i + 1]; t++) {
        int k = P->rcol[t];
        if (P->cst[k] == 1 && --P->cdeg[k] == 0) { P->cst[k] = 0; P->czero++; }
    }
    P->work += (uint64_t)(P->roff[i + 1] - P->roff[i]) * (MEM_SEQ + 2 * MEM_LINE);
}

static void pre_remove_col(Pre *P, int j) {
    if (P->inc) pre_col_gone(P, j);
    P->cst[j] = 0;
    for (int t = P->coff[j]; t < P->coff[j + 1]; t++) {
        int r = P->crow[t];
        if (P->rlive[r] && --P->rdeg[r] == 0) P->bad = 1;   // a live row left bare: cannot happen when R3 is sound
    }
    P->work += (uint64_t)(P->coff[j + 1] - P->coff[j]) * (MEM_SEQ + 2 * MEM_LINE);
}

static void pre_fix_col(Pre *P, int j) {
    if (P->inc) pre_col_gone(P, j);   // a superset of the marks its rows' removals make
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
        if (P->inc) { if (!P->rd[i2]) continue; P->rd[i2] = 0; }   // untouched since a test that found nothing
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
        if (P->inc) { if (!P->cd[j]) continue; P->cd[j] = 0; }    // untouched since a test that found nothing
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
// live rows. Returns the live columns. incremental 1: the incremental scan (the header), 0: the full scan; the same rlive, cst
// and stats but the work (stats[5]) and the seconds.
int pfa_scp_presolve(int m, int n, const int *roff, const int *rcol, const int *coff, const int *crow, const int64_t *c,
                     int mutant, int max_passes, int cand_cap, double seconds, int incremental, char *rlive, char *cst, double *stats) {
    Pre P = {0};
    P.m = m; P.n = n; P.roff = roff; P.rcol = rcol; P.coff = coff; P.crow = crow; P.c = c; P.rlive = rlive; P.cst = cst;
    P.rdeg = malloc((size_t)m * sizeof(int)); P.cdeg = malloc((size_t)n * sizeof(int));
    P.mk = calloc((size_t)(m > n ? m : n), sizeof(int));
    if (incremental) {   // every row and column marked at the start: the first pass tests them all
        P.inc = 1; P.rd = malloc((size_t)m + 1); P.cd = malloc((size_t)n + 1);
        memset(P.rd, 1, (size_t)m + 1); memset(P.cd, 1, (size_t)n + 1);
    }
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
    free(P.rdeg); free(P.cdeg); free(P.mk); free(P.rd); free(P.cd);
    return (int)live_cols;
}
