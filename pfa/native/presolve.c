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

// R4 SET FOLDING (rules & 1; Tour seat, round 83): THE FIELD'S EXACT REDUCTION, PORTED: setcoveringsolver's reduce_set_folding
// (Fontan; src/reduction.cpp), itself the vertex-cover kernels' vertex folding (Akiba and Iwata, TCS 2016) read for set cover. A live
// column s whose live rows meet exactly two other live columns a and b (its neighbours), c_s = c_a = c_b, every live row of s on a or
// b, neither a nor b on every live row of s, and each of a, b on a live row not of s: some optimum takes s alone or a and b without s
// (a row of s off b has only s and a, so dropping s needs a, and b likewise; s with one of them is no better than both). So s's rows
// leave, a and b leave (column state 3: decided by the fold), and s becomes s', covering the live rows of a or b off s, at cost c_s:
// s' taken means a and b, s' left means s; the cover costs the kernel's plus c_s for each fold. Folds are applied one at a time, in
// column order, each against the state the earlier ones left; the folded columns' rows are kept in an arena (cb/ce point into it),
// and a row on a or b has a's (or b's) entry rewritten to s. The log (s, a, b) is unfolded backwards (setcover()'s lift).
// Marks (incremental 1): everything a fold changes is marked as a removal would mark it, before (s's rows, a, b and s leave) and after
// (s' as it now stands), so the incremental scan and the full scan give the same kernel with the rule on; the fold test itself is
// incremental on fd, set wherever cd is (a fold test of s reads s's rows, the columns on them, and a's and b's rows).
typedef struct {
    int m, n; const int *roff, *rcol, *cb, *ce, *crow; const int64_t *c;   // a column's rows: crow[cb[j] .. ce[j])
    char *rlive, *cst;            // rows: 1 live; columns: 1 live, 2 fixed in, 0 removed, 3 folded away (R4)
    int *rdeg, *cdeg;             // live columns of a live row; live rows of a live column
    int *mk, stamp;               // markers (by column for R2, by row for R3: sized max(m, n))
    long r1, r2, r3, czero; uint64_t work; int bad;
    char *rd, *cd; int inc;       // the incremental scan: rows (R2) and columns (R3) marked since their last test; inc 1 reads them
    int fold; char *fd, *fmod;    // R4 on; columns marked for the fold test (inc 1); columns whose rows a fold rewrote
    int *rcw, *cbw, *cew, *crw; long cap, used;   // R4's own writable rows (rcol copy), column ranges and arena
    int *flog; long folds;        // R4's log: (s, a, b) per fold
    long r5;                      // R5's fixings
} Pre;

#define PRE_MARKC(P, q) do { (P)->cd[q] = 1; if ((P)->fd) (P)->fd[q] = 1; } while (0)

static void pre_row_gone(Pre *P, int i) {   // row i leaves (before its columns' degrees fall): R2 one hop, R3 two hops
    for (int t = P->roff[i]; t < P->roff[i + 1]; t++) {
        int k = P->rcol[t];
        if (P->cst[k] != 1) continue;
        PRE_MARKC(P, k);                                      // R3: k's live rows and degree change
        for (int u = P->cb[k]; u < P->ce[k]; u++) {
            int r = P->crow[u];
            if (r == i || !P->rlive[r]) continue;
            P->rd[r] = 1;                                     // R2: k's degree (a pivot) and i as a candidate, for the rows on k
            for (int v = P->roff[r]; v < P->roff[r + 1]; v++) { int q = P->rcol[v]; if (P->cst[q] == 1) PRE_MARKC(P, q); }   // R3: k as a candidate of the columns sharing r
        }
    }
}

static void pre_col_gone(Pre *P, int j) {   // column j leaves (before its rows' degrees fall): R2 two hops, R3 one hop
    for (int t = P->cb[j]; t < P->ce[j]; t++) {
        int r = P->crow[t];
        if (!P->rlive[r]) continue;
        P->rd[r] = 1;                                         // R2: r's live columns and degree change
        for (int v = P->roff[r]; v < P->roff[r + 1]; v++) {
            int q = P->rcol[v];
            if (q == j || P->cst[q] != 1) continue;
            PRE_MARKC(P, q);                                  // R3: r's degree (a pivot) and j as a candidate, for the columns on r
            for (int u = P->cb[q]; u < P->ce[q]; u++) { int s = P->crow[u]; if (P->rlive[s]) P->rd[s] = 1; }   // R2: r as a candidate of the rows sharing q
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
    for (int t = P->cb[j]; t < P->ce[j]; t++) {
        int r = P->crow[t];
        if (P->rlive[r] && --P->rdeg[r] == 0) P->bad = 1;   // a live row left bare: cannot happen when R3 is sound
    }
    P->work += (uint64_t)(P->ce[j] - P->cb[j]) * (MEM_SEQ + 2 * MEM_LINE);
}

static void pre_fix_col(Pre *P, int j) {
    if (P->inc) pre_col_gone(P, j);   // a superset of the marks its rows' removals make
    P->cst[j] = 2;
    for (int t = P->cb[j]; t < P->ce[j]; t++) { int r = P->crow[t]; if (P->rlive[r]) pre_remove_row(P, r); }
    P->work += (uint64_t)(P->ce[j] - P->cb[j]) * (MEM_SEQ + MEM_LINE);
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
        for (int t = P->cb[p]; t < P->ce[p] && seen < cand_cap; t++) {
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
        for (int t = P->cb[j]; t < P->ce[j]; t++) {
            int r = P->crow[t];
            if (!P->rlive[r]) continue;
            P->mk[r] = P->stamp;
            if (q < 0 || P->rdeg[r] < P->rdeg[q]) q = r;
        }
        P->work += (uint64_t)(P->ce[j] - P->cb[j]) * (MEM_SEQ + 2 * MEM_LINE);
        if (q < 0) continue;
        int seen = 0;
        for (int t = P->roff[q]; t < P->roff[q + 1] && seen < cand_cap; t++) {
            int k = P->rcol[t];
            if (k == j || P->cst[k] != 1) continue;
            if (P->cdeg[k] < P->cdeg[j] || P->c[k] > P->c[j]) continue;
            if (P->c[k] == P->c[j] && P->cdeg[k] == P->cdeg[j] && k > j) continue;   // equal: the larger index goes
            seen++;
            int cnt = 0;
            for (int u = P->cb[k]; u < P->ce[k]; u++) { int r = P->crow[u]; if (P->rlive[r] && P->mk[r] == P->stamp) cnt++; }
            P->work += (uint64_t)(P->ce[k] - P->cb[k]) * (MEM_SEQ + 2 * MEM_LINE);
            if (cnt == P->cdeg[j]) { pre_remove_col(P, j); P->r3++; ch = 1; break; }
        }
    }
    return ch;
}

static int pre_fold(Pre *P) {   // R4 (the header): one scan of the live columns in order, each fold applied at once
    int ch = 0;
    for (int s = 0; s < P->n; s++) {
        if (P->cst[s] != 1) continue;
        if (P->inc) { if (!P->fd[s]) continue; P->fd[s] = 0; }   // untouched since a test that found nothing
        if (P->cdeg[s] < 2) continue;
        int a = -1, b = -1, many = 0, thin = 0;
        for (int t = P->cb[s]; t < P->ce[s] && !many; t++) {   // s's neighbours: at most two, else many
            int r = P->crow[t];
            if (!P->rlive[r]) continue;
            if (P->rdeg[r] < 2) thin = 1;                        // a row of s on neither a nor b
            for (int v = P->roff[r]; v < P->roff[r + 1]; v++) {
                int q = P->rcol[v];
                if (q == s || q == a || q == b || P->cst[q] != 1) continue;
                if (a < 0) a = q; else if (b < 0) b = q; else { many = 1; break; }
            }
            P->work += (uint64_t)(P->roff[r + 1] - P->roff[r]) * (MEM_SEQ + MEM_LINE);
        }
        P->work += (uint64_t)(P->ce[s] - P->cb[s]) * MEM_SEQ;
        if (many || b < 0 || thin || P->c[a] != P->c[s] || P->c[b] != P->c[s]) continue;
        int st = ++P->stamp, ina = 0, outa = 0, inb = 0, outb = 0;
        for (int t = P->cb[s]; t < P->ce[s]; t++) { int r = P->crow[t]; if (P->rlive[r]) P->mk[r] = st; }
        for (int t = P->cb[a]; t < P->ce[a]; t++) { int r = P->crow[t]; if (P->rlive[r]) { if (P->mk[r] == st) ina++; else outa++; } }
        for (int t = P->cb[b]; t < P->ce[b]; t++) { int r = P->crow[t]; if (P->rlive[r]) { if (P->mk[r] == st) inb++; else outb++; } }
        P->work += (uint64_t)(P->ce[a] - P->cb[a] + P->ce[b] - P->cb[b]) * (MEM_SEQ + MEM_LINE);
        if (!outa || !outb || ina == P->cdeg[s] || inb == P->cdeg[s]) continue;
        if (P->inc) {   // as removals mark: s's rows, a, b and s (its rows change) leave
            for (int t = P->cb[s]; t < P->ce[s]; t++) { int r = P->crow[t]; if (P->rlive[r]) pre_row_gone(P, r); }
            pre_col_gone(P, a); pre_col_gone(P, b); pre_col_gone(P, s);
        }
        if (P->used + outa + outb > P->cap) {
            while (P->used + outa + outb > P->cap) P->cap *= 2;
            P->crw = realloc(P->crw, (size_t)P->cap * sizeof(int)); P->crow = P->crw;
        }
        long beg = P->used; int st2 = ++P->stamp;
        for (int t = P->cb[a]; t < P->ce[a]; t++) {
            int r = P->crow[t]; if (P->rlive[r] && P->mk[r] != st) { P->crw[P->used++] = r; P->mk[r] = st2; }
        }
        for (int t = P->cb[b]; t < P->ce[b]; t++) {
            int r = P->crow[t]; if (P->rlive[r] && P->mk[r] != st && P->mk[r] != st2) { P->crw[P->used++] = r; P->mk[r] = st2; }
        }
        for (int t = P->cb[s]; t < P->ce[s]; t++) P->rlive[P->crow[t]] = 0;   // s's rows: their live columns were s, a, b only
        for (long t = beg; t < P->used; t++) {   // a row of s': a's (or b's) entry becomes s; on both, one fewer live column
            int r = P->crw[t], hit = 0;
            for (int v = P->roff[r]; v < P->roff[r + 1]; v++) {
                int q = P->rcw[v];
                if (q != a && q != b) continue;
                if (!hit) { P->rcw[v] = s; hit = 1; } else P->rdeg[r]--;
            }
            P->work += (uint64_t)(P->roff[r + 1] - P->roff[r]) * (MEM_SEQ + MEM_LINE);
        }
        P->cst[a] = 3; P->cst[b] = 3;
        P->cbw[s] = (int)beg; P->cew[s] = (int)P->used; P->cdeg[s] = (int)(P->used - beg); P->fmod[s] = 1;
        P->flog[3 * P->folds] = s; P->flog[3 * P->folds + 1] = a; P->flog[3 * P->folds + 2] = b; P->folds++;
        if (P->inc) { pre_col_gone(P, s); PRE_MARKC(P, s); }   // s' as it now stands: its rows, the columns on them, two hops
        ch = 1;
    }
    return ch;
}

// R5 VERTEX-COVER DOMINATION (rules & 2; Tour seat, round 83): THE FIELD'S EXACT REDUCTION, PORTED: setcoveringsolver's
// reduce_vertex_cover_domination. The 2-neighbours of a live column s: the other live column of each live row of s with two live
// columns. If some 2-neighbour t with c_s <= c_t has every live row on s or on a 2-neighbour of s other than t, s is fixed in: a cover
// without s holds every 2-neighbour (each shares a two-column row with s), t among them, and t can then give way to s. Applied one
// column at a time in column order, each test against the state the earlier fixings left; a full scan, run only on a pass where the
// other rules found nothing (so the incremental and full scans give the same kernel), its fixings marked as R1's are (pre_fix_col).
static int pre_vcd(Pre *P) {
    int ch = 0;
    for (int s = 0; s < P->n; s++) {
        if (P->cst[s] != 1) continue;
        int st = ++P->stamp, any = 0;
        for (int t = P->cb[s]; t < P->ce[s]; t++) {   // s's 2-neighbours, marked
            int r = P->crow[t];
            if (!P->rlive[r] || P->rdeg[r] != 2) continue;
            for (int v = P->roff[r]; v < P->roff[r + 1]; v++) {
                int q = P->rcol[v]; if (q != s && P->cst[q] == 1) { P->mk[q] = st; any = 1; break; }
            }
            P->work += (uint64_t)(P->roff[r + 1] - P->roff[r]) * MEM_SEQ;
        }
        P->work += (uint64_t)(P->ce[s] - P->cb[s]) * MEM_SEQ;
        if (!any) continue;
        int fix = 0;
        for (int t = P->cb[s]; t < P->ce[s] && !fix; t++) {   // each 2-neighbour u (met through s's rows; repeats are harmless)
            int r = P->crow[t];
            if (!P->rlive[r] || P->rdeg[r] != 2) continue;
            int u = -1;
            for (int v = P->roff[r]; v < P->roff[r + 1]; v++) { int q = P->rcol[v]; if (q != s && P->cst[q] == 1) { u = q; break; } }
            if (u < 0 || P->c[s] > P->c[u]) continue;
            int dom = 1;
            for (int w = P->cb[u]; w < P->ce[u] && dom; w++) {
                int r2 = P->crow[w];
                if (!P->rlive[r2]) continue;
                int ok = 0;
                for (int v = P->roff[r2]; v < P->roff[r2 + 1]; v++) {
                    int q = P->rcol[v];
                    if (q == u || P->cst[q] != 1) continue;
                    if (q == s || P->mk[q] == st) { ok = 1; break; }
                }
                P->work += (uint64_t)(P->roff[r2 + 1] - P->roff[r2]) * (MEM_SEQ + MEM_LINE);
                dom = ok;
            }
            fix = dom;
        }
        if (fix) { pre_fix_col(P, s); P->r5++; ch = 1; }
    }
    return ch;
}

// The presolve. rlive (m) and cst (n) are written: rows 1 live / 0 removed; columns 1 live / 2 fixed in / 0 removed / 3 folded
// away (R4). stats (10, 14 with rules): fixed (R1), rows removed by R2, columns removed by R3, columns removed as covering nothing,
// passes, work, seconds, stopped (1: the seconds or the passes ran out before a fixed point), bad (1: a row left bare: a fault),
// live rows; with rules: folds (R4), the folded live columns' entries written to (fr, fc), arena entries, R5's fixings (counted
// apart from R1's). Returns the live columns.
// incremental 1: the incremental scan (the header), 0: the full scan; the same rlive, cst and stats but the work (stats[5]) and the
// seconds. rules: bit 0 R4 (set folding), bit 1 R5 (vertex-cover domination); 0 is pfa_scp_presolve's run, the same arrays. flog (3 * (n / 2 + 1) ints): the folds'
// (s, a, b) in order; fr, fc (nnz ints each): the live rows of each live column a fold rewrote (the kernel's entries for those
// columns, which the input's entries no longer give).
int pfa_scp_presolve_rules(int m, int n, const int *roff, const int *rcol, const int *coff, const int *crow, const int64_t *c,
                           int mutant, int max_passes, int cand_cap, double seconds, int incremental, int rules, char *rlive,
                           char *cst, int *flog, int *fr, int *fc, double *stats) {
    Pre P = {0};
    P.m = m; P.n = n; P.roff = roff; P.rcol = rcol; P.cb = coff; P.ce = coff + 1; P.crow = crow; P.c = c; P.rlive = rlive; P.cst = cst;
    P.rdeg = malloc((size_t)m * sizeof(int)); P.cdeg = malloc((size_t)n * sizeof(int));
    P.mk = calloc((size_t)(m > n ? m : n), sizeof(int));
    if (incremental) {   // every row and column marked at the start: the first pass tests them all
        P.inc = 1; P.rd = malloc((size_t)m + 1); P.cd = malloc((size_t)n + 1);
        memset(P.rd, 1, (size_t)m + 1); memset(P.cd, 1, (size_t)n + 1);
    }
    if (rules & 1) {   // R4's writable copies: the rows' columns, the columns' ranges, and the arena (doubles when full)
        long nnz = coff[n];
        P.fold = 1; P.flog = flog; P.fmod = calloc((size_t)n + 1, 1);
        P.rcw = malloc(((size_t)roff[m] + 1) * sizeof(int)); memcpy(P.rcw, rcol, (size_t)roff[m] * sizeof(int)); P.rcol = P.rcw;
        P.cbw = malloc(((size_t)n + 1) * sizeof(int)); P.cew = malloc(((size_t)n + 1) * sizeof(int));
        for (int j = 0; j < n; j++) { P.cbw[j] = coff[j]; P.cew[j] = coff[j + 1]; }
        P.cb = P.cbw; P.ce = P.cew;
        P.cap = nnz < 8 ? 16 : 2 * nnz; P.used = nnz;
        P.crw = malloc((size_t)P.cap * sizeof(int)); memcpy(P.crw, crow, (size_t)nnz * sizeof(int)); P.crow = P.crw;
        if (incremental) { P.fd = malloc((size_t)n + 1); memset(P.fd, 1, (size_t)n + 1); }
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
        if (P.fold) ch |= pre_fold(&P);
        if (!ch && (rules & 2)) ch = pre_vcd(&P);   // R5 on a pass where the others found nothing
        if (!ch) break;
    }
    long live_rows = 0, live_cols = 0, nf = 0;
    for (int i = 0; i < m; i++) live_rows += rlive[i];
    for (int j = 0; j < n; j++) live_cols += cst[j] == 1;
    if (P.fold)
        for (int j = 0; j < n; j++) {
            if (cst[j] != 1 || !P.fmod[j]) continue;
            for (int t = P.cb[j]; t < P.ce[j]; t++) { int r = P.crow[t]; if (rlive[r]) { fr[nf] = r; fc[nf] = j; nf++; } }
        }
    if (stats) {
        stats[0] = (double)P.r1; stats[1] = (double)P.r2; stats[2] = (double)P.r3; stats[3] = (double)P.czero;
        stats[4] = passes; stats[5] = (double)P.work; stats[6] = wall_now() - t0; stats[7] = stopped; stats[8] = P.bad;
        stats[9] = (double)live_rows;
        if (rules) { stats[10] = (double)P.folds; stats[11] = (double)nf; stats[12] = (double)P.used; stats[13] = (double)P.r5; }
    }
    free(P.rdeg); free(P.cdeg); free(P.mk); free(P.rd); free(P.cd);
    free(P.fd); free(P.fmod); free(P.rcw); free(P.cbw); free(P.cew); free(P.crw);
    return (int)live_cols;
}

int pfa_scp_presolve(int m, int n, const int *roff, const int *rcol, const int *coff, const int *crow, const int64_t *c,
                     int mutant, int max_passes, int cand_cap, double seconds, int incremental, char *rlive, char *cst, double *stats) {
    return pfa_scp_presolve_rules(m, n, roff, rcol, coff, crow, c, mutant, max_passes, cand_cap, seconds, incremental, 0, rlive,
                                  cst, NULL, NULL, NULL, stats);
}
