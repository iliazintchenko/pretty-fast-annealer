// Exact set-cover reductions (the kernel's optimum plus the fixed cost is the instance's optimum), iterated to a fixed point:
//   R1 mandatory: a live row with one live column: the column is fixed in; every live row it covers is removed.
//   R2 row domination: live rows i, i2 with cols(i2) a subset of cols(i) (live columns): row i is implied: removed. Equal
//      rows: the one of larger index is removed.
//   R3 column domination by cost: live columns j, k with rows(j) a subset of rows(k) (live rows) and c_j >= c_k: some
//      optimum avoids j: removed. Equal columns of equal cost: the larger index is removed.
// A column left covering no live row is removed. The domination tests read each candidate against a stamped marker array,
// the candidates drawn from the pivot (the live column of fewest live rows for R2, the live row of fewest live columns for
// R3), at most cand_cap of them per test: skipping a candidate is always sound (fewer reductions, never a wrong one).
// mutant = 1 (a planted fault for the tests): R2 removes the dominating row i2 instead of i.
// The scan is incremental: R2, R3 and R4 test, in index order, only the rows and columns marked since their last test; every
// row and column starts marked. Every row or column that leaves marks, two hops out, every row and column whose test could
// read the change (R2 of row i2 reads i2's live columns, their live degrees, and the pivot column's rows; R3 the transposed
// state), so it gives the same removals in the same order as a full scan of every row and column each pass.
// R2's subset test first checks a 64-bit signature per row (one hashed bit per column the row has held) and stops counting
// once the count can no longer reach, or has reached, the dominated row's degree.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

// In one R3 scan only columns leave. Cache each affected row's two-hop marking charge and last deletion.
typedef struct { uint64_t work; int last; } PreTouch;

// R4 set folding, as in setcoveringsolver (Fontan), after the vertex folding of vertex-cover kernels (Akiba and
// Iwata, TCS 2016). A live column s whose live rows meet exactly two other live columns a and b, c_s = c_a = c_b, every live
// row of s on a or b, neither a nor b on every live row of s, and each of a, b on a live row not of s: some optimum takes s
// alone or a and b without s. So s's rows leave, a and b leave (column state 3), and s becomes s', covering the live rows of
// a or b off s, at cost c_s: s' taken means a and b, s' left means s; the cover costs the kernel's plus c_s per fold. Folds
// are applied one at a time in column order; the folded columns' rows are kept in an arena (cb/ce point into it), and a row
// on a or b has a's (or b's) entry rewritten to s. The log (s, a, b) is unfolded backwards by setcover()'s lift.
// A fold marks what a removal would, before and after; the fold test is incremental on fd, set wherever cd is.
typedef struct {
    int m, n; const int *roff, *rcol, *cb, *ce, *crow; const int64_t *c;   // a column's rows: crow[cb[j] .. ce[j])
    char *rlive, *cst;            // rows: 1 live; columns: 1 live, 2 fixed in, 0 removed, 3 folded away (R4)
    int *rdeg, *cdeg;             // live columns of a live row; live rows of a live column
    int *mk, stamp;               // markers (by column for R2, by row for R3: sized max(m, n))
    long r1, r2, r3, czero; uint64_t work, wcap; int bad;   // wcap: the work at which the tests stop (0: none)
    double cpu_end; int late, tick; uint64_t wseen;   // the process CPU time at which the tests stop (0: none), read by pre_over
    char *rd, *cd;                // rows (R2) and columns (R3) marked since their last test
    char *fd, *fmod;              // columns marked for the fold test; columns whose rows a fold rewrote
    int *rcw, *cbw, *cew, *crw; long cap, used;   // R4's own writable rows (rcol copy), column ranges and arena
    int *flog; long folds;        // R4's log: (s, a, b) per fold
    uint64_t *rsig;               // R2: per row, one hashed bit per column it has held (a superset of its live columns)
    PreTouch *touch;              // indexed by row during R3 only
} Pre;

static inline uint64_t pre_bit(int k) { return 1ULL << (((uint64_t)(uint32_t)k * 0x9E3779B97F4A7C15ULL) >> 58); }

#define PRE_MARKC(P, q) do { (P)->cd[q] = 1; (P)->fd[q] = 1; } while (0)

static int pre_stop(const Pre *P) { return P->late || (P->wcap && P->work >= P->wcap); }   // the tests stop
static int pre_over(Pre *P) {   // pre_stop, the CPU clock read every 1024 calls or 2^22 work
    if (P->cpu_end > 0 && !P->late && (++P->tick >= 1024 || P->work - P->wseen >= (1u << 22))) {
        P->tick = 0; P->wseen = P->work; P->late = cpu_now() >= P->cpu_end;
    }
    return pre_stop(P);
}

// The marks feed only the tests, so once the tests stop (work cap or clock) they stop too (their reads counted until then).
static void pre_row_gone(Pre *P, int i) {   // row i leaves (before its columns' degrees fall): R2 one hop, R3 two hops
    for (int t = P->roff[i]; t < P->roff[i + 1] && !pre_over(P); t++) {
        int k = P->rcol[t];
        if (P->cst[k] != 1) continue;
        PRE_MARKC(P, k);                                      // R3: k's live rows and degree change
        for (int u = P->cb[k]; u < P->ce[k]; u++) {
            int r = P->crow[u];
            if (r == i || !P->rlive[r]) continue;
            P->rd[r] = 1;                                     // R2: k's degree (a pivot) and i as a candidate, for the rows on k
            for (int v = P->roff[r]; v < P->roff[r + 1]; v++) { int q = P->rcol[v]; if (P->cst[q] == 1) PRE_MARKC(P, q); }   // R3: k as a candidate of the columns sharing r
            if (P->wcap) P->work += (uint64_t)(P->roff[r + 1] - P->roff[r]) * MEM_SEQ;
        }
    }
}

static void pre_col_gone(Pre *P, int j) {   // column j leaves (before its rows' degrees fall): R2 two hops, R3 one hop
    for (int t = P->cb[j]; t < P->ce[j] && !pre_over(P); t++) {
        int r = P->crow[t];
        if (!P->rlive[r]) continue;
        PreTouch *a = P->touch ? P->touch + r : NULL;
        if (a && a->last) {
            // The first scan marked every surviving neighbour. Only the departing column's charge leaves.
            if (P->wcap) a->work -= (uint64_t)(P->ce[j] - P->cb[j]) * MEM_SEQ;
            P->work += a->work;
            a->last = j + 1;
            continue;
        }
        uint64_t before = P->work;
        P->rd[r] = 1;                                         // R2: r's live columns and degree change
        for (int v = P->roff[r]; v < P->roff[r + 1]; v++) {
            int q = P->rcol[v];
            if (q == j || P->cst[q] != 1) continue;
            PRE_MARKC(P, q);                                  // R3: r's degree (a pivot) and j as a candidate, for the columns on r
            for (int u = P->cb[q]; u < P->ce[q]; u++) { int s = P->crow[u]; if (P->rlive[s]) P->rd[s] = 1; }   // R2: r as a candidate of the rows sharing q
            if (P->wcap) P->work += (uint64_t)(P->ce[q] - P->cb[q]) * MEM_SEQ;
        }
        if (a) { a->work = P->work - before; a->last = j + 1; }
    }
}

static void pre_remove_row(Pre *P, int i) {
    pre_row_gone(P, i);
    P->rlive[i] = 0;
    for (int t = P->roff[i]; t < P->roff[i + 1]; t++) {
        int k = P->rcol[t];
        if (P->cst[k] == 1 && --P->cdeg[k] == 0) { P->cst[k] = 0; P->czero++; }
    }
    P->work += (uint64_t)(P->roff[i + 1] - P->roff[i]) * (MEM_SEQ + 2 * MEM_LINE);
}

static void pre_remove_col(Pre *P, int j) {
    if (!P->touch) {
        P->touch = calloc(P->m, sizeof(PreTouch));
        if (!P->touch) abort();
    }
    pre_col_gone(P, j);
    P->cst[j] = 0;
    for (int t = P->cb[j]; t < P->ce[j]; t++) {
        int r = P->crow[t];
        if (P->rlive[r] && --P->rdeg[r] == 0) P->bad = 1;   // a live row left bare: cannot happen when R3 is sound
    }
    P->work += (uint64_t)(P->ce[j] - P->cb[j]) * (MEM_SEQ + 2 * MEM_LINE);
}

static void pre_fix_col(Pre *P, int j) {
    pre_col_gone(P, j);   // a superset of the marks its rows' removals make
    P->cst[j] = 2;
    for (int t = P->cb[j]; t < P->ce[j]; t++) { int r = P->crow[t]; if (P->rlive[r]) pre_remove_row(P, r); }
    P->work += (uint64_t)(P->ce[j] - P->cb[j]) * (MEM_SEQ + MEM_LINE);
}

static int pre_r1(Pre *P) {
    int ch = 0;
    for (int i = 0; i < P->m && !pre_over(P); i++) {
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
    for (int i2 = 0; i2 < P->m && !pre_over(P); i2++) {
        if (!P->rlive[i2] || P->rdeg[i2] < 1) continue;
        if (!P->rd[i2]) continue; P->rd[i2] = 0;   // untouched since a test that found nothing
        int p = -1, s = 0; uint64_t sig2 = 0;   // s: i2's stamped columns; sig2 their bits
        P->stamp++;
        for (int t = P->roff[i2]; t < P->roff[i2 + 1]; t++) {
            int k = P->rcol[t];
            if (P->cst[k] != 1) continue;
            P->mk[k] = P->stamp; s++; sig2 |= pre_bit(k);
            if (p < 0 || P->cdeg[k] < P->cdeg[p]) p = k;
        }
        P->work += (uint64_t)(P->roff[i2 + 1] - P->roff[i2]) * (MEM_SEQ + 2 * MEM_LINE);
        if (p < 0) continue;
        int seen = 0;
        // a bit of sig2 missing from rsig[i] means a column of i2 not in i; the count stops once it cannot reach rdeg[i2]
        // or, when s = rdeg[i2], once it has
        const int need = P->rdeg[i2], exact = s == need;
        for (int t = P->cb[p]; t < P->ce[p] && seen < cand_cap; t++) {
            int i = P->crow[t];
            if (i == i2 || !P->rlive[i]) continue;
            if (P->rdeg[i] < P->rdeg[i2] || (P->rdeg[i] == P->rdeg[i2] && i < i2)) continue;
            seen++;
            if (exact && (P->rsig[i] & sig2) != sig2) { P->work += MEM_LINE; continue; }
            int cnt = 0;
            const int u0 = P->roff[i], u1 = P->roff[i + 1];
            int u = u0;
            for (; u < u1; u++) {
                if (cnt + (u1 - u) < need || (exact && cnt == need)) break;
                int k = P->rcol[u]; if (P->cst[k] == 1 && P->mk[k] == P->stamp) cnt++;
            }
            P->work += (uint64_t)(u - u0) * (MEM_SEQ + 2 * MEM_LINE);
            if (cnt == P->rdeg[i2]) {                         // cols(i2) within cols(i): row i implied
                if (mutant) { pre_remove_row(P, i2); P->r2++; ch = 1; break; }   // planted fault: the wrong row
                pre_remove_row(P, i); P->r2++; ch = 1;
            }
        }
    }
    return ch;
}

static int pre_r3(Pre *P, int cand_cap) {
    int ch = 0;
    for (int j = 0; j < P->n && !pre_over(P); j++) {
        if (P->cst[j] != 1) continue;
        if (!P->cd[j]) continue; P->cd[j] = 0;    // untouched since a test that found nothing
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
    if (P->touch) {
        // A column tested before the last deletion on its row needs another test on the next pass.
        for (int r = 0; r < P->m && !pre_stop(P); r++) if (P->touch[r].last) {
            for (int t = P->roff[r]; t < P->roff[r + 1]; t++) {
                int q = P->rcol[t];
                if (q + 1 < P->touch[r].last) P->cd[q] = 1;
            }
        }
        free(P->touch); P->touch = NULL;
    }
    return ch;
}

static int pre_fold(Pre *P) {   // R4 (the header): one scan of the live columns in order, each fold applied at once
    int ch = 0;
    for (int s = 0; s < P->n && !pre_over(P); s++) {
        if (P->cst[s] != 1) continue;
        if (!P->fd[s]) continue; P->fd[s] = 0;   // untouched since a test that found nothing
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
        // as removals mark: s's rows, a, b and s (its rows change) leave
        for (int t = P->cb[s]; t < P->ce[s]; t++) { int r = P->crow[t]; if (P->rlive[r]) pre_row_gone(P, r); }
        pre_col_gone(P, a); pre_col_gone(P, b); pre_col_gone(P, s);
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
                if (!hit) { P->rcw[v] = s; hit = 1; P->rsig[r] |= pre_bit(s); } else P->rdeg[r]--;
            }
            P->work += (uint64_t)(P->roff[r + 1] - P->roff[r]) * (MEM_SEQ + MEM_LINE);
        }
        P->cst[a] = 3; P->cst[b] = 3;
        P->cbw[s] = (int)beg; P->cew[s] = (int)P->used; P->cdeg[s] = (int)(P->used - beg); P->fmod[s] = 1;
        P->flog[3 * P->folds] = s; P->flog[3 * P->folds + 1] = a; P->flog[3 * P->folds + 2] = b; P->folds++;
        pre_col_gone(P, s); PRE_MARKC(P, s);   // s' as it now stands: its rows, the columns on them, two hops
        ch = 1;
    }
    return ch;
}

// The presolve. rlive (m) and cst (n) are written: rows 1 live / 0 removed; columns 1 live / 2 fixed in / 0 removed / 3 folded
// away (R4). stats (13): fixed (R1), rows removed by R2, columns removed by R3, columns removed as covering nothing, passes,
// work, seconds, stopped (1: the clock, the passes or work_cap ran out before a fixed point), bad (1: a row left bare: a
// fault), live rows, folds (R4), the folded live columns' entries written to (fr, fc), arena entries. Returns the live
// columns. work_cap > 0: the tests stop once the work reaches it; cpu_end > 0: once the process CPU time (cpu_now) reaches
// it (sound either way: the reductions made so far).
// flog (3 * (n / 2 + 1) ints): the folds' (s, a, b) in order; fr, fc (nnz ints each): the live rows of each live column a
// fold rewrote (entries the input no longer gives).
int pfa_scp_presolve(int m, int n, const int *roff, const int *rcol, const int *coff, const int *crow, const int64_t *c,
                     int mutant, int max_passes, int cand_cap, double cpu_end, char *rlive, char *cst, int *flog, int *fr,
                     int *fc, double *stats, uint64_t work_cap) {
    Pre P = {0};
    P.m = m; P.n = n; P.roff = roff; P.c = c; P.rlive = rlive; P.cst = cst; P.wcap = work_cap; P.cpu_end = cpu_end;
    P.rdeg = malloc((size_t)m * sizeof(int)); P.cdeg = malloc((size_t)n * sizeof(int));
    P.mk = calloc((size_t)(m > n ? m : n), sizeof(int));
    // every row and column marked at the start: the first pass tests them all
    P.rd = malloc((size_t)m + 1); P.cd = malloc((size_t)n + 1); P.fd = malloc((size_t)n + 1);
    memset(P.rd, 1, (size_t)m + 1); memset(P.cd, 1, (size_t)n + 1); memset(P.fd, 1, (size_t)n + 1);
    // R4's writable copies: the rows' columns, the columns' ranges, and the arena (doubles when full)
    long nnz = coff[n];
    P.flog = flog; P.fmod = calloc((size_t)n + 1, 1);
    P.rcw = malloc(((size_t)roff[m] + 1) * sizeof(int)); memcpy(P.rcw, rcol, (size_t)roff[m] * sizeof(int)); P.rcol = P.rcw;
    P.cbw = malloc(((size_t)n + 1) * sizeof(int)); P.cew = malloc(((size_t)n + 1) * sizeof(int));
    for (int j = 0; j < n; j++) { P.cbw[j] = coff[j]; P.cew[j] = coff[j + 1]; }
    P.cb = P.cbw; P.ce = P.cew;
    P.cap = nnz < 8 ? 16 : 2 * nnz; P.used = nnz;
    P.crw = malloc((size_t)P.cap * sizeof(int)); memcpy(P.crw, crow, (size_t)nnz * sizeof(int)); P.crow = P.crw;
    for (int i = 0; i < m; i++) { rlive[i] = 1; P.rdeg[i] = roff[i + 1] - roff[i]; }
    P.rsig = malloc((size_t)(m ? m : 1) * sizeof(uint64_t));
    for (int i = 0; i < m; i++) { uint64_t g = 0; for (int t = roff[i]; t < roff[i + 1]; t++) g |= pre_bit(rcol[t]); P.rsig[i] = g; }
    P.work += (uint64_t)roff[m] * MEM_SEQ + (uint64_t)m * MEM_SEQ8;
    for (int j = 0; j < n; j++) { P.cdeg[j] = coff[j + 1] - coff[j]; cst[j] = P.cdeg[j] > 0; if (!P.cdeg[j]) P.czero++; }
    double t0 = wall_now(); int passes = 0, stopped = 0;
    for (;;) {
        if (passes >= max_passes || pre_over(&P)) { stopped = 1; break; }
        passes++;
        int ch = pre_r1(&P);
        ch |= pre_r2(&P, cand_cap, mutant);
        ch |= pre_r1(&P);
        ch |= pre_r3(&P, cand_cap);
        ch |= pre_fold(&P);
        if (!ch) break;
    }
    long live_rows = 0, live_cols = 0, nf = 0;
    for (int i = 0; i < m; i++) live_rows += rlive[i];
    for (int j = 0; j < n; j++) live_cols += cst[j] == 1;
    for (int j = 0; j < n; j++) {
        if (cst[j] != 1 || !P.fmod[j]) continue;
        for (int t = P.cb[j]; t < P.ce[j]; t++) { int r = P.crow[t]; if (rlive[r]) { fr[nf] = r; fc[nf] = j; nf++; } }
    }
    if (stats) {
        stats[0] = (double)P.r1; stats[1] = (double)P.r2; stats[2] = (double)P.r3; stats[3] = (double)P.czero;
        stats[4] = passes; stats[5] = (double)P.work; stats[6] = wall_now() - t0; stats[7] = stopped; stats[8] = P.bad;
        stats[9] = (double)live_rows; stats[10] = (double)P.folds; stats[11] = (double)nf; stats[12] = (double)P.used;
    }
    free(P.rdeg); free(P.cdeg); free(P.mk); free(P.rd); free(P.cd); free(P.rsig);
    free(P.fd); free(P.fmod); free(P.rcw); free(P.cbw); free(P.cew); free(P.crw);
    return (int)live_cols;
}
