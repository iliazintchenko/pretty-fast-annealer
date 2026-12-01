// Parity constraints among the hard clauses, solved as a linear system before the search (CryptoMiniSat's Gauss-Jordan,
// Soos, Nohl and Castelluccia, SAT 2009, as a preprocessing; written from the idea, no solver's code).
// A parity constraint x1 + ... + xk = b (mod 2) arrives in clause form as the 2^(k-1) clauses over those k variables
// that forbid the assignments of the wrong parity. A conflict-driven search needs exponentially many learned clauses
// to refute a chain of them and a flip search breaks one with every flip; Gaussian elimination solves the system in
// polynomial time. Here: every such group of 3 to XR_K variables among the hard clauses is found (those clauses
// sorted by their variable sets), and with them the hard units and two-variable parities over the same variables;
// Gauss-Jordan elimination on dense rows of bits; every row the reduced system leaves with one variable is a value
// fixed, with two variables an equality or an inequality: these come back as unit and two-literal clauses, implied by
// the hard clauses, for the preprocessing and the kernel to use. An instance that is a chain of parities with full
// rank is solved by them outright. A system whose elimination would pass XR_WORK word operations is left alone, and
// so is every formula without a parity constraint of three or more variables: its run is unchanged.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define XR_K 5                     // the longest parity constraint looked for
#define XR_WORK 2000000000ULL      // word operations the elimination may take

typedef struct { int32_t v[XR_K]; uint8_t k, mask; } XRec;   // a short hard clause: its variables ascending, their count, bit i: variable i negated

static int xr_cmp(const void *a, const void *b) {
    const XRec *x = a, *y = b;
    if (x->k != y->k) return x->k < y->k ? -1 : 1;
    for (int i = 0; i < x->k; i++) if (x->v[i] != y->v[i]) return x->v[i] < y->v[i] ? -1 : 1;
    return 0;
}

typedef struct { int32_t v[XR_K]; uint8_t k, b; } XEq;   // an equation: the sum of the variables is b

// The clause lit[0..k) as an XRec: its literals by variable, ascending.
static void xr_rec(XRec *x, const int32_t *lit, int k) {
    int32_t l[XR_K];
    for (int i = 0; i < k; i++) {
        int32_t p = lit[i]; int j = i;
        while (j > 0 && (l[j - 1] >> 1) > (p >> 1)) { l[j] = l[j - 1]; j--; }
        l[j] = p;
    }
    x->k = (uint8_t)k; x->mask = 0;
    for (int i = 0; i < k; i++) { x->v[i] = l[i] >> 1; x->mask |= (uint8_t)((l[i] & 1) << i); }
    for (int i = k; i < XR_K; i++) x->v[i] = 0;
}
// The parities among rec[0..nrec), sorted by xr_cmp: groups of equal variable sets holding every clause of one parity,
// appended to eq in that order. A clause forbids the assignment that makes all its literals false, whose parity is that
// of its negations: all 2^(k-1) clauses of negation parity q forbid every assignment of parity q, so the sum is 1 - q.
static long xr_groups(const XRec *rec, long nrec, XEq *eq) {
    long neq = 0;
    for (long a = 0; a < nrec; ) {
        long e = a; uint32_t seen = 0;
        while (e < nrec && xr_cmp(&rec[a], &rec[e]) == 0) seen |= 1u << rec[e++].mask;
        int k = rec[a].k;
        for (int q = 0; q < 2; q++) {
            int have = 0;
            for (uint32_t m = 0; m < (1u << k); m++) have += (__builtin_popcount(m) & 1) == q && (seen >> m & 1);
            if (have == 1 << (k - 1)) { XEq *x = &eq[neq++]; memcpy(x->v, rec[a].v, sizeof x->v); x->k = (uint8_t)k; x->b = (uint8_t)!q; }
        }
        a = e;
    }
    return neq;
}

// The hard clauses 0..nh-1 of off/lits (a literal 2 v + negated; no clause with a variable twice). Returns the number of
// derived clauses, written as literal ranges to *doff (count + 1 entries) and *dlits (both allocated here; NULL when
// the count is 0); *work has the word operations added. cap: the most the call's own work may come to (the run's end as
// the class reads it; UINT64_MAX: none): a reading stage is not begun when its count would take the call past it, and
// the elimination is given up at the first column where the call's count is past it; -1 then.
// What it reads, in the order that lets it stop early: the clause lengths alone (fewer than four clauses of three to
// XR_K literals: no parity of three variables can exist, nothing is copied); then those clauses alone, copied and
// sorted, and the parities among them (none: it ends there, the two-literal clauses never read); only then the units
// and the two-literal clauses over the variables of those parities. The equations are the same as when every clause
// of two to XR_K literals is sorted at once, in the same order (the two-variable parities first, as that sort put
// them, then the longer ones, then the units), so the elimination and what it returns are the same to the bit.
static int xr_run(int n, int nh, const int32_t *off, const int32_t *lits, int32_t **doff, int32_t **dlits, uint64_t *work, uint64_t cap) {
    *doff = *dlits = NULL; uint64_t work0 = *work;
    long nlongc = 0;   // the clauses of three to XR_K literals
    if ((uint64_t)nh > cap) return -1;
    for (int c = 0; c < nh; c++) { int k = off[c + 1] - off[c]; nlongc += k >= 3 && k <= XR_K; }
    *work += (uint64_t)nh;
    if (nlongc < 4) return 0;
    if (*work - work0 + (uint64_t)nlongc * 16 > cap) return -1;

    // the parities of three variables or more
    XRec *rec = malloc((size_t)nlongc * sizeof *rec); long r = 0;
    for (int c = 0; c < nh; c++) { int k = off[c + 1] - off[c]; if (k >= 3 && k <= XR_K) xr_rec(&rec[r++], lits + off[c], k); }
    qsort(rec, (size_t)nlongc, sizeof *rec, xr_cmp);
    *work += (uint64_t)nlongc * 16;
    XEq *lng = malloc(((size_t)nlongc / 4 + 1) * sizeof *lng); long nlong = xr_groups(rec, nlongc, lng);   // a parity is four clauses at least
    free(rec);
    if (!nlong) { free(lng); return 0; }

    // the columns: the variables of those parities, numbered in the order the parities come; the two-variable parities
    // and the units over those variables alone
    if (*work - work0 + (uint64_t)nh > cap) { free(lng); return -1; }
    int32_t *col = malloc(((size_t)n + 1) * sizeof *col), *var = malloc(((size_t)n + 1) * sizeof *var); int C = 0;
    for (int v = 0; v < n; v++) col[v] = -1;
    for (long i = 0; i < nlong; i++) for (int j = 0; j < lng[i].k; j++) if (col[lng[i].v[j]] < 0) { col[lng[i].v[j]] = C; var[C++] = lng[i].v[j]; }
    long nb = 0, nu = 0;
    for (int c = 0; c < nh; c++) {
        int k = off[c + 1] - off[c]; const int32_t *l = lits + off[c];
        if (k == 1) nu += col[l[0] >> 1] >= 0;
        else if (k == 2) nb += col[l[0] >> 1] >= 0 && col[l[1] >> 1] >= 0;
    }
    if (*work - work0 + (uint64_t)nh + (uint64_t)nb * 16 > cap) { *work += (uint64_t)nh; free(lng); free(col); free(var); return -1; }   // the count above made, its sort not
    XRec *bin = malloc(((size_t)nb + 1) * sizeof *bin); long b = 0;
    for (int c = 0; c < nh; c++) { const int32_t *l = lits + off[c]; if (off[c + 1] - off[c] == 2 && col[l[0] >> 1] >= 0 && col[l[1] >> 1] >= 0) xr_rec(&bin[b++], l, 2); }
    qsort(bin, (size_t)nb, sizeof *bin, xr_cmp);
    *work += (uint64_t)nh + (uint64_t)nb * 16;
    XEq *eq = malloc(((size_t)nb + nlong + nu + 1) * sizeof *eq);
    long R = xr_groups(bin, nb, eq);
    free(bin);
    memcpy(eq + R, lng, (size_t)nlong * sizeof *eq); R += nlong;
    free(lng);
    for (int c = 0; c < nh; c++) if (off[c + 1] - off[c] == 1 && col[lits[off[c]] >> 1] >= 0) {
        XEq *x = &eq[R++]; x->v[0] = lits[off[c]] >> 1; x->k = 1; x->b = (uint8_t)!(lits[off[c]] & 1);
    }
    size_t W = ((size_t)C + 1 + 63) / 64;   // a row: the columns, then the right-hand side at bit C
    if ((double)R * (double)W * (double)(R < C ? R : C) > (double)XR_WORK) { free(eq); free(col); free(var); return 0; }
    uint64_t *M = calloc((size_t)R * W, sizeof *M);
    for (long i = 0; i < R; i++) {
        uint64_t *row = M + (size_t)i * W;
        for (int j = 0; j < eq[i].k; j++) { int c = col[eq[i].v[j]]; row[c >> 6] ^= 1ULL << (c & 63); }
        if (eq[i].b) row[C >> 6] ^= 1ULL << (C & 63);
    }
    free(eq);

    // Gauss-Jordan: each column's pivot row cleared from every other row
    long rank = 0; uint64_t ops = 0;
    uint64_t *tmp = malloc(W * sizeof *tmp);
    for (int c = 0; c < C && rank < R; c++) {
        if (*work - work0 + ops + (uint64_t)R * W > cap) {   // the elimination's count, with the matrix's, past cap: given up
            free(tmp); free(M); free(col); free(var); *work += ops + (uint64_t)R * W; return -1;
        }
        long p = -1;
        for (long i = rank; i < R && p < 0; i++) if (M[(size_t)i * W + (c >> 6)] >> (c & 63) & 1) p = i;
        ops += (uint64_t)(R - rank);
        if (p < 0) continue;
        uint64_t *pr = M + (size_t)p * W, *rr = M + (size_t)rank * W;
        if (p != rank) { memcpy(tmp, pr, W * sizeof *tmp); memcpy(pr, rr, W * sizeof *tmp); memcpy(rr, tmp, W * sizeof *tmp); }
        for (long i = 0; i < R; i++) {
            if (i == rank) continue;
            uint64_t *row = M + (size_t)i * W;
            if (!(row[c >> 6] >> (c & 63) & 1)) continue;
            for (size_t w = (size_t)c >> 6; w < W; w++) row[w] ^= rr[w];
            ops += W - ((size_t)c >> 6);
        }
        rank++;
    }
    free(tmp);
    *work += ops + (uint64_t)R * W;

    // what the reduced system gives: a row of one variable fixes it, a row of two ties them; a row of none with the
    // right-hand side set is a contradiction (both units of a variable: the formula has no assignment)
    int32_t *o = malloc(((size_t)2 * R + 3) * sizeof *o), *d = malloc(((size_t)4 * R + 4) * sizeof *d); int nd = 0; long nl = 0;
    o[0] = 0;
    for (long i = 0; i < R; i++) {
        uint64_t *row = M + (size_t)i * W; int cnt = 0, a = -1, b = -1, rhs = (int)(row[C >> 6] >> (C & 63) & 1);
        for (size_t w = 0; w < W && cnt <= 2; w++) {
            uint64_t x = row[w];
            if (w == (size_t)C >> 6) x &= ~(1ULL << (C & 63));
            while (x && cnt <= 2) { int c = (int)(w * 64) + __builtin_ctzll(x); x &= x - 1; if (cnt == 0) a = var[c]; else b = var[c]; cnt++; }
        }
        if (cnt == 0 && rhs) { d[nl++] = 2 * var[0]; o[++nd] = (int32_t)nl; d[nl++] = 2 * var[0] + 1; o[++nd] = (int32_t)nl; break; }
        if (cnt == 1) { d[nl++] = 2 * a + !rhs; o[++nd] = (int32_t)nl; }
        if (cnt == 2) {   // a + b = rhs: equal when 0, opposite when 1
            d[nl++] = 2 * a; d[nl++] = 2 * b + !rhs; o[++nd] = (int32_t)nl;
            d[nl++] = 2 * a + 1; d[nl++] = 2 * b + rhs; o[++nd] = (int32_t)nl;
        }
    }
    free(M); free(col); free(var);
    if (!nd) { free(o); free(d); return 0; }
    *doff = o; *dlits = d;
    return nd;
}
