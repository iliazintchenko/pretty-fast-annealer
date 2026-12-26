// An LP tree for integer and mixed programs (binary_program()'s BINARY_LPTREE). Rows lo <= a x <= hi; each row's
// logical s = a x takes the row's range as its bounds, so the LP is [A, -I] (x, s) = 0 within the variables' bounds.
// The LP: a bounded dual simplex on a sparse LU of the basis (left-looking, logicals first, threshold 0.1 pivoting
// toward rows of fewest basic columns; product-form etas, the LU afresh every BASIS_REFAC pivots and x_B, y and the
// reduced costs recomputed), dual steepest edge, the pivot row by the rows rho holds or, when they hold more than
// MT_COLW of the entries, by columns (the same values and choices), Harris's ratio test (with flips, uhps_mipt's last
// argument: the bound-flipping ratio test: the breakpoints sorted, each group within Harris's bound
// passed, its variables to their other bounds, while the leaving row stays infeasible). Every nonbasic variable sits
// at the bound its reduced cost prefers within tolerance (missing row sides bounded by activities where possible,
// infinities still left boxed for the simplex only), so any basis is dual
// feasible whatever the bounds: a plunge's child starts from the basis its parent left; a node taken from the heap, in
// a tree given a point, from its parent's basis when the store (mt_keep) still holds it, else (and in a tree given
// none, whose points come from the plunges' LPs) from the last node's. The rows are scaled by their largest
// |coefficient|. Perturbations break ties. The tree subtracts their maximum variation over the box from
// the original cost of an LP point to bound the node. When that variation could hide an improvement even
// at an integral point, the first feasible basis is repriced and optimized under the original objective.
// A node: its branchings from the root applied to the root's bounds, the rows and the cutoff row (the costs below the
// best less delta) propagated (a row's activity range tightens each variable's bounds, integers rounded; its terms on
// the free members of an exactly-one or at-most-one row of binaries bounded as one group, as in the presolve), the LP
// solved; pruned when infeasible or its value reaches the cutoff; its point with the integers rounded kept when it
// holds and is better; else the branch chosen by reliability branching (mt_rel), the child toward the best point's
// value (the nearer integer when none; the one strong branching left when it found the other empty) plunged into at
// once, the other kept on a heap by its parent's value; a plunge's end pops the heap's deepest node until a point is
// known, then its least bound. Every program is presolved first (mp_presolve) and its points carried back; RENS
// (mt_rens) searches the presolved program under the root LP's integral values.
// The LP changed in place (a column generation's master): columns appended nonbasic at their lower bounds (mt_grow) or
// nonbasic ones dropped (mt_drop), the basis and its LU kept; a basis set (mt_setbasis); appended columns priced in by
// the bounded primal simplex (mt_primal: devex, Harris, bound flips, the basic variables' bounds widened against
// degenerate steps), the dual simplex after it (mt_resolve); its LU by right-looking Markowitz where asked (mt_factor_mk).
// Where every scaled coefficient is 1, the pivot row by columns sums rho's entries (the same values and choices).
// uhps_mipt().
#include "basis.h"
#include <time.h>

#define MT_BIG 1e7
#define MT_COLW 0.4
#define MT_LHEAP 8

typedef struct {
    int m, n;
    int *cb, *ci, *rb, *rc;     // A scaled, by columns and by rows
    double *cv, *rv, *c, *cost;  // c: the perturbed costs (the LP's), cost: the true
    double *lb, *ub;            // the LP's bounds of the n + m variables (boxed)
    double *blo, *bup;          // the structurals' bounds now (+-inf allowed)
    double *rlo, *rup;          // the rows' ranges, scaled
    uint8_t *st;                // a nonbasic variable at its upper bound
    int32_t *head, *pos;
    double *xb, *y, *dj, *al, *rho, *tau, *wa, *ar, *dse, *cnd;
    int32_t *tl, *cl, *ca; uint8_t *tin;   // ca: each column entry's index in the rows
    double *rz; int colw;       // rz: rho with its entries within 1e-12 of 0 as 0; colw: the last pivot row by columns
    int32_t *rinv, *ord, *rcnt, *pat;
    SparseBasis basis;
    int fresh, loose;           // loose: the last optimum depends on an artificial bound
    int reprice;                // 1: restore original costs at primal feasibility, -1: restored
    double residual;            // worst improvement from reduced costs inside the sign tolerance
    int64_t piv, work, wlim;   // wlim > 0: the solves stop (out of time) past this much work
    int64_t plim, nfac;         // plim > 0: the dual simplex stops (out of time) at this many pivots; nfac: LUs made
    double *sc;                 // the rows' scales: 1 / largest |coefficient|
    uint8_t *rint;              // a row of integer variables and integer coefficients (its logical takes integer values)
    int keep;                   // mt_duals leaves the nonbasic variables where st puts them (the primal simplex)
    int nodse, stale;           // pivots leave the dual steepest-edge weights as they are; the weights are stale
    int unit;                   // every coefficient of A (scaled) is 1 (the pivot row by columns sums rho's entries)
    int mk;                     // the LU by Markowitz (mt_factor_mk); its workspace (m x m):
    double *mkV; uint8_t *mkM; int32_t *mkR, *mkC, *mkI;
    uint64_t prs;               // the cost perturbations' stream, for columns appended (mt_grow)
    int bfrt;                   // the dual ratio test passes the breakpoints whose bound flips leave the leaving row infeasible
    struct MtBk { double r, h; int t; } *bk; int bcap;   // its breakpoints by ratio, each with the least Harris bound from it on

    // Unit incidence form A x + s = 1. Equality slacks and banned columns are fixed
    // at zero. All other variables have just a lower bound. Cuts extend both CSR views.
    const int64_t *coff, *roff; const int32_t *crow, *rcol;
    int m0, cap, nw, nc, dstale;
    int32_t *W, *jhead, *enext, *ecut, *ecol, *cbeg;
    int64_t ne, ecap;
    uint8_t *ban, *inW;
    double deadline;
    int rounds, per;
} Mt;

static int mf_cmp(const void *a, const void *b) { double x = ((const double *)a)[0], y = ((const double *)b)[0]; return x < y ? -1 : x > y ? 1 : 0; }

// Positive part of the dual minus the cutoff on a grid of 2^-32. Each term has magnitude
// below 2^95 and each sum fewer than 2^31 terms. The column corrections only lower the bound.
static __int128 mt_incidence_certificate(const Mt *L, const int64_t *cost, const double *price, double sign,
                                         int leaf, __int128 *loss, double end) {
    const int64_t unit = INT64_C(1) << 32;
    __int128 y[L->m], gap = cost ? unit : 0;
    for (int r = 0; r < L->m; r++) {
        if (!(fabs(price[r]) < 0x1p63)) return 0;
        y[r] = (__int128)(sign * price[r] * unit);
        if (r < L->m0 || y[r] < 0) gap += y[r];
        int k = L->head[r];
        if (leaf && k < L->n && L->xb[r] > 1e-6) gap -= (__int128)cost[k] * unit;
    }
    for (int j = 0; gap > 0 && j < L->n; j++) {
        if (end && !(j & 4095) && cpu_now() >= end) return 0;
        if (L->ban[j]) continue;
        __int128 d = cost ? (__int128)cost[j] * unit : 0;
        for (int64_t q = L->coff[j]; q < L->coff[j + 1]; q++) d -= y[L->crow[q]];
        for (int e = L->jhead[j]; e >= 0; e = L->enext[e]) d -= y[L->m0 + L->ecut[e]];
        if (d < 0) gap += d;
        if (loss) loss[j] = d > 0 ? d : 0;
    }
    return gap > 0 ? gap : 0;
}

static inline int mt_zero(const Mt *L, int k) { return k >= L->n ? k - L->n < L->m0 : L->ban[k]; }   // fixed at 0
static double mt_dot(const Mt *L, const double *v, int j) {   // v over the rows of column j
    double s = 0;
    for (int64_t q = L->coff[j]; q < L->coff[j + 1]; q++) s += v[L->crow[q]];
    for (int e = L->jhead[j]; e >= 0; e = L->enext[e]) s += v[L->m0 + L->ecut[e]];
    return s;
}

static double mt_d(const Mt *L, int k) { return k < L->n ? L->c[k] - mt_dot(L, L->y, k) : -L->y[k - L->n]; }

static void mt_rho(Mt *L, int r) {   // rho = row r of B^-1
    memset(L->tau, 0, sizeof(double) * L->m);
    L->tau[r] = 1;
    L->work += basis_btran(&L->basis, L->m, L->tau, L->rho);
}

static inline double mt_nb(const Mt *L, int k) { return L->st[k] ? L->ub[k] : L->lb[k]; }

static void mt_scatter(const Mt *L, int k, double *x) {   // column k into x (rows)
    if (k >= L->n) { x[k - L->n] = L->coff ? 1 : -1; return; }
    if (L->coff) {
        for (int64_t q = L->coff[k]; q < L->coff[k + 1]; q++) x[L->crow[q]] = 1;
        for (int e = L->jhead[k]; e >= 0; e = L->enext[e]) x[L->m0 + L->ecut[e]] = 1;
        return;
    }
    for (int q = L->cb[k]; q < L->cb[k + 1]; q++) x[L->ci[q]] = L->cv[q];
}

// y, the reduced costs (each nonbasic variable moved to the bound its reduced cost prefers), then x_B
static void mt_duals(Mt *L) {
    int m = L->m, n = L->n;
    L->residual = 0;
    for (int r = 0; r < m; r++) L->tau[r] = L->head[r] < n ? L->c[L->head[r]] : 0;
    L->work += basis_btran(&L->basis, m, L->tau, L->y);
    double *a = L->wa;
    if (L->coff) {
        for (int i = 0; i < m; i++) a[i] = 1;
        L->work += basis_ftran(&L->basis, m, a, L->xb);
        for (int j = 0; j < n; j++) L->dj[j] = mt_d(L, j);
        for (int i = L->m0; i < m; i++) L->dj[n + i] = -L->y[i];
        L->work += L->coff[n] + L->ne;
        L->fresh = 1; L->dstale = 0;
        return;
    }
    for (int k = 0; k < n + m; k++) {
        if (L->pos[k] >= 0) { L->dj[k] = 0; continue; }
        double d;
        if (k < n) { d = L->c[k]; for (int q = L->cb[k]; q < L->cb[k + 1]; q++) d -= L->cv[q] * L->y[L->ci[q]]; }
        else d = L->y[k - n];
        L->dj[k] = d;
        if (L->lb[k] >= L->ub[k]) L->st[k] = 0;
        else if (!L->keep) {
            // Even a tiny price can move the objective appreciably over a wide range.
            double width = L->ub[k] - L->lb[k];
            double tol = L->reprice < 0 ? 1e-7 / fmax(1, width) : 1e-7;
            if (d < -tol) L->st[k] = 1;
            else if (d > tol) L->st[k] = 0;
            else if (L->st[k] ? d > 0 : d < 0) L->residual += fabs(d) * width;
        }
        double v = mt_nb(L, k);
        if (v == 0) continue;
        if (k < n) for (int q = L->cb[k]; q < L->cb[k + 1]; q++) a[L->ci[q]] -= L->cv[q] * v;
        else a[k - n] += v;
    }
    L->work += basis_ftran(&L->basis, m, a, L->xb);
    L->work += 2 * (int64_t)L->cb[n] + n + m;
    L->fresh = 1;
}

HEAP_FIXED(mt_h, int32_t, int, a < b)

// Structural column pattern in scatter order, including appended rows.
static int mt_pattern(const Mt *L, int k, int *pat) {
    int np = 0;
    if (L->coff) {
        for (int64_t q = L->coff[k]; q < L->coff[k + 1]; q++) pat[np++] = L->crow[q];
        for (int e = L->jhead[k]; e >= 0; e = L->enext[e]) pat[np++] = L->m0 + L->ecut[e];
    } else for (int q = L->cb[k]; q < L->cb[k + 1]; q++) pat[np++] = L->ci[q];
    return np;
}

static int mt_factor_mk(Mt *L);
static int mt_factor(Mt *L) {   // the LU of the basis afresh, then mt_duals; 0 when singular
    int m = L->m, n = L->n;
    if (L->mk) return mt_factor_mk(L);
    double *x = L->wa;
    int32_t *rinv = L->rinv, *ord = L->ord, *rc = L->rcnt, *pat = L->pat, *mark = L->tl;
    SparseBasis *B = &L->basis;
    B->neta = 0; L->nfac++;
    for (int i = 0; i < m; i++) { rinv[i] = -1; rc[i] = 0; }
    for (int r = 0; r < m; r++) if (L->head[r] >= n) rinv[L->head[r] - n] = 0;
    int64_t *cnt = calloc(m + 3, sizeof(int64_t));
    for (int r = 0; r < m; r++) {
        int k = L->head[r], a = 0;
        if (k < n) {
            int np = mt_pattern(L, k, pat);
            for (int q = 0; q < np; q++) if (rinv[pat[q]] < 0) { a++; rc[pat[q]]++; }
            a++;
        }
        ord[r] = a; cnt[a + 1]++;
    }
    for (int a = 0; a <= m + 1; a++) cnt[a + 1] += cnt[a];
    for (int r = 0; r < m; r++) pat[cnt[ord[r]]++] = r;
    memcpy(ord, pat, sizeof(int32_t) * m);
    free(cnt);
    for (int i = 0; i < m; i++) { rinv[i] = -1; mark[i] = 0; }
    int64_t nl = 0, nu = 0, ops = 0;
    int ok = 1;
    int32_t *heap = malloc(sizeof(int32_t) * (m + 1));
    for (int t = 0; t < m && ok; t++) {
        int p = ord[t], k = L->head[p];
        B->Lp[t] = (int32_t)nl; B->Up[t] = (int32_t)nu; B->pcol[t] = p;
        basis_reserve(&B->Li, &B->Lx, &B->lcap, nl + m);
        basis_reserve(&B->Ui, &B->Ux, &B->ucap, nu + m);
        int np = 0;
        mt_scatter(L, k, x);
        if (k >= n) pat[np++] = k - n;
        else np = mt_pattern(L, k, pat);
        int hn = 0, s = 0;
        for (int i = 0; i < np; i++) { mark[pat[i]] = 1; if (rinv[pat[i]] >= 0) mt_hpush(heap, &hn, rinv[pat[i]]); }
        int pushed = hn;
        // L solve: the entries in pivoted rows go to U, pivot by pivot in order; the pivots the pattern reaches by a
        // heap while it has taken at most t / MT_LHEAP of them, then every later pivot scanned
        for (;;) {
            int scan = (int64_t)pushed * MT_LHEAP > t;
            if (!scan && !hn) break;
            if (scan) { if (s >= t) break; } else s = mt_hpop(heap, &hn);
            int pr = B->prow[s]; double v = x[pr];
            if (v != 0) {
                x[pr] = 0; B->Ui[nu] = s; B->Ux[nu++] = v;
                for (int32_t e = B->Lp[s]; e < B->Lp[s + 1]; e++) {
                    int i = B->Li[e];
                    if (!mark[i]) { mark[i] = 1; pat[np++] = i; if (rinv[i] >= 0 && !scan) { mt_hpush(heap, &hn, rinv[i]); pushed++; } }
                    x[i] -= B->Lx[e] * v;
                }
                ops += B->Lp[s + 1] - B->Lp[s];
            }
            s++;
        }
        ops += t + np;
        ok = basis_pivot(B, t, np, pat, rc, rinv, x, &nl);
        for (int a = 0; a < np; a++) { x[pat[a]] = 0; mark[pat[a]] = 0; }
    }
    free(heap);
    B->Lp[m] = (int32_t)nl; B->Up[m] = (int32_t)nu;
    L->work += ops + 4 * (int64_t)m;
    if (!ok) return 0;
    mt_duals(L);
    L->fresh = 2;
    return 1;
}

static inline void mk_out(int32_t *hd, int32_t *nx, int32_t *pv, int v, int c) {
    if (pv[v] >= 0) nx[pv[v]] = nx[v]; else hd[c] = nx[v];
    if (nx[v] >= 0) pv[nx[v]] = pv[v];
}
static inline void mk_in(int32_t *hd, int32_t *nx, int32_t *pv, int v, int c) {
    nx[v] = hd[c]; pv[v] = -1;
    if (hd[c] >= 0) pv[hd[c]] = v;
    hd[c] = v;
}

// the LU afresh by right-looking Markowitz: the active matrix's values dense (m x m) with each row's and column's
// pattern, the pivot of least (r - 1)(c - 1) of threshold 0.1 in its column among the sparsest lines (columns, then
// rows, of each count; at least 4 searched), the same factors' layout as mt_factor's; 0 when singular
static int mt_factor_mk(Mt *L) {
    int m = L->m, n = L->n;
    size_t mm = (size_t)m * m;
    if (!L->mkV) {
        L->mkV = calloc(mm, sizeof(double)); L->mkM = calloc(mm, 1);
        L->mkR = malloc(sizeof(int32_t) * mm); L->mkC = malloc(sizeof(int32_t) * mm); L->mkI = malloc(sizeof(int32_t) * 16 * (m + 1));
    }
    double *V = L->mkV; uint8_t *M = L->mkM; int32_t *R = L->mkR, *C = L->mkC;
    int32_t *rl = L->mkI, *cl = rl + m, *rc = cl + m, *cc = rc + m, *rd = cc + m, *cd = rd + m, *rhd = cd + m, *chd = rhd + m + 1,
            *rnx = chd + m + 1, *rpv = rnx + m, *cnx = rpv + m, *cpv = cnx + m, *stp = cpv + m, *lr = stp + m, *up = lr + m;
    SparseBasis *B = &L->basis;
    B->neta = 0; L->nfac++;
    for (int i = 0; i < m; i++) { rl[i] = cl[i] = rc[i] = cc[i] = rd[i] = cd[i] = 0; }
    for (int p = 0; p < m; p++) {
        int k = L->head[p];
        if (k >= n) { int i = k - n; V[(size_t)i * m + p] = -1; M[(size_t)i * m + p] = 1; R[(size_t)i * m + rl[i]++] = p; C[(size_t)p * m + cl[p]++] = i; continue; }
        for (int q = L->cb[k]; q < L->cb[k + 1]; q++) {
            int i = L->ci[q]; size_t x = (size_t)i * m + p;
            V[x] = L->cv[q]; M[x] = 1; R[(size_t)i * m + rl[i]++] = p; C[(size_t)p * m + cl[p]++] = i;
        }
    }
    for (int c = 0; c <= m; c++) rhd[c] = chd[c] = -1;
    for (int i = 0; i < m; i++) { rc[i] = rl[i]; mk_in(rhd, rnx, rpv, i, rc[i]); }
    for (int p = 0; p < m; p++) { cc[p] = cl[p]; mk_in(chd, cnx, cpv, p, cc[p]); }
    int64_t nl = 0, nu = 0, ops = 2 * (int64_t)m;
    int ok = 1, ucap = 4 * m;
    int32_t *us = malloc(sizeof(int32_t) * 2 * ucap); double *uv = malloc(sizeof(double) * ucap), *uw = malloc(sizeof(double) * m);
    for (int t = 0; t < m && ok; t++) {
        int br = -1, bp = -1, ns = 0; int64_t bc = INT64_MAX; double bv = 0;
        for (int c = 1; c <= m && !(br >= 0 && (ns >= 4 || bc == 0)); c++) {
            for (int p = chd[c]; p >= 0 && !(br >= 0 && (ns >= 4 || bc == 0)); p = cnx[p]) {
                double amax = 0; int32_t *Cp = C + (size_t)p * m; int w = 0;
                for (int a = 0; a < cl[p]; a++) { int i = Cp[a]; if (rd[i]) continue; Cp[w++] = i; if (fabs(V[(size_t)i * m + p]) > amax) amax = fabs(V[(size_t)i * m + p]); }
                ops += cl[p]; ns++; cl[p] = w;
                if (amax < 1e-9) continue;
                for (int a = 0; a < cl[p]; a++) {
                    int i = Cp[a]; double v = fabs(V[(size_t)i * m + p]);
                    if (rd[i] || v < 0.1 * amax) continue;
                    int64_t cost = (int64_t)(rc[i] - 1) * (c - 1);
                    if (cost < bc || (cost == bc && v > bv)) { bc = cost; bv = v; br = i; bp = p; }
                }
            }
            for (int r = rhd[c]; r >= 0 && !(br >= 0 && (ns >= 4 || bc == 0)); r = rnx[r]) {
                int32_t *Rr = R + (size_t)r * m; int w = 0;
                ns++;
                for (int a = 0; a < rl[r]; a++) {   // (the done columns' entries out, their values zeroed)
                    int p = Rr[a]; if (cd[p]) { V[(size_t)r * m + p] = 0; M[(size_t)r * m + p] = 0; continue; }
                    Rr[w++] = p;
                    double v = fabs(V[(size_t)r * m + p]), amax = 0;
                    int64_t cost = (int64_t)(c - 1) * (cc[p] - 1);
                    if (v < 1e-9 || cost > bc || (cost == bc && v <= bv)) continue;
                    int32_t *Cp = C + (size_t)p * m; int u = 0;
                    for (int b = 0; b < cl[p]; b++) { int i = Cp[b]; if (rd[i]) continue; Cp[u++] = i; if (fabs(V[(size_t)i * m + p]) > amax) amax = fabs(V[(size_t)i * m + p]); }
                    cl[p] = u;
                    ops += cl[p];
                    if (v >= 0.1 * amax) { bc = cost; bv = v; br = r; bp = p; }
                }
                ops += rl[r]; rl[r] = w;
            }
        }
        if (br < 0) { ok = 0; break; }
        int r = br, p = bp; double d = V[(size_t)r * m + p];
        mk_out(rhd, rnx, rpv, r, rc[r]); mk_out(chd, cnx, cpv, p, cc[p]);
        rd[r] = 1; cd[p] = 1;
        B->prow[t] = r; B->pcol[t] = p; B->Ud[t] = d; B->Lp[t] = (int32_t)nl; stp[p] = t;
        basis_reserve(&B->Li, &B->Lx, &B->lcap, nl + m);
        int nlr = 0, nup = 0;
        const int32_t *Cp = C + (size_t)p * m, *Rr = R + (size_t)r * m;
        for (int a = 0; a < cl[p]; a++) {
            int i = Cp[a]; if (rd[i]) continue;
            double v = V[(size_t)i * m + p];
            mk_out(rhd, rnx, rpv, i, rc[i]); rc[i]--;
            lr[nlr++] = i;
            B->Li[nl] = i; B->Lx[nl++] = v / d;
        }
        for (int a = 0; a < rl[r]; a++) {
            int q = Rr[a]; if (cd[q]) continue;
            mk_out(chd, cnx, cpv, q, cc[q]); cc[q]--;
            uw[nup] = V[(size_t)r * m + q]; up[nup++] = q;
            if (nu == ucap) { ucap *= 2; us = realloc(us, sizeof(int32_t) * 2 * ucap); uv = realloc(uv, sizeof(double) * ucap); }
            us[2 * nu] = t; us[2 * nu + 1] = q; uv[nu++] = V[(size_t)r * m + q];
        }
        for (int a = 0; a < nlr; a++) {
            int i = lr[a]; double l = V[(size_t)i * m + p] / d;
            if (l == 0) continue;
            double *Vi = V + (size_t)i * m; uint8_t *Mi = M + (size_t)i * m;
            for (int b = 0; b < nup; b++) {
                int q = up[b];
                if (!Mi[q]) { Mi[q] = 1; Vi[q] = 0; R[(size_t)i * m + rl[i]++] = q; C[(size_t)q * m + cl[q]++] = i; rc[i]++; cc[q]++; }
                Vi[q] -= l * uw[b];
            }
            ops += nup;
        }
        for (int a = 0; a < nlr; a++) mk_in(rhd, rnx, rpv, lr[a], rc[lr[a]]);
        for (int b = 0; b < nup; b++) mk_in(chd, cnx, cpv, up[b], cc[up[b]]);
        ops += nlr + nup + 8;
    }
    for (int i = 0; i < m; i++) for (int a = 0; a < rl[i]; a++) { size_t x = (size_t)i * m + R[(size_t)i * m + a]; V[x] = 0; M[x] = 0; }
    if (ok) {
        B->Lp[m] = (int32_t)nl;
        basis_reserve(&B->Ui, &B->Ux, &B->ucap, nu);
        for (int t = 0; t <= m; t++) B->Up[t] = 0;
        for (int64_t e = 0; e < nu; e++) B->Up[stp[us[2 * e + 1]] + 1]++;
        for (int t = 0; t < m; t++) B->Up[t + 1] += B->Up[t];
        for (int t = 0; t < m; t++) up[t] = B->Up[t];
        for (int64_t e = 0; e < nu; e++) { int t = stp[us[2 * e + 1]], a = up[t]++; B->Ui[a] = us[2 * e]; B->Ux[a] = uv[e]; }
    }
    free(us); free(uv); free(uw);
    L->work += ops + 4 * (int64_t)m + nl + nu;
    if (!ok) return 0;
    mt_duals(L);
    L->fresh = 2;
    return 1;
}

static void mt_slack(Mt *L) {   // the basis of the logicals
    int m = L->m, n = L->n;
    for (int k = 0; k < n + m; k++) L->pos[k] = -1;
    for (int i = 0; i < m; i++) { L->head[i] = n + i; L->pos[n + i] = i; L->dse[i] = 1; }
    mt_factor(L);
}

// q enters at row r (al its column, rho row r of B^-1), the leaving variable to its bound bv: x_B, the weights and
// the etas updated; the LU afresh every BASIS_REFAC pivots; 0 when it finds the basis singular
static int mt_pivot(Mt *L, int r, int q, double bv) {
    int m = L->m; double *al = L->al, *rho = L->rho, *w = L->dse, a = al[r];
    double wr = 0;
    if (!L->nodse) {
        memcpy(L->wa, rho, sizeof(double) * m);
        L->work += basis_ftran(&L->basis, m, L->wa, L->tau);
        memset(L->wa, 0, sizeof(double) * m);
        for (int i = 0; i < m; i++) wr += rho[i] * rho[i];
    }
    double th = (L->xb[r] - bv) / a;
    int reuse = basis_eta(&L->basis, m, r, al, th, L->xb, w, L->nodse ? NULL : L->tau, wr);
    int out = L->head[r];
    if (L->coff) {
        L->xb[r] = th;
        double f = mt_d(L, q) / a;
        for (int i = 0; i < m; i++) L->y[i] += f * rho[i];
    } else {
        L->xb[r] = mt_nb(L, q) + th;
        L->st[out] = bv == L->ub[out] && L->ub[out] > L->lb[out];
    }
    L->pos[out] = -1; L->head[r] = q; L->pos[q] = r;
    L->piv++; L->fresh = 0; L->work += 6 * (int64_t)m;
    return reuse || mt_factor(L);
}

// the pivot row: rho times the nonbasic columns not banned (tl those touched, their values ar), read through the
// rows rho holds, or column by column when those rows hold more than a third of the entries
static int mt_incidence_row(Mt *L) {
    int m = L->m, n = L->n, nt = 0;
    int64_t est = 0;
    for (int i = 0; i < m; i++)
        if (fabs(L->rho[i]) > 1e-12) est += i < L->m0 ? L->roff[i + 1] - L->roff[i] : L->cbeg[i - L->m0 + 1] - L->cbeg[i - L->m0];
    L->work += m;
    if (3 * est > L->coff[n] + L->ne) {
        for (int j = 0; j < n; j++) {
            if (L->ban[j] || L->pos[j] >= 0) continue;
            double v = mt_dot(L, L->rho, j);
            if (v != 0) { L->tl[nt++] = j; L->ar[j] = v; }
        }
        for (int i = L->m0; i < m; i++)
            if (fabs(L->rho[i]) > 1e-12 && L->pos[n + i] < 0) { L->tl[nt++] = n + i; L->ar[n + i] = L->rho[i]; }
        L->work += L->coff[n] + L->ne;
        return nt;
    }
    for (int i = 0; i < m; i++) {
        double v = L->rho[i];
        if (fabs(v) <= 1e-12) continue;
        const int32_t *cs; int64_t a0, a1;
        if (i < L->m0) { cs = L->rcol; a0 = L->roff[i]; a1 = L->roff[i + 1]; }
        else {
            cs = L->ecol; a0 = L->cbeg[i - L->m0]; a1 = L->cbeg[i - L->m0 + 1];
            if (L->pos[n + i] < 0) { L->tin[n + i] = 1; L->tl[nt++] = n + i; L->ar[n + i] = v; }
        }
        for (int64_t a = a0; a < a1; a++) {
            int j = cs[a];
            if (L->ban[j] || L->pos[j] >= 0) continue;
            if (!L->tin[j]) { L->tin[j] = 1; L->tl[nt++] = j; L->ar[j] = 0; }
            L->ar[j] += v;
        }
        L->work += a1 - a0;
    }
    for (int t = 0; t < nt; t++) L->tin[L->tl[t]] = 0;
    return nt;
}

// the pivot row: rho (its entries within 1e-12 of 0 as 0) times the nonbasic variables not fixed (tl those touched,
// their values ar), read through the rows rho holds, or, when cols and those rows hold more than MT_COLW of the
// entries, column by column: each sum taken in the same row order, so the values are the same and only tl's order
// differs (mt_first gives the row-wise one)
static int mt_row(Mt *L, int cols) {
    if (L->coff) return mt_incidence_row(L);
    int m = L->m, n = L->n, nt = 0;
    int64_t est = 0;
    for (int i = 0; i < m; i++) {
        double v = L->rho[i];
        if (fabs(v) <= 1e-12) v = 0; else est += L->rb[i + 1] - L->rb[i];
        L->rz[i] = v;
    }
    L->work += est + m;
    L->colw = cols && est > MT_COLW * L->rb[m];
    if (L->colw && L->unit) {   // unit columns: each sum of rho's entries; a sum of 0 read again for a nonzero entry
        const int *cb = L->cb, *ci = L->ci; const double *rz = L->rz;
        for (int j = 0; j < n; j++) {
            if (L->pos[j] >= 0 || L->lb[j] == L->ub[j]) continue;
            double d = 0; int hit = 0;
            for (int q = cb[j]; q < cb[j + 1]; q++) d += rz[ci[q]];
            if (d != 0) hit = 1;
            else for (int q = cb[j]; q < cb[j + 1] && !hit; q++) hit = rz[ci[q]] != 0;
            if (hit) { L->tl[nt++] = j; L->ar[j] = d; }
        }
        for (int i = 0; i < m; i++)
            if (L->rz[i] != 0 && L->pos[n + i] < 0 && L->lb[n + i] < L->ub[n + i]) { L->tl[nt++] = n + i; L->ar[n + i] = -L->rz[i]; }
        return nt;
    }
    if (L->colw) {
        for (int j = 0; j < n; j++) {
            if (L->pos[j] >= 0 || L->lb[j] == L->ub[j]) continue;
            double d = 0; int hit = 0;
            for (int q = L->cb[j]; q < L->cb[j + 1]; q++) { double v = L->rz[L->ci[q]]; d += v * L->cv[q]; hit |= v != 0; }
            if (hit) { L->tl[nt++] = j; L->ar[j] = d; }
        }
        for (int i = 0; i < m; i++)
            if (L->rz[i] != 0 && L->pos[n + i] < 0 && L->lb[n + i] < L->ub[n + i]) { L->tl[nt++] = n + i; L->ar[n + i] = -L->rz[i]; }
        return nt;
    }
    for (int i = 0; i < m; i++) {
        double v = L->rz[i];
        if (v == 0) continue;
        if (L->pos[n + i] < 0 && L->lb[n + i] < L->ub[n + i]) { L->tl[nt++] = n + i; L->ar[n + i] = -v; }
        for (int a = L->rb[i]; a < L->rb[i + 1]; a++) {
            int j = L->rc[a];
            if (L->pos[j] >= 0 || L->lb[j] == L->ub[j]) continue;
            if (!L->tin[j]) { L->tin[j] = 1; L->tl[nt++] = j; L->ar[j] = 0; }
            L->ar[j] += v * L->rv[a];
        }
    }
    for (int t = 0; t < nt; t++) L->tin[L->tl[t]] = 0;
    return nt;
}

static int64_t mt_first(const Mt *L, int k) {   // k's place in the row-wise order of the last pivot row
    if (k >= L->n) return 2 * (int64_t)L->rb[k - L->n];
    for (int q = L->cb[k]; q < L->cb[k + 1]; q++) if (L->rz[L->ci[q]] != 0) return 2 * (int64_t)L->ca[q] + 1;
    return INT64_MAX;
}

static int mt_bkcmp(const void *a, const void *b) {
    const struct MtBk *x = a, *y = b;
    return x->r < y->r ? -1 : x->r > y->r ? 1 : x->t - y->t;
}

// Each pass offers one Harris group. If the whole group cannot close the deficit,
// reserve its flips for the next pass. Commit the prefix only after checking the pivot.
typedef struct { const Mt *L; const struct MtBk *bk; double limit, deficit; int first; } MtRatio;
static inline void mt_harris(void *ctx, int n, int pass, Choice *c) {
    MtRatio *r = ctx;
    const Mt *L = r->L;
    const double *cd = L->cnd;
    int end = n;
    if (r->bk) {
        double gain = 0;
        end = r->first;
        while (end < n && r->bk[end].r <= r->bk[r->first].h) {
            int t = r->bk[end++].t, j = L->cl[t];
            gain += cd[2 * t] * (L->ub[j] - L->lb[j]);
        }
        if (end < n && (r->deficit -= gain) > 0) { r->first = end; return; }
    }
    for (int k = r->first; k < end; k++) {
        int t = r->bk ? r->bk[k].t : k, j = L->cl[t];
        double a = cd[2 * t];
        if (!r->bk && !(cd[2 * t + 1] / a <= r->limit)) continue;
        long key = LONG_MAX;   // Recover row order only for tied columns.
        if (L->colw && -a == c->cost) {
            if (c->key == LONG_MAX) c->key = mt_first(L, c->value);
            key = mt_first(L, j);
        }
        choice_price(c, j, r->first, -a, key, NULL, 0, NULL);
    }
}

// the dual simplex until x_B is within its bounds: 0 optimal, 1 out of time, 2 infeasible, -1 numerical trouble
static int mt_dual(Mt *L, clock_t end) {
    int incidence = L->coff != NULL;
    if (incidence ? L->dstale : !L->fresh) mt_duals(L);
    for (;;) {
        int m = L->m;
        if ((L->deadline && cpu_now() >= L->deadline) || (end && (L->piv & 31) == 0 && clock() > end) ||
            (L->wlim && L->work > L->wlim) || (L->plim && L->piv >= L->plim)) return 1;
        int r = -1; double worst = 0;
        for (int i = 0; i < m; i++) {
            int k = L->head[i]; double v = L->xb[i], inf;
            if (incidence) inf = v < -1e-9 ? -v : v > 1e-9 && mt_zero(L, k) ? v : 0;
            else inf = v < L->lb[k] - 1e-7 ? L->lb[k] - v : v > L->ub[k] + 1e-7 ? v - L->ub[k] : 0;
            if (inf > 0 && inf * inf / L->dse[i] > worst) { worst = inf * inf / L->dse[i]; r = i; }
        }
        L->work += m;
        if (r < 0) {
            if (L->reprice > 0) {
                memcpy(L->c, L->cost, sizeof(double) * L->n);
                L->reprice = -1;
            } else if (L->fresh) return 0;
            mt_duals(L);
            continue;
        }
        int lk = L->head[r];
        double sg = L->xb[r] > (incidence ? 0 : L->ub[lk]) ? 1 : -1;
        double bv = incidence ? 0 : sg > 0 ? L->ub[lk] : L->lb[lk];
        mt_rho(L, r);
        int nt = mt_row(L, 1), nc = 0;
        double tmax = INFINITY, *cd = L->cnd, reach = 0;
        for (int t = 0; t < nt; t++) {
            int j = L->tl[t];
            double a = sg * L->ar[j], d = L->dj[j];
            if (incidence) { if (a > 0) reach += a; }
            else if (L->st[j]) { a = -a; d = -d; }
            if (a <= (incidence ? 1e-7 : 1e-9)) continue;
            if (d < 0) d = 0;
            L->cl[nc] = j; cd[2 * nc] = a; cd[2 * nc + 1] = d; nc++;
            if ((d + 1e-9) / a < tmax) tmax = (d + 1e-9) / a;
        }
        struct MtBk *bk = NULL;
        double slope = L->bfrt && nc > 1 ? fabs(L->xb[r] - bv) : 0;
        if (slope > 0) {   // the first group passed only when the leaving row stays infeasible past it (else as without flips)
            double ds = 0; int nq = 0;
            for (int t = 0; t < nc; t++) if (cd[2 * t + 1] / cd[2 * t] <= tmax) { ds += cd[2 * t] * (L->ub[L->cl[t]] - L->lb[L->cl[t]]); nq++; }
            L->work += nc;
            if (nq == nc || !(slope - ds > 0)) slope = 0;
        }
        if (slope > 0) {   // bound flips: groups of breakpoints within Harris's bound passed while the leaving row stays infeasible
            if (nc > L->bcap) { L->bcap = 2 * nc; L->bk = realloc(L->bk, sizeof(struct MtBk) * L->bcap); }
            bk = L->bk;
            for (int t = 0; t < nc; t++) { bk[t].r = cd[2 * t + 1] / cd[2 * t]; bk[t].t = t; }
            qsort(bk, nc, sizeof(struct MtBk), mt_bkcmp);
            double h = INFINITY;
            for (int k = nc - 1; k >= 0; k--) { double v = (cd[2 * bk[k].t + 1] + 1e-9) / cd[2 * bk[k].t]; if (v < h) h = v; bk[k].h = h; }
            L->work += 8 * (int64_t)nc;
        }
        MtRatio ratio = {L, bk, tmax, slope, 0};
        Choice pivot = choice_complete(&ratio, nc, 0, bk ? nc : 1, mt_harris, NULL);
        int q = pivot.value, nf = pivot.detail;
        L->work += 4 * (int64_t)nt;
        if (q < 0) {
            if (incidence) {
                double v = 0;
                for (int i = 0; i < m; i++) v += L->rho[i];
                if (sg * v > reach + 1e-6 && mt_incidence_certificate(L, NULL, L->rho, sg, 0, NULL, 0)) return 2;
                if (L->fresh == 2) return -1;
            } else if (L->fresh == 2) return 2;
            if (!mt_factor(L)) return -1;
            continue;
        }
        if (incidence && q < L->n && !L->inW[q]) { L->inW[q] = 1; L->W[L->nw++] = q; }
        double arq = L->ar[q];
        mt_scatter(L, q, L->wa);
        L->work += basis_ftran(&L->basis, m, L->wa, L->al);
        if (fabs(L->al[r]) < 1e-9 || fabs(L->al[r] - arq) > 1e-6 * (1 + fabs(arq))) {
            if (L->fresh == 2 || !mt_factor(L)) return -1;
            continue;
        }
        double f = (incidence ? mt_d(L, q) : L->dj[q]) / L->al[r];
        for (int t = 0; t < nt; t++) { int j = L->tl[t]; L->dj[j] -= f * L->ar[j]; }
        L->dj[q] = 0; L->dj[lk] = -f;
        if (nf) {   // the passed variables to their other bounds, x_B moved by B^-1 of their columns' change
            double *w = L->wa;
            for (int k = 0; k < nf; k++) {
                int j = L->cl[bk[k].t]; double dl = L->st[j] ? L->lb[j] - L->ub[j] : L->ub[j] - L->lb[j];
                L->st[j] ^= 1;
                if (j >= L->n) w[j - L->n] += dl;
                else for (int e = L->cb[j]; e < L->cb[j + 1]; e++) w[L->ci[e]] -= L->cv[e] * dl;
            }
            L->work += basis_ftran(&L->basis, m, w, L->tau);
            for (int i = 0; i < m; i++) L->xb[i] += L->tau[i];
            L->work += 2 * (int64_t)m + nf;
        }
        if (!mt_pivot(L, r, q, bv)) return -1;
    }
}

static int mt_solve(Mt *L, clock_t end) {   // from the basis now; a numerical failure retried once from the logicals
    int st = mt_dual(L, end);
    if (st == -1) { mt_slack(L); st = mt_dual(L, end); }
    if (st == -1) mt_slack(L);
    return st;
}

// ---- the LP changed in place (a column generation's master) ----

// the row-wise copy (and each column entry's place in it) from the columns
static void mt_rows(Mt *L) {
    int m = L->m, n = L->n, nz = L->cb[n];
    L->rc = realloc(L->rc, sizeof(int) * (nz + 1)); L->rv = realloc(L->rv, sizeof(double) * (nz + 1));
    for (int r = 0; r <= m; r++) L->rb[r] = 0;
    for (int q = 0; q < nz; q++) L->rb[L->ci[q] + 1]++;
    for (int r = 0; r < m; r++) L->rb[r + 1] += L->rb[r];
    int *fill = malloc(sizeof(int) * (m + 1));
    memcpy(fill, L->rb, sizeof(int) * (m + 1));
    for (int j = 0; j < n; j++) for (int q = L->cb[j]; q < L->cb[j + 1]; q++) {
        int a = fill[L->ci[q]]++;
        L->rc[a] = j; L->rv[a] = L->cv[q]; L->ca[q] = a;
    }
    free(fill);
    L->unit = 1;
    for (int q = 0; q < nz && L->unit; q++) L->unit = L->cv[q] == 1;
    L->work += 3 * (int64_t)nz + 2 * m;
}

// the variables' arrays resized from n structurals to n2 (the logicals moved after them; the scratch zeroed)
static void mt_resize(Mt *L, int n2) {
    int m = L->m, n = L->n, N2 = n2 + m, W = N2 > m ? N2 : m;
    if (n2 < n) {
        memmove(L->lb + n2, L->lb + n, sizeof(double) * m); memmove(L->ub + n2, L->ub + n, sizeof(double) * m);
        memmove(L->st + n2, L->st + n, m); memmove(L->pos + n2, L->pos + n, sizeof(int32_t) * m); memmove(L->dj + n2, L->dj + n, sizeof(double) * m);
    }
    L->lb = realloc(L->lb, sizeof(double) * N2); L->ub = realloc(L->ub, sizeof(double) * N2); L->st = realloc(L->st, N2);
    L->pos = realloc(L->pos, sizeof(int32_t) * N2); L->dj = realloc(L->dj, sizeof(double) * N2);
    if (n2 > n) {
        memmove(L->lb + n2, L->lb + n, sizeof(double) * m); memmove(L->ub + n2, L->ub + n, sizeof(double) * m);
        memmove(L->st + n2, L->st + n, m); memmove(L->pos + n2, L->pos + n, sizeof(int32_t) * m); memmove(L->dj + n2, L->dj + n, sizeof(double) * m);
    }
    for (int r = 0; r < m; r++) if (L->head[r] >= n) L->head[r] += n2 - n;
    free(L->wa); free(L->ar); free(L->cnd); free(L->tl); free(L->cl); free(L->tin);
    L->wa = calloc(W, sizeof(double)); L->ar = calloc(N2, sizeof(double)); L->cnd = malloc(sizeof(double) * 2 * (N2 + 1));
    L->tl = malloc(sizeof(int32_t) * (N2 + 1)); L->cl = malloc(sizeof(int32_t) * (N2 + 1)); L->tin = calloc(N2, 1);
    L->cb = realloc(L->cb, sizeof(int) * (n2 + 1));
    L->cost = realloc(L->cost, sizeof(double) * (n2 + 1)); L->c = realloc(L->c, sizeof(double) * (n2 + 1));
    L->blo = realloc(L->blo, sizeof(double) * (n2 + 1)); L->bup = realloc(L->bup, sizeof(double) * (n2 + 1));
    L->n = n2;
    L->work += 4 * (int64_t)N2;
}

// k structurals appended in place (column t: rows ci[cb[t] .. cb[t + 1]) and their unscaled values cv, costs, bounds
// lo, up), nonbasic at their lower bounds: the basis and its LU kept (x_B with it), the logicals renumbered after
// them, their reduced costs from y where the duals are fresh
static void mt_grow(Mt *L, int k, const int *cb, const int *ci, const double *cv, const double *cost, const double *lo, const double *up) {
    int n = L->n, nz = L->cb[n], nz2 = nz + cb[k];
    mt_resize(L, n + k);
    L->ci = realloc(L->ci, sizeof(int) * (nz2 + 1)); L->cv = realloc(L->cv, sizeof(double) * (nz2 + 1)); L->ca = realloc(L->ca, sizeof(int) * (nz2 + 1));
    for (int t = 0; t < k; t++) {
        int j = n + t;
        double d = 0;
        for (int q = cb[t]; q < cb[t + 1]; q++) {
            int a = nz + q, r = ci[q];
            L->ci[a] = r; L->cv[a] = cv ? cv[q] * L->sc[r] : L->sc[r];
            d += L->cv[a] * L->y[r];
        }
        L->cb[j + 1] = nz + cb[t + 1];
        L->cost[j] = cost[t]; L->c[j] = cost[t] + 1e-6 * (1 + fabs(cost[t])) * (1 + (double)(split_next(&L->prs) >> 11) / 9007199254740992.0);
        L->blo[j] = lo[t]; L->bup[j] = up[t];
        L->lb[j] = isinf(lo[t]) ? -MT_BIG : lo[t]; L->ub[j] = isinf(up[t]) ? MT_BIG : up[t];
        L->st[j] = 0; L->pos[j] = -1; L->dj[j] = L->c[j] - d;
        if (L->lb[j] != 0) L->fresh = 0;   // x_B moves with it
    }
    mt_rows(L);
    L->work += 2 * (int64_t)cb[k];
}

// the nonbasic structurals j with drop[j] taken out in place (the basis and its LU kept, renumbered); x_B recomputed
// at the next solve when one was away from 0
static void mt_drop(Mt *L, const uint8_t *drop, int offset, int *lj, int *jl) {
    int n = L->n, k = 0, q = 0;
    for (int j = 0; j < n; j++) {
        if (drop[j] && L->pos[j] < 0) {
            lj[jl[j - offset]] = -1;
            if (mt_nb(L, j) != 0) L->fresh = 0;
            continue;
        }
        if (j >= offset) { jl[k - offset] = jl[j - offset]; lj[jl[k - offset]] = k - offset; }
        if (L->pos[j] >= 0) L->head[L->pos[j]] = k;
        int b = L->cb[j], e = L->cb[j + 1];
        L->cb[k] = q;
        for (int a = b; a < e; a++, q++) { L->ci[q] = L->ci[a]; L->cv[q] = L->cv[a]; }
        L->cost[k] = L->cost[j]; L->c[k] = L->c[j]; L->blo[k] = L->blo[j]; L->bup[k] = L->bup[j];
        L->lb[k] = L->lb[j]; L->ub[k] = L->ub[j]; L->st[k] = L->st[j]; L->pos[k] = L->pos[j]; L->dj[k] = L->dj[j];
        k++;
    }
    L->cb[k] = q;
    L->work += 2 * (int64_t)n + q;
    mt_resize(L, k);
    mt_rows(L);
}

// A basis for a changing master. Column ids before offset are permanent, the rest
// use either LP or pool indices. Logicals always follow the structural columns.
typedef struct { int n; uint8_t *st; int32_t *head; double *dse; } MtBasis;

static MtBasis mt_current(const Mt *L) { return (MtBasis){L->n, L->st, L->head, L->dse}; }
static MtBasis mt_basis_new(int n, int m) {
    return (MtBasis){n, malloc(n + m), malloc(sizeof(int32_t) * m), malloc(sizeof(double) * m)};
}
static void mt_basis_free(MtBasis *b) { free(b->st); free(b->head); free(b->dse); *b = (MtBasis){0}; }

static inline int mt_basiscopy(MtBasis dst, MtBasis src, int m, int offset, const int *map) {
    int n = dst.n, n0 = src.n;
    if (!map && n == n0 && src.st && src.dse) {
        memcpy(dst.head, src.head, sizeof(int32_t) * m); memcpy(dst.st, src.st, n + m);
        memcpy(dst.dse, src.dse, sizeof(double) * m);
        return 1;
    }
    if (src.st) {
        int a = map ? offset : n0;
        memcpy(dst.st, src.st, a); memset(dst.st + a, 0, n - a);
        memcpy(dst.st + n, src.st + n0, m);
        for (int j = a; j < n0; j++) if (map[j-a] >= 0) dst.st[a + map[j-a]] = src.st[j];
    }
    for (int p = 0; p < m; p++) {
        int k = src.head[p];
        if (k >= n0) k += n - n0;
        else if (map && k >= offset) {
            k = map[k - offset];
            if (k < 0) return 0;
            k += offset;
        }
        dst.head[p] = k; dst.dse[p] = src.dse ? src.dse[p] : 1;
    }
    return 1;
}

static MtBasis mt_snapshot(const Mt *L, int n, int offset, const int *map) {
    MtBasis b = mt_basis_new(n, L->m);
    mt_basiscopy(b, mt_current(L), L->m, offset, map);
    return b;
}

// A singular or missing basis restarts at the logicals.
static void mt_setbasis(Mt *L, MtBasis b, int offset, const int *map) {
    if (!mt_basiscopy(mt_current(L), b, L->m, offset, map)) { mt_slack(L); return; }
    for (int k = 0; k < L->n + L->m; k++) L->pos[k] = -1;
    for (int p = 0; p < L->m; p++) L->pos[L->head[p]] = p;
    if (!mt_factor(L)) mt_slack(L);
}

// the dual steepest-edge weights afresh: each row of B^-1's squared norm
static void mt_weights(Mt *L, int first) {
    int m = L->m;
    for (int i = first; i < m; i++) {
        mt_rho(L, i);
        double w = 0;
        for (int r = 0; r < m; r++) w += L->rho[r] * L->rho[r];
        L->dse[i] = L->coff || w > 1e-4 ? w : 1e-4;
    }
}

static void mt_dsefresh(Mt *L) {
    mt_weights(L, 0);
    L->work += 2 * (int64_t)L->m * L->m;
    L->stale = 0;
}

// Prices on the active columns, then a full scan to replenish the working set.
static int mt_working_price(Mt *L) {
    int m = L->m, n = L->n;
    for (;;) {
        int q = -1; double dq = -1e-9;
        for (int t = 0; t < L->nw; t++) {
            int j = L->W[t];
            if (L->ban[j] || L->pos[j] >= 0) continue;
            double d = mt_d(L, j);
            if (d < dq) { dq = d; q = j; }
        }
        for (int k = n + L->m0; k < n + m; k++)
            if (L->pos[k] < 0 && -L->y[k - n] < dq) { dq = -L->y[k - n]; q = k; }
        L->work += 4 * (int64_t)L->nw;
        if (q < 0) {   // the scan of all columns: the most negative join the working set
            int nc = 0; L->work += L->coff[n] + L->ne;
            double *cd = L->cnd;
            for (int j = 0; j < n; j++) {
                if (L->ban[j] || L->inW[j]) continue;
                double d = mt_d(L, j);
                if (d < -1e-9) { cd[2 * nc] = d; cd[2 * nc + 1] = j; nc++; }
            }
            if (nc == 0) return -1;
            int keep = m > 50 ? m : 50;
            if (nc > keep) qsort(cd, nc, 2 * sizeof(double), mf_cmp); else keep = nc;
            for (int t = 0; t < keep; t++) { int j = (int)cd[2 * t + 1]; L->inW[j] = 1; L->W[L->nw++] = j; }
            continue;
        }
        return q;
    }
}

// Use devex with temporarily widened bounds on boxed variables, working-set
// pricing on unit incidences. Both use Harris's ratio test and the current LU.
static int mt_primal(Mt *L, int64_t plim) {
    int m = L->m, n = L->n, N = n + m, ret = 0, np = 0, *pk = NULL;
    int64_t p0 = L->piv;
    double *w = NULL, *pb = NULL;
    if (!L->coff) {
        pk = malloc(sizeof(int) * m);
        w = malloc(sizeof(double) * N); pb = malloc(sizeof(double) * 2 * m);
        uint64_t rs = 0x9e3779b97f4a7c15ULL + (uint64_t)L->piv;
        for (int k = 0; k < N; k++) w[k] = 1;
        for (int i = 0; i < m; i++) {
            int k = L->head[i];
            if (L->lb[k] == L->ub[k]) continue;
            pk[np] = k; pb[2 * np] = L->lb[k]; pb[2 * np + 1] = L->ub[k]; np++;
            double u = 1 + (double)(split_next(&rs) >> 11) / 9007199254740992.0;
            if (L->lb[k] > -MT_BIG) L->lb[k] -= 1e-6 * u * (1 + fabs(L->lb[k]));
            if (L->ub[k] < MT_BIG) L->ub[k] += 1e-6 * u * (1 + fabs(L->ub[k]));
        }
        L->keep = 1; L->nodse = 1;
        if (!L->fresh) mt_duals(L);
    }
    for (;;) {
        int q;
        if (L->coff) {
            if ((L->deadline && cpu_now() >= L->deadline) || (L->plim && L->piv >= L->plim)) return 1;
            q = mt_working_price(L);
            if (q < 0) return 0;
        } else {
            if ((L->wlim && L->work > L->wlim) || L->piv - p0 >= plim) { ret = 1; break; }
            q = -1; double best = 0;
            for (int k = 0; k < N; k++) {
                if (L->pos[k] >= 0 || L->lb[k] == L->ub[k]) continue;
                double d = L->dj[k];
                if (L->st[k] ? d > 1e-7 : d < -1e-7) { double v = d * d / w[k]; if (v > best) { best = v; q = k; } }
            }
            L->work += N;
            if (q < 0) {
                if (L->fresh) break;
                mt_duals(L);
                continue;
            }
        }
        double dir = !L->coff && L->st[q] ? -1 : 1, *al = L->al;
        double tmax = L->coff ? INFINITY : L->ub[q] - L->lb[q];
        mt_scatter(L, q, L->wa);
        L->work += basis_ftran(&L->basis, m, L->wa, al);
        for (int i = 0; i < m; i++) {   // Harris: the largest step within the bounds loosened by 1e-7
            double a = dir * al[i];
            if (fabs(a) <= 1e-7) continue;
            int k = L->head[i];
            if (L->coff && a < 0 && !mt_zero(L, k)) continue;
            double t = L->coff ? ((a > 0 ? L->xb[i] : -L->xb[i]) + 1e-9) / fabs(a) :
                       a > 0 ? (L->xb[i] - L->lb[k] + 1e-7) / a : (L->ub[k] - L->xb[i] + 1e-7) / -a;
            if (t < tmax) tmax = t;
        }
        int r = -1; double ba = 0;
        for (int i = 0; i < m; i++) {   // of the rows within that step, the largest |alpha|
            double a = dir * al[i];
            if (fabs(a) <= 1e-7) continue;
            int k = L->head[i];
            if (L->coff && a < 0 && !mt_zero(L, k)) continue;
            double t = L->coff ? L->xb[i] / a :
                       a > 0 ? (L->xb[i] - L->lb[k]) / a : (L->ub[k] - L->xb[i]) / -a;
            if (t <= tmax && fabs(a) > ba) { ba = fabs(a); r = i; }
        }
        if (L->coff) {
            if (r < 0) {
                if (L->fresh == 2 || !mt_factor(L)) return -1;
                continue;
            }
            L->work += 2 * (int64_t)m;
            mt_rho(L, r);
            L->dstale = 1;
            if (!mt_pivot(L, r, q, 0)) return -1;
            continue;
        }
        L->work += 4 * (int64_t)m;
        if (r < 0 || L->ub[q] - L->lb[q] <= tmax) {   // q crosses its box: a bound flip
            double th = L->ub[q] - L->lb[q];
            if (th >= MT_BIG) { ret = -1; break; }   // unbounded: a box at MT_BIG
            for (int i = 0; i < m; i++) L->xb[i] -= dir * th * al[i];
            L->st[q] ^= 1;
            continue;
        }
        int lk = L->head[r];
        double bv = dir * al[r] > 0 ? L->lb[lk] : L->ub[lk];
        if (dir * al[r] > 0 ? L->xb[r] < bv : L->xb[r] > bv) L->xb[r] = bv;   // a leaving variable past its bound (within
                                                                            // the tolerance) leaves at it: no step back
        mt_rho(L, r);
        int nt = mt_row(L, 1);
        double arq = L->ar[q];
        if (fabs(al[r]) < 1e-9 || fabs(al[r] - arq) > 1e-6 * (1 + fabs(arq))) {
            if (L->fresh == 2 || !mt_factor(L)) { ret = -1; break; }
            continue;
        }
        double f = L->dj[q] / al[r], wq = w[q] > 1 ? w[q] : 1;
        for (int t = 0; t < nt; t++) {
            int j = L->tl[t];
            double g = L->ar[j] / al[r];
            L->dj[j] -= f * L->ar[j];
            if (j != q && g * g * wq > w[j]) w[j] = g * g * wq;
        }
        L->dj[q] = 0; L->dj[lk] = -f;
        w[lk] = wq / (al[r] * al[r]) > 1 ? wq / (al[r] * al[r]) : 1;
        if (!mt_pivot(L, r, q, bv)) { ret = -1; break; }
    }
    L->keep = 0; L->nodse = 0; L->stale |= L->piv > p0;
    for (int i = 0; i < np; i++) { L->lb[pk[i]] = pb[2 * i]; L->ub[pk[i]] = pb[2 * i + 1]; }
    L->fresh = 0;
    free(w); free(pk); free(pb);
    return ret;
}

static int mt_incidence_solve(Mt *L, double end) {   // 0 optimal, 1 out of time, 2 infeasible, -1 numerical trouble
    L->deadline = end;
    for (int round = 0; round < 50; round++) {
        int st = mt_dual(L, 0);
        if (st) return st;
        st = mt_primal(L, 0);
        if (st) return st;
        int bad = 0;
        for (int i = 0; i < L->m; i++) bad |= L->xb[i] < -1e-7 || (mt_zero(L, L->head[i]) && L->xb[i] > 1e-7);
        if (!bad) return 0;
    }
    return -1;
}

// Append a clique inequality with its slack basic at price zero.
static void mt_clique_cut(Mt *L, int sz) {
    if (L->ne + sz > L->ecap) {
        L->ecap = 2 * (L->ne + sz);
        L->enext = realloc(L->enext, sizeof(int32_t) * L->ecap); L->ecut = realloc(L->ecut, sizeof(int32_t) * L->ecap);
        L->ecol = realloc(L->ecol, sizeof(int32_t) * L->ecap);
    }
    for (int t = 0; t < sz; t++) {
        int j = L->cl[t]; int64_t e = L->ne++;
        L->ecol[e] = j; L->ecut[e] = L->nc; L->enext[e] = L->jhead[j]; L->jhead[j] = (int32_t)e;
    }
    int m = L->m;
    L->head[m] = L->n + m; L->pos[L->n + m] = m; L->y[m] = 0;
    L->cbeg[++L->nc] = (int32_t)L->ne; L->m++;
}

// A clique prefix can still take at most the sum of its remaining neighbours' weights.
// Keep one continuation per depth. Pushing it before the child tries inclusion first.
typedef struct { uint64_t chosen, left; double sum, room; } RedPrefix;
typedef struct {
    RedQueue q; int budget;
    double w[64]; uint64_t adj[64], mask;
    RedPrefix path[65]; Choice best;
} RedClique;

static void red_extend_clique(void *state, int depth) {
    RedClique *c = state;
    RedPrefix *p = c->path + depth;
    if (p->sum + p->room <= -c->best.cost + 1e-9) return;
    if (--c->budget <= 0) { c->q.items.len = 0; return; }
    int v = __builtin_ctzll(p->left);
    p->left &= p->left - 1; p->room -= c->w[v];
    if (p->left) red_push(&c->q, depth);
    RedPrefix *child = p + 1;
    *child = (RedPrefix){p->chosen | (1ULL << v), p->left & c->adj[v], p->sum + c->w[v], 0};
    if (choice_price(&c->best, v, depth, -child->sum, 0, NULL, 0, NULL)) c->mask = child->chosen;
    for (uint64_t q = child->left; q; q &= q - 1) child->room += c->w[__builtin_ctzll(q)];
    if (child->left) red_push(&c->q, depth + 1);
}

// Separate a conflict clique around a seed in sorted (-weight, vertex) pairs.
// Weights are positive. Common neighbours of out are written after the n pairs
// in lifting order. Only forward edges matter since each prefix grows in order.
static inline int red_clique(void *ctx, int (*meet)(void *, int, int), int (*common)(void *, int, double *),
                             double *order, int n, int seed, int budget, double target, int *out, int64_t *work) {
    RedClique c = {.q = red_queue(64, RED_STACK), .budget = budget};
    int nb[64], k = 0, root = (int)order[2 * seed + 1];
    for (int i = 0; i < n && k < 64; i++) {
        int v = (int)order[2 * i + 1];
        if (v == root || !meet(ctx, root, v)) continue;
        nb[k] = v; c.w[k] = -order[2 * i];
        c.path[0].room += c.w[k]; c.path[0].left |= 1ULL << k; k++;
    }
    for (int i = 0; i < k; i++) for (int j = i + 1; j < k; j++)
        if (meet(ctx, nb[i], nb[j])) c.adj[i] |= 1ULL << j;
    *work += 16 * (int64_t)(n + k * k);
    if (k) red_push(&c.q, 0);
    red_fixpoint(&c, &c.q, red_extend_clique, NULL, 0);
    if (-order[2 * seed] - c.best.cost <= target) return 0;
    int size = 1;
    out[0] = root;
    for (uint64_t q = c.mask; q; q &= q - 1) out[size++] = nb[__builtin_ctzll(q)];
    int core = size;
    double *extra = order + 2 * n;
    int count = common(ctx, core, extra);
    for (int t = 0; t < count; t++) {
        int v = (int)extra[2 * t + 1], u = core;
        while (u < size && meet(ctx, v, out[u])) u++;
        if (u == size) out[size++] = v;
    }
    *work += 16 * (int64_t)count * (size - core + 1);
    return size;
}

// The model defines conflicts and orders common neighbours for lifting.
typedef struct {
    void *ctx;
    int (*meet)(void *, int, int);
    int (*common)(void *, int, double *);
} MtConflicts;

// Seed with uncovered fractional columns in descending order, accepting violations above 0.01.
static int mt_separate(Mt *L, MtConflicts graph, double end) {
    int n = L->n, ns = 0, added = 0;
    double *S = L->cnd;
    for (int r = 0; r < L->m; r++) {
        int k = L->head[r];
        if (k < n && L->xb[r] > 1e-6 && L->xb[r] < 1 - 1e-6) { S[2 * ns] = -L->xb[r]; S[2 * ns + 1] = k; ns++; }
    }
    qsort(S, ns, 2 * sizeof(double), mf_cmp);
    // Nonbasics in this form stay at zero. Reuse the status bytes as cut marks.
    for (int t = 0; t < ns; t++) L->st[(int)S[2 * t + 1]] = 0;
    for (int s = 0; s < ns && added < L->per && L->m < L->cap; s++) {
        if (end && cpu_now() >= end) break;   // finish the basis for the cuts already added
        if (L->st[(int)S[2 * s + 1]]) continue;
        int sz = red_clique(graph.ctx, graph.meet, graph.common, S, ns, s, 4096, 1.01, L->cl, &L->work);
        if (!sz) continue;
        for (int t = 0; t < sz; t++) L->st[L->cl[t]] = 1;
        mt_clique_cut(L, sz);
        added++;
    }
    if (added) {   // the LU afresh; the new rows' weights (the others' rows of B^-1 are unchanged)
        if (!mt_factor(L)) return -1;
        mt_weights(L, L->m - added);
    }
    return added;
}

// up to L->rounds rounds of cuts, each until the LP's value gains less than 1e-4 of it, the LP solved again from the
// basis; the solve's status
static int mt_clique_cuts(Mt *L, MtConflicts graph, double end) {
    double last = -INFINITY;
    for (int t = 0; t < L->rounds && L->m < L->cap; t++) {
        double z = 0;
        for (int i = 0; i < L->m; i++) z += L->y[i];
        if (z < last + 1e-4 * fabs(z)) break;
        last = z;
        int a = mt_separate(L, graph, end);
        if (a < 0) return -1;
        if (!a) break;
        int st = mt_incidence_solve(L, end);
        if (st) return st;
    }
    return 0;
}

// the LP after columns appended at their lower bounds: the primal simplex for at most plim pivots (they keep x_B
// feasible), then the dual simplex for what its bounds put back left; past the cap, the dual simplex from the basis
// before it (the columns pricing in at their upper bounds)
static int mt_resolve(Mt *L, int64_t plim, clock_t end) {
    MtBasis b = mt_snapshot(L, L->n, 0, NULL);
    int st = mt_primal(L, plim);
    if (st == -1) mt_slack(L);
    else if (st == 1 && L->wlim && L->work > L->wlim) st = 2;
    else if (st == 1) mt_setbasis(L, b, 0, NULL);
    mt_basis_free(&b);
    return st == 2 ? 1 : mt_solve(L, end);
}

// ---- the tree ----

// path: (variable, side, value) triples, side 0 lower; id: the parent's (its basis, when the store holds it)
typedef struct {
    double bound;
    int np;
    union { int *path; void *state; };
    int64_t id;
    double estimate;   // a restricted LP value can order the queue but cannot prune it
} MtNode;

typedef struct {
    Mt *L;
    int n, m;
    const double *olo, *oup;  // the root's bounds
    const uint8_t *isint;
    uint8_t *boxed;           // artificial sides of structurals and logicals (1 lower, 2 upper), NULL without any
    int *vb, *vr; double *va;  // each structural's rows (scaled coefficients), the cutoff row m among them
    int *prb, *prc; double *prv, *plo, *pup;   // the rows for propagation: m rows and the cutoff row
    RedQueue q;   // propagation rows including the objective
    // clique groups: pid[j] the first exactly-one (pkd 2) or at-most-one (pkd 1) row of binaries holding j, plen[p] its
    // members when every one has pid p (else -1); per row scanned: gq[a] entry a's group, the groups' least and greatest
    // free term, free and all entries, a member at 1
    int *pid, *plen, *gq, *gct, *gall, *gl; int64_t *gst, gs; uint8_t *pkd, *g1; double *gmn, *gmx;
    double margin, delta;       // maximum perturbation variation, required improvement
    double *pcs, *pcn;         // pseudocosts: sums and counts, down (2j) and up (2j + 1)
    int64_t lpiv, sbw;         // the node LPs' pivots; strong branching's counted work
    MtNode *heap; int hn, hcap, dfs, estimates;
    void (*release)(void *);   // release a saved state instead of a path
    int32_t *bh; float *bw; int64_t *bid; int bk;   // the parents' bases (head, weights) by node id, slot id % bk
    double *inc, best;
    int64_t nodes;
} Mtree;

// the heap's order: deepest first until a point is known, then the least bound
static int mh_less(const Mtree *T, const MtNode *a, const MtNode *b) {
    if (T->dfs) return a->np > b->np;
    if (T->estimates) return a->estimate == b->estimate ? a->id > b->id : a->estimate < b->estimate;
    return a->bound < b->bound;
}

HEAP_SIFTS(mh_, MtNode, int, Mtree *, mh_less(ctx, &a, &b), (void)0, HEAP_FREE, 0)
static void mh_push(Mtree *T, MtNode v) {
    if (T->hn == T->hcap) { T->hcap = 2 * T->hcap + 16; T->heap = realloc(T->heap, sizeof(MtNode) * T->hcap); }
    mh_rise(T, T->heap, T->hn++, v);
}
static MtNode mh_pop(Mtree *T) { return mh_remove(T, T->heap, &T->hn); }

static void mh_release(const Mtree *T, MtNode v) {
    if (T->release) T->release(v.state); else free(v.path);
}

static void mh_clear(Mtree *T) {
    for (int i = 0; i < T->hn; i++) mh_release(T, T->heap[i]);
    free(T->heap);
}

// Discard dominated siblings before taking the next plunge.
static int mh_ready(Mtree *T, double cut) {
    while (T->hn && !(T->heap[0].bound < cut)) mh_release(T, mh_pop(T));
    return T->hn;
}

static double mh_bound(const Mtree *T, double bound) {
    for (int i = 0; i < T->hn; i++) bound = fmin(bound, T->heap[i].bound);
    return bound;
}

static void mh_best(Mtree *T) {   // a point is known: the heap by bound
    if (!T->dfs) return;
    T->dfs = 0;
    for (int i = T->hn / 2 - 1; i >= 0; i--) mh_sift_down(T, T->heap, T->hn, i, T->heap[i]);
}

static void mt_enq(Mtree *T, int j) {   // the rows of structural j to the queue
    for (int k = T->vb[j]; k < T->vb[j + 1]; k++) red_push(&T->q, T->vr[k]);
}

// a bound of j to v (side 0 lower); 0 when the bounds cross
static int mt_tighten(Mtree *T, int j, int side, double v) {
    Mt *L = T->L;
    if (T->isint[j]) v = side ? floor(v + 1e-6) : ceil(v - 1e-6);
    if (side) { if (v >= L->bup[j] - 1e-7) return 1; L->bup[j] = v; }
    else { if (v <= L->blo[j] + 1e-7) return 1; L->blo[j] = v; }
    if (L->blo[j] > L->bup[j] + 1e-6) return 0;
    mt_enq(T, j);
    return 1;
}

// the queued rows' activity ranges tighten their variables' bounds until none moves; 0 when a row cannot hold
static int mt_prop(Mtree *T, int64_t cap) {
    Mt *L = T->L;
    int ok = 1;
    while (T->q.items.len && ok && cap-- > 0) {
        int r = red_pop(&T->q);
        double mn = 0, mx = 0; int nmn = 0, nmx = 0, imn = -1, imx = -1, ng = 0;
        T->gs++;
        for (int a = T->prb[r]; a < T->prb[r + 1]; a++) {
            int j = T->prc[a], p = T->pid[j]; double c = T->prv[a];
            T->gq[a] = -1;
            if (p >= 0 && p != r) {   // a member of p's group: its free members' terms bounded together
                if (T->gst[p] != T->gs) { T->gst[p] = T->gs; T->gmn[p] = INFINITY; T->gmx[p] = -INFINITY; T->gct[p] = T->gall[p] = 0; T->g1[p] = 0; T->gl[ng++] = p; }
                T->gall[p]++;
                if (L->blo[j] == 0 && L->bup[j] == 1) {
                    T->gq[a] = p; T->gct[p]++;
                    T->gmn[p] = fmin(T->gmn[p], c); T->gmx[p] = fmax(T->gmx[p], c);
                    continue;
                }
                T->g1[p] |= L->blo[j] == 1;
            }
            double lo = c > 0 ? L->blo[j] : L->bup[j], hi = c > 0 ? L->bup[j] : L->blo[j];
            if (isinf(lo)) { nmn++; imn = j; } else mn += c * lo;
            if (isinf(hi)) { nmx++; imx = j; } else mx += c * hi;
        }
        for (int t = 0; t < ng; t++) {   // one free member at 1 when the row holds every member of an exactly-one row, none at 1
            int p = T->gl[t];
            if (!T->gct[p]) continue;
            if (T->pkd[p] != 2 || T->g1[p] || T->gall[p] != T->plen[p]) { T->gmn[p] = fmin(T->gmn[p], 0); T->gmx[p] = fmax(T->gmx[p], 0); }
            mn += T->gmn[p]; mx += T->gmx[p];
        }
        L->work += 2 * (int64_t)(T->prb[r + 1] - T->prb[r]);
        double rl = T->plo[r], ru = T->pup[r], tol = 1e-6 * (1 + fmax(isinf(rl) ? 0 : fabs(rl), isinf(ru) ? 0 : fabs(ru)));
        if ((!nmn && mn > ru + tol) || (!nmx && mx < rl - tol)) { ok = 0; continue; }
        if (nmn > 1 && nmx > 1) continue;
        for (int a = T->prb[r]; a < T->prb[r + 1] && ok; a++) {
            int j = T->prc[a]; double c = T->prv[a];
            if (T->gq[a] >= 0) {   // a free member at 1 makes its group's activity c: at 0 when that breaks a side
                int p = T->gq[a];
                if ((!isinf(ru) && !nmn && mn - T->gmn[p] + c > ru + tol) || (!isinf(rl) && !nmx && mx - T->gmx[p] + c < rl - tol)) ok = mt_tighten(T, j, 1, 0);
                continue;
            }
            if (!T->isint[j] && L->bup[j] - L->blo[j] < 1e-3) continue;
            double lo = c > 0 ? L->blo[j] : L->bup[j], hi = c > 0 ? L->bup[j] : L->blo[j];
            if (!isinf(ru) && (nmn == 0 || (nmn == 1 && imn == j))) {   // c x_j <= ru - the others' least
                double rest = isinf(lo) ? mn : mn - c * lo, v = (ru - rest) / c;
                if (!T->isint[j] && fabs(v - (c > 0 ? L->bup[j] : L->blo[j])) < 1e-3 * (1 + fabs(v))) v = c > 0 ? INFINITY : -INFINITY;
                if (c > 0 ? v < L->bup[j] : v > L->blo[j]) ok = mt_tighten(T, j, c > 0, v);
            }
            if (ok && !isinf(rl) && (nmx == 0 || (nmx == 1 && imx == j))) {   // c x_j >= rl - the others' greatest
                lo = c > 0 ? L->blo[j] : L->bup[j]; hi = c > 0 ? L->bup[j] : L->blo[j];
                double rest = isinf(hi) ? mx : mx - c * hi, v = (rl - rest) / c;
                if (!T->isint[j] && fabs(v - (c > 0 ? L->blo[j] : L->bup[j])) < 1e-3 * (1 + fabs(v))) v = c > 0 ? -INFINITY : INFINITY;
                if (c > 0 ? v > L->blo[j] : v < L->bup[j]) ok = mt_tighten(T, j, c < 0, v);
            }
        }
    }
    red_reset(&T->q);
    return ok;
}

static void mt_cut(Mtree *T) { T->pup[T->m] = isinf(T->best) ? INFINITY : T->best - T->delta; }

// the node of path p[0 .. np) from the root's bounds: 0 when propagation proves it empty
static int mt_load(Mtree *T, const int *p, int np) {
    Mt *L = T->L;
    memcpy(L->blo, T->olo, sizeof(double) * T->n); memcpy(L->bup, T->oup, sizeof(double) * T->n);
    red_seed(&T->q, NULL);
    for (int t = 0; t < np; t++) {
        int j = p[3 * t], side = p[3 * t + 1], v = p[3 * t + 2];
        if (side) { if (v < L->bup[j]) L->bup[j] = v; } else if (v > L->blo[j]) L->blo[j] = v;
        if (L->blo[j] > L->bup[j]) { red_reset(&T->q); return 0; }
    }
    L->work += 2 * (int64_t)T->n;
    return mt_prop(T, 64 * (int64_t)(T->m + 1));
}

// A missing row side can be bounded by the root's structural bounds. Sum the scaled terms outwards,
// keeping the old box where it already contains that activity range (same simplex choices).
static double mt_activity(const Mtree *T, int r, int sign) {
    const Mt *L = T->L;
    double sum = 0;
    for (int q = L->rb[r]; q < L->rb[r + 1]; q++) {
        int j = L->rc[q]; double a = sign * L->rv[q];
        double b = a > 0 ? T->oup[j] : T->olo[j];
        sum = nextafter(sum + nextafter(a * b, INFINITY), INFINITY);
        if (!isfinite(sum)) return sign * INFINITY;
    }
    return sign * fmax(MT_BIG, sum);
}

// Only infinite sides need an artificial bound. Keep the box consistent with the opposite side.
static double mt_box(Mtree *T, int k, int upper, double b, double opposite) {
    if (isfinite(b)) return b;
    if (!T->boxed) T->boxed = calloc(T->n + T->m, 1);
    T->boxed[k] |= 1 << upper;
    return upper ? fmax(MT_BIG, opposite) : fmin(-MT_BIG, opposite);
}

// Infeasibility inside a box need not hold outside. At an optimum the dual bound must survive removal
// of every artificial side, even for a reduced cost within the simplex's sign tolerance.
static int mt_restricted(const Mtree *T, int st) {
    if (!T->boxed) return 0;
    const Mt *L = T->L;
    for (int k = 0; k < T->n + T->m; k++) {
        int box = T->boxed[k];
        if (box && (st == 2 || ((box & 1) && L->dj[k] > 0) || ((box & 2) && L->dj[k] < 0))) return 1;
    }
    return 0;
}

// the LP over the bounds now: 0 optimal (value in *z), 1 out of time, 2 infeasible, -1 trouble
static int mt_lp(Mtree *T, clock_t end, double *z) {
    Mt *L = T->L;
    int n = T->n;
    for (int j = 0; j < n; j++) {
        if (T->boxed) T->boxed[j] = 0;
        L->lb[j] = mt_box(T, j, 0, L->blo[j], L->bup[j]);
        L->ub[j] = mt_box(T, j, 1, L->bup[j], L->blo[j]);
    }
    L->work += n;
    L->fresh = 0;
    int64_t p0 = L->piv;
    int st = mt_solve(L, end);
    T->lpiv += L->piv - p0;
    if (st) return st == 2 && mt_restricted(T, st) ? -1 : st;
    double v = 0; L->loose = mt_restricted(T, st);
    for (int k = 0; k < n; k++) {
        double x = L->pos[k] >= 0 ? L->xb[L->pos[k]] : mt_nb(L, k);
        if (!(x >= L->lb[k] - 1e-3 && x <= L->ub[k] + 1e-3)) return -1;   // a basis gone numerically wrong (NaN or off its box)
        v += T->L->cost[k] * x;
    }
    *z = v;
    return 0;
}

static double mt_val(const Mt *L, int k) { return L->pos[k] >= 0 ? L->xb[L->pos[k]] : mt_nb(L, k); }

static double mt_objective(const Mt *L) {
    double z = 0;
    for (int k = 0; k < L->n; k++) z += L->cost[k] * mt_val(L, k);
    return z;
}

// LP point with integers rounded, checked on the unscaled rows within 1e-6. Infinity unless it improves the cutoff.
static double mt_round(Mtree *T, int m0, const int *orb, const int *orc, const double *orv, const double *olo, const double *oup, double *x) {
    Mt *L = T->L; int n = T->n;
    double v = 0;
    for (int j = 0; j < n; j++) {
        x[j] = mt_val(L, j);
        if (T->isint[j]) x[j] = floor(x[j] + 0.5);
        if (x[j] < T->olo[j] - 1e-9) x[j] = T->olo[j];
        if (x[j] > T->oup[j] + 1e-9) x[j] = T->oup[j];
        v += L->cost[j] * x[j];
    }
    int ok = v < T->best - 1e-9;
    for (int r = 0; r < m0 && ok; r++) {
        double s = 0;
        for (int a = orb[r]; a < orb[r + 1]; a++) s += orv[a] * x[orc[a]];
        ok = s >= olo[r] - 1e-6 && s <= oup[r] + 1e-6;
    }
    return ok ? v : INFINITY;
}

static int mt_point(Mtree *T, int m, const int *rb, const int *rc, const double *rv, const double *lo, const double *up) {
    double *x = T->L->wa;
    double v = mt_round(T, m, rb, rc, rv, lo, up, x);
    T->L->work += rb[m];
    if (isfinite(v)) { memcpy(T->inc, x, sizeof(double) * T->n); T->best = v; mt_cut(T); mh_best(T); }
    memset(x, 0, sizeof(double) * T->n);
    return isfinite(v);
}

// the LP and the tree over the rows rlo <= a x <= rup (CSR rb, rc, rv) at the basis of the logicals
static void mt_workspace(Mt *L, int m) {
    int N = L->n + m;
    L->st = calloc(N, 1); L->head = malloc(sizeof(int32_t) * m); L->pos = malloc(sizeof(int32_t) * N);
    L->xb = calloc(m, sizeof(double)); L->y = calloc(m, sizeof(double)); L->dj = calloc(N, sizeof(double));
    L->al = calloc(m, sizeof(double)); L->rho = calloc(m, sizeof(double)); L->rz = calloc(m, sizeof(double)); L->tau = calloc(m, sizeof(double));
    L->wa = calloc(N > m ? N : m, sizeof(double)); L->ar = calloc(N, sizeof(double));
    L->dse = malloc(sizeof(double) * m); L->cnd = malloc(sizeof(double) * 2 * (N + 1));
    L->tl = malloc(sizeof(int32_t) * (N + 1)); L->cl = malloc(sizeof(int32_t) * (N + 1)); L->tin = calloc(N, 1);
    basis_init(&L->basis, m);
    L->rinv = malloc(sizeof(int32_t) * m);
    L->ord = malloc(sizeof(int32_t) * m); L->rcnt = malloc(sizeof(int32_t) * m); L->pat = malloc(sizeof(int32_t) * (m + 1));
}

static Mtree *mt_new(int n, int m, const int *rb, const int *rc, const double *rv, const double *rlo, const double *rup,
                     const double *cost, const double *lo, const double *up, const uint8_t *isint, double best, const double *x0,
                     double delta, int64_t wlim, uint64_t seed) {
    Mt *L = calloc(1, sizeof(Mt));
    Mtree *T = calloc(1, sizeof(Mtree));
    T->L = L; T->n = n; T->m = m; T->olo = lo; T->oup = up; T->isint = isint; T->delta = delta;
    L->n = n; L->m = m; L->wlim = wlim;
    int N = n + m, nz = rb[m];
    double *sc = L->sc = malloc(sizeof(double) * (m + 1));
    L->rint = malloc(m + 1);
    for (int r = 0; r < m; r++) {
        double a = 0; int w = 1;
        for (int q = rb[r]; q < rb[r + 1]; q++) { if (fabs(rv[q]) > a) a = fabs(rv[q]); w &= isint && isint[rc[q]] && rv[q] == floor(rv[q]); }
        sc[r] = a > 0 ? 1 / a : 1; L->rint[r] = (uint8_t)w;
    }
    L->rb = malloc(sizeof(int) * (m + 1)); L->rc = malloc(sizeof(int) * (nz + 1)); L->rv = malloc(sizeof(double) * (nz + 1));
    L->cb = calloc(n + 1, sizeof(int)); L->ci = malloc(sizeof(int) * (nz + 1)); L->cv = malloc(sizeof(double) * (nz + 1));
    L->ca = malloc(sizeof(int) * (nz + 1));
    for (int r = 0; r <= m; r++) L->rb[r] = rb[r];
    for (int q = 0; q < nz; q++) { L->rc[q] = rc[q]; L->cb[rc[q] + 1]++; }
    for (int r = 0; r < m; r++) for (int q = rb[r]; q < rb[r + 1]; q++) L->rv[q] = rv[q] * sc[r];
    for (int j = 0; j < n; j++) L->cb[j + 1] += L->cb[j];
    int *fill = malloc(sizeof(int) * (n + 1)); memcpy(fill, L->cb, sizeof(int) * n);
    for (int r = 0; r < m; r++) for (int q = rb[r]; q < rb[r + 1]; q++) { int j = rc[q]; L->ci[fill[j]] = r; L->ca[fill[j]] = q; L->cv[fill[j]++] = L->rv[q]; }
    L->unit = 1;
    for (int q = 0; q < nz && L->unit; q++) L->unit = L->cv[q] == 1;
    L->cost = malloc(sizeof(double) * n); L->c = malloc(sizeof(double) * n);
    uint64_t s = seed;
    for (int j = 0; j < n; j++) {
        L->cost[j] = cost[j];
        L->c[j] = cost[j] + 1e-6 * (1 + fabs(cost[j])) * (1 + (double)(split_next(&s) >> 11) / 9007199254740992.0);
        T->margin += (L->c[j] - cost[j]) * (up[j] - lo[j]);
    }
    // A column generation master has no improvement threshold and uses its own working prices.
    if (delta > 0 && !(T->margin < delta)) { L->reprice = 1; T->margin = 0; }
    L->prs = s;
    L->lb = malloc(sizeof(double) * N); L->ub = malloc(sizeof(double) * N);
    L->blo = malloc(sizeof(double) * n); L->bup = malloc(sizeof(double) * n);
    for (int r = 0; r < m; r++) {
        double l = rlo[r] * sc[r], u = rup[r] * sc[r];
        if (delta > 0) {   // the tree only: a column generation master can acquire new columns
            if (isinf(l)) l = mt_activity(T, r, -1);
            if (isinf(u)) u = mt_activity(T, r, 1);
        }
        L->lb[n + r] = mt_box(T, n + r, 0, l, u);
        L->ub[n + r] = mt_box(T, n + r, 1, u, l);
    }
    mt_workspace(L, m);
    for (int j = 0; j < n; j++) {   // the bounds now: the root's
        L->blo[j] = lo[j]; L->bup[j] = up[j];
        L->lb[j] = isinf(lo[j]) ? -MT_BIG : lo[j]; L->ub[j] = isinf(up[j]) ? MT_BIG : up[j];
    }
    if (!isint) {   // A restricted master does not propagate over an incomplete set of columns.
        free(fill);
        T->olo = T->oup = NULL;
        mt_slack(L);
        return T;
    }
    // the propagation's rows: the scaled rows and the cutoff row (the true costs)
    int no = 0; for (int j = 0; j < n; j++) no += cost[j] != 0;
    T->prb = malloc(sizeof(int) * (m + 2)); T->prc = malloc(sizeof(int) * (nz + no + 1)); T->prv = malloc(sizeof(double) * (nz + no + 1));
    T->plo = malloc(sizeof(double) * (m + 1)); T->pup = malloc(sizeof(double) * (m + 1));
    for (int r = 0; r <= m; r++) T->prb[r] = rb[r];
    memcpy(T->prc, L->rc, sizeof(int) * nz); memcpy(T->prv, L->rv, sizeof(double) * nz);
    for (int j = 0, k = nz; j < n; j++) if (cost[j] != 0) { T->prc[k] = j; T->prv[k++] = cost[j]; }
    T->prb[m + 1] = nz + no;
    for (int r = 0; r < m; r++) { T->plo[r] = isinf(rlo[r]) ? -INFINITY : rlo[r] * sc[r]; T->pup[r] = isinf(rup[r]) ? INFINITY : rup[r] * sc[r]; }
    T->plo[m] = -INFINITY;
    T->vb = calloc(n + 1, sizeof(int)); T->vr = malloc(sizeof(int) * (nz + no + 1)); T->va = malloc(sizeof(double) * (nz + no + 1));
    for (int q = 0; q < nz + no; q++) T->vb[T->prc[q] + 1]++;
    for (int j = 0; j < n; j++) T->vb[j + 1] += T->vb[j];
    memcpy(fill, T->vb, sizeof(int) * n);
    for (int r = 0; r <= m; r++) for (int q = T->prb[r]; q < T->prb[r + 1]; q++) { int j = T->prc[q]; T->vr[fill[j]] = r; T->va[fill[j]++] = T->prv[q]; }
    free(fill);
    T->pid = malloc(sizeof(int) * (n + 1)); T->plen = malloc(sizeof(int) * (m + 1)); T->pkd = calloc(m + 1, 1); T->g1 = calloc(m + 1, 1);
    T->gq = malloc(sizeof(int) * (nz + no + 1)); T->gst = calloc(m + 1, sizeof(*T->gst)); T->gct = malloc(sizeof(int) * (m + 1));
    T->gall = malloc(sizeof(int) * (m + 1)); T->gl = malloc(sizeof(int) * (m + 1)); T->gmn = malloc(sizeof(double) * (m + 1)); T->gmx = malloc(sizeof(double) * (m + 1));
    for (int j = 0; j < n; j++) T->pid[j] = -1;
    for (int kd = 2; kd >= 1; kd--)
        for (int r = 0; r < m; r++) {
            int k = T->prb[r + 1] - T->prb[r], ok = k >= 2 && !T->pkd[r];
            double v = ok ? T->prv[T->prb[r]] : 0;
            ok = ok && v > 0 && fabs(T->pup[r] - v) <= 1e-9 * v && (kd == 2 ? fabs(T->plo[r] - v) <= 1e-9 * v : T->plo[r] <= 0);
            for (int a = T->prb[r]; a < T->prb[r + 1] && ok; a++) { int j = T->prc[a]; ok = T->prv[a] == v && isint[j] && lo[j] == 0 && up[j] == 1; }
            if (!ok) continue;
            T->pkd[r] = kd;
            for (int a = T->prb[r]; a < T->prb[r + 1]; a++) if (T->pid[T->prc[a]] < 0) T->pid[T->prc[a]] = r;
        }
    for (int r = 0; r <= m; r++) {
        T->plen[r] = -1;
        if (!T->pkd[r]) continue;
        int own = 1;
        for (int a = T->prb[r]; a < T->prb[r + 1]; a++) own &= T->pid[T->prc[a]] == r;
        if (own) T->plen[r] = T->prb[r + 1] - T->prb[r];
    }
    T->q = red_queue(m + 1, RED_FIFO);
    T->pcs = calloc(2 * n, sizeof(double)); T->pcn = calloc(2 * n, sizeof(double));
    T->inc = malloc(sizeof(double) * n); T->best = best;
    if (x0 && !isinf(best)) memcpy(T->inc, x0, sizeof(double) * n);
    T->dfs = isinf(best);
    mt_cut(T);
    mt_slack(L);
    return T;
}

static void mt_del(Mtree *T) {
    Mt *L = T->L;
    mh_clear(T);
    free(T->bh); free(T->bw); free(T->bid); free(T->boxed);
    free(T->vb); free(T->vr); free(T->va); free(T->prb); free(T->prc); free(T->prv); free(T->plo); free(T->pup);
    red_free(&T->q); free(T->pcs); free(T->pcn); free(T->inc);
    free(T->pid); free(T->plen); free(T->pkd); free(T->g1); free(T->gq); free(T->gst); free(T->gct); free(T->gall); free(T->gl); free(T->gmn); free(T->gmx); free(T);
    free(L->rb); free(L->rc); free(L->rv); free(L->cb); free(L->ci); free(L->ca); free(L->cv); free(L->cost); free(L->c); free(L->sc); free(L->rint);
    free(L->lb); free(L->ub); free(L->blo); free(L->bup); free(L->st); free(L->head); free(L->pos);
    free(L->xb); free(L->y); free(L->dj); free(L->al); free(L->rho); free(L->rz); free(L->tau); free(L->wa); free(L->ar);
    free(L->dse); free(L->cnd); free(L->tl); free(L->cl); free(L->tin); free(L->bk);
    basis_free(&L->basis);
    free(L->rinv); free(L->ord); free(L->rcnt); free(L->pat);
    free(L->W); free(L->ban); free(L->inW);
    free(L->jhead); free(L->enext); free(L->ecut); free(L->ecol); free(L->cbeg);
    free(L->mkV); free(L->mkM); free(L->mkR); free(L->mkC); free(L->mkI);
    free(L);
}

// Restricted set-partitioning master. The first offset variables are permanent.
// Each pooled column covers one group and optional side rows. The model emits
// the rows (group last) and tests the current branch restrictions.
typedef struct {
    int n, offset, width, *lj, *jl;
    const int *group, *fix;
    const double *cost;
    const void *ctx;
    int (*open)(const void *, int), (*rows)(const void *, int, int *);
    int64_t *work;
    long *probes;
} MtColumns;

static inline int mt_fixed(const MtColumns *p, int j) { return p->fix[p->group[j]] == j; }

// The permanent columns are singletons. Restore the parent over the new
// structural variables, or take the previous basis through a pool compaction.
static Mtree *mt_master(const MtColumns *p, Mtree *old, int m, const double *rlo, const double *rup,
                        const int *row, double *cost, double *lo, double *up, const MtBasis *basis,
                        const int *map, int64_t wlim, clock_t end) {
    int a = p->offset, n = a + p->n, ids[p->width], *rb = calloc(m+1, sizeof(int));
    for (int q = 0; q < a; q++) rb[row[q]+1]++;
    for (int j = 0; j < p->n; j++) {
        int k = p->rows(p->ctx, j, ids);
        for (int i = 0; i < k; i++) rb[ids[i]+1]++;
        cost[a+j] = p->cost[j]; lo[a+j] = mt_fixed(p, j); up[a+j] = p->open(p->ctx, j);
        p->lj[j] = p->jl[j] = j;
    }
    for (int r = 0; r < m; r++) rb[r+1] += rb[r];
    int nz = rb[m], *rc = malloc(sizeof(int) * (nz+1)), *fill = malloc(sizeof(int) * m);
    double *rv = malloc(sizeof(double) * (nz+1));
    memcpy(fill, rb, sizeof(int) * m);
    for (int q = 0; q < nz; q++) rv[q] = 1;
    for (int q = 0; q < a; q++) rc[fill[row[q]]++] = q;
    for (int j = 0; j < p->n; j++) {
        int k = p->rows(p->ctx, j, ids);
        for (int i = 0; i < k; i++) rc[fill[ids[i]]++] = a+j;
    }
    *p->work += 4 * (int64_t)(nz + n + m);
    Mtree *T = mt_new(n, m, rb, rc, rv, rlo, rup, cost, lo, up, NULL, INFINITY, NULL, 0, wlim > 1 ? wlim : 1, 1);
    free(fill); free(rc); free(rb); free(rv);
    Mt *L = T->L;
    if (old) {
        L->work = old->L->work; L->piv = old->L->piv;
        mt_setbasis(L, basis ? *basis : mt_current(old->L), a, map);
        mt_del(old);
    }
    mt_solve(L, end);
    return T;
}

// The group price is applied first. A generated candidate is checked against
// the unblended duals even when its oracle used a stability centre.
static inline double mt_reduced(const MtColumns *p, int j, const double *y, const double *scale, double cost) {
    int rows[p->width], k = p->rows(p->ctx, j, rows), r = rows[k-1];
    double d = cost - y[r] * (scale ? scale[r] : 1);
    for (int i = 0; i < k-1; i++) { r = rows[i]; d -= y[r] * (scale ? scale[r] : 1); }
    return d;
}

static double mt_pool_price(const MtColumns *p, const Mt *L, int j) {
    *p->probes += p->width - 1;
    return mt_reduced(p, j, L->y, L->sc, p->cost[j]);
}

static void mt_append(const MtColumns *p, Mt *L, const int *add, int k, const uint8_t *open) {
    int nl = L->n - p->offset, *cb = malloc(sizeof(int) * (k+1)), *ci = malloc(sizeof(int) * (long)k * p->width);
    double *cost = malloc(sizeof(double) * 3 * k), *lo = cost+k, *up = lo+k;
    cb[0] = 0;
    for (int t = 0; t < k; t++) {
        int j = add[t];
        cb[t+1] = cb[t] + p->rows(p->ctx, j, ci + cb[t]);
        cost[t] = p->cost[j]; lo[t] = mt_fixed(p, j); up[t] = open[j] & 1;
        p->lj[j] = nl+t; p->jl[nl+t] = j;
    }
    mt_grow(L, k, cb, ci, NULL, cost, lo, up);
    *p->work += 2 * (int64_t)cb[k] + (int64_t)k * (p->width - 1);
    free(cb); free(ci); free(cost);
}

// Reconcile the active columns with the pool. Keep closed basics until the
// dual simplex repairs their bounds. After a primal solve check every omitted
// open column against the new duals, even ones screened out at the old prices.
static int mt_sync(const MtColumns *p, Mt *L, const MtBasis *b, double screen,
                   int64_t plim, int64_t wlim, clock_t end, int64_t hard, int scale) {
    int64_t start = *p->work + scale * *p->probes;
    int a = p->offset, k = 0, nd = 0, changed = b != NULL;
    uint8_t *open = malloc(p->n + 1), *drop = calloc(L->n, 1);
    int *add = malloc(sizeof(int) * (p->n + 1));
    L->mk = 1;
    for (int j = 0; j < p->n; j++) open[j] = p->open(p->ctx, j);
    if (b) for (int r = 0; r < L->m; r++) if (b->head[r] >= a && b->head[r] < b->n) open[b->head[r]-a] |= 2;
    for (int q = a; q < L->n; q++) {
        int j = p->jl[q-a];
        if (L->pos[q] < 0 && (!open[j] || (!b && !L->st[q] && L->dj[q] > screen && !mt_fixed(p, j)))) { drop[q] = 1; nd++; }
    }
    if (nd) mt_drop(L, drop, a, p->lj, p->jl);
    free(drop);
    for (int j = 0; j < p->n; j++) if (open[j] && p->lj[j] < 0) {
        if (!b && !mt_fixed(p, j) && mt_pool_price(p, L, j) >= screen / 2) continue;
        add[k++] = j;
    }
    if (k) mt_append(p, L, add, k, open);
    if (b) mt_setbasis(L, *b, a, p->lj);
    for (int q = a; q < L->n; q++) {
        int j = p->jl[q-a];
        double lo = mt_fixed(p, j), up = open[j] & 1;
        if (lo == L->blo[q] && up == L->bup[q]) continue;
        L->blo[q] = L->lb[q] = lo; L->bup[q] = L->ub[q] = up; changed = 1;
    }
    *p->work += L->n - a;
    L->wlim = wlim > 1 ? wlim : 1;
    if (hard < L->wlim) L->wlim = hard;
    if (changed) { if (L->stale || b) mt_dsefresh(L); L->fresh = 0; mt_solve(L, end); }
    else mt_resolve(L, plim, end);
    while (!cpu_expired()) {
        // Each additional pass also spends work outside the simplex.
        int64_t now = *p->work + scale * *p->probes;
        hard -= now - start; start = now;
        if (L->work >= hard) break;
        if (hard < L->wlim) L->wlim = hard;
        k = 0;
        for (int j = 0; j < p->n; j++)
            if (p->lj[j] < 0 && (open[j] & 1) && mt_pool_price(p, L, j) < -1e-6) add[k++] = j;
        if (!k) break;
        mt_append(p, L, add, k, open);
        mt_resolve(L, plim, end);
    }
    free(add); free(open);
    return L->work < hard;
}

// Purge expensive nonbasics in a suffix of the pool, retaining the columns
// of saved ancestors. Return the renumbering for the model's payloads.
static int *mt_purge(const MtColumns *p, Mt *L, int first, double limit, int closed, int live) {
    int *map = malloc(sizeof(int) * p->n), k = 0;
    uint8_t *drop = live ? calloc(L->n, 1) : NULL;
    for (int j = 0; j < p->n; j++) {
        int t = live ? p->lj[j] : j, q = p->offset + t;
        int out = j >= first && (t < 0 || L->pos[q] < 0) &&
                  ((closed && !p->open(p->ctx, j)) || (t < 0 ? mt_pool_price(p, L, j) : L->dj[q]) > limit);
        if (out && !(closed && mt_fixed(p, j))) {
            map[j] = -1;
            if (live && t >= 0) drop[q] = 1;
        } else map[j] = k++;
    }
    if (live) {
        mt_drop(L, drop, p->offset, p->lj, p->jl);
        for (int t = 0; t < L->n - p->offset; t++) p->jl[t] = map[p->jl[t]];
        for (int j = 0; j < p->n; j++) if (map[j] >= 0) p->lj[map[j]] = p->lj[j];
        free(drop);
    }
    return map;
}

// ---- root cuts ----

typedef struct { int m, mcap; int64_t zcap; int *b, *c; double *v, *lo, *up; } MtRows;   // rows unscaled, growing

static void mr_add(MtRows *W, int k, const int *c, const double *v, double lo, double up) {
    if (W->m + 1 >= W->mcap) {
        W->mcap = 2 * W->mcap + 16;
        W->b = realloc(W->b, sizeof(int) * (W->mcap + 1)); W->lo = realloc(W->lo, sizeof(double) * W->mcap); W->up = realloc(W->up, sizeof(double) * W->mcap);
    }
    int64_t z = W->b[W->m];
    if (z + k > W->zcap) { W->zcap = 2 * (z + k) + 16; W->c = realloc(W->c, sizeof(int) * W->zcap); W->v = realloc(W->v, sizeof(double) * W->zcap); }
    memcpy(W->c + z, c, sizeof(int) * k); memcpy(W->v + z, v, sizeof(double) * k);
    W->lo[W->m] = lo; W->up[W->m] = up; W->b[++W->m] = (int)(z + k);
}

// the rows i < mo of map[i] < 0 removed (the rows past mo kept)
static void mr_keep(MtRows *W, const int *map, int mo) {
    int r2 = 0; int64_t z = 0, s = 0;
    for (int i = 0; i < W->m; i++) {
        int64_t e = W->b[i + 1];
        if (i >= mo || map[i] >= 0) {
            memmove(W->c + z, W->c + s, sizeof(int) * (e - s)); memmove(W->v + z, W->v + s, sizeof(double) * (e - s));
            z += e - s; W->lo[r2] = W->lo[i]; W->up[r2] = W->up[i]; W->b[++r2] = (int)z;
        }
        s = e;
    }
    W->m = r2;
}

// the cuts found in a round (rows >=, scaled to a largest coefficient of 1) and the scratch to build one; a cut of more
// than MT_CDENSE n + 100 coefficients is dense
#define MT_CANDS 400
#define MT_CUTS 100
#define MT_DCUTS 5
#define MT_CTINY 1e-9
#define MT_CDYN 1e6
#define MT_CDENSE 0.5
#define MT_CEFF 1e-4
typedef struct { double eff; int at, k; double rhs; } MtCand;
typedef struct {
    MtCand *cd; int nc, cdcap;
    int *cc; double *cv; int64_t cz, ccap;
    double *pi, *xs; int *tj, *tk, nj; uint8_t *tm;   // the cut being built: pi over x, its support tj (tm marks)
} MtPool;

static int mc_cmp(const void *a, const void *b) { double x = ((const MtCand *)a)->eff, y = ((const MtCand *)b)->eff; return x < y ? 1 : x > y ? -1 : 0; }

static inline void mt_acc(MtPool *P, int j, double g) { if (!P->tm[j]) { P->tm[j] = 1; P->tj[P->nj++] = j; } P->pi[j] += g; }

// the cut pi x >= rhs built in P: a coefficient below MT_CTINY of the largest relaxed off with its bound; kept when its
// coefficients span at most MT_CDYN and it cuts the LP's point by MT_CEFF of its norm; P's scratch cleared. Returns 1
// when kept
static int mt_take(Mtree *T, MtPool *P, double rhs, int bad) {
    Mt *L = T->L; double *pi = P->pi, mx = 0; int got = 0;
    for (int t = 0; t < P->nj; t++) if (fabs(pi[P->tj[t]]) > mx) mx = fabs(pi[P->tj[t]]);
    int k = 0; double mn = INFINITY, nrm = 0, act = 0;
    for (int t = 0; t < P->nj && !bad; t++) {
        int j = P->tj[t]; double p = pi[j];
        if (fabs(p) <= MT_CTINY * mx) {   // relaxed off: p x_j at its greatest
            double bd = p > 0 ? L->bup[j] : L->blo[j];
            if (p != 0) { if (isinf(bd)) bad = 1; else rhs -= p * bd; }
            continue;
        }
        P->tk[k++] = j; if (fabs(p) < mn) mn = fabs(p); nrm += p * p; act += p * P->xs[j];
    }
    if (!bad && k > 0 && mx <= MT_CDYN * mn) {
        nrm = sqrt(nrm);
        double viol = rhs - act;
        if (viol > MT_CEFF * nrm && viol > 1e-6 * (1 + fabs(rhs))) {
            if (P->cz + k > P->ccap) { P->ccap = 2 * (P->cz + k) + 64; P->cc = realloc(P->cc, sizeof(int) * P->ccap); P->cv = realloc(P->cv, sizeof(double) * P->ccap); }
            if (P->nc == P->cdcap) { P->cdcap = 2 * P->cdcap + 64; P->cd = realloc(P->cd, sizeof(MtCand) * P->cdcap); }
            for (int t = 0; t < k; t++) { P->cc[P->cz + t] = P->tk[t]; P->cv[P->cz + t] = pi[P->tk[t]] / mx; }
            P->cd[P->nc++] = (MtCand){viol / nrm, (int)P->cz, k, rhs / mx};
            P->cz += k; got = 1;
        }
    }
    for (int t = 0; t < P->nj; t++) { pi[P->tj[t]] = 0; P->tm[P->tj[t]] = 0; }
    L->work += 2 * (int64_t)P->nj;
    P->nj = 0;
    return got;
}

// Gomory mixed-integer cuts from the optimal tableau's rows of the MT_CANDS basic integers of most fractional value:
// the nonbasics shifted to their bounds (a logical unscaled, integer on an integer row), back to x
static void mt_gmi(Mtree *T, MtRows *W, MtPool *P) {
    Mt *L = T->L; int n = T->n, m = T->m;
    double (*fr)[2] = malloc(sizeof(double) * 2 * m); int nf = 0;
    for (int r = 0; r < m; r++) {
        int k = L->head[r];
        if (k >= n || !T->isint[k]) continue;
        double f = L->xb[r] - floor(L->xb[r]);
        if (f < 0.01 || f > 0.99) continue;
        fr[nf][0] = fabs(f - 0.5); fr[nf][1] = r; nf++;
    }
    qsort(fr, nf, sizeof(double) * 2, mf_cmp);
    if (nf > MT_CANDS) nf = MT_CANDS;
    for (int a = 0; a < nf; a++) {
        int r = (int)fr[a][1], bad = 0;
        double beta = L->xb[r], f0 = beta - floor(beta), rhs = 1;
        memset(L->tau, 0, sizeof(double) * m);
        L->tau[r] = 1;
        L->work += basis_btran(&L->basis, m, L->tau, L->rho);
        int nt = mt_row(L, 0);
        for (int t = 0; t < nt && !bad; t++) {
            int j = L->tl[t]; double ap = L->st[j] ? -L->ar[j] : L->ar[j], bd, sc = 1; int integ;
            if (fabs(ap) < 1e-11) continue;
            if (fabs(mt_nb(L, j)) >= MT_BIG) { bad = 1; break; }
            if (j < n) { bd = mt_nb(L, j); integ = T->isint[j] && bd == floor(bd); }
            else { sc = L->sc[j - n]; ap *= sc; bd = mt_nb(L, j) / sc; integ = L->rint[j - n] && fabs(bd - floor(bd + 0.5)) < 1e-9; if (integ) bd = floor(bd + 0.5); }
            double g;
            if (integ) { double f = ap - floor(ap); g = f <= f0 ? f / f0 : (1 - f) / (1 - f0); }
            else g = ap >= 0 ? ap / f0 : -ap / (1 - f0);
            if (g == 0) continue;
            if (L->st[j]) g = -g;   // g (x - bd) at a lower bound, -g (x - bd) at an upper
            rhs += g * bd;
            if (j < n) mt_acc(P, j, g);
            else for (int q = W->b[j - n]; q < W->b[j - n + 1]; q++) mt_acc(P, W->c[q], g * W->v[q]);
        }
        mt_take(T, P, rhs, bad);
    }
    free(fr);
}

// c-MIR of sum A[j] x_j <= beta over the support sj[0 .. k): an integer complemented to the bound
// nearer its value, a continuous variable to its nearer bound (its term kept only when negative after); the divisor the
// |coefficient| of most efficacy among MT_DELTAS integers strictly inside their bounds, that one halved up to 3 times,
// then each integer strictly inside its bounds, nearest its midpoint first, put to its other bound when that raises the
// efficacy; the cut to P (mt_take). S: scratch of 5 k. Returns 1 when a cut was kept
#define MT_DELTAS 8
#define MT_FLIPS 16
static double mt_mireff(Mtree *T, const int *sj, const double *ap, const double *xp, int k, double beta, double d) {
    double f0 = beta / d - floor(beta / d);
    if (f0 < 0.05 || f0 > 0.95) return 0;
    double lhs = 0, nrm = 0;
    for (int q = 0; q < k; q++) {
        double s = ap[q] / d, g;
        if (T->isint[sj[q]]) g = floor(s) + fmax(0, s - floor(s) - f0) / (1 - f0);
        else g = s < 0 ? s / (1 - f0) : 0;
        lhs += g * xp[q]; nrm += g * g;
    }
    T->L->work += 2 * (int64_t)k;
    return nrm > 0 ? (lhs - floor(beta / d)) / sqrt(nrm) : 0;
}

static int mt_cmir(Mtree *T, MtPool *P, const int *sj, const double *A, int k, double beta, double *S) {
    Mt *L = T->L; const double *xs = P->xs;
    if (k < 2) return 0;
    double *ap = S, *xp = S + k, *dl = S + 2 * k, *fl = S + 3 * k;
    uint8_t cp[k];
    int nd = 0;
    for (int q = 0; q < k; q++) {
        int j = sj[q]; double c = A[j], l = L->blo[j], u = L->bup[j];
        if (T->isint[j]) {
            if (isinf(l) && isinf(u)) return 0;
            cp[q] = !isinf(u) && (isinf(l) || xs[j] > 0.5 * (l + u));
        } else {
            if (isinf(l) && isinf(u)) return 0;
            cp[q] = isinf(l) || (!isinf(u) && u - xs[j] < xs[j] - l);
        }
        double bd = cp[q] ? u : l;
        ap[q] = cp[q] ? -c : c; beta -= c * bd; xp[q] = cp[q] ? u - xs[j] : xs[j] - l;
        if (xp[q] < 0) xp[q] = 0;
        if (T->isint[j] && xp[q] > 1e-6 && xp[q] < u - l - 1e-6 && fabs(ap[q]) > 1e-6 && nd < MT_DELTAS) {
            int dup = 0; for (int t = 0; t < nd; t++) dup |= fabs(dl[t] - fabs(ap[q])) < 1e-9;
            if (!dup) dl[nd++] = fabs(ap[q]);
        }
    }
    L->work += 4 * (int64_t)k;
    if (!nd) return 0;
    double bd = 0, be = 1e-9, b1 = 0;   // the best divisor and its efficacy
    for (int t = 0; t < nd + 3; t++) {
        if (t == nd) { if (bd == 0) break; b1 = bd; }
        double d = t < nd ? dl[t] : b1 / (double)(2 << (t - nd)), e = mt_mireff(T, sj, ap, xp, k, beta, d);
        if (e > be) { be = e; bd = d; }
    }
    if (bd == 0) return 0;
    int nf = 0;   // the integers strictly inside, by distance from their midpoints
    for (int q = 0; q < k; q++) {
        int j = sj[q]; double l = L->blo[j], u = L->bup[j];
        if (T->isint[j] && !isinf(l) && !isinf(u) && xp[q] > 1e-6 && xp[q] < u - l - 1e-6) { fl[2 * nf] = fabs(xs[j] - 0.5 * (l + u)); fl[2 * nf + 1] = q; nf++; }
    }
    if (nf > MT_FLIPS / 2) qsort(fl, nf, sizeof(double) * 2, mf_cmp);
    for (int t = 0; t < nf && t < MT_FLIPS; t++) {
        int q = (int)fl[2 * t + 1], j = sj[q]; double l = L->blo[j], u = L->bup[j], c = A[j];
        double b2 = cp[q] ? beta + c * u - c * l : beta + c * l - c * u;
        ap[q] = -ap[q]; xp[q] = u - l - xp[q];
        double e = mt_mireff(T, sj, ap, xp, k, b2, bd);
        if (e > be) { be = e; beta = b2; cp[q] = !cp[q]; }
        else { ap[q] = -ap[q]; xp[q] = u - l - xp[q]; }
    }
    double f0 = beta / bd - floor(beta / bd), rhs = floor(beta / bd);   // sum g x' <= rhs, to x, taken as -pi x >= -rhs
    for (int q = 0; q < k; q++) {
        int j = sj[q]; double s = ap[q] / bd, g;
        if (T->isint[j]) g = floor(s) + fmax(0, s - floor(s) - f0) / (1 - f0);
        else g = s < 0 ? s / (1 - f0) : 0;
        if (g == 0) continue;
        if (cp[q]) { mt_acc(P, j, g); rhs -= g * L->bup[j]; } else { mt_acc(P, j, -g); rhs += g * L->blo[j]; }
    }
    L->work += 2 * (int64_t)k;
    return mt_take(T, P, -rhs, 0);
}

// a flow cover cut of sum A[j] x_j <= beta over the support sj[0 .. k) (the simple
// generalised flow cover inequality): the row read as a single-node flow set sum_N1 y - sum_N2 y <= b, 0 <= y_j <= u_j
// z_j, a binary's term a flow |A_j| x_j on itself, any other variable's (after its lower bound) a flow of capacity
// |A_j| (u - l) on a binary fixed at 1; for a cover C1 of N1 and C2 of N2 with lambda = u(C1) - u(C2) - b > 0, sum_C1
// (y_j + (u_j - lambda)^+ (1 - z_j)) <= b + u(C2) + lambda z(L2) + y(N2 - C2 - L2), L2 the j of N2 - C2 with lambda z_j
// < y_j at the point. C1: of the first MT_FPRE prefixes of N1 by decreasing z (then y) with lambda > 0, the one of most
// efficacy; C2 empty or N2's j at z = 1. The cut to P (mt_take); S: scratch of 5 k. Returns 1 when one was kept
#define MT_FPRE 8
static int mt_flow(Mtree *T, MtPool *P, const int *sj, const double *A, int k, double beta, double *S) {
    Mt *L = T->L; const double *xs = P->xs;
    if (k < 2) return 0;
    double *u = S, *zs = S + k, *ys = S + 2 * k, *ord = S + 3 * k;   // per term: capacity, z and y at the point
    int no = 0;
    for (int q = 0; q < k; q++) {
        int j = sj[q]; double l = L->blo[j], h = L->bup[j], c = A[j];
        if (isinf(l) || isinf(h)) return 0;
        beta -= c * l;
        if (T->isint[j] && l == 0 && h == 1) { u[q] = fabs(c); zs[q] = fmin(fmax(xs[j], 0), 1); ys[q] = u[q] * zs[q]; }
        else { u[q] = fabs(c) * (h - l); zs[q] = 1; ys[q] = fmin(fmax(fabs(c) * (xs[j] - l), 0), u[q]); }
        if (c > 0) { ord[2 * no] = -(zs[q] + 1e-7 * ys[q] / (1 + ys[q])); ord[2 * no + 1] = q; no++; }
    }
    L->work += 4 * (int64_t)k;
    if (no < 1) return 0;
    qsort(ord, no, sizeof(double) * 2, mf_cmp);
    double be = 1e-9; int bt = -1, bc2 = 0; double blam = 0;
    for (int c2 = 0; c2 < 2; c2++) {
        double u2 = 0;
        if (c2) for (int q = 0; q < k; q++) if (A[sj[q]] < 0 && zs[q] >= 1 - 1e-9) u2 += u[q];
        double u1 = 0;
        for (int t = 0, np = 0; t < no && np < MT_FPRE; t++) {
            u1 += u[(int)ord[2 * t + 1]];
            double lam = u1 - u2 - beta;
            if (lam <= 1e-6 * (1 + fabs(beta))) continue;
            np++;
            double lhs = -beta - u2, nrm = 0;   // the violation and the norm over x
            for (int s = 0; s <= t; s++) {
                int q = (int)ord[2 * s + 1], j = sj[q]; double e = fmax(u[q] - lam, 0);
                lhs += ys[q] + e * (1 - zs[q]);
                double p = T->isint[j] && L->blo[j] == 0 && L->bup[j] == 1 ? u[q] - e : A[j];
                nrm += p * p;
            }
            for (int q = 0; q < k; q++) {
                if (A[sj[q]] >= 0 || (c2 && zs[q] >= 1 - 1e-9)) continue;
                int bin = T->isint[sj[q]] && L->blo[sj[q]] == 0 && L->bup[sj[q]] == 1;
                if (lam * zs[q] < ys[q]) { lhs -= lam * zs[q]; if (bin) nrm += lam * lam; }
                else { lhs -= ys[q]; nrm += A[sj[q]] * A[sj[q]]; }
            }
            L->work += 2 * (int64_t)(k + t);
            double e = nrm > 0 ? lhs / sqrt(nrm) : 0;
            if (e > be) { be = e; bt = t; bc2 = c2; blam = lam; }
        }
    }
    if (bt < 0) return 0;
    // the cut sum pi x <= rhs over x, taken as -pi x >= -rhs
    double rhs = beta, lam = blam;
    for (int q = 0; q < k; q++) if (A[sj[q]] < 0 && bc2 && zs[q] >= 1 - 1e-9) rhs += u[q];
    for (int s = 0; s <= bt; s++) {
        int q = (int)ord[2 * s + 1], j = sj[q]; double l = L->blo[j];
        if (T->isint[j] && l == 0 && L->bup[j] == 1) { double e = fmax(u[q] - lam, 0); mt_acc(P, j, -(u[q] - e)); rhs -= e; }
        else { mt_acc(P, j, -A[j]); rhs += A[j] * l; }
    }
    for (int q = 0; q < k; q++) {
        int j = sj[q]; double l = L->blo[j];
        if (A[j] >= 0 || (bc2 && zs[q] >= 1 - 1e-9)) continue;
        int bin = T->isint[j] && l == 0 && L->bup[j] == 1;
        if (lam * zs[q] < ys[q]) { if (bin) mt_acc(P, j, lam); else rhs += lam; }
        else { mt_acc(P, j, -A[j]); rhs += A[j] * l; }
    }
    L->work += 4 * (int64_t)k;
    return mt_take(T, P, -rhs, 0);
}

// aggregated c-MIR and flow covers from each of the first m0 rows of W tight at the LP's point,
// each side as sum a x <= b: while neither a c-MIR (mt_cmir) nor a flow cover (mt_flow) of the aggregate cuts the
// point, up to MT_AGGR times the variable strictly inside its bounds farthest from them (continuous ones first, then
// general integers) is eliminated by adding a multiple of the shortest other first-m0 row tight at the point that
// holds it (an inequality only with a positive multiple of its tight side)
#define MT_AGGR 5
static void mt_mir(Mtree *T, MtRows *W, int m0, MtPool *P) {
    Mt *L = T->L; const double *xs = P->xs; int n = T->n;
    double *act = malloc(sizeof(double) * (m0 + 1)), *A = calloc(n, sizeof(double)), *S = malloc(sizeof(double) * 5 * (n + 1));
    int *sj = malloc(sizeof(int) * (n + 1)), *used = malloc(sizeof(int) * (MT_AGGR + 1));
    uint8_t *in = calloc(n, 1);
    for (int i = 0; i < m0; i++) { double a = 0; for (int q = W->b[i]; q < W->b[i + 1]; q++) a += W->v[q] * xs[W->c[q]]; act[i] = a; }
    L->work += W->b[m0];
    int lim = (int)(MT_CDENSE * n) + 100;
    for (int i = 0; i < m0; i++) {
        if (W->b[i + 1] - W->b[i] < 2) continue;
        for (int sg = -1; sg <= 1; sg += 2) {
            double b = sg > 0 ? W->up[i] : -W->lo[i];
            if (isinf(b) || sg * act[i] < b - 1e-6 * (1 + fabs(b))) continue;
            int k = 0, nu = 1; used[0] = i;
            for (int q = W->b[i]; q < W->b[i + 1]; q++) { int j = W->c[q]; A[j] = sg * W->v[q]; if (!in[j]) { in[j] = 1; sj[k++] = j; } }
            for (int step = 0;; step++) {
                int kk = 0;   // the support less zeros
                for (int t = 0; t < k; t++) { int j = sj[t]; if (A[j] != 0) sj[kk++] = j; else in[j] = 0; }
                k = kk;
                int got = mt_cmir(T, P, sj, A, k, b, S);
                got |= mt_flow(T, P, sj, A, k, b, S);
                if (got || step == MT_AGGR) break;
                int bj = -1; double bs = 1e-6;   // the variable to eliminate
                for (int t = 0; t < k; t++) {
                    int j = sj[t]; double l = L->blo[j], u = L->bup[j];
                    if (T->isint[j] && (u - l <= 1)) continue;
                    double dist = fmin(xs[j] - l, u - xs[j]);
                    if (isinf(dist)) dist = 1e9;
                    if (!T->isint[j]) dist += 1e10;
                    if (dist > bs) {
                        int has = 0;
                        for (int a = T->vb[j]; a < T->vb[j + 1] && !has; a++) { int r = T->vr[a]; has = r < m0 && r != i; }
                        if (has) { bs = dist; bj = j; }
                    }
                }
                L->work += k;
                if (bj < 0) break;
                int br = -1, blen = 0; double bmul = 0, bb = 0;
                for (int a = T->vb[bj]; a < T->vb[bj + 1]; a++) {
                    int r = T->vr[a], len = W->b[r + 1] - W->b[r], u2 = 0;
                    if (r >= m0 || (br >= 0 && len >= blen) || k + len > lim) continue;
                    for (int t = 0; t < nu; t++) u2 |= used[t] == r;
                    if (u2) continue;
                    double c = 0;
                    for (int q = W->b[r]; q < W->b[r + 1]; q++) if (W->c[q] == bj) c = W->v[q];
                    L->work += len;
                    if (c == 0) continue;
                    double mul = -A[bj] / c, side;   // A + mul (row r) eliminates bj; row r's side by mul's sign
                    if (W->lo[r] == W->up[r]) side = W->lo[r];
                    else if (mul > 0) { side = W->up[r]; if (isinf(side) || act[r] < side - 1e-6 * (1 + fabs(side))) continue; }
                    else { side = W->lo[r]; if (isinf(side) || act[r] > side + 1e-6 * (1 + fabs(side))) continue; }
                    br = r; blen = len; bmul = mul; bb = side;
                }
                if (br < 0) break;
                used[nu++] = br;
                for (int q = W->b[br]; q < W->b[br + 1]; q++) { int j = W->c[q]; A[j] += bmul * W->v[q]; if (!in[j]) { in[j] = 1; sj[k++] = j; } }
                A[bj] = 0; b += bmul * bb;
                L->work += 2 * (int64_t)blen;
            }
            for (int t = 0; t < k; t++) { A[sj[t]] = 0; in[sj[t]] = 0; }
        }
    }
    free(act); free(A); free(S); free(sj); free(used); free(in);
}

// a row side read as a knapsack (mt_knap): def[j] an equality row among the first m0 of W that defines j from binaries
// (its other variables 0-1 or fixed; the shortest), else -1; A, tj, tm: an accumulator over x
typedef struct { int *def, *tj, nj; double *A; uint8_t *tm; } MtKn;

static void mk_new(Mtree *T, const MtRows *W, int m0, MtKn *K) {
    Mt *L = T->L; int n = T->n;
    K->def = malloc(sizeof(int) * n); K->tj = malloc(sizeof(int) * n); K->A = calloc(n, sizeof(double)); K->tm = calloc(n, 1); K->nj = 0;
    for (int j = 0; j < n; j++) K->def[j] = -1;
    for (int i = 0; i < m0; i++) {
        if (W->lo[i] != W->up[i]) continue;
        int nf = 0, jf = -1;   // the row's one variable neither 0-1 nor fixed
        for (int q = W->b[i]; q < W->b[i + 1] && nf < 2; q++) {
            int j = W->c[q];
            if (!(T->isint[j] && L->blo[j] == 0 && L->bup[j] == 1) && L->blo[j] < L->bup[j]) { nf++; jf = j; }
        }
        if (nf != 1) continue;
        if (K->def[jf] < 0 || W->b[i + 1] - W->b[i] < W->b[K->def[jf] + 1] - W->b[K->def[jf]]) K->def[jf] = i;
    }
    L->work += W->b[m0];
}

static void mk_free(MtKn *K) { free(K->def); free(K->tj); free(K->A); free(K->tm); }

static inline void mk_acc(MtKn *K, int j, double g) { if (!K->tm[j]) { K->tm[j] = 1; K->tj[K->nj++] = j; } K->A[j] += g; }

// row i of W, side sg (sum sg a x <= b), read as a knapsack over literals: each variable of a defining row (K->def)
// substituted by it, then a binary of positive term its own literal 2j, of negative term its complement 2j + 1 (the side
// raised by |a|), every other variable at the bound where its term is least. The literals to lt, their weights to lw by
// decreasing weight, the capacity to *s; returns their count, -1 when a term's least is infinite. S: scratch of 2 n
static int mt_knap(Mtree *T, const MtRows *W, MtKn *K, int i, int sg, int *lt, double *lw, double *s, double *S) {
    Mt *L = T->L; double b = sg > 0 ? W->up[i] : -W->lo[i]; int k = 0, bad = isinf(b);
    for (int q = W->b[i]; q < W->b[i + 1] && !bad; q++) {
        int j = W->c[q], r = K->def[j]; double a = sg * W->v[q];
        if (r < 0 || r == i) { mk_acc(K, j, a); continue; }
        double vj = 0;   // j = (side - the rest) / vj
        for (int e = W->b[r]; e < W->b[r + 1]; e++) if (W->c[e] == j) vj = W->v[e];
        double f = a / vj;
        b -= f * W->lo[r];
        for (int e = W->b[r]; e < W->b[r + 1]; e++) if (W->c[e] != j) mk_acc(K, W->c[e], -f * W->v[e]);
        L->work += 2 * (int64_t)(W->b[r + 1] - W->b[r]);
    }
    for (int t = 0; t < K->nj; t++) {
        int j = K->tj[t]; double a = K->A[j], l = L->blo[j], u = L->bup[j];
        K->A[j] = 0; K->tm[j] = 0;
        if (bad) continue;
        if (T->isint[j] && l == 0 && u == 1) {
            if (fabs(a) < 1e-12) { b -= fmin(a, 0); continue; }
            S[2 * k] = -fabs(a); S[2 * k + 1] = 2 * j + (a < 0); k++; if (a < 0) b -= a;
        } else if (a != 0) { double bd = a > 0 ? l : u; if (isinf(bd)) bad = 1; else b -= a * bd; }
    }
    L->work += 2 * (int64_t)(W->b[i + 1] - W->b[i] + K->nj);
    K->nj = 0;
    if (bad) return -1;
    qsort(S, k, sizeof(double) * 2, mf_cmp);
    for (int t = 0; t < k; t++) { lw[t] = -S[2 * t]; lt[t] = (int)S[2 * t + 1]; }
    *s = b;
    return k;
}

static inline double mt_lv(const double *xs, int t) { return t & 1 ? 1 - xs[t >> 1] : xs[t >> 1]; }

// the cut sum c[t] lt[t] <= rhs over literals to P as rows >= over x (mt_take)
static int mt_lcut(Mtree *T, MtPool *P, const int *lt, const double *c, int k, double rhs) {
    for (int t = 0; t < k; t++) {
        if (c[t] == 0) continue;
        int j = lt[t] >> 1;
        if (lt[t] & 1) { mt_acc(P, j, c[t]); rhs -= c[t]; } else mt_acc(P, j, -c[t]);
    }
    return mt_take(T, P, -rhs, 0);
}

// lifted knapsack covers (sequence-independent lifting) from each
// side of the first m0 rows of W read as a knapsack (mt_knap): the cover of the literals at 1 at the LP's point then by
// least (1 - x) / w, made minimal by dropping the literals of least value whose weight is below its excess lambda; the
// literals outside lifted by the superadditive g of the cover's weights a_1 >= .. >= a_r (mu_h their prefix sums,
// rho_h = (a_{h+1} - a_1 + lambda)^+): g(z) = h on [mu_h - lambda + rho_h, mu_{h+1} - lambda], h - (mu_h - lambda +
// rho_h - z) / rho_1 below it down to mu_h - lambda
static void mt_kcover(Mtree *T, MtRows *W, int m0, MtPool *P) {
    int n = T->n; const double *xs = P->xs;
    int *lt = malloc(sizeof(int) * (n + 1)), *in = malloc(sizeof(int) * (n + 1));
    double *lw = malloc(sizeof(double) * (n + 1)), *S = malloc(sizeof(double) * 2 * (n + 1)), *c = malloc(sizeof(double) * (n + 1));
    double *a = malloc(sizeof(double) * (n + 1)), *mu = malloc(sizeof(double) * (n + 2));
    MtKn K; mk_new(T, W, m0, &K);
    for (int i = 0; i < m0; i++) {
        if (W->b[i + 1] - W->b[i] < 2) continue;
        for (int sg = -1; sg <= 1; sg += 2) {
            double s; int k = mt_knap(T, W, &K, i, sg, lt, lw, &s, S);
            if (k < 2 || s <= 0) continue;
            double tol = 1e-9 * (1 + s), tw = 0; int fr = 0;
            int f = 0; while (f < k && lw[f] > s + tol) f++;   // literals that cannot be 1
            k -= f; memmove(lt, lt + f, sizeof(int) * k); memmove(lw, lw + f, sizeof(double) * k);
            for (int t = 0; t < k; t++) { double v = mt_lv(xs, lt[t]); tw += lw[t]; fr |= v > 1e-6 && v < 1 - 1e-6; }
            if (k < 2 || !fr || tw <= s + tol) continue;
            for (int t = 0; t < k; t++) { double v = mt_lv(xs, lt[t]); S[2 * t] = v >= 1 - 1e-9 ? -1 : (1 - v) / lw[t]; S[2 * t + 1] = t; }
            qsort(S, k, sizeof(double) * 2, mf_cmp);
            double sw = 0; int r = 0;
            for (int t = 0; t < k && sw <= s + tol; t++) { int q = (int)S[2 * t + 1]; in[r++] = q; sw += lw[q]; }
            if (sw <= s + tol) continue;
            for (;;) {   // minimal: the literal of least value among those below the excess dropped
                double lam = sw - s; int bt = -1;
                for (int t = 0; t < r; t++) if (lw[in[t]] < lam - tol && (bt < 0 || mt_lv(xs, lt[in[t]]) < mt_lv(xs, lt[in[bt]]))) bt = t;
                if (bt < 0) break;
                sw -= lw[in[bt]]; in[bt] = in[--r];
            }
            double lam = sw - s, lhs = 0;
            if (r < 2 || lam <= tol) continue;
            for (int t = 0; t < r; t++) a[t] = lw[in[t]];
            qsort(a, r, sizeof(double), mf_cmp);
            for (int t = 0; t < r / 2; t++) { double e = a[t]; a[t] = a[r - 1 - t]; a[r - 1 - t] = e; }
            mu[0] = 0; for (int t = 0; t < r; t++) mu[t + 1] = mu[t] + a[t];
            double rho1 = fmax(0, a[1] - a[0] + lam);
            for (int t = 0; t < k; t++) c[t] = -1;
            for (int t = 0; t < r; t++) c[in[t]] = 1;
            for (int t = 0; t < k; t++) {
                if (c[t] < 0) {
                    double z = lw[t], g = 0;
                    int h = 0; while (h + 1 < r && z > mu[h + 1] - lam + tol) h++;
                    if (h > 0) {
                        double rh = fmax(0, a[h] - a[0] + lam), e = mu[h] - lam + rh - z;
                        g = e > 0 && rho1 > 0 ? h - e / rho1 : h;
                    }
                    c[t] = g;
                }
                lhs += c[t] * mt_lv(xs, lt[t]);
            }
            T->L->work += 4 * (int64_t)k + 2 * (int64_t)r;
            if (lhs > r - 1 + 1e-6) mt_lcut(T, P, lt, c, k, r - 1);
        }
    }
    free(lt); free(in); free(lw); free(S); free(c); free(a); free(mu); mk_free(&K);
}

// implied-bound cuts: each binary z fractional at the LP's point (MT_CANDS of them, most
// fractional first) probed at 0 and at 1 by propagation over the rows; a side found empty fixes z (the cut z >= 1 or
// z <= 0), else each variable y whose bounds the probes tighten to [l0, u0] at 0 and [l1, u1] at 1 within its bounds
// gives y <= u0 + (u1 - u0) z and y >= l0 + (l1 - l0) z, cut when the LP's point breaks them
static void mt_implb(Mtree *T, MtPool *P) {
    Mt *L = T->L; int n = T->n; const double *xs = P->xs;
    double *bl = malloc(sizeof(double) * n), *bu = malloc(sizeof(double) * n), *l0 = malloc(sizeof(double) * n), *u0 = malloc(sizeof(double) * n);
    double (*fr)[2] = malloc(sizeof(double) * 2 * (n + 1)); int nf = 0;
    for (int j = 0; j < n; j++) {
        if (!T->isint[j] || L->blo[j] != 0 || L->bup[j] != 1 || xs[j] < 0.01 || xs[j] > 0.99) continue;
        fr[nf][0] = fabs(xs[j] - 0.5); fr[nf][1] = j; nf++;
    }
    qsort(fr, nf, sizeof(double) * 2, mf_cmp);
    if (nf > MT_CANDS) nf = MT_CANDS;
    memcpy(bl, L->blo, sizeof(double) * n); memcpy(bu, L->bup, sizeof(double) * n);
    int64_t cap = 4 * (int64_t)(T->m + 1);
    for (int a = 0; a < nf; a++) {
        int z = (int)fr[a][1], ok[2];
        for (int v = 0; v < 2; v++) {
            if (v) L->blo[z] = 1; else L->bup[z] = 0;
            mt_enq(T, z);
            ok[v] = mt_prop(T, cap);
            if (!v) { memcpy(l0, L->blo, sizeof(double) * n); memcpy(u0, L->bup, sizeof(double) * n); memcpy(L->blo, bl, sizeof(double) * n); memcpy(L->bup, bu, sizeof(double) * n); }
        }
        L->work += 4 * (int64_t)n;
        if (!ok[0] || !ok[1]) {   // a side empty: z at the other (both: the root is empty past the cutoff, no cut)
            if (ok[0] != ok[1]) { mt_acc(P, z, ok[1] ? 1 : -1); mt_take(T, P, ok[1] ? 1 : 0, 0); }
        } else for (int j = 0; j < n; j++) {
            if (j == z) continue;
            double U0 = u0[j], U1 = L->bup[j], L0 = l0[j], L1 = L->blo[j];
            if ((U0 < bu[j] || U1 < bu[j]) && !isinf(U0) && !isinf(U1) && xs[j] > U0 + (U1 - U0) * xs[z] + 1e-6 * (1 + fabs(U0) + fabs(U1))) {
                mt_acc(P, j, -1); mt_acc(P, z, U1 - U0); mt_take(T, P, -U0, 0);
            }
            if ((L0 > bl[j] || L1 > bl[j]) && !isinf(L0) && !isinf(L1) && xs[j] < L0 + (L1 - L0) * xs[z] - 1e-6 * (1 + fabs(L0) + fabs(L1))) {
                mt_acc(P, j, 1); mt_acc(P, z, -(L1 - L0)); mt_take(T, P, L0, 0);
            }
        }
        memcpy(L->blo, bl, sizeof(double) * n); memcpy(L->bup, bu, sizeof(double) * n);
    }
    free(bl); free(bu); free(l0); free(u0); free(fr);
}

// a round of cuts: Gomory's, the c-MIRs and flow covers of the first m0 rows of W and their aggregates (mt_mir), the
// lifted knapsack covers of those rows (mt_kcover) and the implied-bound cuts of probing (mt_implb), the MT_CUTS of
// most efficacy, at most MT_DCUTS of them dense, appended to W as rows >= (a cut equal to the one before it in
// efficacy, size and side skipped); returns their count
static int mt_cuts(Mtree *T, MtRows *W, int m0) {
    int n = T->n;
    MtPool P = {0};
    P.pi = calloc(n, sizeof(double)); P.xs = malloc(sizeof(double) * n);
    P.tj = malloc(sizeof(int) * n); P.tk = malloc(sizeof(int) * n); P.tm = calloc(n, 1);
    for (int j = 0; j < n; j++) P.xs[j] = mt_val(T->L, j);
    mt_gmi(T, W, &P);
    mt_mir(T, W, m0, &P);
    mt_kcover(T, W, m0, &P);
    mt_implb(T, &P);
    if (P.nc) qsort(P.cd, P.nc, sizeof(MtCand), mc_cmp);   // none: P.cd is NULL
    int nc = 0, nd = 0, lim = (int)(MT_CDENSE * n) + 100;
    for (int a = 0; a < P.nc && nc < MT_CUTS; a++) {
        if (a && P.cd[a].k == P.cd[a - 1].k && P.cd[a].eff == P.cd[a - 1].eff && P.cd[a].rhs == P.cd[a - 1].rhs) continue;
        if (P.cd[a].k > lim && nd++ >= MT_DCUTS) continue;
        mr_add(W, P.cd[a].k, P.cc + P.cd[a].at, P.cv + P.cd[a].at, P.cd[a].rhs, INFINITY); nc++;
    }
    free(P.cd); free(P.cc); free(P.cv); free(P.pi); free(P.xs); free(P.tj); free(P.tk); free(P.tm);
    return nc;
}

// ---- reliability branching ----
// The fractional integers by pseudocost score; each with fewer than MT_REL samples on a side is strong-branched (at most
// MT_SBCANDS a node, until MT_SBLOOK in a row do not beat the best): both children's LPs from the node's basis for at
// most twice the node LPs' mean pivots (MT_SBMIN to MT_SBMAX), the value reached taken as the child's, its rise over the
// node's a pseudocost sample; the rest scored by their pseudocosts. Score: the product of the two rises. Strong
// branching stops while its work is above MT_SBQUOT of the rest of the tree's. Used in a tree given no start point once
// it holds one of its own (its first dives, and the trees searched below a given point, branch by pseudocosts alone).
#define MT_REL 4
#define MT_SBCANDS 8
#define MT_SBLOOK 4
#define MT_SBMIN 10
#define MT_SBMAX 500
#define MT_SBQUOT 0.1

typedef struct { int32_t *head, *pos; uint8_t *st; double *xb, *dj, *dse; int neta, fresh; int64_t nfac; } MtSave;

// A probe borrows fixed-size arrays. Both sides use the parent's column numbering.
static inline MtBasis ms_basis(const MtSave *S, int n) { return (MtBasis){n, S->st, S->head, S->dse}; }

static void ms_take(const Mt *L, MtSave *S) {
    int m = L->m, N = L->n + m;
    mt_basiscopy(ms_basis(S, L->n), mt_current(L), m, 0, NULL);
    memcpy(S->pos, L->pos, sizeof(int32_t) * N);
    memcpy(S->xb, L->xb, sizeof(double) * m); memcpy(S->dj, L->dj, sizeof(double) * N);
    S->neta = L->basis.neta; S->fresh = L->fresh; S->nfac = L->nfac;
}

static void ms_back(Mt *L, MtSave *S) {   // the basis taken; its LU made afresh when one was made since
    int m = L->m, N = L->n + m;
    mt_basiscopy(mt_current(L), ms_basis(S, L->n), m, 0, NULL);
    memcpy(L->pos, S->pos, sizeof(int32_t) * N);
    L->work += 2 * (int64_t)N;
    if (L->nfac == S->nfac) {
        memcpy(L->xb, S->xb, sizeof(double) * m); memcpy(L->dj, S->dj, sizeof(double) * N);
        L->basis.neta = S->neta; L->fresh = S->fresh;
        return;
    }
    if (!mt_factor(L)) mt_slack(L);
    ms_take(L, S);
}

// the children of fractional integer j at x from the node's basis: g[d] the value's rise on child d (0 down, 1 up),
// INFINITY when the child is empty or reaches the cutoff, -1 when unknown; returns 1 when out of time or work
static int mt_sb(Mtree *T, MtSave *S, int j, double x, double z, int64_t cap, clock_t end, double *g) {
    Mt *L = T->L; int n = T->n;
    double lb = L->lb[j], ub = L->ub[j];
    for (int d = 0; d < 2; d++) {
        if (d) L->lb[j] = ceil(x); else L->ub[j] = floor(x);
        L->fresh = 0; L->plim = L->piv + cap;
        int st = mt_dual(L, end);
        L->plim = 0;
        double v = 0;
        if ((st == 0 || st == 2) && mt_restricted(T, st)) st = -1;
        if (st == 0) v = mt_objective(L);
        double lower = v - T->margin - L->residual;
        L->work += n;
        L->lb[j] = lb; L->ub[j] = ub;
        ms_back(L, S);
        if (st == 1 && ((end && clock() > end) || (L->wlim && L->work > L->wlim))) return 1;
        if (st == 2) g[d] = INFINITY;
        else if (st || !isfinite(v)) g[d] = -1;
        else g[d] = lower >= T->best - T->delta ? INFINITY : fmax(v - z, 0);
        if (g[d] >= 0 && !isinf(g[d])) { T->pcs[2 * j + d] += g[d] / (d ? ceil(x) - x : x - floor(x)); T->pcn[2 * j + d]++; }
    }
    return 0;
}

// A column dive consumes the whole columns before fractional ones. Within
// each group preserve input order on ties. The model checks residual conflicts.
typedef struct { double x; int col, order; } MtPick;
static int mt_pick_cmp(const void *a, const void *b) {
    const MtPick *p = a, *q = b;
    return p->x == q->x ? p->order - q->order : p->x > q->x ? -1 : 1;
}
static inline int mt_dive(MtPick *p, int n, int top, uint64_t *rng, void *ctx, int (*take)(void *, int, int)) {
    qsort(p, n, sizeof(*p), mt_pick_cmp);
    double room = 1 - 1e-6;
    int count = 0;
    for (int i = 0; i < n; i++) {
        int whole = top ? p[i].x > 1 - 1e-6 : p[i].x >= 1 - 1e-6;
        if (!whole && top) {   // one of the leading alternatives if no whole column was fixed
            if (count) break;
            int k = n < top ? n : top;
            return take(ctx, p[k > 1 ? split_next(rng) % (uint64_t)k : 0].col, 0);
        }
        if (!whole && 1 - p[i].x > room) break;
        if (!take(ctx, p[i].col, whole)) continue;
        if (!whole) room -= 1 - p[i].x;
        count++;
    }
    return count;
}

// With no probe, score the projected variables directly (-1 excludes a split).
// Probe a shortlist in pseudocost order. A pair supplies gains (0), forces this split (1),
// closes the node (-1) or stops the search (-2). Estimated scores can also compete without
// a probe, either counting toward the patience or leaving it unchanged.
enum { MT_GAINS, MT_TAKE, MT_ESTIMATE, MT_SKIP };
static inline int mt_branch(int nc, const double *cs, int limit, int patience, void *ctx,
                            int (*probe)(void *, int, double *), int (*cmp)(const void *, const void *)) {
    double (*o)[2] = NULL;
    if (probe) {
        o = malloc(sizeof(*o) * nc);
        for (int a = 0; a < nc; a++) { o[a][0] = -cs[a]; o[a][1] = a; }
        qsort(o, nc, sizeof(*o), cmp);
    }
    Choice best = CHOICE_EMPTY;
    best.cost = 1;   // ineligible scores are -1
    for (int a = 0, look = 0; a < nc && a < limit && look < patience; a++) {
        int k = o ? (int)o[a][1] : a;
        double g[2], s = cs[k];
        int st = probe ? probe(ctx, k, g) : MT_SKIP;
        if (st < 0 || st == MT_TAKE) { best.value = st < 0 ? st : k; break; }
        if (st == MT_GAINS) s = fmax(g[0], 1e-6) * fmax(g[1], 1e-6);
        if (choice_price(&best, k, 0, -s, best.key, NULL, 0, NULL)) look = 0;
        else if (st != MT_SKIP) look++;
    }
    free(o);
    return best.value;
}

static inline int mt_estimate(int n, const double *scores) {
    return mt_branch(n, scores, n, n, NULL, NULL, NULL);
}

typedef struct {
    Mtree *T; MtSave *S; const int *cj; const double *cx; double z; clock_t end;
    int *side; int64_t cap, w0; int sb;
} MtStrong;

static inline int mt_probe(void *ctx, int k, double *g) {
    MtStrong *p = ctx;
    Mtree *T = p->T;
    int j = p->cj[k];
    double sw = (double)(T->sbw + T->L->work - p->w0);
    if (sw > MT_SBQUOT * ((double)T->L->work - sw) || p->sb >= MT_SBCANDS ||
        (T->pcn[2 * j] >= MT_REL && T->pcn[2 * j + 1] >= MT_REL)) return MT_SKIP;
    if (!p->sb++) ms_take(T->L, p->S);
    if (mt_sb(T, p->S, j, p->cx[k], p->z, p->cap, p->end, g)) return -2;
    if (isinf(g[0]) && isinf(g[1])) return -1;
    if (isinf(g[0]) || isinf(g[1])) { *p->side = isinf(g[0]); return MT_TAKE; }
    return g[0] >= 0 && g[1] >= 0 ? MT_GAINS : MT_ESTIMATE;
}

// *side names the remaining child when strong branching prunes the other.
static int mt_rel(Mtree *T, MtSave *S, int nc, const int *cj, const double *cx, double *cs, double z, clock_t end, int *side) {
    int64_t cap = T->nodes ? 2 * T->lpiv / T->nodes : MT_SBMAX;
    cap = cap < MT_SBMIN ? MT_SBMIN : cap > MT_SBMAX ? MT_SBMAX : cap;
    MtStrong p = {T, S, cj, cx, z, end, side, cap, T->L->work, 0};
    *side = -1;
    int best = mt_branch(nc, cs, nc, MT_SBLOOK, &p, mt_probe, mf_cmp);
    T->sbw += T->L->work - p.w0;
    return best;
}

// For a resumable tree the caller owns both children's LP results and their witnesses.
typedef struct { const int32_t *unreliable; int (*probe)(int, double *); } MtPair;
static inline int mt_pair(void *ctx, int k, double *g) {
    MtPair *p = ctx;
    return p->unreliable[k] ? p->probe(k, g) : MT_ESTIMATE;
}
static int mt_stable(const void *a, const void *b) {
    int c = mf_cmp(a, b);
    return c ? c : mf_cmp((const double *)a + 1, (const double *)b + 1);
}
int uhps_mipt_branch(int n, const double *score, const int32_t *unreliable, int limit, int look, int (*probe)(int, double *)) {
    MtPair p = {unreliable, probe};
    return mt_branch(n, score, limit, look, &p, mt_pair, mt_stable);
}

// ---- presolve ----
// Textbook reductions to a fixpoint, each exact or keeping some optimum: a row's activity range
// tightens its variables' bounds (integers rounded; a continuous bound only when it moves by 1e-3 of itself), a side it
// cannot reach is dropped and a row with neither side left removed; a row of one variable becomes its bounds; a row
// with no variable left is checked and removed; on a one-sided row an integer whose term leaves the row slack at any
// value below its greatest (above its least, for a negative coefficient) has its coefficient and the side tightened so
// the integer points are the same (coefficient tightening); a column whose bounds meet is fixed and its
// terms moved to the rows' sides; a column whose cost and rows never ask it to move off a finite bound is fixed there
// (dual fixing); parallel rows are merged into one with the ranges intersected. The passes stop early once their
// counted work passes wlim or the clock passes end (0: none): each pass leaves a valid reduced program. A row's terms on the members of an
// exactly-one or at-most-one row of binaries count as one group in its activity range (at most one member at 1; one
// exactly when the row holds every member of an exactly-one row), and a member whose group at its term alone breaks a
// side is fixed at 0: the time windows that propagate through rows over assignment variables (clique-based activity
// bounds).
typedef struct {
    int n, m, *rb, *rc; double *rv, *rlo, *rup, *cost, *lo, *up; uint8_t *isint;   // the reduced program
    int *cmap; double *fixv, off; int bad, wide;   // cmap[j]: j's index there, or -1 when fixed at fixv[j]; off: the fixed columns' cost; bad: no point
} MpRed;

#define MP_PASSES 32

// bound side of j (1 upper) to v: integers rounded; a continuous bound from activities (exact 0) only when it moves by
// 1e-3 of itself; 0 when the bounds cross
static int mp_bound(double *l, double *u, int j, int integ, int side, double v, int exact, int *ch) {
    if (isnan(v)) return 1;
    if (integ) v = side ? floor(v + 1e-6) : ceil(v - 1e-6);
    else if (!exact) {
        double cur = side ? u[j] : l[j];
        if (fabs(v) > 1e9 || (!isinf(cur) && fabs(v - cur) < 1e-3 * (1 + fabs(v)))) return 1;
    }
    // A relative tolerance can swallow a whole integer or a singleton's only restriction.
    if (side) { if (v >= u[j]) return 1; u[j] = v; }
    else { if (v <= l[j]) return 1; l[j] = v; }
    *ch = 1;
    if (l[j] > u[j]) {
        if (integ || l[j] > u[j] + 1e-6 * (1 + fabs(l[j]))) return 0;
        if (side) u[j] = l[j]; else l[j] = u[j];
    }
    return 1;
}

static inline uint64_t mp_mix(uint64_t h) { h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL; return h ^ (h >> 33); }
static int mp_cmp(const void *a, const void *b) { uint64_t x = ((const uint64_t *)a)[0], y = ((const uint64_t *)b)[0]; return x < y ? -1 : x > y; }

// Compare exact cross products, including the low bits recovered by fma.
// Nonzero coefficients here have magnitude >= 1e-12, so the tails cannot underflow.
static int mp_parallel(double a, double a0, double b, double b0) {
    if (a0 == b0) return a == b;
    if (a0 == -b0) return a == -b;
    double p = a * b0;
    return isfinite(p) && p == b * a0 && fma(a, b0, -p) == fma(b, a0, -p);
}

// FastTwoSum with the larger magnitude first: the subtraction has no tail.
static int mp_exact_diff(double a, double b, double *d) {
    *d = a - b;
    return isfinite(*d) && (fabs(a) >= fabs(b) ? a - *d == b : b + *d == a);
}

// A large integer row needs the full products, including when fixed columns
// move to its sides. Fewer than 2^31 terms below 2^94 leave room for both gaps.
// Return -1 for infeasible, 1 for redundant, 0 for a row that must stay.
static int mp_wide(int first, int end, const int *rc, double *a, double *rl, double *ru, double *l, double *u,
                   const uint8_t *isint, const uint8_t *dead, int *ch) {
    __int128 mn = 0, mx = 0, fixed = 0;
    for (int q = first; q < end; q++) {
        int j = rc[q]; double c = a[q];
        if (dead[j] || c == 0) continue;
        double b = fmax(fabs(l[j]), fabs(u[j]));
        if (!isint[j] || c != trunc(c) || b > 0x1p53 || fabs(c) * fmax(1, b) >= 0x1p94) return 0;
        __int128 x = (__int128)c * (__int128)l[j], y = (__int128)c * (__int128)u[j];
        mn += c > 0 ? x : y; mx += c > 0 ? y : x;
        if (x == y) fixed += x;
    }
    if ((!isinf(*rl) && (*rl != trunc(*rl) || fabs(*rl) >= 0x1p94)) ||
        (!isinf(*ru) && (*ru != trunc(*ru) || fabs(*ru) >= 0x1p94))) return 0;
    __int128 low = isinf(*rl) ? mn : (__int128)*rl, high = isinf(*ru) ? mx : (__int128)*ru;
    if (mn > high || mx < low) return -1;
    if (mn >= low && mx <= high) return 1;
    // Substitute fixed terms together, and only if the residuals can be stored losslessly.
    int fold = (isinf(*rl) || (__int128)(double)(low - fixed) == low - fixed) &&
               (isinf(*ru) || (__int128)(double)(high - fixed) == high - fixed);
    if (fold) {
        if (isfinite(*rl)) *rl = (double)(low - fixed);
        if (isfinite(*ru)) *ru = (double)(high - fixed);
    }
    for (int q = first; q < end; q++) {
        int j = rc[q]; double c = a[q];
        if (dead[j] || c == 0) continue;
        if (l[j] == u[j]) { if (fold) { a[q] = 0; *ch = 1; } continue; }
        // Each nonnegative slack bounds the distance from the corresponding endpoint.
        __int128 d = (__int128)fabs(c);
        __int128 lo = (__int128)u[j] - (c > 0 ? mx - low : high - mn) / d;
        __int128 hi = (__int128)l[j] + (c > 0 ? high - mn : mx - low) / d;
        if (lo > hi) return -1;
        if (lo > (__int128)l[j]) { l[j] = (double)lo; *ch = 1; }
        if (hi < (__int128)u[j]) { u[j] = (double)hi; *ch = 1; }
    }
    return 0;
}

static MpRed *mp_presolve(int n, int m, const int *rb, const int *rc, const double *rv, const double *rlo, const double *rup,
                          const double *cost, const double *lo, const double *up, const uint8_t *isint, int64_t wlim, clock_t end,
                          int64_t *work) {
    MpRed *P = calloc(1, sizeof(MpRed));
    int nz = rb[m], ch = 1, bad = 0;
    int64_t w = 0;
    double *a = malloc(sizeof(double) * (nz + 1)), *rl = malloc(sizeof(double) * (m + 1)), *ru = malloc(sizeof(double) * (m + 1));
    double *l = malloc(sizeof(double) * n), *u = malloc(sizeof(double) * n), *fv = calloc(n, sizeof(double)), off = 0;
    uint8_t *rdead = calloc(m + 1, 1), *cdead = calloc(n, 1), *hold = calloc(n, 1);
    int *cb = calloc(n + 1, sizeof(int)), *cq = malloc(sizeof(int) * (nz + 1)), *er = malloc(sizeof(int) * (nz + 1));
    memcpy(a, rv, sizeof(double) * nz); memcpy(rl, rlo, sizeof(double) * m); memcpy(ru, rup, sizeof(double) * m);
    for (int j = 0; j < n; j++) {
        l[j] = lo[j]; u[j] = up[j];
        if (isint[j]) { if (!isinf(l[j])) l[j] = ceil(l[j] - 1e-6); if (!isinf(u[j])) u[j] = floor(u[j] + 1e-6); }
        bad |= l[j] > u[j] + 1e-6 * (1 + fabs(l[j]));
    }
    for (int r = 0; r < m; r++) for (int q = rb[r]; q < rb[r + 1]; q++) { er[q] = r; cb[rc[q] + 1]++; if (fabs(a[q]) < 1e-12) a[q] = 0; }
    for (int j = 0; j < n; j++) cb[j + 1] += cb[j];
    int *fill = malloc(sizeof(int) * (n + 1)); memcpy(fill, cb, sizeof(int) * n);
    for (int q = 0; q < nz; q++) cq[fill[rc[q]]++] = q;
    free(fill);
    double *scr = calloc(n, sizeof(double));
    uint64_t (*hs)[2] = malloc(sizeof(uint64_t) * 2 * (m + 1));
    // clique groups: pid[j] the first row that holds binary j in an exactly-one (kind 2) or at-most-one (kind 1) row of
    // binaries with unit coefficients, plive its member count; gq[q] the group of entry q in the row now (-1: none)
    int *pid = malloc(sizeof(int) * n), *plive = calloc(m + 1, sizeof(int)), *gq = malloc(sizeof(int) * (nz + 1)), *gst = calloc(m + 1, sizeof(int));
    int *gl = malloc(sizeof(int) * (m + 1)), *gct = malloc(sizeof(int) * (m + 1)), gs = 0;
    uint8_t *pkind = calloc(m + 1, 1);
    double *gmn = malloc(sizeof(double) * (m + 1)), *gmx = malloc(sizeof(double) * (m + 1));
    int dups = 0;
    for (int pass = 0; pass < MP_PASSES && ch && !bad && w + nz + n <= wlim && (!end || clock() <= end); pass++) {
        if (P->wide) { memset(hold, 0, n); P->wide = 0; }
        ch = 0;
        for (int j = 0; j < n; j++) pid[j] = -1;
        for (int kd = 2; kd >= 1; kd--)
            for (int r = 0; r < m; r++) {
                if (rdead[r] || fabs(ru[r] - 1) > 1e-9 || (kd == 2 ? fabs(rl[r] - 1) > 1e-9 : rl[r] > 1e-9)) continue;
                int k = 0, ok = 1;
                for (int q = rb[r]; q < rb[r + 1] && ok; q++) {
                    int j = rc[q];
                    if (cdead[j] || a[q] == 0) continue;
                    ok = a[q] == 1 && isint[j] && l[j] == 0 && u[j] == 1; k++;
                }
                w += rb[r + 1] - rb[r];
                pkind[r] = ok && k >= 2 ? kd : 0; plive[r] = k;
                if (pkind[r]) for (int q = rb[r]; q < rb[r + 1]; q++) if (!cdead[rc[q]] && a[q] != 0 && pid[rc[q]] < 0) pid[rc[q]] = r;
            }
        for (int r = 0; r < m && !bad; r++) {   // the rows: sides, singletons, bounds, coefficients
            if (rdead[r]) continue;
            double mn = 0, mx = 0, al = 0, amax = 0; int nmn = 0, nmx = 0, imn = -1, imx = -1, k = 0, jl = -1, ng = 0;
            double magnitude = 0;
            gs++;
            for (int q = rb[r]; q < rb[r + 1]; q++) {
                int j = rc[q]; double c = a[q];
                gq[q] = -1;
                if (cdead[j] || c == 0) continue;
                k++; jl = j; al = c; if (fabs(c) > amax) amax = fabs(c);
                magnitude += fabs(c) * fmax(isinf(l[j]) ? 0 : fabs(l[j]), isinf(u[j]) ? 0 : fabs(u[j]));
                int p = pid[j];
                if (p >= 0 && p != r && !rdead[p] && l[j] == 0 && u[j] == 1) {   // a member of p's group
                    gq[q] = p;
                    if (gst[p] != gs) { gst[p] = gs; gmn[p] = gmx[p] = c; gct[p] = 1; gl[ng++] = p; }
                    else { gmn[p] = fmin(gmn[p], c); gmx[p] = fmax(gmx[p], c); gct[p]++; }
                    continue;
                }
                double lo_ = c > 0 ? l[j] : u[j], hi_ = c > 0 ? u[j] : l[j];
                if (isinf(lo_)) { nmn++; imn = j; } else mn += c * lo_;
                if (isinf(hi_)) { nmx++; imx = j; } else mx += c * hi_;
            }
            for (int t = 0; t < ng; t++) {   // a group's activity: one member at 1 (exactly-one, all members here) or none
                int p = gl[t];
                if (pkind[p] != 2 || gct[p] < plive[p]) { gmn[p] = fmin(gmn[p], 0); gmx[p] = fmax(gmx[p], 0); }
                mn += gmn[p]; mx += gmx[p];
            }
            w += rb[r + 1] - rb[r];
            if (magnitude >= 0x1p52) {
                int status = mp_wide(rb[r], rb[r + 1], rc, a, rl + r, ru + r, l, u, isint, cdead, &ch);
                if (status < 0) bad = 1;
                else if (status > 0) rdead[r] = ch = 1;
                else {
                    // Keep fixed columns in the row until their combined shift is exact.
                    P->wide = 1;
                    for (int q = rb[r]; q < rb[r + 1]; q++) if (a[q]) hold[rc[q]] = 1;
                }
                continue;
            }
            double sz = 1 + fmax(isinf(rl[r]) ? 0 : fabs(rl[r]), isinf(ru[r]) ? 0 : fabs(ru[r])), tI = 1e-6 * sz, tR = 1e-9 * fmin(sz, 100);
            if (k == 0) { bad = rl[r] > tI || ru[r] < -tI; rdead[r] = 1; ch = 1; continue; }
            if ((!nmn && mn > ru[r] + tI) || (!nmx && mx < rl[r] - tI)) { bad = 1; break; }
            // Don't drop a side if rounding its extreme activity hid a violation.
            double err = magnitude * ((k + 1.) * 0x1p-51);
            if (!ng && err >= 1e-6 - tR) {
                int lost = 0;
                for (int upper = 0; upper < 2 && !lost; upper++) {
                    double gap = upper ? ru[r] - mx : mn - rl[r];
                    if ((upper ? nmx : nmn) || gap < -tR || gap > err) continue;
                    ExactSum s = {0};
                    exact_add(s, upper ? ru[r] : -rl[r]); exact_add(s, 1e-6);
                    for (int q = rb[r]; q < rb[r + 1]; q++) {
                        int j = rc[q]; double c = upper ? -a[q] : a[q];
                        if (cdead[j] || !c) continue;
                        double v = c > 0 ? l[j] : u[j], p = c * v;
                        exact_add(s, p); exact_add(s, fma(c, v, -p));
                    }
                    lost = exact_negative(s);
                }
                if (lost) continue;
            }
            if (!isinf(rl[r]) && !nmn && mn >= rl[r] - tR) { rl[r] = -INFINITY; ch = 1; }
            if (!isinf(ru[r]) && !nmx && mx <= ru[r] + tR) { ru[r] = INFINITY; ch = 1; }
            if (isinf(rl[r]) && isinf(ru[r])) { rdead[r] = 1; ch = 1; continue; }
            if (k == 1) {
                double p = rl[r] / al, s = ru[r] / al;
                bad = !mp_bound(l, u, jl, isint[jl], 0, al > 0 ? p : s, 1, &ch) || !mp_bound(l, u, jl, isint[jl], 1, al > 0 ? s : p, 1, &ch);
                // The rounded endpoints must enforce both sides in the row's units.
                if ((isinf(rl[r]) || fma(al, al > 0 ? l[jl] : u[jl], -rl[r]) >= -1e-6) &&
                    (isinf(ru[r]) || fma(al, al > 0 ? u[jl] : l[jl], -ru[r]) <= 1e-6)) rdead[r] = ch = 1;
                continue;
            }
            if (nmn <= 1 || nmx <= 1)
                for (int q = rb[r]; q < rb[r + 1] && !bad; q++) {
                    int j = rc[q]; double c = a[q];
                    if (cdead[j] || fabs(c) < 1e-9 * amax) continue;
                    if (gq[q] >= 0) {   // a member at 1 makes its group's activity c: fixed at 0 when that breaks a side
                        int p = gq[q];
                        if ((!isinf(ru[r]) && !nmn && mn - gmn[p] + c > ru[r] + tI) || (!isinf(rl[r]) && !nmx && mx - gmx[p] + c < rl[r] - tI))
                            bad = !mp_bound(l, u, j, 1, 1, 0, 1, &ch);
                        continue;
                    }
                    double lo_ = c > 0 ? l[j] : u[j], hi_ = c > 0 ? u[j] : l[j];
                    if (!isinf(ru[r]) && (nmn == 0 || (nmn == 1 && imn == j)))   // c x_j <= ru - the others' least
                        bad = !mp_bound(l, u, j, isint[j], c > 0, (ru[r] - (isinf(lo_) ? mn : mn - c * lo_)) / c, 0, &ch);
                    if (!bad && !isinf(rl[r]) && (nmx == 0 || (nmx == 1 && imx == j)))   // c x_j >= rl - the others' greatest
                        bad = !mp_bound(l, u, j, isint[j], c < 0, (rl[r] - (isinf(hi_) ? mx : mx - c * hi_)) / c, 0, &ch);
                }
            if (bad || !isinf(rl[r]) == !isinf(ru[r])) continue;
            double sg = isinf(ru[r]) ? -1 : 1, b = sg > 0 ? ru[r] : -rl[r], M = 0;   // sg a x <= b, M its greatest activity
            int fin = 1;
            for (int q = rb[r]; q < rb[r + 1] && fin; q++) {
                int j = rc[q]; double c = sg * a[q];
                if (cdead[j] || c == 0) continue;
                double hi_ = c > 0 ? u[j] : l[j];
                if (isinf(hi_)) fin = 0; else M += c * hi_;
            }
            w += rb[r + 1] - rb[r];
            if (!fin || M <= b + tR) continue;
            for (int q = rb[r]; q < rb[r + 1]; q++) {
                int j = rc[q]; double c = sg * a[q];
                if (cdead[j] || c == 0 || !isint[j] || isinf(l[j]) || isinf(u[j])) continue;
                double d = b - (M - fabs(c));   // > 0: the row is slack at every value but the greatest term's
                if (d <= 1e-6 * fmax(1, fabs(c))) continue;
                if (c > 0) { c -= d; b -= d * u[j]; M -= d * u[j]; } else { c += d; b += d * l[j]; M += d * l[j]; }
                a[q] = fabs(c) < 1e-9 ? 0 : sg * c; ch = 1;
            }
            if (sg > 0) ru[r] = b; else rl[r] = -b;
        }
        for (int j = 0; j < n && !bad; j++) {   // the columns: fixed, or fixed by their costs and locks
            if (cdead[j]) continue;
            double v = NAN;
            // A narrow continuous interval can still carry an arbitrarily large cost or activity.
            if (isfinite(l[j]) && l[j] == u[j]) v = l[j];
            else {
                int dn = 0, up1 = 0;
                for (int t = cb[j]; t < cb[j + 1]; t++) {
                    int q = cq[t], r = er[q];
                    if (rdead[r] || a[q] == 0) continue;
                    if (a[q] > 0) { up1 += !isinf(ru[r]); dn += !isinf(rl[r]); } else { up1 += !isinf(rl[r]); dn += !isinf(ru[r]); }
                }
                w += cb[j + 1] - cb[j];
                if (!dn && !up1 && cost[j] == 0) v = l[j] > 0 ? l[j] : u[j] < 0 ? u[j] : 0;
                else if (!dn && cost[j] >= 0 && !isinf(l[j])) v = l[j];
                else if (!up1 && cost[j] <= 0 && !isinf(u[j])) v = u[j];
            }
            if (isnan(v)) continue;
            if (hold[j]) { if (l[j] != u[j]) { l[j] = u[j] = v; ch = 1; } continue; }
            cdead[j] = 1; fv[j] = v; off += cost[j] * v; ch = 1;
            for (int t = cb[j]; t < cb[j + 1]; t++) { int q = cq[t], r = er[q]; rl[r] -= a[q] * v; ru[r] -= a[q] * v; }
        }
        if (ch || bad || P->wide || dups == 2) continue;
        dups++;   // parallel rows: hashed by their columns and coefficients over the first's, compared, merged
        int nh = 0;
        for (int r = 0; r < m; r++) {
            if (rdead[r]) continue;
            double a0 = 0; uint64_t h = 0; int j0 = n;
            for (int q = rb[r]; q < rb[r + 1]; q++) if (!cdead[rc[q]] && a[q] != 0 && rc[q] < j0) { j0 = rc[q]; a0 = a[q]; }
            for (int q = rb[r]; q < rb[r + 1]; q++) if (!cdead[rc[q]] && a[q] != 0) h += mp_mix((uint64_t)rc[q] * 0x9e3779b97f4a7c15ULL + (uint64_t)llround(fmax(-1e15, fmin(1e15, a[q] / a0 * 1e6))));
            hs[nh][0] = h; hs[nh][1] = (uint64_t)r; nh++;
            w += 2 * (int64_t)(rb[r + 1] - rb[r]);
        }
        qsort(hs, nh, sizeof(uint64_t) * 2, mp_cmp);
        for (int g = 0; g < nh && !bad;) {
            int e = g + 1;
            while (e < nh && hs[e][0] == hs[g][0]) e++;
            if (e - g > 1) {
                int r = (int)hs[g][1], k = 0, j0 = n; double a0 = 0;
                for (int q = rb[r]; q < rb[r + 1]; q++) if (!cdead[rc[q]] && a[q] != 0) { k++; if (rc[q] < j0) { j0 = rc[q]; a0 = a[q]; } }
                for (int q = rb[r]; q < rb[r + 1]; q++) if (!cdead[rc[q]] && a[q] != 0) scr[rc[q]] = a[q];
                for (int t = g + 1; t < e && !bad; t++) {
                    int r2 = (int)hs[t][1], k2 = 0, diff = -1; double b0 = 0; int i0 = n;
                    for (int q = rb[r2]; q < rb[r2 + 1]; q++) if (!cdead[rc[q]] && a[q] != 0) { k2++; if (rc[q] < i0) { i0 = rc[q]; b0 = a[q]; } }
                    w += 2 * (int64_t)(rb[r2 + 1] - rb[r2]);
                    if (k2 != k || i0 != j0) continue;
                    for (int q = rb[r2]; q < rb[r2 + 1]; q++)
                        if (!cdead[rc[q]] && a[q] != 0 && !mp_parallel(scr[rc[q]], a0, a[q], b0)) {
                            if (diff >= 0 || !scr[rc[q]]) { diff = -2; break; }
                            diff = q;
                        }
                    if (diff != -1) {
                        // Scaling can hide the only difference between two equalities from the LP.
                        // Subtract them exactly to expose a singleton for the next pass.
                        if (diff < 0 || fabs(a0) != fabs(b0) || rl[r] != ru[r] || rl[r2] != ru[r2]) continue;
                        double sg = a0 == b0 ? 1 : -1, c, d, v = scr[rc[diff]] / a0;
                        if (!(fabs(a[diff] / b0 - v) <= 1e-9 * fabs(v)) ||
                            !mp_exact_diff(a[diff], sg * scr[rc[diff]], &c) || fabs(c) < 1e-12 ||
                            !mp_exact_diff(rl[r2], sg * rl[r], &d)) continue;
                        for (int q = rb[r2]; q < rb[r2 + 1]; q++) a[q] = q == diff ? c : 0;
                        rl[r2] = ru[r2] = d; ch = 1;
                        continue;
                    }
                    double lam = b0 / a0;   // row r2 = lam row r
                    if (!isfinite(lam) || lam == 0) continue;
                    double p = rl[r2] / lam, s = ru[r2] / lam;
                    if (lam < 0) { double t2 = p; p = s; s = t2; }
                    if (p > rl[r]) rl[r] = p;
                    if (s < ru[r]) ru[r] = s;
                    rdead[r2] = 1; ch = 1;
                    double sz = 1 + fmax(isinf(rl[r]) ? 0 : fabs(rl[r]), isinf(ru[r]) ? 0 : fabs(ru[r]));
                    if (rl[r] > ru[r] + 1e-6 * sz) bad = 1;
                    else if (rl[r] > ru[r]) rl[r] = ru[r];
                }
                for (int q = rb[r]; q < rb[r + 1]; q++) scr[rc[q]] = 0;
            }
            g = e;
        }
    }
    P->bad = bad; P->off = off; P->fixv = fv; P->cmap = malloc(sizeof(int) * n);
    int n2 = 0, m2 = 0, z2 = 0;
    for (int j = 0; j < n; j++) P->cmap[j] = cdead[j] ? -1 : n2++;
    P->n = n2;
    P->cost = malloc(sizeof(double) * (n2 + 1)); P->lo = malloc(sizeof(double) * (n2 + 1)); P->up = malloc(sizeof(double) * (n2 + 1)); P->isint = malloc(n2 + 1);
    for (int j = 0; j < n; j++) if (!cdead[j]) { int k = P->cmap[j]; P->cost[k] = cost[j]; P->lo[k] = l[j]; P->up[k] = u[j]; P->isint[k] = isint[j]; }
    P->rb = malloc(sizeof(int) * (m + 1)); P->rc = malloc(sizeof(int) * (nz + 1)); P->rv = malloc(sizeof(double) * (nz + 1));
    P->rlo = malloc(sizeof(double) * (m + 1)); P->rup = malloc(sizeof(double) * (m + 1));
    P->rb[0] = 0;
    for (int r = 0; r < m && !bad; r++) {
        if (rdead[r]) continue;
        int z0 = z2;
        for (int q = rb[r]; q < rb[r + 1]; q++) if (!cdead[rc[q]] && a[q] != 0) { P->rc[z2] = P->cmap[rc[q]]; P->rv[z2++] = a[q]; }
        if (z2 == z0) { double sz = 1e-6 * (1 + fmax(isinf(rl[r]) ? 0 : fabs(rl[r]), isinf(ru[r]) ? 0 : fabs(ru[r]))); P->bad |= rl[r] > sz || ru[r] < -sz; continue; }
        P->rlo[m2] = rl[r]; P->rup[m2] = ru[r]; P->rb[++m2] = z2;
    }
    P->m = m2;
    *work += w + nz + n;
    free(a); free(rl); free(ru); free(l); free(u); free(rdead); free(cdead); free(hold); free(cb); free(cq); free(er); free(scr); free(hs);
    free(pid); free(plive); free(gq); free(gst); free(gl); free(gct); free(pkind); free(gmn); free(gmx);
    return P;
}

static void mp_free(MpRed *P) {
    free(P->rb); free(P->rc); free(P->rv); free(P->rlo); free(P->rup); free(P->cost); free(P->lo); free(P->up); free(P->isint);
    free(P->cmap); free(P->fixv); free(P);
}

static void mp_post(const MpRed *P, int n, const double *x2, double *x) {   // a point of the reduced program back to the program's
    for (int j = 0; j < n; j++) x[j] = P->cmap[j] >= 0 ? x2[P->cmap[j]] : P->fixv[j];
}

// RENS's fixings: the integers integral at the LP's point fixed there with
// propagation in batches, a batch whose propagation fails halved, until `end`; the fixings kept, in order, as
// (variable, value) pairs in fix; returns their count
static int mt_rens(Mtree *T, int *fix, clock_t end) {
    Mt *L = T->L; int n = T->n, nc = 0, ns = 0, na = 0;
    int *cv = malloc(sizeof(int) * (n + 1)), *stk = malloc(sizeof(int) * 2 * (n + 1)), *acc = malloc(sizeof(int) * 6 * (n + 1));
    double *v0 = malloc(sizeof(double) * (n + 1));
    for (int j = 0; j < n; j++) {
        double v = mt_val(L, j);
        if (T->isint[j] && L->blo[j] < L->bup[j] && v >= INT32_MIN && v <= INT32_MAX && fabs(v - floor(v + 0.5)) < 1e-6) {
            v0[nc] = floor(v + 0.5); cv[nc++] = j;
        }
    }
    if (nc) { stk[0] = 0; stk[1] = nc; ns = 1; }
    while (ns && (!end || clock() < end)) {
        int a = stk[2 * ns - 2], b = stk[2 * ns - 1], good = 1, n0 = na; ns--;
        for (int k = a; k < b && good; k++) {
            int j = cv[k]; double r = v0[k];
            if (r < L->blo[j] - 1e-9 || r > L->bup[j] + 1e-9) { good = 0; break; }
            if (L->blo[j] == L->bup[j]) continue;
            L->blo[j] = L->bup[j] = r; mt_enq(T, j);
            for (int s = 0; s < 2; s++) { acc[3 * na] = j; acc[3 * na + 1] = s; acc[3 * na + 2] = (int)r; na++; }
        }
        if (good && mt_prop(T, 64 * (int64_t)(T->m + 1))) continue;
        na = n0;
        mt_load(T, acc, na);
        if (b - a > 1) { int h = (a + b) / 2; stk[2 * ns] = h; stk[2 * ns + 1] = b; ns++; stk[2 * ns] = a; stk[2 * ns + 1] = h; ns++; }
    }
    for (int t = 0; t < na; t += 2) { fix[t] = acc[3 * t]; fix[t + 1] = acc[3 * t + 2]; }
    free(cv); free(stk); free(acc); free(v0);
    return na / 2;
}

// the basis now kept for node id (its children's start), in slot id % bk of a store of 8192 bases, fewer when larger
// than 64 MB
static void mt_keep(Mtree *T, int64_t id) {
    Mt *L = T->L; int m = L->m;
    if (!T->bk) {
        int64_t k = ((int64_t)1 << 26) / (8 * (int64_t)m + 8);
        T->bk = (int)(k < 1 ? 1 : k < 8192 ? k : 8192);
        T->bh = malloc(sizeof(int32_t) * T->bk * m); T->bw = malloc(sizeof(float) * T->bk * m); T->bid = malloc(sizeof(int64_t) * T->bk);
        for (int s = 0; s < T->bk; s++) T->bid[s] = -1;
    }
    int s = (int)(id % T->bk);
    T->bid[s] = id;
    for (int r = 0; r < m; r++) { T->bh[(int64_t)s * m + r] = L->head[r]; T->bw[(int64_t)s * m + r] = (float)L->dse[r]; }
    if (!L->coff) L->work += 2 * (int64_t)m;
}

// the basis kept for node id, its LU afresh, when the store still holds it (else the basis now stays)
static int mt_basis(Mtree *T, int64_t id) {
    Mt *L = T->L; int m = L->m, s = T->bk ? (int)(id % T->bk) : 0;
    if (!T->bk || T->bid[s] != id) return 0;
    memcpy(L->head, T->bh + (int64_t)s * m, sizeof(int32_t) * m);
    for (int k = 0; k < L->n + m; k++) L->pos[k] = -1;
    for (int r = 0; r < m; r++) { L->pos[L->head[r]] = r; L->dse[r] = T->bw[(int64_t)s * m + r]; }
    L->work += L->n + 2 * (int64_t)m;
    return mt_factor(L) ? 1 : -1;
}

// reduced-cost fixing: an integer whose move by t steps off the bound b it holds in an LP of
// perturbed value zc (reduced costs dj; nb: the bounds held, NULL: the LP now) raises that value past the cutoff plus
// pe (the perturbation's most on any point) gets fewer steps, in lo, up; node: the LP's bounds follow and the rows queue
static void mt_rcf(Mtree *T, const double *dj, const double *nb, double zc, double pe, double *lo, double *up, int node) {
    Mt *L = T->L;
    double room = T->best - T->delta - zc + pe + 1e-6 * (1 + fabs(zc));
    if (!(room > 0 && room < INFINITY)) return;
    for (int j = 0; j < T->n; j++) {
        double d = dj[j], b = nb ? nb[j] : mt_nb(L, j);
        if (!T->isint[j] || fabs(d) <= 1e-7 || (!nb && L->pos[j] >= 0) || fabs(b) >= MT_BIG) continue;
        double t = ceil(room / fabs(d) - 1e-9) - 1;
        if (d > 0 ? b + t >= up[j] : b - t <= lo[j]) continue;
        if (d > 0) up[j] = b + t; else lo[j] = b - t;
        if (node) { L->lb[j] = lo[j]; L->ub[j] = up[j]; mt_enq(T, j); }
    }
    L->work += 2 * (int64_t)T->n;
}

// n variables of costs `cost` in [lo, up] (isint: integer), m rows rlo <= a x <= rup (CSR rb, rc, rv); the best
// known point (best its cost, +inf: none; x0 the point, read for the plunges' direction) given. Runs until wlim (>= 1) of
// counted work (entries read and written) or the process clock reaches end (0: no limit), or the tree is exhausted, or it has run past
// wpat of work (spat of CPU, when > 0; half of it while it holds no point) and twice the work (CPU) at which it found its last point, or its root's LP has
// run past that patience. delta: a point must be
// this much below the best. The root first takes up to `rounds` rounds of cuts (mt_cuts) until MT_STALL rounds in a row
// leave its LP's value where it was, in at most MT_CUTTIME of the time and the work; each round drops the cuts slack at
// the LP's point. Below a known best, the cuts are kept only when they close MT_CLOSE of the gap between the LP's value
// and it. With fix, the run stops at the root: its RENS fixings (mt_rens) to fix, their count to *nfix. On a program
// of packing structure (no row's lower side, no negative coefficient, every variable a 0-1 integer, no cost above 0)
// reduced costs fix integers (mt_rcf): the root LP's in the root's bounds whenever the best improves, a node's for its
// plunge; its root's LP is not cut at the patience, and a root that ends past it counts as a point then.
// Returns 2 exhausted (out[0] the best's cost, x the point; +inf: none), 1 a point found below the given best, 0 none;
// out[1..): nodes, pivots, the root's value (-inf when not solved), counted work, the counted work at the last point,
// the cuts kept. xlp (when given, 2n): the root LP's point, then its reduced costs.
#define MT_CUTTIME 0.1
#define MT_CLOSE 0.1
#define MT_STALL 10
typedef struct { int64_t work, patience; clock_t end; double seconds; } MtBudget;
// A missing subtree (including a strong-branch prune) must still be closed on
// the original rows. The first record gives the capacity and the root link.
typedef struct { int col, split, next[2]; } MtStep;

// Check the basis prices or a separating row over the unscaled integer box.
// Prices below 2^58, coefficients below 2^21, bounds below 2^12 and fewer
// than 2^31 terms leave room for the whole Lagrangian in a signed 128 bits.
static int mt_price(Mtree *T, int ray) {
    Mt *L = T->L;
    int n = T->n;
    int64_t unit = INT64_C(1) << 32;
    __int128 v = ray ? 0 : (1 - (__int128)T->best) * unit;
    __int128 *d = malloc(n * sizeof(*d));
    if (!d) return 0;
    for (int j = 0; j < n; j++) d[j] = ray ? 0 : (__int128)L->cost[j] * unit;
    for (int r = 0; r < T->m; r++) {
        double a = (ray ? ray * L->rho[r] : L->y[r]) * L->sc[r] * unit;
        int64_t y = fabs(a) < 0x1p58 ? (int64_t)a : 0;
        double b = y > 0 ? T->plo[r] : T->pup[r];
        if (!y || isinf(b)) continue;
        v += (__int128)b * y;
        for (int k = T->prb[r]; k < T->prb[r+1]; k++) d[T->prc[k]] -= (__int128)T->prv[k] * y;
    }
    for (int j = 0; j < n; j++) v += d[j] * (int64_t)(d[j] > 0 ? L->blo[j] : L->bup[j]);
    free(d);
    return v > 0;
}

static int mt_run(int n, int m, const int *rb, const int *rc, const double *rv, const double *rlo, const double *rup,
                  const double *cost, const double *lo, const double *up, const uint8_t *isint, double best, const double *x0,
                  double delta, int64_t wlim, int64_t wpat, clock_t end, double spat, int rounds, uint64_t seed, double *x, double *xlp,
                  double *out, int *fix, int *nfix, int flips, const MtBudget *extend, MtStep *tree) {
    clock_t c0 = clock(), cpt = c0;
    if (end && c0 >= end) { out[0] = best; return 0; }
    int64_t wpt = 0, first_work = 0;   // work at the tree's last point and at the first point saved before branching
    double *glo = malloc(sizeof(double) * n), *gup = malloc(sizeof(double) * n), pe = 0;   // the root's bounds; pe: mt_rcf's
    memcpy(glo, lo, sizeof(double) * n); memcpy(gup, up, sizeof(double) * n);
    for (int r = 0; r < m; r++) for (int q = rb[r]; q < rb[r + 1]; q++) pe = isinf(rlo[r]) && rv[q] >= 0 ? pe : INFINITY;
    for (int j = 0; j < n; j++) pe += isint[j] && lo[j] >= 0 && up[j] <= 1 && cost[j] <= 0 ? 2e-6 * (1 + fabs(cost[j])) : INFINITY;
    double *rdj = NULL, *rnb = NULL, rzc = 0;   // the root LP's reduced costs, bounds held and perturbed value
    Mtree *T = mt_new(n, m, rb, rc, rv, rlo, rup, cost, glo, gup, isint, best, x0, delta, wlim, seed), *T0 = T;   // T0: without cuts
    Mt *L = T->L;
    L->bfrt = flips;
    int check = !x, parent = 0;
    if (check) {
        // Replaying a bound needs no new incumbent. Use exact integer activities
        // and the strict integer cutoff. A quotient rounded to an integer endpoint
        // can only weaken propagation (floor for an upper bound, ceil for a lower).
        memcpy(T->prv, rv, rb[m] * sizeof(double));
        memcpy(T->plo, rlo, m * sizeof(double)); memcpy(T->pup, rup, m * sizeof(double));
        pe = INFINITY;
    }
    int ok = mt_load(T, NULL, 0);
    MtRows W = {0};
    W.b = calloc(1, sizeof(int));
    for (int r = 0; r < m; r++) mr_add(&W, rb[r + 1] - rb[r], rc + rb[r], rv + rb[r], rlo[r], rup[r]);
    double z0 = -INFINITY, zr = -INFINITY, first = INFINITY;
    clock_t cend = end ? c0 + (clock_t)(MT_CUTTIME * (end - c0)) : 0;
    int64_t wend = (int64_t)(MT_CUTTIME * wlim);   // below one unit: no cuts
    int *map = NULL, flat = 0;
    for (int round = 0; ok && rounds && (!cend || clock() < cend); round++) {
        double z;
        if (mt_lp(T, cend, &z) || L->loose || z - T->margin - L->residual >= T->best - T->delta) break;
        // A cut can replace the entire tree. Save the first feasible point outside it before continuing.
        if (isinf(best) && isinf(first)) {
            first = mt_round(T, m, rb, rc, rv, rlo, rup, x);
            first_work = L->work;
        }
        if (round == 0) z0 = z;
        else flat = z > zr + 1e-6 * (1 + fabs(zr)) ? 0 : flat + 1;
        int more = round < rounds && flat < MT_STALL && (!cend || clock() < cend) && L->work < wend;
        zr = z;
        int mo = W.m, nd = 0;
        map = realloc(map, sizeof(int) * mo);
        for (int i = 0; i < mo; i++) {
            int drop = i >= m && L->pos[n + i] >= 0 && L->xb[L->pos[n + i]] > L->lb[n + i] + 1e-6;
            map[i] = drop ? -1 : i - nd; nd += drop;
        }
        int ncu = more ? mt_cuts(T, &W, m) : 0;
        if (!ncu && !nd) break;
        mr_keep(&W, map, mo);
        Mtree *T2 = mt_new(n, W.m, W.b, W.c, W.v, W.lo, W.up, cost, glo, gup, isint, T->best, x0, delta, wlim, seed);
        Mt *L2 = T2->L;   // the last basis less the dropped cuts' logicals, the new cuts' logicals basic
        L2->bfrt = L->bfrt;
        int p2 = 0;
        for (int k = 0; k < n + W.m; k++) L2->pos[k] = -1;
        memcpy(L2->st, L->st, n);
        for (int i = 0; i < mo; i++) if (map[i] >= 0) L2->st[n + map[i]] = L->st[n + i];
        for (int p = 0; p < mo; p++) {
            int k = L->head[p];
            if (k >= n) { if (map[k - n] < 0) continue; k = n + map[k - n]; }
            L2->head[p2] = k; L2->pos[k] = p2; L2->dse[p2++] = L->dse[p];
        }
        for (int r = mo - nd; r < W.m; r++) { L2->head[p2] = n + r; L2->pos[n + r] = p2; L2->dse[p2++] = 1; }
        L2->work = L->work; L2->piv = L->piv;
        if (!mt_factor(L2)) mt_slack(L2);
        if (T != T0) mt_del(T);
        T = T2; L = L2;
        ok = mt_load(T, NULL, 0);
        if (!more) break;
    }
    free(map);
    if (T != T0 && !isinf(T->best) && zr - z0 < MT_CLOSE * (T->best - z0)) {   // the cuts closed too little of the gap: back to the rows
        T0->L->work = L->work; T0->L->piv = L->piv;
        mt_del(T); T = T0; L = T->L;
        W.m = m;
        ok = mt_load(T, NULL, 0);
    }
    if (T != T0) mt_del(T0);
    int ncut = W.m - m;
    int *path = NULL, np = 0, pcap = 0, found = 0, done = 0, lost = 0;
    double rootz = -INFINITY, z = 0, pz = 0;
    int bj = -1, bside = 0; double bdist = 0;   // the branching that made the node now (pseudocosts)
    int root = 1, M = T->m, N = n + M;
    int *cj = malloc(sizeof(int) * n); double *cx = malloc(sizeof(double) * n), *cs = malloc(sizeof(double) * n);
    MtBasis basis = mt_basis_new(n, M);
    MtSave S = {basis.head, malloc(sizeof(int32_t) * N), basis.st, malloc(sizeof(double) * M), malloc(sizeof(double) * N), basis.dse};
    for (;;) {
        clock_t now = clock();
        if ((end && now >= end) || L->work > wlim) break;
        double pf = found ? 1.0 : 0.5;
        if (!root && ((spat > 0 && now - c0 > 2 * (cpt - c0) && now - c0 > (clock_t)(pf * spat * CLOCKS_PER_SEC)) || (wpat && L->work > 2 * wpt && L->work > (int64_t)(pf * wpat)))) break;
        int64_t wl = L->wlim;
        clock_t rend = c0 + (clock_t)(spat * CLOCKS_PER_SEC), lend = root && spat > 0 && isinf(pe) && (!end || rend < end) ? rend : end;
        if (root && wpat && isinf(pe) && (!wl || wpat < wl)) L->wlim = wpat;
        int id = check && tree && (!np || parent) ? tree[parent].next[bside] : 0;
        int st = ok ? mt_lp(T, lend, &z) : 2;
        L->wlim = wl;
        lost |= st == -1;
        if (root) {
            root = 0;
            if (st == 0 && extend) {   // continue the solved probe without resetting its clocks or basis
                L->wlim = wlim = extend->work; wpat = extend->patience;
                end = extend->end; spat = extend->seconds;
            }
            if (st == 0) { rootz = z; if (xlp) for (int j = 0; j < n; j++) { xlp[j] = mt_val(L, j); xlp[n + j] = L->dj[j]; } }
            if (!isinf(pe) && spat > 0 && clock() - c0 > (clock_t)(spat * CLOCKS_PER_SEC)) cpt = clock();   // a root past the patience: as long again
            if (st == 0 && !L->loose && !isinf(pe) && !fix) {
                rdj = malloc(sizeof(double) * n); rnb = malloc(sizeof(double) * n);
                for (int j = 0; j < n; j++) { rdj[j] = L->dj[j]; rnb[j] = mt_nb(L, j); rzc += L->c[j] * mt_val(L, j); }
                rzc -= L->residual;
                mt_rcf(T, rdj, rnb, rzc, pe, glo, gup, 0);
            }
            if (fix) {
                if (st == 0 && !L->loose) {
                    if (isinf(best) && isinf(first)) {
                        first = mt_round(T, m, rb, rc, rv, rlo, rup, x);
                        first_work = L->work;
                    }
                    *nfix = mt_rens(T, fix, end);
                }
                break;
            }
        }
        if (st == 1) break;
        T->nodes++;
        if (st == 0 && bj >= 0 && bdist > 0) { T->pcs[2 * bj + bside] += (z - pz) / bdist; T->pcn[2 * bj + bside]++; }
        int branch = -1, force = -1; double bx = 0;
        double lower = L->loose ? -INFINITY : z - T->margin - L->residual;
        if (check) {
            if (st == 2 && ok && !mt_price(T, 1) && !mt_price(T, -1)) break;
            if (!st) lower = mt_price(T, 0) ? best : -INFINITY;
        }
        if (st == 0 && lower < T->best - T->delta) {
            double ps[2] = {0, 0}, pn[2] = {0, 0};
            for (int j = 0; j < n; j++) for (int d = 0; d < 2; d++) if (T->pcn[2 * j + d] > 0) { ps[d] += T->pcs[2 * j + d] / T->pcn[2 * j + d]; pn[d]++; }
            double avg[2] = {pn[0] ? ps[0] / pn[0] : 1, pn[1] ? ps[1] / pn[1] : 1};
            int nc = 0;
            for (int j = 0; j < n; j++) {
                if (!isint[j]) continue;
                double v = mt_val(L, j), f = v - floor(v);
                if (f < 1e-6 || f > 1 - 1e-6) continue;
                double dn = T->pcn[2 * j] ? T->pcs[2 * j] / T->pcn[2 * j] : avg[0], upc = T->pcn[2 * j + 1] ? T->pcs[2 * j + 1] / T->pcn[2 * j + 1] : avg[1];
                cj[nc] = j; cx[nc] = v; cs[nc++] = fmax(f * dn, 1e-6) * fmax((1 - f) * upc, 1e-6);
            }
            L->work += 4 * (int64_t)n;
            if (!check && !L->loose && mt_point(T, m, rb, rc, rv, rlo, rup)) { found = 1; cpt = clock(); wpt = L->work; if (rdj) mt_rcf(T, rdj, rnb, rzc, pe, glo, gup, 0); }
            if (!L->loose && !isinf(pe)) { double zc = 0; for (int j = 0; j < n; j++) zc += L->c[j] * mt_val(L, j); mt_rcf(T, L->dj, NULL, zc - L->residual, pe, L->blo, L->bup, 1); }
            lost |= !nc && lower < T->best - T->delta;   // the rounded point must close the gap
            int k = -2;
            // Reuse the split unless it no longer separates the original LP point.
            if (id) for (int a = 0; a < nc; a++) if (cj[a] == tree[id].col && floor(cx[a]) == tree[id].split) k = a;
            if (k < 0) id = 0;
            if (k < 0 && nc && !L->loose && lower < T->best - T->delta && !isinf(T->best) && !x0) k = mt_rel(T, &S, nc, cj, cx, cs, z, end, &force);
            if (check) { if (!nc) break; force = -1; if (k < 0) k = -2; }
            if (nc && k == -2) { k = mt_estimate(nc, cs); force = -1; }
            if (k >= 0) { branch = cj[k]; bx = cx[k]; }
        }
        if (branch >= 0) {   // the plunge's child now, the other to the heap (unless strong branching found it empty)
            double fl = floor(bx);
            if (check && !(L->blo[branch] <= fl && fl < L->bup[branch])) break;
            if (fl < INT32_MIN || fl >= INT32_MAX) break;   // path triples cannot represent these branch bounds
            if (tree && !check && T->nodes < tree[0].col) {
                id = (int)T->nodes;
                tree[parent].next[bside] = id;
                tree[id] = (MtStep){branch, (int)fl, {0, 0}};
            }
            parent = id;
            int up1 = force >= 0 ? force : !check && !isinf(T->best) ? T->inc[branch] > fl + 0.5 : bx - fl >= 0.5;
            if (np + 1 > pcap) { pcap = 2 * pcap + 16; path = realloc(path, sizeof(int) * 3 * pcap); }
            if (force < 0) {
                MtNode o = {lower, np + 1, {.path = malloc(sizeof(int) * 3 * (np + 1))}, tree ? id : T->nodes};
                if (x0) mt_keep(T, T->nodes);
                memcpy(o.path, path, sizeof(int) * 3 * np);
                o.path[3 * np] = branch; o.path[3 * np + 1] = up1; o.path[3 * np + 2] = (int)(up1 ? fl : fl + 1);
                mh_push(T, o);
            }
            path[3 * np] = branch; path[3 * np + 1] = !up1; path[3 * np + 2] = (int)(up1 ? fl + 1 : fl);
            np++;
            bj = branch; bside = up1; bdist = up1 ? fl + 1 - bx : bx - fl; pz = z;
            if (up1) L->blo[branch] = fl + 1; else L->bup[branch] = fl;
            mt_enq(T, branch);
            ok = mt_prop(T, 64 * (int64_t)(M + 1));
            continue;
        }
        if (!mh_ready(T, T->best - T->delta)) { done = !lost; break; }
        MtNode o = mh_pop(T);
        if (o.np > pcap) { pcap = o.np; path = realloc(path, sizeof(int) * 3 * pcap); }
        memcpy(path, o.path, sizeof(int) * 3 * o.np); np = o.np; free(o.path);
        int j = path[3 * (np - 1)], side = path[3 * (np - 1) + 1];
        bj = j; bside = !side; pz = o.bound;
        if (tree) parent = (int)o.id;
        ok = mt_load(T, path, np);
        if (ok && x0 && mt_basis(T, o.id) < 0) mt_slack(T->L);
        bdist = 0;
    }
    out[0] = T->best; out[1] = (double)T->nodes; out[2] = (double)L->piv; out[3] = rootz; out[4] = (double)L->work; out[5] = (double)wpt; out[6] = ncut;
    if (first < T->best) { out[0] = first; out[5] = (double)first_work; found = 1; done = 0; }
    else if (x && !isinf(T->best)) memcpy(x, T->inc, sizeof(double) * n);
    free(path); mt_del(T);
    free(glo); free(gup); free(rdj); free(rnb);
    free(cj); free(cx); free(cs); mt_basis_free(&basis); free(S.pos); free(S.xb); free(S.dj);
    free(W.b); free(W.c); free(W.v); free(W.lo); free(W.up);
    return done ? 2 : found;
}

// uhps_mipt's program presolved (mp_presolve), run (mt_run) and its points carried back. With rens no proof follows:
// the root of the reduced program gives RENS's fixings, then the program under all of them, presolved, is searched
// (mp_solve) below the best, and under half of them each time it is searched through
static int mp_solve(int n, int m, const int *rb, const int *rc, const double *rv, const double *rlo, const double *rup,
                    const double *cost, const double *lo, const double *up, const uint8_t *isint, double best, const double *x0,
                    double delta, int64_t wlim, int64_t wpat, clock_t end, double spat, int rounds, int rens, uint64_t seed,
                    double *x, double *xlp, double *out, int flips, MtBudget *extend, MtStep *tree) {
    clock_t c0 = clock();
    for (int k = 1; k < 7; k++) out[k] = 0;
    out[0] = best; out[3] = -INFINITY;
    if (end && c0 >= end) return 0;
    int64_t pw = 0;
    MpRed *P = mp_presolve(n, m, rb, rc, rv, rlo, rup, cost, lo, up, isint, wlim, end, &pw);
    int n2 = P->n, m2 = P->m, st = 2;
    double b2 = best - P->off;
    int64_t wl = wlim - pw;   // what the presolve left of the work
    if (extend) extend->work -= pw;
    if (P->bad || n2 == 0) {   // no point, or every column fixed
        double v = 0;
        for (int j = 0; j < n; j++) v += cost[j] * P->fixv[j];
        if (!P->bad && v < best - 1e-9) { memcpy(x, P->fixv, sizeof(double) * n); out[0] = v; }
    } else if (wl < 1 || (end && clock() >= end)) st = 0;
    else if (m2 == 0) {   // free columns left alone: the program as given, in what the presolve left
        st = mt_run(n, m, rb, rc, rv, rlo, rup, cost, lo, up, isint, best, x0, delta, wl, wpat, end, spat, rounds, seed, x, xlp, out, NULL, NULL, flips, extend, tree);
        out[4] += (double)pw; out[5] += out[0] < best ? (double)pw : 0;
        mp_free(P);
        return st;
    } else {
        double *x02 = NULL, *x2 = malloc(sizeof(double) * n2), *xl2 = malloc(sizeof(double) * 2 * n2);
        for (int j = 0; j < n2; j++) xl2[j] = NAN;
        if (x0) { x02 = malloc(sizeof(double) * n2); for (int j = 0; j < n; j++) if (P->cmap[j] >= 0) x02[P->cmap[j]] = x0[j]; }
        if (!rens) st = mt_run(n2, m2, P->rb, P->rc, P->rv, P->rlo, P->rup, P->cost, P->lo, P->up, P->isint, b2, x02, delta, wl, wpat, end, spat,
                               rounds, seed, x2, xl2, out, NULL, NULL, flips, extend, tree);
        else {
            int *fix = malloc(sizeof(int) * 2 * n2), nf = 0;
            // Keep the fixing LP's point in x (n2 <= n), separate from the children's cutoff and guide.
            mt_run(n2, m2, P->rb, P->rc, P->rv, P->rlo, P->rup, P->cost, P->lo, P->up, P->isint, b2, x02, delta, wl, 0, end, 0, rounds, seed,
                   x, xl2, out, fix, &nf, flips, NULL, NULL);
            double saved = out[0], when = out[5];
            out[0] = b2; out[5] = 0; st = 0;
            double *bl = malloc(sizeof(double) * n2), *bu = malloc(sizeof(double) * n2), o[7];
            for (int k = nf;; k /= 2) {
                int64_t used = (int64_t)out[4];
                if ((end && clock() >= end) || (wl && used >= wl)) break;
                memcpy(bl, P->lo, sizeof(double) * n2); memcpy(bu, P->up, sizeof(double) * n2);
                for (int t = 0; t < k; t++) bl[fix[2 * t]] = bu[fix[2 * t]] = fix[2 * t + 1];
                // With no point, time the first restricted search from its start. The fixing LP already
                // counts against end. Later searches share the patience (halved while still infeasible).
                double el = k && k == nf && isinf(out[0]) ? 0 : (double)(clock() - c0) / CLOCKS_PER_SEC;
                if (spat > 0 && 2 * el >= spat) break;
                int s3 = mp_solve(n2, m2, P->rb, P->rc, P->rv, P->rlo, P->rup, P->cost, bl, bu, P->isint, out[0], x02, delta, wl - used,
                                  wpat ? (wpat > 2 * used ? wpat - 2 * used : 1) : 0, end,
                                  spat > 0 ? spat - 2 * el : 0, rounds, 0, seed, x2, NULL, o, flips, NULL, NULL);
                out[1] += o[1]; out[2] += o[2]; out[4] += o[4];
                if (o[0] < out[0]) { out[0] = o[0]; out[5] = (double)used + o[5]; st = 1; memcpy(x02 ? x02 : (x02 = malloc(sizeof(double) * n2)), x2, sizeof(double) * n2); }
                if (s3 < 2 || k == 0) break;
            }
            if (saved < out[0]) { out[0] = saved; out[5] = when; st = 1; memcpy(x2, x, sizeof(double) * n2); }
            else if (st) memcpy(x2, x02, sizeof(double) * n2);
            free(fix); free(bl); free(bu);
        }
        out[3] += P->off;
        if (out[0] < b2) {
            mp_post(P, n, x2, x);
            double v = 0;
            for (int j = 0; j < n; j++) v += cost[j] * x[j];
            out[0] = v;
        } else out[0] = best;
        if (xlp && !isnan(xl2[0])) { mp_post(P, n, xl2, xlp); for (int j = 0; j < n; j++) xlp[n + j] = P->cmap[j] >= 0 ? xl2[n2 + P->cmap[j]] : INFINITY; }
        if (tree && st == 2) {
            for (int j = 0; j < n; j++) if (P->cmap[j] >= 0) x2[P->cmap[j]] = j;
            for (int k = 1; k < tree[0].col && k <= out[1]; k++) tree[k].col = (int)x2[tree[k].col];
        }
        free(x02); free(x2); free(xl2);
    }
    out[4] += (double)pw; out[5] += out[0] < best ? (double)pw : 0;
    mp_free(P);
    return st;
}

// n variables of costs `cost` in [lo, up] (isint: integer), m rows rlo <= a x <= rup (CSR rb, rc, rv), searched by
// mp_solve: presolved, then the LP tree (mt_run); rens: RENS's neighbourhood of the root LP's point alone (no proof).
// extend, if present, gives the total work, patience, deadline and CPU patience after the root solves.
// Returns and out as mt_run's.
int uhps_mipt(int n, int m, const int *rb, const int *rc, const double *rv, const double *rlo, const double *rup,
             const double *cost, const double *lo, const double *up, const uint8_t *isint, double best, const double *x0,
             double delta, int64_t wlim, int64_t wpat, double deadline, double spat, int rounds, int rens, uint64_t seed, double *x, double *xlp, double *out,
             int flips, const double *extend, MtStep *tree) {
    if (wlim < 1) abort();   // a work limit is a positive count (the caller skips a search left less than a unit)
    clock_t end = deadline > 0 ? (clock_t)ceil(deadline * CLOCKS_PER_SEC) : 0;
    if (delta == 1)
        return mt_run(n, m, rb, rc, rv, rlo, rup, cost, lo, up, isint, best, NULL, 1, wlim, 0, end,
                      0, 0, seed, NULL, NULL, out, NULL, NULL, flips, NULL, tree);
    MtBudget limits;
    if (extend) limits = (MtBudget){(int64_t)extend[0], (int64_t)extend[1], (clock_t)ceil(extend[2] * CLOCKS_PER_SEC), extend[3]};
    return mp_solve(n, m, rb, rc, rv, rlo, rup, cost, lo, up, isint, best, x0, delta, wlim, wpat, end, spat, rounds, rens, seed, x, xlp, out, flips,
                    extend ? &limits : NULL, tree);
}
