// The presolve of an integer program (uhps_mipt's, mipt.c): lpp_presolve() reduces the rows lo <= a x <= hi and the
// bounds, lpp_post() carries a point of the reduced program back. The row activity ranges (rr_*) also serve the LP
// tree's node propagation (mipt.c's mt_prop).
#include "common.c"

// A row's activity range over the terms summed so far, in the row's order: mn and mx the sums of the terms' least and
// greatest ends where finite, nmn and nmx the terms whose least or greatest end is infinite, imn and imx the last of each.
typedef struct { double mn, mx; int nmn, nmx, imn, imx; } RowRange;
#define ROW_RANGE {0, 0, 0, 0, -1, -1}

static inline void rr_term(RowRange *s, int j, double c, double l, double u) {   // the term c x_j, x_j in [l, u]
    double lo = c > 0 ? l : u, hi = c > 0 ? u : l;
    if (isinf(lo)) { s->nmn++; s->imn = j; } else s->mn += c * lo;
    if (isinf(hi)) { s->nmx++; s->imx = j; } else s->mx += c * hi;
}

// a clique group's free members' terms, their least *gmn and greatest *gmx: exactly one member at 1 when `one`, else at
// most one (*gmn and *gmx widened to 0)
static inline void rr_group(RowRange *s, double *gmn, double *gmx, int one) {
    if (!one) { *gmn = fmin(*gmn, 0); *gmx = fmax(*gmx, 0); }
    s->mn += *gmn; s->mx += *gmx;
}

static inline int rr_empty(const RowRange *s, double rl, double ru, double tol) {   // the range misses [rl, ru] by tol
    return (!s->nmn && s->mn > ru + tol) || (!s->nmx && s->mx < rl - tol);
}

// a free member at 1 of the group of range [gmn, gmx] makes the group's activity its term c: the row then misses a side
static inline int rr_member_breaks(const RowRange *s, double gmn, double gmx, double c, double rl, double ru, double tol) {
    return (!isinf(ru) && !s->nmn && s->mn - gmn + c > ru + tol) || (!isinf(rl) && !s->nmx && s->mx - gmx + c < rl - tol);
}

// x_j's bound from c x_j <= ru less the other terms' least (lo: the least end j's term was summed at), NAN when that least
// is unbounded or ru infinite; rr_lower: from c x_j >= rl less the others' greatest (hi: j's greatest end)
static inline double rr_upper(const RowRange *s, int j, double c, double lo, double ru) {
    if (isinf(ru) || !(s->nmn == 0 || (s->nmn == 1 && s->imn == j))) return NAN;
    return (ru - (isinf(lo) ? s->mn : s->mn - c * lo)) / c;
}
static inline double rr_lower(const RowRange *s, int j, double c, double hi, double rl) {
    if (isinf(rl) || !(s->nmx == 0 || (s->nmx == 1 && s->imx == j))) return NAN;
    return (rl - (isinf(hi) ? s->mx : s->mx - c * hi)) / c;
}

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
} LppRed;

#define LPP_PASSES 32

// bound side of j (1 upper) to v: integers rounded; a continuous bound from activities (exact 0) only when it moves by
// 1e-3 of itself; 0 when the bounds cross
static int lpp_bound(double *l, double *u, int j, int integ, int side, double v, int exact, int *ch) {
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

static inline uint64_t lpp_mix(uint64_t h) { h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL; return h ^ (h >> 33); }
static int lpp_cmp(const void *a, const void *b) { uint64_t x = ((const uint64_t *)a)[0], y = ((const uint64_t *)b)[0]; return x < y ? -1 : x > y; }

// Compare exact cross products, including the low bits recovered by fma.
// Nonzero coefficients here have magnitude >= 1e-12, so the tails cannot underflow.
static int lpp_parallel(double a, double a0, double b, double b0) {
    if (a0 == b0) return a == b;
    if (a0 == -b0) return a == -b;
    double p = a * b0;
    return isfinite(p) && p == b * a0 && fma(a, b0, -p) == fma(b, a0, -p);
}

// FastTwoSum with the larger magnitude first: the subtraction has no tail.
static int lpp_exact_diff(double a, double b, double *d) {
    *d = a - b;
    return isfinite(*d) && (fabs(a) >= fabs(b) ? a - *d == b : b + *d == a);
}

// A large integer row needs the full products, including when fixed columns
// move to its sides. Fewer than 2^31 terms below 2^94 leave room for both gaps.
// Return -1 for infeasible, 1 for redundant, 0 for a row that must stay.
static int lpp_wide(int first, int end, const int *rc, double *a, double *rl, double *ru, double *l, double *u,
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

static LppRed *lpp_presolve(int n, int m, const int *rb, const int *rc, const double *rv, const double *rlo, const double *rup,
                          const double *cost, const double *lo, const double *up, const uint8_t *isint, int64_t wlim, double end,
                          int64_t *work) {
    LppRed *P = calloc(1, sizeof(LppRed));
    int nz = rb[m], ch = 1, bad = 0;
    int64_t w = 0;
    double *a = malloc(sizeof(double) * (nz + 1)), *rl = malloc(sizeof(double) * (m + 1)), *ru = malloc(sizeof(double) * (m + 1));
    double *l = malloc(sizeof(double) * n), *u = malloc(sizeof(double) * n), *fv = calloc(n, sizeof(double)), off = 0;
    uint8_t *rdead = calloc(m + 1, 1), *cdead = calloc(n, 1), *hold = calloc(n, 1);
    int *cb = malloc(sizeof(int) * (n + 1)), *cq = malloc(sizeof(int) * (nz + 1)), *cr = malloc(sizeof(int) * (nz + 1));   // the columns' entries: their places in the rows, their rows
    memcpy(a, rv, sizeof(double) * nz); memcpy(rl, rlo, sizeof(double) * m); memcpy(ru, rup, sizeof(double) * m);
    for (int j = 0; j < n; j++) {
        l[j] = lo[j]; u[j] = up[j];
        if (isint[j]) { if (!isinf(l[j])) l[j] = ceil(l[j] - 1e-6); if (!isinf(u[j])) u[j] = floor(u[j] + 1e-6); }
        bad |= l[j] > u[j] + 1e-6 * (1 + fabs(l[j]));
    }
    for (int q = 0; q < nz; q++) if (fabs(a[q]) < 1e-12) a[q] = 0;
    csr_transpose(m, n, rb, rc, NULL, cb, cr, NULL, cq, NULL);
    double *scr = calloc(n, sizeof(double));
    uint64_t (*hs)[2] = malloc(sizeof(uint64_t) * 2 * (m + 1));
    // clique groups: pid[j] the first row that holds binary j in an exactly-one (kind 2) or at-most-one (kind 1) row of
    // binaries with unit coefficients, plive its member count; gq[q] the group of entry q in the row now (-1: none)
    int *pid = malloc(sizeof(int) * n), *plive = calloc(m + 1, sizeof(int)), *gq = malloc(sizeof(int) * (nz + 1)), *gst = calloc(m + 1, sizeof(int));
    int *gl = malloc(sizeof(int) * (m + 1)), *gct = malloc(sizeof(int) * (m + 1)), gs = 0;
    uint8_t *pkind = calloc(m + 1, 1);
    double *gmn = malloc(sizeof(double) * (m + 1)), *gmx = malloc(sizeof(double) * (m + 1));
    int dups = 0;
    for (int pass = 0; pass < LPP_PASSES && ch && !bad && w + nz + n <= wlim && (!end || cpu_now() <= end); pass++) {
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
            RowRange rr = ROW_RANGE;
            double al = 0, amax = 0; int k = 0, jl = -1, ng = 0;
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
                rr_term(&rr, j, c, l[j], u[j]);
            }
            for (int t = 0; t < ng; t++) {   // a group's activity: one member at 1 (exactly-one, all members here) or none
                int p = gl[t];
                rr_group(&rr, gmn + p, gmx + p, pkind[p] == 2 && gct[p] >= plive[p]);
            }
            double mn = rr.mn, mx = rr.mx; int nmn = rr.nmn, nmx = rr.nmx;
            w += rb[r + 1] - rb[r];
            if (magnitude >= 0x1p52) {
                int status = lpp_wide(rb[r], rb[r + 1], rc, a, rl + r, ru + r, l, u, isint, cdead, &ch);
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
            if (rr_empty(&rr, rl[r], ru[r], tI)) { bad = 1; break; }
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
                bad = !lpp_bound(l, u, jl, isint[jl], 0, al > 0 ? p : s, 1, &ch) || !lpp_bound(l, u, jl, isint[jl], 1, al > 0 ? s : p, 1, &ch);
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
                        if (rr_member_breaks(&rr, gmn[gq[q]], gmx[gq[q]], c, rl[r], ru[r], tI)) bad = !lpp_bound(l, u, j, 1, 1, 0, 1, &ch);
                        continue;
                    }
                    double lo_ = c > 0 ? l[j] : u[j], hi_ = c > 0 ? u[j] : l[j];   // the sides' bounds (lpp_bound leaves a NAN)
                    bad = !lpp_bound(l, u, j, isint[j], c > 0, rr_upper(&rr, j, c, lo_, ru[r]), 0, &ch);
                    if (!bad) bad = !lpp_bound(l, u, j, isint[j], c < 0, rr_lower(&rr, j, c, hi_, rl[r]), 0, &ch);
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
                    int q = cq[t], r = cr[t];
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
            for (int t = cb[j]; t < cb[j + 1]; t++) { int q = cq[t], r = cr[t]; rl[r] -= a[q] * v; ru[r] -= a[q] * v; }
        }
        if (ch || bad || P->wide || dups == 2) continue;
        dups++;   // parallel rows: hashed by their columns and coefficients over the first's, compared, merged
        int nh = 0;
        for (int r = 0; r < m; r++) {
            if (rdead[r]) continue;
            double a0 = 0; uint64_t h = 0; int j0 = n;
            for (int q = rb[r]; q < rb[r + 1]; q++) if (!cdead[rc[q]] && a[q] != 0 && rc[q] < j0) { j0 = rc[q]; a0 = a[q]; }
            for (int q = rb[r]; q < rb[r + 1]; q++) if (!cdead[rc[q]] && a[q] != 0) h += lpp_mix((uint64_t)rc[q] * 0x9e3779b97f4a7c15ULL + (uint64_t)llround(fmax(-1e15, fmin(1e15, a[q] / a0 * 1e6))));
            hs[nh][0] = h; hs[nh][1] = (uint64_t)r; nh++;
            w += 2 * (int64_t)(rb[r + 1] - rb[r]);
        }
        qsort(hs, nh, sizeof(uint64_t) * 2, lpp_cmp);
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
                        if (!cdead[rc[q]] && a[q] != 0 && !lpp_parallel(scr[rc[q]], a0, a[q], b0)) {
                            if (diff >= 0 || !scr[rc[q]]) { diff = -2; break; }
                            diff = q;
                        }
                    if (diff != -1) {
                        // Scaling can hide the only difference between two equalities from the LP.
                        // Subtract them exactly to expose a singleton for the next pass.
                        if (diff < 0 || fabs(a0) != fabs(b0) || rl[r] != ru[r] || rl[r2] != ru[r2]) continue;
                        double sg = a0 == b0 ? 1 : -1, c, d, v = scr[rc[diff]] / a0;
                        if (!(fabs(a[diff] / b0 - v) <= 1e-9 * fabs(v)) ||
                            !lpp_exact_diff(a[diff], sg * scr[rc[diff]], &c) || fabs(c) < 1e-12 ||
                            !lpp_exact_diff(rl[r2], sg * rl[r], &d)) continue;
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
    free(a); free(rl); free(ru); free(l); free(u); free(rdead); free(cdead); free(hold); free(cb); free(cq); free(cr); free(scr); free(hs);
    free(pid); free(plive); free(gq); free(gst); free(gl); free(gct); free(pkind); free(gmn); free(gmx);
    return P;
}

static void lpp_free(LppRed *P) {
    free(P->rb); free(P->rc); free(P->rv); free(P->rlo); free(P->rup); free(P->cost); free(P->lo); free(P->up); free(P->isint);
    free(P->cmap); free(P->fixv); free(P);
}

static void lpp_post(const LppRed *P, int n, const double *x2, double *x) {   // a point of the reduced program back to the program's
    for (int j = 0; j < n; j++) x[j] = P->cmap[j] >= 0 ? x2[P->cmap[j]] : P->fixv[j];
}
