#ifndef UHPS_BASIS_H
#define UHPS_BASIS_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

// Sparse LU shared by the simplex solvers. Step t pivots row prow[t] at basis position pcol[t].
// Each subsequent pivot appends one eta column until the next factorization.
enum { BASIS_REFAC = 64 };
typedef struct {
    int32_t *prow, *pcol, *Lp, *Up, *Li, *Ui;
    double *Lx, *Ux, *Ud, *wb;
    int64_t lcap, ucap, xcap;
    int neta;
    int32_t er[BASIS_REFAC], *ei;
    int64_t es[BASIS_REFAC + 1];
    double ea[BASIS_REFAC], *ex;
} SparseBasis;

// The LP owns a zero-initialized basis with room for m rows, including any cuts.
static void basis_init(SparseBasis *B, int m) {
    B->prow = malloc(sizeof(int32_t) * m); B->pcol = malloc(sizeof(int32_t) * m);
    B->Lp = malloc(sizeof(int32_t) * (m + 1)); B->Up = malloc(sizeof(int32_t) * (m + 1));
    B->Ud = malloc(sizeof(double) * m); B->wb = malloc(sizeof(double) * m);
}

static void basis_free(SparseBasis *B) {
    free(B->prow); free(B->pcol); free(B->Lp); free(B->Up); free(B->Ud); free(B->wb);
    free(B->Li); free(B->Lx); free(B->Ui); free(B->Ux); free(B->ei); free(B->ex);
}

static void basis_reserve(int32_t **index, double **value, int64_t *cap, int64_t need) {
    if (need <= *cap) return;
    *cap = 2 * need;
    *index = realloc(*index, sizeof(int32_t) * *cap);
    *value = realloc(*value, sizeof(double) * *cap);
}

// Solve B z = a, clearing the row vector a. Return the work charged for the solve.
static int64_t basis_ftran(const SparseBasis *B, int m, double *a, double *z) {
    double *w = B->wb; int64_t ops = 0;
    for (int t = 0; t < m; t++) {
        int p = B->prow[t]; double v = a[p];
        a[p] = 0; w[t] = v;
        if (v == 0) continue;
        for (int32_t e = B->Lp[t]; e < B->Lp[t + 1]; e++) a[B->Li[e]] -= B->Lx[e] * v;
        ops += B->Lp[t + 1] - B->Lp[t];
    }
    for (int t = m - 1; t >= 0; t--) {
        double v = w[t];
        if (v != 0) {
            v /= B->Ud[t];
            for (int32_t e = B->Up[t]; e < B->Up[t + 1]; e++) w[B->Ui[e]] -= B->Ux[e] * v;
            ops += B->Up[t + 1] - B->Up[t];
        }
        z[B->pcol[t]] = v;
    }
    for (int k = 0; k < B->neta; k++) {
        int r = B->er[k]; double v = z[r];
        if (v == 0) continue;
        v /= B->ea[k]; z[r] = v;
        for (int64_t e = B->es[k]; e < B->es[k + 1]; e++) z[B->ei[e]] -= B->ex[e] * v;
        ops += B->es[k + 1] - B->es[k];
    }
    return 3 * (int64_t)m + ops;
}

// Solve B^T y = e, overwriting e in basis order. Apply the eta columns in reverse.
static int64_t basis_btran(const SparseBasis *B, int m, double *e, double *y) {
    double *g = B->wb;
    for (int k = B->neta - 1; k >= 0; k--) {
        int r = B->er[k]; double s = e[r];
        for (int64_t q = B->es[k]; q < B->es[k + 1]; q++) s -= B->ex[q] * e[B->ei[q]];
        e[r] = s / B->ea[k];
    }
    for (int t = 0; t < m; t++) {
        double s = e[B->pcol[t]];
        for (int32_t q = B->Up[t]; q < B->Up[t + 1]; q++) s -= B->Ux[q] * g[B->Ui[q]];
        g[t] = s / B->Ud[t];
    }
    for (int t = m - 1; t >= 0; t--) {
        double s = g[t];
        for (int32_t q = B->Lp[t]; q < B->Lp[t + 1]; q++) s -= B->Lx[q] * y[B->Li[q]];
        y[B->prow[t]] = s;
    }
    return 2 * (int64_t)m + B->Lp[m] + B->Up[m] + B->es[B->neta];
}

// Of rows within a factor ten of the maximum pivot, choose the sparsest, then the largest pivot.
static int basis_pivot(SparseBasis *B, int t, int np, const int32_t *pat, const int32_t *rc,
                       int32_t *rinv, const double *x, int64_t *nl) {
    double amax = 0;
    for (int a = 0; a < np; a++) { int i = pat[a]; if (rinv[i] < 0 && fabs(x[i]) > amax) amax = fabs(x[i]); }
    if (amax < 1e-9) return 0;
    int piv = -1;
    for (int a = 0; a < np; a++) {
        int i = pat[a];
        if (rinv[i] >= 0 || fabs(x[i]) < 0.1 * amax) continue;
        if (piv < 0 || rc[i] < rc[piv] || (rc[i] == rc[piv] && fabs(x[i]) > fabs(x[piv]))) piv = i;
    }
    double d = x[piv];
    B->prow[t] = piv; rinv[piv] = t; B->Ud[t] = d;
    for (int a = 0; a < np; a++) {
        int i = pat[a];
        if (rinv[i] < 0 && x[i] != 0) { B->Li[*nl] = i; B->Lx[(*nl)++] = x[i] / d; }
    }
    return 1;
}

// Update the other basic values and steepest-edge weights while storing the entering column.
// A null tau leaves the weights stale. Return whether the next solve can reuse the LU.
static int basis_eta(SparseBasis *B, int m, int r, const double *al, double th,
                     double *xb, double *w, const double *tau, double wr) {
    int64_t e = B->es[B->neta];
    basis_reserve(&B->ei, &B->ex, &B->xcap, e + m);
    double a = al[r];
    for (int i = 0; i < m; i++) {
        double v = al[i];
        if (i == r || v == 0) continue;
        double k = v / a, nw = tau ? w[i] - 2 * k * tau[i] + k * k * wr : w[i];
        w[i] = nw > 1e-4 ? nw : 1e-4;
        xb[i] -= th * v;
        if (fabs(v) > 1e-12) { B->ei[e] = i; B->ex[e++] = v; }
    }
    if (tau) w[r] = wr / (a * a) > 1e-4 ? wr / (a * a) : 1e-4;
    B->er[B->neta] = r; B->ea[B->neta] = a; B->es[++B->neta] = e;
    return B->neta < BASIS_REFAC && e < B->Lp[m] + B->Up[m] + 4 * (int64_t)m;
}

#endif
