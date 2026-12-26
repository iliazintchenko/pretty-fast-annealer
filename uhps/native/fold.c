// UHPS fold (included by uhps.c): state a takes from state b every part that b has lower. Each of the four functions is
// a class of the one fold (fold_one.c), which finds the groups and charges the terms. What is here is each class's
// terms and their charges, the test of whether a two-variable term links its variables (its second difference is not
// exactly 0), and the decision at each group with the rounding guard: a group is taken when its change is below 0 by
// more than 2^-40 of the magnitudes summed. The exchanges join their cycles between the two passes.
// A differing variable's terms are one term of its own, its change with everything else at a's values (its field and
// its couplings to the variables the two states share, summed in one pass over its row), and one term per coupling to
// another differing variable: the generic fold then reads a row once, not once per coupling.
// Each function writes the result into a and returns the energy change, 0 or less.
#include "fold_one.c"

typedef struct {
    const double *J, *h; int n;                          // dense spins
    const int64_t *ptr; const int *idx; const double *val;   // sparse spins
    const int *first, *vptr, *adj; const int64_t *seg, *rows, *len; const double *vals, *fields;   // categorical
    const double *A, *B, *f; int q;                      // exchanges
    const void *a, *b;                                   // the two states (float spins, int slots or values)
    const int32_t *dv; int32_t nd;                       // the differing variables
    int row;                                             // the variable whose terms are being listed: a coupling's handle is a place in its row
    double *sum, *mag;                                   // per variable, read at the roots
} FoldCtx;

static inline void fn_add(FoldCtx *X, int32_t root, double d, double m) { X->sum[root] += d; X->mag[root] += m; }

// The decision at each root, the moves written into a by `set`, the gain returned.
static double fn_decide(UhpsFold *F, FoldCtx *X, void (*set)(FoldCtx *, int32_t)) {
    double gain = 0.0;
    for (int32_t i = 0; i < X->nd; i++) {
        uint32_t r = uhps_fold_root(F, (uint32_t)X->dv[i]);
        if (!(X->sum[r] < -0x1p-40 * X->mag[r])) continue;
        if ((uint32_t)X->dv[i] == r) gain += X->sum[r];
        set(X, X->dv[i]);
    }
    return gain;
}

// Spins: E = s J s / 2 + h s, J symmetric, J_ii = 0. Handles: -1 - i the spin's own term; i * n + j (dense) or the
// place e in i's row (sparse) a coupling to a differing spin.
#define FS_A(X, i) ((double)((const float *)(X)->a)[i])
#define FS_B(X, i) ((double)((const float *)(X)->b)[i])
#define FS_DIFF(X, j) (((const float *)(X)->a)[j] != ((const float *)(X)->b)[j])
static void fs_set(FoldCtx *X, int32_t i) { ((float *)X->a)[i] = ((const float *)X->b)[i]; }
static void fs_charge(void *ctx, int64_t t, int32_t root, int32_t u) {
    FoldCtx *X = ctx; int i = X->row;   // charge is called from within terms(row)
    if (t < 0) {   // the spin alone: its field and its couplings to the spins the two states share
        double f = X->h[i], m = fabs(X->h[i]);
        if (X->J) { const double *Ji = X->J + (long)i * X->n; for (int j = 0; j < X->n; j++) if (!FS_DIFF(X, j)) { f += Ji[j] * FS_A(X, j); m += fabs(Ji[j]); } }
        else for (int64_t e = X->ptr[i]; e < X->ptr[i + 1]; e++) if (!FS_DIFF(X, X->idx[e])) { f += X->val[e] * FS_A(X, X->idx[e]); m += fabs(X->val[e]); }
        fn_add(X, root, (FS_B(X, i) - FS_A(X, i)) * f, 2.0 * m);
        return;
    }
    int j = X->J ? (int)(t % X->n) : X->idx[t];
    double c = X->J ? X->J[t] : X->val[t], ai = FS_A(X, i), aj = FS_A(X, j);
    double bi = u < 0 || u == i ? FS_B(X, i) : ai, bj = u < 0 || u == j ? FS_B(X, j) : aj;
    fn_add(X, root, c * (bi * bj - ai * aj), 4.0 * fabs(c));
}
static int fs_joins(void *ctx, int64_t t, int32_t u, int32_t v) { FoldCtx *X = ctx; (void)u; (void)v; return (X->J ? X->J[t] : X->val[t]) != 0.0; }
static void fsd_terms(void *ctx, int32_t i, UhpsFold *F) {
    FoldCtx *X = ctx; int32_t one = i; const double *Ji = X->J + (long)i * X->n;
    X->row = i;
    uhps_fold_term(F, &one, 1, 0, -1 - (int64_t)i);
    for (int32_t k = 0; k < X->nd; k++) { int j = X->dv[k]; if (j != i && Ji[j] != 0.0) { int32_t pr[2] = {i, j}; uhps_fold_term(F, pr, 2, 0, (int64_t)i * X->n + j); } }
}
static void fss_terms(void *ctx, int32_t i, UhpsFold *F) {
    FoldCtx *X = ctx; int32_t one = i;
    X->row = i;
    uhps_fold_term(F, &one, 1, 0, -1 - (int64_t)i);
    for (int64_t e = X->ptr[i]; e < X->ptr[i + 1]; e++) if (FS_DIFF(X, X->idx[e])) { int32_t pr[2] = {i, X->idx[e]}; uhps_fold_term(F, pr, 2, 0, e); }
}
static const UhpsFoldClass fsd_class = {fsd_terms, fs_charge, fs_joins}, fss_class = {fss_terms, fs_charge, fs_joins};

static double fn_run(FoldCtx *X, const UhpsFoldClass *K, int n, void (*set)(FoldCtx *, int32_t), int (*differs)(const FoldCtx *, int)) {
    UhpsFold *F = uhps_fold_new(n); int32_t *dv = malloc(sizeof(int32_t) * n), nd = 0;
    for (int i = 0; i < n; i++) if (differs(X, i)) { dv[nd++] = i; X->sum[i] = X->mag[i] = 0.0; }
    X->dv = dv; X->nd = nd;
    uhps_fold(F, K, X, dv, nd);
    double gain = fn_decide(F, X, set);
    uhps_fold_end(F, dv, nd); uhps_fold_free(F); free(dv);
    return gain;
}
static int fs_differs(const FoldCtx *X, int i) { return FS_DIFF(X, i); }
static int fi_differs(const FoldCtx *X, int i) { return ((const int *)X->a)[i] != ((const int *)X->b)[i]; }
static void fi_set(FoldCtx *X, int32_t r) { ((int *)X->a)[r] = ((const int *)X->b)[r]; }

double uhps_fold_spin(const double *J, const double *h, int n, float *a, const float *b) {
    FoldCtx X = {0}; X.J = J; X.h = h; X.n = n; X.a = a; X.b = b;
    X.sum = malloc(sizeof(double) * n); X.mag = malloc(sizeof(double) * n);
    double g = fn_run(&X, &fsd_class, n, fs_set, fs_differs);
    free(X.sum); free(X.mag);
    return g;
}

double uhps_fold_sparse_spin(const int64_t *ptr, const int *idx, const double *val, const double *h, int n, float *a, const float *b) {
    FoldCtx X = {0}; X.ptr = ptr; X.idx = idx; X.val = val; X.h = h; X.n = n; X.a = a; X.b = b;
    X.sum = malloc(sizeof(double) * n); X.mag = malloc(sizeof(double) * n);
    double g = fn_run(&X, &fss_class, n, fs_set, fs_differs);
    free(X.sum); free(X.mag);
    return g;
}

// Categorical (eliminate.c's layout): handles -1 - r the variable's own term (its field and its tables with the
// variables the two states share), e the table with its e-th neighbour, a differing one; a value 0 (slot -1) has no
// field and no couplings.
static inline double fc_T(const FoldCtx *X, int r, int64_t e, int xr, int xs) {
    if (xr < 0 || xs < 0) return 0.0;
    if (X->idx) {
        int64_t lo = X->rows[xr], hi = X->rows[xr + 1];
        while (lo < hi) {
            int64_t mid = lo + (hi - lo) / 2;
            if (X->idx[mid] < xs) lo = mid + 1;
            else if (X->idx[mid] > xs) hi = mid;
            else return X->vals[mid];
        }
        return 0.0;
    }
    return X->vals[X->rows[r] + (int64_t)(xr - X->first[r]) * X->len[r] + X->seg[e] - X->first[X->adj[e]] + xs];
}
static void fc_charge(void *ctx, int64_t t, int32_t root, int32_t u) {
    FoldCtx *X = ctx; const int *a = X->a, *b = X->b; int r = X->row;
    if (t < 0) {
        double fa = a[r] >= 0 ? X->fields[a[r]] : 0.0, fb = b[r] >= 0 ? X->fields[b[r]] : 0.0, m = fabs(fa) + fabs(fb);
        for (int e = X->vptr[r]; e < X->vptr[r + 1]; e++) {
            int s = X->adj[e]; if (a[s] != b[s]) continue;
            double Ta = fc_T(X, r, e, a[r], a[s]), Tb = fc_T(X, r, e, b[r], a[s]);
            fa += Ta; fb += Tb; m += fabs(Ta) + fabs(Tb);
        }
        fn_add(X, root, fb - fa, m);
        return;
    }
    int s = X->adj[t], br = u < 0 || u == r ? b[r] : a[r], bs = u < 0 || u == s ? b[s] : a[s];
    double Tb = fc_T(X, r, t, br, bs), Ta = fc_T(X, r, t, a[r], a[s]);
    fn_add(X, root, Tb - Ta, fabs(Tb) + fabs(Ta));
}
static int fc_joins(void *ctx, int64_t t, int32_t u, int32_t v) {
    FoldCtx *X = ctx; const int *a = X->a, *b = X->b; int r = X->row, s = X->adj[t]; (void)u; (void)v;
    return ((fc_T(X, r, t, a[r], a[s]) - fc_T(X, r, t, a[r], b[s])) - fc_T(X, r, t, b[r], a[s])) + fc_T(X, r, t, b[r], b[s]) != 0.0;
}
static void fc_terms(void *ctx, int32_t r, UhpsFold *F) {   // a table is listed from both of its variables; charged once
    FoldCtx *X = ctx; int32_t one = r; const int *a = X->a, *b = X->b;
    X->row = r;
    uhps_fold_term(F, &one, 1, 0, -1 - (int64_t)r);
    for (int e = X->vptr[r]; e < X->vptr[r + 1]; e++) { int s = X->adj[e]; if (a[s] != b[s]) { int32_t pr[2] = {r, s}; uhps_fold_term(F, pr, 2, 0, e); } }
}
static const UhpsFoldClass fc_class = {fc_terms, fc_charge, fc_joins};

double uhps_fold_categorical(const int *first, int V, const int *vptr, const int *adj, const int64_t *seg, const int64_t *rows, const int64_t *len,
                            const double *vals, const int *col, const double *fields, int *a, const int *b) {
    FoldCtx X = {0}; X.first = first; X.vptr = vptr; X.adj = adj; X.seg = seg; X.rows = rows; X.len = len; X.vals = vals; X.fields = fields; X.a = a; X.b = b;
    X.idx = col;
    X.sum = malloc(sizeof(double) * V); X.mag = malloc(sizeof(double) * V);
    double g = fn_run(&X, &fc_class, V, fi_set, fi_differs);
    free(X.sum); free(X.mag);
    return g;
}

// Exchanges (swap.c): E = sum over r < s of A_rs B(x_r, x_s) + sum f_r(x_r), A and B symmetric, A_rr = 0. Handles:
// -1 - r the variable's own term, r * n + s (dense) or the place e in r's row (sparse) a coupling to a differing
// variable. The cycles of the exchanges are joined between the passes, so every group keeps the count of each value.
static void fx_charge(void *ctx, int64_t t, int32_t root, int32_t u) {
    FoldCtx *X = ctx; const int *a = X->a, *b = X->b; int n = X->n, q = X->q, r = X->row;   // called from within terms(r)
    if (t < 0) {
        const double *Ba = X->B + (long)a[r] * q, *Bb = X->B + (long)b[r] * q;
        double fa = X->f[(long)r * q + a[r]], fb = X->f[(long)r * q + b[r]], d = fb - fa, m = fabs(fa) + fabs(fb);
        if (X->A) { const double *Ar = X->A + (long)r * n; for (int s = 0; s < n; s++) if (a[s] == b[s]) { d += Ar[s] * (Bb[a[s]] - Ba[a[s]]); m += fabs(Ar[s]) * (fabs(Bb[a[s]]) + fabs(Ba[a[s]])); } }
        else for (int64_t e = X->ptr[r]; e < X->ptr[r + 1]; e++) { int s = X->idx[e]; if (a[s] == b[s]) { d += X->val[e] * (Bb[a[s]] - Ba[a[s]]); m += fabs(X->val[e]) * (fabs(Bb[a[s]]) + fabs(Ba[a[s]])); } }
        fn_add(X, root, d, m);
        return;
    }
    int s = X->A ? (int)(t % n) : X->idx[t], xr = u < 0 || u == r ? b[r] : a[r], xs = u < 0 || u == s ? b[s] : a[s];
    double c = X->A ? X->A[t] : X->val[t], Tb = c * X->B[(long)xr * q + xs], Ta = c * X->B[(long)a[r] * q + a[s]];
    fn_add(X, root, Tb - Ta, fabs(Tb) + fabs(Ta));
}
static int fx_joins(void *ctx, int64_t t, int32_t u, int32_t v) {
    FoldCtx *X = ctx; const int *a = X->a, *b = X->b; int q = X->q, r = X->row, s = X->A ? (int)(t % X->n) : X->idx[t]; (void)u; (void)v;
    const double *Ba = X->B + (long)a[r] * q, *Bb = X->B + (long)b[r] * q;
    return (X->A ? X->A[t] : X->val[t]) * (((Ba[a[s]] - Ba[b[s]]) - Bb[a[s]]) + Bb[b[s]]) != 0.0;
}
static void fxd_terms(void *ctx, int32_t r, UhpsFold *F) {
    FoldCtx *X = ctx; int32_t one = r; const double *Ar = X->A + (long)r * X->n;
    X->row = r;
    uhps_fold_term(F, &one, 1, 0, -1 - (int64_t)r);
    for (int32_t k = 0; k < X->nd; k++) { int s = X->dv[k]; if (s != r && Ar[s] != 0.0) { int32_t pr[2] = {r, s}; uhps_fold_term(F, pr, 2, 0, (int64_t)r * X->n + s); } }
}
static void fxs_terms(void *ctx, int32_t r, UhpsFold *F) {
    FoldCtx *X = ctx; int32_t one = r; const int *a = X->a, *b = X->b;
    X->row = r;
    uhps_fold_term(F, &one, 1, 0, -1 - (int64_t)r);
    for (int64_t e = X->ptr[r]; e < X->ptr[r + 1]; e++) { int s = X->idx[e]; if (a[s] != b[s] && s != r && X->val[e] != 0.0) { int32_t pr[2] = {r, s}; uhps_fold_term(F, pr, 2, 0, e); } }
}
static const UhpsFoldClass fxd_class = {fxd_terms, fx_charge, fx_joins}, fxs_class = {fxs_terms, fx_charge, fx_joins};

// Complementary binary parents share no fixed variables for reannealing. Before joining cycles,
// minimize over independent components, indexed by the resulting number of ones.
static double fx_complement(UhpsFold *F, FoldCtx *X, int *child, double *margin) {
    int n = X->n, half = n / 2;
    const int *a = X->a, *b = X->b;
    int *delta = calloc(n, sizeof(int));
    unsigned char *take = calloc(n, n + 1);
    double *cost = malloc((n + 1) * sizeof(double));
    for (int i = 0; i < n; i++) delta[uhps_fold_root(F, i)] += b[i] - a[i];
    uhps_fold_charge(F, X->dv, n);
    for (int j = 0; j <= n; j++) cost[j] = j == half ? 0.0 : INFINITY;
    for (int i = 0; i < n; i++) if (F->par[i] == (uint32_t)i) {
        // Read each source before overwriting it, including a balanced component (d = 0).
        int d = delta[i], step = d > 0 ? -1 : 1;
        for (int j = d > 0 ? n : 0; j - d >= 0 && j - d <= n; j += step) {
            double v = cost[j - d] + X->sum[i];
            if (v < cost[j]) { cost[j] = v; take[i * (n + 1) + j] = 1; }
        }
        *margin += 0x1p-40 * X->mag[i];
        X->sum[i] = X->mag[i] = 0.0;
    }
    for (int i = n - 1, j = half; i >= 0; i--) {
        int use = take[i * (n + 1) + j];
        if (use) j -= delta[i];
        delta[i] = use;
    }
    for (int i = 0; i < n; i++) child[i] = delta[F->par[i]] ? b[i] : a[i];
    double gain = cost[half];
    free(cost); free(take); free(delta);
    return gain;
}

static double fx_run(FoldCtx *X, const UhpsFoldClass *K) {
    const int *a = X->a, *b = X->b; int n = X->n, q = X->q;
    X->sum = malloc(sizeof(double) * n); X->mag = malloc(sizeof(double) * n);
    UhpsFold *F = uhps_fold_new(n); int32_t *dv = malloc(sizeof(int32_t) * n), nd = 0;
    for (int r = 0; r < n; r++) if (a[r] != b[r]) { dv[nd++] = r; X->sum[r] = X->mag[r] = 0.0; }
    X->dv = dv; X->nd = nd;
    uhps_fold_groups(F, K, X, dv, nd);
    int *child = NULL;
    double candidate = 0.0, margin = 0.0;
    if (q == 2 && nd == n && n <= 1024) {   // cap the table at about one MiB
        child = malloc(sizeof(int) * n);
        candidate = fx_complement(F, X, child, &margin);
    }
    // the cycles of the exchanges: an arc a_r -> b_r per differing r; a walk along unused arcs closes a
    // cycle whenever it returns to a value it has visited; the variables of a cycle are joined
    int *firstv = calloc(q + 1, sizeof(int)), *next = malloc(sizeof(int) * q), *out = malloc(sizeof(int) * (nd + 1));
    int *trail = malloc(sizeof(int) * (nd + 1)), *lastpos = malloc(sizeof(int) * q);
    for (int p = 0; p < nd; p++) firstv[a[dv[p]] + 1]++;
    for (int v = 0; v < q; v++) { firstv[v + 1] += firstv[v]; next[v] = firstv[v]; lastpos[v] = -1; }
    for (int p = 0; p < nd; p++) out[next[a[dv[p]]]++] = p;
    for (int v = 0; v < q; v++) next[v] = firstv[v];
    for (int v0 = 0; v0 < q; v0++) {
        while (next[v0] < firstv[v0 + 1]) {
            int len = 0, v = v0;
            lastpos[v0] = 0;
            while (next[v] < firstv[v + 1]) {
                const int p = out[next[v]++], w = b[dv[p]];
                trail[len++] = p;
                if (lastpos[w] >= 0) {
                    const int from = lastpos[w];
                    for (int i = from; i < len; i++) { uhps_fold_join(F, (uint32_t)dv[trail[from]], (uint32_t)dv[trail[i]]); lastpos[b[dv[trail[i]]]] = -1; }
                    len = from; lastpos[w] = from;
                } else lastpos[w] = len;
                v = w;
            }
            if (len) __builtin_trap();   // the counts of a and b differ
            lastpos[v0] = -1;
        }
    }
    free(firstv); free(next); free(out); free(trail); free(lastpos);
    uhps_fold_charge(F, dv, nd);
    double gain = fn_decide(F, X, fi_set);
    if (candidate < gain - margin) {
        memcpy((int *)X->a, child, sizeof(int) * n);
        gain = candidate;
    }
    free(child);
    uhps_fold_end(F, dv, nd); uhps_fold_free(F); free(dv); free(X->sum); free(X->mag);
    return gain;
}

double uhps_fold_swap(const double *A, const double *B, const double *f, int n, int q, int *a, const int *b) {
    FoldCtx X = {0}; X.A = A; X.B = B; X.f = f; X.n = n; X.q = q; X.a = a; X.b = b;
    return fx_run(&X, &fxd_class);
}

// The same on the couplings in compressed rows (each row's columns ascending, as the array's row is read).
double uhps_fold_sparse_swap(const int64_t *ptr, const int *idx, const double *val, const double *B, const double *f, int n, int q, int *a, const int *b) {
    FoldCtx X = {0}; X.ptr = ptr; X.idx = idx; X.val = val; X.B = B; X.f = f; X.n = n; X.q = q; X.a = a; X.b = b;
    return fx_run(&X, &fxs_class);
}
