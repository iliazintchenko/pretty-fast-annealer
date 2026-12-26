// The sparse kernels' draws against exact enumeration (tests/test_sampling.py compiles this with the library's
// source). Each case prints one line: name, draws, cells, chi-square, its degrees of freedom, and the computations
// in full (the trees' builds) the case made.
#include "uhps.c"
#include <stdio.h>

static uint64_t rs = 88172645463325252ULL;
static double unif(void) { return rng_unit(&rs); }

// chi-square of counts against probabilities p (cells of expected count under 5 pooled into one)
static void chi(const char *name, long N, const long *cnt, const double *p, int m, long builds) {
    double x2 = 0, pe = 0; long pc = 0; int df = -1;
    for (int i = 0; i < m; i++) {
        const double e = p[i] * N;
        if (e < 5) { pe += e; pc += cnt[i]; continue; }
        x2 += (cnt[i] - e) * (cnt[i] - e) / e; df++;
    }
    if (pe >= 5) { x2 += (pc - pe) * (pc - pe) / pe; df++; }
    else if (pc > 10) x2 += 1e9;   // draws where the exact distribution has almost none
    printf("%s %ld %d %.2f %d %ld\n", name, N, m, x2, df, builds);
}

static void softmax(const double *x, int n, double beta, double *p) {
    double m = x[0], z = 0;
    for (int i = 1; i < n; i++) if (x[i] > m) m = x[i];
    for (int i = 0; i < n; i++) z += p[i] = exp(beta * (x[i] - m));
    for (int i = 0; i < n; i++) p[i] /= z;
}

// sums.c: n candidates at x = (-gap c + spread (u - 1/2)) / beta1, c = 0 for the first 10, 1 for the next 20 and 2
// for the rest; built at beta0 and drawn at beta1 (>= beta0). Then `moves` rounds, each of which takes the largest x
// down by fall / beta1 and moves 8 others by up to 1 / beta1, drawing again every 8 rounds.
static void sums_case(const char *name, int n, double beta0, double beta1, double gap, double spread, double fall,
                      int moves) {
    Sums t; sums_new(&t, n, NULL);
    double *p = malloc(sizeof(double) * n); long *cnt = calloc(n, sizeof(long));
    for (int i = 0; i < n; i++) t.x[i] = (-gap * (i < 10 ? 0 : i < 30 ? 1 : 2) + spread * (unif() - 0.5)) / beta1;
    uint64_t g = 12345;
    sums_build(&t, beta0);
    const long N = 400000;
    for (int round = 0; round <= moves; round++) {
        if (round > 0) {
            int idx[8], k = 0;
            for (int j = 0; j < 8; j++) {
                const int c = (int)(unif() * n); int dup = 0;
                for (int q = 0; q < k; q++) dup |= idx[q] == c;
                if (!dup) idx[k++] = c;
            }
            for (int a = 0; a < k; a++) for (int b = a + 1; b < k; b++) if (idx[b] < idx[a]) { int s = idx[a]; idx[a] = idx[b]; idx[b] = s; }
            int at = 0;
            for (int i = 1; i < n; i++) if (t.x[i] > t.x[at]) at = i;
            t.x[at] -= fall / beta1;
            sums_refresh(&t, at, at + 1);
            for (int a = 0; a < k; a++) t.x[idx[a]] += (unif() - 0.5) / beta1;
            sums_refresh_at(&t, idx, k);
        }
        if (round % 8 != 0) continue;
        memset(cnt, 0, sizeof(long) * n);
        for (long d = 0; d < N; d++) cnt[sums_draw(&t, beta1, &g)]++;
        softmax(t.x, n, beta1, p);
        char lab[128]; snprintf(lab, sizeof lab, "%s.%d", name, round);
        chi(lab, N, cnt, p, n, t.builds);
    }
    free(p); free(cnt); sums_free(&t);
}

// sparse_swap.c: n variables of q values (count n / q each), couplings of density dens (+-1 and no fields where
// whole: exchanges then tie exactly at any beta), the walk run `steps` steps at beta (no tabu), then N draws at beta
// against the exact distribution of the exchanges of the state reached. cancel: variables 0 and n - 1 coupled by
// -cancel, at values 0 and 1, each the other side's best single move by far.
static void swap_case(const char *name, int n, int q, double dens, double beta, long steps, int cancel, int whole) {
    int64_t *ptr = calloc(n + 1, sizeof(int64_t)); int *idx = malloc(sizeof(int) * n * n); double *val = malloc(sizeof(double) * n * n);
    double *A = calloc((size_t)n * n, sizeof(double));
    for (int r = 0; r < n; r++) for (int s = r + 1; s < n; s++)
        if (unif() < dens) A[r * n + s] = A[s * n + r] = (unif() < 0.5 ? -1.0 : 1.0) * (whole ? 1.0 : 0.5 + unif());
    if (cancel) A[0 * n + n - 1] = A[(n - 1) * n + 0] = -cancel;
    int nnz = 0;
    for (int r = 0; r < n; r++) { for (int s = 0; s < n; s++) if (A[r * n + s] != 0) { idx[nnz] = s; val[nnz++] = A[r * n + s]; } ptr[r + 1] = nnz; }
    int *pid = malloc(sizeof(int) * (nnz + 1)), *pr = malloc(sizeof(int) * (nnz + 1)), *ps = malloc(sizeof(int) * (nnz + 1)), np = 0;
    int *pidm = malloc(sizeof(int) * n * n);
    for (int r = 0; r < n; r++) for (int s = r + 1; s < n; s++) if (A[r * n + s] != 0) { pidm[r * n + s] = pidm[s * n + r] = np; pr[np] = r; ps[np++] = s; }
    for (int r = 0; r < n; r++) for (int64_t e = ptr[r]; e < ptr[r + 1]; e++) pid[e] = pidm[r * n + idx[e]];
    double *B = malloc(sizeof(double) * q * q);
    for (int a = 0; a < q; a++) for (int b = 0; b < q; b++) B[a * q + b] = a == b ? 1.0 : 0.0;   // partitioning: cut edges cost
    int *val_pos = malloc(sizeof(int) * n), *pos = malloc(sizeof(int) * n), *x = malloc(sizeof(int) * n);
    for (int t = 0; t < n; t++) val_pos[t] = t * q / n;
    for (int t = 0; t < n; t++) pos[t] = t;
    for (int t = n - 1; t > 0; t--) { int j = (int)(unif() * (t + 1)); int s = pos[t]; pos[t] = pos[j]; pos[j] = s; }
    if (cancel) {   // 0 and n - 1 at values 0 and 1; fields making them the best single moves by far
        int i0 = -1, i1 = -1;
        for (int t = 0; t < n; t++) { if (pos[t] == 0) i0 = t; if (pos[t] == n - 1) i1 = t; }
        int t0 = 0, t1 = n / q;   // positions of value 0 and value 1
        int s = pos[t0]; pos[t0] = 0; pos[i0] = s;
        for (int t = 0; t < n; t++) if (pos[t] == n - 1) i1 = t;
        s = pos[t1]; pos[t1] = n - 1; pos[i1] = s;
    }
    for (int t = 0; t < n; t++) x[pos[t]] = val_pos[t];
    double *F = calloc((size_t)n * q, sizeof(double));   // F_r(k) = sum_s A_rs B(k, x_s) + field
    for (int r = 0; r < n; r++) for (int k = 0; k < q; k++) {
        double f = 0; for (int s = 0; s < n; s++) f += A[r * n + s] * B[k * q + x[s]];
        F[r * q + k] = f + (cancel && (r == 0 || r == n - 1) ? (k == x[r] ? cancel : 0.0) : whole ? 0.0 : 0.3 * (unif() - 0.5));
    }
    int64_t *ten = calloc(q, sizeof(int64_t));
    int64_t *mirror = malloc(sizeof(int64_t) * (nnz + 1));
    uhps_sparse_swap_mirror(ptr, idx, n, mirror);
    Ws *ws = uhps_ws_new();
    ws_reset(ws);
    SS S;
    ss_open(&S, ptr, idx, val, mirror, pid, np, pr, ps, B, n, q, val_pos, pos, F, beta, ws);
    if (steps > 0) {
        Tabu tb; tabu_new(&tb, n, q, ten, ws);
        long *out = malloc(sizeof(long) * (q + 1)); int *moved = malloc(sizeof(int) * (n + 2)), *bp = malloc(sizeof(int) * n), *lp = malloc(sizeof(int) * n);
        double E = 0, best = 0, late = 0, marks[4] = {0};
        memcpy(bp, pos, sizeof(int) * n);
        sparse_swap_loop(&S, &tb, out, moved, steps, beta, beta, &E, &best, bp, &late, lp, marks, 99, 0.0);
        free(out); free(moved); free(bp); free(lp);
    }
    // exact: every pair at different values
    int npairs = 0; int *P = malloc(sizeof(int) * n * n); double *xp = malloc(sizeof(double) * n * n);
    for (int r = 0; r < n; r++) for (int s = r + 1; s < n; s++) if (S.x[r] != S.x[s]) {
        double Ars = A[r * n + s];
        xp[npairs] = -ss_dE(&S, r, s, Ars) - S.tab[(long)r * q + S.x[s]] - S.tab[(long)s * q + S.x[r]];
        P[npairs++] = r * n + s;
    }
    double *p = malloc(sizeof(double) * npairs); softmax(xp, npairs, beta, p);
    long *cnt = calloc(npairs, sizeof(long)), N = 200000;
    int *cell = malloc(sizeof(int) * n * n);
    for (int i = 0; i < npairs; i++) cell[P[i]] = i;
    uint64_t g = 777;
    for (long d = 0; d < N; d++) {
        int r, s; ss_draw(&S, beta, &g, &r, &s);
        if (r > s) { int t = r; r = s; s = t; }
        cnt[cell[r * n + s]]++;
    }
    chi(name, N, cnt, p, npairs, S.rebuilds);
    uhps_ws_free(ws); free(mirror);
    free(ptr); free(idx); free(val); free(A); free(pid); free(pr); free(ps); free(pidm); free(B); free(val_pos); free(pos);
    free(x); free(F); free(ten); free(P); free(xp); free(p); free(cnt); free(cell);
}

// One cut edge between singleton values: all exchanges tie. After one endpoint moves to the third value,
// the other can join it. On both draws the best single moves are the two endpoints, worth twice the edge
// together only if uncoupled. Using that bound at rising beta rejects every draw until a rebuild.
static void coupled_bound(void) {
    int64_t ptr[] = {0, 0, 0, 0, 1, 2}, mirror[] = {1, 0}, tenure[3] = {0};
    int idx[] = {4, 3}, pid[] = {0, 0}, val[] = {0, 0, 0, 1, 2}, pos[] = {0, 1, 2, 3, 4};
    double edge[] = {1e9, 1e9}, B[] = {0, 1, 1, 1, 0, 1, 1, 1, 0}, F[15] = {0};
    F[9] = F[10] = F[12] = F[14] = 1e9;
    Ws *ws = uhps_ws_new();
    SS S;
    ss_open(&S, ptr, idx, edge, mirror, pid, 1, idx + 1, idx, B, 5, 3, val, pos, F, 0.1, ws);
    Tabu tb;
    tabu_new(&tb, 5, 3, tenure, ws);
    long out[4];
    int moved[7], bp[5], lp[5];
    double e = 1e9, best = e, late, marks[2];
    memcpy(bp, pos, sizeof(pos));
    sparse_swap_loop(&S, &tb, out, moved, 2, 0.1, 0.2, &e, &best, bp, &late, lp, marks, 1, 0.0);
    if (S.rebuilds != 1 || S.rejected || e != 0.0) {
        fprintf(stderr, "coupled bound: %ld builds, %ld rejections, energy %g\n", S.rebuilds, S.rejected, e);
        exit(1);
    }
    uhps_ws_free(ws);
}

int main(void) {
    coupled_bound();
    sums_case("sums-plain", 37, 2.0, 2.0, 0.0, 12.0, 0.0, 0);
    sums_case("sums-rising", 37, 1.0, 1.5, 0.0, 12.0, 0.0, 0);
    sums_case("sums-one", 5, 3.0, 3.0, 0.0, 8.0, 0.0, 0);
    sums_case("sums-moves", 300, 2.0, 2.0, 0.0, 8.0, 3.0, 64);
    sums_case("sums-cold", 300, 1e4, 1e4, 0.0, 10.0, 3000.0, 64);
    sums_case("sums-levels", 1000, 1e4, 1e4, 1500.0, 6.0, 5000.0, 64);
    sums_case("sums-levels-rising", 1000, 1e4, 1.3e4, 1500.0, 6.0, 5000.0, 64);
    swap_case("swap-q2", 12, 2, 0.3, 1.0, 0, 0, 0);
    swap_case("swap-q3", 12, 3, 0.3, 1.5, 0, 0, 0);
    swap_case("swap-q4-walk", 16, 4, 0.25, 2.0, 40, 0, 0);
    swap_case("swap-q2-cancel", 16, 2, 0.2, 2.0, 0, 30, 0);
    swap_case("swap-q3-cancel", 15, 3, 0.2, 2.0, 0, 30, 0);
    swap_case("swap-q2-cancel-cold", 16, 2, 0.2, 50.0, 0, 30, 0);
    swap_case("swap-q3-cancel-cold", 15, 3, 0.2, 1e3, 0, 30, 1);
    swap_case("swap-q2-cold-walk", 16, 2, 0.3, 1e3, 30, 0, 1);
    swap_case("swap-q3-cold-walk", 18, 3, 0.3, 1e4, 30, 0, 1);
    swap_case("swap-q4-cold-walk", 20, 4, 0.3, 1e4, 60, 0, 1);
    return 0;
}
