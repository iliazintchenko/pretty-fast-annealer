// PFA label kernel (included by pfa.c): variables that take any of q values, with the energy
//     sum over coupled r < s of J[r, s] [x_r == x_s]  +  0.5 sum over values v of |sum over r at v of U[r]|^2,
// J sparse (CSR, no diagonal), U an n x f matrix of factors: a low-rank coupling between every two variables at the
// same value, held as one running sum per value and factor (Sig, q x f). A move of r from a to b changes the energy by
//     dE = J(r, b) - J(r, a) + U[r] . (Sig[b] - Sig[a]) + |U[r]|^2,
// J(r, v) the couplings of r to the variables at v, Sig[a] including r. The candidates of r are the values of its
// neighbours and one unused value (every value when all is set); r draws its next value among them and its own by
// Gumbel-max at beta, or at beta < 0 takes the lowest when it is below 0. The low-rank term couples every variable, so
// the draw is per variable, not over all moves at once.
//   - sweeps > 0: that many sweeps in random order, beta linear from b0 to b1; the state at the end of the sweep with
//     the lowest energy is kept in best.
//   - sweeps == 0: zero temperature from a queue: every variable once in random order, then each variable a neighbour
//     of which moved, until none is left or the step cap is reached.

#include "common.c"

static inline double lab_dot(const double *a, const double *b, int f) {
    double s = 0.0;
    for (int i = 0; i < f; i++) s += a[i] * b[i];
    return s;
}

// x: n values in 0 .. q - 1 (updated in place); Sig, cnt: per value sums of U and counts (updated in place); E_io: the
// energy, updated; best, best_io: the lowest state at a sweep's end and its energy (sweeps > 0). Returns the steps.
long pfa_labels(int n, const int *ptr, const int *idx, const double *w, int f, const double *U, int q, int *x,
                double *Sig, int *cnt, int sweeps, double b0, double b1, uint64_t seed, int all, long cap,
                double *E_io, int *best, double *best_io) {
    uint64_t rng = seed | 1;
    double *acc = calloc(q, sizeof(double));
    long *seen = malloc(sizeof(long) * q);
    int *list = malloc(sizeof(int) * (all ? q : n + 1));
    int *empty = malloc(sizeof(int) * q), *order = malloc(sizeof(int) * n);
    char *queued = calloc(n, 1);
    double *uu = malloc(sizeof(double) * n);
    int top = 0;
    for (int v = q - 1; v >= 0; v--) { seen[v] = -1; if (cnt[v] == 0) empty[top++] = v; }
    for (int r = 0; r < n; r++) { uu[r] = lab_dot(U + (long)r * f, U + (long)r * f, f); order[r] = r; }
    double E = *E_io, best_E = *best_io;
    long steps = 0, total = sweeps > 0 ? (long)sweeps * n : cap;
    // the queue (sweeps == 0) is a ring over order: head, tail, length
    long head = 0, tail = 0, qlen = 0;
    for (int i = n - 1; i > 0; i--) { int j = (int)(rng_next(&rng) % (uint64_t)(i + 1)), t = order[i]; order[i] = order[j]; order[j] = t; }
    if (sweeps == 0) { qlen = n; tail = 0; for (int r = 0; r < n; r++) queued[r] = 1; }
    for (long t = 0; t < total; t++) {
        int r;
        double beta = -1.0;
        if (sweeps > 0) {
            const long i = t % n;
            if (i == 0 && t > 0) {
                if (E < best_E) { best_E = E; __builtin_memcpy(best, x, sizeof(int) * n); }
                for (int a = n - 1; a > 0; a--) { int j = (int)(rng_next(&rng) % (uint64_t)(a + 1)), s = order[a]; order[a] = order[j]; order[j] = s; }
            }
            r = order[i];
            beta = b0 + (b1 - b0) * (double)t / (double)(total > 1 ? total - 1 : 1);
        } else {
            if (qlen == 0) break;
            r = order[head]; head = head + 1 == n ? 0 : head + 1; qlen--; queued[r] = 0;
        }
        steps++;
        const int a = x[r];
        const double *Ur = U + (long)r * f;
        int m = 0;
        for (int e = ptr[r]; e < ptr[r + 1]; e++) {
            const int b = x[idx[e]];
            if (seen[b] != t) { seen[b] = t; acc[b] = 0.0; list[m++] = b; }
            acc[b] += w[e];
        }
        const double wa = seen[a] == t ? acc[a] : 0.0;
        const double base = -wa - lab_dot(Ur, Sig + (long)a * f, f) + uu[r];
        int pick = a;
        double low = 0.0;   // the stay's dE
        double key = beta > 0.0 ? -log(-log(((double)(rng_next(&rng) >> 11) + 0.5) * 0x1.0p-53)) : 0.0;
#define LAB_TRY(b, dE) { \
            const double d_ = (dE); \
            if (beta > 0.0) { \
                const double k_ = -beta * d_ - log(-log(((double)(rng_next(&rng) >> 11) + 0.5) * 0x1.0p-53)); \
                if (k_ > key) { key = k_; pick = (b); low = d_; } \
            } else if (d_ < low - 1e-12) { low = d_; pick = (b); } }
        if (all) {
            for (int b = 0; b < q; b++) {
                if (b == a) continue;
                const double J = seen[b] == t ? acc[b] : 0.0;
                LAB_TRY(b, J + lab_dot(Ur, Sig + (long)b * f, f) + base)
            }
        } else {
            for (int i = 0; i < m; i++) {
                const int b = list[i];
                if (b == a) continue;
                LAB_TRY(b, acc[b] + lab_dot(Ur, Sig + (long)b * f, f) + base)
            }
            if (top > 0 && cnt[a] > 1) LAB_TRY(empty[top - 1], base)
        }
#undef LAB_TRY
        if (pick == a) continue;
        const int b = pick;
        if (cnt[b] == 0) top--;   // b is the unused value on top
        x[r] = b; cnt[a]--; cnt[b]++;
        if (cnt[a] == 0) empty[top++] = a;
        double *Sa = Sig + (long)a * f, *Sb = Sig + (long)b * f;
        for (int i = 0; i < f; i++) { Sa[i] -= Ur[i]; Sb[i] += Ur[i]; }
        E += low;
        if (sweeps == 0)
            for (int e = ptr[r]; e < ptr[r + 1]; e++) {
                const int s = idx[e];
                if (!queued[s] && x[s] != b) { queued[s] = 1; order[tail] = s; tail = tail + 1 == n ? 0 : tail + 1; qlen++; }
            }
    }
    if (sweeps > 0 && E < best_E) { best_E = E; __builtin_memcpy(best, x, sizeof(int) * n); }
    *E_io = E; *best_io = best_E;
    free(acc); free(seen); free(list); free(empty); free(order); free(queued); free(uu);
    return steps;
}
