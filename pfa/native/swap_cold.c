// The cold move for exchanges of two values (anneal.py _swap_cold_move). One trajectory at zero temperature: every step makes the exchange of lowest dE, ties drawn, but for a
// tabu on the two variables just exchanged; a tabu exchange is made when it takes the trajectory below its own lowest
// (the aspiration). The tenure oscillates (OBMA's): `tenure` steps times 1, 2, 4 or 8 by the step's place in each
// `period` (fifteen equal parts, the factor of part i the largest power of two dividing i + 1), 0.7 of it for the
// variable that takes value 1. Dense couplings, q = 2.
// With d_r = F[r, 1 - x_r] - F[r, x_r], the change of r's move alone, an exchange of i (at 0) and j (at 1) changes the
// energy by d_i + d_j + kappa A_ij (kappa = 2 T01 - T00 - T11), so a pair can be the lowest only if each of its d is
// within 2 M of the least d on its side (M = max |kappa A_ij|): the lowest exchange is found exactly over that window.
// A side whose variables are all tabu is read without its tabu. ops counts the entries each step reads (the work). Past
// the exchange walks' CPU deadline (pfa_swap_deadline, swap.c) a call ends at the first step after each 2^26 entries
// it has read, so a call sized from too low a rate of entries a step still reads the clock in time.
#include "common.c"

void pfa_swap_cold(const double *A, const double *T, int n, double M, double *F, int *x, int64_t *until, int64_t *it,
                   double *energy, double *best, int *xbest, int64_t steps, uint64_t seed, int tenure, int period,
                   double *d, int *cand, uint64_t *ops) {
    static const int ruler[15] = {1, 2, 1, 4, 1, 2, 1, 8, 1, 2, 1, 4, 1, 2, 1};
    uint64_t s = seed | 1;
    const double kappa = 2.0 * T[1] - T[0] - T[3];
    const double t0 = T[1] - T[0], t1 = T[3] - T[2];   // F[r, k]'s change per unit of A_r,i when i goes from 0 to 1
    int64_t t = *it, end = t + steps;
    double e = *energy, lo = *best;
    int *c0 = cand, *c1 = cand + n;
    uint64_t work = 0, read = 1ULL << 26;
    for (; t < end; t++) {
        if (work >= read) { read = work + (1ULL << 26); if (ss_cpu_end > 0 && cpu_now() >= ss_cpu_end) break; }
        double m0 = INFINITY, m1 = INFINITY, a0 = INFINITY, a1 = INFINITY;   // least d per side: free of tabu, and all
        for (int r = 0; r < n; r++) {
            double v = x[r] ? F[2 * r] - F[2 * r + 1] : F[2 * r + 1] - F[2 * r];
            d[r] = v;
            int ok = until[r] <= t;
            if (x[r]) { if (v < a1) a1 = v; if (ok && v < m1) m1 = v; }
            else { if (v < a0) a0 = v; if (ok && v < m0) m0 = v; }
        }
        int all0 = m0 == INFINITY, all1 = m1 == INFINITY;   // a side all tabu: read without its tabu
        double w0 = (all0 ? a0 : m0) + 2.0 * M, w1 = (all1 ? a1 : m1) + 2.0 * M;
        // a tabu variable, for the aspiration: an exchange below the trajectory's lowest needs d_i + d_j - M < lo - e
        double v0 = fmin(a0 + 2.0 * M, lo - e - a1 + M), v1 = fmin(a1 + 2.0 * M, lo - e - a0 + M);
        int k0 = 0, k1 = 0;
        for (int r = 0; r < n; r++) {
            int ok = all1 || until[r] <= t;
            if (x[r]) { if (ok ? d[r] <= w1 : d[r] <= v1) c1[k1++] = r; }
            else { ok = all0 || until[r] <= t; if (ok ? d[r] <= w0 : d[r] <= v0) c0[k0++] = r; }
        }
        double bd = INFINITY;
        int bi = -1, bj = -1, ties = 0;
        for (int a = 0; a < k0; a++) {
            int i = c0[a];
            const double *Ai = A + (size_t)i * n;
            double di = d[i];
            for (int b = 0; b < k1; b++) {
                int j = c1[b];
                double v = di + d[j] + kappa * Ai[j];
                if (((!all0 && until[i] > t) || (!all1 && until[j] > t)) && !(e + v < lo)) continue;
                if (v < bd) { bd = v; bi = i; bj = j; ties = 1; }
                else if (v == bd && rng_below(&s, ++ties) == 0) { bi = i; bj = j; }
            }
        }
        work += 3 * (uint64_t)n + (uint64_t)k0 * k1;
        if (bi < 0) break;   // no exchange (a side empty)
        const double *Ai = A + (size_t)bi * n, *Aj = A + (size_t)bj * n;   // symmetric: rows are columns
        for (int r = 0; r < n; r++) {
            double g = Ai[r] - Aj[r];
            F[2 * r] += g * t0;
            F[2 * r + 1] += g * t1;
        }
        work += 4 * (uint64_t)n;
        x[bi] = 1; x[bj] = 0;
        e += bd;
        const int64_t tp = t % period, ten = tenure * (tp > 0 ? ruler[(tp - 1) * 15 / period] : 1);
        until[bi] = t + 1 + (int64_t)llround(0.7 * (double)ten);
        until[bj] = t + 1 + ten;
        if (e < lo) {
            lo = e;
            for (int r = 0; r < n; r++) xbest[r] = x[r];
            work += n;
        }
    }
    *it = t; *energy = e; *best = lo; *ops += work;
}
