// PFA spin kernel (included by pfa.c): after flipping spin i, one pass over all spins updates every
// local field and finds the next spin to flip, argmax_j(-beta * dE_j + noise_j) (Gumbel-max sampling).
//
// State per spin j: phi_j = (h_j + sum_k J_jk s_k) / 2 in float64, and s_j as a float32 +-1. Then
// dE_j = -4 s_j phi_j, and:
//   - flipping spin i changes every phi_j by -s_i J_ij (s_i before the flip): one add or subtract of the
//     caller's coupling row, chosen once per flip; no spin load, no multiply, no copy of the couplings;
//   - phi_i itself does not change when spin i flips (only s_i does), and the fields never need updating;
//   - the selection score -beta * dE_j + noise_j, divided by 4 beta, is s_j phi_j + noise_j / (4 beta):
//     computed in float32 with one multiply and one fused multiply-add. Float32 changes a pick only if two
//     scores agree to about 7 digits, far below the noise scale.
// The noise is one Gumbel vector stored twice; each step reads it from a random offset (a cyclic shift), so every
// spin sees a new noise value at every step. A fixed shift of one per step would make the large noise values travel
// through the spin indices, which ties results to how the spins happen to be ordered.
// Selection keeps only a running maximum per chunk of 64 spins (8 vectors of fields on SVE); afterwards the winning
// chunk is rescored with the same operations to find the first spin that reaches the maximum.
// Tabu: for the tenure flips after a spin flips (default n/4), its dE is raised by lambda temperatures at the time
// of its flip (lambda / beta_i, default lambda = 3): its rate is divided by e^lambda right after the flip and by
// more as the anneal cools. This spreads the flips over more distinct spins, mostly while the anneal is still hot;
// a flip worth many more temperatures (such as stepping back down from an expensive climb) still wins. The penalty
// is applied by shifting the spin's stored field, phi~_i = phi_i - s_i * c_i with c_i = lambda / (4 beta) at the
// time of its flip, so the pass reads nothing extra; the anneal loop adds and removes the shift, O(1) per flip.
//
// The pass is flip_pass(), one version per SIMD path in spin_<path>.c. The NEON and x86 passes handle spins in
// groups of 16 and the last n mod 16 spins with tail_pass() below; the SVE pass covers the end with predicates, and
// the scalar pass is tail_pass() alone. Every path breaks argmax ties toward the smallest index (like numpy.argmax).

// Spins [j0, n) one at a time, same update and score as the SIMD groups; updates *bv, *bl on a strictly
// larger score.
static inline void tail_pass(const double *Ji, double *phi, const float *s, const float *nz, int j0, int n,
                             double si, float inv, float *bv, int *bl) {
    for (int j = j0; j < n; j++) {
        double p = phi[j] - Ji[j] * si;
        phi[j] = p;
        float v = FMAF(nz[j], inv, s[j] * (float)p);
        if (v > *bv) { *bv = v; *bl = j; }
    }
}

#include "common.c"
#include SPIN_PASS   // flip_pass()

// pen[j]: the shift c_j currently applied to phi[j] (0 when j is not tabu); last[j]: step of j's last flip;
// recent[t % tenure]: the spin flipped at step t.
// A negative tenure -c: each flip's tenure is drawn, c + 1 + rand(10) flips (as in Glover, Lu and Hao 2010). The
// spins to release are kept by the step they are released at, modulo c + 11, at most 10 to a step:
// rel[slot * 10 + k] the spin, rat[...] the step it flipped at (it is released only if it has not flipped since).
// The lowest state is kept for each half of the flips: sbest for the first, slate for the second.
PINNED
ANNEAL_ATTR static void anneal_loop(const double *J, double *phi, float *s, const float *noise, int n, long nflips,
                                    double beta_start, double beta_max, int bi, double *E_io, double *best_io,
                                    float *sbest, double *late_io, float *slate, double *marks,
                                    uint64_t seed,
                                    double lambda, int tenure, double *pen, long *last, int *recent, long *rat, int *rcnt,
                                    double asp) {
    double E = *E_io, best = *best_io, beta = beta_start, dbeta = (beta_max - beta_start) / (double)(nflips - 1);
    uint64_t x = seed | 1;   // xorshift64* generator for the offsets
    uint64_t y = (seed ^ 0x9E3779B97F4A7C15ULL) | 1;   // and for the drawn tenures
    const int c = tenure < 0 ? -tenure : 0, R = c + 11;
    int at_best = 0;         // the current state is the best one of this half and sbest does not hold it yet
    double low = E < asp ? E : asp;   // aspiration (drawn tenure only): the lowest energy a tabu flip must go below
    long t = 0;
    for (; t < nflips; t++) {
        if (cpu_deadline && !(t & 31) && cpu_expired()) break;
        if (t == 3 * nflips / 4) marks[1] = best;   // the half's lowest at three quarters
        if (t == nflips / 2) {   // the second half starts: its lowest state so far is the current one
            marks[0] = E;   // the energy at the half
            if (at_best) __builtin_memcpy(sbest, s, sizeof(float) * n);
            *best_io = best; best = E; sbest = slate; at_best = 1;
        }
        int i = bi; double si = (double)s[i];
        double phii = phi[i] + si * pen[i];   // true local field of i
        double dE = -4.0 * si * phii;
        if (at_best && dE >= 0.0) { __builtin_memcpy(sbest, s, sizeof(float) * n); at_best = 0; }   // leaving it
        E += dE;
        phi[i] = phii; pen[i] = 0.0; s[i] = -s[i];
        beta += dbeta;
        if (tenure > 0) {
            if (t >= tenure) {   // the spin flipped tenure steps ago leaves the tabu list, unless it flipped again since
                int j = recent[t % tenure];
                if (last[j] == t - tenure) { phi[j] += (double)s[j] * pen[j]; pen[j] = 0.0; }
            }
            pen[i] = lambda * 0.25 / beta; phi[i] -= (double)s[i] * pen[i];
            recent[t % tenure] = i; last[i] = t;
        } else if (tenure < 0) {
            const int at = (int)(t % R);
            for (int k = 0; k < rcnt[at]; k++) {   // the spins whose tenure ends at this step, unless they flipped again since
                const int j = recent[at * 10 + k];
                if (last[j] == rat[at * 10 + k]) { phi[j] += (double)s[j] * pen[j]; pen[j] = 0.0; }
            }
            rcnt[at] = 0;
            y ^= y >> 12; y ^= y << 25; y ^= y >> 27;
            const int to = (int)((t + c + 1 + (long)((((y * 2685821657736338717ULL) >> 32) * 10ULL) >> 32)) % R);
            pen[i] = lambda * 0.25 / beta; phi[i] -= (double)s[i] * pen[i];
            recent[to * 10 + rcnt[to]] = i; rat[to * 10 + rcnt[to]++] = t; last[i] = t;
        }
        if (E < best) { best = E; at_best = 1; }
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        int offset = (int)(((x * 2685821657736338717ULL) >> 32) * (uint64_t)n >> 32);   // uniform in [0, n)
        bi = flip_pass(J + (long)i * n, phi, s, noise + offset, n, si, (float)(0.25 / beta));
        if (asp < __builtin_inf() && tenure < 0) {   // aspiration: a tabu spin below the lowest, lower than the pass's
            if (E < low) low = E;
            double dbest = -4.0 * (double)s[bi] * (phi[bi] + (double)s[bi] * pen[bi]);
            for (int a = 0; a < R; a++)
                for (int k = 0; k < rcnt[a]; k++) {
                    const int j = recent[a * 10 + k];
                    if (last[j] != rat[a * 10 + k]) continue;   // flipped again since: listed at a later slot
                    const double d = -4.0 * (double)s[j] * (phi[j] + (double)s[j] * pen[j]);
                    if (E + d < low && d < dbest) { dbest = d; bi = j; }
                }
        }
    }
    if (at_best) __builtin_memcpy(sbest, s, sizeof(float) * n);
    if (t <= nflips / 2) { *best_io = best; __builtin_memcpy(slate, sbest, sizeof(float) * n); }
    for (int j = 0; j < n; j++) phi[j] += (double)s[j] * pen[j];   // leave the true local fields
    *E_io = E; *late_io = best;
}

// J: the n x n couplings, row-major; phi: n local fields / 2 (updated in place); s: n spins as float32 +-1
// (updated in place); noise: the noise vector stored twice (2n floats). The lowest state of the first half of the
// flips: sbest (n floats, in: the initial spins) and *best_io (in: the initial energy); of the second half, the
// state it starts from included: slate and *late_io (out). marks (out): the energy at the half of the flips and the
// second half's lowest at three quarters of them.
// beta rises linearly from beta_start to beta_max; seed: for the random noise offsets; tabu: penalty lambda in
// temperatures for the last tenure flips (tenure 0: no tabu; negative: drawn at each flip, see above).
// asp: aspiration for a drawn tenure (Lü, Glover and Hao 2010, an import): after each pass, a tabu spin whose flip
// takes the energy below the lowest of asp and the states met in this call is flipped next when its flip lowers the
// energy more than the pass's choice (O(tenure) a flip); +inf: none.
PINNED void pfa_anneal_spin_asp(const double *J, double *phi, float *s, const float *noise, int n, long nflips,
                     double beta_start, double beta_max, int bi, double *E_io, double *best_io, float *sbest,
                     double *late_io, float *slate, double *marks, uint64_t seed, double lambda, int tenure,
                     double asp) {
    double *pen = calloc(n, sizeof(double));
    long *last = malloc(sizeof(long) * n);
    const int R = tenure < 0 ? -tenure + 11 : 1;
    int *recent = malloc(sizeof(int) * (tenure > 0 ? tenure : 10 * R)), *rcnt = tenure < 0 ? calloc(R, sizeof(int)) : NULL;
    long *rat = tenure < 0 ? malloc(sizeof(long) * 10 * R) : NULL;
    for (int j = 0; j < n; j++) last[j] = -1;
    anneal_loop(J, phi, s, noise, n, nflips, beta_start, beta_max, bi, E_io, best_io, sbest, late_io, slate, marks,
                seed, lambda, tenure, pen, last, recent, rat, rcnt, asp);
    free(pen); free(last); free(recent); free(rat); free(rcnt);
}

// pfa_anneal_spin_asp without aspiration.
PINNED void pfa_anneal_spin(const double *J, double *phi, float *s, const float *noise, int n, long nflips,
                     double beta_start, double beta_max, int bi, double *E_io, double *best_io, float *sbest,
                     double *late_io, float *slate, double *marks, uint64_t seed, double lambda, int tenure) {
    pfa_anneal_spin_asp(J, phi, s, noise, n, nflips, beta_start, beta_max, bi, E_io, best_io, sbest, late_io, slate,
                        marks, seed, lambda, tenure, __builtin_inf());
}
