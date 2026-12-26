// UHPS spin kernel (included by uhps.c): after flipping spin i, one pass over all spins updates every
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
// Selection keeps only a running maximum per chunk of 64 spins; afterwards the winning chunk is rescored with the same
// operations to find the first spin that reaches the maximum.
// Tabu: for the tenure flips after a spin flips (default n/4), its dE is raised by lambda temperatures at the time
// of its flip (lambda / beta_i, default lambda = 3): its rate is divided by e^lambda right after the flip and by
// more as the anneal cools. This spreads the flips over more distinct spins, mostly while the anneal is still hot;
// a flip worth many more temperatures (such as stepping back down from an expensive climb) still wins. The penalty
// is applied by shifting the spin's stored field, phi~_i = phi_i - s_i * c_i with c_i = lambda / (4 beta) at the
// time of its flip, so the pass reads nothing extra; the anneal loop adds and removes the shift, O(1) per flip.
//
// The pass over one chunk of spins is spin_chunk(), one version per SIMD path in spin_<path>.c; flip_pass() below
// runs it over the chunks of the first n - n mod 16 spins, takes the last n mod 16 with tail_pass() and rescores the
// winning chunk one spin at a time. Every path gives the same scores, so ties go to the smallest index (like
// numpy.argmax).

// The score of spin j, in float32: s_j phi_j + nz_j inv, the multiply-add fused. Every path does these operations in
// this order (and updates phi_j by subtracting Ji_j si, an add or subtract of Ji_j), so all paths give bit-identical
// results.
static inline float spin_score(const double *phi, const float *s, const float *nz, float inv, int j) {
    return FMAF(nz[j], inv, s[j] * (float)phi[j]);
}

// Spins [j0, n) one at a time; updates *bv, *bl on a strictly larger score.
static inline void tail_pass(const double *Ji, double *phi, const float *s, const float *nz, int j0, int n,
                             double si, float inv, float *bv, int *bl) {
    for (int j = j0; j < n; j++) {
        phi[j] -= Ji[j] * si;
        const float v = spin_score(phi, s, nz, inv, j);
        if (v > *bv) { *bv = v; *bl = j; }
    }
}

#include "common.c"
#include SPIN_PASS   // spin_chunk(): the largest score of the spins [j, end), their fields updated

// Subtracts si * Ji from phi and returns the next spin, the first to reach max_j(s_j phi_j + nz_j * inv).
static inline int flip_pass(const double *Ji, double *phi, const float *s, const float *nz, int n, double si,
                            float inv) SVE_STREAMING {
    const int nv = n & ~15;   // the passes take 16 spins a step
    float bv = -__builtin_inff(); int bc = 0, bl = -1;
    for (int j = 0; j < nv; j += 64) {
        const float v = spin_chunk(Ji, phi, s, nz, j, j + 64 < nv ? j + 64 : nv, si, inv);
        if (v > bv) { bv = v; bc = j; }
    }
    tail_pass(Ji, phi, s, nz, nv, n, si, inv, &bv, &bl);
    if (bl >= 0) return bl;
    for (int k = bc; k < nv; k++) if (spin_score(phi, s, nz, inv, k) == bv) return k;
    __builtin_trap();
}

// A byte per coupling for the cold move. With at most 2^11 spins and |h| <= 2^19,
// |h + J s| <= 2^19 + 128 * 2^11 fits in the top 21 bits of a signed word.
// Require four neighbours per spin so that there is nothing to eliminate.
int uhps_spin_pack(const double *J, const double *h, int n, int8_t *out) {
    if (n < 64 || n > 2048) return 0;
    for (int i = 0; i < n; i++) {
        if (!(h[i] >= -524288 && h[i] <= 524288) || h[i] != (int)h[i]) return 0;
        int degree = 0;
        for (int j = 0; j < n; j++) {
            double v = J[i * n + j];
            if (!(v >= -128 && v <= 127) || v != (int)v) return 0;
            out[i * n + j] = (int8_t)v;
            degree += v != 0;
        }
        if (degree < 4) return 0;
    }
    return 1;
}

// The single pass that updates the gains also selects the next flip. A key's high bits hold
// -dE/2, its low bits a random rank. Scramble the ranks at every flip to break ties. The four
// vectors fit in 32 KiB for n <= 2048. Tabu tenures carry across calls on the same trajectory.
// best starts the trajectory on the first call and receives the slice's lowest state on every call.
PINNED double uhps_spin_cold(const int8_t *J, const double *h, int n, int *work, float *best, double *energy,
                            long flips, uint64_t seed, double low, int start) {
    const int R = 2048, mask = R - 1, tenure = n >= 100 ? n / 100 : 1;
    int *s = work, *key = s + n, *until = key + n, *index = until + n;
    if (start) {
        for (int i = 0; i < n; i++) { s[i] = (int)best[i]; index[i] = i; until[i] = 0; }
        rng_shuffle(&seed, index, n);
        *energy = 0;
        for (int k = 0; k < n; k++) {
            int i = index[k], p = (int)h[i];
            for (int j = 0; j < n; j++) p += J[i * n + j] * s[j];
            *energy += 0.5 * s[i] * (p + h[i]);
            key[i] = R * s[i] * p + k;
        }
    }
    double E = *energy, lowest = E;
    if (E < low) low = E;
    int i = 0, si = 0, at_best = 1;
    int t = 0;
    for (; t < flips; t++) {
        if (cpu_deadline && !(t & 31) && cpu_expired()) break;
        const int8_t *row = J + i * n;
        // A tabu move is allowed only if its gain beats this gap, whatever its rank.
        double gap = (E - low) / 2;
        int cutoff = gap >= INT_MAX / R ? INT_MAX : (int)gap * R + mask;
        // Flip the sign bit so that zero ranks below every allowed move.
        unsigned pick = 0, offset = (1u << 31) | rng_below(&seed, R);
        for (int j = 0; j < n; j++) {
            int v = key[j] - (2 * R * si) * s[j] * row[j];
            key[j] = v;
            unsigned allowed = (until[j] <= t) | (v > cutoff);
            unsigned score = (v ^ offset) & -allowed;
            if (score > pick) pick = score;
        }
        i = index[(pick ^ offset) & mask];
        int rank = key[i] & mask, gain = key[i] - rank;
        if (at_best && gain <= 0) {   // leaving the lowest, skip copies during a descent
            for (int j = 0; j < n; j++) best[j] = s[j];
            at_best = 0;
        }
        E -= 2 * (gain / R);
        if (E < low) low = E;
        if (E < lowest) { lowest = E; at_best = 1; }
        si = s[i]; s[i] = -si;
        key[i] = rank - gain;
        until[i] = t + tenure + 2 + rng_below(&seed, 10);
    }
    for (int j = 0; j < n; j++) {   // apply the last flip and rebase the release times
        key[j] -= (2 * R * si) * s[j] * J[i * n + j];
        until[j] = until[j] > t ? until[j] - t : 0;
        if (at_best) best[j] = s[j];
    }
    *energy = E;
    return lowest;
}

// Restore expired fields in insertion order, refreshing each sparse weight before
// applying the new penalty. The wheel wraps one step beyond the longest tenure.
static inline void spin_tabu(SoftTabu *a, long t, int i, double shift, double *phi, const float *s,
                            void (*refresh)(void *, int, double), void *ctx) {
    int expired[10], n = 0;
    if (a->wheel) {
        Releases *due = &a->wheel[t % a->size];
        for (int k = 0; k < due->n; k++)
            if (a->last[due->var[k]] == due->step[k]) expired[n++] = due->var[k];
        due->n = 0;
        int tenure = a->size - 10 + rng_below(&a->rng, 10);
        Releases *to = &a->wheel[(t + tenure) % a->size];
        to->var[to->n] = i; to->step[to->n++] = a->last[i] = t;
    } else {
        int j = soft_fifo(a, t, i);
        if (j >= 0) expired[n++] = j;
    }
    for (int k = 0; k < n; k++) {
        int j = expired[k];
        soft_release(a, j, j, phi, s);
        if (refresh) refresh(ctx, j, 4.0 * s[j] * phi[j]);
    }
    a->pen[i] = shift; phi[i] -= s[i] * shift;
}

// The lowest state is kept for each half of the flips: sbest for the first, slate for the second.
PINNED
ANNEAL_ATTR static void anneal_loop(const double *J, double *phi, float *s, const float *noise, int n, long nflips,
                                    double beta_start, double beta_max, int bi, double *E_io, double *best_io,
                                    float *sbest, double *late_io, float *slate, double *marks,
                                    uint64_t seed, double lambda, SoftTabu tabu, double asp) {
    double E = *E_io, beta = beta_start, dbeta = beta_step(beta_start, beta_max, nflips);
    uint64_t x = seed | 1;   // xorshift64* generator for the offsets
    double *pen = tabu.pen;
    Halves lows = halves(nflips, n, sizeof(*s), s, sbest, slate, best_io, marks, NULL);
    double low = E < asp ? E : asp;   // aspiration (drawn tenure only): the lowest energy a tabu flip must go below
    long t = 0;
    for (; t < nflips; t++) {
        if (cpu_deadline && !(t & 31) && cpu_expired()) break;
        half_mark(&lows, t, E);
        int i = bi; double si = (double)s[i];
        double phii = phi[i] + si * pen[i];   // true local field of i
        double dE = -4.0 * si * phii;
        E = half_move(&lows, E, dE);
        phi[i] = phii; pen[i] = 0.0; s[i] = -s[i];
        beta += dbeta;
        if (tabu.size) spin_tabu(&tabu, t, i, lambda * 0.25 / beta, phi, s, NULL, NULL);
        int offset = rng_below(&x, n);
        bi = flip_pass(J + (long)i * n, phi, s, noise + offset, n, si, (float)(0.25 / beta));
        if (asp < __builtin_inf() && tabu.wheel) {   // aspiration: a tabu spin below the lowest, lower than the pass's
            if (E < low) low = E;
            double dbest = -4.0 * (double)s[bi] * (phi[bi] + (double)s[bi] * pen[bi]);
            for (int a = 0; a < tabu.size; a++)
                for (int k = 0; k < tabu.wheel[a].n; k++) {
                    const int j = tabu.wheel[a].var[k];
                    if (tabu.last[j] != tabu.wheel[a].step[k]) continue;
                    const double d = -4.0 * (double)s[j] * (phi[j] + (double)s[j] * pen[j]);
                    if (E + d < low && d < dbest) { dbest = d; bi = j; }
                }
        }
    }
    for (int j = 0; j < n; j++) phi[j] += (double)s[j] * pen[j];   // leave the true local fields
    *E_io = E; *late_io = half_finish(&lows, t, HALF_REPEAT);
}

// J: the n x n couplings, row-major; phi: n local fields / 2 (updated in place); s: n spins as float32 +-1
// (updated in place); noise: the noise vector stored twice (2n floats). The lowest state of the first half of the
// flips: sbest (n floats, in: the initial spins) and *best_io (in: the initial energy); of the second half, the
// state it starts from included: slate and *late_io (out). marks (out): the energy at the half of the flips and the
// second half's lowest at three quarters of them.
// beta rises linearly from beta_start to beta_max; seed: for the random noise offsets; tabu: penalty lambda in
// temperatures for the last tenure flips (tenure 0: no tabu; negative: drawn at each flip, see soft_tabu).
// asp: aspiration for a drawn tenure: after each pass, a tabu spin whose flip
// takes the energy below the lowest of asp and the states met in this call is flipped next when its flip lowers the
// energy more than the pass's choice (O(tenure) a flip); +inf: none.
PINNED void uhps_anneal_spin_asp(const double *J, double *phi, float *s, const float *noise, int n, long nflips,
                     double beta_start, double beta_max, int bi, double *E_io, double *best_io, float *sbest,
                     double *late_io, float *slate, double *marks, uint64_t seed, double lambda, int tenure,
                     double asp) {
    SoftTabu tabu = soft_tabu(n, tenure, seed);
    anneal_loop(J, phi, s, noise, n, nflips, beta_start, beta_max, bi, E_io, best_io, sbest, late_io, slate, marks,
                seed, lambda, tabu, asp);
    soft_free(&tabu);
}

// uhps_anneal_spin_asp without aspiration.
PINNED void uhps_anneal_spin(const double *J, double *phi, float *s, const float *noise, int n, long nflips,
                     double beta_start, double beta_max, int bi, double *E_io, double *best_io, float *sbest,
                     double *late_io, float *slate, double *marks, uint64_t seed, double lambda, int tenure) {
    uhps_anneal_spin_asp(J, phi, s, noise, n, nflips, beta_start, beta_max, bi, E_io, best_io, sbest, late_io, slate,
                        marks, seed, lambda, tenure, __builtin_inf());
}
