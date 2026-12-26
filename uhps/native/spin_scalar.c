// Scalar pass for spins (included by spin.c), for targets without a SIMD path, over one chunk of spins [j, end)
// one at a time: subtracts si * Ji from phi and returns the largest score s_k phi_k + nz_k * inv.
static inline float spin_chunk(const double *Ji, double *phi, const float *s, const float *nz, int j, int end,
                               double si, float inv) {
    float v = -__builtin_inff(); int at = -1;
    tail_pass(Ji, phi, s, nz, j, end, si, inv, &v, &at);
    return v;
}
