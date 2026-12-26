// NEON pass for spins (included by spin.c), over one chunk of spins [j, end), a multiple of 16: a group of 16
// spins = 8 float64 vectors of local fields -> 4 float32 score vectors. Subtracts si * Ji from phi and returns the
// largest score s_k phi_k + nz_k * inv.
static inline float spin_chunk(const double *Ji, double *phi, const float *s, const float *nz, int j, int end,
                               double si, float inv) {
    const float32x4_t vinv = vdupq_n_f32(inv);
    float32x4_t b0 = vdupq_n_f32(-__builtin_inff()), b1 = b0, b2 = b0, b3 = b0;
#define UPD(D, OP, O) float64x2_t D = OP(vld1q_f64(phi + k + O), vld1q_f64(Ji + k + O)); vst1q_f64(phi + k + O, D);
#define SC(DA, DB, O) vfmaq_f32(vmulq_f32(vld1q_f32(s + k + O), vcvt_high_f32_f64(vcvt_f32_f64(DA), DB)), vld1q_f32(nz + k + O), vinv)
#define CHUNK(OP) \
    for (int k = j; k < end; k += 16) { \
        UPD(D0, OP, 0) UPD(D1, OP, 2) UPD(D2, OP, 4) UPD(D3, OP, 6) \
        UPD(D4, OP, 8) UPD(D5, OP, 10) UPD(D6, OP, 12) UPD(D7, OP, 14) \
        b0 = vmaxq_f32(b0, SC(D0, D1, 0)); b1 = vmaxq_f32(b1, SC(D2, D3, 4)); \
        b2 = vmaxq_f32(b2, SC(D4, D5, 8)); b3 = vmaxq_f32(b3, SC(D6, D7, 12)); \
    }
    if (si > 0) { CHUNK(vsubq_f64) } else { CHUNK(vaddq_f64) }
#undef CHUNK
#undef SC
#undef UPD
    return vmaxvq_f32(vmaxq_f32(vmaxq_f32(b0, b1), vmaxq_f32(b2, b3)));
}
