// AVX2 pass for spins (included by spin.c), over one chunk of spins [j, end), a multiple of 16: a group of 16
// spins = 4 float64 vectors of local fields -> 2 float32 score vectors of 8. Subtracts si * Ji from phi and returns
// the largest score s_k phi_k + nz_k * inv.
static inline float spin_chunk(const double *Ji, double *phi, const float *s, const float *nz, int j, int end,
                               double si, float inv) {
    const __m256 vinv = _mm256_set1_ps(inv);
    __m256 b0 = _mm256_set1_ps(-__builtin_inff()), b1 = b0;
#define UPD(D, OP, O) __m256d D = OP(_mm256_loadu_pd(phi + k + O), _mm256_loadu_pd(Ji + k + O)); _mm256_storeu_pd(phi + k + O, D);
#define CV8(DA, DB) _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(DA)), _mm256_cvtpd_ps(DB), 1)
#define SC(DA, DB, O) FMA8(_mm256_loadu_ps(nz + k + O), vinv, _mm256_mul_ps(_mm256_loadu_ps(s + k + O), CV8(DA, DB)))
#define CHUNK(OP) \
    for (int k = j; k < end; k += 16) { \
        UPD(D0, OP, 0) UPD(D1, OP, 4) UPD(D2, OP, 8) UPD(D3, OP, 12) \
        b0 = _mm256_max_ps(b0, SC(D0, D1, 0)); b1 = _mm256_max_ps(b1, SC(D2, D3, 8)); \
    }
    if (si > 0) { CHUNK(_mm256_sub_pd) } else { CHUNK(_mm256_add_pd) }
#undef CHUNK
#undef SC
#undef CV8
#undef UPD
    return hmax8(_mm256_max_ps(b0, b1));
}
