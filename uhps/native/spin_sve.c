// SVE pass for spins (included by spin.c), vector-length agnostic, over one chunk of spins [j, end): a group is 2
// float64 vectors of local fields = one float32 score vector, predicates cover the end of the chunk. Subtracts
// si * Ji from phi and returns the largest score s_k phi_k + nz_k * inv.
static inline float spin_chunk(const double *Ji, double *phi, const float *s, const float *nz, int j, int end,
                               double si, float inv) SVE_STREAMING {
    const int64_t VL = (int64_t)svcntd(), END = end;
    const svbool_t all64 = svptrue_b64();
    const svfloat32_t vinv = svdup_f32(inv);
    svfloat32_t B = svdup_f32(-__builtin_inff());
#define CHUNK(OP) \
    for (int64_t k = j; k < END; k += 2 * VL) { \
        const svbool_t p0 = svwhilelt_b64(k, END), p1 = svwhilelt_b64(k + VL, END), pf = svwhilelt_b32(k, END); \
        const svfloat64_t D0 = OP(p0, svld1(p0, phi + k), svld1(p0, Ji + k)); \
        const svfloat64_t D1 = OP(p1, svld1(p1, phi + k + VL), svld1(p1, Ji + k + VL)); \
        svst1(p0, phi + k, D0); svst1(p1, phi + k + VL, D1); \
        B = svmax_m(pf, B, svmla_x(pf, svmul_x(pf, svld1(pf, s + k), \
            svuzp1(svcvt_f32_f64_x(all64, D0), svcvt_f32_f64_x(all64, D1))), svld1(pf, nz + k), vinv)); \
    }
    if (si > 0) { CHUNK(svsub_x) } else { CHUNK(svadd_x) }
#undef CHUNK
    return svmaxv(svptrue_b32(), B);
}
