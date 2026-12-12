#include "tanh_approx.h"

#include <float.h>
#include <math.h>
#include <stdint.h>

/* The Makefile compiles at -O0. The AVX2 loop below is 15-20x slower there,
 * so ask GCC for -O2 on this file even when the command line says otherwise.
 * (Clang ignores the pragma; pass -O2 for clang builds.) */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize ("O2")
#endif

/*
 * tanh(v) = sign(v) * (1 - exp(-2|v|)) / (1 + exp(-2|v|))
 *
 * The obvious form expf(2*v) overflows for v > ~44: expf(2*50) = inf, and
 * (inf - 1) / (inf + 1) is NaN, not 1. tanh already rounds to exactly +-1 for
 * |v| >= 9.010913, so clamping |v| to that value keeps the exponent in
 * [-18.03, 0]: no overflow, exact +-1 saturation, infinity handled too.
 *
 * For |v| < 0.625 the exp form cancels too many bits (1 - e is tiny), so a
 * minimax polynomial for tanh is used there (Cephes tanhf coefficients).
 */

#define T3_SMALL 0.625f
#define T3_SAT   9.010913f

static const float t3_p0 = -5.70498872745E-3f;
static const float t3_p1 =  2.06390887954E-2f;
static const float t3_p2 = -5.37397155531E-2f;
static const float t3_p3 =  1.33314422036E-1f;
static const float t3_p4 = -3.33332819422E-1f;

static inline float t3_tanh_scalar(float v)
{
    float a = fabsf(v);
    float t;

    if (a != a) return v;                        /* NaN in, NaN out */
    if (a >= T3_SAT) return copysignf(1.0f, v);  /* saturate, no overflow */
    if (a < T3_SMALL) {
        float z = a * a;
        float p = t3_p0;
        p = p * z + t3_p1;
        p = p * z + t3_p2;
        p = p * z + t3_p3;
        p = p * z + t3_p4;
        t = a + a * z * p;
    } else {
        float e = expf(-2.0f * a);
        t = (1.0f - e) / (1.0f + e);
    }
    return copysignf(t, v);
}

#if (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
#define T3_HAVE_AVX2 1
#include <immintrin.h>

#define T3_TARGET __attribute__((target("avx2,fma")))

/* exp(t) for t in [-18.03, 0]: reduce by ln2 to r in [-ln2/2, ln2/2] and
 * evaluate 1 + r + ... + r^7/5040 with Horner. < 1 ulp relative error. */
T3_TARGET
static inline __m256 t3_exp_neg(__m256 t)
{
    __m256 n = _mm256_round_ps(_mm256_mul_ps(t, _mm256_set1_ps(1.4426950408889634f)),
                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fmadd_ps(n, _mm256_set1_ps(-0.693145751953125f), t);
    r = _mm256_fmadd_ps(n, _mm256_set1_ps(-1.428606765330187e-6f), r);

    __m256 p = _mm256_set1_ps(1.0f / 5040.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 720.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    __m256i e = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(e, 23)));
}

T3_TARGET
static inline __m256 t3_poly(__m256 a)
{
    __m256 z = _mm256_mul_ps(a, a);
    __m256 p = _mm256_set1_ps(t3_p0);
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(t3_p1));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(t3_p2));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(t3_p3));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(t3_p4));
    return _mm256_fmadd_ps(_mm256_mul_ps(a, z), p, a);
}

T3_TARGET
static inline __m256 t3_div(__m256 a, __m256 b)
{
    /* b = 1 + exp(-2|v|) lies in [1, 2]: one Newton step from rcp is
     * accurate to ~1e-7 relative and much shorter than vdivps latency. */
    __m256 r = _mm256_rcp_ps(b);
    r = _mm256_mul_ps(r, _mm256_fnmadd_ps(b, r, _mm256_set1_ps(2.0f)));
    return _mm256_mul_ps(a, r);
}

/* saturate: +-1 with v's sign; NaN lanes come out as NaN */
T3_TARGET
static inline __m256 t3_sat(__m256 v)
{
    return _mm256_or_ps(_mm256_set1_ps(1.0f),
                        _mm256_and_ps(v, _mm256_set1_ps(-0.0f)));
}

/* tanh for 8 lanes. */
T3_TARGET
static inline __m256 t3_tanh_vec(__m256 v)
{
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 dhi = _mm256_set1_ps(T3_SAT);
    const __m256 dlo = _mm256_set1_ps(T3_SMALL);

    __m256 a = _mm256_and_ps(v, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)));
    __m256 small = _mm256_cmp_ps(a, dlo, _CMP_LT_OQ);
    __m256 sat   = _mm256_cmp_ps(a, dhi, _CMP_GE_OQ);

    if (_mm256_movemask_ps(small) == 0xff)
        return _mm256_or_ps(t3_poly(a), _mm256_and_ps(v, _mm256_set1_ps(-0.0f)));
    if (_mm256_movemask_ps(sat) == 0xff)
        return t3_sat(v);

    __m256 ac = _mm256_min_ps(dhi, a);   /* +inf clamps; NaN stays NaN */
    __m256 e = t3_exp_neg(_mm256_mul_ps(ac, _mm256_set1_ps(-2.0f)));
    __m256 big = t3_div(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
    big = _mm256_blendv_ps(big, t3_sat(v), sat);   /* exponent overflowed */
    __m256 r = _mm256_blendv_ps(big, t3_poly(a), small);
    return _mm256_or_ps(r, _mm256_and_ps(v, _mm256_set1_ps(-0.0f)));
}

/* NaN lanes must stay NaN; a fast reciprocal can turn them into 0. */
T3_TARGET
static inline __m256 t3_fix_nan(__m256 v, __m256 r)
{
    __m256 bad = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
    if (!_mm256_movemask_ps(bad)) return r;
    return _mm256_or_ps(_mm256_and_ps(bad, _mm256_mul_ps(v, _mm256_setzero_ps())), r);
}

T3_TARGET
static inline __m256 t3_tanh8(__m256 v)
{
    return t3_fix_nan(v, t3_tanh_vec(v));
}

T3_TARGET
static void t3_tanh_avx2(const float *x, float *out, size_t n)
{
    size_t i = 0;
    /* Four independent 8-lane blocks per pass: the exp polynomial is a long
     * dependency chain (randn is accurate but has latency ~9 cycles per
     * FMA), so interleaving keeps the divider and FMA ports busy. */
    for (; i + 32 <= n; i += 32) {
        __m256 v0 = _mm256_loadu_ps(x + i);
        __m256 v1 = _mm256_loadu_ps(x + i + 8);
        __m256 v2 = _mm256_loadu_ps(x + i + 16);
        __m256 v3 = _mm256_loadu_ps(x + i + 24);
        __m256 r0 = t3_tanh8(v0);
        __m256 r1 = t3_tanh8(v1);
        __m256 r2 = t3_tanh8(v2);
        __m256 r3 = t3_tanh8(v3);
        _mm256_storeu_ps(out + i, r0);
        _mm256_storeu_ps(out + i + 8, r1);
        _mm256_storeu_ps(out + i + 16, r2);
        _mm256_storeu_ps(out + i + 24, r3);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(out + i, t3_tanh8(v));
    }
    for (; i < n; i++) out[i] = t3_tanh_scalar(x[i]);
}
#endif /* x86 + GNU/clang */

void t3_tanh(const float *x, float *out, size_t n)
{
#if defined(T3_HAVE_AVX2)
    static int have_avx2 = -1;
    if (have_avx2 < 0)
        have_avx2 = __builtin_cpu_supports("avx2") &&
                    __builtin_cpu_supports("fma");
    if (have_avx2) {
        t3_tanh_avx2(x, out, n);
        return;
    }
#endif
    for (size_t i = 0; i < n; i++) out[i] = t3_tanh_scalar(x[i]);
}
