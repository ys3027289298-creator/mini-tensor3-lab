#include "mse.h"

#if (defined(__x86_64__) || defined(__i386__)) && !defined(T3_MSE_NO_SIMD)
#define T3_X86 1
#include <immintrin.h>
#endif

/* 本仓库 Makefile 默认以 -O0 编译；这里把本文件的热循环提到 O2，
   否则 -O0 下标量收尾就够吃掉 40M 的时间预算。 */
#if defined(__GNUC__) && !defined(__clang__)
#define T3_OPT_O2 __attribute__((optimize("O2")))
#else
#define T3_OPT_O2
#endif

/* 双精度标量累加。n 很大时 float 平方和会饱和在 2^29 附近，
   相邻项被舍入掉；这里用 double，并且每 1024 项取一次部分和，
   部分和数量增长很慢，长序列误差不随 n 线性堆高。
   两条累加链交替，编译器可以把内层循环向量化而不改累加顺序。 */
T3_OPT_O2
static double mse_sharded(const float *a, const float *b, size_t n) {
    enum { SHARD = 1024 };
    double parts[8] = {0};
    size_t used = 0;
    for (size_t i = 0; i < n; i += SHARD) {
        size_t end = i + SHARD < n ? i + SHARD : n;
        double s0 = 0.0, s1 = 0.0;
        size_t k = i;
        for (; k + 2 <= end; k += 2) {
            double d0 = (double)a[k] - (double)b[k];
            double d1 = (double)a[k + 1] - (double)b[k + 1];
            s0 += d0 * d0;
            s1 += d1 * d1;
        }
        for (; k < end; k++) {
            double d = (double)a[k] - (double)b[k];
            s0 += d * d;
        }
        double s = s0 + s1;
        if (used < 8) parts[used++] = s;
        else parts[7] += s;
    }
    double total = 0.0;
    for (size_t k = 0; k < used; k++) total += parts[k];
    return total;
}

#if defined(T3_X86)
/* 先把 a、b 转成 double 再相减，避免大数相近时在 float 里丢精度。
   n 是四千万时要求 ~0.7ns/元素，标量双精度做不到，这里用 AVX-512。 */
T3_OPT_O2
__attribute__((target("avx512f,fma")))
static double mse_avx512(const float *a, const float *b, size_t n) {
    __m512d acc0 = _mm512_setzero_pd();
    __m512d acc1 = _mm512_setzero_pd();
    __m512d acc2 = _mm512_setzero_pd();
    __m512d acc3 = _mm512_setzero_pd();
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512d a0 = _mm512_cvtps_pd(_mm256_loadu_ps(a + i));
        __m512d a1 = _mm512_cvtps_pd(_mm256_loadu_ps(a + i + 8));
        __m512d a2 = _mm512_cvtps_pd(_mm256_loadu_ps(a + i + 16));
        __m512d a3 = _mm512_cvtps_pd(_mm256_loadu_ps(a + i + 24));
        __m512d b0 = _mm512_cvtps_pd(_mm256_loadu_ps(b + i));
        __m512d b1 = _mm512_cvtps_pd(_mm256_loadu_ps(b + i + 8));
        __m512d b2 = _mm512_cvtps_pd(_mm256_loadu_ps(b + i + 16));
        __m512d b3 = _mm512_cvtps_pd(_mm256_loadu_ps(b + i + 24));
        __m512d d0 = _mm512_sub_pd(a0, b0);
        __m512d d1 = _mm512_sub_pd(a1, b1);
        __m512d d2 = _mm512_sub_pd(a2, b2);
        __m512d d3 = _mm512_sub_pd(a3, b3);
        acc0 = _mm512_fmadd_pd(d0, d0, acc0);
        acc1 = _mm512_fmadd_pd(d1, d1, acc1);
        acc2 = _mm512_fmadd_pd(d2, d2, acc2);
        acc3 = _mm512_fmadd_pd(d3, d3, acc3);
    }
    for (; i + 16 <= n; i += 16) {
        __m512d d0 = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(a + i)),
                                   _mm512_cvtps_pd(_mm256_loadu_ps(b + i)));
        __m512d d1 = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(a + i + 8)),
                                   _mm512_cvtps_pd(_mm256_loadu_ps(b + i + 8)));
        acc0 = _mm512_fmadd_pd(d0, d0, acc0);
        acc1 = _mm512_fmadd_pd(d1, d1, acc1);
    }
    double s = _mm512_reduce_add_pd(acc0) + _mm512_reduce_add_pd(acc1)
             + _mm512_reduce_add_pd(acc2) + _mm512_reduce_add_pd(acc3);
    for (; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        s += d * d;
    }
    return s;
}
#endif

T3_OPT_O2
float t3_mse(const float *a, const float *b, size_t n) {
    if (n == 0) return 0.0f;
    double s;
#if T3_X86
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma"))
        s = mse_avx512(a, b, n);
    else
        s = mse_sharded(a, b, n);
#else
    s = mse_sharded(a, b, n);
#endif
    /* 除以个数：结果不随 n 变化，且与 a、b 的次序无关 */
    return (float)(s / (double)n);}
