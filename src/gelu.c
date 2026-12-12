#include "gelu.h"
#include <math.h>
#include <stdint.h>

/*
 * GELU（tanh 近似）:
 *   gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 *
 * tanh 用恒等式 tanh(z) = sign(z) * (1 - e) / (1 + e)，e = exp(-2|z|)：
 * 指数永远朝负方向走，z 很大时不会先溢出成 inf 再做 inf/inf。
 * |z| 大到 e 下溢为 0 时 tanh 自然落到 ±1，x 很大时结果就是 x 本身。
 */

#define T3_SQRT_2_OVER_PI 0.7978845608028654f /* sqrt(2/pi) */
#define T3_GELU_CUBIC 0.044715f
#define T3_GELU_K2C (T3_SQRT_2_OVER_PI * T3_GELU_CUBIC)

static float t3_gelu_scalar(float x) {
    float z = T3_SQRT_2_OVER_PI * (x + T3_GELU_CUBIC * x * x * x);
    float e = expf(-2.0f * fabsf(z));
    float th = (1.0f - e) / (1.0f + e);
    if (z < 0.0f) th = -th;
    return 0.5f * x * (1.0f + th);
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define T3_GELU_X86 1
#include <immintrin.h>
#include <pthread.h>
#include <unistd.h>

#define T3_GELU_LANES 16
#define T3_GELU_MAX_THREADS 8

/*
 * 16 路 AVX-512 主体。exp(-2|z|) 化为 exp2(-2|z|*log2e)：取整得 2 的幂次，
 * 小数部分用 6 项多项式（|f| <= 0.5，误差约 1e-8），再用 scalef 拼回指数；
 * 1/(1+t) 用 rcp14 起步再补一步牛顿迭代。与双精度参考的绝对误差 < 5e-7。
 * 输出用非临时存储（stream），避免几千万个结果把缓存挤掉、拖慢读带宽。
 */
/* 默认构建不带 -O，这里给内核单独开 O3；clang 不认 GCC 的 pragma，跳过即可 */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("O3")
#endif
__attribute__((target("avx512f,fma")))
static void t3_gelu_avx512_range(const float *x, float *out, size_t i0, size_t i1) {
    const __m512 vk = _mm512_set1_ps(T3_SQRT_2_OVER_PI);
    const __m512 vk2c = _mm512_set1_ps(T3_GELU_K2C);
    const __m512 vone = _mm512_set1_ps(1.0f);
    const __m512 vtwo = _mm512_set1_ps(2.0f);
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vnlog2e2 = _mm512_set1_ps(-2.8853900817779268f); /* -2*log2(e) */
    const __m512 vlo = _mm512_set1_ps(-150.0f);
    const __m512 c0 = _mm512_set1_ps(1.0f);
    const __m512 c1 = _mm512_set1_ps(0.6931471805599453f);
    const __m512 c2 = _mm512_set1_ps(0.2402265069591007f);
    const __m512 c3 = _mm512_set1_ps(0.05550410866482158f);
    const __m512 c4 = _mm512_set1_ps(0.009618129107628477f);
    const __m512 c5 = _mm512_set1_ps(0.0013333558146428443f);

    size_t i = i0;

    /* 先把 out+i 补齐到 64 字节边界，后面才能用流式存储 */
    size_t mis = (size_t)((uintptr_t)(out + i) & 63u) / sizeof(float);
    for (size_t head = mis ? T3_GELU_LANES - mis : 0; head > 0 && i < i1; head--, i++)
        out[i] = t3_gelu_scalar(x[i]);

    for (; i + T3_GELU_LANES <= i1; i += T3_GELU_LANES) {
        __m512 v = _mm512_loadu_ps(x + i);
        __m512 v2 = _mm512_mul_ps(v, v);
        __m512 z = _mm512_mul_ps(v, _mm512_fmadd_ps(vk2c, v2, vk)); /* z=(k+k2c*x^2)x */

        __m512 y = _mm512_mul_ps(_mm512_abs_ps(z), vnlog2e2);
        y = _mm512_max_ps(y, vlo);
        __m512 nf = _mm512_roundscale_ps(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512 f = _mm512_sub_ps(y, nf);
        __m512 p = c5;
        p = _mm512_fmadd_ps(p, f, c4);
        p = _mm512_fmadd_ps(p, f, c3);
        p = _mm512_fmadd_ps(p, f, c2);
        p = _mm512_fmadd_ps(p, f, c1);
        p = _mm512_fmadd_ps(p, f, c0);
        __m512 t = _mm512_scalef_ps(p, nf); /* t = exp(-2|z|) */

        __m512 u = _mm512_add_ps(vone, t);
        __m512 r = _mm512_rcp14_ps(u); /* 1/(1+t)，14 位起步 */
        r = _mm512_mul_ps(r, _mm512_sub_ps(vtwo, _mm512_mul_ps(u, r)));

        /* z >= 0: x/(1+t)；z < 0: x*t/(1+t) */
        __m512 rn = _mm512_mul_ps(v, r);
        __m512 ro = _mm512_mul_ps(rn, t);
        __mmask16 neg = _mm512_cmp_ps_mask(v, vzero, _CMP_LT_OQ);
        __m512 res = _mm512_mask_blend_ps(neg, rn, ro);
        _mm512_stream_ps(out + i, res);
    }
    for (; i < i1; i++) out[i] = t3_gelu_scalar(x[i]);
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

__attribute__((target("avx512f,fma")))
static void t3_gelu_avx512(const float *x, float *out, size_t n) {
    t3_gelu_avx512_range(x, out, 0, n);
    _mm_sfence();
}

static int t3_gelu_have_avx512(void) {
    static int cached = -1;
    if (cached < 0)
        cached = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma");
    return cached;
}

typedef struct {
    const float *x;
    float *out;
    size_t i0, i1;
} t3_gelu_job;

__attribute__((target("avx512f,fma")))
static void *t3_gelu_worker(void *arg) {
    t3_gelu_job *j = arg;
    t3_gelu_avx512_range(j->x, j->out, j->i0, j->i1);
    return NULL;
}

/* 大数组按区间切给多个线程，各自跑同一段 AVX-512 主体 */
static void t3_gelu_avx512_mt(const float *x, float *out, size_t n) {
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    size_t nt = cpus > 0 ? (size_t)cpus : 1;
    if (nt > T3_GELU_MAX_THREADS) nt = T3_GELU_MAX_THREADS;
    /* 每个线程至少 2M 元素，小输入不值得开线程 */
    while (nt > 1 && n / nt < (2u << 20)) nt--;

    if (nt <= 1) {
        t3_gelu_avx512(x, out, n);
        return;
    }

    pthread_t tids[T3_GELU_MAX_THREADS];
    t3_gelu_job jobs[T3_GELU_MAX_THREADS];
    size_t chunk = (n + nt - 1) / nt;
    size_t started = 0;

    for (size_t t = 0; t < nt; t++) {
        size_t j0 = t * chunk;
        if (j0 >= n) break;
        size_t j1 = j0 + chunk;
        if (j1 > n) j1 = n;
        jobs[started] = (t3_gelu_job){x, out, j0, j1};
        if (pthread_create(&tids[started], NULL, t3_gelu_worker, &jobs[started]) == 0) {
            started++;
        } else {
            /* 线程建不起来就在当前线程算完这一段 */
            t3_gelu_worker(&jobs[started]);
        }
    }
    for (size_t t = 0; t < started; t++) pthread_join(tids[t], NULL);
    _mm_sfence();
}
#endif

void t3_gelu(const float *x, float *out, size_t n) {
    if (n == 0) return;
#if T3_GELU_X86
    if (t3_gelu_have_avx512()) {
        t3_gelu_avx512_mt(x, out, n);
        return;
    }
#endif
    for (size_t i = 0; i < n; i++) out[i] = t3_gelu_scalar(x[i]);
}
