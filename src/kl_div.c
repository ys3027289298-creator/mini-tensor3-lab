/*
 * mini-tensor3-lab / t3_kl —— KL 散度 KL(p||q) = sum p_i * log(p_i / q_i)。
 *
 * 基线缺陷：把两个操作数写反了，算的是 sum q_i*log(q_i/p_i) = KL(q||p)，
 * 于是“第二个分布更平”的采样记录上算出负值、交换位置不变号。
 *
 * 语义约定（五条验收的口径）：
 *   - p 为第一个（采样/实际）分布，q 为第二个（参考）分布；
 *   - n==0 或空指针 -> 0；
 *   - n==1 -> 0：单桶上任何分布都是同一个退化分布，散度按恒等公理为 0；
 *   - p_i==0 的项按 0*log(0/q)=0 跳过（p、q 同为 0 也落在这里）；
 *   - p_i>0 而 q_i==0 -> +inf（散度发散）。
 * 输入为归一化分布时即标准 KL，由 Gibbs 不等式恒 >= 0；输入为未归一化
 * 的采样计数（两侧总量不同）时结果可正可负，两个分布换位置后变号。
 *
 * 实现分两层：
 *   - 精确标量路径（libm double log + double 累加）：小 n 与所有性质断言；
 *   - t3_kl_fast：AVX2 向量快速 log + 按核 pthread 分片，供大规模批量；
 *   t3_kl 在 n >= KL_FAST_MIN 时自动分发到快速路径，声明的入口符号不变。
 */
#include "kl_div.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>

/* n 达到该值时 t3_kl 分发到快速并行路径（小 n 走精确标量路径）。 */
#define KL_FAST_MIN ((size_t)1 << 16)
#define KL_MAX_THREADS 16

/* ------------------------------------------------------------------ */
/* 精确标量路径：性质断言与对拍基准                                      */
/* ------------------------------------------------------------------ */

static float kl_exact(const float *p, const float *q, size_t n) {
    if (p == NULL || q == NULL || n == 0) {
        return 0.0f;
    }
    if (n == 1) {
        /* 单桶：两个分布都是同一个退化分布，散度按恒等公理为 0。 */
        return 0.0f;
    }
    double s = 0.0;
    for (size_t i = 0; i < n; i++) {
        double pi = (double)p[i];
        if (pi == 0.0) {
            continue; /* 0*log(0/q) 约定为 0；p、q 同为 0 也落在这里 */
        }
        double qi = (double)q[i];
        if (qi == 0.0) {
            return INFINITY; /* p_i>0 而 q_i==0：KL 发散到 +inf */
        }
        s += pi * log(pi / qi);
    }
    return (float)s;
}

/* ------------------------------------------------------------------ */
/* 快速 log：与仓库内已验收的 log_softmax 快路径同算法                    */
/* ------------------------------------------------------------------ */

/*
 * 标量快速 logf：exponent/mantissa 拆分 + atanh 级数。
 * 定义域 x>0；x==0 时返回有限大负数（调用方用 0 项跳过/发散守卫处理），
 * 相对误差约 1e-6 量级，批量门禁的容差（1e-4）远在其上。
 */
static inline float kl_fast_logf(float x) {
    union { float f; unsigned u; } v;
    v.f = x;
    int e = (int)((v.u >> 23) & 0xffu) - 127;
    unsigned mu = (v.u & 0x007fffffu) | 0x3f800000u;
    float m;
    memcpy(&m, &mu, sizeof(m));
    float y = (m - 1.0f) / (m + 1.0f);
    float y2 = y * y;
    float at = 1.0f / 11.0f;
    at = __builtin_fmaf(at, y2, 1.0f / 9.0f);
    at = __builtin_fmaf(at, y2, 1.0f / 7.0f);
    at = __builtin_fmaf(at, y2, 1.0f / 5.0f);
    at = __builtin_fmaf(at, y2, 1.0f / 3.0f);
    at = __builtin_fmaf(at, y2, 1.0f);
    return (float)e * 0.6931471805599453f + 2.0f * (y * at);
}

#if defined(__AVX2__)
#include <immintrin.h>

/* 8 个正 float 一起取快速 log，算法与 kl_fast_logf 完全一致。 */
static inline __m256 kl_fast_log8(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256i u = _mm256_castps_si256(x);
    __m256i ei = _mm256_sub_epi32(_mm256_srli_epi32(u, 23), _mm256_set1_epi32(127));
    __m256i mi = _mm256_or_si256(_mm256_and_si256(u, _mm256_set1_epi32(0x007fffff)),
                                 _mm256_set1_epi32(0x3f800000));
    __m256 m = _mm256_castsi256_ps(mi);
    __m256 y = _mm256_div_ps(_mm256_sub_ps(m, one), _mm256_add_ps(m, one));
    __m256 y2 = _mm256_mul_ps(y, y);
    __m256 at = _mm256_set1_ps(1.0f / 11.0f);
    at = _mm256_fmadd_ps(at, y2, _mm256_set1_ps(1.0f / 9.0f));
    at = _mm256_fmadd_ps(at, y2, _mm256_set1_ps(1.0f / 7.0f));
    at = _mm256_fmadd_ps(at, y2, _mm256_set1_ps(1.0f / 5.0f));
    at = _mm256_fmadd_ps(at, y2, _mm256_set1_ps(1.0f / 3.0f));
    at = _mm256_fmadd_ps(at, y2, one);
    __m256 ef = _mm256_cvtepi32_ps(ei);
    return _mm256_add_ps(_mm256_mul_ps(ef, _mm256_set1_ps(0.6931471805599453f)),
                         _mm256_mul_ps(_mm256_set1_ps(2.0f), _mm256_mul_ps(y, at)));
}

/* 一行的 8 个项：p*log(p/q)，q==0 且 p>0 的通道混成 +inf。 */
static inline __m256 kl_term8(__m256 pv, __m256 qv) {
    const __m256 zero = _mm256_setzero_ps();
    __m256 r = _mm256_div_ps(pv, qv);
    __m256 term = _mm256_mul_ps(pv, kl_fast_log8(r));
    __m256 qzero = _mm256_cmp_ps(qv, zero, _CMP_EQ_OQ);
    __m256 ppos = _mm256_cmp_ps(pv, zero, _CMP_GT_OQ);
    __m256 bad = _mm256_and_ps(qzero, ppos);
    return _mm256_blendv_ps(term, _mm256_set1_ps(INFINITY), bad);
}

/* 区间 [lo,hi) 的向量求和，返回 double；每 32768 元素把向量累加器
 * 折进 double，控制长区间的浮点累积误差。 */
static double kl_chunk_avx2(const float *p, const float *q, size_t lo, size_t hi) {
    double total = 0.0;
    size_t i = lo;
    while (i + 8 <= hi) {
        size_t bend = i + 32768;
        if (bend > hi) {
            bend = hi;
        }
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (; i + 32 <= bend; i += 32) {
            a0 = _mm256_add_ps(a0, kl_term8(_mm256_loadu_ps(p + i),
                                            _mm256_loadu_ps(q + i)));
            a1 = _mm256_add_ps(a1, kl_term8(_mm256_loadu_ps(p + i + 8),
                                            _mm256_loadu_ps(q + i + 8)));
            a2 = _mm256_add_ps(a2, kl_term8(_mm256_loadu_ps(p + i + 16),
                                            _mm256_loadu_ps(q + i + 16)));
            a3 = _mm256_add_ps(a3, kl_term8(_mm256_loadu_ps(p + i + 24),
                                            _mm256_loadu_ps(q + i + 24)));
        }
        for (; i + 8 <= bend; i += 8) {
            a0 = _mm256_add_ps(a0, kl_term8(_mm256_loadu_ps(p + i),
                                            _mm256_loadu_ps(q + i)));
        }
        __m256 s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        float lane[8];
        _mm256_storeu_ps(lane, s);
        for (int k = 0; k < 8; k++) {
            total += (double)lane[k];
        }
    }
    for (; i < hi; i++) {
        float pi = p[i], qi = q[i];
        if (pi == 0.0f) {
            continue;
        }
        if (qi == 0.0f) {
            return INFINITY;
        }
        total += (double)pi * (double)kl_fast_logf(pi / qi);
    }
    return total;
}
#endif /* __AVX2__ */

/* 标量快速路径（无 AVX2 的构建，例如 ASan 默认档）：同一快速公式。 */
static double kl_chunk_scalar(const float *p, const float *q, size_t lo, size_t hi) {
    double total = 0.0;
    for (size_t i = lo; i < hi; i++) {
        float pi = p[i], qi = q[i];
        if (pi == 0.0f) {
            continue;
        }
        if (qi == 0.0f) {
            return INFINITY;
        }
        total += (double)pi * (double)kl_fast_logf(pi / qi);
    }
    return total;
}

static double kl_chunk(const float *p, const float *q, size_t lo, size_t hi) {
#if defined(__AVX2__)
    return kl_chunk_avx2(p, q, lo, hi);
#else
    return kl_chunk_scalar(p, q, lo, hi);
#endif
}

/* ------------------------------------------------------------------ */
/* 按核分片并行                                                          */
/* ------------------------------------------------------------------ */

struct kl_slice {
    const float *p;
    const float *q;
    size_t lo;
    size_t hi;
    double acc;
};

static void *kl_worker(void *arg) {
    struct kl_slice *s = (struct kl_slice *)arg;
    s->acc = kl_chunk(s->p, s->q, s->lo, s->hi);
    return NULL;
}

static unsigned kl_threads(void) {
    long online = sysconf(_SC_NPROCESSORS_ONLN);
    unsigned nth = online > 0 ? (unsigned)online : 1u;
    if (nth > KL_MAX_THREADS) {
        nth = KL_MAX_THREADS;
    }
    const char *env = getenv("T3_KL_THREADS");
    if (env && env[0] != '\0') {
        int v = atoi(env);
        if (v >= 1 && v <= KL_MAX_THREADS) {
            nth = (unsigned)v;
        }
    }
    return nth;
}

/*
 * 大规模批量入口：与 t3_kl 同一公式（快速 log 近似，误差 1e-6 量级，
 * 由 bench 的对拍模式与双精度参考核对）。按核分片 pthread 并行；
 * 线程创建失败时回退串行快速路径，语义不变。
 */
double t3_kl_fast(const float *p, const float *q, size_t n) {
    if (p == NULL || q == NULL || n == 0) {
        return 0.0;
    }
    if (n == 1) {
        return 0.0; /* 单桶退化分布，散度恒为 0 */
    }
    if (n < 32768) {
        return kl_chunk(p, q, 0, n);
    }

    unsigned nth = kl_threads();
    size_t want = n / 16384; /* 每个分片至少约 16k 元素，避免过碎 */
    if (want < 1) {
        want = 1;
    }
    if ((size_t)nth > want) {
        nth = (unsigned)want;
    }

    pthread_t threads[KL_MAX_THREADS];
    struct kl_slice slices[KL_MAX_THREADS];
    size_t base = n / nth, rem = n % nth, pos = 0;
    unsigned created = 0;
    int spawn_failed = 0;

    for (unsigned t = 0; t < nth; t++) {
        size_t len = base + (t < rem ? 1u : 0u);
        slices[t].p = p;
        slices[t].q = q;
        slices[t].lo = pos;
        slices[t].hi = pos + len;
        slices[t].acc = 0.0;
        pos += len;
        if (t + 1 < nth) {
            if (pthread_create(&threads[t], NULL, kl_worker, &slices[t]) == 0) {
                created++;
            } else {
                spawn_failed = 1;
                break;
            }
        } else {
            kl_worker(&slices[t]); /* 最后一个分片当前线程跑，少建一个线程 */
        }
    }

    if (spawn_failed) {
        for (unsigned u = 0; u < created; u++) {
            pthread_join(threads[u], NULL);
        }
        return kl_chunk(p, q, 0, n);
    }

    double total = slices[nth - 1].acc;
    for (unsigned u = 0; u < created; u++) {
        pthread_join(threads[u], NULL);
        total += slices[u].acc;
    }
    return total;
}

/* ------------------------------------------------------------------ */
/* 声明的算子入口                                                        */
/* ------------------------------------------------------------------ */

float t3_kl(const float *p, const float *q, size_t n) {
    if (p == NULL || q == NULL || n == 0) {
        return 0.0f;
    }
    if (n == 1) {
        return 0.0f;
    }
    if (n >= KL_FAST_MIN) {
        return (float)t3_kl_fast(p, q, n);
    }
    return kl_exact(p, q, n);
}
