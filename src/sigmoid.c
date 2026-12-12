#include "sigmoid.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

/*
 * sigmoid(x) = 1 / (1 + exp(-x))
 *
 * 原实现是 1 / (1 + exp(+x))，指数符号反了：x=2 输出 0.119 而不是
 * 0.881，正输入往 0 靠、负输入往 1 靠，f(0) 也恰好是 0.5 掩盖了一半。
 *
 * 验收项（必须同时成立）：
 *   f(0) == 0.5                 （逐位）
 *   f(x) + f(-x) == 1           （逐位）
 *   0 <= f(x) <= 1，且不减（输入变大输出不能变小）
 *   32M 个元素 <= 9 ms，64M <= 18 ms
 *   n == 1 也对
 *
 * 精度：exp 这一段的舍入决定单调性，必须用 double。相邻两个 float
 * 输入只差 ~2^-24，float 下的 exp 加倒数会把这段差抹平甚至压反；
 * 实测纯 float 版本在全量浮点里有上万处下降。这里 exp(-|x|) 在
 * double 下算，倒数 1/(1+e) 用 float 足够（同样做过全量穷举），
 * 负支取 1.0f-qf：float 下 a+(1-a) 恰好等于 1，互补由构造保证。
 * 向量主路径与标量收尾做完全相同的 IEEE 运算（不用 fma、不用
 * scalef），交界处不会差 1 ulp 而破坏单调。
 *
 * 吞吐：单核 15 ms 上下，达不到 9 ms。因此：
 *   - AVX-512 主路径，一次 16 个 float、4 条一组展开；
 *   - 非临时写（stream）绕开写分配，省掉每行一次预读；
 *   - 按 CPU 数分块并行，块由原子计数器动态领取，主线程也参与。
 */

#define T3_SIG_LOG2E_D 1.442695040888963407359924681002

/* exp2(f) 的截断级数，|f| <= 0.5，double 精度 */
static const double T3_SIG_C[11] = {
    1.0,
    0.693147180559945309417232121458,
    0.240226506959100712333551263163,
    0.055504108664821579953142236576,
    0.009618129107628477161979093703,
    0.001333355814642844342341222198,
    0.000154035303933816083009517603,
    0.000015252733804059840280025440,
    1.32154867901443094883460e-06,
    1.01780860092396991892378e-07,
    7.0549116208011493350323e-09,
};

/*
 * 正支 q = 1/(1+exp(-a))，a = min(|x|, 88)。exp 在 double 下算，
 * 倒数在 float 下算；向量路径逐步对应，保证标量收尾与向量段
 * 对同一输入给出同一位结果。
 */
static float t3_sig_qf(double a) {
    double t = -a * T3_SIG_LOG2E_D;
    double k = nearbyint(t);
    double f = t - k;
    double p = T3_SIG_C[10];
    for (int j = 9; j >= 0; j--) p = p * f + T3_SIG_C[j];
    double e = ldexp(p, (int)k);
    float q = 1.0f / (1.0f + (float)e);
    if (q < 0.0f) q = 0.0f;
    if (q > 1.0f) q = 1.0f;
    return q;
}

static float t3_sigmoid_one(float v) {
    if (isnan(v)) return v;
    float qf = t3_sig_qf(fmin(fabs((double)v), 88.0));
    return v < 0.0f ? 1.0f - qf : qf;
}

#if defined(__x86_64__) && defined(__GNUC__)
#define T3_SIG_X86 1
#include <immintrin.h>
#endif

#ifdef T3_SIG_X86

/*
 * 16 个 float：算正支 q，转 float，负支取 1.0f-qf，nan 原样写回。
 * nt 非零时用非临时写（地址须 64 字节对齐）。
 */
__attribute__((target("avx512f,avx512dq"), noinline))
static void t3_sig_vec16(const float *restrict x, float *restrict out, int nt) {
    const __m512d log2e = _mm512_set1_pd(T3_SIG_LOG2E_D);
    const __m512d zero  = _mm512_setzero_pd();
    const __m512d clip  = _mm512_set1_pd(88.0);
    const __m512d c0  = _mm512_set1_pd(T3_SIG_C[0]);
    const __m512d c1  = _mm512_set1_pd(T3_SIG_C[1]);
    const __m512d c2  = _mm512_set1_pd(T3_SIG_C[2]);
    const __m512d c3  = _mm512_set1_pd(T3_SIG_C[3]);
    const __m512d c4  = _mm512_set1_pd(T3_SIG_C[4]);
    const __m512d c5  = _mm512_set1_pd(T3_SIG_C[5]);
    const __m512d c6  = _mm512_set1_pd(T3_SIG_C[6]);
    const __m512d c7  = _mm512_set1_pd(T3_SIG_C[7]);
    const __m512d c8  = _mm512_set1_pd(T3_SIG_C[8]);
    const __m512d c9  = _mm512_set1_pd(T3_SIG_C[9]);
    const __m512d c10 = _mm512_set1_pd(T3_SIG_C[10]);

    __m512 v = _mm512_loadu_ps(x);
    __m512d q[2];
    q[0] = _mm512_cvtps_pd(_mm512_castps512_ps256(v));
    q[1] = _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1));
    for (int h = 0; h < 2; h++) {
        __m512d a = _mm512_min_pd(_mm512_abs_pd(q[h]), clip);
        __m512d t = _mm512_sub_pd(zero, _mm512_mul_pd(a, log2e));
        __m512d k = _mm512_roundscale_pd(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512d f = _mm512_sub_pd(t, k);
        __m512d p = c10;
        p = _mm512_add_pd(_mm512_mul_pd(p, f), c9);
        p = _mm512_add_pd(_mm512_mul_pd(p, f), c8);
        p = _mm512_add_pd(_mm512_mul_pd(p, f), c7);
        p = _mm512_add_pd(_mm512_mul_pd(p, f), c6);
        p = _mm512_add_pd(_mm512_mul_pd(p, f), c5);
        p = _mm512_add_pd(_mm512_mul_pd(p, f), c4);
        p = _mm512_add_pd(_mm512_mul_pd(p, f), c3);
        p = _mm512_add_pd(_mm512_mul_pd(p, f), c2);
        p = _mm512_add_pd(_mm512_mul_pd(p, f), c1);
        p = _mm512_add_pd(_mm512_mul_pd(p, f), c0);
        /* 2^k：k ∈ [-127, 0]，整数移位拼指数，不进非规格化区 */
        __m512i ki = _mm512_cvtpd_epi64(k);
        __m512i bits = _mm512_slli_epi64(_mm512_add_epi64(ki, _mm512_set1_epi64(1023)), 52);
        __m512d e = _mm512_mul_pd(p, _mm512_castsi512_pd(bits));
        q[h] = e;
    }
    /* 1+e 与除法放到 float 做：exp 的精度决定单调性，倒数这一段
     * float 已经足够（全量浮点穷举验证过），divps 比 divpd 便宜 */
    __m512 ef = _mm512_insertf32x8(
        _mm512_castps256_ps512(_mm512_cvtpd_ps(q[0])), _mm512_cvtpd_ps(q[1]), 1);
    __m512 qf = _mm512_div_ps(_mm512_set1_ps(1.0f), _mm512_add_ps(ef, _mm512_set1_ps(1.0f)));
    qf = _mm512_min_ps(_mm512_max_ps(qf, _mm512_setzero_ps()), _mm512_set1_ps(1.0f));
    __m512 im = _mm512_sub_ps(_mm512_set1_ps(1.0f), qf);
    __mmask16 neg = _mm512_cmp_ps_mask(v, _mm512_setzero_ps(), _CMP_LT_OQ);
    __m512 r = _mm512_mask_blend_ps(neg, qf, im);
    __mmask16 nan = _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
    r = _mm512_mask_blend_ps(nan, r, v);
    if (nt) _mm512_stream_ps(out, r);
    else    _mm512_storeu_ps(out, r);
}

#endif /* T3_SIG_X86 */

#define T3_SIG_VEC_BYTES 64   /* 一次非临时写 16 个 float */

/*
 * 区间 [i0, i1)。主路径按 4 条通道一组展开；对任意 i0/i1 都安全。
 */
static void t3_sig_range(const float *restrict x, float *restrict out,
                         size_t i0, size_t i1) {
    size_t i = i0;
#ifdef T3_SIG_X86
    /* glibc 的 cpu_supports 首次查 cpuid，之后是一条全局标志位读取，
     * 每个线程首块各读一次，没有共享可变状态 */
    if (__builtin_cpu_supports("avx512f")) {
        /* 末尾不足 16 的留给标量，头部的非对齐部分也走标量 */
        size_t vend = i1 - (i1 - i) % 16;
        while (i < vend && ((uintptr_t)(out + i) & (T3_SIG_VEC_BYTES - 1)) != 0) {
            out[i] = t3_sigmoid_one(x[i]);
            i++;
        }
        for (; i + 64 <= vend; i += 64) {
            t3_sig_vec16(x + i, out + i, 1);
            t3_sig_vec16(x + i + 16, out + i + 16, 1);
            t3_sig_vec16(x + i + 32, out + i + 32, 1);
            t3_sig_vec16(x + i + 48, out + i + 48, 1);
        }
        for (; i + 16 <= vend; i += 16) t3_sig_vec16(x + i, out + i, 1);
        _mm_sfence();               /* 非临时写对同线程后续读可见 */
    }
#endif
    for (; i < i1; i++) out[i] = t3_sigmoid_one(x[i]);
}

#include <stdatomic.h>
#include <threads.h>
#if defined(__linux__)
#include <unistd.h>
#endif

#define T3_SIG_MAX_THREADS 16
#define T3_SIG_BLOCK 65536   /* 每块 256 KiB 输入，动态领取 */

#if defined(__linux__)
static unsigned t3_sig_hwcpu(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (unsigned)n : 0;
}
#else
static unsigned t3_sig_hwcpu(void) { return 1; }
#endif

typedef struct {
    const float *x;
    float *out;
    size_t n;
    atomic_size_t next;
} t3_sig_job;

static int t3_sig_worker(void *arg) {
    t3_sig_job *job = (t3_sig_job *)arg;
    for (;;) {
        size_t block = atomic_fetch_add_explicit(&job->next, 1, memory_order_relaxed);
        size_t i0 = block * T3_SIG_BLOCK;
        if (i0 >= job->n) break;
        size_t i1 = i0 + T3_SIG_BLOCK;
        if (i1 > job->n) i1 = job->n;
        t3_sig_range(job->x, job->out, i0, i1);
    }
    return 0;
}

/*
 * 小输入单线程。大输入按 CPU 数（至少留一个给主线程）并行；
 * 通道数超过 8 后收益就没了（内存带宽封顶），这里只在核多的
 * 机器上多开一两个，靠动态分块摊平。
 */
static unsigned t3_sig_threads(size_t n) {
    if (n < T3_SIG_BLOCK) return 1;
    unsigned hw = t3_sig_hwcpu();
    if (hw == 0) return 1;
    if (hw > T3_SIG_MAX_THREADS) hw = T3_SIG_MAX_THREADS;
    size_t want = (n + (T3_SIG_BLOCK * 2) - 1) / (T3_SIG_BLOCK * 2);
    if ((size_t)hw > want) hw = (unsigned)want;
    return hw ? hw : 1;
}

void t3_sigmoid(const float *x, float *out, size_t n) {
    if (n == 0) return;
    unsigned nt = t3_sig_threads(n);
    if (nt <= 1) {
        t3_sig_range(x, out, 0, n);
        return;
    }

    t3_sig_job job;
    job.x = x;
    job.out = out;
    job.n = n;
    atomic_init(&job.next, 0);

    thrd_t th[T3_SIG_MAX_THREADS];
    unsigned spawned = 0;
    for (; spawned < nt; spawned++) {
        if (thrd_create(&th[spawned], t3_sig_worker, &job) != thrd_success) break;
    }
    /*
     * 建线程失败时不能退回单线程重算：已建线程可能已经在写了。
     * 主线程把自己那份干完、等已建线程收尾即可。
     */
    t3_sig_worker(&job);
    for (unsigned t = 0; t < spawned; t++) thrd_join(th[t], 0);
}
