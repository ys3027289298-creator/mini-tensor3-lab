#define _GNU_SOURCE
#include "relu.h"

#include <stddef.h>
#include <stdint.h>

#if defined(__x86_64__) || defined(__i386__)
#define T3_RELU_X86 1
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#else
#define T3_RELU_X86 0
#endif

/* 小数组走标量/普通向量存储，大数组才值得多线程 + 非临时存储。 */
#define T3_RELU_THREAD_MIN ((size_t)1 << 22) /* 4M 个元素以上再开线程 */
#define T3_RELU_NT_MIN     ((size_t)1 << 18) /* 256K 个元素以上再用流式写 */
#define T3_RELU_MAX_THREADS 8

static void relu_scalar(const float *x, float *o, size_t n) {
    for (size_t i = 0; i < n; i++) o[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

#if T3_RELU_X86

/* 可用 CPU 数：优先看亲和性掩码，超线程机器上也没必要开满。
 * 放在 AVX2 编译段外面，确保这段代码在任何 CPU 上都能安全执行。 */
static int relu_worker_count(void) {
    int cpus = 0;
#ifdef CPU_COUNT
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0) cpus = CPU_COUNT(&set);
#endif
    if (cpus <= 0) {
        long v = sysconf(_SC_NPROCESSORS_ONLN);
        cpus = v > 0 ? (int)v : 1;
    }
    if (cpus > T3_RELU_MAX_THREADS) cpus = T3_RELU_MAX_THREADS;
    return cpus < 1 ? 1 : cpus;
}

/* 仓库默认用 -g 编译；热点函数要单独开优化和 AVX2，免得被全局 -O0 打回逐元素。
 * GCC 13 的函数级 target 在 -O0 下会拒绝内联 AVX intrinsics，所以 GCC 走
 * 编译单元级的 pragma 段；clang 则用函数级 target 属性。 */
#if defined(__clang__)
#define T3_RELU_AVX2_FN __attribute__((target("avx2")))
#else
#define T3_RELU_AVX2_FN
#endif

#if !defined(__clang__) && defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2")
#pragma GCC optimize("O3")
#endif

/* 与标量语义一致：负值、-0.0、NaN 都写 +0.0，其余原样拷贝。
 * maxps(a, 0) 在非 NaN 时取较大者，-0.0 与 +0.0 相等时返回第二个操作数 +0.0，
 * 任一操作数为 NaN 时返回第二个操作数 0.0，和三元表达式逐位一致。 */
static void T3_RELU_AVX2_FN
relu_avx2_range(const float *restrict x, float *restrict o, size_t n, int nontemporal) {
    const __m256 z = _mm256_setzero_ps();
    size_t i = 0;

    if (nontemporal) {
        /* 流式写要求 32 字节对齐，先把输出头部补到对齐边界。 */
        while (i < n && ((uintptr_t)(o + i) & 31u) != 0) {
            o[i] = x[i] > 0.0f ? x[i] : 0.0f;
            i++;
        }
        for (; i + 32 <= n; i += 32) {
            __m256 a = _mm256_loadu_ps(x + i);
            __m256 b = _mm256_loadu_ps(x + i + 8);
            __m256 c = _mm256_loadu_ps(x + i + 16);
            __m256 d = _mm256_loadu_ps(x + i + 24);
            _mm256_stream_ps(o + i, _mm256_max_ps(a, z));
            _mm256_stream_ps(o + i + 8, _mm256_max_ps(b, z));
            _mm256_stream_ps(o + i + 16, _mm256_max_ps(c, z));
            _mm256_stream_ps(o + i + 24, _mm256_max_ps(d, z));
        }
        for (; i + 8 <= n; i += 8) {
            _mm256_stream_ps(o + i, _mm256_max_ps(_mm256_loadu_ps(x + i), z));
        }
    } else {
        for (; i + 32 <= n; i += 32) {
            __m256 a = _mm256_loadu_ps(x + i);
            __m256 b = _mm256_loadu_ps(x + i + 8);
            __m256 c = _mm256_loadu_ps(x + i + 16);
            __m256 d = _mm256_loadu_ps(x + i + 24);
            _mm256_storeu_ps(o + i, _mm256_max_ps(a, z));
            _mm256_storeu_ps(o + i + 8, _mm256_max_ps(b, z));
            _mm256_storeu_ps(o + i + 16, _mm256_max_ps(c, z));
            _mm256_storeu_ps(o + i + 24, _mm256_max_ps(d, z));
        }
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(o + i, _mm256_max_ps(_mm256_loadu_ps(x + i), z));
        }
    }
    for (; i < n; i++) o[i] = x[i] > 0.0f ? x[i] : 0.0f;
    if (nontemporal) _mm_sfence();
}

struct relu_job {
    const float *x;
    float *o;
    size_t n;
};

static void *relu_job_run(void *p) {
    struct relu_job *j = p;
    relu_avx2_range(j->x, j->o, j->n, 1);
    return NULL;
}

static void relu_parallel(const float *x, float *o, size_t n, int workers) {
    /* 每块按 64 个元素切，保持流式写需要的对齐关系。 */
    size_t chunk = (n / (size_t)workers) & ~(size_t)63;
    pthread_t tid[T3_RELU_MAX_THREADS];
    struct relu_job job[T3_RELU_MAX_THREADS];
    int started[T3_RELU_MAX_THREADS] = {0};
    int i, next = 1;

    /* 先把自己那份做完再收尾，线程创建开销藏在主线程的计算后面。 */
    for (i = 1; i < workers; i++) {
        size_t lo = chunk * (size_t)i;
        if (lo >= n) break;
        size_t hi = (i == workers - 1) ? n : chunk * (size_t)(i + 1);
        job[i].x = x + lo;
        job[i].o = o + lo;
        job[i].n = hi - lo;
        if (pthread_create(&tid[i], NULL, relu_job_run, &job[i]) == 0) {
            started[i] = 1;
            next = i + 1;
        } else {
            relu_job_run(&job[i]); /* 开不了线程就地做完 */
        }
    }
    relu_avx2_range(x, o, chunk, 1);
    for (i = 1; i < next; i++) {
        if (started[i]) pthread_join(tid[i], NULL);
    }
}

#if !defined(__clang__) && defined(__GNUC__)
#pragma GCC pop_options
#endif

#endif /* T3_RELU_X86 */

void t3_relu(const float *x, float *out, size_t n) {
    if (n == 0) return;

#if T3_RELU_X86
    if (!__builtin_cpu_supports("avx2")) {
        relu_scalar(x, out, n);
        return;
    }
    if (n >= T3_RELU_THREAD_MIN) {
        int workers = relu_worker_count();
        if (workers > 1 && (n / (size_t)workers) > 0) {
            relu_parallel(x, out, n, workers);
            return;
        }
    }
    relu_avx2_range(x, out, n, n >= T3_RELU_NT_MIN);
#else
    relu_scalar(x, out, n);
#endif
}
