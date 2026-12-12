#include "matmul_2x2.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define T3_X86 1
#else
#define T3_X86 0
#endif

/*
 * C = A * B，A、B、C 都是 n x n 行主序。
 *
 * 要点：
 *   - C 先整体清零，之后每个元素只在它自己的累加器里从零开始累加，
 *     绝不把 C 里的旧值（上一行、上一次调用的结果）当初值。
 *   - 分块 + B 列方向打包 + AVX-512 微内核 + 按列切分的多线程。
 */

#define T3_MR 6
#define T3_NR 16
#define T3_MC 96
#define T3_KC 256
#define T3_NC 256
#define T3_MAX_THREADS 16

typedef struct {
    const float *a;
    const float *b;
    float *c;
    size_t n;
    size_t j0, j1;
    int avx512;
} t3_job;

/* ---- 微内核：mr 行 x nr(<=16) 列，B 已按 [jb][p][16] 打包，尾部列补零 ---- */

static void t3_micro_generic(const float *a, size_t lda, const float *bp,
                             float *c, size_t ldc, size_t kc, size_t nr,
                             size_t mr) {
    for (size_t r = 0; r < mr; r++) {
        float acc[16];
        for (size_t j = 0; j < 16; j++) acc[j] = 0.0f;
        for (size_t p = 0; p < kc; p++) {
            float ar = a[p + r * lda];
            const float *brow = bp + p * 16;
            for (size_t j = 0; j < nr; j++) acc[j] += ar * brow[j];
        }
        for (size_t j = 0; j < nr; j++) c[r * ldc + j] += acc[j];
    }
}

#if T3_X86

__attribute__((target("avx512f,fma")))
static void t3_micro_avx512(const float *a, size_t lda, const float *bp,
                                   float *c, size_t ldc, size_t kc, size_t nr,
                                   size_t mr) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    __m512 acc4 = _mm512_setzero_ps();
    __m512 acc5 = _mm512_setzero_ps();

#define T3_STEP(P)                                                             \
    do {                                                                       \
        __m512 bv = _mm512_loadu_ps(bp + (P) * 16);                            \
        if (mr > 0) acc0 = _mm512_fmadd_ps(_mm512_set1_ps(a[(P) + 0 * lda]), bv, acc0); \
        if (mr > 1) acc1 = _mm512_fmadd_ps(_mm512_set1_ps(a[(P) + 1 * lda]), bv, acc1); \
        if (mr > 2) acc2 = _mm512_fmadd_ps(_mm512_set1_ps(a[(P) + 2 * lda]), bv, acc2); \
        if (mr > 3) acc3 = _mm512_fmadd_ps(_mm512_set1_ps(a[(P) + 3 * lda]), bv, acc3); \
        if (mr > 4) acc4 = _mm512_fmadd_ps(_mm512_set1_ps(a[(P) + 4 * lda]), bv, acc4); \
        if (mr > 5) acc5 = _mm512_fmadd_ps(_mm512_set1_ps(a[(P) + 5 * lda]), bv, acc5); \
    } while (0)

    size_t p = 0;
    for (; p + 2 <= kc; p += 2) {
        T3_STEP(p);
        T3_STEP(p + 1);
    }
    if (p < kc) T3_STEP(p);
#undef T3_STEP

    /* nr 之外的列是补零产生的，用掩码丢掉 */
    __mmask16 mask = (__mmask16)(nr >= 16 ? 0xFFFFu : ((1u << nr) - 1u));

    /* 多个 k 面板会多次进入本函数，C 上已有先前面板的结果，必须相加而不是覆盖 */
    if (nr >= 16) {
        if (mr > 0) _mm512_storeu_ps(c + 0 * ldc, _mm512_add_ps(_mm512_loadu_ps(c + 0 * ldc), acc0));
        if (mr > 1) _mm512_storeu_ps(c + 1 * ldc, _mm512_add_ps(_mm512_loadu_ps(c + 1 * ldc), acc1));
        if (mr > 2) _mm512_storeu_ps(c + 2 * ldc, _mm512_add_ps(_mm512_loadu_ps(c + 2 * ldc), acc2));
        if (mr > 3) _mm512_storeu_ps(c + 3 * ldc, _mm512_add_ps(_mm512_loadu_ps(c + 3 * ldc), acc3));
        if (mr > 4) _mm512_storeu_ps(c + 4 * ldc, _mm512_add_ps(_mm512_loadu_ps(c + 4 * ldc), acc4));
        if (mr > 5) _mm512_storeu_ps(c + 5 * ldc, _mm512_add_ps(_mm512_loadu_ps(c + 5 * ldc), acc5));
    } else {
        if (mr > 0) _mm512_mask_storeu_ps(c + 0 * ldc, mask, _mm512_add_ps(_mm512_maskz_loadu_ps(mask, c + 0 * ldc), acc0));
        if (mr > 1) _mm512_mask_storeu_ps(c + 1 * ldc, mask, _mm512_add_ps(_mm512_maskz_loadu_ps(mask, c + 1 * ldc), acc1));
        if (mr > 2) _mm512_mask_storeu_ps(c + 2 * ldc, mask, _mm512_add_ps(_mm512_maskz_loadu_ps(mask, c + 2 * ldc), acc2));
        if (mr > 3) _mm512_mask_storeu_ps(c + 3 * ldc, mask, _mm512_add_ps(_mm512_maskz_loadu_ps(mask, c + 3 * ldc), acc3));
        if (mr > 4) _mm512_mask_storeu_ps(c + 4 * ldc, mask, _mm512_add_ps(_mm512_maskz_loadu_ps(mask, c + 4 * ldc), acc4));
        if (mr > 5) _mm512_mask_storeu_ps(c + 5 * ldc, mask, _mm512_add_ps(_mm512_maskz_loadu_ps(mask, c + 5 * ldc), acc5));
    }
}

static int t3_have_avx512(void) {
    return __builtin_cpu_supports("avx512f");
}

#endif /* T3_X86 */

/* B 的子块（行 [pc,pc+kc)，列 [j0,j0+nc)）打包到 bp[jb][p][16]，尾部补零 */
static void t3_pack_b(const float *b, size_t n, size_t pc, size_t kc,
                             size_t j0, size_t nc, float *bp) {
    for (size_t jb = 0; jb < nc; jb += 16) {
        size_t nr = nc - jb;
        if (nr > 16) nr = 16;
        float *dst = bp + jb * kc;
        const float *src = b + pc * n + j0 + jb;
        for (size_t p = 0; p < kc; p++) {
            float *d = dst + p * 16;
            const float *s = src + p * n;
            for (size_t jj = 0; jj < nr; jj++) d[jj] = s[jj];
            for (size_t jj = nr; jj < 16; jj++) d[jj] = 0.0f;
        }
    }
}

/* 该线程负责列区间 [j0, j1) 的全部输出 */
static void t3_compute_range(const t3_job *job, float *bp) {
    const size_t n = job->n;

    for (size_t jc = job->j0; jc < job->j1; jc += T3_NC) {
        size_t nc = job->j1 - jc;
        if (nc > T3_NC) nc = T3_NC;

        for (size_t pc = 0; pc < n; pc += T3_KC) {
            size_t kc = n - pc;
            if (kc > T3_KC) kc = T3_KC;

            t3_pack_b(job->b, n, pc, kc, jc, nc, bp);

            for (size_t ic = 0; ic < n; ic += T3_MC) {
                size_t mc = n - ic;
                if (mc > T3_MC) mc = T3_MC;

                for (size_t r = 0; r < mc; r += T3_MR) {
                    size_t mr = mc - r;
                    if (mr > T3_MR) mr = T3_MR;

                    /* A 不打包：ap 指向行面板第 0 行、k=pc 处，lda = n */
                    const float *ap = job->a + (ic + r) * n + pc;

                    for (size_t jb = 0; jb < nc; jb += 16) {
                        size_t nr = nc - jb;
                        if (nr > 16) nr = 16;
                        const float *bpj = bp + jb * kc;
                        float *cp = job->c + (ic + r) * n + jc + jb;
                        if (job->avx512) {
#if T3_X86
                            t3_micro_avx512(ap, n, bpj, cp, n, kc, nr, mr);
#endif
                        } else {
                            t3_micro_generic(ap, n, bpj, cp, n, kc, nr, mr);
                        }
                    }
                }
            }
        }
    }
}

static void *t3_worker(void *arg) {
    t3_job *job = arg;
    float *bp = NULL;

    if (posix_memalign((void **)&bp, 64, sizeof(float) * T3_KC * T3_NC) == 0) {
        t3_compute_range(job, bp);
        free(bp);
    } else {
        /* 打包缓冲申请失败时退回直接计算：慢但仍正确 */
        size_t n = job->n;
        for (size_t j = job->j0; j < job->j1; j++)
            for (size_t i = 0; i < n; i++) {
                float s = 0.0f;
                for (size_t k = 0; k < n; k++) s += job->a[i * n + k] * job->b[k * n + j];
                job->c[i * n + j] = s;
            }
    }
    return NULL;
}

static size_t t3_thread_count(size_t n) {
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    size_t t;
    if (cpus < 1) cpus = 1;
    t = (size_t)cpus;
    if (t > T3_MAX_THREADS) t = T3_MAX_THREADS;
    if (n / 64 < t) t = n / 64;   /* 每线程至少 64 列，n 小时直接单线程 */
    if (t < 1) t = 1;
    return t;
}

void t3_matmul(const float *a, const float *b, float *c, size_t n) {
    if (n == 0) return;

    /* C 是纯输出：先清零，各分块只往自己的元素上累加 */
    memset(c, 0, sizeof(float) * n * n);

    int avx512 = 0;
#if T3_X86
    avx512 = t3_have_avx512();
#endif

    size_t nt = t3_thread_count(n);
    if (nt <= 1) {
        t3_job job = {a, b, c, n, 0, n, avx512};
        t3_worker(&job);
        return;
    }

    pthread_t tids[T3_MAX_THREADS];
    t3_job jobs[T3_MAX_THREADS];
    size_t started = 0;

    size_t chunk = (n + nt - 1) / nt;
    for (size_t t = 0; t < nt; t++) {
        size_t j0 = t * chunk;
        if (j0 >= n) break;
        size_t j1 = j0 + chunk;
        if (j1 > n) j1 = n;
        jobs[started] = (t3_job){a, b, c, n, j0, j1, avx512};
        if (pthread_create(&tids[started], NULL, t3_worker, &jobs[started]) == 0) {
            started++;
        } else {
            /* 线程建不起来就在当前线程把这块算完 */
            t3_worker(&jobs[started]);
        }
    }
    for (size_t t = 0; t < started; t++) pthread_join(tids[t], NULL);
}
