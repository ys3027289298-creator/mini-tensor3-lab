#include "pool_max.h"
#include <stdint.h>
#include <stdlib.h>

#if defined(__GNUC__) && defined(__x86_64__)
#define PM_X86 1
#include <immintrin.h>
#endif

/* s >= w：窗口互不重叠，逐窗扫描总量即 O(n) */
static void pool_max_scan(const float *x, float *out, size_t m, size_t w, size_t s) {
    for (size_t i = 0; i < m; i++) {
        const float *p = x + i * s;
        float mx = p[0]; /* 初值取窗口首元素，全负数窗口才不会错成零 */
        for (size_t j = 1; j < w; j++) if (p[j] > mx) mx = p[j];
        out[i] = mx;
    }
}

#if PM_X86
/* s == 1 且窗口小：直接滑动，每条向量出一批输出 */
#define SLIDE1(name, tgt, V, LD, ST, MX, W_)                 \
    __attribute__((target(tgt))) static void                 \
    name(const float *x, float *out, size_t m, size_t w) {   \
        size_t i = 0;                                        \
        for (; i + W_ <= m; i += W_) {                       \
            V acc = LD(x + i);                               \
            for (size_t j = 1; j < w; j++)                   \
                acc = MX(acc, LD(x + i + j));                \
            ST(out + i, acc);                                \
        }                                                    \
        for (; i < m; i++) {                                 \
            float mx = x[i];                                 \
            for (size_t j = 1; j < w; j++)                   \
                if (x[i + j] > mx) mx = x[i + j];            \
            out[i] = mx;                                     \
        }                                                    \
    }
SLIDE1(slide1_avx2, "avx2", __m256, _mm256_loadu_ps, _mm256_storeu_ps, _mm256_max_ps, 8)
SLIDE1(slide1_avx512, "avx512f", __m512, _mm512_loadu_ps, _mm512_storeu_ps, _mm512_max_ps, 16)

/* 统一成 PERM(索引, 向量)：两个 ISA 的参数顺序相反 */
#define PM_PERM8(idx, v) _mm256_permutevar8x32_ps(v, idx)
#define PM_PERM16(idx, v) _mm512_permutexvar_ps(idx, v)

/* 块内后缀最大值 suf[k] = max(x[k..blk-1])：右端零头标量，其余按向量块自右向左扫描，
 * 寄存器内用多次“复制边界道的移位 + max”做前缀式扫描，再与右侧累计最大值合并。 */
#define BLOCK_SUF(name, tgt, V, VI, LD, ST, MX, PERM, SET1, ZERO, W_)                  \
    __attribute__((target(tgt))) static void name(const float *x, float *suf, size_t blk) { \
        const VI s1 = SHIFT_HI_##W_##_(1);               \
        const VI s2 = SHIFT_HI_##W_##_(2);               \
        const VI s4 = SHIFT_HI_##W_##_(4);               \
        const VI s8 = SHIFT_HI_##W_##_(8);               \
        size_t k = blk;                                \
        float run = x[--k];                            \
        suf[k] = run;                                  \
        while (k % W_) {                               \
            --k;                                       \
            if (x[k] > run) run = x[k];                \
            suf[k] = run;                              \
        }                                              \
        V r = SET1(run);                               \
        while (k) {                                    \
            V v = LD(x + k - W_);                      \
            v = MX(v, PERM(s1, v));                    \
            v = MX(v, PERM(s2, v));                    \
            v = MX(v, PERM(s4, v));                    \
            if (W_ == 16) v = MX(v, PERM(s8, v));      \
            v = MX(v, r);                              \
            ST(suf + k - W_, v);                       \
            r = PERM(ZERO(), v); /* 第 0 道即本块最大值 */ \
            k -= W_;                                   \
        }                                              \
    }
#define SHIFT_HI_8_(d) SHIFT_HI_8_##d
#define SHIFT_HI_8_1 _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 7)
#define SHIFT_HI_8_2 _mm256_setr_epi32(2, 3, 4, 5, 6, 7, 7, 7)
#define SHIFT_HI_8_4 _mm256_setr_epi32(4, 5, 6, 7, 7, 7, 7, 7)
#define SHIFT_HI_8_8 _mm256_setzero_si256()
#define SHIFT_HI_16_(d) SHIFT_HI_16_##d
#define SHIFT_HI_16_1 _mm512_setr_epi32(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15)
#define SHIFT_HI_16_2 _mm512_setr_epi32(2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, 15)
#define SHIFT_HI_16_4 _mm512_setr_epi32(4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, 15, 15, 15)
#define SHIFT_HI_16_8 _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15)
BLOCK_SUF(block_suf_avx2, "avx2", __m256, __m256i, _mm256_loadu_ps, _mm256_storeu_ps,
          _mm256_max_ps, PM_PERM8, _mm256_set1_ps, _mm256_setzero_si256, 8)
BLOCK_SUF(block_suf_avx512, "avx512f", __m512, __m512i, _mm512_loadu_ps, _mm512_storeu_ps,
          _mm512_max_ps, PM_PERM16, _mm512_set1_ps, _mm512_setzero_si512, 16)

/* 块内前缀最大值 pre[k] = max(x[0..k])：自左向右，同上 */
#define BLOCK_PRE(name, tgt, V, VI, LD, ST, MX, PERM, SET1, W_)                        \
    __attribute__((target(tgt))) static void name(const float *x, float *pre, size_t blk) { \
        const VI p1 = SHIFT_LO_##W_##_(1);             \
        const VI p2 = SHIFT_LO_##W_##_(2);             \
        const VI p4 = SHIFT_LO_##W_##_(4);             \
        const VI p8 = SHIFT_LO_##W_##_(8);             \
        const VI last = LAST_##W_##_;                  \
        size_t k = 0;                                  \
        float run = x[0];                              \
        pre[k++] = run;                                \
        while (k < blk && k % W_) {                    \
            if (x[k] > run) run = x[k];                \
            pre[k] = run;                              \
            k++;                                       \
        }                                              \
        V r = SET1(run);                               \
        for (; k + W_ <= blk; k += W_) {               \
            V v = LD(x + k);                           \
            v = MX(v, PERM(p1, v));                    \
            v = MX(v, PERM(p2, v));                    \
            v = MX(v, PERM(p4, v));                    \
            if (W_ == 16) v = MX(v, PERM(p8, v));      \
            v = MX(v, r);                              \
            ST(pre + k, v);                            \
            r = PERM(last, v); /* 末道即截至目前的最大值 */ \
        }                                              \
        run = pre[k - 1];                              \
        for (; k < blk; k++) {                         \
            if (x[k] > run) run = x[k];                \
            pre[k] = run;                              \
        }                                              \
    }
#define SHIFT_LO_8_(d) SHIFT_LO_8_##d
#define SHIFT_LO_8_1 _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6)
#define SHIFT_LO_8_2 _mm256_setr_epi32(0, 1, 0, 1, 2, 3, 4, 5)
#define SHIFT_LO_8_4 _mm256_setr_epi32(0, 1, 2, 3, 0, 1, 2, 3)
#define SHIFT_LO_8_8 _mm256_setzero_si256()
#define LAST_8_ _mm256_set1_epi32(7)
#define SHIFT_LO_16_(d) SHIFT_LO_16_##d
#define SHIFT_LO_16_1 _mm512_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)
#define SHIFT_LO_16_2 _mm512_setr_epi32(0, 1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)
#define SHIFT_LO_16_4 _mm512_setr_epi32(0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
#define SHIFT_LO_16_8 _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7)
#define LAST_16_ _mm512_set1_epi32(15)
BLOCK_PRE(block_pre_avx2, "avx2", __m256, __m256i, _mm256_loadu_ps, _mm256_storeu_ps,
          _mm256_max_ps, PM_PERM8, _mm256_set1_ps, 8)
BLOCK_PRE(block_pre_avx512, "avx512f", __m512, __m512i, _mm512_loadu_ps, _mm512_storeu_ps,
          _mm512_max_ps, PM_PERM16, _mm512_set1_ps, 16)

/* s == 1 的合并：out[k] = max(suf[k], pre[k-1])，返回已向量化处理的个数 */
#define COMBINE1(name, tgt, V, LD, ST, MX, W_)                               \
    __attribute__((target(tgt))) static size_t                               \
    name(const float *suf, const float *pre, float *out, size_t cnt) {       \
        size_t k = 1;                                                        \
        for (; k + W_ <= cnt; k += W_)                                       \
            ST(out + k, MX(LD(suf + k), LD(pre + k - 1)));                   \
        return k;                                                            \
    }
COMBINE1(combine1_avx2, "avx2", __m256, _mm256_loadu_ps, _mm256_storeu_ps, _mm256_max_ps, 8)
COMBINE1(combine1_avx512, "avx512f", __m512, _mm512_loadu_ps, _mm512_storeu_ps, _mm512_max_ps, 16)

static int pm_cpu_level(void) {
    if (__builtin_cpu_supports("avx512f")) return 2;
    if (__builtin_cpu_supports("avx2")) return 1;
    return 0;
}
#endif /* PM_X86 */

static void block_suf_scalar(const float *x, float *suf, size_t blk) {
    float mx = x[blk - 1];
    suf[blk - 1] = mx;
    for (size_t k = blk - 1; k-- > 0;) {
        if (x[k] > mx) mx = x[k];
        suf[k] = mx;
    }
}

static void block_pre_scalar(const float *x, float *pre, size_t blk) {
    float mx = x[0];
    pre[0] = mx;
    for (size_t k = 1; k < blk; k++) {
        if (x[k] > mx) mx = x[k];
        pre[k] = mx;
    }
}

/* s < w：块分解（van Herk），每元素约三次比较，与 w 无关。
 * 窗口 [lo, lo+w) 至多跨两个相邻块，最大值 = max(左块后缀最大, 右块前缀最大)。 */
static void pool_max_overlap(const float *x, float *out, size_t n, size_t w, size_t s, size_t m) {
    float *suf = malloc(w * sizeof *suf);
    float *pre = malloc(w * sizeof *pre);
    if (!suf || !pre) {
        free(suf);
        free(pre);
        pool_max_scan(x, out, m, w, s);
        return;
    }
    int cpu = 0;
#if PM_X86
    cpu = pm_cpu_level();
#endif
    size_t i = 0;
    for (size_t base = 0; base < n && i < m; base += w) {
        size_t blk = n - base < w ? n - base : w;
#if PM_X86
        if (cpu == 2 && blk >= 16) block_suf_avx512(x + base, suf, blk);
        else if (cpu >= 1 && blk >= 8) block_suf_avx2(x + base, suf, blk);
        else
#endif
            block_suf_scalar(x + base, suf, blk);
        if (base + w < n) { /* 窗口会跨进下一块时才需要它的前缀最大值 */
            size_t nb = n - (base + w) < w ? n - (base + w) : w;
#if PM_X86
            if (cpu == 2 && nb >= 16) block_pre_avx512(x + base + w, pre, nb);
            else if (cpu >= 1 && nb >= 8) block_pre_avx2(x + base + w, pre, nb);
            else
#endif
                block_pre_scalar(x + base + w, pre, nb);
        }
        if (s == 1) { /* 输出位置连续：out[base+k] = max(suf[k], pre[k-1]) */
            size_t cnt = m - base < w ? m - base : w; /* 末块只含 lo == n-w 一个输出，不读 pre */
            size_t k = 1;
            out[base] = suf[0];
#if PM_X86
            if (cpu == 2) k = combine1_avx512(suf, pre, out + base, cnt);
            else if (cpu >= 1) k = combine1_avx2(suf, pre, out + base, cnt);
#endif
            for (; k < cnt; k++) {
                float r = suf[k], q = pre[k - 1];
                out[base + k] = r > q ? r : q;
            }
            i = base + cnt;
        } else {
            for (; i < m; i++) {
                size_t lo = i * s;
                if (lo >= base + w) break;
                float r = suf[lo - base];
                size_t hi = lo + w - 1;
                if (hi >= base + w) {
                    float q = pre[hi - (base + w)];
                    if (q > r) r = q;
                }
                out[i] = r;
            }
        }
    }
    free(suf);
    free(pre);
}

void t3_pool_max(const float *x, float *out, size_t n, size_t w, size_t s) {
    if (w == 0 || s == 0 || n < w) return;
    size_t m = (n - w) / s + 1;
    if (s >= w) { /* 窗口不重叠，逐窗扫描总量即 O(n) */
        pool_max_scan(x, out, m, w, s);
        return;
    }
#if PM_X86
    if (s == 1 && w <= 16) {
        int cpu = pm_cpu_level();
        if (cpu == 2) {
            slide1_avx512(x, out, m, w);
            return;
        }
        if (cpu == 1) {
            slide1_avx2(x, out, m, w);
            return;
        }
    }
#endif
    pool_max_overlap(x, out, n, w, s, m);
}
