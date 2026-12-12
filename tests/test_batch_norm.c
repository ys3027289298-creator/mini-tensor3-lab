#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>
#include "batch_norm.h"

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } } while (0)

/* O0 与 sanitizer 构建不计时，now_ms 只在计时构建里需要 */
#if (defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || !defined(__OPTIMIZE__))
#define PERF_GATE 0
#else
#define PERF_GATE 1
#endif

#if PERF_GATE
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}
#endif

/* 某列减完之后的均值，用 double 求和以便量误差 */
static double col_mean(const float *o, size_t n, size_t c, size_t j) {
    double s = 0;
    for (size_t i = 0; i < n; i++) s += o[i*c+j];
    return s / (double)n;
}

/* 1. 每列各自减完均值为零，且两列范围差得远时不会塌到同一个数上 */
static void test_zero_mean_per_column(void) {
    enum { N = 8, C = 2 };
    float x[N*C], o[N*C];
    for (size_t i = 0; i < N; i++) {
        x[i*C+0] = (float)i;              /* 0..7 */
        x[i*C+1] = 1000.0f + (float)i*3;  /* 1000..1021 */
    }
    t3_batch_norm(x, o, N, C);
    /* 小样本下 float 输出本身带舍入，容差按量级给到 2e-5 */
    double tol = 2e-5;
    double m0 = col_mean(o, N, C, 0), m1 = col_mean(o, N, C, 1);
    CHECK(fabs(m0) <= tol, "第 0 列均值 %g 不为零", m0);
    CHECK(fabs(m1) <= tol, "第 1 列均值 %g 不为零", m1);
    /* 减完后的两列均值都必须各自为零，而不是相等的一个非零数 */
    CHECK(fabs(m0 - m1) <= tol, "两列均值塌到同一个数上: %g vs %g", m0, m1);
    /* 逐元素对拍：out = x - 本列均值 */
    for (size_t i = 0; i < N; i++) {
        float c0 = 3.5f, c1 = 1010.5f;
        CHECK(fabsf(o[i*C+0] - (x[i*C+0] - c0)) < 1e-4f, "第 0 列第 %zu 行错", i);
        CHECK(fabsf(o[i*C+1] - (x[i*C+1] - c1)) < 1e-4f, "第 1 列第 %zu 行错", i);
    }
}

/* 2. 两列范围相同时，结果与整批减均值一致 */
static void test_uniform_range_matches_global(void) {
    enum { N = 6, C = 2 };
    float x[N*C], o[N*C], ref[N*C];
    for (size_t i = 0; i < N; i++) {
        x[i*C+0] = (float)i;          /* 0..5 */
        x[i*C+1] = (float)(N-1-i);    /* 5..0，范围相同，均值也相同 */
    }
    t3_batch_norm(x, o, N, C);
    double g = 0;
    for (size_t i = 0; i < N*C; i++) g += x[i];
    g /= (double)(N*C);
    for (size_t i = 0; i < N*C; i++) ref[i] = (float)((double)x[i] - g);
    for (size_t i = 0; i < N*C; i++)
        CHECK(fabsf(o[i] - ref[i]) <= 1e-6f, "第 %zu 个元素 %g != 整批减均值 %g", i, o[i], ref[i]);
}

/* 3. 只有一列时也对 */
static void test_single_column(void) {
    enum { N = 5 };
    float x[N] = {2, 4, 6, 8, 10}, o[N], ref[N];
    t3_batch_norm(x, o, N, 1);
    double g = 0;
    for (size_t i = 0; i < N; i++) g += x[i];
    g /= N;
    for (size_t i = 0; i < N; i++) {
        ref[i] = (float)((double)x[i] - g);
        CHECK(o[i] == ref[i], "单列第 %zu 个 %g != %g", i, o[i], ref[i]);
    }
}

/* 4. 每列只有一个数时结果全为零 */
static void test_single_row(void) {
    enum { N = 1, C = 4 };
    float x[N*C] = {3.5f, -2.0f, 0.0f, 1e6f}, o[N*C];
    t3_batch_norm(x, o, N, C);
    for (size_t j = 0; j < C; j++)
        CHECK(o[j] == 0.0f, "单行第 %zu 列 %g != 0", j, o[j]);
}

/* 原地调用（out 与 x 同一块内存） */
static void test_in_place(void) {
    enum { N = 4, C = 3 };
    float x[N*C], ref[N*C];
    for (size_t i = 0; i < N*C; i++) x[i] = (float)(i * 7 - 5);
    memcpy(ref, x, sizeof x);
    t3_batch_norm(x, x, N, C);
    float chk[N*C];
    t3_batch_norm(ref, chk, N, C);
    for (size_t i = 0; i < N*C; i++)
        CHECK(fabsf(x[i] - chk[i]) <= 1e-5f, "原地第 %zu 个 %g != %g", i, x[i], chk[i]);
}

/* 5. 性能：1600 万与 3200 万元素两档，单次不超过 41 ms。
 * 列数 1、64、1024 三档都测：形状变化不能让耗时退化。
 * -O0（仓库默认 MODE=plain）和 sanitizer 构建只验证正确性：这两类构建
 * 把内层循环原样展开，耗时反映的是编译器不优化，不反映算子本身。 */
#if PERF_GATE
static void test_perf(void) {
    const size_t sizes[2] = { 16u*1000u*1000u, 32u*1000u*1000u };
    const size_t cols[3] = { 1, 64, 1024 };
    const double limit_ms = 41.0;
    for (size_t ci = 0; ci < sizeof cols / sizeof cols[0]; ci++) {
        size_t C = cols[ci];
        for (int k = 0; k < 2; k++) {
            size_t n = sizes[k] / C;
            size_t total = n * C;
            float *x = malloc(total * sizeof *x);
            float *o = malloc(total * sizeof *o);
            if (!x || !o) { printf("perf: 分配 %zu 个元素失败，跳过\n", total); free(x); free(o); continue; }
            for (size_t i = 0; i < total; i++)
                x[i] = (float)((i * 2654435761u) % 2048) * 0.5f - 512.0f;
            t3_batch_norm(x, o, n, C); /* 预热 */
            double best = 1e9;
            for (int r = 0; r < 7; r++) {
                double t0 = now_ms();
                t3_batch_norm(x, o, n, C);
                double d = now_ms() - t0;
                if (d < best) best = d;
            }
            printf("perf: 列数 %zu / %zu 元素 最好 %.2f ms\n", C, total, best);
            CHECK(best <= limit_ms, "列数 %zu / %zu 元素耗时 %.2f ms 超过 %.0f ms",
                  C, total, best, limit_ms);
            /* 大输入每列均值仍为零 */
            double worst = 0;
            for (size_t j = 0; j < C; j++) {
                double m = col_mean(o, n, C, j);
                if (fabs(m) > worst) worst = fabs(m);
            }
            CHECK(worst <= 1e-3, "大输入列数 %zu 某列均值 %g 不为零", C, worst);
            free(x); free(o);
        }
    }
}
#endif

int main(void) {
    test_zero_mean_per_column();
    test_uniform_range_matches_global();
    test_single_column();
    test_single_row();
    test_in_place();
#if PERF_GATE
    test_perf();
#endif
    if (fails == 0) { printf("batch_norm: PASS\n"); return 0; }
    printf("batch_norm: %d FAIL\n", fails);
    return 1;
}
