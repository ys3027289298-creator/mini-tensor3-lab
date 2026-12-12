#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>
#include "gelu.h"

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

/* 双精度参考实现（tanh 版本） */
static double ref_gelu(double x) {
    const double k = 0.79788456080286535588; /* sqrt(2/pi) */
    return 0.5 * x * (1.0 + tanh(k * (x + 0.044715 * x * x * x)));
}

static int nearly(float got, double want, double tol) {
    return fabs((double)got - want) <= tol;
}

/* 不带向量的单点参考，供逐点对拍用 */
static float t3_gelu_one(float x) {
    const float k = 0.7978845608028654f;
    float z = k * (x + 0.044715f * x * x * x);
    float e = expf(-2.0f * fabsf(z));
    float th = (1.0f - e) / (1.0f + e);
    if (z < 0.0f) th = -th;
    return 0.5f * x * (1.0f + th);
}

/* 1. 零点：gelu(0) = 0 */
static void test_zero(void) {
    float x[1] = {0.0f}, o[1];
    t3_gelu(x, o, 1);
    CHECK(o[0] == 0.0f, "gelu(0) = %g, 应为 0", o[0]);
}

/* 2. gelu(1) = 0.8412、gelu(-1) = -0.1588（两位小数的题目口径），
 *    并给出精确参考，限制在 1e-5 */
static void test_pm_one(void) {
    float x[2] = {1.0f, -1.0f}, o[2];
    t3_gelu(x, o, 2);
    CHECK(nearly(o[0], 0.841, 0.002), "gelu(1) = %.6f, 应约 0.841", o[0]);
    CHECK(nearly(o[1], -0.159, 0.002), "gelu(-1) = %.6f, 应约 -0.159", o[1]);
    CHECK(nearly(o[0], ref_gelu(1.0), 1e-5), "gelu(1) = %.7f, 精值 %.7f", o[0], ref_gelu(1.0));
    CHECK(nearly(o[1], ref_gelu(-1.0), 1e-5), "gelu(-1) = %.7f, 精值 %.7f", o[1], ref_gelu(-1.0));
}

/* 3. 批量整体放大十倍：形状相同、逐点等于放大后的参考值（不是简单乘十），
 *    -x 由 gelu(-x) = gelu(x) - x 校验 */
static void test_scaled_batch(void) {
    enum { N = 9 };
    float base[N] = {-4.0f, -1.5f, -1.0f, -0.25f, 0.0f, 0.3f, 1.0f, 2.5f, 6.0f};
    float a[N], b[N];
    t3_gelu(base, a, N);
    for (size_t i = 0; i < N; i++) {
        CHECK(nearly(a[i], ref_gelu(base[i]), 1e-5),
              "x=%g: %.7f != %.7f", base[i], a[i], ref_gelu(base[i]));
    }
    /* 放大十倍的点：形状还是 9 个，但值要按参考公式重新算，不是简单乘十 */
    for (size_t i = 0; i < N; i++) b[i] = base[i] * 10.0f;
    float ob[N];
    t3_gelu(b, ob, N);
    for (size_t i = 0; i < N; i++) {
        CHECK(nearly(ob[i], ref_gelu(b[i]), 1e-4),
              "10x 后 x=%g: %.7f != %.7f", b[i], ob[i], ref_gelu(b[i]));
    }
    CHECK(!nearly(ob[6], 10.0 * (double)a[6], 1e-3),
          "10x 输入不能只把输出乘十（gelu 不齐次）");
    /* gelu(-x) = gelu(x) - x */
    for (size_t i = 0; i < N; i++) {
        float xn = -base[i], on;
        t3_gelu(&xn, &on, 1);
        CHECK(nearly(on, (double)a[i] - (double)base[i], 1e-5),
              "gelu(-%g)=%.7f, 应为 gelu(%g)-x=%.7f", base[i], on, base[i], (double)a[i] - (double)base[i]);
    }
}

/* 4. 大输入：正值趋于自身、负值趋于 0、不出现 NaN/Inf；单点也走同一路径 */
static void test_large_and_nan(void) {
    float x[6] = {40.0f, -40.0f, 1e6f, -1e6f, 88.0f, -88.0f};
    float o[6];
    t3_gelu(x, o, 6);
    for (int i = 0; i < 6; i++) CHECK(isfinite(o[i]), "x=%g 输出 %g 非有限", x[i], o[i]);
    CHECK(nearly(o[0], 40.0, 1e-3), "gelu(40) = %g, 应约 40", o[0]);
    CHECK(fabsf(o[1]) < 1e-10f, "gelu(-40) = %g, 应约 0", o[1]);
    CHECK(nearly(o[2], 1e6, 1e-2), "gelu(1e6) = %g", o[2]);
    CHECK(fabsf(o[3]) < 1e-10f, "gelu(-1e6) = %g", o[3]);
    float one = 2.0f, one_out;
    t3_gelu(&one, &one_out, 1);
    CHECK(nearly(one_out, ref_gelu(2.0), 1e-5), "单点 n=1: %.7f", one_out);
}

/* 5. 多线程分块与单线程整段结果一致；原地调用也对 */
static void test_partition_and_in_place(void) {
    const size_t n = (5u << 20) + 7; /* 跨过线程切分阈值，带非 16 的尾巴 */
    float *x = malloc(n * sizeof *x);
    float *o1 = malloc(n * sizeof *o1);
    float *o2 = malloc(n * sizeof *o2);
    if (!x || !o1 || !o2) { printf("SKIP partition (分配失败)\n"); free(x); free(o1); free(o2); return; }
    for (size_t i = 0; i < n; i++) x[i] = (float)((int)(i % 4001) - 2000) * 0.01f;
    t3_gelu(x, o1, n);
    for (size_t i = 0; i < n; i++) o2[i] = t3_gelu_one(x[i]);
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) if (!nearly(o1[i], (double)o2[i], 1e-5)) bad++;
    CHECK(bad == 0, "分块结果与逐点参考不一致: %zu 个点", bad);
    /* 原地：out 与 x 同一块内存 */
    float *y = malloc(n * sizeof *y);
    if (y) {
        memcpy(y, x, n * sizeof *y);
        t3_gelu(y, y, n);
        for (size_t i = 0; i < n; i++)
            CHECK(nearly(y[i], (double)o1[i], 1e-6), "原地第 %zu 个 %g != %g", i, y[i], o1[i]);
        free(y);
    }
    free(x); free(o1); free(o2);
}

/* 6. 性能：2400 万与 4800 万两档，各自不超过 21 ms */
static void test_perf(void) {
    const size_t sizes[2] = { 24000000u, 48000000u };
    const double limit_ms = 21.0;
    for (int k = 0; k < 2; k++) {
        size_t n = sizes[k];
        float *x = malloc(n * sizeof *x);
        float *o = malloc(n * sizeof *o);
        if (!x || !o) { printf("SKIP perf n=%zu (分配失败)\n", n); free(x); free(o); continue; }
        for (size_t i = 0; i < n; i++) x[i] = (float)((i % 2000) - 1000) * 0.01f;
        t3_gelu(x, o, n); /* 预热 / 缺页 */
        double best = 1e9;
        for (int r = 0; r < 5; r++) {
            double t0 = now_ms();
            t3_gelu(x, o, n);
            double dt = now_ms() - t0;
            if (dt < best) best = dt;
        }
        printf("perf: %zu 个元素 最好 %.2f ms\n", n, best);
#if !defined(__SANITIZE_ADDRESS__)
        CHECK(best <= limit_ms, "%zu 个元素耗时 %.2f ms 超过 %.0f ms", n, best, limit_ms);
#else
        (void)limit_ms; /* ASan 构建计时没有参考意义 */
#endif
        /* 大输入下抽检精度 */
        for (size_t s = 0; s < 4; s++) {
            size_t i = n / 4 * s + 12345;
            CHECK(nearly(o[i], ref_gelu(x[i]), 1e-4),
                  "大输入 x=%g: %.7f != %.7f", x[i], o[i], ref_gelu(x[i]));
        }
        free(x); free(o);
    }
}

int main(void) {
    test_zero();
    test_pm_one();
    test_scaled_batch();
    test_large_and_nan();
    test_partition_and_in_place();
    test_perf();
    if (fails == 0) { printf("gelu: PASS\n"); return 0; }
    printf("gelu: %d FAIL\n", fails);
    return 1;
}
