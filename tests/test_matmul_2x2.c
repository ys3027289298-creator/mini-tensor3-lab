#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "matmul_2x2.h"

static unsigned long long seed = 88172645463325252ULL;
static float rnd(float lo, float hi) {
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    return lo + (hi - lo) * (float)((seed >> 11) * (1.0 / 9007199254740992.0));
}

static int fail = 0;
static void check(int ok, const char *what) {
    printf("%-58s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) fail = 1;
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * ts.tv_nsec;
}

/* 朴素参考实现，只用 double 累加 */
static void ref_mm(const float *a, const float *b, float *c, size_t n) {
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            double s = 0;
            for (size_t k = 0; k < n; k++) s += (double)a[i * n + k] * b[k * n + j];
            c[i * n + j] = (float)s;
        }
}

/* 逐元素相对误差，返回 0 表示全部在容差内 */
static int compare(const float *got, const float *exp, size_t n, double tol) {
    for (size_t i = 0; i < n * n; i++) {
        double e = fabs((double)exp[i]);
        double d = fabs((double)got[i] - exp[i]);
        if (d > tol * (e + 1.0)) {
            size_t r = i / n, c = i % n;
            printf("  第 %zu 行 第 %zu 列: got %.9g expect %.9g\n", r, c, got[i], exp[i]);
            return 0;
        }
    }
    return 1;
}

int main(void) {
    size_t dims[] = {1, 2, 3, 5, 7, 16, 17, 63, 64, 65, 100, 129, 255, 256, 257, 300, 511, 800, 1600};
    size_t nd = sizeof dims / sizeof dims[0];

    /* 1. 每一行都等于两矩阵相乘的对应行（与朴素参考逐元素比对） */
    for (size_t t = 0; t < nd; t++) {
        size_t n = dims[t];
        float *a = malloc(sizeof(float) * n * n);
        float *b = malloc(sizeof(float) * n * n);
        float *c = malloc(sizeof(float) * n * n);
        float *r = malloc(sizeof(float) * n * n);
        for (size_t i = 0; i < n * n; i++) { a[i] = rnd(-1, 1); b[i] = rnd(-1, 1); }
        t3_matmul(a, b, c, n);
        ref_mm(a, b, r, n);
        char msg[96];
        snprintf(msg, sizeof msg, "n=%zu 全元素与参考一致（含第 1 行与第 6 行）", n);
        check(compare(c, r, n, 1e-4), msg);
        free(a); free(b); free(c); free(r);
    }

    /* 2. 第一行、第六行单独点名核对 */
    {
        size_t n = 130;
        float *a = malloc(sizeof(float) * n * n);
        float *b = malloc(sizeof(float) * n * n);
        float *c = malloc(sizeof(float) * n * n);
        float *r = malloc(sizeof(float) * n * n);
        for (size_t i = 0; i < n * n; i++) { a[i] = rnd(-1, 1); b[i] = rnd(-1, 1); }
        t3_matmul(a, b, c, n);
        ref_mm(a, b, r, n);
        int ok = 1;
        for (size_t j = 0; j < n; j++)
            if (fabsf(c[0 * n + j] - r[0 * n + j]) > 1e-4f * (fabsf(r[0 * n + j]) + 1.0f)) ok = 0;
        for (size_t j = 0; j < n; j++)
            if (fabsf(c[5 * n + j] - r[5 * n + j]) > 1e-4f * (fabsf(r[5 * n + j]) + 1.0f)) ok = 0;
        check(ok, "n=130 第一行与第六行都与参考一致");
        free(a); free(b); free(c); free(r);
    }

    /* 3. 单位矩阵乘任意矩阵等于那个矩阵 */
    for (size_t t = 0; t < nd; t++) {
        size_t n = dims[t];
        float *a = malloc(sizeof(float) * n * n);
        float *b = malloc(sizeof(float) * n * n);
        float *c = malloc(sizeof(float) * n * n);
        for (size_t i = 0; i < n * n; i++) { a[i] = rnd(-2, 2); b[i] = 0.0f; }
        for (size_t i = 0; i < n; i++) b[i * n + i] = 1.0f;
        t3_matmul(a, b, c, n);
        int ok = 1;
        for (size_t i = 0; i < n * n; i++)
            if (fabsf(c[i] - a[i]) > 1e-5f * (fabsf(a[i]) + 1.0f)) ok = 0;
        char msg[96];
        snprintf(msg, sizeof msg, "n=%zu 单位矩阵乘任意矩阵不变", n);
        check(ok, msg);
        /* 反序：单位矩阵在左边 */
        t3_matmul(b, a, c, n);
        ok = 1;
        for (size_t i = 0; i < n * n; i++)
            if (fabsf(c[i] - a[i]) > 1e-5f * (fabsf(a[i]) + 1.0f)) ok = 0;
        snprintf(msg, sizeof msg, "n=%zu 任意矩阵乘单位矩阵不变", n);
        check(ok, msg);
        free(a); free(b); free(c);
    }

    /* 4. 全零矩阵乘出来全为零（包括结果区脏数据、之前算过别的东西） */
    {
        size_t n = 1600;
        float *a = malloc(sizeof(float) * n * n);
        float *b = malloc(sizeof(float) * n * n);
        float *c = malloc(sizeof(float) * n * n);
        for (size_t i = 0; i < n * n; i++) { a[i] = rnd(-1, 1); b[i] = rnd(-1, 1); c[i] = 12345.0f; }
        t3_matmul(a, b, c, n);           /* 先把 c 弄成上一次的结果 */
        memset(a, 0, sizeof(float) * n * n); /* 再让 A 全零 */
        t3_matmul(a, b, c, n);
        int ok = 1;
        for (size_t i = 0; i < n * n; i++) if (c[i] != 0.0f) ok = 0;
        check(ok, "n=1600 全零矩阵结果全为零（结果区是旧值）");
        memset(a, 0, sizeof(float) * n * n);
        memset(b, 0, sizeof(float) * n * n);
        for (size_t i = 0; i < n * n; i++) c[i] = -7.0f;
        t3_matmul(a, b, c, n);
        ok = 1;
        for (size_t i = 0; i < n * n; i++) if (c[i] != 0.0f) ok = 0;
        check(ok, "n=1600 全零矩阵结果全为零（结果区清零后才对）");
        free(a); free(b); free(c);
    }

    /* 5. 性能：先热身，再取三次中最好的一次 */
    {
        size_t ns[] = {800, 1600};
        double lim[] = {0.130, 1.000};
        for (int t = 0; t < 2; t++) {
            size_t n = ns[t];
            float *a = malloc(sizeof(float) * n * n);
            float *b = malloc(sizeof(float) * n * n);
            float *c = malloc(sizeof(float) * n * n);
            for (size_t i = 0; i < n * n; i++) { a[i] = rnd(-1, 1); b[i] = rnd(-1, 1); }
            t3_matmul(a, b, c, n);
            double best = 1e9;
            for (int rep = 0; rep < 3; rep++) {
                double t0 = now();
                t3_matmul(a, b, c, n);
                double dt = now() - t0;
                if (dt < best) best = dt;
            }
            char msg[128];
            snprintf(msg, sizeof msg, "n=%zu 耗时 %.1f ms（上限 %.0f ms）", n, best * 1e3, lim[t] * 1e3);
            check(best < lim[t], msg);
            free(a); free(b); free(c);
        }
    }

    printf(fail ? "matmul: FAIL\n" : "matmul: PASS\n");
    return fail;
}
