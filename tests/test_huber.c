#include <stdio.h>
#include <math.h>
#include "huber.h"

static int failures = 0;

static void check_close(const char *name, float got, float expect, float tol) {
    float err = fabsf(got - expect);
    float scale = fmaxf(1.0f, fabsf(expect));
    if (err <= tol * scale) {
        printf("ok   %-40s got=%.9g expect=%.9g\n", name, got, expect);
    } else {
        printf("FAIL %-40s got=%.9g expect=%.9g err=%.3g\n", name, got, expect, err);
        failures++;
    }
}

/* 逐元素经典 Huber 参考（double 计算，供随机对拍） */
static double huber_ref(double d, double delta) {
    d = fabs(d);
    if (d <= delta) return 0.5 * d * d;
    return delta * (d - 0.5 * delta);
}

int main(void) {
    /* 原有用例：delta=1、d=10 -> 线性支 1*(10-0.5)=9.5 */
    float a[1] = {10}, b[1] = {0};
    float r10 = t3_huber(a, b, 1, 1.0f);
    printf("huber: d=10 delta=1 -> %g (expect 9.5)\n", r10);
    if (r10 != 9.5f) { printf("huber: FAIL 大误差支错\n"); return 1; }

    /* 门禁 2：误差在一以内时等于平方的一半（delta=1） */
    float ds[] = {0.0f, 0.1f, 0.25f, 0.5f, 0.75f, 0.9f, 1.0f};
    for (size_t k = 0; k < sizeof(ds)/sizeof(ds[0]); k++) {
        float x[1] = {ds[k]}, z[1] = {0};
        float got = t3_huber(x, z, 1, 1.0f);
        check_close("d<=1: 0.5*d^2", got, 0.5f * ds[k] * ds[k], 1e-6f);
    }

    /* 门禁 1：误差正好等于阈值时两支结果相等（任意 delta） */
    float deltas[] = {0.25f, 0.5f, 1.0f, 2.0f, 3.0f, 4.0f};
    for (size_t k = 0; k < sizeof(deltas)/sizeof(deltas[0]); k++) {
        float delta = deltas[k];
        float x[1] = {delta}, z[1] = {0};
        float at_junction = t3_huber(x, z, 1, delta);       /* 边界取二次支 */
        float quad = 0.5f * delta * delta;                   /* 二次支 */
        float lin  = delta * (delta - 0.5f * delta);        /* 线性支在交点 */
        check_close("d==delta 二次支=0.5*delta^2", at_junction, quad, 1e-6f);
        check_close("d==delta 线性支=delta*(d-delta/2)", at_junction, lin, 1e-6f);
    }

    /* 门禁 3：误差为十（delta=1）时结果在九与十之间 */
    float x10[1] = {10.0f}, z0[1] = {0};
    float r = t3_huber(x10, z0, 1, 1.0f);
    if (r > 9.0f && r < 10.0f) {
        printf("ok   d=10 -> %.6g 在 (9,10) 内\n", r);
    } else {
        printf("FAIL d=10 -> %g 不在 (9,10)\n", r);
        failures++;
    }

    /* 门禁 4：两批完全相同时结果为零（含大量元素） */
    enum { N = 4096 };
    static float ua[N], ub[N];
    for (int i = 0; i < N; i++) { ua[i] = (float)i * 0.125f - 256.0f; ub[i] = ua[i]; }
    float same = t3_huber(ua, ub, (size_t)N, 1.0f);
    if (same == 0.0f) {
        printf("ok   两批完全相同 -> 0\n");
    } else {
        printf("FAIL 两批完全相同 -> %g\n", same);
        failures++;
    }

    /* 汇总语义 + 随机对拍 double 参考（覆盖两支与多个 delta） */
    unsigned seed = 20261212u;
    for (int tc = 0; tc < 200; tc++) {
        size_t n = 1 + (size_t)(seed % 5000);
        seed = seed * 1103515245u + 12345u;
        float delta = (float)(0.25 + (seed % 2000) / 1000.0); /* 0.25 .. 2.25 */
        seed = seed * 1103515245u + 12345u;
        static float ra[8192], rb[8192];
        double ref = 0.0;
        for (size_t i = 0; i < n; i++) {
            seed = seed * 1103515245u + 12345u;
            ra[i] = (float)((seed >> 8) % 24001) / 1000.0f - 12.0f; /* [-12,12] */
            seed = seed * 1103515245u + 12345u;
            rb[i] = (float)((seed >> 8) % 24001) / 1000.0f - 12.0f;
            ref += huber_ref((double)ra[i] - (double)rb[i], (double)delta);
        }
        float got = t3_huber(ra, rb, n, delta);
        float tol = 1e-4f * (float)fmax(1.0, ref);
        if (fabsf(got - (float)ref) <= tol) {
            if (tc < 5) printf("ok   随机对拍 tc=%d n=%zu delta=%.3f got=%.6g ref=%.6g\n",
                               tc, n, delta, got, ref);
        } else {
            printf("FAIL 随机对拍 tc=%d n=%zu delta=%.3f got=%.9g ref=%.9g tol=%.3g\n",
                   tc, n, delta, got, ref, tol);
            failures++;
            if (failures > 5) return 1;
        }
    }
    printf("huber 仓库测试: %s (failures=%d)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
