#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "pool_avg.h"

#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
#define PERF_CHECK 1
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}
#endif

static int check(const float *x, size_t n, size_t w, size_t s, const float *want, size_t m) {
    float *o = malloc(m * sizeof(float));
    if (!o) return 1;
    t3_pool_avg(x, o, n, w, s);
    int bad = 0;
    for (size_t i = 0; i < m; i++)
        if (o[i] != want[i]) { printf("  out[%zu]=%g want %g\n", i, o[i], want[i]); bad = 1; }
    free(o);
    return bad;
}

int main(void) {
    float x[4] = {1,2,3,4}, o[3];
    t3_pool_avg(x, o, 4, 2, 1);
    printf("pool_avg: %g %g %g (expect 1.5 2.5 3.5)\n", o[0], o[1], o[2]);
    if (o[0] != 1.5f || o[1] != 2.5f || o[2] != 3.5f) { printf("pool_avg: FAIL 均值\n"); return 1; }

    /* 窗口里的值都是两倍时输出也是两倍 */
    {
        float a[5] = {1,-2,3,-4,5}, b[5] = {2,-4,6,-8,10};
        float oa[4], ob[4];
        t3_pool_avg(a, oa, 5, 2, 1);
        t3_pool_avg(b, ob, 5, 2, 1);
        for (int i = 0; i < 4; i++)
            if (ob[i] != 2.0f * oa[i]) { printf("pool_avg: FAIL 两倍\n"); return 1; }
    }

    /* 窗口里全相同时输出那个数（多种窗口、多种常数） */
    for (size_t w = 1; w <= 9; w++) {
        float c[16], oc[16];
        float v = w % 2 ? -1.75f : 3.0f;
        for (int i = 0; i < 16; i++) c[i] = v;
        t3_pool_avg(c, oc, 16, w, 1);
        for (size_t i = 0; i < 16 - w + 1; i++)
            if (oc[i] != v) { printf("pool_avg: FAIL 全相同 w=%zu\n", w); return 1; }
    }

    /* 窗口长度等于输入个数时输出一个值 */
    {
        float one[1];
        t3_pool_avg(x, one, 4, 4, 1);
        if (one[0] != 2.5f) { printf("pool_avg: FAIL 窗口等于输入\n"); return 1; }
    }

    /* 窗口为四且值全为三时输出三 */
    {
        float t[8], ot[5];
        for (int i = 0; i < 8; i++) t[i] = 3.0f;
        t3_pool_avg(t, ot, 8, 4, 1);
        for (int i = 0; i < 5; i++)
            if (ot[i] != 3.0f) { printf("pool_avg: FAIL 窗口四全三\n"); return 1; }
    }

    /* 步长大于一也要对 */
    {
        float a[8] = {1,2,3,4,5,6,7,8};
        float want4[4] = {1.5f, 3.5f, 5.5f, 7.5f};
        if (check(a, 8, 2, 2, want4, 4)) { printf("pool_avg: FAIL 步长二\n"); return 1; }
    }

    /* 与直接定义逐点对拍（随机数据，含步长） */
    {
        float a[1000], o[1000];
        srand(42);
        for (int i = 0; i < 1000; i++) a[i] = (float)(rand() % 200 - 100) * 0.5f;
        for (size_t w = 1; w <= 40; w += 3)
            for (size_t s = 1; s <= 5; s++) {
                size_t m = (1000 - w) / s + 1;
                t3_pool_avg(a, o, 1000, w, s);
                for (size_t i = 0; i < m; i++) {
                    double sm = 0;
                    for (size_t j = 0; j < w; j++) sm += a[i * s + j];
                    float want = (float)(sm / (double)w);
                    if (o[i] != want) {
                        printf("pool_avg: FAIL 对拍 w=%zu s=%zu i=%zu got %g want %g\n",
                               w, s, i, o[i], want);
                        return 1;
                    }
                }
            }
    }

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    printf("pool_avg: sanitizer 构建，跳过性能项\n");
#else
    /* 性能：三千三百万不超过二十三毫秒，六千六百万不超过四十六毫秒 */
    for (int k = 0; k < 2; k++) {
        size_t n = k == 0 ? 33000000u : 66000000u;
        double limit = k == 0 ? 23.0 : 46.0;
        float *big = malloc(n * sizeof(float));
        float *bo = malloc(n * sizeof(float));
        if (!big || !bo) { printf("pool_avg: FAIL 内存\n"); return 1; }
        for (size_t i = 0; i < n; i++) big[i] = (float)(i % 7) - 3.0f;
        t3_pool_avg(big, bo, n, 4, 1);   /* 预热 */
        double best = 1e30;
        for (int r = 0; r < 5; r++) {
            double t0 = now_ms();
            t3_pool_avg(big, bo, n, 4, 1);
            double ms = now_ms() - t0;
            if (ms < best) best = ms;
        }
        printf("pool_avg: n=%zu best %.2f ms (limit %.0f ms)\n", n, best, limit);
        if (best > limit) { printf("pool_avg: FAIL 性能\n"); return 1; }
        free(big); free(bo);
    }
#endif
    printf("pool_avg: PASS\n");
    return 0;
}
