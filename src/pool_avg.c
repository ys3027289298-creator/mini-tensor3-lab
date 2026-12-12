#include "pool_avg.h"

/* 窗口求和：双精度累加，四路并行打破依赖链 */
static double win_sum(const float *x, size_t w) {
    double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    size_t j = 0;
    for (; j + 4 <= w; j += 4) {
        a0 += x[j]; a1 += x[j + 1]; a2 += x[j + 2]; a3 += x[j + 3];
    }
    for (; j < w; j++) a0 += x[j];
    return (a0 + a1) + (a2 + a3);
}

void t3_pool_avg(const float *x, float *out, size_t n, size_t w, size_t s) {
    /* 除以窗口长度；滑动累加保持 O(n) */
    if (w == 0 || s == 0 || n < w) return;
    size_t m = (n - w) / s + 1;
    double inv = 1.0 / (double)w;
    if (s != 1) {
        double a = win_sum(x, w);
        out[0] = (float)(a * inv);
        for (size_t i = 1; i < m; i++) {
            size_t p = (i - 1) * s;
            for (size_t j = 0; j < s; j++) a += (double)x[p + w + j] - x[p + j];
            out[i] = (float)(a * inv);
        }
        return;
    }
    if (m <= 2) {
        for (size_t i = 0; i < m; i++) out[i] = (float)(win_sum(x + i, w) * inv);
        return;
    }
    /* 偶奇两条链并行滑动，每条链上每次只有一次双精度加法 */
    double a0 = win_sum(x, w);
    double a1 = win_sum(x + 1, w);
    out[0] = (float)(a0 * inv);
    out[1] = (float)(a1 * inv);
    size_t i = 2;
    for (; i + 2 <= m; i += 2) {
        a0 += ((double)x[i - 2 + w] - x[i - 2]) + ((double)x[i - 1 + w] - x[i - 1]);
        a1 += ((double)x[i - 1 + w] - x[i - 1]) + ((double)x[i + w] - x[i]);
        out[i]     = (float)(a0 * inv);
        out[i + 1] = (float)(a1 * inv);
    }
    for (; i < m; i++) out[i] = (float)(win_sum(x + i, w) * inv);
}
