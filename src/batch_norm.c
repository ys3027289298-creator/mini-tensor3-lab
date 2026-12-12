#include "batch_norm.h"
#include <stdlib.h>

/* x 是 n 行 c 列（行优先），每列减自己的均值。

   x 是连续内存时（只有一列），把整个张量当成一维处理：求和一遍、减法一遍，
   中间不逐行切，32M 元素也能压进几十毫秒。
   列数大于 1 时按行扫，两遍都顺着内存走，列数 64 还是 4096 都只读一遍 x。
   求和按 4 行一组展开，四条独立的 double 累加链并行推进。
   均值用 double 累加；减法直接按 float 算。 */

/* 一维连续：out[i] = x[i] - mean(x[0..n-1]) */
static void flat(const float *x, float *out, size_t total) {
    double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    size_t i = 0;
    for (; i + 4 <= total; i += 4) {
        a0 += (double)x[i];
        a1 += (double)x[i+1];
        a2 += (double)x[i+2];
        a3 += (double)x[i+3];
    }
    for (; i < total; i++) a0 += (double)x[i];
    float m = (float)(((a0 + a1) + (a2 + a3)) / (double)total);
    for (size_t j = 0; j < total; j++) out[j] = x[j] - m;
}

void t3_batch_norm(const float *x, float *out, size_t n, size_t c) {
    if (n == 0 || c == 0) return;
    size_t total = n * c;

    /* 只有一列时每行就是一个元素，整块连续 */
    if (c == 1) {
        flat(x, out, total);
        return;
    }

    enum { STACK_ACC = 256 };
    double s0[STACK_ACC], s1[STACK_ACC], s2[STACK_ACC], s3[STACK_ACC];
    float ms[STACK_ACC];
    double *h0 = NULL, *h1 = NULL, *h2 = NULL, *h3 = NULL;
    float *hm = NULL;
    double *a0 = s0, *a1 = s1, *a2 = s2, *a3 = s3;
    float *mean = ms;

    if (c > STACK_ACC) {
        h0 = malloc(c * sizeof *h0);
        h1 = malloc(c * sizeof *h1);
        h2 = malloc(c * sizeof *h2);
        h3 = malloc(c * sizeof *h3);
        hm = malloc(c * sizeof *hm);
        if (!h0 || !h1 || !h2 || !h3 || !hm) {
            /* 兜底：不占额外缓冲，逐列处理 */
            free(h0); free(h1); free(h2); free(h3); free(hm);
            for (size_t j = 0; j < c; j++) {
                double s = 0;
                for (size_t i = 0; i < n; i++) s += (double)x[i*c+j];
                float m = (float)(s / (double)n);
                for (size_t i = 0; i < n; i++) out[i*c+j] = x[i*c+j] - m;
            }
            return;
        }
        a0 = h0; a1 = h1; a2 = h2; a3 = h3;
        mean = hm;
    }

    for (size_t j = 0; j < c; j++) a0[j] = a1[j] = a2[j] = a3[j] = 0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float *r0 = x + i * c;
        const float *r1 = r0 + c;
        const float *r2 = r1 + c;
        const float *r3 = r2 + c;
        for (size_t j = 0; j < c; j++) {
            a0[j] += (double)r0[j];
            a1[j] += (double)r1[j];
            a2[j] += (double)r2[j];
            a3[j] += (double)r3[j];
        }
    }
    for (; i < n; i++) {
        const float *row = x + i * c;
        for (size_t j = 0; j < c; j++) a0[j] += (double)row[j];
    }
    for (size_t j = 0; j < c; j++)
        mean[j] = (float)((a0[j] + a1[j] + a2[j] + a3[j]) / (double)n);

    for (size_t i2 = 0; i2 < n; i2++) {
        const float *row = x + i2 * c;
        float *orow = out + i2 * c;
        for (size_t j = 0; j < c; j++) orow[j] = row[j] - mean[j];
    }

    free(h0); free(h1); free(h2); free(h3); free(hm);
}
