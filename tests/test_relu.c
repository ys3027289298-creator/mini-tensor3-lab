#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "relu.h"

static int fails = 0;

static void check(const char *name, const float *x, size_t n, const float *expect) {
    float *o = malloc((n ? n : 1) * sizeof *o);
    if (!o) { printf("relu: FAIL malloc\n"); fails++; return; }
    memset(o, 0x5a, (n ? n : 1) * sizeof *o);
    t3_relu(x, o, n);
    for (size_t i = 0; i < n; i++) {
        if (memcmp(&o[i], &expect[i], sizeof(float)) != 0) {
            printf("relu: FAIL %s 第 %zu 个: %g 应为 %g\n", name, i, o[i], expect[i]);
            fails++;
            free(o);
            return;
        }
    }
    free(o);
}

static void fill_waved(float *x, size_t n, unsigned salt) {
    for (size_t i = 0; i < n; i++) {
        unsigned s = (unsigned)(i * 2654435761u + salt);
        x[i] = (s & 1u) ? (float)(s % 1000u) / 100.0f : -(float)(s % 1000u) / 100.0f;
    }
}

/* 参考实现：负值取零，其余原样（含 NaN/Inf/-0.0 的边角语义按三元表达式） */
static void expect_relu(const float *x, float *e, size_t n) {
    for (size_t i = 0; i < n; i++) e[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

int main(void) {
    /* 1. 基本样例 */
    {
        float x[4] = {-1, 2, -3, 4}, e[4];
        expect_relu(x, e, 4);
        check("基本样例", x, 4, e);
    }
    /* 2. 全正 */
    {
        float x[5] = {1.5f, 2, 3, 4, 0.25f}, e[5];
        expect_relu(x, e, 5);
        check("全正", x, 5, e);
    }
    /* 3. 全负（负值必须清零） */
    {
        float x[5] = {-1.5f, -2, -3, -4, -0.25f}, e[5];
        expect_relu(x, e, 5);
        check("全负", x, 5, e);
    }
    /* 4. 混合正负，负值不能留下 */
    {
        float x[8] = {-1, 2, -3, 4, 0, -5, 6, -7}, e[8];
        expect_relu(x, e, 8);
        check("混合正负", x, 8, e);
    }
    /* 5. 全零 */
    {
        float x[4] = {0, 0, 0, 0}, e[4];
        expect_relu(x, e, 4);
        check("全零", x, 4, e);
    }
    /* 6. 单个数 */
    {
        float x[1] = {-7.5f}, e[1];
        expect_relu(x, e, 1);
        check("单负", x, 1, e);
        x[0] = 3.25f;
        expect_relu(x, e, 1);
        check("单正", x, 1, e);
    }
    /* 7. 长度不是向量宽度的整数倍：覆盖尾部和 32 字节对齐头部 */
    {
        for (size_t n = 1; n <= 300; n++) {
            float *x = malloc(n * sizeof *x), *e = malloc(n * sizeof *e);
            fill_waved(x, n, (unsigned)n);
            expect_relu(x, e, n);
            check("各长度", x, n, e);
            free(x); free(e);
        }
    }
    /* 8. -0.0 与 NaN/Inf 的边角情况 */
    {
        float x[8] = {-0.0f, 0.0f, 1.0f / 0.0f, -1.0f / 0.0f, 0.0f / 0.0f, -1e-30f, 1e30f, -1e30f}, e[8];
        expect_relu(x, e, 8);
        check("边角值", x, 8, e);
    }
    /* 9. 大数组：单线程非临时路径（>256K 个数） */
    {
        size_t n = 1000000;
        float *x = malloc(n * sizeof *x), *e = malloc(n * sizeof *e);
        if (!x || !e) { printf("relu: FAIL malloc 大数组\n"); return 1; }
        fill_waved(x, n, 7);
        expect_relu(x, e, n);
        check("百万级", x, n, e);
        free(x); free(e);
    }
    /* 10. 大数组：多线程路径 */
    {
        size_t n = 5000000 + 17;
        float *x = malloc(n * sizeof *x), *e = malloc(n * sizeof *e);
        if (!x || !e) { printf("relu: FAIL malloc 多线程数组\n"); return 1; }
        fill_waved(x, n, 11);
        expect_relu(x, e, n);
        check("多线程", x, n, e);
        /* 输出未初始化也不影响：要求每个位置都被写对 */
        memset(e, 0x3f, n * sizeof *e); /* 先污染成 NaN 填充的位模式 */
        expect_relu(x, e, n);
        check("多线程复跑", x, n, e);
        free(x); free(e);
    }

    if (fails) { printf("relu: FAIL 共 %d 项\n", fails); return 1; }
    printf("relu: OK\n");
    return 0;
}
