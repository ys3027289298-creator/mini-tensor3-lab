#include <stdio.h>
#include <stdlib.h>
#include "mse.h"
int main(void) {
    int fail = 0;
    float a[2] = {1,2}, b[2] = {2,4};
    float v = t3_mse(a, b, 2);
    printf("mse: %g (expect 1 + 4 = 5/2 = 2.5)\n", v);
    if (v != 2.5f) { printf("mse: FAIL 没除以个数\n"); fail = 1; }

    /* 结果不随个数变化（float 平方和会饱和，这里换 double 累加） */
    float x[4] = {1,2,3,4}, y[4] = {3,4,5,6};
    printf("mse: n=4 与 n=2 同差2 -> %g %g (expect 2.5 4)\n", v, t3_mse(x, y, 4));
    if (t3_mse(x, y, 4) != 4.0f) { printf("mse: FAIL 个数缩放错\n"); fail = 1; }

    /* 交换两批不改变结果，相等两批为 0 */
    printf("mse: swap %g, equal %g\n", t3_mse(b, a, 2), t3_mse(a, a, 2));
    if (t3_mse(b, a, 2) != 2.5f) { printf("mse: FAIL 次序有关\n"); fail = 1; }
    if (t3_mse(a, a, 2) != 0.0f) { printf("mse: FAIL 相同时不为零\n"); fail = 1; }

    /* 大规模：每对差都是 1 与 4，结果应恒为 1 / 16，不随 n 漂移 */
    size_t n = 20000000;
    float *p = malloc(n * sizeof *p), *q = malloc(n * sizeof *q);
    if (!p || !q) { printf("mse: SKIP 内存不足\n"); free(p); free(q); return fail; }
    for (size_t i = 0; i < n; i++) { p[i] = (float)(i % 97); q[i] = p[i] + 1.0f; }
    float big = t3_mse(p, q, n);
    printf("mse: n=20M -> %g (expect 1)\n", big);
    if (big != 1.0f) { printf("mse: FAIL 大 n 下饱和\n"); fail = 1; }
    float tiny = t3_mse(p, q, 0);
    printf("mse: n=0 -> %g (expect 0)\n", tiny);
    if (tiny != 0.0f) { printf("mse: FAIL 空输入\n"); fail = 1; }
    for (size_t i = 0; i < n; i++) q[i] = p[i] + 4.0f;
    printf("mse: n=20M 差4 -> %g (expect 16)\n", t3_mse(p, q, n));
    if (t3_mse(p, q, n) != 16.0f) { printf("mse: FAIL 大 n 下平方错\n"); fail = 1; }
    free(p); free(q);
    return fail;
}
