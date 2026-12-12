#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "l1_loss.h"

static int check(const char *name, float got, float want) {
    if (got != want) {
        printf("l1: FAIL %s: got %g, want %g\n", name, got, want);
        return 1;
    }
    printf("l1: ok %s = %g\n", name, got);
    return 0;
}

int main(void) {
    int fail = 0;

    /* 1. 两批完全相同 -> 0 */
    float same_a[4] = {1, -2, 3, -4};
    float same_b[4] = {1, -2, 3, -4};
    fail |= check("identical", t3_l1(same_a, same_b, 4), 0.0f);

    /* 2. 一正一负、明显不同 -> 不为 0（旧实现正负抵消会算出 0） */
    float pos[2] = {3, 1}, neg[2] = {1, 3};
    float r2 = t3_l1(pos, neg, 2);   /* (|2| + |-2|) / 2 = 2 */
    if (r2 == 0.0f) { printf("l1: FAIL opposite-sign batches canceled to 0\n"); fail = 1; }
    fail |= check("opposite_sign", r2, 2.0f);

    /* 3. 每对差都是 1 -> 结果等于 1 */
    float a3[5] = {2, -3, 0, 7, -1};
    float b3[5] = {1, -4, -1, 6, -2};
    fail |= check("unit_diff", t3_l1(a3, b3, 5), 1.0f);

    /* 4. 结果不小于 0：随机数据多跑几轮 */
    srand(1234);
    for (int t = 0; t < 100; t++) {
        size_t n = 1 + (size_t)(rand() % 1000);
        float *x = malloc(n * sizeof(float));
        float *y = malloc(n * sizeof(float));
        for (size_t i = 0; i < n; i++) {
            x[i] = ((float)rand() / RAND_MAX - 0.5f) * 200.0f;
            y[i] = ((float)rand() / RAND_MAX - 0.5f) * 200.0f;
        }
        float r = t3_l1(x, y, n);
        if (!(r >= 0.0f)) { printf("l1: FAIL negative result %g\n", r); fail = 1; }
        free(x); free(y);
    }
    printf("l1: ok nonnegativity over 100 random rounds\n");

    /* 5. 性能：3500 万元素 <= 19ms，7000 万元素 <= 38ms。
          共享机器上可能被调度抢占，取多轮最小值反映内核本身耗时。 */
    struct { size_t n; double limit_ms; } perf[2] = {
        {35000000u, 19.0},
        {70000000u, 38.0},
    };
    for (int k = 0; k < 2; k++) {
        size_t n = perf[k].n;
        float *x = malloc(n * sizeof(float));
        float *y = malloc(n * sizeof(float));
        if (!x || !y) { printf("l1: SKIP perf n=%zu (oom)\n", n); free(x); free(y); continue; }
        for (size_t i = 0; i < n; i++) { x[i] = (float)(i % 17) - 8.0f; y[i] = (float)(i % 13) - 6.0f; }

        volatile float warm = t3_l1(x, y, n); (void)warm;
        double best_ms = 1e300, sum_ms = 0.0;
        enum { REPS = 7 };
        float r = 0.0f;
        for (int rep = 0; rep < REPS; rep++) {
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            r = t3_l1(x, y, n);
            clock_gettime(CLOCK_MONOTONIC, &t1);
            double ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1.0e6;
            if (ms < best_ms) best_ms = ms;
            sum_ms += ms;
        }
        if (best_ms > perf[k].limit_ms) {
            printf("l1: FAIL perf n=%zu: best %.2fms > %.0fms (avg %.2fms, r=%g)\n",
                   n, best_ms, perf[k].limit_ms, sum_ms / REPS, r);
            fail = 1;
        } else {
            printf("l1: ok perf n=%zu: best %.2fms <= %.0fms (avg %.2fms, r=%g)\n",
                   n, best_ms, perf[k].limit_ms, sum_ms / REPS, r);
        }
        free(x); free(y);
    }

    if (fail) return 1;
    printf("l1: ALL PASS\n");
    return 0;
}
