#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

#include "sigmoid.h"

/*
 * 验收：
 *   1. f(0) == 0.5                       （逐位）
 *   2. 输入越大越接近 1，越小越接近 0
 *   3. f(x) + f(-x) == 1                 （逐位）
 *   4. 32M <= 9 ms，64M <= 18 ms
 *   5. n == 1 也要对
 * 另外查严格不减、0..1 值域、x=2 的采样点、nan/inf。
 *
 * 计时不放进 make run：机器负载高时会误报。用 `test_sigmoid bench`
 * 单独跑，且只对 min 判定。
 */

static int fails;

static void check(int cond, const char *what) {
    if (!cond) {
        printf("sigmoid: FAIL %s\n", what);
        fails++;
    }
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static double ref(double v) { return 1.0 / (1.0 + exp(-v)); }

static int run_bench(void) {
    const size_t n32 = 32000000u, n64 = 64000000u;
    float *x = malloc(n64 * sizeof *x);
    float *o = malloc(n64 * sizeof *o);
    if (!x || !o) { printf("sigmoid: FAIL 内存不足\n"); return 1; }
    for (size_t i = 0; i < n64; i++) {
        o[i] = 0.0f;
        x[i] = (float)((int)(i % 2001) - 1000) * 0.005f;
    }
    /* 先整口跑一遍：第一次触碰的页要缺页、并行建立页表，那不算算子慢 */
    t3_sigmoid(x, o, n64);

    double t32 = 1e9, t64 = 1e9;
    for (int r = 0; r < 8; r++) {
        double t = now_ms();
        t3_sigmoid(x, o, n32);
        double d = now_ms() - t;
        if (d < t32) t32 = d;
    }
    for (int r = 0; r < 8; r++) {
        double t = now_ms();
        t3_sigmoid(x, o, n64);
        double d = now_ms() - t;
        if (d < t64) t64 = d;
    }
    free(x);
    free(o);
    printf("sigmoid: 32M %.2f ms (limit 9), 64M %.2f ms (limit 18)\n", t32, t64);
    check(t32 <= 9.0, "32M 超过 9 ms");
    check(t64 <= 18.0, "64M 超过 18 ms");
    return fails ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "bench") == 0) return run_bench();

    /* 5. 只有一个数 */
    {
        float x = 2.0f, o;
        t3_sigmoid(&x, &o, 1);
        check(fabsf(o - 0.88079708f) < 1e-6f, "n=1 时 f(2) 不对");
        x = 0.0f;
        t3_sigmoid(&x, &o, 1);
        check(o == 0.5f, "n=1 时 f(0) 不是 0.5");
        x = -2.0f;
        t3_sigmoid(&x, &o, 1);
        check(fabsf(o - 0.11920292f) < 1e-6f, "n=1 时 f(-2) 不对");
        t3_sigmoid(&x, &o, 0);          /* n=0 不应崩 */
    }

    /* 1. 零点逐位 0.5 */
    {
        float x[5] = {0.0f, -0.0f, 0.0f, 0.0f, 0.0f};
        float o[5];
        t3_sigmoid(x, o, 5);
        for (int i = 0; i < 5; i++) check(o[i] == 0.5f, "f(0) 不是 0.5");
    }

    /* 采样点：x=2 -> 0.881，（原 bug 输出 0.119） */
    {
        float x[3] = {1.0f, 2.0f, 3.0f};
        float o[3];
        t3_sigmoid(x, o, 3);
        check(fabsf(o[0] - 0.7310586f) < 1e-6f, "f(1) 不对");
        check(fabsf(o[1] - 0.8807971f) < 1e-6f, "f(2) 不对（采样点 0.11 复现）");
        check(fabsf(o[2] - 0.9525741f) < 1e-6f, "f(3) 不对");
    }

    /* 2/3/4 抽查：正负、大小、互补 */
    {
        float x[64], o[64], r[64];
        for (int i = 0; i < 32; i++) {
            x[i] = (float)(i + 1) * 0.37f;
            x[32 + i] = -x[i];
        }
        t3_sigmoid(x, o, 64);
        t3_sigmoid(x + 32, r, 32);
        for (int i = 0; i < 32; i++) {
            check(o[32 + i] == 1.0f - o[i] || o[32 + i] + o[i] == 1.0f,
                  "f(x)+f(-x) 不逐位为 1");
            check(o[i] > 0.5f && o[i] < 1.0f, "正输入没落在 0.5..1");
            check(r[i] > 0.0f && r[i] < 0.5f, "负输入没落在 0..0.5");
            check(fabs((double)o[i] - ref(x[i])) < 1e-6, "正输入数值偏差");
            check(fabs((double)r[i] - ref(x[32 + i])) < 1e-6, "负输入数值偏差");
        }
        for (int i = 1; i < 32; i++)
            check(o[i] > o[i - 1], "输入变大输出没变大");
        for (int i = 1; i < 32; i++)
            check(r[i] < r[i - 1], "输入变小输出没变小");
    }

    /* 4/5. 大范围、极值、nan/inf 与向量/标量交界 */
    {
        enum { N = 4099 };              /* 故意不是 16 的倍数 */
        static float x[N + 1], o[N + 1];
        for (int i = 0; i <= N; i++) x[i] = -40.0f + 80.0f * (float)i / (float)N;
        t3_sigmoid(x, o, N);
        for (int i = 1; i < N; i++) check(o[i] >= o[i - 1], "大范围出现下降");
        for (int i = 0; i < N; i++) {
            check(o[i] >= 0.0f && o[i] <= 1.0f, "输出越出 [0,1]");
            check(fabs((double)o[i] - ref(x[i])) < 1e-6, "大范围数值偏差");
        }
        check(o[N - 1] > 0.999f, "大正输入不接近 1");
        check(o[0] < 1e-3f, "大负输入不接近 0");

        float big[4] = {100.0f, -100.0f, 1e30f, -1e30f}, bo[4];
        t3_sigmoid(big, bo, 4);
        check(bo[0] == 1.0f && bo[2] == 1.0f, "大正输入没饱和到 1");
        check(bo[1] == 0.0f && bo[3] == 0.0f, "大负输入没饱和到 0");

        float sp[4] = {INFINITY, -INFINITY, NAN, -NAN}, so[4];
        t3_sigmoid(sp, so, 4);
        check(so[0] == 1.0f, "+inf 应为 1");
        check(so[1] == 0.0f, "-inf 应为 0");
        check(isnan(so[2]) && isnan(so[3]), "nan 应原样返回");
    }

    /* 并行分块边界：跨过 64K 块与末尾不足一块 */
    {
        size_t n = 200000;
        float *x = malloc(n * sizeof *x), *o = malloc(n * sizeof *o);
        if (x && o) {
            for (size_t i = 0; i < n; i++) x[i] = -30.0f + 60.0f * (float)i / (float)(n - 1);
            t3_sigmoid(x, o, n);
            for (size_t i = 1; i < n; i++)
                if (o[i] < o[i - 1]) { check(0, "长数组跨块处下降"); break; }
            for (size_t i = 0; i < n; i += 997)
                check(fabs((double)o[i] - ref(x[i])) < 1e-6, "长数组数值偏差");
        }
        free(x);
        free(o);
    }

    if (fails) { printf("sigmoid: %d 项失败\n", fails); return 1; }
    printf("sigmoid: ok\n");
    return 0;
}
