/*
 * huber_bench.c —— t3_huber 五项门禁的性质检查 + 两档规模性能硬门禁。
 *
 * 用法：
 *   ./huber_bench check            正确性/性质/对拍（可在 ASan 构建下运行）
 *   ./huber_bench gate [iters]      12,000,000 / 24,000,000 两档，best-of-N，
 *                                   每档硬门禁 27 ms（另打印 median/avg/max）
 *
 * 计时只包裹 t3_huber 调用本身；数组分配与填充在计时区外完成。
 */
#include <stdio.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include "huber.h"

#define GATE_LIMIT_MS 27.0
#define N1 12000000u
#define N2 24000000u

static int g_fail = 0;

static void check_close(const char *name, double got, double expect, double tol) {
    double err = fabs(got - expect);
    double scale = fmax(1.0, fabs(expect));
    if (err <= tol * scale) {
        printf("ok   %-46s got=%.9g expect=%.9g\n", name, got, expect);
    } else {
        printf("FAIL %-46s got=%.9g expect=%.9g err=%.3g\n", name, got, expect, err);
        g_fail++;
    }
}

static double huber_ref(double d, double delta) {
    d = fabs(d);
    if (d <= delta) return 0.5 * d * d;
    return delta * (d - 0.5 * delta);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

/* 确定性 LCG，保证每次运行数据一致 */
static uint32_t lcg(uint32_t *state) {
    *state = (*state * 1103515245u + 12345u);
    return *state;
}

/* 填充误差剖面：a[i]=d_i, b[i]=0；mode: 0=混合随机[0,12) 1=全大误差10 2=全小误差0.5 */
static void fill_profile(float *a, float *b, size_t n, int mode, uint32_t seed) {
    for (size_t i = 0; i < n; i++) {
        float d;
        if (mode == 1) d = 10.0f;
        else if (mode == 2) d = 0.5f;
        else d = (float)(lcg(&seed) % 12000u) / 1000.0f; /* [0,12) */
        a[i] = d;
        b[i] = 0.0f;
    }
}

static int cmd_check(void) {
    /* 门禁 2：d<=1 -> 0.5*d^2（delta=1） */
    float small[] = {0.0f, 0.01f, 0.2f, 0.37f, 0.5f, 0.83f, 0.99f, 1.0f};
    for (size_t k = 0; k < sizeof(small)/sizeof(small[0]); k++) {
        float x[1] = {small[k]}, z[1] = {0};
        check_close("G2 d<=1 => d^2/2", t3_huber(x, z, 1, 1.0f),
                    0.5 * (double)small[k] * small[k], 1e-6);
    }

    /* 门禁 1：d==delta 两支相等，覆盖多个阈值（含非 1 阈值，专查多余 delta 因子） */
    float deltas[] = {0.1f, 0.25f, 0.5f, 0.75f, 1.0f, 1.5f, 2.0f, 3.0f, 5.0f};
    for (size_t k = 0; k < sizeof(deltas)/sizeof(deltas[0]); k++) {
        float delta = deltas[k];
        float x[1] = {delta}, z[1] = {0};
        float got = t3_huber(x, z, 1, delta);
        double junction = 0.5 * (double)delta * delta; /* 两支共同值 */
        check_close("G1 d==delta 两支相等", got, junction, 2e-6);
        /* 线性支公式本身在交点也必须等于 junction */
        double lin = (double)delta * ((double)delta - 0.5 * delta);
        check_close("G1 线性支解析式 == 交点值", lin, junction, 1e-12);
    }

    /* 阈值两侧连续性：delta=1，d 从下方/上方贴近 1 */
    {
        float lo[1] = {nextafterf(1.0f, 0.0f)}, z[1] = {0};
        float hi[1] = {nextafterf(1.0f, 2.0f)},  zh[1] = {0};
        check_close("G1 阈值下方连续", t3_huber(lo, z, 1, 1.0f),
                    huber_ref((double)lo[0], 1.0), 1e-6);
        check_close("G1 阈值上方连续", t3_huber(hi, zh, 1, 1.0f),
                    huber_ref((double)hi[0], 1.0), 1e-6);
    }

    /* 门禁 3：d=10, delta=1 -> 9.5，且严格落在 (9,10) */
    {
        float x[1] = {10.0f}, z[1] = {0};
        float r = t3_huber(x, z, 1, 1.0f);
        printf("info  G3 d=10 -> %.9g (解析 9.5)\n", r);
        if (r == 9.5f && r > 9.0f && r < 10.0f) {
            printf("ok    G3 d=10 => 9.5 且在 (9,10) 内\n");
        } else {
            printf("FAIL  G3 d=10 -> %g\n", r);
            g_fail++;
        }
    }

    /* 门禁 4：两批完全相同 -> 0（多元素、跨多个 delta） */
    enum { M = 20000 };
    float *ua = aligned_alloc(64, (size_t)M * sizeof(float));
    float *ub = aligned_alloc(64, (size_t)M * sizeof(float));
    if (!ua || !ub) { printf("FAIL alloc\n"); return 2; }
    for (int i = 0; i < M; i++) { ua[i] = (float)((i * 7919) % 20000) / 100.0f - 100.0f; ub[i] = ua[i]; }
    for (int k = 0; k < 4; k++) {
        float dlt = (float[]){0.5f, 1.0f, 2.0f, 10.0f}[k];
        float same = t3_huber(ua, ub, (size_t)M, dlt);
        if (same == 0.0f) printf("ok    G4 两批相同 n=%d delta=%g -> 0\n", M, dlt);
        else { printf("FAIL  G4 两批相同 delta=%g -> %g\n", dlt, same); g_fail++; }
    }

    /* 随机批量对拍 double oracle：两支、多 delta */
    uint32_t seed = 20261212u;
    enum { R = 300000 };
    float *ra = aligned_alloc(64, (size_t)R * sizeof(float));
    float *rb = aligned_alloc(64, (size_t)R * sizeof(float));
    if (!ra || !rb) { printf("FAIL alloc\n"); return 2; }
    for (size_t i = 0; i < R; i++) {
        ra[i] = (float)(lcg(&seed) % 24001u) / 1000.0f - 12.0f;
        rb[i] = (float)(lcg(&seed) % 24001u) / 1000.0f - 12.0f;
    }
    float deltas2[] = {0.25f, 0.5f, 1.0f, 1.75f, 3.0f, 10.0f};
    for (size_t k = 0; k < sizeof(deltas2)/sizeof(deltas2[0]); k++) {
        float delta = deltas2[k];
        double ref = 0.0;
        for (size_t i = 0; i < R; i++) ref += huber_ref((double)ra[i] - (double)rb[i], delta);
        float got = t3_huber(ra, rb, R, delta);
        /* float 顺序求和与 double 参考的差异余量 */
        check_close("随机 300k 对拍 double oracle", got, ref, 2e-4);
    }

    /* 规模翻倍：同一剖面复制成两份，总和应约为单份的两倍 */
    {
        size_t n = 1 << 20;
        float *xa = aligned_alloc(64, n * sizeof(float));
        float *xb = aligned_alloc(64, n * sizeof(float));
        float *ya = aligned_alloc(64, 2 * n * sizeof(float));
        float *yb = aligned_alloc(64, 2 * n * sizeof(float));
        if (!xa || !xb || !ya || !yb) { printf("FAIL alloc\n"); return 2; }
        fill_profile(xa, xb, n, 0, 42u);
        memcpy(ya, xa, n * sizeof(float)); memcpy(ya + n, xa, n * sizeof(float));
        memcpy(yb, xb, n * sizeof(float)); memcpy(yb + n, xb, n * sizeof(float));
        float s1 = t3_huber(xa, xb, n, 1.0f);
        float s_double = t3_huber(ya, yb, 2 * n, 1.0f);
        /* float 顺序求和在百万级累加器上有 ULP 损失，用 double 解析值做尺度一致性判据 */
        double ref2 = 0.0;
        for (size_t i = 0; i < 2 * n; i++)
            ref2 += huber_ref((double)ya[i] - (double)yb[i], 1.0);
        check_close("规模翻倍结果符合 double 解析值", s_double, ref2, 1e-3);
        check_close("规模翻倍和 ≈ 2x 单份和（宽松）", s_double, 2.0 * (double)s1, 2e-3);
        free(xa); free(xb); free(ya); free(yb);
    }

    free(ua); free(ub); free(ra); free(rb);
    if (g_fail == 0) printf("HUBER_CHECK_PASS\n");
    else printf("HUBER_CHECK_FAIL failures=%d\n", g_fail);
    return g_fail ? 1 : 0;
}

static int cmp_double(const void *p, const void *q) {
    double a = *(const double *)p, b = *(const double *)q;
    return (a > b) - (a < b);
}

static int run_gate_size(size_t n, int iters) {
    float *a = aligned_alloc(64, n * sizeof(float));
    float *b = aligned_alloc(64, n * sizeof(float));
    if (!a || !b) { printf("FAIL alloc n=%zu\n", n); return 2; }

    int rc = 0;
    /* 主剖面：混合随机误差 [0,12)，delta=1，两支都走到、分支不可预测 */
    fill_profile(a, b, n, 0, 0x12345678u);
    double *t = calloc((size_t)iters, sizeof(double));
    float sink = 0.0f;
    for (int k = 0; k < iters; k++) {
        double t0 = now_ms();
        float r = t3_huber(a, b, n, 1.0f);
        double t1 = now_ms();
        t[k] = t1 - t0;
        sink += r;
    }
    double best = t[0], sum = 0;
    for (int k = 0; k < iters; k++) { if (t[k] < best) best = t[k]; sum += t[k]; }
    double avg = sum / iters;
    double *ts = calloc((size_t)iters, sizeof(double));
    memcpy(ts, t, (size_t)iters * sizeof(double));
    qsort(ts, (size_t)iters, sizeof(double), cmp_double);
    double med = ts[iters / 2];
    double worst = ts[iters - 1];
    int pass = best <= GATE_LIMIT_MS;
    printf("GATE n=%-8zu mixed[0,12) delta=1 iters=%d best=%7.3f med=%7.3f avg=%7.3f max=%7.3f limit=%.0f ms -> %s (sink=%.1f)\n",
           n, iters, best, med, avg, worst, GATE_LIMIT_MS, pass ? "PASS" : "FAIL", sink);
    if (!pass) rc = 1;
    free(ts); free(t);

    /* 诊断剖面：全大误差 d=10（线性支、分支恒定）与全小误差 d=0.5（二次支），各 11 轮取最好 */
    const char *names[2] = {"all-large d=10", "all-small d=0.5"};
    int modes[2] = {1, 2};
    for (int m = 0; m < 2; m++) {
        fill_profile(a, b, n, modes[m], 1u);
        double bst = 1e9;
        float r = 0;
        for (int k = 0; k < 11; k++) {
            double t0 = now_ms();
            r = t3_huber(a, b, n, 1.0f);
            double el = now_ms() - t0;
            if (el < bst) bst = el;
        }
        printf("INFO n=%-8zu %-18s best=%7.3f ms (r=%.1f)\n", n, names[m], bst, r);
    }

    free(a); free(b);
    return rc;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "check") == 0) return cmd_check();
    if (argc >= 2 && strcmp(argv[1], "gate") == 0) {
        int iters = argc >= 3 ? atoi(argv[2]) : 51;
        if (iters < 3) iters = 3;
        int rc1 = run_gate_size(N1, iters);
        int rc2 = run_gate_size(N2, iters);
        if (rc1 == 0 && rc2 == 0) { printf("HUBER_GATE_PASS (12M/24M <= %.0f ms best-of-%d)\n", GATE_LIMIT_MS, iters); return 0; }
        printf("HUBER_GATE_FAIL\n");
        return 1;
    }
    printf("usage: %s check | gate [iters]\n", argv[0]);
    return 2;
}
